#include "stm32f407xx.h"
#include "FreeRTOS.h"
#include "task.h"
#include "link.h"

enum { IO_PRIO = 6, OWNER_WORDS = 512, MONITOR_WORDS = 256 };
_Static_assert(__NVIC_PRIO_BITS == 4 && IO_PRIO <= 15 &&
               (IO_PRIO << 4) >= configMAX_SYSCALL_INTERRUPT_PRIORITY, "unsafe FromISR priority");
_Static_assert(configCPU_CLOCK_HZ == 16000000 && configTICK_RATE_HZ == 1000, "HSI reset clock required");
_Static_assert(USART1_IRQn == 37 && DMA2_Stream2_IRQn == 58 && DMA2_Stream7_IRQn == 70, "wrong MCU");

#define RX DMA2_Stream2
#define TX DMA2_Stream7
#define RX_ERRORS (DMA_LISR_TEIF2 | DMA_LISR_DMEIF2 | DMA_LISR_FEIF2)
#define RX_FLAGS (RX_ERRORS | DMA_LISR_HTIF2 | DMA_LISR_TCIF2)
#define TX_ERRORS (DMA_HISR_TEIF7 | DMA_HISR_DMEIF7 | DMA_HISR_FEIF7)
#define TX_FLAGS (TX_ERRORS | DMA_HISR_HTIF7 | DMA_HISR_TCIF7)
#define SERIAL_ERRORS (USART_SR_ORE | USART_SR_FE | USART_SR_NE | USART_SR_PE)
#define STREAM_BASE (DMA_SxCR_CHSEL_2 | DMA_SxCR_MINC | DMA_SxCR_DMEIE | DMA_SxCR_TEIE | DMA_SxCR_TCIE)

static TaskHandle_t owner;
static StaticTask_t owner_tcb, monitor_tcb;
static StackType_t owner_stack[OWNER_WORDS], monitor_stack[MONITOR_WORDS];
static volatile uint8_t ring[EV_RING] __attribute__((section(".dma"), aligned(4)));
static uint8_t tx[EV_TX_MAX] __attribute__((section(".dma"), aligned(4)));
static uint8_t scratch[EV_RESERVE];
static EvLink link;
static volatile uint32_t wraps;
static volatile bool fault, tx_drained;

/* Inspect with a debugger. No diagnostic text goes onto the protocol UART. */
volatile struct {
    uint32_t fatal, rx_half, rx_wrap, rx_error, tx_error, uart_error, last_uart_sr;
    uint32_t starts, restarts, cooldowns, snapshot_retries, polls, monitor_runs;
    uint32_t owner_free_words, monitor_free_words;
    EvStats stats;
} ev_health;

#ifdef EV_BL_ACTIVE_HIGH
/* PF9 only. Preload the latch before switching to push-pull output. */
__attribute__((noinline)) void ev_set_pf9(bool on) {
    RCC->AHB1ENR |= RCC_AHB1ENR_GPIOFEN;
    (void)RCC->AHB1ENR;
    GPIOF->BSRR = ev_bl_level(on) ? (1UL << 9) : (1UL << 25);
    GPIOF->OTYPER &= ~(1UL << 9);
    GPIOF->PUPDR &= ~(3UL << 18);
    GPIOF->MODER = (GPIOF->MODER & ~(3UL << 18)) | (1UL << 18);
}
#endif

void ev_fatal(unsigned line) {
    __disable_irq();
    ev_health.fatal = line;
    if (RCC->APB2ENR & RCC_APB2ENR_USART1EN) USART1->CR1 = 0;
    if (RCC->AHB1ENR & RCC_AHB1ENR_DMA2EN) {
        RX->CR &= ~DMA_SxCR_EN;
        TX->CR &= ~DMA_SxCR_EN;
    }
    for (;;) __WFI();
}

void vApplicationStackOverflowHook(TaskHandle_t task, char *name) {
    (void)task;
    (void)name;
    ev_fatal(__LINE__);
}
void vApplicationIdleHook(void) { __WFI(); }
void vApplicationGetIdleTaskMemory(StaticTask_t **tcb, StackType_t **stack, configSTACK_DEPTH_TYPE *n) {
    static StaticTask_t idle_tcb;
    static StackType_t idle_stack[configMINIMAL_STACK_SIZE];
    *tcb = &idle_tcb;
    *stack = idle_stack;
    *n = configMINIMAL_STACK_SIZE;
}

/* Only accessed from the owner. Its 1 ms polling also extends TIM2 past 2^32 us. */
static uint64_t now_us(void) {
    static uint32_t prev, hi;
    uint32_t current = TIM2->CNT;
    if (current < prev) ++hi;
    prev = current;
    return ((uint64_t)hi << 32) | current;
}

static void wake_owner(void) {
    BaseType_t wake = pdFALSE;
    vTaskNotifyGiveFromISR(owner, &wake);
    portYIELD_FROM_ISR(wake);
}

void DMA2_Stream2_IRQHandler(void) {
    uint32_t bits = DMA2->LISR & RX_FLAGS;
    DMA2->LIFCR = bits;
    if (bits & DMA_LISR_HTIF2) ++ev_health.rx_half;
    if (bits & DMA_LISR_TCIF2) {
        ++wraps;
        ++ev_health.rx_wrap;
    }
    if (bits & RX_ERRORS) {
        ++ev_health.rx_error;
        fault = true;
    }
    wake_owner();
}

void DMA2_Stream7_IRQHandler(void) {
    uint32_t bits = DMA2->HISR & TX_FLAGS;
    DMA2->HIFCR = bits;
    if (bits & TX_ERRORS) {
        ++ev_health.tx_error;
        fault = true;
    }
    if (bits & DMA_HISR_TCIF7) tx_drained = true;
    wake_owner();
}

void USART1_IRQHandler(void) {
    uint32_t status = USART1->SR;
    if (status & SERIAL_ERRORS) {
        USART1->CR3 &= ~USART_CR3_EIE;
        (void)USART1->DR;
        ev_health.last_uart_sr = status;
        ++ev_health.uart_error;
        fault = true;
        wake_owner();
    }
}

static void stop_io(void) {
    NVIC_DisableIRQ(DMA2_Stream2_IRQn);
    NVIC_DisableIRQ(DMA2_Stream7_IRQn);
    NVIC_DisableIRQ(USART1_IRQn);
    USART1->CR3 = 0;
    USART1->CR1 = 0;
    RX->CR &= ~DMA_SxCR_EN;
    TX->CR &= ~DMA_SxCR_EN;
    uint32_t start = TIM2->CNT;
    while ((RX->CR | TX->CR) & DMA_SxCR_EN)
        if ((uint32_t)(TIM2->CNT - start) >= 1000) ev_fatal(__LINE__);
    DMA2->LIFCR = RX_FLAGS;
    DMA2->HIFCR = TX_FLAGS;
    (void)USART1->SR;
    (void)USART1->DR;
}

static void start_io(void) {
    ev_reset(&link, now_us());
    ++ev_health.starts;
    wraps = 0;
    fault = tx_drained = false;
    USART1->BRR = (configCPU_CLOCK_HZ + 57600) / 115200;
    USART1->CR2 = 0;
    RX->CR = STREAM_BASE | DMA_SxCR_PL_1 | DMA_SxCR_CIRC | DMA_SxCR_HTIE;
    TX->CR = STREAM_BASE | DMA_SxCR_DIR_0;
    RX->FCR = TX->FCR = DMA_SxFCR_FEIE;
    RX->PAR = TX->PAR = (uint32_t)&USART1->DR;
    RX->M0AR = (uint32_t)ring;
    TX->M0AR = (uint32_t)tx;
    RX->NDTR = EV_RING;
    static const IRQn_Type irqs[] = {DMA2_Stream2_IRQn, DMA2_Stream7_IRQn, USART1_IRQn};
    for (unsigned i = 0; i < sizeof irqs / sizeof *irqs; ++i) {
        NVIC_ClearPendingIRQ(irqs[i]);
        NVIC_SetPriority(irqs[i], IO_PRIO);
        configASSERT(NVIC_GetPriority(irqs[i]) == IO_PRIO);
        NVIC_EnableIRQ(irqs[i]);
    }
    __DMB();
    RX->CR |= DMA_SxCR_EN;
    USART1->CR3 = USART_CR3_DMAR | USART_CR3_DMAT | USART_CR3_EIE;
    USART1->CR1 = USART_CR1_UE | USART_CR1_RE | USART_CR1_TE;
}

static bool position(uint32_t *out) {
    for (unsigned i = 0; i < 3; ++i) {
        taskENTER_CRITICAL();
        bool before = DMA2->LISR & DMA_LISR_TCIF2;
        unsigned remaining = RX->NDTR;
        bool after = DMA2->LISR & DMA_LISR_TCIF2;
        bool ok = ev_position(wraps, remaining, before, after, out);
        __DMB();
        taskEXIT_CRITICAL();
        if (ok) return true;
        ++ev_health.snapshot_retries;
    }
    return false;
}

static bool service(void) {
    ++ev_health.polls;
    uint64_t now = now_us();
    if (fault || !(RX->CR & DMA_SxCR_EN)) return false;
    /* A DMA transfer complete interrupt alone does not release an active slot. */
    if (tx_drained && (USART1->SR & USART_SR_TC) && !(TX->CR & DMA_SxCR_EN)) {
        tx_drained = false;
        ev_tx_done(&link);
    }
    if (!ev_tick(&link, now)) return false;
    uint32_t first, after;
    if (!position(&first) || !ev_copy(&link, ring, first, now, scratch)) return false;
    __DMB();
    if (!position(&after) || fault || !ev_commit(&link, first, after, now_us(), scratch)) return false;
    unsigned n = ev_tx_next(&link, tx, now_us());
    if (n) {
        taskENTER_CRITICAL();
        bool ok = !fault && !(TX->CR & DMA_SxCR_EN) && !(DMA2->LISR & RX_ERRORS)
                  && !(DMA2->HISR & TX_ERRORS) && !(USART1->SR & SERIAL_ERRORS);
        if (ok) {
#ifdef EV_BL_ACTIVE_HIGH
            if (link.bl_apply) ev_set_pf9(link.bl_on);
#endif
            TX->NDTR = n;
            __DMB();
            TX->CR |= DMA_SxCR_EN;
        }
        taskEXIT_CRITICAL();
        if (!ok) return false;
    }
    return true;
}

static void run_owner(void *arg) {
    (void)arg;
    stop_io();
    start_io();
    uint64_t since = now_us();
    unsigned attempts = 0;
    for (;;) {
        if (!service()) {
            stop_io();
            ++ev_health.restarts;
            if (now_us() - since >= 1000000) {
                attempts = 0;
                since = now_us();
            }
            if (++attempts >= 3) {
                ++ev_health.cooldowns;
                vTaskDelay(pdMS_TO_TICKS(100));
            }
            start_io();
        }
        /* Short frames can arrive without a half/full interrupt. */
        (void)ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(1));
    }
}

static void monitor(void *arg) {
    (void)arg;
    for (;;) {
        ev_health.owner_free_words = uxTaskGetStackHighWaterMark(owner);
        ev_health.monitor_free_words = uxTaskGetStackHighWaterMark(NULL);
        taskENTER_CRITICAL();
        ev_health.stats = link.stats;
        ++ev_health.monitor_runs;
        taskEXIT_CRITICAL();
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

void app(void) {
    configASSERT((RCC->CFGR & (RCC_CFGR_SWS | RCC_CFGR_HPRE | RCC_CFGR_PPRE1 | RCC_CFGR_PPRE2)) == 0);
    NVIC_SetPriorityGrouping(3);
    configASSERT(NVIC_GetPriorityGrouping() == 3);
#ifdef EV_BL_START_DARK
    ev_set_pf9(false);
#endif
    RCC->AHB1ENR |= RCC_AHB1ENR_GPIOAEN | RCC_AHB1ENR_DMA2EN;
    RCC->APB2ENR |= RCC_APB2ENR_USART1EN;
    RCC->APB1ENR |= RCC_APB1ENR_TIM2EN;
    (void)RCC->APB1ENR;
    TIM2->PSC = 15;
    TIM2->ARR = UINT32_MAX;
    TIM2->EGR = TIM_EGR_UG;
    TIM2->CR1 = TIM_CR1_CEN;
    GPIOA->AFR[1] = (GPIOA->AFR[1] & ~(0xffUL << 4)) | (0x77UL << 4);
    GPIOA->PUPDR = (GPIOA->PUPDR & ~(15UL << 18)) | (5UL << 18);
    GPIOA->MODER = (GPIOA->MODER & ~(15UL << 18)) | (10UL << 18);

    owner = xTaskCreateStatic(run_owner, "uart", OWNER_WORDS, NULL, 3, owner_stack, &owner_tcb);
    configASSERT(owner);
    TaskHandle_t watch = xTaskCreateStatic(monitor, "monitor", MONITOR_WORDS, NULL, 1,
                                           monitor_stack, &monitor_tcb);
    configASSERT(watch);
    vTaskStartScheduler();
    ev_fatal(__LINE__);
}
