#include "stm32f407xx.h"
#include "FreeRTOSConfig.h"

extern unsigned _stack_top, _data_image, _data_start, _data_end, _zero_start, _zero_end;
extern void app(void), SVC_Handler(void), PendSV_Handler(void), SysTick_Handler(void);
extern void USART1_IRQHandler(void), DMA2_Stream2_IRQHandler(void), DMA2_Stream7_IRQHandler(void);
static void unexpected(void) { ev_fatal(0x10000U | __get_IPSR()); }
void Reset_Handler(void);

typedef void (*Handler)(void);
__attribute__((section(".vectors"), used))
const Handler table[16 + 82] = {
    [0] = (Handler)&_stack_top,
    [1] = Reset_Handler,
    [2 ... 10] = unexpected,
    [11] = SVC_Handler,
    [12 ... 13] = unexpected,
    [14] = PendSV_Handler,
    [15] = SysTick_Handler,
    [16 ... 52] = unexpected,
    [16 + USART1_IRQn] = USART1_IRQHandler,
    [54 ... 73] = unexpected,
    [16 + DMA2_Stream2_IRQn] = DMA2_Stream2_IRQHandler,
    [75 ... 85] = unexpected,
    [16 + DMA2_Stream7_IRQn] = DMA2_Stream7_IRQHandler,
    [87 ... 97] = unexpected
};

void Reset_Handler(void) {
    __disable_irq();
    SCB->VTOR = (uint32_t)table;
    SCB->CPACR |= 0xfUL << 20;
    __DSB();
    __ISB();
    unsigned *src = &_data_image;
    for (unsigned *dst = &_data_start; dst < &_data_end;) *dst++ = *src++;
    for (unsigned *dst = &_zero_start; dst < &_zero_end;) *dst++ = 0;
    app();
    ev_fatal(__LINE__);
}
