#ifndef EV_F407_FREERTOS_CONFIG_H
#define EV_F407_FREERTOS_CONFIG_H

#define configCPU_CLOCK_HZ                      16000000UL
#define configTICK_RATE_HZ                      1000U
#define configMAX_PRIORITIES                    4
#define configMINIMAL_STACK_SIZE                192
#define configMAX_TASK_NAME_LEN                 12
#define configUSE_PREEMPTION                    1
#define configUSE_TIME_SLICING                  0
#define configUSE_IDLE_HOOK                     1
#define configUSE_TICK_HOOK                     0
#define configUSE_16_BIT_TICKS                  0
#define configUSE_TIMERS                        0
#define configUSE_TASK_NOTIFICATIONS            1
#define configUSE_MUTEXES                       0
#define configCHECK_FOR_STACK_OVERFLOW          2
#define configSUPPORT_STATIC_ALLOCATION         1
#define configSUPPORT_DYNAMIC_ALLOCATION        0
#define configKERNEL_PROVIDED_STATIC_MEMORY     0
#define configMAX_SYSCALL_INTERRUPT_PRIORITY    0x50U
#define configKERNEL_INTERRUPT_PRIORITY         0xf0U
#define INCLUDE_uxTaskGetStackHighWaterMark     1
#define INCLUDE_vTaskDelay                      1

void ev_fatal(unsigned line) __attribute__((noreturn));
#define configASSERT(x) do { if (!(x)) ev_fatal(__LINE__); } while (0)
#define vPortSVCHandler SVC_Handler
#define xPortPendSVHandler PendSV_Handler
#define xPortSysTickHandler SysTick_Handler

#endif
