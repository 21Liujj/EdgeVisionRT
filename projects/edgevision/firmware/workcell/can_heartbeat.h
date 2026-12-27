#ifndef EDGEVISION_WORKCELL_CAN_HEARTBEAT_H
#define EDGEVISION_WORKCELL_CAN_HEARTBEAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Isolated bench assignment: classic CAN, standard data frame, no flags. */
enum {
    CAN_HEARTBEAT_ID = 0x181,
    CAN_HEARTBEAT_DLC = 8,
    CAN_HEARTBEAT_STARTING = 0,
    CAN_HEARTBEAT_READY = 1,
    CAN_HEARTBEAT_FAULT = 2
};

/* Wide inputs allow rejecting out-of-range octets before narrowing.
   Never copy this structure onto the wire. */
typedef struct {
    uint32_t seq;
    uint32_t generation;
    uint32_t status;
    uint32_t fault;
    uint32_t tick_ms;
} can_heartbeat_t;

/* Returns 8 on success or 0 without modifying dst. No I/O or internal state. */
size_t can_heartbeat_pack(uint8_t *dst, size_t capacity, const can_heartbeat_t *beat);

#ifdef __cplusplus
}
#endif
#endif
