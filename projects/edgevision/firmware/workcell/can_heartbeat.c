#include "can_heartbeat.h"

size_t can_heartbeat_pack(uint8_t *dst, size_t capacity, const can_heartbeat_t *beat)
{
    if (dst == NULL || beat == NULL || capacity < CAN_HEARTBEAT_DLC) {
        return 0;
    }
    if (beat->seq > UINT8_MAX || beat->generation > UINT8_MAX ||
        beat->status > CAN_HEARTBEAT_FAULT || beat->fault > UINT8_MAX ||
        ((beat->status == CAN_HEARTBEAT_FAULT) != (beat->fault != 0u))) {
        return 0;
    }
    dst[0] = (uint8_t)beat->seq;
    dst[1] = (uint8_t)beat->generation;
    dst[2] = (uint8_t)beat->status;
    dst[3] = (uint8_t)beat->fault;
    dst[4] = (uint8_t)beat->tick_ms;
    dst[5] = (uint8_t)(beat->tick_ms >> 8);
    dst[6] = (uint8_t)(beat->tick_ms >> 16);
    dst[7] = (uint8_t)(beat->tick_ms >> 24);
    return CAN_HEARTBEAT_DLC;
}
