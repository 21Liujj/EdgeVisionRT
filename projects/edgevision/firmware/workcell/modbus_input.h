#ifndef EDGEVISION_WORKCELL_MODBUS_INPUT_H
#define EDGEVISION_WORKCELL_MODBUS_INPUT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bench proposal only: unit 1, FC04, input offsets 0..2. */
enum {
    MODBUS_INPUT_REQUEST_SIZE = 8,
    MODBUS_INPUT_RESPONSE_SIZE = 11,
    MODBUS_INPUT_EXCEPTION_SIZE = 5
};

typedef enum {
    MODBUS_INPUT_OK = 0,
    MODBUS_INPUT_BAD_ARGUMENT,
    MODBUS_INPUT_BAD_LENGTH,
    MODBUS_INPUT_BAD_CRC,
    MODBUS_INPUT_BAD_ADDRESS,
    MODBUS_INPUT_BAD_FUNCTION,
    MODBUS_INPUT_BAD_PRESENCE,
    MODBUS_INPUT_BAD_EXCEPTION,
    MODBUS_INPUT_EXCEPTION
} modbus_input_status_t;

typedef struct {
    modbus_input_status_t status;
    uint8_t exception_code;   /* Valid only for MODBUS_INPUT_EXCEPTION. */
    uint16_t presence;        /* The three registers are valid only for MODBUS_INPUT_OK. */
    uint16_t sample_counter;
    uint16_t fault_code;      /* Nonzero = valid frame reporting a device fault. */
} modbus_input_result_t;

/* Supply len readable bytes. The CRC is transmitted low byte first. */
uint16_t modbus_input_crc16(const uint8_t *data, size_t len);

/* Returns 8 on success, 0 on null/short buffer without writing any bytes. */
size_t modbus_input_request(uint8_t *dst, size_t capacity);

/* One complete RTU response, including address and CRC. No UART or clock access. */
modbus_input_result_t modbus_input_decode(const uint8_t *adu, size_t len);

#ifdef __cplusplus
}
#endif
#endif
