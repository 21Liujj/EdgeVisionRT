#include "modbus_input.h"

enum { UNIT = 1, READ_INPUT = 0x04, REGISTER_COUNT = 3 };

uint16_t modbus_input_crc16(const uint8_t *data, size_t len)
{
    uint16_t crc = 0xffffu;
    if (data == NULL && len != 0u) {
        return 0u;
    }
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (unsigned bit = 0; bit < 8; ++bit) {
            crc = (uint16_t)((crc >> 1) ^ ((crc & 1u) ? 0xa001u : 0u));
        }
    }
    return crc;
}

size_t modbus_input_request(uint8_t *dst, size_t capacity)
{
    if (dst == NULL || capacity < MODBUS_INPUT_REQUEST_SIZE) {
        return 0u;
    }
    dst[0] = UNIT;
    dst[1] = READ_INPUT;
    dst[2] = 0;
    dst[3] = 0;
    dst[4] = 0;
    dst[5] = REGISTER_COUNT;
    const uint16_t crc = modbus_input_crc16(dst, 6);
    dst[6] = (uint8_t)crc;
    dst[7] = (uint8_t)(crc >> 8);
    return MODBUS_INPUT_REQUEST_SIZE;
}

static uint16_t register_be(const uint8_t *p)
{
    return (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}

modbus_input_result_t modbus_input_decode(const uint8_t *adu, size_t len)
{
    modbus_input_result_t result = {0};
    if (adu == NULL) {
        result.status = MODBUS_INPUT_BAD_ARGUMENT;
    } else if (len != MODBUS_INPUT_RESPONSE_SIZE && len != MODBUS_INPUT_EXCEPTION_SIZE) {
        result.status = MODBUS_INPUT_BAD_LENGTH;
    } else if (modbus_input_crc16(adu, len - 2) !=
               (uint16_t)(adu[len - 2] | ((uint16_t)adu[len - 1] << 8))) {
        result.status = MODBUS_INPUT_BAD_CRC;
    } else if (adu[0] != UNIT) {
        result.status = MODBUS_INPUT_BAD_ADDRESS;
    } else if (adu[1] == (READ_INPUT | 0x80u)) {
        if (len != MODBUS_INPUT_EXCEPTION_SIZE) {
            result.status = MODBUS_INPUT_BAD_LENGTH;
        } else if (adu[2] == 0u) {
            result.status = MODBUS_INPUT_BAD_EXCEPTION;
        } else {
            result.status = MODBUS_INPUT_EXCEPTION;
            result.exception_code = adu[2];
        }
    } else if (adu[1] != READ_INPUT) {
        result.status = MODBUS_INPUT_BAD_FUNCTION;
    } else if (len != MODBUS_INPUT_RESPONSE_SIZE || adu[2] != 2 * REGISTER_COUNT) {
        result.status = MODBUS_INPUT_BAD_LENGTH;
    } else if (register_be(adu + 3) > 1u) {
        result.status = MODBUS_INPUT_BAD_PRESENCE;
    } else {
        result.status = MODBUS_INPUT_OK;
        result.presence = register_be(adu + 3);
        result.sample_counter = register_be(adu + 5);
        result.fault_code = register_be(adu + 7);
    }
    return result;
}
