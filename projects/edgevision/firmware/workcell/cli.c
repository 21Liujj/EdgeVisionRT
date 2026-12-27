/* Host-only utility. It never opens a serial device. */
#include "modbus_input.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

static int digit(unsigned char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int decode_hex(const char *text)
{
    uint8_t frame[256];
    size_t len = 0;
    int hi = -1;
    for (; *text; ++text) {
        const unsigned char c = (unsigned char)*text;
        if (isspace(c) && hi < 0) continue;
        const int value = digit(c);
        if (value < 0) goto bad_hex;
        if (hi < 0) {
            hi = value;
        } else {
            if (len == sizeof frame) {
                puts("{\"status\":\"BAD_LENGTH\"}");
                return 1;
            }
            frame[len++] = (uint8_t)((hi << 4) | value);
            hi = -1;
        }
    }
    if (hi >= 0 || len == 0) goto bad_hex;

    const modbus_input_result_t r = modbus_input_decode(frame, len);
    static const char *const names[] = {
        [MODBUS_INPUT_BAD_ARGUMENT] = "BAD_ARGUMENT",
        [MODBUS_INPUT_BAD_LENGTH] = "BAD_LENGTH",
        [MODBUS_INPUT_BAD_CRC] = "BAD_CRC",
        [MODBUS_INPUT_BAD_ADDRESS] = "BAD_ADDRESS",
        [MODBUS_INPUT_BAD_FUNCTION] = "BAD_FUNCTION",
        [MODBUS_INPUT_BAD_PRESENCE] = "BAD_PRESENCE",
        [MODBUS_INPUT_BAD_EXCEPTION] = "BAD_EXCEPTION"
    };
    if (r.status == MODBUS_INPUT_OK) {
        printf("{\"status\":\"OK\",\"presence\":%u,\"sample_counter\":%u,\"fault_code\":%u}\n",
               (unsigned)r.presence, (unsigned)r.sample_counter, (unsigned)r.fault_code);
        return 0;
    }
    if (r.status == MODBUS_INPUT_EXCEPTION) {
        printf("{\"status\":\"EXCEPTION\",\"exception_code\":%u}\n", (unsigned)r.exception_code);
    } else {
        printf("{\"status\":\"%s\"}\n", names[r.status]);
    }
    return 1;

bad_hex:
    puts("{\"status\":\"BAD_HEX\"}");
    return 2;
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "request") == 0) {
        uint8_t request[MODBUS_INPUT_REQUEST_SIZE];
        const size_t n = modbus_input_request(request, sizeof request);
        if (n != sizeof request) return 1;
        for (size_t i = 0; i < n; ++i) printf("%02x", (unsigned)request[i]);
        putchar('\n');
        return 0;
    }
    if (argc == 3 && strcmp(argv[1], "decode") == 0) return decode_hex(argv[2]);
    fprintf(stderr, "Usage: %s request | decode HEX\n", argv[0]);
    return 2;
}
