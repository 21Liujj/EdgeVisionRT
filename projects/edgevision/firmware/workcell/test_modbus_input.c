#include "modbus_input.h"

#include <stdio.h>
#include <string.h>

/* Do not disable checks when the host builds with -DNDEBUG. */
#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); \
        return 1; \
    } \
    ++checks; \
} while (0)

static int rejected(const uint8_t *data, size_t n, modbus_input_status_t reason)
{
    const modbus_input_result_t r = modbus_input_decode(data, n);
    return r.status == reason && r.exception_code == 0 && r.presence == 0 &&
           r.sample_counter == 0 && r.fault_code == 0;
}

int main(void)
{
    unsigned checks = 0;
    /* Fixed wire vectors. CRC bytes are not produced by the decoder under test. */
    static const uint8_t request[]  = {1, 4, 0, 0, 0, 3, 0xb0, 0x0b};
    static const uint8_t good[]     = {1, 4, 6, 0, 1, 0x12, 0x34, 0, 0, 0x19, 0xe5};
    static const uint8_t fault[]    = {1, 4, 6, 0, 1, 0xff, 0xff, 0xab, 0xcd, 0xe3, 0xd2};
    static const uint8_t empty[]    = {1, 4, 6, 0, 0, 0, 0, 0, 0, 0x60, 0x93};
    static const uint8_t bad_bool[] = {1, 4, 6, 0, 2, 0, 1, 0, 0, 0x48, 0x93};
    static const uint8_t station[]  = {2, 4, 6, 0, 1, 0x12, 0x34, 0, 0, 0x0d, 0x15};
    static const uint8_t holding[]  = {1, 3, 6, 0, 1, 0x12, 0x34, 0, 0, 0x58, 0x03};
    static const uint8_t count[]    = {1, 4, 5, 0, 1, 0x12, 0x34, 0, 0, 0x2a, 0xe5};
    static const uint8_t except[]   = {1, 0x84, 2, 0xc2, 0xc1};
    static const uint8_t no_error[] = {1, 0x84, 0, 0x43, 0x00};
    /* FC04 example PDU from the Modbus application specification, section 6.4.
       Add unit 1 and RTU CRC. Reading one register is outside this bench map. */
    static const uint8_t one_req[]  = {1, 4, 0, 8, 0, 1, 0xb0, 0x08};
    static const uint8_t one_reg[]  = {1, 4, 2, 0, 10, 0x39, 0x37};

    CHECK(modbus_input_crc16((const uint8_t *)"123456789", 9) == 0x4b37u);
    CHECK(modbus_input_crc16(NULL, 0) == 0xffffu);
    CHECK(modbus_input_crc16(one_req, sizeof one_req) == 0);
    CHECK(modbus_input_crc16(one_reg, sizeof one_reg) == 0);
    CHECK(modbus_input_crc16(good, sizeof good - 2) == 0xe519u);

    uint8_t tx[MODBUS_INPUT_REQUEST_SIZE + 1];
    memset(tx, 0xa5, sizeof tx);
    CHECK(modbus_input_request(NULL, sizeof tx) == 0);
    CHECK(modbus_input_request(tx, MODBUS_INPUT_REQUEST_SIZE - 1) == 0);
    for (size_t i = 0; i < sizeof tx; ++i) CHECK(tx[i] == 0xa5);
    CHECK(modbus_input_request(tx, sizeof tx) == sizeof request);
    CHECK(memcmp(tx, request, sizeof request) == 0);
    CHECK(tx[sizeof request] == 0xa5);

    modbus_input_result_t r = modbus_input_decode(good, sizeof good);
    CHECK(r.status == MODBUS_INPUT_OK && r.exception_code == 0);
    CHECK(r.presence == 1 && r.sample_counter == 4660 && r.fault_code == 0);
    r = modbus_input_decode(fault, sizeof fault);
    CHECK(r.status == MODBUS_INPUT_OK && r.presence == 1);
    CHECK(r.sample_counter == 65535 && r.fault_code == 0xabcdu);
    r = modbus_input_decode(empty, sizeof empty);
    CHECK(r.status == MODBUS_INPUT_OK && r.presence == 0 && r.sample_counter == 0 && r.fault_code == 0);
    r = modbus_input_decode(except, sizeof except);
    CHECK(r.status == MODBUS_INPUT_EXCEPTION && r.exception_code == 2);
    CHECK(r.presence == 0 && r.sample_counter == 0 && r.fault_code == 0);
    CHECK(rejected(no_error, sizeof no_error, MODBUS_INPUT_BAD_EXCEPTION));
    CHECK(rejected(station, sizeof station, MODBUS_INPUT_BAD_ADDRESS));
    CHECK(rejected(holding, sizeof holding, MODBUS_INPUT_BAD_FUNCTION));
    CHECK(rejected(count, sizeof count, MODBUS_INPUT_BAD_LENGTH));
    CHECK(rejected(bad_bool, sizeof bad_bool, MODBUS_INPUT_BAD_PRESENCE));
    CHECK(rejected(one_reg, sizeof one_reg, MODBUS_INPUT_BAD_LENGTH));
    CHECK(rejected(request, sizeof request, MODBUS_INPUT_BAD_LENGTH));
    CHECK(rejected(NULL, sizeof good, MODBUS_INPUT_BAD_ARGUMENT));

    for (size_t n = 0; n < sizeof good; ++n) {
        CHECK(modbus_input_decode(good, n).status != MODBUS_INPUT_OK);
    }
    uint8_t joined[2 * sizeof good];
    memcpy(joined, good, sizeof good);
    memcpy(joined + sizeof good, good, sizeof good);
    CHECK(rejected(joined, sizeof joined, MODBUS_INPUT_BAD_LENGTH));
    CHECK(rejected(joined, sizeof good + 1, MODBUS_INPUT_BAD_LENGTH));

    /* Flip each individual bit in both frame types, including both CRC bytes. */
    const uint8_t *const vectors[] = {good, except};
    const size_t lengths[] = {sizeof good, sizeof except};
    for (size_t i = 0; i < 2; ++i) {
        uint8_t mutated[sizeof good];
        for (size_t bit = 0; bit < lengths[i] * 8; ++bit) {
            memcpy(mutated, vectors[i], lengths[i]);
            mutated[bit / 8] ^= (uint8_t)(1u << (bit % 8));
            CHECK(rejected(mutated, lengths[i], MODBUS_INPUT_BAD_CRC));
        }
    }
    printf("modbus_input: %u checks passed\n", checks);
    return 0;
}
