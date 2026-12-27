#include "can_heartbeat.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); \
        return 1; \
    } \
    ++checks; \
} while (0)

/* Independent expected wire bytes, including sequence and tick rollover. */
static const struct {
    can_heartbeat_t beat;
    uint8_t expected[8];
} vectors[] = {
    {{253, 7, CAN_HEARTBEAT_STARTING, 0, 0xfffffed4u}, {253, 7, 0, 0, 0xd4, 0xfe, 0xff, 0xff}},
    {{254, 7, CAN_HEARTBEAT_READY, 0, 0xffffff38u},    {254, 7, 1, 0, 0x38, 0xff, 0xff, 0xff}},
    {{255, 7, CAN_HEARTBEAT_READY, 0, 0xffffff9cu},    {255, 7, 1, 0, 0x9c, 0xff, 0xff, 0xff}},
    {{0, 7, CAN_HEARTBEAT_READY, 0, 0},                {0, 7, 1, 0, 0, 0, 0, 0}},
    {{1, 7, CAN_HEARTBEAT_FAULT, 42, 100},             {1, 7, 2, 42, 100, 0, 0, 0}},
    {{0, 8, CAN_HEARTBEAT_STARTING, 0, 0},             {0, 8, 0, 0, 0, 0, 0, 0}},
    {{1, 8, CAN_HEARTBEAT_READY, 0, 100},              {1, 8, 1, 0, 100, 0, 0, 0}},
    {{2, 8, CAN_HEARTBEAT_READY, 0, 200},              {2, 8, 1, 0, 200, 0, 0, 0}}
};

static void print_vector(unsigned at_ms, const can_heartbeat_t *b, const uint8_t *data)
{
    printf("{\"at_ms\":%u,\"can_id\":%u,\"dlc\":%u,\"data\":\"", at_ms,
           (unsigned)CAN_HEARTBEAT_ID, (unsigned)CAN_HEARTBEAT_DLC);
    for (size_t i = 0; i < CAN_HEARTBEAT_DLC; ++i) printf("%02x", (unsigned)data[i]);
    printf("\",\"seq\":%" PRIu32 ",\"generation\":%" PRIu32 ",\"status\":%" PRIu32
           ",\"fault\":%" PRIu32 ",\"tick_ms\":%" PRIu32 "}\n",
           b->seq, b->generation, b->status, b->fault, b->tick_ms);
}

int main(int argc, char **argv)
{
    const int emit = argc == 2 && strcmp(argv[1], "--vectors") == 0;
    if (argc != 1 && !emit) {
        fprintf(stderr, "Usage: %s [--vectors]\n", argv[0]);
        return 2;
    }
    unsigned checks = 0;
    uint8_t frame[CAN_HEARTBEAT_DLC + 1];
    memset(frame, 0xa5, sizeof frame);
    CHECK(CAN_HEARTBEAT_ID == 385 && CAN_HEARTBEAT_DLC == 8);
    CHECK(can_heartbeat_pack(NULL, 8, &vectors[0].beat) == 0);
    CHECK(can_heartbeat_pack(frame, 8, NULL) == 0);
    CHECK(can_heartbeat_pack(frame, 7, &vectors[0].beat) == 0);
    static const can_heartbeat_t invalid[] = {
        {256, 0, 0, 0, 0}, {0, 256, 1, 0, 0}, {0, 0, 3, 0, 0}, {0, 0, 2, 256, 0},
        {1, 1, 0, 1, 0}, {1, 1, 1, 1, 0}, {1, 1, 2, 0, 0}
    };
    for (size_t i = 0; i < sizeof invalid / sizeof invalid[0]; ++i) {
        CHECK(can_heartbeat_pack(frame, sizeof frame, &invalid[i]) == 0);
    }
    for (size_t i = 0; i < sizeof frame; ++i) CHECK(frame[i] == 0xa5);

    const can_heartbeat_t example = {254, 7, CAN_HEARTBEAT_FAULT, 42, 0x12345678u};
    const uint8_t expected[] = {0xfe, 7, 2, 0x2a, 0x78, 0x56, 0x34, 0x12};
    CHECK(can_heartbeat_pack(frame, sizeof frame, &example) == 8);
    CHECK(memcmp(frame, expected, sizeof expected) == 0 && frame[8] == 0xa5);
    const can_heartbeat_t maximum = {255, 255, CAN_HEARTBEAT_FAULT, 255, UINT32_MAX};
    CHECK(can_heartbeat_pack(frame, 8, &maximum) == 8);
    for (size_t i = 0; i < 8; ++i) CHECK(frame[i] == (i == 2 ? 2 : 255));
    for (size_t i = 0; i < sizeof vectors / sizeof vectors[0]; ++i) {
        CHECK(can_heartbeat_pack(frame, 8, &vectors[i].beat) == 8);
        CHECK(memcmp(frame, vectors[i].expected, 8) == 0 && frame[8] == 0xa5);
        if (emit) print_vector((unsigned)i * 100u, &vectors[i].beat, frame);
    }
    if (!emit) printf("can_heartbeat: %u checks passed\n", checks);
    return 0;
}
