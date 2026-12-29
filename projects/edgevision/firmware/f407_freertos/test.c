/* Host only. Each input line is one virtual DMA packet at a time in us. */
#include "link.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static uint8_t ring[EV_RING], scratch[EV_RESERVE], tx[EV_TX_MAX];

static void faults(void) {
    EvLink s = {0};
#ifdef EV_BL_ACTIVE_HIGH
    assert(ev_bl_level(true) == EV_BL_ACTIVE_HIGH && ev_bl_level(false) != EV_BL_ACTIVE_HIGH);
#endif
    uint32_t pos;
    assert(!ev_position(0, 0, false, false, &pos));
    assert(!ev_position(0, EV_RING + 1, false, false, &pos));
    assert(!ev_position(0, 4, false, true, &pos));
    assert(ev_position(1, EV_RING - 1, true, true, &pos) && pos == 2 * EV_RING + 1);
    assert(ev_position(2, EV_RING - 1, false, false, &pos) && pos == 2 * EV_RING + 1);
    for (unsigned i = 0; i < EV_RING; ++i) ring[i] = (uint8_t)i;
    /* Every start offset, including counter rollover. */
    for (unsigned i = 0; i < EV_RING; ++i) {
        s.cursor = UINT32_MAX - i;
        uint32_t end = s.cursor + EV_RESERVE;
        /* NDTR alone cannot distinguish one full lap from no new data. */
        uint32_t full = s.cursor + EV_RING;
        assert((full - s.cursor) % EV_RING == 0);
        assert(!ev_copy(&s, ring, full, i, scratch));
        assert(ev_copy(&s, ring, end, i, scratch));
        for (unsigned j = 0; j < EV_RESERVE; ++j) assert(scratch[j] == (uint8_t)(s.cursor+j));
        assert(ev_commit(&s, end, end + EV_RESERVE - 1, i, scratch));
        assert(s.cursor == end);
    }
    assert(!ev_copy(&s, ring, s.cursor + EV_RESERVE + 1, 1500, scratch));
    assert(!ev_copy(&s, ring, s.cursor + EV_RING, 1501, scratch));
    assert(!ev_copy(&s, ring, s.cursor, EV_POLL_LIMIT_US + 1023, scratch));
    assert(s.stats.rx_overrun == EV_RING + 2 && s.stats.rx_late == 1);
    assert(!ev_commit(&s, s.cursor + 1, s.cursor + 1 + EV_RESERVE, 1502, scratch));
    assert(!ev_commit(&s, s.cursor + 1, s.cursor, 1503, scratch));
    assert(!ev_commit(&s, s.cursor + 1, s.cursor + 1, EV_POLL_LIMIT_US + 1023, scratch));
    assert(s.stats.copy_unsafe == 3);
    ev_reset(&s, 50000);
    assert(ev_tx_next(&s, tx, 50000) == 32);
    assert(!ev_tx_next(&s, tx, 50001));
    assert(ev_tick(&s, 50000 + EV_TX_LIMIT_US - 1));
    assert(!ev_tick(&s, 50000 + EV_TX_LIMIT_US));
    s.sid = 11;
    s.ack_pending = true;
    s.count = EV_PENDING;
    s.used = 10;
    ev_reset(&s, 70001);
    assert(s.stats.tx_timeout == 1 && s.stats.tx_cancelled == 2 + EV_PENDING);
    assert(!s.busy && !s.count && !s.sid && !s.used && !s.ack_pending);
    assert(ev_tx_next(&s, tx, 70002) == 32);
    ev_tx_done(&s);
    ev_tx_done(&s);
    assert(s.stats.tx_done == 1);
    assert(ev_tx_next(&s, tx, 70003) == 0);
}

int main(void) {
    faults();
    EvLink s = {0};
    char line[2*EV_RESERVE + 64];
    uint64_t last = 0;
    unsigned light_changes = 0, levels = 0;
    while (fgets(line, sizeof line, stdin)) {
        uint64_t now;
        int at = 0;
        if (sscanf(line, "%" SCNu64 " %n", &now, &at) != 1 || now < last) return 2;
        /* The fixture drains the previous TX before the next line. */
        ev_tx_done(&s);
        while (now - last > 10000) {
            last += 10000;
            if (!ev_tick(&s, last) || !ev_copy(&s, ring, s.cursor, last, scratch)) return 3;
        }
        last = now;
        if (!ev_tick(&s, now)) return 4;
        unsigned n = 0, b;
        while (sscanf(line+at, "%2x", &b) == 1) {
            if (n >= EV_RESERVE) return 5;
            ring[(s.cursor + n++) % EV_RING] = (uint8_t)b;
            at += 2;
        }
        uint32_t end = s.cursor + n;
        if (!ev_copy(&s, ring, end, now, scratch) || !ev_commit(&s, end, end, now, scratch)) return 6;
        n = ev_tx_next(&s, tx, now);
#ifdef EV_BL_ACTIVE_HIGH
        if (s.bl_apply) {
            ++light_changes;
            levels = (levels << 1) | ev_bl_level(s.bl_on);
        }
#endif
        for (unsigned i = 0; i < n; ++i) printf("%02x", tx[i]);
        puts(n ? "" : "-");
    }
    printf("{\"light_changes\":%u,\"levels\":%u,\"frames\":%u,\"crc\":%u,\"bad_header\":%u,\"partial\":%u,"
           "\"unsupported\":%u,\"stale\":%u,\"duplicate\":%u,\"sessions\":%u,"
           "\"lease_expired\":%u,\"tx_full\":%u}\n",
           light_changes, levels, s.stats.frames, s.stats.crc, s.stats.bad_header, s.stats.partial,
           s.stats.unsupported, s.stats.stale, s.stats.duplicate, s.stats.sessions,
           s.stats.lease_expired, s.stats.tx_full);
    return 0;
}
