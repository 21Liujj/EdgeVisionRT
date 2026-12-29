#include "link.h"
#include <string.h>

enum { HELLO = 1, SET_SESSION = 2, ACK = 4, TIME_REQUEST = 33, TIME_RESPONSE = 34,
       LAB_BACKLIGHT = 0x40 };

static uint32_t get32(const uint8_t *p) {
    return p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static void put(uint8_t *p, uint64_t x, unsigned n) {
    for (unsigned i = 0; i < n; ++i, x >>= 8) p[i] = (uint8_t)x;
}

static uint16_t crc(const uint8_t *p, unsigned n) {
    uint16_t c = 0xffff;
    while (n--) {
        c ^= (uint16_t)*p++ << 8;
        for (unsigned b = 0; b < 8; ++b)
            c = (uint16_t)((c << 1) ^ ((c & 0x8000) ? 0x1021 : 0));
    }
    return c;
}

static void frame(uint8_t *p, uint8_t type, uint32_t seq, uint32_t sid,
                  uint64_t now, unsigned n) {
    p[0] = 0xa5; p[1] = 0x5a; p[2] = 1; p[3] = type;
    put(p + 4, n, 2);
    put(p + 6, seq, 4);
    put(p + 10, sid, 4);
    put(p + 14, now, 8);
    put(p + 22 + n, crc(p + 2, 20 + n), 2);
}

static void cancel(EvLink *s) {
    s->stats.tx_cancelled += s->count + s->ack_pending + s->busy;
#ifdef EV_BL_ACTIVE_HIGH
    s->stats.tx_cancelled += s->bl_pending;
    s->confirming = s->confirmed = s->bl_pending = s->bl_apply = false;
#endif
    s->count = s->head = s->used = 0;
    s->sid = s->seq = 0;
    s->ack_pending = s->busy = s->have_seq = false;
    s->next_hello = 0;
}

void ev_reset(EvLink *s, uint64_t now) {
    cancel(s);
    s->cursor = 0;
    s->last_poll = now;
    ++s->stats.resets;
}

bool ev_tick(EvLink *s, uint64_t now) {
    if (s->busy && now - s->tx_start >= EV_TX_LIMIT_US) {
        ++s->stats.tx_timeout;
        return false;
    }
    if (s->used && now - s->partial_since >= 200000) {
        ++s->stats.partial;
        s->used = 0;
    }
    if (s->sid && now - s->last_host >= 3000000) {
        ++s->stats.lease_expired;
        if (s->busy) return false;
        cancel(s);
    }
    return true;
}

static void command(EvLink *s, const uint8_t *p, uint64_t now) {
    uint32_t seq = get32(p + 6), sid = get32(p + 10);
    ++s->stats.frames;
    if (p[3] == SET_SESSION) {
        if (seq || !sid || (s->sid && s->sid != sid)) {
            ++s->stats.stale;
            return;
        }
        if (!s->sid) {
            ++s->stats.sessions;
            s->sid = sid;
            s->seq = 1;
            s->ack[22] = SET_SESSION;
            memset(s->ack + 23, 0, 5);
            frame(s->ack, ACK, 0, sid, now, 6);
        } else {
            ++s->stats.duplicate;
        }
        s->ack_pending = true;
        s->last_host = now;
        return;
    }
    if (p[3] != TIME_REQUEST
#ifdef EV_BL_ACTIVE_HIGH
        && p[3] != LAB_BACKLIGHT
#endif
        ) {
        ++s->stats.unsupported;
        return;
    }
    if (!sid || sid != s->sid) {
        ++s->stats.stale;
        return;
    }
    uint32_t delta = seq - s->last_seq;
    if (s->have_seq && (!delta || delta >= 0x80000000u)) {
        ++s->stats.duplicate;
        return;
    }
#ifdef EV_BL_ACTIVE_HIGH
    if (p[3] == LAB_BACKLIGHT) {
        if (!s->confirmed || p[4] != 1 || p[5] || p[22] > 1 || s->bl_pending) {
            ++s->stats.unsupported;
            return;
        }
        s->last_host = now;
        s->last_seq = seq;
        s->have_seq = true;
        s->bl_pending = true;
        s->bl_seq = seq;
        s->bl_on = p[22] != 0;
        return;
    }
#endif
    if (s->count == EV_PENDING) {
        ++s->stats.tx_full;
        return;
    }
    s->last_host = now;
    s->last_seq = seq;
    s->have_seq = true;
    s->queue[(s->head + s->count) % EV_PENDING] = (EvTime){now, get32(p + 22)};
    ++s->count;
}

static void discard(EvLink *s, unsigned n, uint64_t now) {
    s->used -= n;
    memmove(s->parser, s->parser + n, s->used);
    s->partial_since = now;
}

void ev_feed(EvLink *s, const uint8_t *bytes, unsigned n, uint64_t now) {
    uint8_t *p = s->parser;
    while (n--) {
        if (!s->used) s->partial_since = now;
        p[s->used++] = *bytes++;
        while (s->used) {
            if (p[0] != 0xa5 || (s->used > 1 && p[1] != 0x5a)) {
                discard(s, 1, now);
                continue;
            }
            if (s->used < 6) break;
            unsigned len = p[4] | (unsigned)p[5] << 8;
            if (p[2] != 1 || len > 256 || (p[3] == SET_SESSION && len)
                || (p[3] == TIME_REQUEST && len != 4)) {
                ++s->stats.bad_header;
                discard(s, 1, now);
                continue;
            }
            if (s->used < len + 24) break;
            if (crc(p + 2, len + 20) != (p[len + 22] | p[len + 23] << 8)) {
                ++s->stats.crc;
                discard(s, 1, now);
                continue;
            }
            command(s, p, now);
            discard(s, len + 24, now);
        }
    }
}

unsigned ev_tx_next(EvLink *s, uint8_t out[EV_TX_MAX], uint64_t now) {
    if (s->busy) return 0;
    unsigned n;
    if (s->ack_pending) {
        n = sizeof s->ack;
        memcpy(out, s->ack, n);
        s->ack_pending = false;
#ifdef EV_BL_ACTIVE_HIGH
        s->confirming = true;
    } else if (s->bl_pending) {
        out[22] = LAB_BACKLIGHT;
        out[23] = 0;
        put(out + 24, s->bl_seq, 4);
        frame(out, ACK, s->seq++, s->sid, now, 6);
        s->bl_pending = false;
        s->bl_apply = true;
        n = 30;
#endif
    } else if (s->count) {
        EvTime t = s->queue[s->head];
        s->head = (s->head + 1) % EV_PENDING;
        --s->count;
        put(out + 22, t.id, 4);
        put(out + 26, t.received, 8);
        put(out + 34, now, 8);
        frame(out, TIME_RESPONSE, s->seq++, s->sid, now, 20);
        n = 44;
    } else if (!s->sid && now >= s->next_hello) {
        /* Lab identity 0.1. Do not advertise FW1.11 sensors or actuators. */
        put(out + 22, 0, 2);
        put(out + 24, 1, 2);
        put(out + 26, 0, 4);
        frame(out, HELLO, s->seq++, 0, now, 8);
        s->next_hello = now + 1000000;
        n = 32;
    } else return 0;
    s->tx_start = now;
    s->busy = true;
    return n;
}

void ev_tx_done(EvLink *s) {
#ifdef EV_BL_ACTIVE_HIGH
    if (s->busy && s->confirming) s->confirmed = true;
    s->confirming = s->bl_apply = false;
#endif
    if (s->busy) ++s->stats.tx_done;
    s->busy = false;
}

bool ev_position(uint32_t wraps, unsigned ndtr, bool before_tc, bool after_tc, uint32_t *position) {
    if (!ndtr || ndtr > EV_RING || before_tc != after_tc) return false;
    *position = (wraps + before_tc) * EV_RING + (EV_RING - ndtr);
    return true;
}

bool ev_copy(EvLink *s, const volatile uint8_t ring[EV_RING], uint32_t produced,
             uint64_t now, uint8_t scratch[EV_RESERVE]) {
    uint32_t count = produced - s->cursor;
    if (count > s->stats.rx_peak) s->stats.rx_peak = count;
    /* IRQ bits can coalesce. A long silent interval cannot prove the ring intact. */
    if (now - s->last_poll >= EV_POLL_LIMIT_US) {
        ++s->stats.rx_late;
        return false;
    }
    if (count > EV_RESERVE) {
        ++s->stats.rx_overrun;
        return false;
    }
    s->last_poll = now;
    for (uint32_t i = 0; i < count; ++i) scratch[i] = ring[(s->cursor + i) % EV_RING];
    return true;
}

bool ev_commit(EvLink *s, uint32_t produced, uint32_t after, uint64_t now,
               const uint8_t scratch[EV_RESERVE]) {
    if (now - s->last_poll >= EV_POLL_LIMIT_US || produced - s->cursor > EV_RESERVE
        || after - produced >= EV_RESERVE || after - s->cursor >= EV_RING) {
        ++s->stats.copy_unsafe;
        return false;
    }
    ev_feed(s, scratch, produced - s->cursor, now);
    s->cursor = produced;
    return true;
}
