#ifndef EV_F407_LINK_H
#define EV_F407_LINK_H

#include <stdbool.h>
#include <stdint.h>

#if defined(EV_BL_START_DARK) && !defined(EV_BL_ACTIVE_HIGH)
#error "dark boot needs explicit backlight polarity"
#endif
#ifdef EV_BL_ACTIVE_HIGH
_Static_assert(EV_BL_ACTIVE_HIGH == 0 || EV_BL_ACTIVE_HIGH == 1, "invalid backlight polarity");
static inline bool ev_bl_level(bool on) { return on == (bool)EV_BL_ACTIVE_HIGH; }
#endif

enum { EV_RING = 1024, EV_RESERVE = EV_RING / 2, EV_TX_MAX = 44, EV_PENDING = 4,
       EV_POLL_LIMIT_US = 40000, EV_TX_LIMIT_US = 20000 };

typedef struct {
    uint32_t frames, crc, bad_header, partial, unsupported, stale, duplicate;
    uint32_t sessions, lease_expired, tx_full, tx_done, tx_cancelled, tx_timeout;
    uint32_t rx_peak, rx_overrun, rx_late, copy_unsafe, resets;
} EvStats;

typedef struct {
    uint64_t received;
    uint32_t id;
} EvTime;

typedef struct {
    EvStats stats;
    uint64_t last_host, next_hello, partial_since, tx_start, last_poll;
    uint32_t sid, seq, last_seq, cursor;
    uint16_t used;
    uint8_t parser[280], ack[30], head, count;
    EvTime queue[EV_PENDING];
    bool ack_pending, have_seq, busy;
#ifdef EV_BL_ACTIVE_HIGH
    uint32_t bl_seq;
    bool confirming, confirmed, bl_pending, bl_on, bl_apply;
#endif
} EvLink;

/* Single task owner. Stop DMA before reset, never reuse an in-flight TX buffer. */
void ev_reset(EvLink *s, uint64_t now);
bool ev_tick(EvLink *s, uint64_t now);
void ev_feed(EvLink *s, const uint8_t *bytes, unsigned n, uint64_t now);
unsigned ev_tx_next(EvLink *s, uint8_t out[EV_TX_MAX], uint64_t now);
void ev_tx_done(EvLink *s);

/* Absolute byte counters modulo 2^32. Reject snapshots straddling a DMA reload. */
bool ev_position(uint32_t wraps, unsigned ndtr, bool before_tc, bool after_tc, uint32_t *position);
bool ev_copy(EvLink *s, const volatile uint8_t ring[EV_RING], uint32_t produced,
             uint64_t now, uint8_t scratch[EV_RESERVE]);
bool ev_commit(EvLink *s, uint32_t produced, uint32_t after, uint64_t now,
               const uint8_t scratch[EV_RESERVE]);

#endif
