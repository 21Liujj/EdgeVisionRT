#ifndef EDGEVISION_DISPLAY_PACKET_H
#define EDGEVISION_DISPLAY_PACKET_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Independent offline DP v1 proposal, not an existing edge_protocol message.
 * 115200 8N1, 30 bytes. All integers little-endian. Never send this struct.
 * 0..3 "DP", version 1, valid (0/1). 4..11 generation and source frame seq.
 * 12..27 eight uint16 fields below. 28..29 CRC-16/CCITT-FALSE over 0..27.
 * Coordinates are half-open source pixels. valid=0 explicitly clears the box.
 */
enum { DISPLAY_PACKET_SIZE = 30 };

typedef struct {
    uint32_t generation, seq;
    uint16_t width, height, x, y, w, h, confidence_milli, class_id;
    uint8_t valid;
} display_packet_t;

typedef struct {
    uint32_t generation, seq;
    bool initialized;
} display_cursor_t;

typedef struct { uint16_t x, y, w, h; } display_box_t;

/* Encode returns 30 or 0. Invalid input leaves the output untouched. */
size_t display_packet_encode(const display_packet_t *p, uint8_t *data, size_t capacity);
bool display_packet_decode(const uint8_t *data, size_t length, display_packet_t *out);
/* Zero-initialize once per stream. Accept strictly forward generation/seq modulo 2^32.
 * Freshness in wall time requires a separate local receive timeout. */
bool display_packet_accept(display_cursor_t *cursor, const display_packet_t *p);
/* Centered aspect fit. Returns false and clears out for no box or invalid dimensions. */
bool display_packet_project(const display_packet_t *p, uint16_t lcd_width, uint16_t lcd_height,
                            display_box_t *out);

#ifdef __cplusplus
}
#endif
#endif
