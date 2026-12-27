#include "display_packet.h"

static bool valid_packet(const display_packet_t *p)
{
    if (!p || !p->width || !p->height || p->valid > 1 || p->confidence_milli > 1000)
        return false;
    if (!p->valid)
        return !(p->x || p->y || p->w || p->h || p->confidence_milli || p->class_id);
    return p->w && p->h && (uint32_t)p->x + p->w <= p->width &&
           (uint32_t)p->y + p->h <= p->height;
}

static uint16_t checksum(const uint8_t *data)
{
    uint16_t crc = 0xffffu;
    for (size_t i = 0; i < DISPLAY_PACKET_SIZE - 2; ++i) {
        crc ^= (uint16_t)((uint16_t)data[i] << 8);
        for (unsigned j = 0; j < 8; ++j)
            crc = (uint16_t)(((uint32_t)crc << 1) ^ ((crc & 0x8000u) ? 0x1021u : 0u));
    }
    return crc;
}

static void put16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static uint16_t get16(const uint8_t *p)
{
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}

static void put32(uint8_t *p, uint32_t v)
{
    put16(p, (uint16_t)v);
    put16(p + 2, (uint16_t)(v >> 16));
}

static uint32_t get32(const uint8_t *p)
{
    return (uint32_t)get16(p) | ((uint32_t)get16(p + 2) << 16);
}

size_t display_packet_encode(const display_packet_t *p, uint8_t *data, size_t capacity)
{
    if (!data || capacity < DISPLAY_PACKET_SIZE || !valid_packet(p)) return 0;
    data[0] = 'D';
    data[1] = 'P';
    data[2] = 1;
    data[3] = p->valid;
    put32(data + 4, p->generation);
    put32(data + 8, p->seq);
    put16(data + 12, p->width);
    put16(data + 14, p->height);
    put16(data + 16, p->x);
    put16(data + 18, p->y);
    put16(data + 20, p->w);
    put16(data + 22, p->h);
    put16(data + 24, p->confidence_milli);
    put16(data + 26, p->class_id);
    put16(data + 28, checksum(data));
    return DISPLAY_PACKET_SIZE;
}

bool display_packet_decode(const uint8_t *data, size_t length, display_packet_t *out)
{
    if (!data || !out || length != DISPLAY_PACKET_SIZE || data[0] != 'D' || data[1] != 'P' ||
        data[2] != 1 || get16(data + 28) != checksum(data)) return false;
    const display_packet_t p = {
        get32(data + 4), get32(data + 8), get16(data + 12), get16(data + 14),
        get16(data + 16), get16(data + 18), get16(data + 20), get16(data + 22),
        get16(data + 24), get16(data + 26), data[3]
    };
    if (!valid_packet(&p)) return false;
    *out = p;
    return true;
}

bool display_packet_accept(display_cursor_t *cursor, const display_packet_t *p)
{
    if (!cursor || !valid_packet(p)) return false;
    if (cursor->initialized) {
        const uint32_t step = p->generation == cursor->generation
            ? p->seq - cursor->seq : p->generation - cursor->generation;
        if (step == 0 || step >= 0x80000000u) return false;
    }
    cursor->generation = p->generation;
    cursor->seq = p->seq;
    cursor->initialized = true;
    return true;
}

bool display_packet_project(const display_packet_t *p, uint16_t lcd_width, uint16_t lcd_height,
                            display_box_t *out)
{
    if (!out) return false;
    *out = (display_box_t){0};
    if (!lcd_width || !lcd_height || !valid_packet(p) || !p->valid) return false;
    uint32_t w = lcd_width, h = lcd_height;
    if (w * p->height <= h * p->width) h = w * p->height / p->width;
    else w = h * p->width / p->height;
    if (!w) w = 1;
    if (!h) h = 1;
    /* Round starts down and ends up so even a one-pixel box stays visible. */
    const uint32_t x0 = p->x * w / p->width, y0 = p->y * h / p->height;
    const uint32_t x1 = ((p->x + p->w) * w + p->width - 1u) / p->width;
    const uint32_t y1 = ((p->y + p->h) * h + p->height - 1u) / p->height;
    out->x = (uint16_t)((lcd_width - w) / 2 + x0);
    out->y = (uint16_t)((lcd_height - h) / 2 + y0);
    out->w = (uint16_t)(x1 - x0);
    out->h = (uint16_t)(y1 - y0);
    return true;
}
