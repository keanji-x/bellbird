#ifndef VOICE_HAL_KLEIDIAI_INTERNAL_H
#define VOICE_HAL_KLEIDIAI_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline float voice_bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static inline size_t voice_align_up(size_t v, size_t align) {
    return ((v + align - 1) / align) * align;
}

#endif /* VOICE_HAL_KLEIDIAI_INTERNAL_H */
