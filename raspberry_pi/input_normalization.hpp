#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace input_normalization
{
namespace detail
{
inline constexpr float scale = 1.0F / 255.0F;

static inline void scalar(
    const std::uint8_t* bgr, std::size_t count,
    float* red, float* green, float* blue
)
{
    for (std::size_t i = 0; i < count; ++i)
    {
        const auto* pixel = bgr + 3 * i;
        red[i] = pixel[2] * scale;
        green[i] = pixel[1] * scale;
        blue[i] = pixel[0] * scale;
    }
}

#if defined(__aarch64__) && defined(__ARM_NEON)
inline void storeNormalized8(uint16x8_t pixels, float* output)
{
    const auto low = vcvtq_f32_u32(vmovl_u16(vget_low_u16(pixels)));
    const auto high = vcvtq_f32_u32(vmovl_u16(vget_high_u16(pixels)));
    vst1q_f32(output, vmulq_n_f32(low, scale));
    vst1q_f32(output + 4, vmulq_n_f32(high, scale));
}

inline void storeNormalized16(uint8x16_t pixels, float* output)
{
    storeNormalized8(vmovl_u8(vget_low_u8(pixels)), output);
    storeNormalized8(vmovl_u8(vget_high_u8(pixels)), output + 8);
}
#endif
} // namespace detail

// The caller provides packed BGR pixels and space for three contiguous RGB planes.
static inline void normalize(const std::uint8_t* bgr, std::size_t count, float* rgb)
{
    if (count == 0)
    {
        return;
    }

    float* red = rgb;
    float* green = red + count;
    float* blue = green + count;
    std::size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; count - i >= 16; i += 16)
    {
        const uint8x16x3_t channels = vld3q_u8(bgr + 3 * i);
        detail::storeNormalized16(channels.val[2], red + i);
        detail::storeNormalized16(channels.val[1], green + i);
        detail::storeNormalized16(channels.val[0], blue + i);
    }
#endif
    if (i < count)
    {
        detail::scalar(bgr + 3 * i, count - i, red + i, green + i, blue + i);
    }
}
} // namespace input_normalization
