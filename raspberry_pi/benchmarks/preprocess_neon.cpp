#include "../input_normalization.hpp"

#if !defined(__aarch64__) || !defined(__ARM_NEON)
#error "The hand-written benchmark must use the AArch64 NEON implementation"
#endif

extern "C" void preprocess_neon(const std::uint8_t* bgr, std::size_t count, float* rgb)
{
    input_normalization::normalize(bgr, count, rgb);
}
