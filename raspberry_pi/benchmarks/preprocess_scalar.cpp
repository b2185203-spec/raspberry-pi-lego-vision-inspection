#include "../input_normalization.hpp"

extern "C" void PREPROCESS_SYMBOL(const std::uint8_t* bgr, std::size_t count, float* rgb)
{
    if (count != 0)
    {
        input_normalization::detail::scalar(bgr, count, rgb, rgb + count, rgb + 2 * count);
    }
}
