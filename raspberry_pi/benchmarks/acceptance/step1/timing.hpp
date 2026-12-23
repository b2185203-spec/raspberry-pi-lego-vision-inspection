#pragma once

#include <chrono>

namespace step1 {

using Clock = std::chrono::steady_clock;

inline double milliseconds(Clock::duration duration)
{
    return std::chrono::duration<double, std::milli>(duration).count();
}

struct FrameTiming {
    Clock::time_point preprocess_start;
    Clock::time_point run_start;
    Clock::time_point run_end;
    Clock::duration drawing{};
};

inline FrameTiming frame;

template <typename Draw>
void draw(Draw operation)
{
    const auto start = Clock::now();
    operation();
    frame.drawing += Clock::now() - start;
}

} // namespace step1
