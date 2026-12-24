#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

extern "C" void preprocess_scalar(const std::uint8_t*, std::size_t, float*);
extern "C" void preprocess_auto(const std::uint8_t*, std::size_t, float*);
extern "C" void preprocess_neon(const std::uint8_t*, std::size_t, float*);

namespace
{
using Clock = std::chrono::steady_clock;
using Transform = void (*)(const std::uint8_t*, std::size_t, float*);

constexpr int frame_size = 640;
constexpr std::size_t pixels = frame_size * frame_size;
constexpr std::size_t elements = 3 * pixels;
constexpr std::size_t input_bytes = elements * sizeof(std::uint8_t);
constexpr std::size_t output_bytes = elements * sizeof(float);
constexpr std::size_t traffic_bytes = input_bytes + output_bytes;
constexpr int warmup_count = 20;
constexpr int blocks = 20;
constexpr int block_size = 25;
constexpr int samples = blocks * block_size;
constexpr float error_limit = 1e-6F;

struct Variant
{
    const char* name;
    Transform run;
    double total_ms = 0.0;
};

double milliseconds(Clock::duration duration)
{
    return std::chrono::duration<double, std::milli>(duration).count();
}

float checkPrecision(const std::uint8_t* input, Transform transform)
{
    // Exercise the scalar tail as well as the full-size frame.
    const std::array<std::size_t, 9> counts{0, 1, 15, 16, 17, 31, 32, 33, pixels};
    float max_error = 0.0F;
    for (const auto count : counts)
    {
        const auto written = 3 * count;
        std::vector<float> reference(written + 16, -1.0F);
        std::vector<float> candidate(written + 16, -1.0F);
        preprocess_scalar(input, count, reference.data());
        transform(input, count, candidate.data());
        for (std::size_t i = 0; i < written; ++i)
        {
            const float error = std::abs(reference[i] - candidate[i]);
            if (!std::isfinite(error) || error >= error_limit)
            {
                throw std::runtime_error("Normalization precision check failed");
            }
            max_error = std::max(max_error, error);
        }
        for (std::size_t i = written; i < candidate.size(); ++i)
        {
            if (candidate[i] != -1.0F)
            {
                throw std::runtime_error("Normalization wrote past the output planes");
            }
        }
    }
    return max_error;
}

double copyMeanMilliseconds()
{
    // Read plus write equals the normalization traffic, with a different read/write split.
    std::vector<std::uint8_t> source(traffic_bytes / 2, 13);
    std::vector<std::uint8_t> destination(source.size());
    auto* volatile copy = &std::memcpy;
    for (int i = 0; i < warmup_count; ++i)
    {
        copy(destination.data(), source.data(), source.size());
    }
    const auto start = Clock::now();
    for (int i = 0; i < samples; ++i)
    {
        copy(destination.data(), source.data(), source.size());
    }
    return milliseconds(Clock::now() - start) / samples;
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc != 2)
        {
            throw std::runtime_error("Usage: bench_preprocess_neon ACCEPTANCE_IMAGE");
        }
        const auto image = cv::imread(argv[1], cv::IMREAD_COLOR);
        if (image.empty())
        {
            throw std::runtime_error("Cannot decode the benchmark image");
        }
        cv::Mat frame;
        cv::resize(image, frame, cv::Size(frame_size, frame_size), 0.0, 0.0, cv::INTER_AREA);
        if (frame.type() != CV_8UC3 || !frame.isContinuous())
        {
            throw std::runtime_error("Expected packed 640x640 BGR pixels");
        }

        const auto* input = frame.ptr<std::uint8_t>();
        const float auto_error = checkPrecision(input, preprocess_auto);
        const float neon_error = checkPrecision(input, preprocess_neon);
        std::array<Variant, 3> variants{{
            {"scalar", preprocess_scalar}, {"auto", preprocess_auto}, {"neon", preprocess_neon}
        }};
        std::vector<float> output(elements);
        for (int i = 0; i < warmup_count; ++i)
        {
            for (const auto& variant : variants)
            {
                variant.run(input, pixels, output.data());
            }
        }

        // Rotate the order of the three versions to reduce effects from changing CPU conditions.
        for (int block = 0; block < blocks; ++block)
        {
            for (std::size_t order = 0; order < variants.size(); ++order)
            {
                auto& variant = variants[(block + order) % variants.size()];
                const auto start = Clock::now();
                for (int i = 0; i < block_size; ++i)
                {
                    variant.run(input, pixels, output.data());
                }
                variant.total_ms += milliseconds(Clock::now() - start);
            }
        }

        std::cout << "image=" << argv[1] << " size=640x640"
                  << " warmup_per_variant=" << warmup_count << " measured_per_variant=" << samples << '\n'
                  << "input_bytes=" << input_bytes << " output_bytes=" << output_bytes
                  << " traffic_bytes=" << traffic_bytes << '\n'
                  << "auto_max_abs_error=" << auto_error << " neon_max_abs_error=" << neon_error << '\n'
                  << std::fixed << std::setprecision(9);
        for (const auto& variant : variants)
        {
            const double mean = variant.total_ms / samples;
            std::cout << variant.name << " total_ms=" << variant.total_ms << " mean_ms=" << mean
                      << " effective_GB_s=" << traffic_bytes / (mean * 1e6) << '\n';
        }
        const double copy_mean = copyMeanMilliseconds();
        std::cout << "memcpy_control mean_ms=" << copy_mean
                  << " effective_GB_s=" << traffic_bytes / (copy_mean * 1e6) << '\n'
                  << "PASS precision and tail checks\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
