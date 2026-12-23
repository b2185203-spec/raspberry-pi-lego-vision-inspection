#include "image_preprocessor_measured.hpp"
#include "position_rules_measured.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using step1::Clock;
using step1::milliseconds;

namespace {

constexpr int image_count = 15;
constexpr int warmup_count = 20;
constexpr int sample_count = image_count * 20;
constexpr std::array stage_names{
    "read", "board_and_perspective", "letterbox_and_normalize", "ort_run", "nms_and_rules", "draw_and_output"
};

struct Sample {
    std::array<double, stage_names.size()> stages;
    double total;
};

std::vector<std::string> read_image_names(const fs::path& list)
{
    std::ifstream input(list);
    if (!input) throw std::runtime_error("Cannot read " + list.string());
    std::vector<std::string> names;
    for (std::string name; std::getline(input, name);) {
        if (!name.empty() && name.back() == '\r') name.pop_back();
        if (!name.empty()) names.push_back(name);
    }
    auto sorted = names;
    std::sort(sorted.begin(), sorted.end());
    if (names.size() != image_count || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        throw std::runtime_error("Expected 15 distinct acceptance images");
    }
    return names;
}

void print_summary(const std::vector<Sample>& samples)
{
    std::array<double, stage_names.size()> sums{};
    std::vector<double> totals;
    for (const Sample& sample : samples) {
        for (size_t i = 0; i < sums.size(); ++i) sums[i] += sample.stages[i];
        totals.push_back(sample.total);
    }
    const double total_sum = std::accumulate(totals.begin(), totals.end(), 0.0);
    std::sort(totals.begin(), totals.end());
    const auto percentile = [&totals](double q) {
        const double index = (totals.size() - 1) * q;
        const auto lower = static_cast<size_t>(index);
        return totals[lower] + (index - lower) * (totals[static_cast<size_t>(std::ceil(index))] - totals[lower]);
    };
    std::cout << std::fixed << std::setprecision(6)
              << "images=" << image_count << " warmup=" << warmup_count << " measured=" << samples.size() << '\n'
              << "ORT=" << Ort::GetVersionString() << " OpenCV=" << CV_VERSION
              << " OpenCV_threads=" << cv::getNumThreads() << '\n';
    for (size_t i = 0; i < sums.size(); ++i) {
        std::cout << stage_names[i] << " mean_ms=" << sums[i] / samples.size()
                  << " percent=" << 100.0 * sums[i] / total_sum << '\n';
    }
    std::cout << "non_inference_mean_ms=" << (total_sum - sums[3]) / samples.size() << '\n'
              << "ort_mean_ms=" << sums[3] / samples.size() << '\n'
              << "end_to_end_mean_ms=" << total_sum / samples.size() << '\n'
              << "p50_ms=" << percentile(0.50) << " p95_ms=" << percentile(0.95)
              << " p99_ms=" << percentile(0.99) << " max_ms=" << totals.back() << '\n';
}

void print_memory()
{
    std::ifstream status("/proc/self/status");
    int fields_read = 0;
    for (std::string line; std::getline(status, line);) {
        if (line.rfind("VmRSS:", 0) == 0 || line.rfind("VmHWM:", 0) == 0) {
            std::istringstream fields(line);
            std::string name, unit;
            long long kib;
            if (!(fields >> name >> kib >> unit) || unit != "kB") {
                throw std::runtime_error("Unexpected memory field: " + line);
            }
            std::cout << name.substr(0, name.size() - 1) << "_MiB=" << kib / 1024.0 << '\n';
            ++fields_read;
        }
    }
    if (!status.eof() || fields_read != 2) throw std::runtime_error("Cannot read VmRSS and VmHWM from /proc/self/status");
}

} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc != 5) throw std::runtime_error("Usage: step1_benchmark MODEL IMAGE_DIR LIST NEW_OUTPUT_DIR");
        const fs::path output = argv[4];
        if (!fs::create_directory(output)) throw std::runtime_error("Choose a new output directory");
        const auto names = read_image_names(argv[3]);
        const fs::path images = argv[2];
        ImagePreprocessor preprocessor;
        YoloDetector detector(argv[1]);
        PositionRules rules;
        std::vector<Sample> warmup, samples;
        warmup.reserve(warmup_count);
        samples.reserve(sample_count);
        cv::Mat last_preview;
        std::string last_result;

        for (int i = 0; i < warmup_count + sample_count; ++i) {
            const auto& name = names[i % names.size()];
            const auto path = (images / name).string();
            cv::Mat rectified, preview;
            std::vector<DetectedObject> detections;
            std::string board_message;
            step1::frame = {};

            const auto start = Clock::now();
            const auto image = cv::imread(path);
            const auto after_read = Clock::now();
            if (image.empty() || !preprocessor.process(image, rectified, board_message)) {
                throw std::runtime_error("Cannot decode or rectify " + name);
            }
            const auto after_board = Clock::now();
            const auto yolo_message = detector.detect(rectified, preview, detections);
            const auto position_message = rules.check(preview, detections);
            const auto after_rules = Clock::now();
            auto result = yolo_message + "\n" + position_message;
            const auto end = Clock::now();

            const auto& t = step1::frame;
            if (preview.empty() || t.preprocess_start < after_board || t.run_start < t.preprocess_start
                || t.run_end <= t.run_start || t.run_end > after_rules) {
                throw std::runtime_error("Incomplete pipeline output for " + name);
            }
            // Overlay calls are interleaved with detection and rules in the original pipeline.
            const auto nms_and_rules = (t.preprocess_start - after_board) + (after_rules - t.run_end) - t.drawing;
            const Sample sample{{milliseconds(after_read - start), milliseconds(after_board - after_read),
                                 milliseconds(t.run_start - t.preprocess_start), milliseconds(t.run_end - t.run_start),
                                 milliseconds(nms_and_rules), milliseconds(t.drawing + (end - after_rules))},
                                milliseconds(end - start)};
            (i < warmup_count ? warmup : samples).push_back(sample);
            if (i == warmup_count + sample_count - 1) {
                last_preview = std::move(preview);
                last_result = std::move(result);
            }
        }

        for (bool is_warmup : {true, false}) {
            std::ofstream csv(output / (is_warmup ? "warmup_timing.csv" : "stage_timing.csv"));
            csv << "iteration,image";
            for (const auto* name : stage_names) csv << ',' << name << "_ms";
            csv << ",end_to_end_ms\n" << std::fixed << std::setprecision(9);
            const auto& rows = is_warmup ? warmup : samples;
            for (size_t i = 0; i < rows.size(); ++i) {
                csv << i + 1 << ',' << names[(i + (is_warmup ? 0 : warmup_count)) % names.size()];
                for (double value : rows[i].stages) csv << ',' << value;
                csv << ',' << rows[i].total << '\n';
            }
            csv.close();
            if (!csv) throw std::runtime_error("Cannot write timing CSV");
        }
        if (!cv::imwrite((output / "last_preview.jpg").string(), last_preview)) {
            throw std::runtime_error("Cannot write final preview");
        }
        std::ofstream result_file(output / "last_business_result.txt");
        result_file << last_result;
        result_file.close();
        if (!result_file) throw std::runtime_error("Cannot write final business result");

        print_summary(samples);
        print_memory();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
