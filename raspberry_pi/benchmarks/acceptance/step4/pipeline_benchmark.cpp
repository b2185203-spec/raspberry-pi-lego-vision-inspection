#include "affinity.hpp"
#include "frame_queue.hpp"
#include "image_preprocessor_measured.hpp"
#include "position_rules_measured.hpp"
#include "shutdown_signal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <thread>

namespace fs = std::filesystem;
using step1::Clock;
using step1::milliseconds;

namespace
{
constexpr int image_count = 15;
constexpr int warmup_count = 20;
constexpr std::array stage_names{"read", "board_and_perspective", "letterbox_and_normalize",
                                  "ort_run", "nms_and_rules", "draw_and_output"};

struct Packet
{
    int index;
    cv::Mat rectified;
    Clock::time_point start, after_read, after_board;
};

struct Sample
{
    int index;
    std::array<double, stage_names.size()> stages;
    double queue_wait_ms, total_ms;
};

struct Phase
{
    std::vector<Sample> samples;
    std::size_t dropped;
    double elapsed_ms;
    std::string producer_cpus;
};

std::vector<fs::path> loadPaths(const fs::path& dir, const fs::path& list)
{
    std::ifstream input(list);
    std::vector<fs::path> paths;
    for (std::string name; std::getline(input, name);)
    {
        if (!name.empty() && name.back() == '\r') name.pop_back();
        if (!name.empty()) paths.push_back(dir / name);
    }
    auto sorted = paths;
    std::sort(sorted.begin(), sorted.end());
    if (paths.size() != image_count || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
    {
        throw std::runtime_error("Expected the 15 distinct acceptance images");
    }
    return paths;
}

Phase runPhase(YoloDetector& detector, const std::vector<fs::path>& paths, int offset, int count,
               std::size_t capacity, FullQueuePolicy policy, int producer_cpu)
{
    FrameQueue<Packet> queue(capacity);
    Phase phase{};
    phase.samples.reserve(count);
    std::exception_ptr producer_error;
    Clock::time_point started, produced_until, last_result;

    shutdown_signal::setMask(SIG_BLOCK);
    std::thread producer([&]
    {
        try
        {
            pinProducer(producer_cpu);
            phase.producer_cpus = allowedCpus();
            ImagePreprocessor preprocessor;
            for (int i = 0; i < count; ++i)
            {
                const int index = offset + i;
                const auto& path = paths[index % paths.size()];
                Packet packet{index, {}, Clock::now(), {}, {}};
                if (i == 0) started = packet.start;
                const auto image = cv::imread(path.string());
                packet.after_read = Clock::now();
                std::string message;
                if (image.empty() || !preprocessor.process(image, packet.rectified, message))
                {
                    throw std::runtime_error("Cannot decode or rectify " + path.string());
                }
                packet.after_board = Clock::now();
                if (!queue.push(std::move(packet), policy)) break;
            }
        }
        catch (...)
        {
            producer_error = std::current_exception();
        }
        produced_until = Clock::now();
        queue.close();
    });

    try
    {
        shutdown_signal::setMask(SIG_UNBLOCK);
        PositionRules rules;
        while (!shutdown_signal::requested)
        {
            auto packet = queue.pop();
            if (!packet) break;
            cv::Mat preview;
            std::vector<DetectedObject> detections;
            step1::frame = {};
            const auto begin_detection = Clock::now();
            const auto yolo = detector.detect(packet->rectified, preview, detections);
            const auto position = rules.check(preview, detections);
            const auto after_rules = Clock::now();
            const auto result = yolo + "\n" + position;
            last_result = Clock::now();

            const auto& time = step1::frame;
            if (preview.empty() || result.empty() || time.run_end <= time.run_start)
            {
                throw std::runtime_error("Incomplete detection pipeline output");
            }
            const auto nms_and_rules = (time.preprocess_start - begin_detection)
                + (after_rules - time.run_end) - time.drawing;
            phase.samples.push_back({packet->index,
                {milliseconds(packet->after_read - packet->start),
                 milliseconds(packet->after_board - packet->after_read),
                 milliseconds(time.run_start - time.preprocess_start),
                 milliseconds(time.run_end - time.run_start),
                 milliseconds(nms_and_rules), milliseconds(time.drawing + (last_result - after_rules))},
                milliseconds(begin_detection - packet->after_board), milliseconds(last_result - packet->start)});
        }
    }
    catch (...)
    {
        queue.close();
        producer.join();
        throw;
    }

    queue.close();
    producer.join();
    if (producer_error) std::rethrow_exception(producer_error);
    if (shutdown_signal::requested) throw std::runtime_error("Pipeline stopped by signal after joining producer");
    phase.dropped = queue.dropped();
    if (phase.samples.empty() || phase.samples.size() + phase.dropped != static_cast<std::size_t>(count))
    {
        throw std::runtime_error("Pipeline frame accounting failed");
    }
    phase.elapsed_ms = milliseconds(std::max(last_result, produced_until) - started);
    return phase;
}

void writeSamples(const fs::path& output, const Phase& phase, const std::vector<fs::path>& paths)
{
    std::ofstream file(output);
    file << "input_index,image";
    for (const auto* name : stage_names) file << ',' << name << "_ms";
    file << ",queue_wait_ms,end_to_end_ms\n" << std::fixed << std::setprecision(9);
    int last_index = -1;
    for (const auto& sample : phase.samples)
    {
        if (sample.index <= last_index) throw std::runtime_error("Pipeline output is out of order");
        last_index = sample.index;
        file << sample.index << ',' << paths[sample.index % paths.size()].filename().string();
        for (const auto duration : sample.stages) file << ',' << duration;
        file << ',' << sample.queue_wait_ms << ',' << sample.total_ms << '\n';
    }
    file.close();
    if (!file) throw std::runtime_error("Cannot write sample CSV");
}

void printSummary(const Phase& phase, int submitted)
{
    std::vector<double> totals;
    std::array<double, stage_names.size()> stages{};
    double queue_ms = 0;
    for (const auto& sample : phase.samples)
    {
        queue_ms += sample.queue_wait_ms;
        totals.push_back(sample.total_ms);
        for (std::size_t i = 0; i < stages.size(); ++i) stages[i] += sample.stages[i];
    }
    std::sort(totals.begin(), totals.end());
    const auto quantile = [&](double q)
    {
        const double index = (totals.size() - 1) * q;
        const auto lower = static_cast<std::size_t>(index);
        return totals[lower] + (index - lower) * (totals[static_cast<std::size_t>(std::ceil(index))] - totals[lower]);
    };
    const double mean = std::accumulate(totals.begin(), totals.end(), 0.0) / totals.size();
    std::cout << std::fixed << std::setprecision(6)
              << "submitted=" << submitted << " completed=" << totals.size() << " dropped=" << phase.dropped
              << " elapsed_ms=" << phase.elapsed_ms << '\n'
              << "fps=" << totals.size() * 1000.0 / phase.elapsed_ms << '\n'
              << "p50_ms=" << quantile(0.50) << " p95_ms=" << quantile(0.95)
              << " p99_ms=" << quantile(0.99) << " max_ms=" << totals.back() << " mean_ms=" << mean << '\n';
    for (std::size_t i = 0; i < stages.size(); ++i)
    {
        std::cout << stage_names[i] << " mean_ms=" << stages[i] / totals.size()
                  << " percent=" << stages[i] / totals.size() * 100 / mean << '\n';
    }
    std::cout << "queue_wait_mean_ms=" << queue_ms / totals.size() << '\n'
              << "non_inference_mean_ms=" << mean - stages[3] / totals.size() << '\n';
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);)
    {
        if (line.rfind("VmRSS:", 0) == 0 || line.rfind("VmHWM:", 0) == 0)
        {
            std::istringstream field(line);
            std::string key;
            long kib = 0;
            if (!(field >> key >> kib)) throw std::runtime_error("Cannot parse memory field");
            std::cout << key.substr(0, key.size() - 1) << "_MiB=" << kib / 1024.0 << '\n';
        }
    }
}

void checkQueue()
{
    for (std::size_t capacity : {1, 2})
    {
        FrameQueue<int> queue(capacity);
        for (int value = 1; value <= 4; ++value) queue.push(value);
        queue.close();
        for (int value = 5 - static_cast<int>(capacity); value <= 4; ++value)
        {
            if (queue.pop() != value) throw std::runtime_error("Wrong frame retained");
        }
        if (queue.pop() || queue.push(5) || queue.dropped() != 4 - capacity)
        {
            throw std::runtime_error("Incorrect queue close or drop count");
        }
        std::cout << "PASS queue capacity=" << capacity << " dropped=" << queue.dropped() << '\n';
    }
}

void checkSignal()
{
    FrameQueue<int> queue(1);
    bool drained = false;
    std::thread consumer([&] { drained = !queue.pop(); });
    try
    {
        shutdown_signal::setMask(SIG_UNBLOCK);
        std::cout << "READY for SIGINT or SIGTERM\n" << std::flush;
        while (!shutdown_signal::requested) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    catch (...)
    {
        queue.close();
        consumer.join();
        throw;
    }
    queue.close();
    consumer.join();
    if (!drained) throw std::runtime_error("Consumer did not finish");
    std::cout << "PASS graceful exit and consumer joined\n";
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        shutdown_signal::install();
        if (argc == 2 && std::string(argv[1]) == "--queue-test") { checkQueue(); return 0; }
        if (argc == 2 && std::string(argv[1]) == "--signal-test") { checkSignal(); return 0; }
        if (argc != 10) throw std::runtime_error("Usage: step4_benchmark MODEL IMAGES LIST OUT ORT_THREADS CAPACITY PRODUCER_CPU wait|drop ROUNDS");
        const int threads = std::stoi(argv[5]);
        const int capacity = std::stoi(argv[6]);
        const int producer_cpu = std::stoi(argv[7]);
        const std::string policy_name = argv[8];
        const int rounds = std::stoi(argv[9]);
        if (threads < 1 || threads > 4 || capacity < 1 || capacity > 2 || producer_cpu < -1 || producer_cpu > 3
            || (policy_name != "wait" && policy_name != "drop") || rounds < 20 || rounds > 30)
        {
            throw std::runtime_error("Invalid benchmark configuration");
        }

        const fs::path out = argv[4];
        if (!fs::create_directory(out)) throw std::runtime_error("Choose a fresh case directory");
        const auto paths = loadPaths(argv[2], argv[3]);
        YoloDetector detector(argv[1], threads);
        recordThreadMasks(out / "ort_thread_masks.tsv");
        const auto warmup = runPhase(detector, paths, 0, warmup_count, capacity, FullQueuePolicy::wait, producer_cpu);
        const int submitted = image_count * rounds;
        const auto policy = policy_name == "drop" ? FullQueuePolicy::drop_oldest : FullQueuePolicy::wait;
        const auto measured = runPhase(detector, paths, warmup_count, submitted, capacity, policy, producer_cpu);
        writeSamples(out / "warmup_timing.csv", warmup, paths);
        writeSamples(out / "stage_timing.csv", measured, paths);
        std::cout << "ORT=" << Ort::GetVersionString() << " OpenCV=" << CV_VERSION
                  << " OpenCV_threads=" << cv::getNumThreads() << " ort_threads=" << threads << '\n'
                  << "policy=" << policy_name << " capacity=" << capacity << " warmup=" << warmup.samples.size()
                  << " producer_cpus=" << measured.producer_cpus << " consumer_cpus=" << allowedCpus() << '\n';
        printSummary(measured, submitted);
        if (measured.samples.size() < 300) throw std::runtime_error("Fewer than 300 completed formal samples");
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
