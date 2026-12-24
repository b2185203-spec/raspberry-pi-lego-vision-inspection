#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>

#include <gpiod.hpp>
#include <opencv2/opencv.hpp>

#include "camera.hpp"
#include "frame_queue.hpp"
#include "image_preprocessor.hpp"
#include "position_rules.hpp"
#include "shutdown_signal.hpp"
#include "ultrasonic.hpp"
#include "web_server.hpp"
#include "yolo_detector.hpp"

using namespace std::chrono_literals;

namespace
{
struct PreparedSnapshot
{
    cv::Mat rectified;
    std::string board_message;
    bool board_found = false;
};

int parseInteger(std::string_view text, int minimum, int maximum)
{
    int value = 0;
    const auto end = text.data() + text.size();
    const auto [last, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || last != end || value < minimum || value > maximum)
    {
        throw std::invalid_argument("Usage: gpio_test [model_path [ORT_threads=0..4 [queue_capacity=1..2]]]");
    }
    return value;
}

void captureSnapshots(Camera& camera, Ultrasonic& ultrasonic, FrameQueue<PreparedSnapshot>& queue,
                      const std::atomic<bool>& running)
{
    ImagePreprocessor preprocessor;
    bool previous_condition = false;
    std::uint64_t processed_snapshot_version = 0;
    while (running)
    {
        const double distance = ultrasonic.measure_cm();
        const bool current_condition = distance > 0.0 && distance < 12.0;
        camera.snapshotWhen(current_condition && !previous_condition);

        cv::Mat frame;
        if (!camera.read(frame))
        {
            std::cerr << "读取摄像头失败\n";
            std::this_thread::sleep_for(100ms);
            continue;
        }

        const auto version = camera.getSnapshotVersion();
        if (version != processed_snapshot_version)
        {
            cv::Mat snapshot;
            if (camera.getSnapshot(snapshot))
            {
                PreparedSnapshot packet;
                packet.board_found = preprocessor.process(snapshot, packet.rectified, packet.board_message);
                if (!queue.push(std::move(packet)))
                {
                    return;
                }
                processed_snapshot_version = version;
            }
        }

        previous_condition = current_condition;
        if (distance > 0.0)
        {
            std::cout << "\r当前距离：" << distance << " cm    " << std::flush;
        }
        std::this_thread::sleep_for(30ms);
    }
}

void inspectSnapshots(FrameQueue<PreparedSnapshot>& queue, YoloDetector& detector, WebServer& web_server)
{
    PositionRules rules;
    while (auto snapshot = queue.pop())
    {
        if (!snapshot->board_found)
        {
            web_server.setMarkerResult(snapshot->board_message);
            web_server.setYoloResult("YOLO：本次截图没有通过图像处理");
            continue;
        }

        cv::Mat preview;
        std::vector<DetectedObject> detections;
        const auto yolo_message = detector.detect(snapshot->rectified, preview, detections);
        const auto position_message = rules.check(preview, detections);
        web_server.setResultImages(snapshot->rectified, preview);
        web_server.setMarkerResult(snapshot->board_message);
        web_server.setYoloResult(yolo_message + "\n" + position_message);
    }
}
} // namespace

int main(int argc, char* argv[])
{
    try
    {
        if (argc > 4)
        {
            throw std::invalid_argument("Usage: gpio_test [model_path [ORT_threads=0..4 [queue_capacity=1..2]]]");
        }
        const std::string model_path = argc > 1 ? argv[1] : "../models/lego_yolov8n_manual.onnx";
        const int ort_threads = argc > 2 ? parseInteger(argv[2], 0, 4) : 0;
        const auto capacity = static_cast<std::size_t>(argc > 3 ? parseInteger(argv[3], 1, 2) : 1);
        shutdown_signal::install();

        gpiod::chip chip("/dev/gpiochip0");
        Camera camera("/dev/video0", 980, 980, 30);
        Ultrasonic ultrasonic(chip, 23, 24, "ultrasonic");
        WebServer web_server(camera, 8080, 30);
        YoloDetector detector(model_path, ort_threads);
        if (!camera.open())
        {
            return 1;
        }

        web_server.setMarkerResult("等待截图并裁切灰色底板");
        web_server.setYoloResult("等待超声波触发截图");
        std::atomic<bool> running{true};
        FrameQueue<PreparedSnapshot> queue(capacity);
        std::array<std::exception_ptr, 3> worker_errors;
        std::array<std::thread, 3> workers;
        auto start = [&](std::size_t index, auto work)
        {
            workers[index] = std::thread([&, index, work]
            {
                try
                {
                    work();
                }
                catch (...)
                {
                    worker_errors[index] = std::current_exception();
                }
                running = false;
            });
        };
        auto stop = [&]
        {
            running = false;
            queue.close();
            for (auto& worker : workers)
            {
                if (worker.joinable()) worker.join();
            }
        };

        try
        {
            start(0, [&]
            {
                if (!web_server.run(running)) throw std::runtime_error("网页服务器启动失败");
            });
            start(1, [&] { inspectSnapshots(queue, detector, web_server); });
            start(2, [&] { captureSnapshots(camera, ultrasonic, queue, running); });
            shutdown_signal::setMask(SIG_UNBLOCK);
            while (running && !shutdown_signal::requested)
            {
                std::this_thread::sleep_for(50ms);
            }
        }
        catch (...)
        {
            stop();
            throw;
        }

        std::cout << "\n正在关闭程序\n";
        stop();
        camera.close();
        for (const auto& error : worker_errors)
        {
            if (error) std::rethrow_exception(error);
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "\n程序错误：" << error.what() << '\n';
        return 1;
    }
    return 0;
}
