#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef ACCEPTANCE_INSTRUMENTED
#include "image_preprocessor_measured.hpp"
#include "yolo_detector_measured.hpp"
#include "position_rules_measured.hpp"
#else
#include "image_preprocessor.hpp"
#include "yolo_detector.hpp"
#include "position_rules.hpp"
#endif
#ifdef STEP4_PIPELINE_VERIFY
#include "frame_queue.hpp"
#include "step4/affinity.hpp"
#include <exception>
#include <thread>
#endif

namespace fs = std::filesystem;

namespace
{
struct VerificationFrame
{
    std::size_t index;
    cv::Mat rectified;
    std::string board_message;
#ifdef ACCEPTANCE_INSTRUMENTED
    cv::Mat mask;
    std::array<cv::Point2f, 4> corners;
#endif
};

void bytes(const fs::path& path, const void* data, std::size_t count)
{
    std::ofstream file(path, std::ios::binary);
    file.write(static_cast<const char*>(data), count);
    if (!file) throw std::runtime_error("Write failed: " + path.string());
}

void image(const fs::path& path, const cv::Mat& mat)
{
    if (!mat.isContinuous()) throw std::runtime_error("Noncontiguous verification output");
    bytes(path, mat.data, mat.total() * mat.elemSize());
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
#ifdef STEP4_PIPELINE_VERIFY
        if (argc != 8) throw std::runtime_error("Usage: step4_verify MODEL IMAGES LIST NEW_OUTPUT ORT_THREADS CAPACITY PRODUCER_CPU");
        const int ort_threads = std::stoi(argv[5]);
        const int capacity = std::stoi(argv[6]);
        const int producer_cpu = std::stoi(argv[7]);
        if (ort_threads < 1 || ort_threads > 4 || capacity < 1 || capacity > 2 || producer_cpu < -1 || producer_cpu > 3)
        {
            throw std::runtime_error("Invalid thread or pipeline configuration");
        }
#else
        if (argc != 5) throw std::runtime_error("Usage: acceptance_verify MODEL IMAGES LIST NEW_OUTPUT");
#endif
        const fs::path out = argv[4];
        if (fs::exists(out)) throw std::runtime_error("Choose a fresh output directory");
        fs::create_directories(out);
        std::vector<std::string> names;
        std::ifstream list(argv[3]);
        for (std::string name; std::getline(list, name);)
        {
            if (!name.empty() && name.back() == '\r') name.pop_back();
            if (!name.empty()) names.push_back(name);
        }
        if (names.size() != 15) throw std::runtime_error("Expected original 15 images");

#ifdef ACCEPTANCE_INSTRUMENTED
        acceptance_capture_enabled = true;
#endif
#ifdef STEP4_PIPELINE_VERIFY
        YoloDetector detector(argv[1], ort_threads);
#else
        YoloDetector detector(argv[1]);
#endif
        ImagePreprocessor preprocessor;
        PositionRules rules;
        std::ofstream det(out / "detections.csv"), board(out / "board_corners.csv"), metadata(out / "image_results.csv");
        det << "image,class_id,score,x,y,width,height,center_x,center_y\n" << std::setprecision(9);
        board << "image,corner,x,y\n" << std::setprecision(9);
        metadata << "image,board_ok,rectified_width,rectified_height,detections\n";

        auto prepare = [&](std::size_t index)
        {
            VerificationFrame frame{};
            frame.index = index;
            const auto original = cv::imread((fs::path(argv[2]) / names[index]).string());
            if (original.empty() || !preprocessor.process(original, frame.rectified, frame.board_message))
            {
                throw std::runtime_error("Board detection failed: " + names[index]);
            }
#ifdef ACCEPTANCE_INSTRUMENTED
            frame.mask = acceptance_mask;
            frame.corners = acceptance_corners;
#endif
            return frame;
        };
        auto verify = [&](const VerificationFrame& frame)
        {
            const auto& name = names[frame.index];
            const auto dir = out / ('i' + std::to_string(frame.index));
            fs::create_directory(dir);
            cv::Mat preview;
            std::vector<DetectedObject> objects;
            const auto yolo = detector.detect(frame.rectified, preview, objects);
            const auto business = rules.check(preview, objects);
            image(dir / "rectified.bgr", frame.rectified);
            image(dir / "preview.bgr", preview);
            bytes(dir / "board_message.txt", frame.board_message.data(), frame.board_message.size());
            bytes(dir / "yolo_message.txt", yolo.data(), yolo.size());
            bytes(dir / "business_judgment.txt", business.data(), business.size());
            for (const auto& object : objects)
            {
                det << name << ',' << object.class_id << ',' << object.score << ',' << object.box.x << ','
                    << object.box.y << ',' << object.box.width << ',' << object.box.height << ','
                    << object.center.x << ',' << object.center.y << '\n';
            }
            metadata << name << ",1," << frame.rectified.cols << ',' << frame.rectified.rows << ',' << objects.size() << '\n';
#ifdef ACCEPTANCE_INSTRUMENTED
            image(dir / "mask.u8", frame.mask);
            bytes(dir / "tensor.f32", acceptance_tensor.data(), acceptance_tensor.size() * sizeof(float));
            for (std::size_t k = 0; k < frame.corners.size(); ++k)
            {
                board << name << ',' << k << ',' << frame.corners[k].x << ',' << frame.corners[k].y << '\n';
            }
#endif
        };

#ifdef STEP4_PIPELINE_VERIFY
        FrameQueue<VerificationFrame> queue(capacity);
        std::exception_ptr producer_error;
        std::thread producer([&]
        {
            try
            {
                pinProducer(producer_cpu);
                for (std::size_t i = 0; i < names.size(); ++i)
                {
                    if (!queue.push(prepare(i), FullQueuePolicy::wait)) break;
                }
            }
            catch (...)
            {
                producer_error = std::current_exception();
            }
            queue.close();
        });
        std::size_t verified = 0;
        try
        {
            while (auto frame = queue.pop())
            {
                if (frame->index != verified) throw std::runtime_error("Unexpected verification frame order");
                verify(*frame);
                ++verified;
            }
        }
        catch (...)
        {
            queue.close();
            producer.join();
            throw;
        }
        producer.join();
        if (producer_error) std::rethrow_exception(producer_error);
        if (verified != names.size()) throw std::runtime_error("Incomplete pipeline verification");
#else
        for (std::size_t i = 0; i < names.size(); ++i) verify(prepare(i));
#endif

        std::ofstream(out / "verification_complete.txt") << "images=15\nSessionOptions=production_source_verbatim\n";
        std::cout << "PASS images=15\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
