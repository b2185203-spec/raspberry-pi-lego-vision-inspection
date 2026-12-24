#include "image_preprocessor.hpp"
#include "input_normalization.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>

int main(int argc, char** argv)
{
    namespace fs = std::filesystem;
    if (argc != 3 || !fs::create_directory(argv[2])) return 1;
    std::vector<fs::path> paths;
    for (auto& item : fs::recursive_directory_iterator(argv[1]))
        if (item.path().extension() == ".jpg") paths.push_back(item.path());
    std::sort(paths.begin(), paths.end());
    if (paths.size() < 100 || paths.size() > 300) return 2;

    ImagePreprocessor board;
    std::vector<float> input(3 * 640 * 640);
    for (const auto& path : paths)
    {
        cv::Mat src = cv::imread(path.string()), rectified, resized;
        std::string message;
        if (src.empty()) return 3;
        if (board.process(src, rectified, message))
        {
            if (rectified.size() != cv::Size(800, 800)) return 3;
            cv::resize(rectified, resized, cv::Size(640, 640));
        }
        else
        {
            // Calibration only. Keep the entire frame if no board is available.
            std::cerr << "raw_letterbox " << path.string() << std::endl;
            float scale = 640.f / std::max(src.cols, src.rows);
            int w = int(src.cols * scale), h = int(src.rows * scale);
            resized = cv::Mat(640, 640, CV_8UC3, cv::Scalar::all(114));
            cv::resize(src, resized(cv::Rect((640-w)/2, (640-h)/2, w, h)), cv::Size(w,h));
        }
        input_normalization::normalize(resized.ptr<std::uint8_t>(), resized.total(), input.data());
        std::ofstream out(fs::path(argv[2]) / (path.filename().string() + ".f32"), std::ios::binary);
        out.write(reinterpret_cast<const char*>(input.data()), input.size() * sizeof(float));
        out.close();
        if (!out) return 4;
        std::cout << path.string() << std::endl;
    }
}
