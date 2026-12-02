#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
  const int count = (argc > 1) ? std::atoi(argv[1]) : 120;
  const std::string out_dir = (argc > 2) ? argv[2] : "data/input";
  const int width = 256;
  const int height = 256;

  fs::create_directories(out_dir);
  cv::RNG rng(42);

  for (int i = 0; i < count; ++i) {
    cv::Mat img(height, width, CV_8UC3);
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        img.at<cv::Vec3b>(y, x) = cv::Vec3b(
            static_cast<unsigned char>((x + i * 3) % 256),
            static_cast<unsigned char>((y + i * 5) % 256),
            static_cast<unsigned char>(((x + y) / 2 + i * 7) % 256));
      }
    }

    // Draw geometric shapes so edge detection produces clear visual results.
    for (int s = 0; s < 5; ++s) {
      cv::Scalar color(rng.uniform(40, 255), rng.uniform(40, 255),
                       rng.uniform(40, 255));
      if (s % 2 == 0) {
        cv::Point center(rng.uniform(30, width - 30),
                         rng.uniform(30, height - 30));
        cv::circle(img, center, rng.uniform(15, 45), color, -1, cv::LINE_AA);
      } else {
        cv::Point p1(rng.uniform(10, width - 60), rng.uniform(10, height - 60));
        cv::Point p2(p1.x + rng.uniform(25, 65), p1.y + rng.uniform(25, 65));
        cv::rectangle(img, p1, p2, color, -1);
      }
    }

    std::ostringstream oss;
    oss << out_dir << "/sample_" << std::setw(3) << std::setfill('0') << i
        << ".png";
    cv::imwrite(oss.str(), img);
  }

  std::cout << "Generated " << count << " sample images in " << out_dir << "\n";
  return 0;
}
