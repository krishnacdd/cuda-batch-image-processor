#include "batch_processor.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace fs = std::filesystem;

__global__ void SobelEdgeKernel(const unsigned char* input_gray,
                                unsigned char* output_edges, int width,
                                int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= width || y >= height) {
    return;
  }

  if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
    output_edges[y * width + x] = 0;
    return;
  }

  const int tl = input_gray[(y - 1) * width + (x - 1)];
  const int tc = input_gray[(y - 1) * width + x];
  const int tr = input_gray[(y - 1) * width + (x + 1)];
  const int ml = input_gray[y * width + (x - 1)];
  const int mr = input_gray[y * width + (x + 1)];
  const int bl = input_gray[(y + 1) * width + (x - 1)];
  const int bc = input_gray[(y + 1) * width + x];
  const int br = input_gray[(y + 1) * width + (x + 1)];

  const float gx = static_cast<float>(-tl + tr - 2 * ml + 2 * mr - bl + br);
  const float gy = static_cast<float>(-tl - 2 * tc - tr + bl + 2 * bc + br);
  const float magnitude = sqrtf(gx * gx + gy * gy);

  output_edges[y * width + x] =
      static_cast<unsigned char>(magnitude > 255.0f ? 255.0f : magnitude);
}

std::string FilterModeToString(FilterMode mode) {
  switch (mode) {
    case FilterMode::kGrayscale:
      return "grayscale";
    case FilterMode::kBlur:
      return "blur";
    case FilterMode::kSobel:
      return "sobel";
  }
  return "sobel";
}

void PrintUsage(const char* program_name) {
  std::cout << "Usage: " << program_name << " [options]\n"
            << "  -i <dir>    Input directory (default: data/input)\n"
            << "  -o <dir>    Output directory (default: output)\n"
            << "  -l <file>   Metrics CSV path (default: logs/metrics.csv)\n"
            << "  -m <mode>   Mode: grayscale | blur | sobel (default: sobel)\n"
            << "  -b <dim>    2D CUDA block dim, 4-32 (default: 16)\n"
            << "  -s <0|1>    Save side-by-side PNGs (default: 1)\n"
            << "  -h          Show this help message\n";
}

CliConfig ParseCliArguments(int argc, char** argv) {
  CliConfig config;
  for (int i = 1; i < argc; ++i) {
    const std::string flag(argv[i]);
    if (flag == "-h" || flag == "--help") {
      PrintUsage(argv[0]);
      std::exit(EXIT_SUCCESS);
    } else if (flag == "-i" && i + 1 < argc) {
      config.input_dir = argv[++i];
    } else if (flag == "-o" && i + 1 < argc) {
      config.output_dir = argv[++i];
    } else if (flag == "-l" && i + 1 < argc) {
      config.log_csv = argv[++i];
    } else if (flag == "-m" && i + 1 < argc) {
      const std::string mode_str = argv[++i];
      if (mode_str == "grayscale") {
        config.mode = FilterMode::kGrayscale;
      } else if (mode_str == "blur") {
        config.mode = FilterMode::kBlur;
      } else if (mode_str == "sobel") {
        config.mode = FilterMode::kSobel;
      } else {
        std::cerr << "Unknown mode: " << mode_str << ". Using sobel.\n";
      }
    } else if (flag == "-b" && i + 1 < argc) {
      config.block_dim = std::max(4, std::min(32, std::atoi(argv[++i])));
    } else if (flag == "-s" && i + 1 < argc) {
      config.save_side_by_side = (std::atoi(argv[++i]) != 0);
    }
  }
  return config;
}

bool IsImageExtension(const fs::path& path) {
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" ||
          ext == ".tif" || ext == ".tiff");
}

int main(int argc, char** argv) {
  const CliConfig config = ParseCliArguments(argc, argv);

  if (!fs::exists(config.input_dir) || !fs::is_directory(config.input_dir)) {
    std::cerr << "Error: Input directory not found: " << config.input_dir
              << "\n";
    return EXIT_FAILURE;
  }

  fs::create_directories(config.output_dir);
  if (fs::path(config.log_csv).has_parent_path()) {
    fs::create_directories(fs::path(config.log_csv).parent_path());
  }

  std::vector<fs::path> image_files;
  for (const auto& entry : fs::directory_iterator(config.input_dir)) {
    if (entry.is_regular_file() && IsImageExtension(entry.path())) {
      image_files.push_back(entry.path());
    }
  }
  std::sort(image_files.begin(), image_files.end());

  if (image_files.empty()) {
    std::cerr << "Error: No image files found in " << config.input_dir << "\n";
    return EXIT_FAILURE;
  }

  cudaDeviceProp device_prop;
  CHECK_CUDA(cudaGetDeviceProperties(&device_prop, 0));
  std::cout << "============================================================\n";
  std::cout << "CUDA Batch Image Processor (NPP + Custom Sobel Kernel)\n";
  std::cout << "Device       : " << device_prop.name << " (CC "
            << device_prop.major << "." << device_prop.minor << ")\n";
  std::cout << "Input Dir    : " << config.input_dir << " ("
            << image_files.size() << " images)\n";
  std::cout << "Output Dir   : " << config.output_dir << "\n";
  std::cout << "Filter Mode  : " << FilterModeToString(config.mode) << "\n";
  std::cout << "Block Dim    : " << config.block_dim << "x" << config.block_dim
            << "\n";
  std::cout << "============================================================\n";

  // Reusable persistent GPU buffers to avoid per-image cudaMalloc overhead.
  unsigned char* d_rgb = nullptr;
  unsigned char* d_gray = nullptr;
  unsigned char* d_blur = nullptr;
  unsigned char* d_edges = nullptr;
  size_t allocated_pixels = 0;

  cudaEvent_t ev_start, ev_h2d, ev_compute, ev_d2h;
  CHECK_CUDA(cudaEventCreate(&ev_start));
  CHECK_CUDA(cudaEventCreate(&ev_h2d));
  CHECK_CUDA(cudaEventCreate(&ev_compute));
  CHECK_CUDA(cudaEventCreate(&ev_d2h));

  std::vector<ImageMetrics> all_metrics;
  all_metrics.reserve(image_files.size());

  const auto wall_start = std::chrono::high_resolution_clock::now();

  for (const auto& img_path : image_files) {
    cv::Mat bgr = cv::imread(img_path.string(), cv::IMREAD_COLOR);
    if (bgr.empty()) {
      std::cerr << "Warning: Skipping unreadable image " << img_path << "\n";
      continue;
    }

    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    const int width = rgb.cols;
    const int height = rgb.rows;
    const size_t num_pixels = static_cast<size_t>(width) * height;
    const size_t rgb_bytes = num_pixels * 3 * sizeof(unsigned char);
    const size_t gray_bytes = num_pixels * sizeof(unsigned char);

    if (num_pixels > allocated_pixels) {
      if (d_rgb) {
        CHECK_CUDA(cudaFree(d_rgb));
        CHECK_CUDA(cudaFree(d_gray));
        CHECK_CUDA(cudaFree(d_blur));
        CHECK_CUDA(cudaFree(d_edges));
      }
      CHECK_CUDA(cudaMalloc(&d_rgb, rgb_bytes));
      CHECK_CUDA(cudaMalloc(&d_gray, gray_bytes));
      CHECK_CUDA(cudaMalloc(&d_blur, gray_bytes));
      CHECK_CUDA(cudaMalloc(&d_edges, gray_bytes));
      allocated_pixels = num_pixels;
    }

    const NppiSize roi = {width, height};
    const NppiPoint offset = {0, 0};
    const int rgb_step = width * 3;
    const int gray_step = width;

    // 1. Host-to-Device transfer
    CHECK_CUDA(cudaEventRecord(ev_start));
    CHECK_CUDA(cudaMemcpy(d_rgb, rgb.data, rgb_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaEventRecord(ev_h2d));

    // 2. GPU Compute (NPP Color Conversion + Optional NPP Blur + Custom Sobel)
    CHECK_NPP(nppiRGBToGray_8u_C3C1R(d_rgb, rgb_step, d_gray, gray_step, roi));

    unsigned char* d_final_output = d_gray;
    if (config.mode == FilterMode::kBlur || config.mode == FilterMode::kSobel) {
      CHECK_NPP(nppiFilterGaussBorder_8u_C1R(
          d_gray, gray_step, roi, offset, d_blur, gray_step, roi,
          NPP_MASK_SIZE_5_X_5, NPP_BORDER_REPLICATE));
      d_final_output = d_blur;
    }

    if (config.mode == FilterMode::kSobel) {
      const dim3 block(config.block_dim, config.block_dim);
      const dim3 grid((width + block.x - 1) / block.x,
                      (height + block.y - 1) / block.y);
      SobelEdgeKernel<<<grid, block>>>(d_blur, d_edges, width, height);
      CHECK_CUDA(cudaGetLastError());
      d_final_output = d_edges;
    }
    CHECK_CUDA(cudaEventRecord(ev_compute));

    // 3. Device-to-Host transfer
    cv::Mat processed_gray(height, width, CV_8UC1);
    CHECK_CUDA(cudaMemcpy(processed_gray.data, d_final_output, gray_bytes,
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaEventRecord(ev_d2h));
    CHECK_CUDA(cudaEventSynchronize(ev_d2h));

    ImageMetrics m;
    m.filename = img_path.filename().string();
    m.width = width;
    m.height = height;
    CHECK_CUDA(cudaEventElapsedTime(&m.h2d_ms, ev_start, ev_h2d));
    CHECK_CUDA(cudaEventElapsedTime(&m.gpu_compute_ms, ev_h2d, ev_compute));
    CHECK_CUDA(cudaEventElapsedTime(&m.d2h_ms, ev_compute, ev_d2h));
    all_metrics.push_back(m);

    // Save output image (side-by-side before/after or processed-only).
    const std::string out_prefix =
        config.save_side_by_side ? "before_after_" : "processed_";
    const fs::path out_path =
        fs::path(config.output_dir) / (out_prefix + m.filename);
    if (config.save_side_by_side) {
      cv::Mat processed_bgr;
      cv::cvtColor(processed_gray, processed_bgr, cv::COLOR_GRAY2BGR);
      cv::Mat combined;
      cv::hconcat(bgr, processed_bgr, combined);
      cv::imwrite(out_path.string(), combined);
    } else {
      cv::imwrite(out_path.string(), processed_gray);
    }
  }

  const auto wall_end = std::chrono::high_resolution_clock::now();
  const double total_wall_ms =
      std::chrono::duration<double, std::milli>(wall_end - wall_start).count();

  // Write metrics CSV
  std::ofstream csv(config.log_csv);
  csv << "filename,width,height,h2d_ms,gpu_compute_ms,d2h_ms,total_gpu_ms\n";
  double sum_h2d = 0.0, sum_compute = 0.0, sum_d2h = 0.0;
  for (const auto& m : all_metrics) {
    const float total_gpu = m.h2d_ms + m.gpu_compute_ms + m.d2h_ms;
    csv << m.filename << "," << m.width << "," << m.height << "," << std::fixed
        << std::setprecision(4) << m.h2d_ms << "," << m.gpu_compute_ms << ","
        << m.d2h_ms << "," << total_gpu << "\n";
    sum_h2d += m.h2d_ms;
    sum_compute += m.gpu_compute_ms;
    sum_d2h += m.d2h_ms;
  }
  csv.close();

  const double n = static_cast<double>(all_metrics.size());
  std::cout << std::fixed << std::setprecision(3);
  std::cout << "Processed Images   : " << all_metrics.size() << "\n";
  std::cout << "Avg H2D Transfer   : " << (sum_h2d / n) << " ms\n";
  std::cout << "Avg GPU Compute    : " << (sum_compute / n) << " ms\n";
  std::cout << "Avg D2H Transfer   : " << (sum_d2h / n) << " ms\n";
  std::cout << "Total GPU Time     : " << (sum_h2d + sum_compute + sum_d2h)
            << " ms\n";
  std::cout << "Total Wall Time    : " << total_wall_ms << " ms ("
            << (n / (total_wall_ms / 1000.0)) << " images/sec)\n";
  std::cout << "Metrics saved to   : " << config.log_csv << "\n";
  std::cout << "============================================================\n";

  CHECK_CUDA(cudaEventDestroy(ev_start));
  CHECK_CUDA(cudaEventDestroy(ev_h2d));
  CHECK_CUDA(cudaEventDestroy(ev_compute));
  CHECK_CUDA(cudaEventDestroy(ev_d2h));
  if (d_rgb) {
    CHECK_CUDA(cudaFree(d_rgb));
    CHECK_CUDA(cudaFree(d_gray));
    CHECK_CUDA(cudaFree(d_blur));
    CHECK_CUDA(cudaFree(d_edges));
  }

  return EXIT_SUCCESS;
}
