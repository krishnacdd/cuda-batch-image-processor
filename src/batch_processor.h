#ifndef CUDA_BATCH_IMAGE_PROCESSOR_SRC_BATCH_PROCESSOR_H_
#define CUDA_BATCH_IMAGE_PROCESSOR_SRC_BATCH_PROCESSOR_H_

#include <cuda_runtime.h>
#include <npp.h>

#include <cstdio>
#include <cstdlib>
#include <string>

// Supported GPU image processing pipeline modes.
enum class FilterMode {
  kGrayscale,
  kBlur,
  kSobel,
};

// Command-line configuration parameters for the batch processor.
struct CliConfig {
  std::string input_dir = "data/input";
  std::string output_dir = "output";
  std::string log_csv = "logs/metrics.csv";
  FilterMode mode = FilterMode::kSobel;
  int block_dim = 16;
  bool save_side_by_side = true;
};

// Per-image GPU timing and resolution metrics recorded during batch execution.
struct ImageMetrics {
  std::string filename;
  int width = 0;
  int height = 0;
  float h2d_ms = 0.0f;
  float gpu_compute_ms = 0.0f;
  float d2h_ms = 0.0f;
};

#define CHECK_CUDA(call)                                                      \
  do {                                                                        \
    cudaError_t err = (call);                                                 \
    if (err != cudaSuccess) {                                                 \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                   cudaGetErrorString(err));                                  \
      std::exit(EXIT_FAILURE);                                                \
    }                                                                         \
  } while (0)

#define CHECK_NPP(call)                                                       \
  do {                                                                        \
    NppStatus status = (call);                                                \
    if (status != NPP_SUCCESS) {                                              \
      std::fprintf(stderr, "NPP error at %s:%d: code %d\n", __FILE__,         \
                   __LINE__, static_cast<int>(status));                       \
      std::exit(EXIT_FAILURE);                                                \
    }                                                                         \
  } while (0)

// Computes 3x3 Sobel gradient magnitude on an 8-bit grayscale image.
__global__ void SobelEdgeKernel(const unsigned char* input_gray,
                                unsigned char* output_edges, int width,
                                int height);

// Parses command-line options into a CliConfig struct.
CliConfig ParseCliArguments(int argc, char** argv);

// Returns the lowercase string name for a FilterMode enum value.
std::string FilterModeToString(FilterMode mode);

#endif  // CUDA_BATCH_IMAGE_PROCESSOR_SRC_BATCH_PROCESSOR_H_
