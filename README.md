# CUDA Batch Image Processing Pipeline (NPP + Custom Sobel Kernel)

A high-throughput GPU batch image processing application built in CUDA C++ for the **CUDA at Scale for the Enterprise** independent project. In a single execution, the program processes 120 RGB images (`256x256`) using **NVIDIA Performance Primitives (NPP)** (`nppiRGBToGray_8u_C3C1R`, `nppiFilterGaussBorder_8u_C1R`) and a custom 2D **CUDA Sobel edge-detection kernel**, reusing persistent device buffers across the entire batch.

## Project Structure
```text
cuda-batch-image-processor/
├── Makefile                  # Two-step nvcc + g++ build and dataset/run targets
├── run.sh                    # End-to-end clean build, data generation, run, and verification
├── README.md                 # Documentation and RTX 4050 benchmark results
├── .gitignore
├── src/
│   ├── batch_processor.h     # Config structs, FilterMode enum, CUDA/NPP error macros
│   ├── batch_processor.cu    # CLI parser, GPU memory reuse, NPP pipeline, Sobel kernel, timing
│   └── generate_dataset.cpp  # OpenCV synthetic RGB dataset generator (120 256x256 PNGs)
├── data/
│   └── input/                # 120 generated 256x256 RGB PNGs (sample_000.png .. sample_119.png)
├── output/                   # 120 side-by-side before/after PNGs (before_after_sample_*.png)
└── logs/
    ├── execution_log.txt     # Terminal summary of the canonical batch run
    └── metrics.csv           # Per-image H2D, GPU compute, D2H, and total GPU timings
```

## Prerequisites
- NVIDIA GPU with CUDA Toolkit (`nvcc` 12.4+) and NPP libraries (`libnppicc`, `libnppif`, `libnppc`)
- OpenCV 4 (`libopencv-dev`) and `g++` (C++17)
- `make` and `pkg-config`

## Quick Start (Build, Generate Data, & Run)
```bash
chmod +x run.sh
./run.sh
```
This cleans previous outputs, compiles `bin/batch_processor` and `bin/generate_dataset`, generates 120 synthetic `256x256` RGB PNGs in `data/input/`, executes the full Sobel pipeline across all 120 images, writes side-by-side comparison PNGs to `output/`, and logs per-image `cudaEvent_t` timings to `logs/metrics.csv` and `logs/execution_log.txt`.

## Manual Build & CLI Usage
```bash
make build
make data
./bin/batch_processor [options]
```

### CLI Options
| Flag | Description | Default |
| --- | --- | --- |
| `-i <dir>` | Input directory containing images | `data/input` |
| `-o <dir>` | Output directory for processed PNGs | `output` |
| `-l <file>` | CSV file path for timing metrics | `logs/metrics.csv` |
| `-m <mode>` | Filter mode: `grayscale` \| `blur` \| `sobel` | `sobel` |
| `-b <dim>` | 2D CUDA block dimension (`4`–`32`, e.g. `16` for `16x16`) | `16` |
| `-s <0\|1>` | Save side-by-side comparison PNGs (`1`) or grayscale only (`0`) | `1` |
| `-h` | Show usage help message | — |

Example invocations:
```bash
./bin/batch_processor -i data/input -o output -l logs/metrics.csv -m sobel -b 16 -s 1
./bin/batch_processor -i data/input -o /tmp/out_gray -l /tmp/gray.csv -m grayscale -b 16 -s 1
./bin/batch_processor -i data/input -o /tmp/out_blur -l /tmp/blur.csv -m blur -b 16 -s 1
```

## GPU Pipeline Architecture
1. **Persistent GPU Memory Allocation**: Allocates `d_rgb`, `d_gray`, `d_blur`, and `d_edges` once and only reallocates if a subsequent image exceeds `allocated_pixels`, eliminating per-image `cudaMalloc`/`cudaFree` overhead across the 120-image batch.
2. **Host-to-Device (`H2D`)**: Copies `256x256` 3-channel RGB image bytes to `d_rgb`.
3. **NPP Color Conversion**: `nppiRGBToGray_8u_C3C1R` converts 3-channel RGB to 8-bit single-channel grayscale (`d_gray`).
4. **NPP Gaussian Smoothing** (`blur` and `sobel` modes): `nppiFilterGaussBorder_8u_C1R` applies a `5x5` Gaussian filter with `NPP_BORDER_REPLICATE` (`d_blur`).
5. **Custom 2D Sobel Kernel** (`sobel` mode): `SobelEdgeKernel` computes horizontal/vertical gradients (`Gx`, `Gy`) and clamped Euclidean gradient magnitude `sqrtf(Gx*Gx + Gy*Gy)` in parallel across a 2D thread grid (`d_edges`).
6. **Device-to-Host (`D2H`) & Output**: Copies processed 8-bit grayscale back to host, records `cudaEventElapsedTime` for `H2D`, `Compute`, and `D2H`, and saves a side-by-side comparison PNG (`cv::hconcat`) to `output/`.

## Measured Benchmarks (NVIDIA GeForce RTX 4050 Laptop GPU, CC 8.9)
Verified on Ubuntu Linux (`nvcc` 12.4.131, NPP 12.2.5, OpenCV 4.10.0, Driver 620.73.04) across 120 `256x256` RGB PNGs:

| Run / Configuration | Avg H2D (ms) | Avg GPU Compute (ms) | Steady-State Compute* (ms) | Avg D2H (ms) | Total GPU Time (ms) | Wall Time (ms) | Throughput (img/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `./run.sh` canonical (`sobel`, `16x16`) | 0.082 | 1.581 | 0.054 | 0.039 | 204.228 | 1673.025 | 71.726 |
| `-m grayscale -b 16` | 0.088 | 0.131 | 0.037 | 0.043 | 31.491 | 1464.737 | 81.926 |
| `-m blur -b 16` | 0.089 | 0.510 | 0.053 | 0.041 | 76.824 | 1575.004 | 76.190 |
| `-m sobel -b 8` (`8x8` block) | 0.094 | 1.045 | 0.069 | 0.046 | 142.258 | 2052.159 | 58.475 |
| `-m sobel -b 16` (`16x16` block) | 0.095 | 0.847 | 0.070 | 0.045 | 118.539 | 1894.884 | 63.328 |
| `-m sobel -b 32` (`32x32` block) | 0.093 | 0.837 | 0.070 | 0.043 | 116.728 | 1968.778 | 60.952 |

*\*Steady-state compute averages `sample_001.png`–`sample_119.png` (excluding `sample_000.png`, which incurs one-time CUDA/NPP context and kernel module initialization overhead of 11.34 ms–195.10 ms).*

### Key Engineering Observations
- **One-Time CUDA/NPP Warmup vs. Steady State**: The very first image accounts for >90% of total measured GPU compute time due to lazy CUDA/NPP context and module initialization. Subsequent images complete full RGB-to-gray + 5x5 Gaussian blur + Sobel edge detection in `~0.07 ms` on the RTX 4050.
- **Host I/O Dominance**: At `256x256` resolution, OpenCV disk reads and PNG compression take ~90–98% of wall-clock time (`~1.46–2.37 s`), whereas total GPU work (`H2D + Compute + D2H`) takes only `31.5–221.8 ms` across all 120 images.
- **Two-Step `nvcc` + `g++` Linking on Modern Ubuntu**: `nvcc` 12.4 invokes `g++-13` for host code while system OpenCV 4.10 libraries are built against GCC 15 (`CXXABI_1.3.15`). Compiling the `.cu` translation unit with `nvcc -c` and linking via `g++` with `-lcudart` resolves ABI mismatches cleanly.
