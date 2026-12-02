NVCC := nvcc
CXX := g++
OPENCV_CFLAGS := $(shell pkg-config --cflags opencv4)
OPENCV_LIBS := $(shell pkg-config --libs opencv4)
NPP_LIBS := -lnppicc -lnppif -lnppc
CUDA_LIBS := -lcudart

TARGET := bin/batch_processor
OBJ := bin/batch_processor.o
GEN_TARGET := bin/generate_dataset

.PHONY: all build data run clean

all: build

build: $(TARGET) $(GEN_TARGET)

$(OBJ): src/batch_processor.cu src/batch_processor.h
	@mkdir -p bin
	$(NVCC) -O3 -std=c++17 -c src/batch_processor.cu -o $(OBJ) $(OPENCV_CFLAGS)

$(TARGET): $(OBJ)
	@mkdir -p bin
	$(CXX) -O3 $(OBJ) -o $(TARGET) $(OPENCV_LIBS) $(NPP_LIBS) $(CUDA_LIBS)

$(GEN_TARGET): src/generate_dataset.cpp
	@mkdir -p bin
	$(CXX) -O3 -std=c++17 src/generate_dataset.cpp -o $(GEN_TARGET) $(OPENCV_CFLAGS) $(OPENCV_LIBS)

data: $(GEN_TARGET)
	./$(GEN_TARGET) 120 data/input

run: build data
	./$(TARGET) -i data/input -o output -l logs/metrics.csv -m sobel -b 16 -s 1

clean:
	rm -rf bin/* output/* logs/*
