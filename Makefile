# GPUQueueStress Makefile
#
# CUDA build:
#   make cuda CUDA_ARCH=80             # A100
#   make cuda CUDA_ARCH=90             # H100 / GH200
#   make cuda CUDA_ARCH=89             # L40S / Ada
#
# HIP build:
#   make hip HIP_ARCH=gfx90a           # MI210/MI250
#   make hip HIP_ARCH=gfx942           # MI300-class
#
# You can append compiler flags with EXTRA_FLAGS="...".
# Example: EXTRA_FLAGS="-DFQ_N=4096" shrinks the external GLFQ ring for quick L2 bring-up.
#
# Per-GPU build directories avoid clobbering binaries when moving between
# architectures:
#   make cuda CUDA_ARCH=80 GPU_NAME=a100
#     -> build/cuda_a100_sm80/gpu_queue_stress_cuda
#   make cuda CUDA_ARCH=90 GPU_NAME=h100
#     -> build/cuda_h100_sm90/gpu_queue_stress_cuda
#   make hip HIP_ARCH=gfx90a GPU_NAME=mi210
#     -> build/hip_mi210_gfx90a/gpu_queue_stress_hip

BUILD_ROOT ?= build
GPU_NAME ?=
GPU_TAG := $(shell printf '%s' "$(GPU_NAME)" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9._-][^a-z0-9._-]*/_/g; s/^_*//; s/_*$$//')
CUDA_BUILD_TAG ?= cuda$(if $(GPU_TAG),_$(GPU_TAG),)_sm$(CUDA_ARCH)
HIP_BUILD_TAG ?= hip$(if $(GPU_TAG),_$(GPU_TAG),)$(if $(HIP_ARCH),_$(HIP_ARCH),)
CUDA_BUILD_DIR ?= $(BUILD_ROOT)/$(CUDA_BUILD_TAG)
HIP_BUILD_DIR ?= $(BUILD_ROOT)/$(HIP_BUILD_TAG)
INCLUDES  := -Iinclude
COMMON_FLAGS := -O3 -std=c++17 $(INCLUDES) $(EXTRA_FLAGS)
CUDA_ARCH ?= 80
HIP_ARCH  ?=
NVCC      ?= nvcc
HIPCC     ?= hipcc

.PHONY: all cuda hip clean

all: cuda

$(CUDA_BUILD_DIR):
	mkdir -p $(CUDA_BUILD_DIR)

$(HIP_BUILD_DIR):
	mkdir -p $(HIP_BUILD_DIR)

cuda: $(CUDA_BUILD_DIR)
	$(NVCC) $(COMMON_FLAGS) -lineinfo -Xcompiler -Wall -gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH) src/gpu_queue_stress.cu -o $(CUDA_BUILD_DIR)/gpu_queue_stress_cuda
	@echo "Built $(CUDA_BUILD_DIR)/gpu_queue_stress_cuda"

hip: $(HIP_BUILD_DIR)
	$(HIPCC) $(COMMON_FLAGS) $(if $(HIP_ARCH),--offload-arch=$(HIP_ARCH),) src/gpu_queue_stress.cpp -o $(HIP_BUILD_DIR)/gpu_queue_stress_hip
	@echo "Built $(HIP_BUILD_DIR)/gpu_queue_stress_hip"

clean:
	rm -rf $(BUILD_ROOT)
