CC   = nvcc
LD = $(CC)

VERSION   = --version
# For A100 GPUs, Ampere GA100 arch target
NVCCFLAGS = -gencode arch=compute_80,code=sm_80
#For A40 GPUs, Ampere GA102 arch target
NVCCFLAGS += -gencode arch=compute_86,code=sm_86
# For H100 GPUs, although compute_90a and sm_90a is recommended for Hopper Arch
# https://docs.nvidia.com/cuda/hopper-compatibility-guide/index.html#building-applications-with-hopper-support
NVCCFLAGS += -gencode arch=compute_90,code=sm_90
# For B200/GB200 GPUs, Blackwell arch target
NVCCFLAGS += -gencode arch=compute_100,code=sm_100
# For B300/GB300 GPUs, Blackwell Ultra arch target (requires CUDA >= 12.9)
NVCCFLAGS += -gencode arch=compute_103,code=sm_103
# Embed PTX for the newest target so the code can be JIT compiled on future GPUs
NVCCFLAGS += -gencode arch=compute_100,code=compute_100
NVCCFLAGS += -Xcompiler -rdynamic --generate-line-info -Wno-deprecated-gpu-targets
CPUFLAGS  = -O3 -pipe 
CFLAGS    = -O3 $(NVCCFLAGS) --compiler-options="$(CPUFLAGS)"
LFLAGS    =
DEFINES   = -D_GNU_SOURCE
DEFINES   += -D_NVCC
INCLUDES  =
LIBS      =
