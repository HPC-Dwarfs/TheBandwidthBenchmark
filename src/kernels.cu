/* Copyright (C) NHR@FAU, University Erlangen-Nuremberg.
 * All rights reserved. This file is part of TheBandwidthBenchmark.
 * Use of this source code is governed by a MIT style
 * license that can be found in the LICENSE file. */
#include "portability.h"
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

extern "C" {
#include "cli.h"
#include "constants.h"
#include "profiler.h"
#include "util.h"

static int getSharedMemSize(int threadBlockSize, int threadBlocksPerSM,
                            const void *func);
static void setBlockSize(void);
}

#define GPU_ERROR(ans)                                                         \
  do {                                                                         \
    gpuAssert((ans), __FILE__, __LINE__, true);                                \
  } while (0)

static inline void gpuAssert(cudaError_t code, const char *file, int line,
                             bool abort) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: \"%s\" in %s:%d\n", cudaGetErrorString(code),
            file, line);
    if (abort) {
      exit((int)code);
    }
  }
}

static inline unsigned int gridSize(size_t n, size_t perBlock) {
  return (unsigned int)((n + perBlock - 1) / perBlock);
}

__global__ void init_constants(double *__restrict__ a, double *__restrict__ b,
                               double *__restrict__ c, double *__restrict__ d,
                               const size_t N) {
  size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx >= N) {
    return;
  }

  a[tidx] = INIT_A;
  b[tidx] = INIT_B;
  c[tidx] = INIT_C;
  d[tidx] = INIT_D;
}

__global__ void init_randoms(double *__restrict__ a, double *__restrict__ b,
                             double *__restrict__ c, double *__restrict__ d,
                             const size_t N, unsigned long long seed) {

  size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx >= N) {
    return;
  }

  // Declare and initialize RNG state
  curandState state;
  curand_init(seed, tidx, 0,
              &state); // seed, sequence number, offset, &state

  a[tidx] = (double)curand_uniform(&state);
  b[tidx] = (double)curand_uniform(&state);
  c[tidx] = (double)curand_uniform(&state);
  d[tidx] = (double)curand_uniform(&state);
}

__global__ void initCuda(double *__restrict__ b, const double scalar,
                         const size_t N) {
  size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx >= N) {
    return;
  }

  b[tidx] = scalar;
}

__global__ void copyCuda(double *__restrict__ c, const double *__restrict__ a,
                         const size_t N) {
  size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx >= N) {
    return;
  }

  c[tidx] = a[tidx];
}

__global__ void updateCuda(double *__restrict__ a, const double scalar,
                           const size_t N) {
  size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx >= N) {
    return;
  }

  a[tidx] = a[tidx] * scalar;
}

__global__ void triadCuda(double *__restrict__ a, const double *__restrict__ b,
                          const double *__restrict__ c, const double scalar,
                          const size_t N) {
  size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx >= N) {
    return;
  }

  a[tidx] = b[tidx] + (scalar * c[tidx]);
}

__global__ void daxpyCuda(double *__restrict__ a, const double *__restrict__ b,
                          const double scalar, const size_t N) {
  size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx >= N) {
    return;
  }

  a[tidx] = a[tidx] + (scalar * b[tidx]);
}

__global__ void striadCuda(double *__restrict__ a, const double *__restrict__ b,
                           const double *__restrict__ c,
                           const double *__restrict__ d, const size_t N) {
  size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx >= N) {
    return;
  }

  a[tidx] = b[tidx] + (d[tidx] * c[tidx]);
}

__global__ void sdaxpyCuda(double *__restrict__ a, const double *__restrict__ b,
                           const double *__restrict__ c, const size_t N) {
  size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx >= N) {
    return;
  }

  a[tidx] = a[tidx] + (b[tidx] * c[tidx]);
}

#ifndef SUM_ELEMS_PER_THREAD
#define SUM_ELEMS_PER_THREAD 16
#endif

// Block-level partial reduction: every thread accumulates SUM_ELEMS_PER_THREAD
// elements (coalesced, strided by blockDim), the block reduces the per-thread
// values in shared memory and writes one partial sum per block to a_out.
// Uses only __syncthreads(), so it is correct for any warp/wavefront size and
// any block size (power of two or not).
__global__ void sumCuda(const double *__restrict__ a,
                        double *__restrict__ a_out, const size_t N) {
  extern __shared__ double shared_data[];

  const unsigned int tidx = threadIdx.x;
  const size_t base =
      (size_t)blockIdx.x * blockDim.x * SUM_ELEMS_PER_THREAD + threadIdx.x;

  double v = 0.0;
#pragma unroll
  for (int j = 0; j < SUM_ELEMS_PER_THREAD; j++) {
    const size_t i = base + (size_t)j * blockDim.x;
    if (i < N) {
      v += a[i];
    }
  }
  shared_data[tidx] = v;
  __syncthreads();

  unsigned int pow2 = 1;
  while (pow2 < blockDim.x) {
    pow2 <<= 1;
  }

  for (unsigned int s = pow2 / 2; s > 0; s >>= 1) {
    if (tidx < s && tidx + s < blockDim.x) {
      shared_data[tidx] += shared_data[tidx + s];
    }
    __syncthreads();
  }

  if (tidx == 0) {
    a_out[blockIdx.x] = shared_data[0];
  }
}

#define SHARED_MEM(kernel_name)                                                \
  getSharedMemSize(THREAD_BLOCK_SIZE, THREAD_BLOCK_PER_SM,                     \
                   (const void *)&(kernel_name))

// Launch a kernel KernelReps[label] times back-to-back and return the total
// elapsed GPU time in seconds (measured with CUDA events).
#define HARNESS(label, kernel_name, ...)                                       \
  const int shared_mem_size = SHARED_MEM(kernel_name);                         \
  const unsigned int grid = gridSize(N, THREAD_BLOCK_SIZE);                    \
  const size_t reps = KernelReps[label];                                       \
  cudaEvent_t start, stop;                                                     \
  GPU_ERROR(cudaEventCreate(&start));                                          \
  GPU_ERROR(cudaEventCreate(&stop));                                           \
  GPU_ERROR(cudaEventRecord(start));                                           \
  for (size_t r = 0; r < reps; r++) {                                          \
    kernel_name<<<grid, THREAD_BLOCK_SIZE, shared_mem_size>>>(__VA_ARGS__);    \
  }                                                                            \
  GPU_ERROR(cudaGetLastError());                                               \
  GPU_ERROR(cudaEventRecord(stop));                                            \
  GPU_ERROR(cudaEventSynchronize(stop));                                       \
  float ms = 0.0f;                                                             \
  GPU_ERROR(cudaEventElapsedTime(&ms, start, stop));                           \
  GPU_ERROR(cudaEventDestroy(start));                                          \
  GPU_ERROR(cudaEventDestroy(stop));                                           \
  return (double)ms * 1.0e-3;

extern "C" {
void allocateArrays(double **a, double **b, double **c, double **d,
                    const size_t N) {
  GPU_ERROR(cudaSetDevice(CUDA_DEVICE));
  GPU_ERROR(cudaFree(0));

  GPU_ERROR(cudaMalloc((void **)a, N * sizeof(double)));
  GPU_ERROR(cudaMalloc((void **)b, N * sizeof(double)));
  GPU_ERROR(cudaMalloc((void **)c, N * sizeof(double)));
  GPU_ERROR(cudaMalloc((void **)d, N * sizeof(double)));
}

void initArrays(double *__restrict__ a, double *__restrict__ b,
                double *__restrict__ c, double *__restrict__ d,
                const size_t N) {
  setBlockSize();

  if (DataInitVariant == CONSTANT) {
    init_constants<<<gridSize(N, THREAD_BLOCK_SIZE), THREAD_BLOCK_SIZE>>>(
        a, b, c, d, N);
  } else if (DataInitVariant == RANDOM) {
    printf("Using random initialization.\n");

    unsigned long long seed = time(NULL); // unique seed
    init_randoms<<<gridSize(N, THREAD_BLOCK_SIZE), THREAD_BLOCK_SIZE>>>(
        a, b, c, d, N, seed);
  }

  GPU_ERROR(cudaGetLastError());
  GPU_ERROR(cudaDeviceSynchronize());
}

void copyToHost(double *dst, const double *src, const size_t N) {
  GPU_ERROR(cudaMemcpy(dst, src, N * sizeof(double), cudaMemcpyDeviceToHost));
}

double init(double *__restrict__ b, double scalar, const size_t N) {
  HARNESS(INIT, initCuda, b, scalar, N)
}

double copy(double *__restrict__ c, double *__restrict__ a, const size_t N) {
  HARNESS(COPY, copyCuda, c, a, N)
}

double update(double *__restrict__ a, double scalar, const size_t N) {
  HARNESS(UPDATE, updateCuda, a, scalar, N)
}

double triad(double *__restrict__ a, double *__restrict__ b,
             double *__restrict__ c, const double scalar, const size_t N) {
  HARNESS(TRIAD, triadCuda, a, b, c, scalar, N)
}

double daxpy(double *__restrict__ a, double *__restrict__ b,
             const double scalar, const size_t N) {
  HARNESS(DAXPY, daxpyCuda, a, b, scalar, N)
}

double striad(double *__restrict__ a, double *__restrict__ b,
              double *__restrict__ c, double *__restrict__ d, const size_t N) {
  HARNESS(STRIAD, striadCuda, a, b, c, d, N)
}

double sdaxpy(double *__restrict__ a, double *__restrict__ b,
              double *__restrict__ c, const size_t N) {
  HARNESS(SDAXPY, sdaxpyCuda, a, b, c, N)
}

double sum(double *__restrict__ a, const size_t N) {
  const size_t perBlock = SUM_ELEMS_PER_THREAD * (size_t)THREAD_BLOCK_SIZE;
  const unsigned int grid = gridSize(N, perBlock);
  const size_t reps = KernelReps[SUM];
  double *al;

  GPU_ERROR(cudaMalloc(&al, grid * sizeof(double)));

  cudaEvent_t start, stop;
  GPU_ERROR(cudaEventCreate(&start));
  GPU_ERROR(cudaEventCreate(&stop));
  GPU_ERROR(cudaEventRecord(start));
  for (size_t r = 0; r < reps; r++) {
    sumCuda<<<grid, THREAD_BLOCK_SIZE, THREAD_BLOCK_SIZE * sizeof(double)>>>(
        a, al, N);
  }
  GPU_ERROR(cudaGetLastError());
  GPU_ERROR(cudaEventRecord(stop));
  GPU_ERROR(cudaEventSynchronize(stop));
  float ms = 0.0f;
  GPU_ERROR(cudaEventElapsedTime(&ms, start, stop));
  GPU_ERROR(cudaEventDestroy(start));
  GPU_ERROR(cudaEventDestroy(stop));

  GPU_ERROR(cudaFree(al));

  return (double)ms * 1.0e-3;
}

// Determine the number of back-to-back kernel launches per measurement such
// that every timed region lasts approximately TargetTime seconds. The kernels
// modify the arrays, so the caller has to re-initialize them afterwards.
void calibrateReps(double *a, double *b, double *c, double *d,
                   const size_t N) {
  const size_t probeReps = 10;
  const double scalar = INIT_SCALAR;

  printf(HLINE);
  printf("Calibrating repetitions for target runtime %.3f s\n", TargetTime);

  for (int k = 0; k < NUMREGIONS; k++) {
    KernelReps[k] = 1;
  }
  // Warm up
  init(b, scalar, N);

  for (int k = 0; k < NUMREGIONS; k++) {
    KernelReps[k] = probeReps;
    double t = 0.0;
    switch (k) {
    case INIT:
      t = init(b, scalar, N);
      break;
    case SUM:
      t = sum(a, N);
      break;
    case COPY:
      t = copy(c, a, N);
      break;
    case UPDATE:
      t = update(a, scalar, N);
      break;
    case TRIAD:
      t = triad(a, b, c, scalar, N);
      break;
    case DAXPY:
      t = daxpy(a, b, scalar, N);
      break;
    case STRIAD:
      t = striad(a, b, c, d, N);
      break;
    case SDAXPY:
      t = sdaxpy(a, b, c, N);
      break;
    default:;
    }
    const double perLaunch = t / (double)probeReps;
    size_t reps = 1;
    if (perLaunch > 0.0) {
      reps = (size_t)ceil(TargetTime / perLaunch);
    }
    KernelReps[k] = reps < 1 ? 1 : reps;
  }
}

void setBlockSize() {
  static bool done = false;
  if (done) {
    return;
  }
  done = true;

  cudaDeviceProp prop;
  GPU_ERROR(cudaGetDeviceProperties(&prop, CUDA_DEVICE));

  const int maxThreadsPerSM = prop.maxThreadsPerMultiProcessor;

  // Precedence: command line (-t) > compile time define > device default.
  // Varying THREAD_BLOCK_SIZE can result in better performance and occupancy.
  if (THREAD_BLOCK_SIZE_SET == 0) {
#ifdef THREADBLOCKSIZE
    THREAD_BLOCK_SIZE = THREADBLOCKSIZE;
#else
    THREAD_BLOCK_SIZE = prop.maxThreadsPerMultiProcessor / 2;
#endif
  }

  if (THREAD_BLOCK_SIZE < 1 || THREAD_BLOCK_SIZE > prop.maxThreadsPerBlock) {
    fprintf(stderr, "Invalid thread block size %d (device maximum is %d)\n",
            THREAD_BLOCK_SIZE, prop.maxThreadsPerBlock);
    exit(EXIT_FAILURE);
  }

#ifdef THREADBLOCKPERSM
  if (THREAD_BLOCK_PER_SM_SET == 0) {
    THREAD_BLOCK_PER_SM = THREADBLOCKPERSM;
  }
#endif

  THREAD_BLOCK_PER_SM =
      MIN(maxThreadsPerSM / THREAD_BLOCK_SIZE, THREAD_BLOCK_PER_SM);
  if (THREAD_BLOCK_PER_SM < 1) {
    THREAD_BLOCK_PER_SM = 1;
  }

  double occupancy =
      (((double)THREAD_BLOCK_SIZE * (double)THREAD_BLOCK_PER_SM) /
       (double)maxThreadsPerSM) *
      100;

  printf(HLINE);
  printf("GPU %d: \t\t %s (%d SMs)\n", CUDA_DEVICE, prop.name,
         prop.multiProcessorCount);
  printf("Thread Block Size: \t %d\n", THREAD_BLOCK_SIZE);
  printf("Thread Block Per SM: \t %d\n", THREAD_BLOCK_PER_SM);
  printf("Occupancy: \t\t %.2f %% \n", occupancy);
}

// Limit the number of resident thread blocks per SM by requesting dynamic
// shared memory. Only active if a blocks-per-SM limit was requested
// (THREADBLOCKPERSM define or -b option).
int getSharedMemSize(int threadBlockSize, int threadBlocksPerSM,
                     const void *func) {
  bool limit = THREAD_BLOCK_PER_SM_SET != 0;
#ifdef THREADBLOCKPERSM
  limit = true;
#endif
  if (!limit) {
    return 0;
  }

  int maxActiveThreadBlocks = 0;
  int sharedMemSize = 1024;

  GPU_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &maxActiveThreadBlocks, func, threadBlockSize, sharedMemSize));

  while (maxActiveThreadBlocks > threadBlocksPerSM) {
    sharedMemSize += 256;
    GPU_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxActiveThreadBlocks, func, threadBlockSize, sharedMemSize));
  }
  return sharedMemSize;
}
}
