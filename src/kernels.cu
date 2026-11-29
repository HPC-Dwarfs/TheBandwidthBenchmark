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
#include "kernels.h"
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

__global__ void init_constants(TBB_FLOAT *__restrict__ a, TBB_FLOAT *__restrict__ b,
                               TBB_FLOAT *__restrict__ c, TBB_FLOAT *__restrict__ d,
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

__global__ void init_randoms(TBB_FLOAT *__restrict__ a, TBB_FLOAT *__restrict__ b,
                             TBB_FLOAT *__restrict__ c, TBB_FLOAT *__restrict__ d,
                             const size_t N, unsigned long long seed) {

  size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx >= N) {
    return;
  }

  // Declare and initialize RNG state
  curandState state;
  curand_init(seed, tidx, 0,
              &state); // seed, sequence number, offset, &state

  a[tidx] = (TBB_FLOAT)curand_uniform(&state);
  b[tidx] = (TBB_FLOAT)curand_uniform(&state);
  c[tidx] = (TBB_FLOAT)curand_uniform(&state);
  d[tidx] = (TBB_FLOAT)curand_uniform(&state);
}

// Vectorized load/store support. Every kernel is instantiated for a vector
// width W of 1, 2 or 4 elements (selected at runtime with -v). With W > 1 each
// thread moves W consecutive elements with one wide access per array (16 or
// 32 byte in double precision, 8 or 16 byte in single precision). The N % W
// remaining elements are handled by the first threads of the grid with scalar
// accesses. cudaMalloc/hipMalloc return 256 byte aligned pointers, so all
// vector accesses are naturally aligned.
template <int W> struct alignas(sizeof(TBB_FLOAT) * W) VecD {
  TBB_FLOAT v[W];
};

template <int W>
__device__ __forceinline__ VecD<W> vload(const TBB_FLOAT *__restrict__ p,
                                         const size_t i) {
  return reinterpret_cast<const VecD<W> *>(p)[i];
}

template <int W>
__device__ __forceinline__ void vstore(TBB_FLOAT *__restrict__ p, const size_t i,
                                       const VecD<W> &x) {
  reinterpret_cast<VecD<W> *>(p)[i] = x;
}

// Index of the scalar tail element handled by thread tidx, or N if none.
template <int W>
__device__ __forceinline__ size_t tailIndex(const size_t tidx,
                                            const size_t N) {
  const size_t nv = N / W;
  return (W > 1 && tidx < N - nv * W) ? nv * W + tidx : N;
}

template <int W>
__global__ void initCuda(TBB_FLOAT *__restrict__ b, const TBB_FLOAT scalar,
                         const size_t N) {
  const size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx < N / W) {
    VecD<W> x;
#pragma unroll
    for (int k = 0; k < W; k++) {
      x.v[k] = scalar;
    }
    vstore<W>(b, tidx, x);
  }
  const size_t t = tailIndex<W>(tidx, N);
  if (t < N) {
    b[t] = scalar;
  }
}

template <int W>
__global__ void copyCuda(TBB_FLOAT *__restrict__ c, const TBB_FLOAT *__restrict__ a,
                         const size_t N) {
  const size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx < N / W) {
    vstore<W>(c, tidx, vload<W>(a, tidx));
  }
  const size_t t = tailIndex<W>(tidx, N);
  if (t < N) {
    c[t] = a[t];
  }
}

template <int W>
__global__ void updateCuda(TBB_FLOAT *__restrict__ a, const TBB_FLOAT scalar,
                           const size_t N) {
  const size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx < N / W) {
    VecD<W> x = vload<W>(a, tidx);
#pragma unroll
    for (int k = 0; k < W; k++) {
      x.v[k] = x.v[k] * scalar;
    }
    vstore<W>(a, tidx, x);
  }
  const size_t t = tailIndex<W>(tidx, N);
  if (t < N) {
    a[t] = a[t] * scalar;
  }
}

template <int W>
__global__ void triadCuda(TBB_FLOAT *__restrict__ a, const TBB_FLOAT *__restrict__ b,
                          const TBB_FLOAT *__restrict__ c, const TBB_FLOAT scalar,
                          const size_t N) {
  const size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx < N / W) {
    const VecD<W> xb = vload<W>(b, tidx);
    const VecD<W> xc = vload<W>(c, tidx);
    VecD<W> x;
#pragma unroll
    for (int k = 0; k < W; k++) {
      x.v[k] = xb.v[k] + (scalar * xc.v[k]);
    }
    vstore<W>(a, tidx, x);
  }
  const size_t t = tailIndex<W>(tidx, N);
  if (t < N) {
    a[t] = b[t] + (scalar * c[t]);
  }
}

template <int W>
__global__ void daxpyCuda(TBB_FLOAT *__restrict__ a, const TBB_FLOAT *__restrict__ b,
                          const TBB_FLOAT scalar, const size_t N) {
  const size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx < N / W) {
    VecD<W> x = vload<W>(a, tidx);
    const VecD<W> xb = vload<W>(b, tidx);
#pragma unroll
    for (int k = 0; k < W; k++) {
      x.v[k] = x.v[k] + (scalar * xb.v[k]);
    }
    vstore<W>(a, tidx, x);
  }
  const size_t t = tailIndex<W>(tidx, N);
  if (t < N) {
    a[t] = a[t] + (scalar * b[t]);
  }
}

template <int W>
__global__ void striadCuda(TBB_FLOAT *__restrict__ a, const TBB_FLOAT *__restrict__ b,
                           const TBB_FLOAT *__restrict__ c,
                           const TBB_FLOAT *__restrict__ d, const size_t N) {
  const size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx < N / W) {
    const VecD<W> xb = vload<W>(b, tidx);
    const VecD<W> xc = vload<W>(c, tidx);
    const VecD<W> xd = vload<W>(d, tidx);
    VecD<W> x;
#pragma unroll
    for (int k = 0; k < W; k++) {
      x.v[k] = xb.v[k] + (xd.v[k] * xc.v[k]);
    }
    vstore<W>(a, tidx, x);
  }
  const size_t t = tailIndex<W>(tidx, N);
  if (t < N) {
    a[t] = b[t] + (d[t] * c[t]);
  }
}

template <int W>
__global__ void sdaxpyCuda(TBB_FLOAT *__restrict__ a, const TBB_FLOAT *__restrict__ b,
                           const TBB_FLOAT *__restrict__ c, const size_t N) {
  const size_t tidx = threadIdx.x + (size_t)blockIdx.x * blockDim.x;

  if (tidx < N / W) {
    VecD<W> x = vload<W>(a, tidx);
    const VecD<W> xb = vload<W>(b, tidx);
    const VecD<W> xc = vload<W>(c, tidx);
#pragma unroll
    for (int k = 0; k < W; k++) {
      x.v[k] = x.v[k] + (xb.v[k] * xc.v[k]);
    }
    vstore<W>(a, tidx, x);
  }
  const size_t t = tailIndex<W>(tidx, N);
  if (t < N) {
    a[t] = a[t] + (b[t] * c[t]);
  }
}

#ifndef SUM_ELEMS_PER_THREAD
#define SUM_ELEMS_PER_THREAD 16
#endif

// Block-level partial reduction: every thread accumulates SUM_ELEMS_PER_THREAD
// elements (coalesced, strided by blockDim), the block reduces the per-thread
// values in shared memory and writes one partial sum per block to a_out.
// Uses only __syncthreads(), so it is correct for any warp/wavefront size and
// any block size (power of two or not).
__global__ void sumCuda(const TBB_FLOAT *__restrict__ a,
                        TBB_FLOAT *__restrict__ a_out, const size_t N) {
  extern __shared__ TBB_FLOAT shared_data[];

  const unsigned int tidx = threadIdx.x;
  const size_t base =
      (size_t)blockIdx.x * blockDim.x * SUM_ELEMS_PER_THREAD + threadIdx.x;

  TBB_FLOAT v = 0.0;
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

// Launch kernel_name<W> KernelReps[label] times back-to-back and return the
// total elapsed GPU time in seconds (measured with CUDA events).
#define HARNESS(label, W, kernel_name, ...)                                    \
  const int shared_mem_size = SHARED_MEM(kernel_name<W>);                      \
  const unsigned int grid =                                                    \
      gridSize(N / (W) > 0 ? N / (W) : 1, THREAD_BLOCK_SIZE);                  \
  const size_t reps = KernelReps[label];                                       \
  cudaEvent_t start, stop;                                                     \
  GPU_ERROR(cudaEventCreate(&start));                                          \
  GPU_ERROR(cudaEventCreate(&stop));                                           \
  GPU_ERROR(cudaEventRecord(start));                                           \
  for (size_t r = 0; r < reps; r++) {                                          \
    kernel_name<W><<<grid, THREAD_BLOCK_SIZE, shared_mem_size>>>(__VA_ARGS__); \
  }                                                                            \
  GPU_ERROR(cudaGetLastError());                                               \
  GPU_ERROR(cudaEventRecord(stop));                                            \
  GPU_ERROR(cudaEventSynchronize(stop));                                       \
  float ms = 0.0f;                                                             \
  GPU_ERROR(cudaEventElapsedTime(&ms, start, stop));                           \
  GPU_ERROR(cudaEventDestroy(start));                                          \
  GPU_ERROR(cudaEventDestroy(stop));                                           \
  return (double)ms * 1.0e-3;

// Select the kernel instantiation for the vector width chosen with -v.
#define DISPATCH(label, kernel_name, ...)                                      \
  switch (VecWidth) {                                                          \
  case 4: {                                                                    \
    HARNESS(label, 4, kernel_name, __VA_ARGS__)                                \
  }                                                                            \
  case 2: {                                                                    \
    HARNESS(label, 2, kernel_name, __VA_ARGS__)                                \
  }                                                                            \
  default: {                                                                   \
    HARNESS(label, 1, kernel_name, __VA_ARGS__)                                \
  }                                                                            \
  }

extern "C" {
void allocateArrays(TBB_FLOAT **a, TBB_FLOAT **b, TBB_FLOAT **c, TBB_FLOAT **d,
                    const size_t N) {
  GPU_ERROR(cudaSetDevice(CUDA_DEVICE));
  GPU_ERROR(cudaFree(0));

  GPU_ERROR(cudaMalloc((void **)a, N * sizeof(TBB_FLOAT)));
  GPU_ERROR(cudaMalloc((void **)b, N * sizeof(TBB_FLOAT)));
  GPU_ERROR(cudaMalloc((void **)c, N * sizeof(TBB_FLOAT)));
  GPU_ERROR(cudaMalloc((void **)d, N * sizeof(TBB_FLOAT)));
}

void initArrays(TBB_FLOAT *__restrict__ a, TBB_FLOAT *__restrict__ b,
                TBB_FLOAT *__restrict__ c, TBB_FLOAT *__restrict__ d,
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

// Replace the buffers a and b by new ones with countA and countB elements,
// used by the cache sweeps which need differently sized buffers.
void reinitSweepBuffers(TBB_FLOAT **a, const size_t countA, TBB_FLOAT **b,
                        const size_t countB) {
  GPU_ERROR(cudaFree(*a));
  GPU_ERROR(cudaFree(*b));
  GPU_ERROR(cudaMalloc((void **)a, countA * sizeof(TBB_FLOAT)));
  GPU_ERROR(cudaMalloc((void **)b, countB * sizeof(TBB_FLOAT)));

  initCuda<1><<<gridSize(countA, THREAD_BLOCK_SIZE), THREAD_BLOCK_SIZE>>>(
      *a, INIT_A, countA);
  initCuda<1><<<gridSize(countB, THREAD_BLOCK_SIZE), THREAD_BLOCK_SIZE>>>(
      *b, INIT_B, countB);
  GPU_ERROR(cudaGetLastError());
  GPU_ERROR(cudaDeviceSynchronize());
}

static void copyToHost(TBB_FLOAT *dst, const TBB_FLOAT *src, const size_t N) {
  GPU_ERROR(cudaMemcpy(dst, src, N * sizeof(TBB_FLOAT), cudaMemcpyDeviceToHost));
}

double init(TBB_FLOAT *__restrict__ b, TBB_FLOAT scalar, const size_t N) {
  DISPATCH(INIT, initCuda, b, scalar, N)
}

double copy(TBB_FLOAT *__restrict__ c, const TBB_FLOAT *__restrict__ a,
            const size_t N) {
  DISPATCH(COPY, copyCuda, c, a, N)
}

double update(TBB_FLOAT *__restrict__ a, TBB_FLOAT scalar, const size_t N) {
  DISPATCH(UPDATE, updateCuda, a, scalar, N)
}

double triad(TBB_FLOAT *__restrict__ a, const TBB_FLOAT *__restrict__ b,
             const TBB_FLOAT *__restrict__ c, const TBB_FLOAT scalar,
             const size_t N) {
  DISPATCH(TRIAD, triadCuda, a, b, c, scalar, N)
}

double daxpy(TBB_FLOAT *__restrict__ a, const TBB_FLOAT *__restrict__ b,
             const TBB_FLOAT scalar, const size_t N) {
  DISPATCH(DAXPY, daxpyCuda, a, b, scalar, N)
}

double striad(TBB_FLOAT *__restrict__ a, const TBB_FLOAT *__restrict__ b,
              const TBB_FLOAT *__restrict__ c, const TBB_FLOAT *__restrict__ d,
              const size_t N) {
  DISPATCH(STRIAD, striadCuda, a, b, c, d, N)
}

double sdaxpy(TBB_FLOAT *__restrict__ a, const TBB_FLOAT *__restrict__ b,
              const TBB_FLOAT *__restrict__ c, const size_t N) {
  DISPATCH(SDAXPY, sdaxpyCuda, a, b, c, N)
}

double sum(TBB_FLOAT *__restrict__ a, const size_t N) {
  const size_t perBlock = SUM_ELEMS_PER_THREAD * (size_t)THREAD_BLOCK_SIZE;
  const unsigned int grid = gridSize(N, perBlock);
  const size_t reps = KernelReps[SUM];
  TBB_FLOAT *al;

  GPU_ERROR(cudaMalloc(&al, grid * sizeof(TBB_FLOAT)));

  cudaEvent_t start, stop;
  GPU_ERROR(cudaEventCreate(&start));
  GPU_ERROR(cudaEventCreate(&stop));
  GPU_ERROR(cudaEventRecord(start));
  for (size_t r = 0; r < reps; r++) {
    sumCuda<<<grid, THREAD_BLOCK_SIZE, THREAD_BLOCK_SIZE * sizeof(TBB_FLOAT)>>>(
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
static void calibrateReps(TBB_FLOAT *a, TBB_FLOAT *b, TBB_FLOAT *c, TBB_FLOAT *d,
                   const size_t N) {
  const size_t probeReps = 10;
  const TBB_FLOAT scalar = INIT_SCALAR;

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

  // Resident blocks per SM actually achieved, for the triad kernel as a
  // representative (also reflects register usage and the -b limit)
  const void *func = (const void *)&triadCuda<1>;
  if (VecWidth == 2) {
    func = (const void *)&triadCuda<2>;
  } else if (VecWidth == 4) {
    func = (const void *)&triadCuda<4>;
  }
  const int sharedMem =
      getSharedMemSize(THREAD_BLOCK_SIZE, THREAD_BLOCK_PER_SM, func);
  int activeBlocks = 0;
  GPU_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &activeBlocks, func, THREAD_BLOCK_SIZE, sharedMem));
  const double occupancy = ((double)THREAD_BLOCK_SIZE * (double)activeBlocks) /
                           (double)maxThreadsPerSM * 100.0;
  bool limited = THREAD_BLOCK_PER_SM_SET != 0;
#ifdef THREADBLOCKPERSM
  limited = true;
#endif

  printf(HLINE);
  printf("GPU %d: \t\t %s (%d SMs)\n", CUDA_DEVICE, prop.name,
         prop.multiProcessorCount);
  printf("Thread Block Size: \t %d\n", THREAD_BLOCK_SIZE);
  if (limited) {
    printf("Thread Block Per SM: \t %d requested, %d resident (triad)\n",
           THREAD_BLOCK_PER_SM, activeBlocks);
  } else {
    printf("Thread Block Per SM: \t %d resident (triad, not limited)\n",
           activeBlocks);
  }
  printf("Vector width: \t\t %d (%zu bytes per access)\n", VecWidth,
         VecWidth * sizeof(TBB_FLOAT));
  printf("Occupancy: \t\t %.2f %% \n", occupancy);
}

// Smallest amount of dynamic shared memory (in 128 byte steps) that limits
// func to at most threadBlocksPerSM resident blocks per SM, or 0 if the
// occupancy is already low enough.
static int computeSharedMemSize(const int threadBlockSize,
                                const int threadBlocksPerSM,
                                const void *func) {
  int active = 0;
  GPU_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active, func, threadBlockSize, 0));
  if (active <= threadBlocksPerSM) {
    return 0;
  }

  // Dynamic shared memory above 48 KB requires an explicit opt-in. Without it
  // few blocks per SM cannot be enforced on GPUs with large shared memory
  // (e.g. Hopper, Blackwell) and the launch would fail.
  int device = 0;
  int maxSharedMem = 0;
  GPU_ERROR(cudaGetDevice(&device));
  GPU_ERROR(cudaDeviceGetAttribute(
      &maxSharedMem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  GPU_ERROR(cudaFuncSetAttribute(
      func, cudaFuncAttributeMaxDynamicSharedMemorySize, maxSharedMem));

  // The number of resident blocks does not increase with the shared memory
  // size, so binary search for the smallest size reaching the target.
  const int granularity = 128;
  int lo = 0;                          // known: active > threadBlocksPerSM
  int hi = maxSharedMem / granularity; // candidate
  GPU_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active, func, threadBlockSize, hi * granularity));
  if (active > threadBlocksPerSM) {
    static bool warned = false;
    if (!warned) {
      fprintf(stderr,
              "Warning: cannot limit thread blocks per SM to %d with block "
              "size %d (%d blocks remain resident)\n",
              threadBlocksPerSM, threadBlockSize, active);
      warned = true;
    }
    return hi * granularity;
  }
  while (hi - lo > 1) {
    const int mid = lo + (hi - lo) / 2;
    GPU_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, func, threadBlockSize, mid * granularity));
    if (active > threadBlocksPerSM) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return hi * granularity;
}

// Limit the number of resident thread blocks per SM by requesting dynamic
// shared memory. Only active if a blocks-per-SM limit was requested
// (THREADBLOCKPERSM define or -b option). The result is cached because it is
// needed for every kernel launch and the occupancy queries are expensive.
int getSharedMemSize(int threadBlockSize, int threadBlocksPerSM,
                     const void *func) {
  bool limit = THREAD_BLOCK_PER_SM_SET != 0;
#ifdef THREADBLOCKPERSM
  limit = true;
#endif
  if (!limit) {
    return 0;
  }

  struct CacheEntry {
    const void *func;
    int threadBlockSize;
    int threadBlocksPerSM;
    int sharedMemSize;
  };
  enum { CACHE_SIZE = 256 };
  static CacheEntry cache[CACHE_SIZE];
  static size_t cacheCount = 0;

  const size_t used = cacheCount < CACHE_SIZE ? cacheCount : CACHE_SIZE;
  for (size_t i = 0; i < used; i++) {
    const CacheEntry &e = cache[i];
    if (e.func == func && e.threadBlockSize == threadBlockSize &&
        e.threadBlocksPerSM == threadBlocksPerSM) {
      return e.sharedMemSize;
    }
  }

  const int sharedMemSize =
      computeSharedMemSize(threadBlockSize, threadBlocksPerSM, func);
  cache[cacheCount % CACHE_SIZE] = {func, threadBlockSize, threadBlocksPerSM,
                                    sharedMemSize};
  cacheCount++;
  return sharedMemSize;
}

// Resident blocks per SM of the sum kernel, which is not limited by
// getSharedMemSize (it needs its dynamic shared memory for the reduction).
int sumActiveBlocksPerSM(const int threadBlockSize) {
  int active = 0;
  GPU_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active, (const void *)&sumCuda, threadBlockSize,
      threadBlockSize * sizeof(TBB_FLOAT)));
  return active;
}

// Copy the arrays back to the host one at a time and validate them there,
// so only one array worth of host memory is needed.
static void validateOnHost(const VectorsType vec, const size_t N) {
  TBB_FLOAT expected[4];
  double tolerance;
  if (!validationExpected(Iterations, expected, &tolerance)) {
    validationSkipped(Iterations);
    return;
  }

  TBB_FLOAT *host = (TBB_FLOAT *)malloc(N * sizeof(TBB_FLOAT));
  if (host == NULL) {
    printf("Skipping validation: not enough host memory\n");
    return;
  }

  const TBB_FLOAT *arrays[4] = {vec.a, vec.b, vec.c, vec.d};
  const char *names[4] = {"a", "b", "c", "d"};
  size_t errors = 0;
  for (int i = 0; i < 4; i++) {
    copyToHost(host, arrays[i], N);
    errors += validateArray(names[i], host, N, expected[i], tolerance);
  }
  free(host);

  if (errors == 0) {
    printf("Solution Validates\n");
  }
}

void runBenchmarks(VectorsType vec, const size_t N) {
  if (BenchmarkType != WS) {
    if (TargetTime > 0.0 || FixedReps > 0) {
      fprintf(stderr, "Options -T and -r are not supported with -m l1, l2 "
                      "and sweep\n");
      exit(EXIT_FAILURE);
    }
    // Every sweep measurement is repeated GPU_INCACHE_REPS times
    Iterations = GPU_INCACHE_REPS;
    freeTimer();
    allocateTimer();

    printf(HLINE);
    printf("Running GPU sweep, %zu repetitions per measurement\n", Iterations);
    printf(HLINE);

    switch (BenchmarkType) {
    case GPU_L1:
      runGPUL1Sweep(vec);
      break;
    case GPU_L2:
      runGPUL2Sweep(vec);
      break;
    case GPU_SWEEP:
      runGPUSweep(vec, N);
      break;
    default:;
    }
    freeTimer();
    exit(EXIT_SUCCESS);
  }

  if (TargetTime > 0.0) {
    calibrateReps(vec.a, vec.b, vec.c, vec.d, N);
    // calibration modified the arrays
    initArrays(vec.a, vec.b, vec.c, vec.d, N);
  } else if (FixedReps > 0) {
    for (int k = 0; k < NUMREGIONS; k++) {
      KernelReps[k] = FixedReps;
    }
  }
  if (TargetTime > 0.0 || FixedReps > 0) {
    printf("Kernel repetitions per measurement:");
    for (int k = 0; k < NUMREGIONS; k++) {
      printf(" %zu", KernelReps[k]);
    }
    printf("\n");
  }

  const TBB_FLOAT scalar = INIT_SCALAR;
  TBB_FLOAT *a = vec.a;
  TBB_FLOAT *b = vec.b;
  TBB_FLOAT *c = vec.c;
  TBB_FLOAT *d = vec.d;
  printf("Doing %zu repetitions per kernel\n", Iterations);

  for (size_t k = 0; k < Iterations; k++) {
    PROFILE(INIT, init(b, scalar, N));
    PROFILE(SUM, sum(a, N));
    PROFILE(COPY, copy(c, a, N));
    PROFILE(UPDATE, update(a, scalar, N));
    PROFILE(TRIAD, triad(a, b, c, scalar, N));
    PROFILE(DAXPY, daxpy(a, b, scalar, N));
    PROFILE(STRIAD, striad(a, b, c, d, N));
    PROFILE(SDAXPY, sdaxpy(a, b, c, N));
  }

  if (DataInitVariant == CONSTANT) {
    validateOnHost(vec, N);
  }
}
}
