/* Copyright (C) NHR@FAU, University Erlangen-Nuremberg.
 * All rights reserved. This file is part of TheBandwidthBenchmark.
 * Use of this source code is governed by a MIT style
 * license that can be found in the LICENSE file. */
#include "portability.h"
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

extern "C" {
#include "cli.h"
#include "constants.h"
#include "kernels.h"
#include "profiler.h"
#include "timing.h"
#include "util.h"
}

// L1 cache bandwidth sweep, based on the gpu-l1-cache benchmark from
// https://github.com/te42kyfo/gpu-benches. Every thread block repeatedly reads
// a working set of 2 * N elements, which fits into the L1 cache of one SM for
// small N. The block size is fixed because all sweep sizes must be multiples
// of it.
#ifndef GPU_L1_BLOCKSIZE
#define GPU_L1_BLOCKSIZE 512
#endif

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

/**
 * @brief Throughput-optimized micro-benchmark kernel for the GPU L1 cache
 *
 * @tparam N         Number of elements of each of the two read streams.
 * @tparam iters     Number of outer loop repetitions.
 * @tparam BLOCKSIZE Stride of the inner loop, equal to blockDim.x.
 */
template <size_t N, int iters, int BLOCKSIZE>
__global__ void l1Kernel(TBB_FLOAT *__restrict__ a,
                         const TBB_FLOAT *__restrict__ b, int zero) {
  TBB_FLOAT localSum = (TBB_FLOAT)0;

  b += threadIdx.x;

#pragma unroll((N / BLOCKSIZE) > 32                                            \
                   ? 1                                                         \
                   : (32 / ((N / BLOCKSIZE) > 0 ? (N / BLOCKSIZE) : 1)))
  for (int iter = 0; iter < iters; iter++) {
    // zero is always 0, it only prevents the compiler from hoisting the loads
    b += zero;
    auto b2 = b + N;

#pragma unroll((N / BLOCKSIZE) >= 64                                           \
                   ? 32                                                        \
                   : ((N / BLOCKSIZE) > 0 ? (N / BLOCKSIZE) : 1))
    for (size_t i = 0; i < N; i += BLOCKSIZE) {
      localSum += b[i] * b2[i];
    }

    localSum *= (TBB_FLOAT)1.3;
  }

  // Never true, keeps the computation alive
  if (localSum == (TBB_FLOAT)1233) {
    a[threadIdx.x] += localSum;
  }
}

#define L1_ITERS(SIZE) (1000000000 / (SIZE) + 2)

#define DISPATCH_CASE(SIZE)                                                    \
  case SIZE:                                                                   \
    static_assert((SIZE) % GPU_L1_BLOCKSIZE == 0,                              \
                  "L1 sweep sizes must be multiples of GPU_L1_BLOCKSIZE");     \
    l1Kernel<SIZE, L1_ITERS(SIZE), GPU_L1_BLOCKSIZE>                           \
        <<<numBlocks, GPU_L1_BLOCKSIZE>>>(a, b, 0);                            \
    break;

/* Sweep sizes: multiples of 512 growing by about 1.2x, up to ~14M elements */
#define FOR_EACH_SWEEP_SIZE(X)                                                 \
  X(512) X(1024) X(1536) X(2048) X(2560) X(3072) X(3584) X(4096) X(5120)       \
  X(6144) X(7680) X(9216) X(11264) X(13312) X(16384) X(19456) X(23552)         \
  X(28160) X(33792) X(40960) X(49152) X(58880) X(70656) X(84992) X(101888)     \
  X(122368) X(146944) X(176128) X(211456) X(253952) X(304640) X(365568)        \
  X(438784) X(526336) X(631808) X(758272) X(909824) X(1091584) X(1310208)     \
  X(1572352) X(1886720) X(2264064) X(2717184) X(3260416) X(3912704)            \
  X(4695552) X(5634560) X(6761472) X(8113664) X(9736704) X(11683840)           \
  X(14020608)

extern "C" {

// Launch the l1Kernel instantiation for problemSize and return the elapsed
// time in seconds.
static double gpuSweepL1Kernel(TBB_FLOAT *a, const TBB_FLOAT *b,
                               const size_t problemSize, const int numBlocks) {
  GPU_ERROR(cudaDeviceSynchronize());
  const double start = getTimeStamp();

  switch (problemSize) {
    FOR_EACH_SWEEP_SIZE(DISPATCH_CASE)
  default:
    fprintf(stderr, "Error: no l1Kernel instantiation for size %zu\n",
            problemSize);
    exit(EXIT_FAILURE);
  }
  GPU_ERROR(cudaGetLastError());
  GPU_ERROR(cudaDeviceSynchronize());

  return getTimeStamp() - start;
}

void runGPUL1Sweep(VectorsType vec) {
  cudaDeviceProp prop;
  int deviceId;
  GPU_ERROR(cudaGetDevice(&deviceId));
  GPU_ERROR(cudaGetDeviceProperties(&prop, deviceId));

  // One thread block per SM
  const int numThreadBlocks = prop.multiProcessorCount;

#define GENERATE_ARRAY_ELEMENT(SIZE) SIZE,
  const size_t sweepSizes[] = {FOR_EACH_SWEEP_SIZE(GENERATE_ARRAY_ELEMENT)};
#undef GENERATE_ARRAY_ELEMENT
  const size_t numSweepSizes = sizeof(sweepSizes) / sizeof(sweepSizes[0]);

  gpuProfilerOpenFile(GPU_REGION_L1, "L1");

  for (size_t i = 0; i < numSweepSizes; i++) {
    const size_t problemSize = sweepSizes[i];
    const int iter = L1_ITERS(problemSize);

    // Two read streams of problemSize elements, shifted by up to
    // Iterations - 1 elements between repetitions.
    const size_t bufferSize = 2 * problemSize + i * 2048 + Iterations;
    reinitSweepBuffers(&vec.a, GPU_L1_BLOCKSIZE + Iterations, &vec.b,
                       bufferSize);

    for (size_t k = 0; k < Iterations; k++) {
      Timings[0][k] = gpuSweepL1Kernel(vec.a + k, vec.b + k, problemSize,
                                       numThreadBlocks);
    }

    gpuProfilerPrintLine(problemSize, iter, GPU_L1_BLOCKSIZE, numThreadBlocks,
                         GPU_REGION_L1);
  }

  gpuProfilerCloseFile();
}

} /* extern "C" */
