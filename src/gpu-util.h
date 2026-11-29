/* Copyright (C) NHR@FAU, University Erlangen-Nuremberg.
 * All rights reserved. This file is part of TheBandwidthBenchmark.
 * Use of this source code is governed by a MIT style
 * license that can be found in the LICENSE file. */
#ifndef GPU_UTIL_H
#define GPU_UTIL_H

#include "portability.h"
#include <stdio.h>
#include <stdlib.h>

// Abort with a message if a CUDA/HIP runtime call fails
#define GPU_ERROR(ans)                                                         \
  do {                                                                         \
    gpuAssert((ans), __FILE__, __LINE__);                                      \
  } while (0)

static inline void gpuAssert(cudaError_t code, const char *file, int line) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: \"%s\" in %s:%d\n", cudaGetErrorString(code),
            file, line);
    exit(EXIT_FAILURE);
  }
}

#endif // GPU_UTIL_H
