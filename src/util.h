/* Copyright (C) NHR@FAU, University Erlangen-Nuremberg.
 * All rights reserved. This file is part of TheBandwidthBenchmark.
 * Use of this source code is governed by a MIT style
 * license that can be found in the LICENSE file. */
#ifndef UTIL_H_
#define UTIL_H_

#if defined(_NVCC) || defined(_HIP)
#define _GPU
#endif

#define HLINE "------------------------------------------------------------------------\n"

#define BANNER                                                                           \
  "_|                            _|_|_|                                  _|  "           \
  "      \n"                                                                             \
  "_|_|_|    _|      _|      _|  _|    _|    _|_|    _|_|_|      _|_|_|  "               \
  "_|_|_|    \n"                                                                         \
  "_|    _|  _|      _|      _|  _|_|_|    _|_|_|_|  _|    _|  _|        _|  "           \
  "  _|  \n"                                                                             \
  "_|    _|    _|  _|  _|  _|    _|    _|  _|        _|    _|  _|        _|  "           \
  "  _|  \n"                                                                             \
  "_|_|_|        _|      _|      _|_|_|      _|_|_|  _|    _|    _|_|_|  _|  "           \
  "  _|  \n"

#ifndef MIN
#define MIN(x, y) ((x) < (y) ? (x) : (y))
#endif

#ifndef MAX
#define MAX(x, y) ((x) > (y) ? (x) : (y))
#endif

#ifndef ABS
#define ABS(a) ((a) >= 0 ? (a) : -(a))
#endif

// Floating point type of the benchmark arrays, selected with DATA_TYPE in
// config.mk (PRECISION=1: single, PRECISION=2: double).
#ifndef PRECISION
#define PRECISION 2
#endif

#if PRECISION == 1
#define TBB_FLOAT float
#define PRECISION_NAME "single"
#else
#define TBB_FLOAT double
#define PRECISION_NAME "double"
#endif

typedef struct {
  TBB_FLOAT *a;
  TBB_FLOAT *b;
  TBB_FLOAT *c;
  TBB_FLOAT *d;
} VectorsType;

// isfinite() may be folded to true under -ffast-math (-ffinite-math-only),
// this checks the exponent bits instead. Defined in validate.c.
extern int isFiniteValue(double x);

#define DEBUG_MESSAGE debug_printf
#define FPRINTF(...)                                                                     \
  if (fprintf(__VA_ARGS__) < 0) {                                                        \
    printf("%s:%d Error writing to file\n", __FILE__, __LINE__);                         \
  }

#endif
