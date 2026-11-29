CC   = clang
LD = $(CC)

DEFINES  = -D_GNU_SOURCE
INCLUDES =
LIBS     =

ifeq ($(ENABLE_OPENMP),true)
OPENMP   = -fopenmp
LFLAGS   = $(OPENMP)

# Apple clang on MacOS ships without OpenMP runtime support: use libomp
# (Homebrew: brew install libomp, MacPorts: port install libomp).
# Set LIBOMP_PREFIX to override the auto-detected install location.
ifeq ($(shell uname -s),Darwin)
ifneq (,$(findstring Apple,$(shell $(CC) --version 2>/dev/null)))
LIBOMP_PREFIX ?= $(firstword $(shell brew --prefix libomp 2>/dev/null) \
                  $(wildcard /opt/homebrew/opt/libomp /usr/local/opt/libomp /opt/local))
ifeq (,$(wildcard $(LIBOMP_PREFIX)/include/omp.h $(LIBOMP_PREFIX)/include/libomp/omp.h))
$(error Apple clang requires libomp for OpenMP. Install it (brew install libomp), \
        set LIBOMP_PREFIX, or set ENABLE_OPENMP=false)
endif
OPENMP    = -Xpreprocessor -fopenmp
ifneq (,$(wildcard $(LIBOMP_PREFIX)/include/libomp/omp.h))
# MacPorts layout
INCLUDES += -I$(LIBOMP_PREFIX)/include/libomp
LFLAGS    = -L$(LIBOMP_PREFIX)/lib/libomp -Wl,-rpath,$(LIBOMP_PREFIX)/lib/libomp
else
# Homebrew layout
INCLUDES += -I$(LIBOMP_PREFIX)/include
LFLAGS    = -L$(LIBOMP_PREFIX)/lib -Wl,-rpath,$(LIBOMP_PREFIX)/lib
endif
LIBS     += -lomp
endif
endif
endif

VERSION  = --version
# -march=native enables the host SIMD extensions (AVX2/AVX-512 on x86), without
# it x86 builds are limited to SSE2. On AArch64 -mcpu=native is equivalent.
CFLAGS   = -O3 -ffast-math -march=native -std=c99 $(OPENMP)
#CFLAGS   = -Ofast -fnt-store=aggressive  -std=c99 $(OPENMP) #AMD CLANG
