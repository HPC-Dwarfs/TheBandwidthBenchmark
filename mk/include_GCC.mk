CC   = gcc
LD = $(CC)

ifeq ($(ENABLE_OPENMP),true)
OPENMP   = -fopenmp
endif

VERSION  = --version
# -fno-tree-loop-distribute-patterns prevents GCC from replacing the copy and
# init loops with memcpy/memset calls, which may use non-temporal stores and
# would measure different store semantics than the other kernels.
CFLAGS   = -O3 -ffast-math -march=native -fno-tree-loop-distribute-patterns -std=c99 $(OPENMP)
# -ffast-math at link time enables flush-to-zero/denormals-are-zero (GCC)
LFLAGS   = -ffast-math $(OPENMP)
DEFINES  = -D_GNU_SOURCE
INCLUDES =
LIBS     =
