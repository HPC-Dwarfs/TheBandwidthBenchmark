# The Bandwidth Benchmark

This is a collection of simple streaming kernels. Its primary purpose is to
measure the maximum sustained main memory bandwidth of CPU and GPU systems.
It also offers a mode to measure the complete memory
hierarchy using sequential or parallel throughput execution.
You may want to take a look at
<https://github.com/RRZE-HPC/TheBandwidthBenchmark/wiki> for a collection of
results created using TheBandwidthBenchmark.

## Overview

The benchmark is heavily inspired by John McCalpin's
<https://www.cs.virginia.edu/stream/> benchmark.

It contains the following streaming kernels with corresponding data access
pattern (Notation: S - store, L - load, WA - write allocate). All variables are
vectors, s is a scalar:

- init (S1, WA): Initilize an array: `a = s`. Store only.
- sum (L1): Vector reduction: `s += a`. Load only.
- copy (L1, S1, WA): Classic memcopy: `a = b`.
- update (L1, S1): Update vector: `a = a * scalar`. Also load + store but
  without write allocate.
- triad (L2, S1, WA): Stream triad: `a = b + c * scalar`.
- daxpy (L2, S1): Daxpy: `a = a + b * scalar`.
- striad (L3, S1, WA): Schoenauer triad: `a = b + c * d`.
- sdaxpy (L3, S1): Schoenauer triad without write allocate: `a = a + b * c`.

## Getting Started

To build and run **The Bandwidth Benchmark**, you only need a compiler and GNU
make.

1. **Install a supported compiler**
   - GCC
   - Clang
   - Intel ICX
   - NVCC (for CUDA builds)
   - HIP (for AMD GPU builds)

2. **Clone the repository**

   ```sh
   git clone https://github.com/RRZE-HPC/TheBandwidthBenchmark.git

   cd TheBandwidthBenchmark
   ```

3. **(Optional) Adjust configuration**

   `config.mk` is not under version control. On the first `make` it is created
   from `mk/config-default.mk` and the build stops so you can review it. Edit
   `config.mk` to change the default problem size, enable OpenMP, set GPU
   launch parameters, etc., then run `make` again.

4. **Build**

   CPU: `make`

   GPU (set `TOOLCHAIN=NVCC` in `config.mk`): `make`

   See the full [Build](#build) section for more details.

5. **Usage**

   ```sh
   ./bwbench-<TOOLCHAIN>
   ```

   See the full [Usage](#usage) section for more details.

   Get _Help_ on command line arguments:

   ```sh
   ./bwbench-<TOOLCHAIN> -h
   ```

## Build

### CPU Build

1. Configure the tool chain and additional options in `config.mk` (created from
   `mk/config-default.mk` on the first `make`):

```make
# Supported: GCC, CLANG, ICX, NVCC, HIP
TOOLCHAIN ?= GCC
ENABLE_OPENMP ?= true
ENABLE_LIKWID ?= false
# Floating point precision of the benchmark arrays: DP (double) or SP (single)
DATA_TYPE ?= DP

#Feature options
# 4GB dataset for desktop systems
OPTIONS  =  -DSIZE=125000000ull
# 40GB dataset for server systems
# OPTIONS  =  -DSIZE=1250000000ull
OPTIONS +=  -DNTIMES=10
# Enable to enforce AVX512 streaming stores
#OPTIONS +=  -DAVX512_INTRINSICS
OPTIONS +=  -DARRAY_ALIGNMENT=64
#OPTIONS +=  -DVERBOSE_AFFINITY
#OPTIONS +=  -DVERBOSE_DATASIZE
#OPTIONS +=  -DVERBOSE_TIMER
```

`DATA_TYPE` selects double (`DP`, default) or single (`SP`) precision arrays
for CPU and GPU builds. `SIZE` is a number of elements, so an `SP` build with
the same `SIZE` uses half the memory; `-s` is always in GB. `AVX512_INTRINSICS`
is only available for `DP`. Run `make distclean` after changing `DATA_TYPE`.

The verbosity options enable detailed output about affinity settings, allocation
sizes, and timer resolution. If you uncomment `-DVERBOSE_AFFINITY` the processor
id every thread is currently scheduled on and the complete affinity mask for
every thread is printed.

_Notice:_ OpenMP involves significant overhead through barrier cost, especially
on systems with many memory domains. The default problem size is set to 4GB to
have enough work vs overhead. If you suspect that the result should be better
you may try to further increase the problem size. This can be done either by
change the `SIZE` define or using the command line option `-s <SIZE>`. To
compare to original stream results on X86 systems you have to ensure that
streaming store instructions are used. If the configured tool chain does not
generate streaming stores you can enable `-DAVX512_INTRINSICS` on processors
that support AVX512. This enables to use intrinsics instead of
compiler generated code.

- Build with:

```sh
make
```

You can build multiple tool chains in the same directory, but notice that the
Makefile is only acting on the one currently set. Intermediate build results are
located in the `./build/<TOOLCHAIN>` directory.

- Clean up intermediate build results for active tool chain, data files and plots with:

```sh
make clean
```

Clean all build results for all tool chains:

```sh
make distclean
```

- Optional targets:

Generate assembler:

```sh
make asm
```

The assembler files will also be located in the `./build/<TOOLCHAIN>` directory.

Reformat all source files using `clang-format` (only works if `clang-format` is
in your path):

```sh
make format
```

---

### GPU Build (NVIDIA CUDA)

When building bwbench with CUDA support, several compile-time parameters can be
tuned to optimize performance on different NVIDIA GPU architectures.

```make
# Supported: GCC, CLANG, ICX, NVCC, HIP
TOOLCHAIN ?= NVCC
ENABLE_OPENMP ?= false
ENABLE_LIKWID ?= false
DATA_TYPE ?= DP

OPTIONS  =  -DSIZE=120000000ull
OPTIONS +=  -DNTIMES=10
OPTIONS +=  -DARRAY_ALIGNMENT=64
OPTIONS +=  -DTHREADBLOCKSIZE=1024
OPTIONS +=  -DTHREADBLOCKPERSM=2
```

#### GPU Tuning Parameters

##### `THREADBLOCKSIZE` (default = half the maximum threads per SM)

Defines the CUDA thread block size used for the benchmark kernels (i.e., the
number of threads per block).

- Typical values: 128, 256, 512, 1024
- Larger block sizes may improve occupancy for some architectures, but not all GPUs benefit equally.
- This parameter **has the highest priority** when determining the kernel launch configuration.

##### `THREADBLOCKPERSM` (default = not limited)

Defines the _requested_ number of thread blocks per Streaming Multiprocessor
(SM). This allows you to control occupancy and tailor the workload to your
specific GPU.

- Example: setting `THREADBLOCKPERSM=2` requests that the runtime attempt to schedule two blocks per SM.

---

#### Interaction Between `THREADBLOCKSIZE` and `THREADBLOCKPERSM`

`THREADBLOCKSIZE` **always takes precedence** when determining kernel execution parameters:

1. The program first attempts to launch kernels with the given `THREADBLOCKSIZE`.
2. It then checks whether the GPU can support the requested `THREADBLOCKPERSM` with that block size.
3. **If the target `THREADBLOCKPERSM` is achievable** given hardware limits and the selected `THREADBLOCKSIZE`, the program uses it.
4. **If not**, the program automatically falls back to the _maximum feasible_ blocks per SM for the given thread block size.

## Usage

To run the benchmark call:

```sh
./bwbench-<TOOLCHAIN> [Command-Line-Arguments]
```

### Command Line Arguments

`NOTICE:` Command Line Arguments override the **OPTIONS** set in `config.mk`

| Option | Argument     | Description                                                                                                                 |
| ------ | ------------ | --------------------------------------------------------------------------------------------------------------------------- |
| `-h`   | —            | Show help text.                                                                                                             |
| `-m`   | `<type>`     | Benchmark type. CPU builds:<br>• `ws` — Worksharing (default)<br>• `tp` — Throughput<br>• `seq` — Sequential<br>GPU builds:<br>• `ws` — Fixed size run (default)<br>• `l1` — L1 cache sweep<br>• `l2` — L2 cache sweep<br>• `sweep` — Sweep over thread block sizes and thread blocks per SM |
| `-s`   | `<float>`    | Size in GB (2^30 bytes) of all four vectors together, fractions allowed (e.g. `0.5`).                                       |
| `-n`   | `<int>`      | Number of iterations, at least 2 (the first one is a warm-up and excluded from the statistics).                             |
| `-i`   | `<type>`     | Data initialization type. Valid values:<br>• `constant` (default) <br>• `random`                                            |
| `-d`   | `<int>`      | _(GPU-enabled builds only)_ GPU ID on which the program should run. (default = 0)                                           |
| `-t`   | `<int>`      | _(GPU-enabled builds only)_ Thread Block Size (default = half the maximum threads per SM)                                   |
| `-b`   | `<int>`      | _(GPU-enabled builds only)_ Limit of resident thread blocks per SM, enforced via dynamic shared memory (default = no limit) |
| `-T`   | `<seconds>`  | _(GPU-enabled builds only)_ Target runtime per measurement. Kernel repetitions are calibrated automatically per kernel.      |
| `-r`   | `<long int>` | _(GPU-enabled builds only)_ Fixed number of back-to-back kernel launches per measurement (ignored if `-T` is given).        |
| `-v`   | `<int>`      | _(GPU-enabled builds only)_ Vector width in elements per load/store: `1` (default), `2` or `4` (16 or 32 byte in double precision). Not used by `sum`. |

In default mode the benchmark will output the results similar to the STREAM
benchmark. Results are validated (on GPUs the arrays are copied back to the host
for validation).

### Long-running GPU measurements

On modern GPUs a single kernel sweep over the default data set takes well below
a millisecond. For power/energy measurements or sampling-based profiling it is
often desirable that each timed region runs for seconds. With `-T <seconds>`
every kernel is launched repeatedly back-to-back within one timed region; the
number of repetitions is calibrated per kernel so that each measurement takes
roughly the requested time:

```sh
./bwbench-NVCC -T 1
```

Alternatively `-r <n>` uses a fixed repetition count for all kernels. The
reported times are then the duration of the complete region (all repetitions),
and the bandwidth accounts for all repetitions. A `Reps` column is added to the
output. Timing on the GPU uses CUDA/HIP events.

### GPU sweep modes

The GPU-specific modes write their results to the `./dat` directory, one line
per measurement, each repeated 50 times (the minimum time is used for the
rate). `-T` and `-r` cannot be combined with these modes.

* `-m l1`: L1 cache bandwidth. One thread block of 512 threads per SM
  repeatedly reads a per-block working set growing from 8 KB to over 200 MB
  (`dat/L1.dat`). Takes several minutes.
* `-m l2`: L2 cache bandwidth. A large grid reads a shared buffer growing
  from below 1 MB to several GB, so the data shows the transition from L2 to
  device memory (`dat/L2.dat`). Needs up to about 2.6 GB (DP) of device memory
  in addition to the benchmark arrays. Plot the result with `make plot_l2`.
* `-m sweep`: runs all streaming kernels with the data set size given by
  `SIZE`/`-s` for every thread block size (steps of 64) and every possible
  number of thread blocks per SM (one file per kernel, e.g. `dat/Triad.dat`).
  The blocks per SM limit is enforced via dynamic shared memory and does not
  apply to `sum`.

The L1 and L2 kernels are based on
[gpu-benches](https://github.com/te42kyfo/gpu-benches).

---

### (CPU only) Sequential vs Throughput mode: Sweeping over a range of problem size

Apart from the default parallel work sharing mode with fixed problem size
TheBandwidthBenchmark also supports two modes with varying problem sizes:
sequential (call with `seq` mode option) and throughput (call with `tp` mode
option). These are intended for scanning the complete memory hierarchy instead
of only the main memory domain. See below for details on how to use those modes.

**NOTICE:** The `seq` and `tp` modes may take up to 30m or more, depending on
the system.

These 2 modes perform a sweep over different array sizes ranging from N = 100
until the **array size N** specified in `config.mk` or with `-s`.

In throughput mode every thread works on its own private copy of all arrays,
initialized before the time measurement, and the sweep ends at N divided by
the number of threads, so the total data set never exceeds the one of the
worksharing mode. The reported data set size is the total of all threads.

- **Sequential** - Runs TheBandwidthBenchmark in sequential mode for all kernels. Command to run in sequential mode:

```sh
./bwbench-<TOOLCHAIN> -m seq
```

- **Throughput (Multi-threaded)** - Runs TheBandwidthBenchmark in multi-threaded mode for all kernels. Requires flag **ENABLE_OPENMP=true** in `config.mk`.
  Command to run in throughput mode:

```sh
./bwbench-<TOOLCHAIN> -m tp
```

Each of these modes output the results for each individual kernel.

The output files will be created in the `./dat` directory.

#### Visualizing the data from the Sequential/Throughput modes

`Required:` **Gnuplot 5.2+**

The user can visualize the outputs from the `./dat` directory using the provided
gnuplot scripts. The scripts are located in `./gnuplot_scripts` directory where a
bash file takes care of generating and executing the gnuplot commands. The plots
can then be found in the `./plots` directory.

There are 2 ways you can visualize the output:

- **Plotting Array Size (N) vs Bandwidth (GB/s)** - this mode creates plot with
  the Array Size (N) on x-axis and Bandwidth (GB/s) on y-axis. The Array size (N)
  will be the same for each kernel. Use this makefile command to generate this
  type of plot:

```sh
make plot
```

- **Plotting Dataset Size (MB) vs Bandwidth (GB/s)** - this mode creates plot
  with the Dataset Size (MB) on x-axis and Bandwidth (GB/s) on y-axis. The Dataset
  size (MB) will be the different for each kernel. For example the total dataset
  for Init kernel will be 4x times less than the total dataset size for the STriad
  kernel.

```sh
make plot_dataset
```

The script also generates a combined plot with bandwidths from all the kernels
into one plot.

---

### Thread pinning

For threaded execution it is recommended to control thread affinity. On Linux
the benchmark prints a warning if the OpenMP threads are not pinned. We
recommend to use `likwid-pin` for setting the number of threads used and to
control thread affinity:

```sh
likwid-pin -C 0-3 ./bwbench-GCC
```

Example output for threaded execution:

```txt
-------------------------------------------------------------
[pthread wrapper]
[pthread wrapper] MAIN -> 0
[pthread wrapper] PIN_MASK: 0->1  1->2  2->3
[pthread wrapper] SKIP MASK: 0x0
        threadid 140271463495424 -> core 1 - OK
        threadid 140271455102720 -> core 2 - OK
        threadid 140271446710016 -> core 3 - OK
OpenMP enabled, running with 4 threads
----------------------------------------------------------------------------
Function      Rate(GB/s)  Rate(GFlop/s)  Avg time     Min time     Max time
Init              22.11      -          0.014800     0.014500     0.016500
Sum               46.81        5.85     0.007700     0.006800     0.014000
Copy              30.98      -          0.020700     0.020700     0.020800
Update            43.78        2.74     0.014700     0.014600     0.014800
Triad             34.48        2.87     0.028200     0.027800     0.030500
Daxpy             45.91        3.83     0.021400     0.020900     0.024200
STriad            37.50        2.34     0.034900     0.034100     0.038800
SDaxpy            46.82        2.93     0.028100     0.027300     0.032500
----------------------------------------------------------------------------
Solution Validates
```

If `likwid-pin` is not available you can pin the threads with the standard
OpenMP environment variables, e.g.:

```sh
OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=close ./bwbench-GCC
```


## Scaling runs

Apart from the highest sustained memory bandwidth also the scaling behavior
within memory domains is an important system property.

There is a helper script downloadable at
<https://github.com/RRZE-HPC/TheBandwidthBenchmark/wiki/util/extractResults.pl>
that creates a text result file from multiple runs that can be used as input to
plotting applications as gnuplot and xmgrace. This involves two steps: Executing
the benchmark runs and creating the data file.

To run the benchmark for different thread counts within a memory domain execute
(this assumes bash or zsh):

```sh
for nt in 1 2 4 6 8 10; do likwid-pin -q -C E:M0:$nt:1:2 ./bwbench-ICC > dat/emmy-$nt.txt; done
```

It is recommended to just use one thread per core in case the processor supports
hyperthreading. Use whatever stepping you like, here a stepping of two was used.
The `-q` option suppresses output from `likwid-pin`. Above line uses the
expression based syntax, on systems with hyperthreading enabled (check with,
e.g., `likwid-topology`) you have to skip the other hardware threads on each
core. For above system with 2 hardware threads per core this results in `-C
E:M0:$nt:1:2`, on a system with 4 hardware threads per core you would need `-C
E:M0:$nt:1:4`. The string before the dash (here emmy) can be arbitrary, but the
the extraction script expects the thread count after the dash. Also the file
ending has to be `.txt`. Please check with a text editor on some result files if
everything worked as expected.

To extract the results and output in a plot table format execute:

```sh
./extractResults.pl ./dat
```

The script will pick up all result files in the directory specified and create a
column format output file. In this case:

```txt
#nt     Init    Sum     Copy    Update  Triad   Daxpy   STriad  SDaxpy
1       4109    11900   5637    8025    7407    9874    8981    11288
2       8057    22696   11011   15174   14821   18786   17599   21475
4       15602   39327   21020   28197   27287   33633   31939   37146
6       22592   45877   29618   37155   36664   40259   39911   41546
8       28641   46878   35763   40111   40106   41293   41022   41950
10      33151   46741   38187   40269   39960   40922   40567   41606
```

Please be aware the single core memory bandwidth as well as the scaling behavior
depends on the frequency settings.

## Support for clangd language server

The Makefile will generate a `.clangd` configuration to correctly set all
options for the clang language server. This is only important if you use an
editor with LSP support and want to edit or explore the source code.
It is required to use GNU Make 4.0 or newer. While older make versions will
work, the generation of the `.clangd` configuration for the clang language
server will not work. The default Make version included in MacOS is 3.81! Newer make
versions can be easily installed on MacOS using the
[Homebrew](https://brew.sh/) package manager.

An alternative is to use [Bear](https://github.com/rizsotto/Bear), a tool that
generates a compilation database for clang tooling. This method also will enable
to jump to any definition without previously opened buffer. You have to build
TheBandwidthBenchmark one time with Bear as a wrapper:

```sh
bear -- make
```

## Caveats

A few known issues, based on the experience with specific compilers.

- Intel oneAPI DPC++/C++ Compiler 2023.2.0 (icx/icpx compiler):
  - NonTemporal Stores (aka Streaming Stores): We leave the choice to the user whether to use NT stores or not.
    - If the user wants to use NT stores using `-qopt-streaming-stores=always` compiler flag, then the user has to avoid using the `-ffreestanding` compiler flag. This will not generate NT instructions, but generates calls to `__libirc_nontemporal_store@PLT` in the assembly.
    - For the Througput mode with OpenMP, the icx/icpx compiler does not respect the `nontemporal()` clause with the OpenMP `simd` directive.

    It's recommended not to use NT stores if the user wants to measure cache hierarchy bandwidth using the Sequential or Throughput mode.
