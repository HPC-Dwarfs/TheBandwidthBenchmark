#!/bin/bash -l

# Plot the GPU L2 cache sweep (-m l2) as bandwidth vs. dataset size.
# Usage: l2_dataset_size_vs_bandwidth_plot.sh [dat_file] [png_file]

dat_file="${1:-./dat/L2.dat}"
png_file="${2:-./plots/L2.png}"

if [[ ! -f "$dat_file" ]]; then
  echo "Data file ${dat_file} not found."
  exit 1
fi

mkdir -p "$(dirname "$png_file")"

# Use the sweep header (e.g. "GPU Sweep: L2 (double precision)") as title
title=$(head -n 1 "$dat_file" | sed -e 's/^#[[:space:]]*//')
[[ -z "$title" ]] && title="L2 bandwidth"

echo "Plotting ${dat_file} -> ${png_file}"

gnuplot -persist <<EOF
set terminal pngcairo size 1200,800 enhanced font 'Arial,16'
set output '${png_file}'
set title "${title}"
set xlabel "Dataset Size [MB]"
set ylabel "Bandwidth [GB/s]"
set grid x,y mx
set mxtics 10
set yrange [0:]
set logscale x
set datafile commentschars "#"
plot '${dat_file}' using 2:3 with linespoints title "L2" pointsize 1.5 pointtype 7 lw 4 lt 7
EOF
