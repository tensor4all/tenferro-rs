#!/bin/bash
D=$HOME/work/tf-2793-d3/docs/benchmarks/d3raw
run() { # label wt th rep
  cpus=2; [ "$3" -gt 1 ] && cpus=0-7
  { echo "# label=$1 threads=$3 rep=$4 taskset=$cpus host=$(hostname) $(date -u +%FT%TZ) rev=$(git -C $2 rev-parse --short HEAD) (svd only)"
    echo "# case,threads,mode,warmup,samples,median_us,min_us,p90_us,cold_first_us"
    for n in 64 512; do taskset -c $cpus $2/target/release/examples/d3_svd $n $3; done; } > $D/svd-$1-t$3-r$4.csv 2>&1
}
for rep in 1 2 3; do run base6e8f333e $HOME/work/tf-2793-base 1 $rep; run main_adcc6fa0 $HOME/work/tf-2793-d3 1 $rep; done
for rep in 1 2; do run base6e8f333e $HOME/work/tf-2793-base 8 $rep; run main_adcc6fa0 $HOME/work/tf-2793-d3 8 $rep; done
touch /tmp/claude-1000/-tmp/94cc1bd5-3b1c-4f8e-b9a7-571e88ea4c7e/scratchpad/h/SVDDONE
