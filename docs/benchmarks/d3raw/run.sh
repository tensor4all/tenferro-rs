#!/bin/bash
# usage: run.sh <label> <worktree> <threads> <rep>
label=$1; wt=$2; th=$3; rep=$4
cpus=2; [ "$th" -gt 1 ] && cpus=0-7
out=$HOME/work/tf-2793-d3/docs/benchmarks/d3raw/$label-t$th-r$rep.csv
mkdir -p $(dirname $out)
{ echo "# label=$label threads=$th rep=$rep taskset=$cpus host=$(hostname) $(date -u +%FT%TZ) rev=$(git -C $wt rev-parse --short HEAD)"
  echo "# case,threads,mode,warmup,samples,median_us,min_us,p90_us,cold_first_us"
  for c in tiny mlp chain churn; do taskset -c $cpus $wt/target/release/examples/d3_ad $c $th; echo "# affinity: $(grep Cpus_allowed_list /proc/self/status | cut -f2) (taskset child)"; done
  for n in 64 512; do taskset -c $cpus $wt/target/release/examples/d3_svd $n $th; done
} > $out 2>&1
