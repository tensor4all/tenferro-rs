#!/bin/bash
# usage: run.sh <label> <worktree> <threads> <rep>   (one process per case, pinned)
label=$1; wt=$2; th=$3; rep=$4
cpus=2; [ "$th" -gt 1 ] && cpus=0-7
D=$(dirname "$(readlink -f "$0")")
out=$D/$label-t$th-r$rep.csv
{ echo "# label=$label threads=$th rep=$rep taskset=$cpus host=$(hostname) $(date -u +%FT%TZ) rev=$(git -C $wt rev-parse --short HEAD)"
  echo "# case,threads,mode,warmup,samples,median_us,min_us,p90_us,cold_first_us"
  for c in tiny mlp chain churn svd64 svd512; do for m in jvp jvp_rec; do D3_MODES=$m taskset -c $cpus $wt/target/release/examples/d3_jvp $c $th; done; done
} > $out 2>&1
