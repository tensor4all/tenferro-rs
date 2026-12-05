#!/bin/bash
# usage: run.sh <label> <worktree> <threads> <rep>
label=$1; wt=$2; th=$3; rep=$4
cpus=2; [ "$th" -gt 1 ] && cpus=0-7
out=/tmp/b3/$label-t$th-r$rep.csv
{ echo "# label=$label threads=$th rep=$rep taskset=$cpus host=$(hostname) $(date -u +%FT%TZ) rev=$(git -C $wt rev-parse --short HEAD) boost=$(cat /sys/devices/system/cpu/cpufreq/boost) gov=$(cat /sys/devices/system/cpu/cpu2/cpufreq/scaling_governor) load=$(cut -d' ' -f1 /proc/loadavg)"
  for c in tiny mlp chain churn; do taskset -c $cpus $wt/target/release/examples/d3_ad $c $th; done
  for c in tiny mlp chain churn; do for m in jvp jvp_rec; do D3_MODES=$m taskset -c $cpus $wt/target/release/examples/d3_jvp $c $th; done; done
} > $out 2>&1
