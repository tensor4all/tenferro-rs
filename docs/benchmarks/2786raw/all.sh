#!/bin/bash
D=$(dirname "$(readlink -f "$0")")
B=$HOME/work/tf-2786-base; A=$HOME/work/tf-2786
for rep in 1 2 3; do $D/run.sh before_6994dbc0 $B 1 $rep; $D/run.sh after $A 1 $rep; done
for rep in 1 2; do $D/run.sh before_6994dbc0 $B 8 $rep; $D/run.sh after $A 8 $rep; done
for lab in before_6994dbc0:$B after:$A; do l=${lab%%:*}; w=${lab#*:}; taskset -c 2 $w/target/release/examples/d3_jvp_first_use 30 > $D/first-use-$l.txt 2>&1; done
taskset -c 2 $B/target/release/examples/d3_jvp churnexp 1 > $D/churnexp-note-before.txt 2>&1
touch /tmp/jvp-bench-done
