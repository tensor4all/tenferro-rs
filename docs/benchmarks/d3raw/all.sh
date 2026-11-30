#!/bin/bash
R=/tmp/claude-1000/-tmp/94cc1bd5-3b1c-4f8e-b9a7-571e88ea4c7e/scratchpad/h/run.sh
for rep in 1 2 3; do
  $R base6e8f333e $HOME/work/tf-2793-base 1 $rep
  $R main_adcc6fa0 $HOME/work/tf-2793-d3 1 $rep
done
for rep in 1 2; do
  $R base6e8f333e $HOME/work/tf-2793-base 8 $rep
  $R main_adcc6fa0 $HOME/work/tf-2793-d3 8 $rep
done
echo done > /tmp/claude-1000/-tmp/94cc1bd5-3b1c-4f8e-b9a7-571e88ea4c7e/scratchpad/h/ALLDONE
