# #2786 — eager forward mode on per-variant fragments

Host i9-13900HX P-cores, release, `taskset -c 2` (1 thread) / `0-7` (8 threads), one process per case and mode,
3 interleaved reps at 1 thread, 2 at 8 threads, medians of the per-rep medians. Before = main `6994dbc0`,
after = `fbf93c6c`. Harness: `2786raw/d3_jvp.rs.txt`, `2786raw/d3_jvp_first_use.rs.txt`, `2786raw/build.sh`,
`2786raw/run.sh`, `2786raw/all.sh`. Raw CSVs and `2786raw/table.txt` beside them.

`jvp` = `EagerSession::jvp` under `no_grad` (graph built outside the timer). `jvp_rec` = grad recording on, which
keeps the whole-journal path on both revisions (control: ratio 1.00).

See the PR body for the tables.
