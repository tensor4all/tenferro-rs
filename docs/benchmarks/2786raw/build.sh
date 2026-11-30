#!/bin/bash
# usage: build.sh <worktree>  - copies the #2786 harnesses in, builds them release, never commits the dev-dependency
wt=$1; D=$(dirname "$(readlink -f "$0")")
cp "$D/d3_jvp.rs.txt" $wt/crates/tenferro-ad/examples/d3_jvp.rs
cp "$D/d3_jvp_first_use.rs.txt" $wt/crates/tenferro-ad/examples/d3_jvp_first_use.rs
grep -q 'tenferro-linalg = { path' $wt/crates/tenferro-ad/Cargo.toml || sed -i '/^trybuild.workspace = true/a tenferro-linalg = { path = "../tenferro-linalg", features = ["autodiff"] }' $wt/crates/tenferro-ad/Cargo.toml
(cd $wt && PATH=$HOME/.cargo/bin:$PATH cargo build --release -p tenferro-ad --example d3_jvp --example d3_jvp_first_use)
