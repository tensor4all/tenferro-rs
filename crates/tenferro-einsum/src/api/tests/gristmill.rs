//! F-035 regression: deterministic n-ary einsum and explicit tree replay (#2702).
//! Structure only (no downstream code copied):
//! https://github.com/Br0kenSmi1e/gristmill-heuristics/blob/473e094fd9f1cd432edcb5ba5d37fafc7a91ff87/benches/candidates/mp3_gristmill.json
//! Value 1: logical `abcd,cefa,abcd->dfbe`, operand order [Tensor0, Tensor0,
//! Tensor1]. Domain 1 (a,b,e) is reduced to 3; domain 0 (c,d,f) to 2.
//! Physical axis k carries logical label perm[k], as in harness/interp.rs:
//! perms [2,0,3,1], [1,3,0,2], [2,0,3,1] give `cadb,eacf,cadb->dfbe`.
//! Independent fixed data replace the downstream blocks; its coefficient 8
//! is outside the einsum and deliberately omitted.

use std::ops::{AddAssign, Mul};

use tenferro_cpu::{CpuEngine, Pool};
use tenferro_tensor::{Engine, Tensor, TensorScalar};

use crate::{
    ConcreteEinsumPlan, ContractionTree, EinsumOps, EinsumOptimize, EinsumOptions, Subscripts,
};

type R<T> = Result<T, Box<dyn std::error::Error>>;

const SPEC: &str = "cadb,eacf,cadb->dfbe";
const MP3_LABELS: [&str; 3] = ["cadb", "eacf", "cadb"];
const SHAPES: [&[usize]; 3] = [&[2, 3, 2, 3], &[3, 3, 2, 2], &[2, 3, 2, 3]];
const MP3_OUT_SHAPE: [usize; 4] = [2, 2, 3, 3];

const CHAIN4_LABELS: [&str; 4] = ["ia", "ab", "bc", "cj"];
const CHAIN4_SHAPES: [&[usize]; 4] = [&[2, 3], &[3, 2], &[2, 3], &[3, 2]];
const CHAIN4_OUT_SHAPE: [usize; 2] = [2, 2];

fn mp3_fixture_f64() -> R<Vec<Tensor>> {
    SHAPES
        .iter()
        .enumerate()
        .map(|(operand, shape)| {
            Ok(Tensor::from_vec_col_major(
                shape.to_vec(),
                (0..36)
                    .map(|i| ((i * 7 + operand * 3) % 17 + 1) as f64 / 8.0)
                    .collect::<Vec<_>>(),
            )?)
        })
        .collect()
}

fn mp3_fixture_f32() -> R<Vec<Tensor>> {
    SHAPES
        .iter()
        .enumerate()
        .map(|(operand, shape)| {
            Ok(Tensor::from_vec_col_major(
                shape.to_vec(),
                (0..36)
                    .map(|i| ((i * 7 + operand * 3) % 17 + 1) as f32 / 8.0)
                    .collect::<Vec<_>>(),
            )?)
        })
        .collect()
}

fn mp3_non_dyadic_fixture_f64() -> R<Vec<Tensor>> {
    SHAPES
        .iter()
        .enumerate()
        .map(|(operand, shape)| {
            Ok(Tensor::from_vec_col_major(
                shape.to_vec(),
                (0..36)
                    .map(|i| {
                        let signed = ((i * 11 + operand * 5) % 19) as f64 - 9.0;
                        (signed + 0.5) / 13.0
                    })
                    .collect::<Vec<_>>(),
            )?)
        })
        .collect()
}

fn mp3_non_dyadic_fixture_f32() -> R<Vec<Tensor>> {
    SHAPES
        .iter()
        .enumerate()
        .map(|(operand, shape)| {
            Ok(Tensor::from_vec_col_major(
                shape.to_vec(),
                (0..36)
                    .map(|i| {
                        let signed = ((i * 11 + operand * 5) % 19) as f32 - 9.0;
                        (signed + 0.5) / 13.0
                    })
                    .collect::<Vec<_>>(),
            )?)
        })
        .collect()
}

fn chain4_fixture_f64() -> R<Vec<Tensor>> {
    CHAIN4_SHAPES
        .iter()
        .enumerate()
        .map(|(operand, shape)| {
            let len: usize = shape.iter().product();
            Ok(Tensor::from_vec_col_major(
                shape.to_vec(),
                (0..len)
                    .map(|i| (((i * 5 + operand * 3) % 7) as f64 - 3.0) / 4.0)
                    .collect::<Vec<_>>(),
            )?)
        })
        .collect()
}

fn chain4_fixture_f32() -> R<Vec<Tensor>> {
    CHAIN4_SHAPES
        .iter()
        .enumerate()
        .map(|(operand, shape)| {
            let len: usize = shape.iter().product();
            Ok(Tensor::from_vec_col_major(
                shape.to_vec(),
                (0..len)
                    .map(|i| (((i * 5 + operand * 3) % 7) as f32 - 3.0) / 4.0)
                    .collect::<Vec<_>>(),
            )?)
        })
        .collect()
}

fn bits_f64(tensor: &Tensor, expected_shape: &[usize]) -> R<Vec<u64>> {
    assert_eq!(tensor.shape(), expected_shape);
    Ok(tensor
        .as_slice::<f64>()?
        .iter()
        .map(|x| x.to_bits())
        .collect())
}

fn bits_f32(tensor: &Tensor, expected_shape: &[usize]) -> R<Vec<u32>> {
    assert_eq!(tensor.shape(), expected_shape);
    Ok(tensor
        .as_slice::<f32>()?
        .iter()
        .map(|x| x.to_bits())
        .collect())
}

fn mp3_scalar_reference<T>(inputs: &[Tensor]) -> R<Vec<T>>
where
    T: TensorScalar + Copy + Default + AddAssign + Mul<Output = T>,
{
    let x = inputs[0].as_slice::<T>()?;
    let y = inputs[1].as_slice::<T>()?;
    let z = inputs[2].as_slice::<T>()?;
    let mut out = Vec::with_capacity(36);
    // contraction-kernel-ok: tiny independent scalar oracle, test-only.
    for e in 0..3 {
        for b in 0..3 {
            for f in 0..2 {
                for d in 0..2 {
                    let mut sum = T::default();
                    for a in 0..3 {
                        for c in 0..2 {
                            let index = c + 2 * (a + 3 * (d + 2 * b));
                            sum += x[index] * y[e + 3 * (a + 3 * (c + 2 * f))] * z[index];
                        }
                    }
                    out.push(sum);
                }
            }
        }
    }
    Ok(out)
}

fn chain4_scalar_reference<T>(inputs: &[Tensor]) -> R<Vec<T>>
where
    T: TensorScalar + Copy + Default + AddAssign + Mul<Output = T>,
{
    let m0 = inputs[0].as_slice::<T>()?;
    let m1 = inputs[1].as_slice::<T>()?;
    let m2 = inputs[2].as_slice::<T>()?;
    let m3 = inputs[3].as_slice::<T>()?;
    let mut out = Vec::with_capacity(4);
    // contraction-kernel-ok: tiny independent scalar oracle, test-only.
    for j in 0..2 {
        for i in 0..2 {
            let mut sum = T::default();
            for a in 0..3 {
                for b in 0..2 {
                    for c in 0..3 {
                        sum += m0[i + 2 * a] * m1[a + 3 * b] * m2[b + 2 * c] * m3[c + 3 * j];
                    }
                }
            }
            out.push(sum);
        }
    }
    Ok(out)
}

fn permutations(n: usize) -> Vec<Vec<usize>> {
    fn visit(prefix: &mut Vec<usize>, used: &mut [bool], out: &mut Vec<Vec<usize>>) {
        if prefix.len() == used.len() {
            out.push(prefix.clone());
            return;
        }
        for i in 0..used.len() {
            if !used[i] {
                used[i] = true;
                prefix.push(i);
                visit(prefix, used, out);
                prefix.pop();
                used[i] = false;
            }
        }
    }

    let mut out = Vec::new();
    let mut prefix = Vec::with_capacity(n);
    let mut used = vec![false; n];
    visit(&mut prefix, &mut used, &mut out);
    out
}

fn fixed_pairs_to_jax_path(pairs: &[(usize, usize)], input_count: usize) -> Vec<(usize, usize)> {
    let mut live: Vec<usize> = (0..input_count).collect();
    let mut path = Vec::with_capacity(pairs.len());
    for (step, &(left, right)) in pairs.iter().enumerate() {
        let pos_l = live
            .iter()
            .position(|&id| id == left)
            .expect("left operand ID must be live");
        let pos_r = live
            .iter()
            .position(|&id| id == right)
            .expect("right operand ID must be live");
        let (lo, hi) = if pos_l < pos_r {
            (pos_l, pos_r)
        } else {
            (pos_r, pos_l)
        };
        path.push((lo, hi));
        live.remove(hi);
        live.remove(lo);
        live.push(input_count + step);
    }
    path
}

fn record_plan_pairs(plan: &ConcreteEinsumPlan, expected_steps: usize) -> Vec<(usize, usize)> {
    let pairs: Vec<_> = (0..expected_steps)
        .map(|step| {
            plan.tree_step_pair(step)
                .unwrap_or_else(|| panic!("expected contraction pair at step {step}"))
        })
        .collect();
    assert_eq!(plan.tree_step_pair(expected_steps), None);
    pairs
}

fn assert_plan_replays_pairs(plan: &ConcreteEinsumPlan, expected: &[(usize, usize)]) {
    for (step, &pair) in expected.iter().enumerate() {
        assert_eq!(plan.tree_step_pair(step), Some(pair));
    }
    assert_eq!(plan.tree_step_pair(expected.len()), None);
}

#[test]
fn mp3_default_and_explicit_replay() -> R<()> {
    let inputs = mp3_fixture_f64()?;
    let refs: Vec<_> = inputs.iter().collect();
    let want: Vec<u64> = mp3_scalar_reference::<f64>(&inputs)?
        .into_iter()
        .map(f64::to_bits)
        .collect();
    let subs = Subscripts::parse(SPEC)?;
    let mut engine = CpuEngine::serial();
    let automatic = ConcreteEinsumPlan::prepare(&refs, SPEC, &EinsumOptions::default())?;
    let default_pairs = record_plan_pairs(&automatic, 2);
    // Every intermediate is a small dyadic rational: cross-order bit equality
    // is exact for this fixture, not a floating-point associativity promise.
    for pairs in [
        default_pairs.as_slice(),
        &[(0, 1), (2, 3)],
        &[(0, 2), (1, 3)],
        &[(1, 2), (0, 3)],
    ] {
        let tree = ContractionTree::from_pairs(&subs, &SHAPES, pairs)?;
        let path = fixed_pairs_to_jax_path(pairs, SHAPES.len());
        for optimize in [EinsumOptimize::Tree(tree), EinsumOptimize::Path(path)] {
            let opts = EinsumOptions::default().optimize(optimize);
            let plan = ConcreteEinsumPlan::prepare(&refs, SPEC, &opts)?;
            assert_plan_replays_pairs(&plan, pairs);
            for _ in 0..3 {
                assert_eq!(
                    bits_f64(&plan.execute(&refs, &mut engine)?, &MP3_OUT_SHAPE)?,
                    want
                );
                assert_eq!(
                    bits_f64(&refs.einsum_with(SPEC, &opts, &mut engine)?, &MP3_OUT_SHAPE)?,
                    want
                );
            }
        }
    }
    let unoptimized = EinsumOptions::default().optimize(EinsumOptimize::False);
    let plan = ConcreteEinsumPlan::prepare(&refs, SPEC, &unoptimized)?;
    assert_eq!(
        bits_f64(&plan.execute(&refs, &mut engine)?, &MP3_OUT_SHAPE)?,
        want
    );
    assert_eq!(
        bits_f64(
            &refs.einsum_with(SPEC, &unoptimized, &mut engine)?,
            &MP3_OUT_SHAPE
        )?,
        want
    );
    for _ in 0..3 {
        let opts = EinsumOptions::default();
        let plan = ConcreteEinsumPlan::prepare(&refs, SPEC, &opts)?;
        assert_plan_replays_pairs(&plan, &default_pairs);
        assert_eq!(
            bits_f64(&plan.execute(&refs, &mut engine)?, &MP3_OUT_SHAPE)?,
            want
        );
        assert_eq!(
            bits_f64(&refs.einsum_with(SPEC, &opts, &mut engine)?, &MP3_OUT_SHAPE)?,
            want
        );
    }
    // A stable marker lets the parent compare both ordered pairs and numerical
    // bits across independent processes, without exposing a public accessor.
    println!("F035 {default_pairs:?} {want:?}");
    Ok(())
}

#[test]
fn mp3_default_and_explicit_replay_f32() -> R<()> {
    let inputs = mp3_fixture_f32()?;
    let refs: Vec<_> = inputs.iter().collect();
    let want: Vec<u32> = mp3_scalar_reference::<f32>(&inputs)?
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let subs = Subscripts::parse(SPEC)?;
    let mut engine = CpuEngine::serial();
    let automatic = ConcreteEinsumPlan::prepare(&refs, SPEC, &EinsumOptions::default())?;
    let default_pairs = record_plan_pairs(&automatic, 2);
    for pairs in [
        default_pairs.as_slice(),
        &[(0, 1), (2, 3)],
        &[(0, 2), (1, 3)],
        &[(1, 2), (0, 3)],
    ] {
        let tree = ContractionTree::from_pairs(&subs, &SHAPES, pairs)?;
        let path = fixed_pairs_to_jax_path(pairs, SHAPES.len());
        for optimize in [EinsumOptimize::Tree(tree), EinsumOptimize::Path(path)] {
            let opts = EinsumOptions::default().optimize(optimize);
            let plan = ConcreteEinsumPlan::prepare(&refs, SPEC, &opts)?;
            assert_plan_replays_pairs(&plan, pairs);
            for _ in 0..3 {
                assert_eq!(
                    bits_f32(&plan.execute(&refs, &mut engine)?, &MP3_OUT_SHAPE)?,
                    want
                );
                assert_eq!(
                    bits_f32(&refs.einsum_with(SPEC, &opts, &mut engine)?, &MP3_OUT_SHAPE)?,
                    want
                );
            }
        }
    }
    let unoptimized = EinsumOptions::default().optimize(EinsumOptimize::False);
    let plan = ConcreteEinsumPlan::prepare(&refs, SPEC, &unoptimized)?;
    assert_eq!(
        bits_f32(&plan.execute(&refs, &mut engine)?, &MP3_OUT_SHAPE)?,
        want
    );
    assert_eq!(
        bits_f32(
            &refs.einsum_with(SPEC, &unoptimized, &mut engine)?,
            &MP3_OUT_SHAPE
        )?,
        want
    );
    for _ in 0..3 {
        let opts = EinsumOptions::default();
        let plan = ConcreteEinsumPlan::prepare(&refs, SPEC, &opts)?;
        assert_plan_replays_pairs(&plan, &default_pairs);
        assert_eq!(
            bits_f32(&plan.execute(&refs, &mut engine)?, &MP3_OUT_SHAPE)?,
            want
        );
        assert_eq!(
            bits_f32(&refs.einsum_with(SPEC, &opts, &mut engine)?, &MP3_OUT_SHAPE)?,
            want
        );
    }
    println!("F035_F32 {default_pairs:?} {want:?}");
    Ok(())
}

#[test]
fn mp3_default_is_stable_across_processes() -> R<()> {
    for (test_name, prefix) in [
        (
            "api::tests::gristmill::mp3_default_and_explicit_replay",
            "F035 ",
        ),
        (
            "api::tests::gristmill::mp3_default_and_explicit_replay_f32",
            "F035_F32 ",
        ),
    ] {
        let mut baseline = None;
        for _ in 0..3 {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", test_name, "--nocapture"])
                .output()?;
            assert!(
                output.status.success(),
                "child failed for {test_name}: {}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            let stdout = String::from_utf8(output.stdout)?;
            let marker = stdout
                .lines()
                .find(|line| line.starts_with(prefix))
                .ok_or("child did not emit the F-035 stability marker")?;
            if let Some(expected) = &baseline {
                assert_eq!(marker, expected);
            } else {
                baseline = Some(marker.to_owned());
            }
        }
    }
    Ok(())
}

#[test]
fn mp3_explicit_replay_reproduces_order_on_non_dyadic_inputs() -> R<()> {
    let subs = Subscripts::parse(SPEC)?;
    let mut engine = CpuEngine::serial();

    // f64 non-dyadic inputs: verify default replay matches default bit-for-bit,
    // and alternative Tree/Path orders agree between prepared and eager while
    // remaining numerically close to the independent oracle.
    let f64_inputs = mp3_non_dyadic_fixture_f64()?;
    let f64_refs: Vec<_> = f64_inputs.iter().collect();
    let f64_oracle = mp3_scalar_reference::<f64>(&f64_inputs)?;
    let f64_auto = ConcreteEinsumPlan::prepare(&f64_refs, SPEC, &EinsumOptions::default())?;
    let f64_default_pairs = record_plan_pairs(&f64_auto, 2);
    let f64_default_bits = bits_f64(&f64_auto.execute(&f64_refs, &mut engine)?, &MP3_OUT_SHAPE)?;
    assert_eq!(
        bits_f64(
            &f64_refs.einsum_with(SPEC, &EinsumOptions::default(), &mut engine)?,
            &MP3_OUT_SHAPE
        )?,
        f64_default_bits
    );

    let mut saw_f64_rounding_diff = false;
    for pairs in [
        f64_default_pairs.as_slice(),
        &[(0, 1), (2, 3)],
        &[(1, 2), (0, 3)],
    ] {
        let tree = ContractionTree::from_pairs(&subs, &SHAPES, pairs)?;
        let path = fixed_pairs_to_jax_path(pairs, SHAPES.len());
        let tree_opts = EinsumOptions::default().optimize(EinsumOptimize::Tree(tree));
        let path_opts = EinsumOptions::default().optimize(EinsumOptimize::Path(path));

        let tree_plan = ConcreteEinsumPlan::prepare(&f64_refs, SPEC, &tree_opts)?;
        let path_plan = ConcreteEinsumPlan::prepare(&f64_refs, SPEC, &path_opts)?;
        assert_plan_replays_pairs(&tree_plan, pairs);
        assert_plan_replays_pairs(&path_plan, pairs);

        let tree_prepared = tree_plan.execute(&f64_refs, &mut engine)?;
        let tree_eager = f64_refs.einsum_with(SPEC, &tree_opts, &mut engine)?;
        let path_prepared = path_plan.execute(&f64_refs, &mut engine)?;
        let path_eager = f64_refs.einsum_with(SPEC, &path_opts, &mut engine)?;

        let order_bits = bits_f64(&tree_prepared, &MP3_OUT_SHAPE)?;
        assert_eq!(bits_f64(&tree_eager, &MP3_OUT_SHAPE)?, order_bits);
        assert_eq!(bits_f64(&path_prepared, &MP3_OUT_SHAPE)?, order_bits);
        assert_eq!(bits_f64(&path_eager, &MP3_OUT_SHAPE)?, order_bits);
        if pairs == f64_default_pairs.as_slice() {
            assert_eq!(order_bits, f64_default_bits);
        } else if order_bits != f64_default_bits {
            saw_f64_rounding_diff = true;
        }
        for (&got, &expected) in tree_prepared.as_slice::<f64>()?.iter().zip(&f64_oracle) {
            assert!(
                (got - expected).abs() < 1e-12,
                "f64 non-dyadic mismatch: got {got}, expected {expected}"
            );
        }
    }
    assert!(
        saw_f64_rounding_diff,
        "non-dyadic f64 fixture should distinguish alternative contraction orders by rounding bits"
    );

    // f32 non-dyadic inputs: same replay and order-discrimination checks.
    let f32_inputs = mp3_non_dyadic_fixture_f32()?;
    let f32_refs: Vec<_> = f32_inputs.iter().collect();
    let f32_oracle = mp3_scalar_reference::<f32>(&f32_inputs)?;
    let f32_auto = ConcreteEinsumPlan::prepare(&f32_refs, SPEC, &EinsumOptions::default())?;
    let f32_default_pairs = record_plan_pairs(&f32_auto, 2);
    assert_eq!(f32_default_pairs, f64_default_pairs);
    let f32_default_bits = bits_f32(&f32_auto.execute(&f32_refs, &mut engine)?, &MP3_OUT_SHAPE)?;
    assert_eq!(
        bits_f32(
            &f32_refs.einsum_with(SPEC, &EinsumOptions::default(), &mut engine)?,
            &MP3_OUT_SHAPE
        )?,
        f32_default_bits
    );

    let mut saw_f32_rounding_diff = false;
    for pairs in [
        f32_default_pairs.as_slice(),
        &[(0, 1), (2, 3)],
        &[(1, 2), (0, 3)],
    ] {
        let tree = ContractionTree::from_pairs(&subs, &SHAPES, pairs)?;
        let path = fixed_pairs_to_jax_path(pairs, SHAPES.len());
        let tree_opts = EinsumOptions::default().optimize(EinsumOptimize::Tree(tree));
        let path_opts = EinsumOptions::default().optimize(EinsumOptimize::Path(path));

        let tree_plan = ConcreteEinsumPlan::prepare(&f32_refs, SPEC, &tree_opts)?;
        let path_plan = ConcreteEinsumPlan::prepare(&f32_refs, SPEC, &path_opts)?;
        assert_plan_replays_pairs(&tree_plan, pairs);
        assert_plan_replays_pairs(&path_plan, pairs);

        let tree_prepared = tree_plan.execute(&f32_refs, &mut engine)?;
        let tree_eager = f32_refs.einsum_with(SPEC, &tree_opts, &mut engine)?;
        let path_prepared = path_plan.execute(&f32_refs, &mut engine)?;
        let path_eager = f32_refs.einsum_with(SPEC, &path_opts, &mut engine)?;

        let order_bits = bits_f32(&tree_prepared, &MP3_OUT_SHAPE)?;
        assert_eq!(bits_f32(&tree_eager, &MP3_OUT_SHAPE)?, order_bits);
        assert_eq!(bits_f32(&path_prepared, &MP3_OUT_SHAPE)?, order_bits);
        assert_eq!(bits_f32(&path_eager, &MP3_OUT_SHAPE)?, order_bits);
        if pairs == f32_default_pairs.as_slice() {
            assert_eq!(order_bits, f32_default_bits);
        } else if order_bits != f32_default_bits {
            saw_f32_rounding_diff = true;
        }
        for (&got, &expected) in tree_prepared.as_slice::<f32>()?.iter().zip(&f32_oracle) {
            assert!(
                (got - expected).abs() < 1e-5,
                "f32 non-dyadic mismatch: got {got}, expected {expected}"
            );
        }
    }
    assert!(
        saw_f32_rounding_diff,
        "non-dyadic f32 fixture should distinguish alternative contraction orders by rounding bits"
    );

    Ok(())
}

#[test]
fn mp3_thread_scheduling_invariance() -> R<()> {
    let subs = Subscripts::parse(SPEC)?;
    let alt_pairs = [(1, 2), (0, 3)];
    let alt_tree = ContractionTree::from_pairs(&subs, &SHAPES, &alt_pairs)?;
    let alt_path = fixed_pairs_to_jax_path(&alt_pairs, SHAPES.len());

    let mut engines: Vec<CpuEngine> = vec![CpuEngine::serial()];
    for threads in [1, 2, 4] {
        engines.push(CpuEngine::new(Pool::builder().threads(threads).build()?));
    }

    for (f64_inputs, f32_inputs) in [
        (mp3_fixture_f64()?, mp3_fixture_f32()?),
        (mp3_non_dyadic_fixture_f64()?, mp3_non_dyadic_fixture_f32()?),
    ] {
        let f64_refs: Vec<_> = f64_inputs.iter().collect();
        let f32_refs: Vec<_> = f32_inputs.iter().collect();

        for opts in [
            EinsumOptions::default(),
            EinsumOptions::default().optimize(EinsumOptimize::Tree(alt_tree.clone())),
            EinsumOptions::default().optimize(EinsumOptimize::Path(alt_path.clone())),
        ] {
            let f64_plan = ConcreteEinsumPlan::prepare(&f64_refs, SPEC, &opts)?;
            let f32_plan = ConcreteEinsumPlan::prepare(&f32_refs, SPEC, &opts)?;

            let mut f64_baseline = None;
            let mut f32_baseline = None;
            for engine in &mut engines {
                let engine: &mut dyn Engine = engine;
                for _ in 0..3 {
                    let p64 = bits_f64(&f64_plan.execute(&f64_refs, engine)?, &MP3_OUT_SHAPE)?;
                    let e64 =
                        bits_f64(&f64_refs.einsum_with(SPEC, &opts, engine)?, &MP3_OUT_SHAPE)?;
                    assert_eq!(e64, p64);
                    if let Some(expected) = &f64_baseline {
                        assert_eq!(&p64, expected);
                    } else {
                        f64_baseline = Some(p64);
                    }

                    let p32 = bits_f32(&f32_plan.execute(&f32_refs, engine)?, &MP3_OUT_SHAPE)?;
                    let e32 =
                        bits_f32(&f32_refs.einsum_with(SPEC, &opts, engine)?, &MP3_OUT_SHAPE)?;
                    assert_eq!(e32, p32);
                    if let Some(expected) = &f32_baseline {
                        assert_eq!(&p32, expected);
                    } else {
                        f32_baseline = Some(p32);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn nary_operand_permutation_invariance() -> R<()> {
    let mut serial = CpuEngine::serial();
    let mut threaded = CpuEngine::new(Pool::builder().threads(4).build()?);

    // 1. All 3! = 6 operand permutations of the MP3 hyperedge contraction,
    //    checked on both exact dyadic and non-dyadic inputs in f64 and f32.
    for (f64_inputs, f32_inputs) in [
        (mp3_fixture_f64()?, mp3_fixture_f32()?),
        (mp3_non_dyadic_fixture_f64()?, mp3_non_dyadic_fixture_f32()?),
    ] {
        let f64_base_refs: Vec<_> = f64_inputs.iter().collect();
        let f32_base_refs: Vec<_> = f32_inputs.iter().collect();
        let want_f64 = bits_f64(
            &f64_base_refs.einsum_with(SPEC, &EinsumOptions::default(), &mut serial)?,
            &MP3_OUT_SHAPE,
        )?;
        let want_f32 = bits_f32(
            &f32_base_refs.einsum_with(SPEC, &EinsumOptions::default(), &mut serial)?,
            &MP3_OUT_SHAPE,
        )?;

        let perms3 = permutations(3);
        assert_eq!(perms3.len(), 6);
        for perm in perms3 {
            let spec = format!(
                "{},{},{}->dfbe",
                MP3_LABELS[perm[0]], MP3_LABELS[perm[1]], MP3_LABELS[perm[2]]
            );
            let shapes = [SHAPES[perm[0]], SHAPES[perm[1]], SHAPES[perm[2]]];
            let subs = Subscripts::parse(&spec)?;
            let pos0 = perm.iter().position(|&orig| orig == 0).unwrap();
            let pos1 = perm.iter().position(|&orig| orig == 1).unwrap();
            let pos2 = perm.iter().position(|&orig| orig == 2).unwrap();
            let expected_pairs = [(pos0.min(pos2), pos0.max(pos2)), (pos1, 3)];

            let f64_refs: Vec<_> = perm.iter().map(|&idx| &f64_inputs[idx]).collect();
            let f32_refs: Vec<_> = perm.iter().map(|&idx| &f32_inputs[idx]).collect();

            let f64_plan =
                ConcreteEinsumPlan::prepare(&f64_refs, &spec, &EinsumOptions::default())?;
            let f32_plan =
                ConcreteEinsumPlan::prepare(&f32_refs, &spec, &EinsumOptions::default())?;
            assert_plan_replays_pairs(&f64_plan, &expected_pairs);
            assert_plan_replays_pairs(&f32_plan, &expected_pairs);

            for engine in [
                &mut serial as &mut dyn Engine,
                &mut threaded as &mut dyn Engine,
            ] {
                assert_eq!(
                    bits_f64(&f64_plan.execute(&f64_refs, engine)?, &MP3_OUT_SHAPE)?,
                    want_f64
                );
                assert_eq!(
                    bits_f64(
                        &f64_refs.einsum_with(&spec, &EinsumOptions::default(), engine)?,
                        &MP3_OUT_SHAPE
                    )?,
                    want_f64
                );
                assert_eq!(
                    bits_f32(&f32_plan.execute(&f32_refs, engine)?, &MP3_OUT_SHAPE)?,
                    want_f32
                );
                assert_eq!(
                    bits_f32(
                        &f32_refs.einsum_with(&spec, &EinsumOptions::default(), engine)?,
                        &MP3_OUT_SHAPE
                    )?,
                    want_f32
                );
            }

            // Explicit Tree and Path replay of the permutation's planned pairs.
            let tree = ContractionTree::from_pairs(&subs, &shapes, &expected_pairs)?;
            let path = fixed_pairs_to_jax_path(&expected_pairs, 3);
            for optimize in [EinsumOptimize::Tree(tree), EinsumOptimize::Path(path)] {
                let opts = EinsumOptions::default().optimize(optimize);
                let replay64 = ConcreteEinsumPlan::prepare(&f64_refs, &spec, &opts)?;
                let replay32 = ConcreteEinsumPlan::prepare(&f32_refs, &spec, &opts)?;
                assert_plan_replays_pairs(&replay64, &expected_pairs);
                assert_plan_replays_pairs(&replay32, &expected_pairs);
                assert_eq!(
                    bits_f64(&replay64.execute(&f64_refs, &mut threaded)?, &MP3_OUT_SHAPE)?,
                    want_f64
                );
                assert_eq!(
                    bits_f64(
                        &f64_refs.einsum_with(&spec, &opts, &mut threaded)?,
                        &MP3_OUT_SHAPE
                    )?,
                    want_f64
                );
                assert_eq!(
                    bits_f32(&replay32.execute(&f32_refs, &mut threaded)?, &MP3_OUT_SHAPE)?,
                    want_f32
                );
                assert_eq!(
                    bits_f32(
                        &f32_refs.einsum_with(&spec, &opts, &mut threaded)?,
                        &MP3_OUT_SHAPE
                    )?,
                    want_f32
                );
            }
        }
    }

    // 2. All 4! = 24 operand permutations of a 4-operand contraction with exact
    //    dyadic f64 and f32 inputs, including 3-step explicit Tree/Path replay.
    let chain4_f64 = chain4_fixture_f64()?;
    let chain4_f32 = chain4_fixture_f32()?;
    let want_chain4_f64: Vec<u64> = chain4_scalar_reference::<f64>(&chain4_f64)?
        .into_iter()
        .map(f64::to_bits)
        .collect();
    let want_chain4_f32: Vec<u32> = chain4_scalar_reference::<f32>(&chain4_f32)?
        .into_iter()
        .map(f32::to_bits)
        .collect();

    let perms4 = permutations(4);
    assert_eq!(perms4.len(), 24);
    for perm in perms4 {
        let spec = format!(
            "{},{},{},{}->ij",
            CHAIN4_LABELS[perm[0]],
            CHAIN4_LABELS[perm[1]],
            CHAIN4_LABELS[perm[2]],
            CHAIN4_LABELS[perm[3]],
        );
        let shapes = [
            CHAIN4_SHAPES[perm[0]],
            CHAIN4_SHAPES[perm[1]],
            CHAIN4_SHAPES[perm[2]],
            CHAIN4_SHAPES[perm[3]],
        ];
        let subs = Subscripts::parse(&spec)?;
        let f64_refs: Vec<_> = perm.iter().map(|&idx| &chain4_f64[idx]).collect();
        let f32_refs: Vec<_> = perm.iter().map(|&idx| &chain4_f32[idx]).collect();

        let plan64 = ConcreteEinsumPlan::prepare(&f64_refs, &spec, &EinsumOptions::default())?;
        let plan32 = ConcreteEinsumPlan::prepare(&f32_refs, &spec, &EinsumOptions::default())?;
        let recorded = record_plan_pairs(&plan64, 3);
        assert_plan_replays_pairs(&plan32, &recorded);

        assert_eq!(
            bits_f64(
                &plan64.execute(&f64_refs, &mut threaded)?,
                &CHAIN4_OUT_SHAPE
            )?,
            want_chain4_f64
        );
        assert_eq!(
            bits_f64(
                &f64_refs.einsum_with(&spec, &EinsumOptions::default(), &mut threaded)?,
                &CHAIN4_OUT_SHAPE
            )?,
            want_chain4_f64
        );
        assert_eq!(
            bits_f32(
                &plan32.execute(&f32_refs, &mut threaded)?,
                &CHAIN4_OUT_SHAPE
            )?,
            want_chain4_f32
        );
        assert_eq!(
            bits_f32(
                &f32_refs.einsum_with(&spec, &EinsumOptions::default(), &mut threaded)?,
                &CHAIN4_OUT_SHAPE
            )?,
            want_chain4_f32
        );

        let tree = ContractionTree::from_pairs(&subs, &shapes, &recorded)?;
        let path = fixed_pairs_to_jax_path(&recorded, 4);
        for optimize in [EinsumOptimize::Tree(tree), EinsumOptimize::Path(path)] {
            let opts = EinsumOptions::default().optimize(optimize);
            let replay64 = ConcreteEinsumPlan::prepare(&f64_refs, &spec, &opts)?;
            let replay32 = ConcreteEinsumPlan::prepare(&f32_refs, &spec, &opts)?;
            assert_plan_replays_pairs(&replay64, &recorded);
            assert_plan_replays_pairs(&replay32, &recorded);
            assert_eq!(
                bits_f64(
                    &replay64.execute(&f64_refs, &mut serial)?,
                    &CHAIN4_OUT_SHAPE
                )?,
                want_chain4_f64
            );
            assert_eq!(
                bits_f32(
                    &replay32.execute(&f32_refs, &mut serial)?,
                    &CHAIN4_OUT_SHAPE
                )?,
                want_chain4_f32
            );
        }
    }

    // Explicit multi-step non-default 4-operand trees (balanced and right-to-left).
    let canonical_spec = "ia,ab,bc,cj->ij";
    let canonical_subs = Subscripts::parse(canonical_spec)?;
    let f64_refs: Vec<_> = chain4_f64.iter().collect();
    let f32_refs: Vec<_> = chain4_f32.iter().collect();
    for explicit_pairs in [[(0, 1), (2, 3), (4, 5)], [(2, 3), (1, 4), (0, 5)]] {
        let tree = ContractionTree::from_pairs(&canonical_subs, &CHAIN4_SHAPES, &explicit_pairs)?;
        let path = fixed_pairs_to_jax_path(&explicit_pairs, 4);
        for optimize in [EinsumOptimize::Tree(tree), EinsumOptimize::Path(path)] {
            let opts = EinsumOptions::default().optimize(optimize);
            let plan64 = ConcreteEinsumPlan::prepare(&f64_refs, canonical_spec, &opts)?;
            let plan32 = ConcreteEinsumPlan::prepare(&f32_refs, canonical_spec, &opts)?;
            assert_plan_replays_pairs(&plan64, &explicit_pairs);
            assert_plan_replays_pairs(&plan32, &explicit_pairs);
            assert_eq!(
                bits_f64(
                    &plan64.execute(&f64_refs, &mut threaded)?,
                    &CHAIN4_OUT_SHAPE
                )?,
                want_chain4_f64
            );
            assert_eq!(
                bits_f64(
                    &f64_refs.einsum_with(canonical_spec, &opts, &mut threaded)?,
                    &CHAIN4_OUT_SHAPE
                )?,
                want_chain4_f64
            );
            assert_eq!(
                bits_f32(
                    &plan32.execute(&f32_refs, &mut threaded)?,
                    &CHAIN4_OUT_SHAPE
                )?,
                want_chain4_f32
            );
            assert_eq!(
                bits_f32(
                    &f32_refs.einsum_with(canonical_spec, &opts, &mut threaded)?,
                    &CHAIN4_OUT_SHAPE
                )?,
                want_chain4_f32
            );
        }
    }

    Ok(())
}
