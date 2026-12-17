//! The two-operand shortcut must give the same bits as the contraction-tree
//! path wherever that path ends in the same `dot_general`, and must decline
//! every case the labelled path handles differently.

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::backend::{
    SessionCachedDot, TensorAnalytic, TensorBuffer, TensorDeviceTransfer, TensorDot,
    TensorElementwise, TensorFusion, TensorIndexing, TensorReduction, TensorStructural,
};
use tenferro_tensor::{
    CompareDir, DType, DotGeneralConfig, ElementwiseReadOp, Engine, GatherConfig, PadConfig,
    ScatterConfig, SliceConfig, Tensor, TensorRead, TensorWrite, TypedTensor,
};

use crate::eager::{binary_dot_shortcut_plan, eager_einsum_exec, plan_subscripts};
use crate::{ConcreteEinsumPlan, EinsumOps, EinsumSubscripts, Subscripts};

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
}

fn f64_tensor(shape: &[usize], seed: u64) -> Tensor {
    let mut s = seed;
    let n: usize = shape.iter().product();
    Tensor::from_vec_col_major(
        shape.to_vec(),
        (0..n).map(|_| lcg(&mut s)).collect::<Vec<_>>(),
    )
    .unwrap()
}

fn c64_tensor(shape: &[usize], seed: u64) -> Tensor {
    let mut s = seed;
    let n: usize = shape.iter().product();
    let data: Vec<Complex64> = (0..n)
        .map(|_| {
            let re = lcg(&mut s);
            Complex64::new(re, lcg(&mut s))
        })
        .collect();
    Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u64> {
    match tensor.dtype() {
        DType::F64 => tensor
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect(),
        DType::C64 => tensor
            .as_slice::<Complex64>()
            .unwrap()
            .iter()
            .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
            .collect(),
        other => panic!("unexpected dtype {other:?}"),
    }
}

/// The pre-shortcut path: plan a contraction tree and walk it.
fn tree_path(notation: &str, a: &Tensor, b: &Tensor) -> tenferro_tensor::Result<Tensor> {
    let subscripts = Subscripts::parse(notation).unwrap();
    let tree = plan_subscripts(&subscripts, &[a.shape(), b.shape()])?;
    let mut engine = CpuEngine::serial();
    eager_einsum_exec(&mut engine, &[a, b], &tree)
}

fn shortcut_applies(notation: &str, a: &Tensor, b: &Tensor) -> bool {
    let subscripts = Subscripts::parse(notation).unwrap();
    let reads = [TensorRead::from_tensor(a), TensorRead::from_tensor(b)];
    binary_dot_shortcut_plan(&reads, &subscripts).is_some()
}

/// Run every public entry that takes the shortcut and compare against the
/// tree path bit for bit. Returns whether the shortcut was taken.
fn check(notation: &str, a: &Tensor, b: &Tensor, expect_shortcut: bool) {
    assert_eq!(
        shortcut_applies(notation, a, b),
        expect_shortcut,
        "shortcut routing for {notation}"
    );
    let old = tree_path(notation, a, b);
    let mut engine = CpuEngine::serial();
    let new = [a, b].einsum(notation, &mut engine);
    match (&old, &new) {
        (Ok(old), Ok(new)) => {
            assert_eq!(old.shape(), new.shape(), "{notation} shape");
            assert_eq!(bits(old), bits(new), "{notation} bits (einsum)");
            let plan =
                ConcreteEinsumPlan::prepare(&[a, b], notation, &crate::EinsumOptions::default())
                    .unwrap();
            let planned = plan.execute(&[a, b], &mut engine).unwrap();
            assert_eq!(bits(old), bits(&planned), "{notation} bits (plan.execute)");
            let reads = [TensorRead::from_tensor(a), TensorRead::from_tensor(b)];
            let read = plan.execute(&reads, &mut engine).unwrap();
            assert_eq!(
                bits(old),
                bits(&read),
                "{notation} bits (plan.execute on reads)"
            );
        }
        (Err(_), Err(_)) => {}
        _ => panic!("{notation}: tree path {old:?} vs einsum {new:?}"),
    }
}

#[test]
fn shortcut_matches_tree_path_bitwise_f64_and_c64() {
    type Make = fn(&[usize], u64) -> Tensor;
    for make in [f64_tensor as Make, c64_tensor as Make] {
        // rank 2
        check("ij,jk->ik", &make(&[2, 2], 1), &make(&[2, 2], 2), true);
        check("ij,jk->ik", &make(&[8, 141], 3), &make(&[141, 40], 4), true);
        check("ij,kj->ik", &make(&[5, 7], 5), &make(&[6, 7], 6), true);
        // rank 3 (one and two contracted labels, and a batch label)
        check("ijk,kl->ijl", &make(&[2, 3, 4], 7), &make(&[4, 5], 8), true);
        check(
            "ijk,jkl->il",
            &make(&[3, 4, 5], 9),
            &make(&[4, 5, 6], 10),
            true,
        );
        check(
            "ijk,klm->ijlm",
            &make(&[2, 3, 4], 11),
            &make(&[4, 5, 6], 12),
            true,
        );
        check(
            "bij,bjk->ikb",
            &make(&[3, 4, 5], 13),
            &make(&[3, 5, 6], 14),
            true,
        );
        // scalar results
        check("ij,ij->", &make(&[3, 4], 15), &make(&[3, 4], 16), true);
        check("i,i->", &make(&[9], 17), &make(&[9], 18), true);
        // swapped exact-output order (`rhs_free, lhs_free, batch`): uses the swapped shortcut
        check("ij,jk->ki", &make(&[3, 4], 19), &make(&[4, 5], 20), true);
        check(
            "bij,bjk->kib",
            &make(&[3, 4, 5], 190),
            &make(&[3, 5, 6], 191),
            true,
        );
        check(
            "abcde,fgce->fgabd",
            &make(&[2, 2, 2, 2, 2], 192),
            &make(&[2, 2, 2, 2], 193),
            true,
        );
        // output permutation other than lhs-free/rhs-free or rhs-free/lhs-free + batch: declined
        check(
            "bij,bjk->bik",
            &make(&[3, 4, 5], 21),
            &make(&[3, 5, 6], 22),
            false,
        );
        check(
            "ijk,kl->lji",
            &make(&[2, 3, 4], 23),
            &make(&[4, 5], 24),
            false,
        );
        // outer product: no contracted label, declined
        check("i,j->ij", &make(&[3], 25), &make(&[4], 26), false);
        check("ij,kl->ijkl", &make(&[2, 3], 27), &make(&[4, 5], 28), false);
        // label summed in one operand only: declined
        check("ij,jk->k", &make(&[3, 4], 29), &make(&[4, 5], 30), false);
        // repeated labels (diagonals): declined
        check("ii,ij->j", &make(&[3, 3], 31), &make(&[3, 4], 32), false);
        check("ij,jj->i", &make(&[3, 4], 33), &make(&[4, 4], 34), false);
        // size-1 broadcasting of a contracted axis: declined (and the paths agree)
        check("ij,jk->ik", &make(&[3, 1], 35), &make(&[4, 5], 36), false);
    }
}

#[test]
fn shortcut_declines_mixed_dtypes_and_agrees_with_tree_path() {
    let a = f64_tensor(&[3, 4], 41);
    let b = c64_tensor(&[4, 5], 42);
    assert!(!shortcut_applies("ij,jk->ik", &a, &b));
    let old = tree_path("ij,jk->ik", &a, &b);
    let mut engine = CpuEngine::serial();
    let new = [&a, &b].einsum("ij,jk->ik", &mut engine);
    match (old, new) {
        (Ok(old), Ok(new)) => assert_eq!(bits(&old), bits(&new)),
        (Err(_), Err(_)) => {}
        (old, new) => panic!("mixed dtype: {old:?} vs {new:?}"),
    }
}

#[test]
fn shortcut_typed_entry_matches_tree_path_bitwise() {
    let a = f64_tensor(&[6, 9], 51);
    let b = f64_tensor(&[9, 4], 52);
    let ta = TypedTensor::<f64>::from_vec_col_major(
        a.shape().to_vec(),
        a.as_slice::<f64>().unwrap().to_vec(),
    )
    .unwrap();
    let tb = TypedTensor::<f64>::from_vec_col_major(
        b.shape().to_vec(),
        b.as_slice::<f64>().unwrap().to_vec(),
    )
    .unwrap();
    let mut engine = CpuEngine::serial();
    let typed = [&ta, &tb].einsum("ij,jk->ik", &mut engine).unwrap();
    let old = tree_path("ij,jk->ik", &a, &b).unwrap();
    let typed_bits: Vec<u64> = typed
        .host_data()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect();
    assert_eq!(typed_bits, bits(&old));

    let plan =
        ConcreteEinsumPlan::prepare(&[&ta, &tb], "ij,jk->ik", &crate::EinsumOptions::default())
            .unwrap();
    let planned = plan.execute(&[&ta, &tb], &mut engine).unwrap();
    let planned_bits: Vec<u64> = planned
        .host_data()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect();
    assert_eq!(planned_bits, bits(&old));
}

/// Counting wrapper over [`CpuEngine`] that records `dot_general_read` and `transpose_read`
/// dispatches so tests verify that swapped exact-output contractions emit zero transposes.
struct DispatchSpyEngine {
    inner: CpuEngine,
    dot_general_reads: usize,
    transpose_reads: usize,
}

impl DispatchSpyEngine {
    fn new() -> Self {
        Self {
            inner: CpuEngine::serial(),
            dot_general_reads: 0,
            transpose_reads: 0,
        }
    }

    fn reset(&mut self) {
        self.dot_general_reads = 0;
        self.transpose_reads = 0;
    }
}

impl TensorStructural for DispatchSpyEngine {
    fn to_contiguous_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.to_contiguous_read(input)
    }

    fn copy_read_into(
        &mut self,
        src: TensorRead<'_>,
        dst: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        self.inner.copy_read_into(src, dst)
    }

    fn cast_read(&mut self, input: TensorRead<'_>, to: DType) -> tenferro_tensor::Result<Tensor> {
        self.inner.cast_read(input, to)
    }

    fn convert_read(
        &mut self,
        input: TensorRead<'_>,
        to: DType,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.convert_read(input, to)
    }

    fn transpose_read(
        &mut self,
        input: TensorRead<'_>,
        perm: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        self.transpose_reads += 1;
        self.inner.transpose_read(input, perm)
    }

    fn reshape_read(
        &mut self,
        input: TensorRead<'_>,
        shape: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.reshape_read(input, shape)
    }

    fn broadcast_in_dim_read(
        &mut self,
        input: TensorRead<'_>,
        shape: &[usize],
        dims: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.broadcast_in_dim_read(input, shape, dims)
    }

    fn extract_diagonal_read(
        &mut self,
        input: TensorRead<'_>,
        axis_a: usize,
        axis_b: usize,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.extract_diagonal_read(input, axis_a, axis_b)
    }

    fn embed_diagonal_read(
        &mut self,
        input: TensorRead<'_>,
        axis_a: usize,
        axis_b: usize,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.embed_diagonal_read(input, axis_a, axis_b)
    }

    fn tril_read(&mut self, input: TensorRead<'_>, k: i64) -> tenferro_tensor::Result<Tensor> {
        self.inner.tril_read(input, k)
    }

    fn triu_read(&mut self, input: TensorRead<'_>, k: i64) -> tenferro_tensor::Result<Tensor> {
        self.inner.triu_read(input, k)
    }
}

impl Engine for DispatchSpyEngine {}

impl TensorElementwise for DispatchSpyEngine {
    fn elementwise_read_into(
        &mut self,
        op: ElementwiseReadOp,
        inputs: &[TensorRead<'_>],
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        self.inner.elementwise_read_into(op, inputs, out)
    }

    fn add_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.add_read(lhs, rhs)
    }

    fn sub_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.sub_read(lhs, rhs)
    }

    fn mul_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.mul_read(lhs, rhs)
    }

    fn div_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.div_read(lhs, rhs)
    }

    fn neg_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.neg_read(input)
    }

    fn conj_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.conj_read(input)
    }

    fn abs_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.abs_read(input)
    }

    fn sign_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.sign_read(input)
    }

    fn maximum_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.maximum_read(lhs, rhs)
    }

    fn minimum_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.minimum_read(lhs, rhs)
    }

    fn compare_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        dir: &CompareDir,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.compare_read(lhs, rhs, dir)
    }

    fn select_read(
        &mut self,
        pred: TensorRead<'_>,
        on_true: TensorRead<'_>,
        on_false: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.select_read(pred, on_true, on_false)
    }

    fn clamp_read(
        &mut self,
        input: TensorRead<'_>,
        lower: TensorRead<'_>,
        upper: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.clamp_read(input, lower, upper)
    }
}

impl TensorAnalytic for DispatchSpyEngine {
    fn exp_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.exp_read(input)
    }

    fn log_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.log_read(input)
    }

    fn sin_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.sin_read(input)
    }

    fn cos_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.cos_read(input)
    }

    fn tanh_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.tanh_read(input)
    }

    fn sqrt_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.sqrt_read(input)
    }

    fn rsqrt_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.rsqrt_read(input)
    }

    fn pow_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.pow_read(lhs, rhs)
    }

    fn expm1_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.expm1_read(input)
    }

    fn log1p_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.log1p_read(input)
    }

    fn erf_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.erf_read(input)
    }

    fn erfc_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.erfc_read(input)
    }

    fn xlogy_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.xlogy_read(lhs, rhs)
    }
}

impl TensorReduction for DispatchSpyEngine {
    fn reduce_sum_read(
        &mut self,
        input: TensorRead<'_>,
        axes: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.reduce_sum_read(input, axes)
    }

    fn reduce_prod_read(
        &mut self,
        input: TensorRead<'_>,
        axes: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.reduce_prod_read(input, axes)
    }

    fn reduce_max_read(
        &mut self,
        input: TensorRead<'_>,
        axes: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.reduce_max_read(input, axes)
    }

    fn reduce_min_read(
        &mut self,
        input: TensorRead<'_>,
        axes: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.reduce_min_read(input, axes)
    }
}

impl TensorIndexing for DispatchSpyEngine {
    fn gather_read(
        &mut self,
        operand: TensorRead<'_>,
        start_indices: TensorRead<'_>,
        config: &GatherConfig,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.gather_read(operand, start_indices, config)
    }

    fn scatter_read(
        &mut self,
        operand: TensorRead<'_>,
        scatter_indices: TensorRead<'_>,
        updates: TensorRead<'_>,
        config: &ScatterConfig,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner
            .scatter_read(operand, scatter_indices, updates, config)
    }

    fn slice_read(
        &mut self,
        input: TensorRead<'_>,
        config: &SliceConfig,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.slice_read(input, config)
    }

    fn dynamic_slice_read(
        &mut self,
        input: TensorRead<'_>,
        starts: TensorRead<'_>,
        slice_sizes: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.dynamic_slice_read(input, starts, slice_sizes)
    }

    fn dynamic_update_slice_read(
        &mut self,
        operand: TensorRead<'_>,
        update: TensorRead<'_>,
        starts: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner
            .dynamic_update_slice_read(operand, update, starts)
    }

    fn pad_read(
        &mut self,
        input: TensorRead<'_>,
        config: &PadConfig,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.pad_read(input, config)
    }

    fn concatenate_read(
        &mut self,
        inputs: &[TensorRead<'_>],
        axis: usize,
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.concatenate_read(inputs, axis)
    }

    fn reverse_read(
        &mut self,
        input: TensorRead<'_>,
        axes: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        self.inner.reverse_read(input, axes)
    }
}

impl TensorDot for DispatchSpyEngine {
    fn dot_general_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        config: &DotGeneralConfig,
    ) -> tenferro_tensor::Result<Tensor> {
        self.dot_general_reads += 1;
        self.inner.dot_general_read(lhs, rhs, config)
    }
}

impl tenferro_tensor::TensorRandom for DispatchSpyEngine {}

impl TensorFusion for DispatchSpyEngine {}
impl TensorBuffer for DispatchSpyEngine {}
impl SessionCachedDot for DispatchSpyEngine {}

impl TensorDeviceTransfer for DispatchSpyEngine {
    fn download_to_host(&mut self, tensor: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.download_to_host(tensor)
    }

    fn upload_host_tensor(&mut self, tensor: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        self.inner.upload_host_tensor(tensor)
    }
}

#[test]
fn swapped_binary_dot_avoids_transpose_read_and_matches_reference() {
    // Pattern matching n30m14 einsum#139 (col-major output == [rhs_free..., lhs_free...]):
    // lhs: [4, 3, 2, 1, 0], rhs: [0, 5, 6, 2], out: [5, 6, 4, 3, 1].
    let a = c64_tensor(&[2, 3, 2, 2, 2], 71);
    let b = c64_tensor(&[2, 2, 3, 2], 72);
    let subscripts = EinsumSubscripts::new(&[&[4, 3, 2, 1, 0], &[0, 5, 6, 2]], &[5, 6, 4, 3, 1]);

    // Reference: original-order dot_general followed by transpose_read.
    let mut ref_engine = CpuEngine::serial();
    let ref_dot = ref_engine
        .dot_general_read(
            TensorRead::from_tensor(&a),
            TensorRead::from_tensor(&b),
            &DotGeneralConfig {
                lhs_contracting_dims: tinyvec::tiny_vec![2, 4],
                rhs_contracting_dims: tinyvec::tiny_vec![3, 0],
                lhs_batch_dims: Default::default(),
                rhs_batch_dims: Default::default(),
            },
        )
        .unwrap();
    let expected = ref_engine
        .transpose_read(TensorRead::from_tensor(&ref_dot), &[3, 4, 0, 1, 2])
        .unwrap();

    let mut spy = DispatchSpyEngine::new();
    let reads = [TensorRead::from_tensor(&a), TensorRead::from_tensor(&b)];
    let got_reads = reads.einsum(&subscripts, &mut spy).unwrap();
    assert_eq!(spy.dot_general_reads, 1);
    assert_eq!(
        spy.transpose_reads, 0,
        "swapped binary dot must not allocate a post-dot transpose_read copy"
    );
    assert_eq!(got_reads.shape(), expected.shape());
    for (g, e) in got_reads
        .as_slice::<Complex64>()
        .unwrap()
        .iter()
        .zip(expected.as_slice::<Complex64>().unwrap())
    {
        assert!((g - e).norm() < 1e-13, "got {g:?}, expected {e:?}");
    }

    // Prepared plan execution also uses the swapped shortcut with zero transposes.
    let plan =
        ConcreteEinsumPlan::prepare(&[&a, &b], &subscripts, &crate::EinsumOptions::default())
            .unwrap();
    spy.reset();
    let got_plan = plan.execute(&reads, &mut spy).unwrap();
    assert_eq!(spy.dot_general_reads, 1);
    assert_eq!(spy.transpose_reads, 0);
    assert_eq!(bits(&got_plan), bits(&got_reads));

    // Tree execution path also selects the swapped exact-output dot with zero transposes.
    let tree = plan_subscripts(&Subscripts::from(&subscripts), &[a.shape(), b.shape()]).unwrap();
    spy.reset();
    let got_tree = eager_einsum_exec(&mut spy, &[&a, &b], &tree).unwrap();
    assert_eq!(spy.dot_general_reads, 1);
    assert_eq!(spy.transpose_reads, 0);
    assert_eq!(bits(&got_tree), bits(&got_reads));

    // Negative control: an interleaved output permutation cannot be expressed by operand swap,
    // so it still performs one dot_general_read and one transpose_read.
    let interleaved = EinsumSubscripts::new(&[&[4, 3, 2, 1, 0], &[0, 5, 6, 2]], &[5, 4, 6, 3, 1]);
    spy.reset();
    let got_interleaved = reads.einsum(&interleaved, &mut spy).unwrap();
    assert_eq!(spy.dot_general_reads, 1);
    assert_eq!(spy.transpose_reads, 1);
    assert_eq!(got_interleaved.shape(), &[2, 2, 3, 3, 2]);
}
