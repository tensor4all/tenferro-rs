//! Reusable destination validation and sentinel tests for concrete `_into`
//! methods (#3351, extended to the unary family by #3355).
//!
//! # Verified scope and limitations
//!
//! - Exercises both statically typed (`TypedTensorWrite`) and dtype-erased
//!   (`TensorWrite`) destinations across compact, offset, transposed,
//!   non-unit-strided, empty, and supported signed-stride layouts, including
//!   guard sentinels outside the logical destination and NaN/-0/+Inf-poisoned
//!   overwrite targets.
//! - Exercises pre-write rejection for undeclared [`DestMode`], wrong output
//!   dtype, wrong output shape, incompatible broadcast shapes, mismatched
//!   placement, read-only storage, and detectable backend storage overlap,
//!   verifying that destination elements, guard slots, and provider dispatch
//!   stay untouched on rejection.
//! - Safe Rust borrow rules already exclude host input/output aliasing at
//!   compile time, and safe mutable view constructors (`TypedTensorViewMut`)
//!   already exclude out-of-bounds and self-overlapping mutable layouts; these
//!   tests never form aliased Rust references.
//! - Provider-owned admission (such as CPU refusing device residency,
//!   conjugation refusing integer/bool dtypes, and integer division by zero
//!   returning `ErrorKind::NumericalFailure`) remains on the provider side of
//!   the boundary and is verified independently of concrete validation.

use std::any::Any;

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    AllocationDomainId, AllocationId, BackendStorage, CompareDir, DType, Dest, DotGeneralConfig,
    ElementwiseReadOp, Engine, ErrorKind, GatherConfig, MemoryKind, PadConfig, Placement,
    ScatterConfig, SessionCachedDot, SliceConfig, StorageBuffer, Tensor, TensorAnalytic,
    TensorBuffer, TensorDeviceTransfer, TensorDot, TensorElementwise, TensorFusion, TensorIndexing,
    TensorRandom, TensorRead, TensorReduction, TensorStructural, TensorView, TensorViewMut,
    TensorWrite, TypedTensor, TypedTensorView, TypedTensorViewMut, TypedTensorWrite,
    ValidationError,
};

use super::TR;
use crate::CoreOps;

const GUARD_F64: f64 = 1337.25;
const SENTINEL_F64: [f64; 6] = [7.5, -0.0, 9.25, -4.5, 11.75, 0.125];
const GUARD_C64: Complex64 = Complex64::new(1337.25, -409.5);

#[derive(Debug)]
struct TestBackendStorage {
    domain: AllocationDomainId,
    allocation: AllocationId,
    len: usize,
    read_only: bool,
}

impl BackendStorage<f64> for TestBackendStorage {
    fn len(&self) -> usize {
        self.len
    }

    fn backend_family(&self) -> &'static str {
        "destination-test-backend"
    }

    fn allocation_domain(&self) -> Option<AllocationDomainId> {
        Some(self.domain)
    }

    fn allocation_id(&self) -> Option<AllocationId> {
        Some(self.allocation)
    }

    fn is_read_only(&self) -> bool {
        self.read_only
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn backend_f64_typed(
    shape: Vec<usize>,
    domain: AllocationDomainId,
    allocation: AllocationId,
    read_only: bool,
) -> TypedTensor<f64> {
    let len = shape.iter().product();
    let placement = Placement {
        memory_kind: MemoryKind::Device,
        device: None,
        cpu_affinity: None,
    };
    TypedTensor::<f64>::from_buffer_col_major(
        shape,
        StorageBuffer::Backend(Box::new(TestBackendStorage {
            domain,
            allocation,
            len,
            read_only,
        })),
        placement,
    )
    .expect("valid backend tensor")
}

/// Minimal spy engine that counts provider entry calls and rejects execution
/// with a sentinel `Error::Unsupported`. Used to prove concrete validation
/// rejects invalid destinations before touching the provider, while valid
/// metadata reaches the provider-owned boundary.
#[derive(Default)]
struct SpyEngine {
    elementwise_into_calls: usize,
    copy_into_calls: usize,
}

macro_rules! unused_spy_methods {
    ($(fn $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty;)+) => {
        $(
            fn $name(&mut self, $($arg: $ty),*) -> $ret {
                $(let _ = &$arg;)*
                panic!(concat!(stringify!($name), " should not be called by destination spy tests"))
            }
        )+
    };
}

impl TensorElementwise for SpyEngine {
    fn elementwise_read_into(
        &mut self,
        op: ElementwiseReadOp,
        _inputs: &[TensorRead<'_>],
        _out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        self.elementwise_into_calls += 1;
        Err(tenferro_tensor::Error::unsupported(
            op.label(),
            "spy provider boundary reached",
        ))
    }

    unused_spy_methods! {
        fn add_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn sub_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn mul_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn div_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn maximum_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn minimum_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn neg_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn conj_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn abs_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn sign_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn compare_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>, dir: &CompareDir) -> tenferro_tensor::Result<Tensor>;
        fn select_read(pred: TensorRead<'_>, on_true: TensorRead<'_>, on_false: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn clamp_read(input: TensorRead<'_>, lower: TensorRead<'_>, upper: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
    }
}

impl TensorRandom for SpyEngine {}

impl TensorAnalytic for SpyEngine {
    unused_spy_methods! {
        fn exp_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn log_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn sin_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn cos_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn tanh_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn sqrt_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn rsqrt_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn pow_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn expm1_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn log1p_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn erf_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn erfc_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn xlogy_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
    }
}

impl TensorStructural for SpyEngine {
    fn copy_read_into(
        &mut self,
        _src: TensorRead<'_>,
        _dst: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        self.copy_into_calls += 1;
        Err(tenferro_tensor::Error::unsupported(
            "copy_read_into",
            "spy provider boundary reached",
        ))
    }

    unused_spy_methods! {
        fn to_contiguous_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn cast_read(input: TensorRead<'_>, to: DType) -> tenferro_tensor::Result<Tensor>;
        fn extract_diagonal_read(input: TensorRead<'_>, axis_a: usize, axis_b: usize) -> tenferro_tensor::Result<Tensor>;
        fn embed_diagonal_read(input: TensorRead<'_>, axis_a: usize, axis_b: usize) -> tenferro_tensor::Result<Tensor>;
        fn tril_read(input: TensorRead<'_>, k: i64) -> tenferro_tensor::Result<Tensor>;
        fn triu_read(input: TensorRead<'_>, k: i64) -> tenferro_tensor::Result<Tensor>;
        fn transpose_read(input: TensorRead<'_>, perm: &[usize]) -> tenferro_tensor::Result<Tensor>;
        fn reshape_read(input: TensorRead<'_>, shape: &[usize]) -> tenferro_tensor::Result<Tensor>;
        fn broadcast_in_dim_read(input: TensorRead<'_>, shape: &[usize], dims: &[usize]) -> tenferro_tensor::Result<Tensor>;
    }
}

impl TensorReduction for SpyEngine {
    unused_spy_methods! {
        fn reduce_sum_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
        fn reduce_prod_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
        fn reduce_max_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
        fn reduce_min_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
    }
}

impl TensorIndexing for SpyEngine {
    unused_spy_methods! {
        fn gather_read(operand: TensorRead<'_>, start_indices: TensorRead<'_>, config: &GatherConfig) -> tenferro_tensor::Result<Tensor>;
        fn scatter_read(operand: TensorRead<'_>, scatter_indices: TensorRead<'_>, updates: TensorRead<'_>, config: &ScatterConfig) -> tenferro_tensor::Result<Tensor>;
        fn slice_read(input: TensorRead<'_>, config: &SliceConfig) -> tenferro_tensor::Result<Tensor>;
        fn dynamic_slice_read(input: TensorRead<'_>, starts: TensorRead<'_>, slice_sizes: &[usize]) -> tenferro_tensor::Result<Tensor>;
        fn dynamic_update_slice_read(operand: TensorRead<'_>, update: TensorRead<'_>, starts: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn pad_read(input: TensorRead<'_>, config: &PadConfig) -> tenferro_tensor::Result<Tensor>;
        fn concatenate_read(inputs: &[TensorRead<'_>], axis: usize) -> tenferro_tensor::Result<Tensor>;
        fn reverse_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
    }
}

impl TensorDot for SpyEngine {
    unused_spy_methods! {
        fn dot_general_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>, config: &DotGeneralConfig) -> tenferro_tensor::Result<Tensor>;
    }
}

impl TensorFusion for SpyEngine {}
impl TensorBuffer for SpyEngine {}

impl TensorDeviceTransfer for SpyEngine {
    unused_spy_methods! {
        fn download_to_host(tensor: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        fn upload_host_tensor(tensor: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
    }
}

impl SessionCachedDot for SpyEngine {}
impl Engine for SpyEngine {}

/// Layout case for a 2x3 destination embedded in a guarded backing buffer.
#[derive(Clone, Copy)]
struct GuardedLayoutCase {
    label: &'static str,
    buf_len: usize,
    strides: [isize; 2],
    offset: isize,
}

const GUARDED_2X3_LAYOUTS: [GuardedLayoutCase; 7] = [
    GuardedLayoutCase {
        label: "compact-view",
        buf_len: 6,
        strides: [1, 2],
        offset: 0,
    },
    GuardedLayoutCase {
        label: "offset-compact",
        buf_len: 10,
        strides: [1, 2],
        offset: 2,
    },
    GuardedLayoutCase {
        label: "transposed",
        buf_len: 10,
        strides: [3, 1],
        offset: 2,
    },
    GuardedLayoutCase {
        label: "strided-with-gaps",
        buf_len: 18,
        strides: [2, 5],
        offset: 1,
    },
    GuardedLayoutCase {
        label: "negative-stride-axis0",
        buf_len: 10,
        strides: [-1, 2],
        offset: 3,
    },
    GuardedLayoutCase {
        label: "negative-stride-both-axes",
        buf_len: 10,
        strides: [-1, -2],
        offset: 7,
    },
    GuardedLayoutCase {
        label: "negative-stride-transposed",
        buf_len: 10,
        strides: [-3, -1],
        offset: 7,
    },
];

fn reachable_indices_2x3(case: GuardedLayoutCase) -> Vec<usize> {
    let mut out = Vec::with_capacity(6);
    for col in 0..3 {
        for row in 0..2 {
            let idx =
                case.offset + (row as isize) * case.strides[0] + (col as isize) * case.strides[1];
            out.push(usize::try_from(idx).expect("non-negative index"));
        }
    }
    out
}

fn assert_bits_eq_f64(actual: &[f64], expected: &[f64], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{context}: element {i} mismatch (got {got}, want {want})"
        );
    }
}

fn assert_bits_eq_c64(actual: &[Complex64], expected: &[Complex64], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            (got.re.to_bits(), got.im.to_bits()),
            (want.re.to_bits(), want.im.to_bits()),
            "{context}: element {i} mismatch (got {got}, want {want})"
        );
    }
}

fn lhs_2x3() -> TR<TypedTensor<f64>> {
    Ok(TypedTensor::from_vec_col_major(
        vec![2, 3],
        vec![1.5, -2.25, 3.0, -0.5, 4.25, -1.75],
    )?)
}

fn rhs_2x3() -> TR<TypedTensor<f64>> {
    Ok(TypedTensor::from_vec_col_major(
        vec![2, 3],
        vec![0.5, 2.0, -1.5, 0.25, -2.0, 3.5],
    )?)
}

type TypedAllocRef =
    fn(&TypedTensor<f64>, &TypedTensor<f64>, &mut dyn Engine) -> TR<TypedTensor<f64>>;
type TypedRunInto = fn(
    &TypedTensor<f64>,
    &TypedTensor<f64>,
    &mut dyn Engine,
    Dest<TypedTensorWrite<'_, f64>>,
) -> tenferro_tensor::Result<()>;
type TypedViewRunInto = fn(
    &TypedTensorView<'_, f64>,
    &TypedTensorView<'_, f64>,
    &mut dyn Engine,
    Dest<TypedTensorWrite<'_, f64>>,
) -> tenferro_tensor::Result<()>;

/// Reusable typed overwrite case specification for a unary or binary core op.
struct TypedOverwriteCase {
    name: &'static str,
    alloc_ref: TypedAllocRef,
    run_into: TypedRunInto,
    run_view_into: TypedViewRunInto,
}

type ErasedAllocRef = fn(&Tensor, &Tensor, &mut dyn Engine) -> TR<Tensor>;
type ErasedRunInto =
    fn(&Tensor, &Tensor, &mut dyn Engine, Dest<TensorWrite<'_>>) -> tenferro_tensor::Result<()>;
type ErasedReadRunInto = fn(
    &TensorRead<'_>,
    &TensorRead<'_>,
    &mut dyn Engine,
    Dest<TensorWrite<'_>>,
) -> tenferro_tensor::Result<()>;

/// Reusable erased overwrite case specification for a unary or binary core op.
struct ErasedOverwriteCase {
    name: &'static str,
    alloc_ref: ErasedAllocRef,
    run_into: ErasedRunInto,
    run_read_into: ErasedReadRunInto,
}

macro_rules! unary_cases {
    ($case:ident, $view:ident: $($op:ident, $into:ident;)*) => {
        [$($case {
            name: stringify!($into),
            alloc_ref: |a, _, e| Ok(a.$op(e)?),
            run_into: |a, _, e, d| a.$into(e, d),
            $view: |a, _, e, d| a.$into(e, d),
        },)*]
    };
}

/// The unary operations #3355 added, as cases of either representation.
macro_rules! added_unary_cases {
    ($case:ident, $view:ident) => {
        unary_cases! { $case, $view:
            exp, exp_into;
            sign, sign_into;
            log, log_into;
            expm1, expm1_into;
            log1p, log1p_into;
            erf, erf_into;
            erfc, erfc_into;
            sin, sin_into;
            cos, cos_into;
            tanh, tanh_into;
            sqrt, sqrt_into;
            rsqrt, rsqrt_into;
            sigmoid, sigmoid_into;
            silu, silu_into;
            softplus, softplus_into;
            gelu, gelu_into;
            gelu_tanh, gelu_tanh_into;
        }
    };
}

fn all_typed_overwrite_cases() -> Vec<TypedOverwriteCase> {
    let mut cases = vec![
        TypedOverwriteCase {
            name: "add_into",
            alloc_ref: |a, b, e| Ok(a.add(b, e)?),
            run_into: |a, b, e, d| a.add_into(b, e, d),
            run_view_into: |a, b, e, d| a.add_into(b, e, d),
        },
        TypedOverwriteCase {
            name: "sub_into",
            alloc_ref: |a, b, e| Ok(a.sub(b, e)?),
            run_into: |a, b, e, d| a.sub_into(b, e, d),
            run_view_into: |a, b, e, d| a.sub_into(b, e, d),
        },
        TypedOverwriteCase {
            name: "mul_into",
            alloc_ref: |a, b, e| Ok(a.mul(b, e)?),
            run_into: |a, b, e, d| a.mul_into(b, e, d),
            run_view_into: |a, b, e, d| a.mul_into(b, e, d),
        },
        TypedOverwriteCase {
            name: "div_into",
            alloc_ref: |a, b, e| Ok(a.div(b, e)?),
            run_into: |a, b, e, d| a.div_into(b, e, d),
            run_view_into: |a, b, e, d| a.div_into(b, e, d),
        },
        TypedOverwriteCase {
            name: "neg_into",
            alloc_ref: |a, _, e| Ok(a.neg(e)?),
            run_into: |a, _, e, d| a.neg_into(e, d),
            run_view_into: |a, _, e, d| a.neg_into(e, d),
        },
        TypedOverwriteCase {
            name: "conj_into",
            alloc_ref: |a, _, e| Ok(a.conj(e)?),
            run_into: |a, _, e, d| a.conj_into(e, d),
            run_view_into: |a, _, e, d| a.conj_into(e, d),
        },
    ];
    cases.extend(added_unary_cases!(TypedOverwriteCase, run_view_into));
    cases
}

fn all_erased_overwrite_cases() -> Vec<ErasedOverwriteCase> {
    let mut cases = vec![
        ErasedOverwriteCase {
            name: "add_into",
            alloc_ref: |a, b, e| Ok(a.add(b, e)?),
            run_into: |a, b, e, d| a.add_into(b, e, d),
            run_read_into: |a, b, e, d| a.add_into(b, e, d),
        },
        ErasedOverwriteCase {
            name: "sub_into",
            alloc_ref: |a, b, e| Ok(a.sub(b, e)?),
            run_into: |a, b, e, d| a.sub_into(b, e, d),
            run_read_into: |a, b, e, d| a.sub_into(b, e, d),
        },
        ErasedOverwriteCase {
            name: "mul_into",
            alloc_ref: |a, b, e| Ok(a.mul(b, e)?),
            run_into: |a, b, e, d| a.mul_into(b, e, d),
            run_read_into: |a, b, e, d| a.mul_into(b, e, d),
        },
        ErasedOverwriteCase {
            name: "div_into",
            alloc_ref: |a, b, e| Ok(a.div(b, e)?),
            run_into: |a, b, e, d| a.div_into(b, e, d),
            run_read_into: |a, b, e, d| a.div_into(b, e, d),
        },
        ErasedOverwriteCase {
            name: "neg_into",
            alloc_ref: |a, _, e| Ok(a.neg(e)?),
            run_into: |a, _, e, d| a.neg_into(e, d),
            run_read_into: |a, _, e, d| a.neg_into(e, d),
        },
        ErasedOverwriteCase {
            name: "conj_into",
            alloc_ref: |a, _, e| Ok(a.conj(e)?),
            run_into: |a, _, e, d| a.conj_into(e, d),
            run_read_into: |a, _, e, d| a.conj_into(e, d),
        },
    ];
    cases.extend(added_unary_cases!(ErasedOverwriteCase, run_read_into));
    cases
}

fn assert_typed_overwrite_contract(case: &TypedOverwriteCase) -> TR<()> {
    let mut engine = CpuEngine::serial();
    let a = lhs_2x3()?;
    let b = rhs_2x3()?;
    let want = (case.alloc_ref)(&a, &b, &mut engine)?;
    let want_slice = want.host_data()?;

    // 1. Compact owned destination with NaN / -0.0 / +Inf poison.
    for poison in [f64::NAN, -0.0, f64::INFINITY] {
        let mut out = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![poison; 6])?;
        (case.run_into)(&a, &b, &mut engine, Dest::overwrite(&mut out))?;
        assert_bits_eq_f64(
            out.host_data()?,
            want_slice,
            &format!("{} typed compact owned poison={poison}", case.name),
        );
    }

    // 2. Compact view, offset, transposed, gap-strided, and signed-stride views
    //    with NaN-poisoned reachable slots and untouched guard slots.
    for layout in GUARDED_2X3_LAYOUTS {
        let reachable = reachable_indices_2x3(layout);
        let mut storage = vec![GUARD_F64; layout.buf_len];
        for &slot in &reachable {
            storage[slot] = f64::NAN;
        }
        {
            let view = TypedTensorViewMut::from_slice(
                [2, 3],
                layout.strides,
                layout.offset,
                &mut storage,
            )?;
            (case.run_into)(&a, &b, &mut engine, Dest::overwrite(view))?;
        }
        let mut expected_storage = vec![GUARD_F64; layout.buf_len];
        for (linear, &slot) in reachable.iter().enumerate() {
            expected_storage[slot] = want_slice[linear];
        }
        assert_bits_eq_f64(
            &storage,
            &expected_storage,
            &format!("{} typed layout {}", case.name, layout.label),
        );
    }

    // 3. Empty destinations (owned and offset view over guarded backing storage).
    for empty_shape in [vec![0, 3], vec![2, 0]] {
        let ea = TypedTensor::<f64>::from_vec_col_major(empty_shape.clone(), vec![])?;
        let eb = TypedTensor::<f64>::from_vec_col_major(empty_shape.clone(), vec![])?;
        let mut empty_owned = TypedTensor::<f64>::from_vec_col_major(empty_shape.clone(), vec![])?;
        (case.run_into)(&ea, &eb, &mut engine, Dest::overwrite(&mut empty_owned))?;
        assert_eq!(empty_owned.shape(), empty_shape.as_slice());

        let mut guard_buf = vec![GUARD_F64; 4];
        {
            let empty_view =
                TypedTensorViewMut::from_slice(&empty_shape, [1, 1], 2, &mut guard_buf)?;
            (case.run_into)(&ea, &eb, &mut engine, Dest::overwrite(empty_view))?;
        }
        assert_bits_eq_f64(
            &guard_buf,
            &[GUARD_F64; 4],
            &format!("{} typed empty view {:?}", case.name, empty_shape),
        );
    }

    // 4. Disjoint host slices safely split from one allocation via split_at_mut.
    {
        let mut combined = [GUARD_F64; 24];
        combined[0..6].copy_from_slice(a.host_data()?);
        combined[6..12].copy_from_slice(b.host_data()?);
        for slot in &mut combined[14..20] {
            *slot = f64::NAN;
        }
        let (inputs_slice, out_slice) = combined.split_at_mut(12);
        let lhs_view = TypedTensorView::from_slice([2, 3], [1, 2], 0, &inputs_slice[0..6])?;
        let rhs_view = TypedTensorView::from_slice([2, 3], [1, 2], 0, &inputs_slice[6..12])?;
        let out_view = TypedTensorViewMut::from_slice([2, 3], [1, 2], 2, out_slice)?;
        (case.run_view_into)(&lhs_view, &rhs_view, &mut engine, Dest::overwrite(out_view))?;
        assert_bits_eq_f64(
            &out_slice[0..2],
            &[GUARD_F64; 2],
            &format!("{} typed split_at_mut leading guard", case.name),
        );
        assert_bits_eq_f64(
            &out_slice[2..8],
            want_slice,
            &format!("{} typed split_at_mut result", case.name),
        );
        assert_bits_eq_f64(
            &out_slice[8..12],
            &[GUARD_F64; 4],
            &format!("{} typed split_at_mut trailing guard", case.name),
        );
    }

    // 5. Unsupported modes leave guarded strided destination and spy engine untouched.
    for mode_label in ["accumulate", "scaled"] {
        let mut spy = SpyEngine::default();
        let mut storage = vec![GUARD_F64; 10];
        storage[2..8].copy_from_slice(&SENTINEL_F64);
        let before = storage.clone();
        let err = {
            let view = TypedTensorViewMut::from_slice([2, 3], [1, 2], 2, &mut storage)?;
            let dest = if mode_label == "accumulate" {
                Dest::accumulate(view)
            } else {
                Dest::scaled(view, 2.0_f64, 0.5_f64)
            };
            (case.run_into)(&a, &b, &mut spy, dest).expect_err("undeclared mode must be rejected")
        };
        assert_eq!(
            err.kind(),
            ErrorKind::Unsupported,
            "{} {mode_label}: {err}",
            case.name
        );
        assert_eq!(spy.elementwise_into_calls + spy.copy_into_calls, 0);
        assert_bits_eq_f64(
            &storage,
            &before,
            &format!("{} typed {mode_label} untouched", case.name),
        );
    }

    // 6. Wrong destination shapes leave guarded destination and spy engine untouched.
    for bad_shape in [vec![6], vec![3, 2], vec![0, 3]] {
        let mut spy = SpyEngine::default();
        let mut storage = vec![GUARD_F64; 10];
        let count: usize = bad_shape.iter().product();
        if count == 6 {
            storage[2..8].copy_from_slice(&SENTINEL_F64);
        }
        let before = storage.clone();
        let strides: Vec<isize> = if bad_shape.len() == 1 {
            vec![1]
        } else {
            vec![1, bad_shape[0].max(1) as isize]
        };
        let err = {
            let view = TypedTensorViewMut::from_slice(&bad_shape, &strides, 2, &mut storage)?;
            (case.run_into)(&a, &b, &mut spy, Dest::overwrite(view))
                .expect_err("wrong shape must be rejected")
        };
        assert!(
            matches!(
                err,
                tenferro_tensor::Error::Validation {
                    source: ValidationError::ShapeMismatch(_),
                    ..
                }
            ),
            "{} typed wrong shape {bad_shape:?}: {err}",
            case.name
        );
        assert_eq!(spy.elementwise_into_calls + spy.copy_into_calls, 0);
        assert_bits_eq_f64(
            &storage,
            &before,
            &format!("{} typed wrong shape {bad_shape:?} untouched", case.name),
        );
    }

    // 7. Mismatched placement leaves destination and spy engine untouched.
    {
        let mut spy = SpyEngine::default();
        let mut pinned = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], SENTINEL_F64.to_vec())?;
        pinned.set_placement(Placement {
            memory_kind: MemoryKind::PinnedHost,
            device: None,
            cpu_affinity: None,
        })?;
        let err = (case.run_into)(&a, &b, &mut spy, Dest::overwrite(&mut pinned))
            .expect_err("mismatched placement must be rejected");
        assert!(
            matches!(
                err,
                tenferro_tensor::Error::Validation {
                    source: ValidationError::InvalidArgument {
                        argument: "placement",
                        ..
                    },
                    ..
                }
            ),
            "{} typed placement mismatch: {err}",
            case.name
        );
        assert_eq!(spy.elementwise_into_calls + spy.copy_into_calls, 0);
        assert_bits_eq_f64(
            pinned.host_data()?,
            &SENTINEL_F64,
            &format!("{} typed placement mismatch untouched", case.name),
        );
    }

    // 8. Read-only destination and detectable backend alias overlap are rejected
    //    before entering the provider, without forming aliased Rust references.
    {
        let domain = AllocationDomainId::fresh();
        let dev_a = backend_f64_typed(vec![2, 3], domain, AllocationId::from_backend_id(10), false);
        let dev_b = backend_f64_typed(vec![2, 3], domain, AllocationId::from_backend_id(11), false);
        let mut dev_ro =
            backend_f64_typed(vec![2, 3], domain, AllocationId::from_backend_id(12), true);
        let mut spy = SpyEngine::default();
        let err = (case.run_into)(&dev_a, &dev_b, &mut spy, Dest::overwrite(&mut dev_ro))
            .expect_err("read-only destination must be rejected");
        assert!(
            matches!(err, tenferro_tensor::Error::ReadOnlyStorage { .. }),
            "{} typed read-only: {err}",
            case.name
        );
        assert_eq!(spy.elementwise_into_calls + spy.copy_into_calls, 0);

        let mut dev_alias =
            backend_f64_typed(vec![2, 3], domain, AllocationId::from_backend_id(10), false);
        let err = (case.run_into)(&dev_a, &dev_b, &mut spy, Dest::overwrite(&mut dev_alias))
            .expect_err("aliased backend storage must be rejected");
        assert!(
            matches!(
                err,
                tenferro_tensor::Error::Validation {
                    source: ValidationError::InvalidArgument {
                        argument: "out",
                        ..
                    },
                    ..
                }
            ),
            "{} typed backend alias: {err}",
            case.name
        );
        assert_eq!(spy.elementwise_into_calls + spy.copy_into_calls, 0);

        // Distinct writable backend destination passes concrete validation and
        // reaches the provider-owned boundary.
        let mut dev_ok =
            backend_f64_typed(vec![2, 3], domain, AllocationId::from_backend_id(13), false);
        let err = (case.run_into)(&dev_a, &dev_b, &mut spy, Dest::overwrite(&mut dev_ok))
            .expect_err("spy provider returns Unsupported once reached");
        assert_eq!(err.kind(), ErrorKind::Unsupported);
        assert_eq!(spy.elementwise_into_calls + spy.copy_into_calls, 1);
    }

    Ok(())
}

fn assert_erased_overwrite_contract(case: &ErasedOverwriteCase) -> TR<()> {
    let mut engine = CpuEngine::serial();
    let a = Tensor::from_typed(lhs_2x3()?);
    let b = Tensor::from_typed(rhs_2x3()?);
    let want = (case.alloc_ref)(&a, &b, &mut engine)?;
    let want_slice = want.as_slice::<f64>()?;

    // 1. Compact owned destination with NaN / -0.0 / +Inf poison.
    for poison in [f64::NAN, -0.0, f64::INFINITY] {
        let mut out = Tensor::from_vec_col_major(vec![2, 3], vec![poison; 6])?;
        (case.run_into)(&a, &b, &mut engine, Dest::overwrite(&mut out))?;
        assert_bits_eq_f64(
            out.as_slice::<f64>()?,
            want_slice,
            &format!("{} erased compact owned poison={poison}", case.name),
        );
    }

    // 2. Compact view, offset, transposed, gap-strided, and signed-stride views
    //    with NaN-poisoned reachable slots and untouched guard slots.
    for layout in GUARDED_2X3_LAYOUTS {
        let reachable = reachable_indices_2x3(layout);
        let mut storage = vec![GUARD_F64; layout.buf_len];
        for &slot in &reachable {
            storage[slot] = f64::NAN;
        }
        {
            let view = TensorViewMut::F64(TypedTensorViewMut::from_slice(
                [2, 3],
                layout.strides,
                layout.offset,
                &mut storage,
            )?);
            (case.run_into)(&a, &b, &mut engine, Dest::overwrite(view))?;
        }
        let mut expected_storage = vec![GUARD_F64; layout.buf_len];
        for (linear, &slot) in reachable.iter().enumerate() {
            expected_storage[slot] = want_slice[linear];
        }
        assert_bits_eq_f64(
            &storage,
            &expected_storage,
            &format!("{} erased layout {}", case.name, layout.label),
        );
    }

    // 3. Empty destinations (owned and offset view over guarded backing storage).
    for empty_shape in [vec![0, 3], vec![2, 0]] {
        let ea = Tensor::from_vec_col_major(empty_shape.clone(), Vec::<f64>::new())?;
        let eb = Tensor::from_vec_col_major(empty_shape.clone(), Vec::<f64>::new())?;
        let mut empty_owned = Tensor::from_vec_col_major(empty_shape.clone(), Vec::<f64>::new())?;
        (case.run_into)(&ea, &eb, &mut engine, Dest::overwrite(&mut empty_owned))?;
        assert_eq!(empty_owned.shape(), empty_shape.as_slice());

        let mut guard_buf = vec![GUARD_F64; 4];
        {
            let empty_view = TensorViewMut::F64(TypedTensorViewMut::from_slice(
                &empty_shape,
                [1, 1],
                2,
                &mut guard_buf,
            )?);
            (case.run_into)(&ea, &eb, &mut engine, Dest::overwrite(empty_view))?;
        }
        assert_bits_eq_f64(
            &guard_buf,
            &[GUARD_F64; 4],
            &format!("{} erased empty view {:?}", case.name, empty_shape),
        );
    }

    // 4. Disjoint host slices safely split from one allocation via split_at_mut.
    {
        let mut combined = [GUARD_F64; 24];
        combined[0..6].copy_from_slice(a.as_slice::<f64>()?);
        combined[6..12].copy_from_slice(b.as_slice::<f64>()?);
        for slot in &mut combined[14..20] {
            *slot = f64::NAN;
        }
        let (inputs_slice, out_slice) = combined.split_at_mut(12);
        let lhs_read = TensorRead::from_view(TensorView::F64(TypedTensorView::from_slice(
            [2, 3],
            [1, 2],
            0,
            &inputs_slice[0..6],
        )?));
        let rhs_read = TensorRead::from_view(TensorView::F64(TypedTensorView::from_slice(
            [2, 3],
            [1, 2],
            0,
            &inputs_slice[6..12],
        )?));
        let out_view = TensorViewMut::F64(TypedTensorViewMut::from_slice(
            [2, 3],
            [1, 2],
            2,
            out_slice,
        )?);
        (case.run_read_into)(&lhs_read, &rhs_read, &mut engine, Dest::overwrite(out_view))?;
        assert_bits_eq_f64(
            &out_slice[0..2],
            &[GUARD_F64; 2],
            &format!("{} erased split_at_mut leading guard", case.name),
        );
        assert_bits_eq_f64(
            &out_slice[2..8],
            want_slice,
            &format!("{} erased split_at_mut result", case.name),
        );
        assert_bits_eq_f64(
            &out_slice[8..12],
            &[GUARD_F64; 4],
            &format!("{} erased split_at_mut trailing guard", case.name),
        );
    }

    // 5. Unsupported modes leave guarded destination and spy engine untouched.
    for mode_label in ["accumulate", "scaled"] {
        let mut spy = SpyEngine::default();
        let mut storage = vec![GUARD_F64; 10];
        storage[2..8].copy_from_slice(&SENTINEL_F64);
        let before = storage.clone();
        let err = {
            let view = TensorViewMut::F64(TypedTensorViewMut::from_slice(
                [2, 3],
                [1, 2],
                2,
                &mut storage,
            )?);
            let dest = if mode_label == "accumulate" {
                Dest::accumulate(view)
            } else {
                Dest::scaled(view, 2.0_f64, 0.5_f64)
            };
            (case.run_into)(&a, &b, &mut spy, dest).expect_err("undeclared mode must be rejected")
        };
        assert_eq!(
            err.kind(),
            ErrorKind::Unsupported,
            "{} {mode_label}: {err}",
            case.name
        );
        assert_eq!(spy.elementwise_into_calls + spy.copy_into_calls, 0);
        assert_bits_eq_f64(
            &storage,
            &before,
            &format!("{} erased {mode_label} untouched", case.name),
        );
    }

    // 6. Wrong destination dtype (f32 view with guards and i32 owned) rejected before writing.
    {
        let mut spy = SpyEngine::default();
        let mut f32_buf = [7.5_f32; 10];
        let before = f32_buf;
        let err = {
            let view = TensorViewMut::F32(TypedTensorViewMut::from_slice(
                [2, 3],
                [1, 2],
                2,
                &mut f32_buf,
            )?);
            (case.run_into)(&a, &b, &mut spy, Dest::overwrite(view))
                .expect_err("wrong dtype must be rejected")
        };
        assert!(
            matches!(
                err,
                tenferro_tensor::Error::Validation {
                    source: ValidationError::DTypeMismatch {
                        expected: DType::F64,
                        actual: DType::F32,
                    },
                    ..
                }
            ),
            "{} erased wrong dtype f32: {err}",
            case.name
        );
        assert_eq!(spy.elementwise_into_calls + spy.copy_into_calls, 0);
        assert_eq!(f32_buf, before);

        let mut i32_out = Tensor::from_vec_col_major(vec![2, 3], vec![9_i32; 6])?;
        let err = (case.run_into)(&a, &b, &mut spy, Dest::overwrite(&mut i32_out))
            .expect_err("wrong dtype i32 must be rejected");
        assert!(
            matches!(
                err,
                tenferro_tensor::Error::Validation {
                    source: ValidationError::DTypeMismatch {
                        expected: DType::F64,
                        actual: DType::I32,
                    },
                    ..
                }
            ),
            "{} erased wrong dtype i32: {err}",
            case.name
        );
        assert_eq!(spy.elementwise_into_calls + spy.copy_into_calls, 0);
        assert_eq!(i32_out.as_slice::<i32>()?, &[9_i32; 6]);
    }

    // 7. Wrong shape and placement mismatch leave destination and spy engine untouched.
    {
        let mut spy = SpyEngine::default();
        let mut bad_shape = Tensor::from_vec_col_major(vec![3, 2], SENTINEL_F64.to_vec())?;
        let err = (case.run_into)(&a, &b, &mut spy, Dest::overwrite(&mut bad_shape))
            .expect_err("wrong shape must be rejected");
        assert!(
            matches!(
                err,
                tenferro_tensor::Error::Validation {
                    source: ValidationError::ShapeMismatch(_),
                    ..
                }
            ),
            "{} erased wrong shape: {err}",
            case.name
        );
        assert_eq!(spy.elementwise_into_calls + spy.copy_into_calls, 0);
        assert_bits_eq_f64(
            bad_shape.as_slice::<f64>()?,
            &SENTINEL_F64,
            &format!("{} erased wrong shape untouched", case.name),
        );

        let domain = AllocationDomainId::fresh();
        let mut dev_out = Tensor::from_typed(backend_f64_typed(
            vec![2, 3],
            domain,
            AllocationId::from_backend_id(20),
            false,
        ));
        let err = (case.run_into)(&a, &b, &mut spy, Dest::overwrite(&mut dev_out))
            .expect_err("host input with device destination must be rejected");
        assert!(
            matches!(
                err,
                tenferro_tensor::Error::Validation {
                    source: ValidationError::InvalidArgument {
                        argument: "placement",
                        ..
                    },
                    ..
                }
            ),
            "{} erased host/device mismatch: {err}",
            case.name
        );
        assert_eq!(spy.elementwise_into_calls + spy.copy_into_calls, 0);
    }

    Ok(())
}

#[test]
fn unary_neg_into_covers_typed_and_erased_destination_contract() -> TR<()> {
    let typed = all_typed_overwrite_cases()
        .into_iter()
        .find(|c| c.name == "neg_into")
        .expect("neg_into typed case");
    let erased = all_erased_overwrite_cases()
        .into_iter()
        .find(|c| c.name == "neg_into")
        .expect("neg_into erased case");
    assert_typed_overwrite_contract(&typed)?;
    assert_erased_overwrite_contract(&erased)?;
    Ok(())
}

#[test]
fn binary_add_into_covers_typed_and_erased_destination_contract_and_broadcasting() -> TR<()> {
    let typed = all_typed_overwrite_cases()
        .into_iter()
        .find(|c| c.name == "add_into")
        .expect("add_into typed case");
    let erased = all_erased_overwrite_cases()
        .into_iter()
        .find(|c| c.name == "add_into")
        .expect("add_into erased case");
    assert_typed_overwrite_contract(&typed)?;
    assert_erased_overwrite_contract(&erased)?;

    let mut engine = CpuEngine::serial();
    let col = TypedTensor::<f64>::from_vec_col_major(vec![2, 1], vec![10.0, 20.0])?;
    let row = TypedTensor::<f64>::from_vec_col_major(vec![1, 3], vec![1.0, 2.0, 3.0])?;
    let want = col.add(&row, &mut engine)?;
    let want_slice = want.host_data()?;

    // Broadcasted binary add_into into guarded offset, transposed, and signed-stride
    // destinations for both typed and erased writers.
    for layout in GUARDED_2X3_LAYOUTS {
        let reachable = reachable_indices_2x3(layout);
        let mut expected_storage = vec![GUARD_F64; layout.buf_len];
        for (linear, &slot) in reachable.iter().enumerate() {
            expected_storage[slot] = want_slice[linear];
        }

        let mut typed_buf = vec![GUARD_F64; layout.buf_len];
        for &slot in &reachable {
            typed_buf[slot] = f64::NAN;
        }
        {
            let view = TypedTensorViewMut::from_slice(
                [2, 3],
                layout.strides,
                layout.offset,
                &mut typed_buf,
            )?;
            col.add_into(&row, &mut engine, Dest::overwrite(view))?;
        }
        assert_bits_eq_f64(
            &typed_buf,
            &expected_storage,
            &format!("add_into broadcast typed {}", layout.label),
        );

        let erased_col = Tensor::from_typed(col.duplicate()?);
        let erased_row = Tensor::from_typed(row.duplicate()?);
        let mut erased_buf = vec![GUARD_F64; layout.buf_len];
        for &slot in &reachable {
            erased_buf[slot] = f64::NAN;
        }
        {
            let view = TensorViewMut::F64(TypedTensorViewMut::from_slice(
                [2, 3],
                layout.strides,
                layout.offset,
                &mut erased_buf,
            )?);
            erased_col.add_into(&erased_row, &mut engine, Dest::overwrite(view))?;
        }
        assert_bits_eq_f64(
            &erased_buf,
            &expected_storage,
            &format!("add_into broadcast erased {}", layout.label),
        );
    }

    // Incompatible broadcast shapes are rejected before writing or calling the engine.
    let mut spy = SpyEngine::default();
    let bad_rhs = TypedTensor::<f64>::from_vec_col_major(vec![2, 4], vec![1.0; 8])?;
    let mut out = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], SENTINEL_F64.to_vec())?;
    let err = lhs_2x3()?
        .add_into(&bad_rhs, &mut spy, Dest::overwrite(&mut out))
        .expect_err("incompatible broadcast must be rejected");
    assert!(
        matches!(
            err,
            tenferro_tensor::Error::Validation {
                source: ValidationError::ShapeMismatch(_),
                ..
            }
        ),
        "broadcast error: {err}"
    );
    assert_eq!(spy.elementwise_into_calls, 0);
    assert_bits_eq_f64(out.host_data()?, &SENTINEL_F64, "broadcast error untouched");

    // Mixed operand dtypes on the erased surface are rejected without promotion.
    let f64_in = Tensor::from_typed(lhs_2x3()?);
    let f32_in = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f32; 6])?;
    let mut out_erased = Tensor::from_vec_col_major(vec![2, 3], SENTINEL_F64.to_vec())?;
    let err = f64_in
        .add_into(&f32_in, &mut spy, Dest::overwrite(&mut out_erased))
        .expect_err("mixed operand dtypes must be rejected");
    assert!(
        matches!(
            err,
            tenferro_tensor::Error::Validation {
                source: ValidationError::DTypeMismatch {
                    expected: DType::F64,
                    actual: DType::F32,
                },
                ..
            }
        ),
        "mixed operand dtype error: {err}"
    );
    assert_eq!(spy.elementwise_into_calls, 0);
    assert_bits_eq_f64(
        out_erased.as_slice::<f64>()?,
        &SENTINEL_F64,
        "mixed dtype untouched",
    );

    Ok(())
}

#[test]
fn every_same_dtype_core_overwrite_method_passes_shared_typed_and_erased_destination_suite(
) -> TR<()> {
    for case in all_typed_overwrite_cases() {
        assert_typed_overwrite_contract(&case)?;
    }
    for case in all_erased_overwrite_cases() {
        assert_erased_overwrite_contract(&case)?;
    }
    Ok(())
}

#[test]
fn conj_into_complex_covers_compact_offset_transposed_empty_and_signed_stride_destinations(
) -> TR<()> {
    let mut engine = CpuEngine::serial();
    let input = TypedTensor::<Complex64>::from_vec_col_major(
        vec![2, 3],
        vec![
            Complex64::new(1.0, 2.0),
            Complex64::new(-3.0, 0.5),
            Complex64::new(0.0, -4.0),
            Complex64::new(2.5, 0.0),
            Complex64::new(-1.25, -0.75),
            Complex64::new(6.0, 1.5),
        ],
    )?;
    let want = input.conj(&mut engine)?;
    let want_slice = want.host_data()?;
    let erased_input = Tensor::from_typed(input.duplicate()?);

    for layout in GUARDED_2X3_LAYOUTS {
        let reachable = reachable_indices_2x3(layout);
        let mut expected_storage = vec![GUARD_C64; layout.buf_len];
        for (linear, &slot) in reachable.iter().enumerate() {
            expected_storage[slot] = want_slice[linear];
        }

        let mut typed_buf = vec![GUARD_C64; layout.buf_len];
        for &slot in &reachable {
            typed_buf[slot] = Complex64::new(f64::NAN, f64::NAN);
        }
        {
            let view = TypedTensorViewMut::from_slice(
                [2, 3],
                layout.strides,
                layout.offset,
                &mut typed_buf,
            )?;
            input.conj_into(&mut engine, Dest::overwrite(view))?;
        }
        assert_bits_eq_c64(
            &typed_buf,
            &expected_storage,
            &format!("conj_into complex typed {}", layout.label),
        );

        let mut erased_buf = vec![GUARD_C64; layout.buf_len];
        for &slot in &reachable {
            erased_buf[slot] = Complex64::new(f64::NAN, f64::NAN);
        }
        {
            let view = TensorViewMut::C64(TypedTensorViewMut::from_slice(
                [2, 3],
                layout.strides,
                layout.offset,
                &mut erased_buf,
            )?);
            erased_input.conj_into(&mut engine, Dest::overwrite(view))?;
        }
        assert_bits_eq_c64(
            &erased_buf,
            &expected_storage,
            &format!("conj_into complex erased {}", layout.label),
        );
    }

    // Empty complex destination over guarded buffer.
    let empty_c = TypedTensor::<Complex64>::from_vec_col_major(vec![0, 3], vec![])?;
    let mut guard_buf = vec![GUARD_C64; 4];
    {
        let view = TypedTensorViewMut::from_slice([0, 3], [1, 1], 1, &mut guard_buf)?;
        empty_c.conj_into(&mut engine, Dest::overwrite(view))?;
    }
    assert_bits_eq_c64(&guard_buf, &[GUARD_C64; 4], "conj_into empty complex");
    Ok(())
}

#[test]
fn div_into_validates_destination_metadata_before_integer_division_by_zero() -> TR<()> {
    let mut engine = CpuEngine::serial();
    let lhs = Tensor::from_vec_col_major(vec![2], vec![7_i32, 9])?;
    let rhs = Tensor::from_vec_col_major(vec![2], vec![1_i32, 0])?;

    // Wrong shape is rejected at validation before dividing by zero.
    let mut wrong_shape = Tensor::from_vec_col_major(vec![3], vec![41_i32, 42, 43])?;
    let err = lhs
        .div_into(&rhs, &mut engine, Dest::overwrite(&mut wrong_shape))
        .expect_err("shape mismatch precedes integer div-by-zero");
    assert!(
        matches!(
            err,
            tenferro_tensor::Error::Validation {
                source: ValidationError::ShapeMismatch(_),
                ..
            }
        ),
        "{err}"
    );
    assert_eq!(wrong_shape.as_slice::<i32>()?, &[41, 42, 43]);

    // Undeclared mode is rejected before dividing by zero.
    let mut sentinel = Tensor::from_vec_col_major(vec![2], vec![51_i32, 52])?;
    let err = lhs
        .div_into(&rhs, &mut engine, Dest::accumulate(&mut sentinel))
        .expect_err("undeclared mode precedes integer div-by-zero");
    assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
    assert_eq!(sentinel.as_slice::<i32>()?, &[51, 52]);
    Ok(())
}
