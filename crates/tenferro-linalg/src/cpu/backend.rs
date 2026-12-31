use crate::provider::{unsupported_dtype, CompactQrResult, LinalgBackend};
use crate::{
    Eig, Eigh, FullPivLu, FullPivLuTruncated, Lu, LuFactor, LuFactorSolve, Qr,
    RankRevealingQrResult, Svd,
};
#[derive(Clone, Copy, Debug)]
struct TriangularSolveOptions {
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
}
use crate::full_piv_lu::validate_full_piv_lu_truncation;
use crate::options::apply_qr_gauge;
use crate::rank_revealing_qr::validate_rank_revealing_qr_options;
use crate::validation::validate_square_matrix;

use super::linalg;
use tenferro_cpu::same_variant_pair;

use super::linalg::HostView;
use num_complex::{Complex32, Complex64};
use tcontract_exec::Exec;
use tenferro_cpu::BufferPool;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    validate::validate_nonsingular_u, AllocationDomainId, DType, Error, Host, HostAccessError,
    MemoryKind, SharedTensorAllocationDomain, Tensor, TensorRead, TensorScalar, TensorStructural,
    TensorView, TensorViewMut, TensorWrite, TypedTensor,
};

/// A caller operand after the one host narrowing at the `LinalgBackend` boundary.
///
/// Every `*_entered` function below takes this instead of `&Tensor`: the type is the evidence
/// that the operand borrows host storage, so no function under the boundary checks placement
/// again.
type HostOperand<'a> = TensorView<'a, Host>;

/// Narrow a caller operand to host storage, attributing a refusal to `op`.
fn host_operand<'a>(
    op: &'static str,
    input: &'a Tensor,
) -> tenferro_tensor::Result<HostOperand<'a>> {
    TensorRead::from_tensor(input).try_host(op)
}

/// Narrow a value the CPU engine itself produced (a materialized or reshaped copy).
///
/// The engine writes those into host storage, so this narrowing cannot refuse in practice; it is
/// a separate function so a caller operand is never re-narrowed under the boundary by accident.
fn host_engine_output<'a>(
    op: &'static str,
    produced: &'a Tensor,
) -> tenferro_tensor::Result<HostOperand<'a>> {
    TensorRead::from_tensor(produced).try_host(op)
}

/// One typed arm of a [`HostOperand`].
trait HostArm: Sized {
    fn arm<'v, 'a>(view: &'v HostOperand<'a>) -> Option<&'v HostView<'a, Self>>;
}

macro_rules! impl_host_arm {
    ($($scalar:ty => $variant:ident),* $(,)?) => {$(
        impl HostArm for $scalar {
            fn arm<'v, 'a>(view: &'v HostOperand<'a>) -> Option<&'v HostView<'a, Self>> {
                match view {
                    TensorView::$variant(typed) => Some(typed),
                    _ => None,
                }
            }
        }
    )*};
}

impl_host_arm!(
    f32 => F32,
    f64 => F64,
    i32 => I32,
    i64 => I64,
    bool => Bool,
    Complex32 => C32,
    Complex64 => C64,
);

/// `as_typed` on a host operand, so the dtype tables read the same as they did on `&Tensor`.
trait HostOperandExt<'a> {
    fn as_typed<T: HostArm>(&self) -> Option<&HostView<'a, T>>;
}

impl<'a> HostOperandExt<'a> for HostOperand<'a> {
    fn as_typed<T: HostArm>(&self) -> Option<&HostView<'a, T>> {
        T::arm(self)
    }
}

/// Run `operation` on `input` laid out like an owned tensor, materializing it first if needed.
///
/// An operand that already covers its buffer in compact column-major order is passed through;
/// any other layout is gathered once by the CPU engine, as the borrowed-read routes always did.
fn with_owned_layout<R>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    op: &'static str,
    input: HostOperand<'_>,
    operation: impl FnOnce(
        &HostOperand<'_>,
        &mut BufferPool,
        &mut Exec<'_>,
    ) -> tenferro_tensor::Result<R>,
) -> tenferro_tensor::Result<R> {
    if input.is_owned_layout() {
        return operation(&input, buffers, exec);
    }
    tenferro_cpu::with_materialized_tensor_read(
        exec,
        buffers,
        op,
        TensorRead::from_view(input.into_dynamic()),
        |materialized, buffers, exec| {
            operation(&host_engine_output(op, materialized)?, buffers, exec)
        },
    )
}

/// A metadata-only reshape of a compact host operand, keeping it host-marked.
///
/// Used for the vector right-hand side a solve treats as an `[n, 1, batch...]` matrix: the
/// operand already covers its buffer compactly, so no element moves.
fn reshape_host<'a>(
    input: &HostOperand<'a>,
    shape: &[usize],
) -> tenferro_tensor::Result<HostOperand<'a>> {
    Ok(match input {
        TensorView::F32(view) => TensorView::F32(view.reshape_view(shape)?),
        TensorView::F64(view) => TensorView::F64(view.reshape_view(shape)?),
        TensorView::I32(view) => TensorView::I32(view.reshape_view(shape)?),
        TensorView::I64(view) => TensorView::I64(view.reshape_view(shape)?),
        TensorView::Bool(view) => TensorView::Bool(view.reshape_view(shape)?),
        TensorView::C32(view) => TensorView::C32(view.reshape_view(shape)?),
        TensorView::C64(view) => TensorView::C64(view.reshape_view(shape)?),
    })
}

/// The Rust scalar type behind a preset variant name a macro received.
macro_rules! preset_scalar {
    (F32) => {
        f32
    };
    (F64) => {
        f64
    };
    (I32) => {
        i32
    };
    (I64) => {
        i64
    };
    (Bool) => {
        bool
    };
    (C32) => {
        num_complex::Complex32
    };
    (C64) => {
        num_complex::Complex64
    };
}
impl LinalgBackend for CpuEngine {
    fn cholesky(&mut self, input: &Tensor) -> tenferro_tensor::Result<Tensor> {
        let domain = self.shared_allocation_domain().cloned();
        self.with_linalg_pool(move |exec, buffers| {
            if tensor_uses_backend_storage(input)
                && let Some(domain) = domain.as_deref()
            {
                return managed_cholesky(exec, buffers, TensorRead::from_tensor(input), domain);
            }
            let input = &host_operand("cholesky", input)?;
            cholesky_entered(exec, buffers, input)
        })
    }

    fn triangular_solve(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> tenferro_tensor::Result<Tensor> {
        let a = &host_operand("triangular_solve", a)?;
        let b = &host_operand("triangular_solve", b)?;
        let options = TriangularSolveOptions {
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        };
        self.with_linalg_pool(|exec, buffers| {
            triangular_solve_entered(exec, buffers, a, b, options)
        })
    }

    fn triangular_solve_read(
        &mut self,
        a: TensorRead<'_>,
        b: TensorRead<'_>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> tenferro_tensor::Result<Tensor> {
        let a = a.try_host("triangular_solve")?;
        let b = b.try_host("triangular_solve")?;
        ensure_supported_linalg_dtypes("triangular_solve", a.dtype(), b.dtype())?;
        let options = TriangularSolveOptions {
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        };
        self.with_linalg_pool(move |exec, buffers| {
            // Both operands must be faer-eligible for the direct path: `a`
            // reaches faer as a strided `MatRef` and `b` is gathered straight
            // into the destructible right-hand side. If either is ineligible,
            // the scoped materializer below packs only what it must.
            if faer_strided_host_ok(&a) && faer_rhs_host_ok(&b) {
                return triangular_solve_faer_view_entered(exec, buffers, a, b, options);
            }
            with_owned_layout(exec, buffers, "triangular_solve", a, |a, buffers, exec| {
                with_owned_layout(exec, buffers, "triangular_solve", b, |b, buffers, exec| {
                    triangular_solve_entered(exec, buffers, a, b, options)
                })
            })
        })
    }

    fn lu(&mut self, input: &Tensor) -> tenferro_tensor::Result<Lu<Tensor, Tensor>> {
        let input = &host_operand("lu", input)?;
        self.with_linalg_pool(|exec, buffers| lu_entered(exec, buffers, input))
    }

    fn lu_factor(&mut self, input: &Tensor) -> tenferro_tensor::Result<LuFactor<Tensor>> {
        let input = &host_operand("lu_factor", input)?;
        {
            {
                {
                    self.with_linalg_pool(|exec, buffers| match input.dtype() {
                        #[cfg(feature = "dtype-f32")]
                        DType::F32 => {
                            let t = input
                                .as_typed::<f32>()
                                .ok_or_else(|| unsupported_dtype("lu_factor", input.dtype()))?;
                            linalg::faer_linalg::lu_factor(exec, buffers, t).map(
                                |(lu, pivots, parity)| LuFactor {
                                    packed_lu: Tensor::from_typed::<f32>(lu),
                                    pivots: Tensor::from_typed::<i32>(pivots),
                                    parity: Tensor::from_typed::<f32>(parity),
                                },
                            )
                        }
                        #[cfg(feature = "dtype-f64")]
                        DType::F64 => {
                            let t = input
                                .as_typed::<f64>()
                                .ok_or_else(|| unsupported_dtype("lu_factor", input.dtype()))?;
                            linalg::faer_linalg::lu_factor(exec, buffers, t).map(
                                |(lu, pivots, parity)| LuFactor {
                                    packed_lu: Tensor::from_typed::<f64>(lu),
                                    pivots: Tensor::from_typed::<i32>(pivots),
                                    parity: Tensor::from_typed::<f64>(parity),
                                },
                            )
                        }
                        #[cfg(feature = "dtype-c32")]
                        DType::C32 => {
                            let t = input
                                .as_typed::<Complex32>()
                                .ok_or_else(|| unsupported_dtype("lu_factor", input.dtype()))?;
                            linalg::faer_linalg::lu_factor(exec, buffers, t).map(
                                |(lu, pivots, parity)| LuFactor {
                                    packed_lu: Tensor::from_typed::<Complex32>(lu),
                                    pivots: Tensor::from_typed::<i32>(pivots),
                                    parity: Tensor::from_typed::<Complex32>(parity),
                                },
                            )
                        }
                        #[cfg(feature = "dtype-c64")]
                        DType::C64 => {
                            let t = input
                                .as_typed::<Complex64>()
                                .ok_or_else(|| unsupported_dtype("lu_factor", input.dtype()))?;
                            linalg::faer_linalg::lu_factor(exec, buffers, t).map(
                                |(lu, pivots, parity)| LuFactor {
                                    packed_lu: Tensor::from_typed::<Complex64>(lu),
                                    pivots: Tensor::from_typed::<i32>(pivots),
                                    parity: Tensor::from_typed::<Complex64>(parity),
                                },
                            )
                        }
                        _ => Err(unsupported_dtype("lu_factor", input.dtype())),
                    })
                }
            }
        }
    }

    fn full_piv_lu(
        &mut self,
        input: &Tensor,
    ) -> tenferro_tensor::Result<FullPivLu<Tensor, Tensor>> {
        let input = &host_operand("full_piv_lu", input)?;
        self.with_linalg_pool(|exec, buffers| full_piv_lu_entered(exec, buffers, input))
    }

    fn full_piv_lu_solve(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        transpose_a: bool,
    ) -> tenferro_tensor::Result<Tensor> {
        let a = &host_operand("full_piv_lu_solve", a)?;
        let b = &host_operand("full_piv_lu_solve", b)?;
        ensure_supported_linalg_pair("full_piv_lu_solve", a, b)?;
        validate_square_matrix("full_piv_lu_solve", a.shape())?;
        linalg::faer_linalg::solve_shapes(
            "full_piv_lu_solve",
            a.shape(),
            &packed_lu::rhs_matrix_shape(a.shape(), b.shape()),
            true,
        )?;
        if has_zero_dim(a.shape()) || has_zero_dim(b.shape()) {
            return self.with_linalg_pool(|_, _| Tensor::zeros(b.dtype(), b.shape()));
        }

        // A vector right-hand side is solved as a one-column matrix: a metadata reshape of the
        // compact host operand, restored on the result below.
        let (rhs, restore_shape) = match batched_vector_rhs_shape(a, b) {
            Some(matrix_rhs_shape) => (
                reshape_host(b, &matrix_rhs_shape)?,
                Some(b.shape().to_vec()),
            ),
            None => (b.clone(), None),
        };

        // The same complete-pivoting kernel as `full_piv_lu` in both CPU builds.
        let result = self.with_linalg_pool(|exec, buffers| {
            same_variant_pair!(
                a,
                &rhs,
                |a, b| { linalg::faer_linalg::full_piv_lu_solve(exec, buffers, a, b, transpose_a) },
                unsupported_pair("full_piv_lu_solve", a, &rhs)
            )
        })?;

        if let Some(shape) = restore_shape {
            self.reshape_read(TensorRead::from_tensor(&result), &shape)
        } else {
            Ok(result)
        }
    }

    fn svd(&mut self, input: &Tensor) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        let input = &host_operand("svd", input)?;
        self.with_linalg_pool(|exec, buffers| svd_entered(exec, buffers, input))
    }

    fn svd_full(&mut self, input: &Tensor) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        let input = &host_operand("svd_full", input)?;
        self.with_linalg_pool(|exec, buffers| svd_full_entered(exec, buffers, input))
    }

    fn svd_full_read(
        &mut self,
        input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        let input = input.try_host("svd_full")?;
        ensure_supported_linalg_dtype("svd_full", input.dtype())?;
        self.with_linalg_pool(move |exec, buffers| {
            if faer_strided_host_ok(&input) {
                return svd_full_faer_view_entered(exec, buffers, input);
            }
            with_owned_layout(exec, buffers, "svd_full", input, |input, buffers, exec| {
                svd_full_entered(exec, buffers, input)
            })
        })
    }

    fn svd_values(&mut self, input: &Tensor) -> tenferro_tensor::Result<Tensor> {
        let input = &host_operand("svd_values", input)?;
        self.with_linalg_pool(|exec, buffers| svd_values_entered(exec, buffers, input))
    }

    fn svd_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        let input = input.try_host("svd")?;
        ensure_supported_linalg_dtype("svd", input.dtype())?;
        self.with_linalg_pool(move |exec, buffers| {
            if faer_strided_host_ok(&input) {
                return svd_faer_view_entered(exec, buffers, input);
            }
            with_owned_layout(exec, buffers, "svd", input, |input, buffers, exec| {
                svd_entered(exec, buffers, input)
            })
        })
    }

    fn svd_values_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        let input = input.try_host("svd_values")?;
        ensure_supported_linalg_dtype("svd_values", input.dtype())?;
        self.with_linalg_pool(move |exec, buffers| {
            if faer_strided_host_ok(&input) {
                return svd_values_faer_view_entered(exec, buffers, input);
            }
            with_owned_layout(
                exec,
                buffers,
                "svd_values",
                input,
                |input, buffers, exec| svd_values_entered(exec, buffers, input),
            )
        })
    }

    fn qr(&mut self, input: &Tensor) -> tenferro_tensor::Result<Qr<Tensor>> {
        let input = &host_operand("qr", input)?;
        self.with_linalg_pool(|exec, buffers| qr_entered(exec, buffers, input, false))
    }

    fn qr_with_options(
        &mut self,
        input: &Tensor,
        options: crate::QrOptions,
    ) -> tenferro_tensor::Result<Qr<Tensor>> {
        let positive = options.gauge == crate::QrGauge::PositiveDiagonal;
        let input = &host_operand("qr", input)?;
        self.with_linalg_pool(|exec, buffers| qr_entered(exec, buffers, input, positive))
    }

    fn qr_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Qr<Tensor>> {
        let input = input.try_host("qr")?;
        ensure_supported_linalg_dtype("qr", input.dtype())?;
        self.with_linalg_pool(move |exec, buffers| {
            if faer_strided_host_ok(&input) {
                return qr_faer_view_entered(exec, buffers, input, false);
            }
            with_owned_layout(exec, buffers, "qr", input, |input, buffers, exec| {
                qr_entered(exec, buffers, input, false)
            })
        })
    }

    fn qr_with_options_read(
        &mut self,
        input: TensorRead<'_>,
        options: crate::QrOptions,
    ) -> tenferro_tensor::Result<Qr<Tensor>> {
        let positive = options.gauge == crate::QrGauge::PositiveDiagonal;
        let input = input.try_host("qr")?;
        ensure_supported_linalg_dtype("qr", input.dtype())?;
        self.with_linalg_pool(move |exec, buffers| {
            if faer_strided_host_ok(&input) {
                return qr_faer_view_entered(exec, buffers, input, positive);
            }
            with_owned_layout(exec, buffers, "qr", input, |input, buffers, exec| {
                qr_entered(exec, buffers, input, positive)
            })
        })
    }

    fn rank_revealing_qr(
        &mut self,
        input: &Tensor,
        options: crate::RankRevealingQrOptions,
    ) -> tenferro_tensor::Result<RankRevealingQrResult<Tensor, Tensor>> {
        validate_rank_revealing_qr_options("rank_revealing_qr", options)?;
        let input = &host_operand("rank_revealing_qr", input)?;
        ensure_supported_linalg_dtype("rank_revealing_qr", input.dtype())?;
        self.with_linalg_pool(|exec, buffers| {
            rank_revealing_qr_entered(exec, buffers, input, options)
        })
    }

    fn rank_revealing_qr_read(
        &mut self,
        input: TensorRead<'_>,
        options: crate::RankRevealingQrOptions,
    ) -> tenferro_tensor::Result<RankRevealingQrResult<Tensor, Tensor>> {
        validate_rank_revealing_qr_options("rank_revealing_qr", options)?;
        let input = input.try_host("rank_revealing_qr")?;
        ensure_supported_linalg_dtype("rank_revealing_qr", input.dtype())?;
        self.with_linalg_pool(move |exec, buffers| {
            if faer_strided_host_ok(&input) {
                return rank_revealing_qr_faer_view_entered(exec, buffers, input, options);
            }
            with_owned_layout(
                exec,
                buffers,
                "rank_revealing_qr",
                input,
                |input, buffers, exec| rank_revealing_qr_entered(exec, buffers, input, options),
            )
        })
    }

    fn householder_qr(&mut self, input: &Tensor) -> tenferro_tensor::Result<CompactQrResult> {
        let input = &host_operand("householder_qr", input)?;
        self.with_linalg_pool(|exec, buffers| householder_qr_entered(exec, buffers, input))
    }

    fn householder_qr_read(
        &mut self,
        input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<CompactQrResult> {
        let input = input.try_host("householder_qr")?;
        self.with_linalg_pool(move |exec, buffers| {
            // A compact operand is copied once, into the packed state; only a non-compact
            // operand is gathered first.
            with_owned_layout(
                exec,
                buffers,
                "householder_qr",
                input,
                |input, buffers, exec| householder_qr_entered(exec, buffers, input),
            )
        })
    }

    fn householder_qr_from_factors(
        &mut self,
        q: &Tensor,
        r: &Tensor,
    ) -> tenferro_tensor::Result<CompactQrResult> {
        let q = &host_operand("householder_qr_from_factors", q)?;
        let r = &host_operand("householder_qr_from_factors", r)?;
        self.with_linalg_pool(|exec, buffers| {
            householder_qr_from_factors_entered(exec, buffers, q, r)
        })
    }

    fn householder_qr_append(
        &mut self,
        packed: &Tensor,
        coeff: &Tensor,
        block: &Tensor,
    ) -> tenferro_tensor::Result<CompactQrResult> {
        let packed = &host_operand("householder_qr_append", packed)?;
        let coeff = &host_operand("householder_qr_append", coeff)?;
        let block = &host_operand("householder_qr_append", block)?;
        self.with_linalg_pool(|exec, buffers| {
            householder_qr_append_entered(exec, buffers, packed, coeff, block)
        })
    }

    fn householder_qr_r(
        &mut self,
        packed: &Tensor,
        coeff: &Tensor,
        options: crate::QrOptions,
    ) -> tenferro_tensor::Result<Tensor> {
        let packed = &host_operand("householder_qr_r", packed)?;
        let coeff = &host_operand("householder_qr_r", coeff)?;
        self.with_linalg_pool(|exec, buffers| {
            householder_qr_r_entered(exec, buffers, packed, coeff, options)
        })
    }

    fn householder_qr_q_columns(
        &mut self,
        packed: &Tensor,
        coeff: &Tensor,
        columns: std::ops::Range<usize>,
        options: crate::QrOptions,
    ) -> tenferro_tensor::Result<Tensor> {
        let packed = &host_operand("householder_qr_q_columns", packed)?;
        let coeff = &host_operand("householder_qr_q_columns", coeff)?;
        self.with_linalg_pool(|exec, buffers| {
            householder_qr_q_columns_entered(exec, buffers, packed, coeff, columns, options)
        })
    }

    fn householder_qr_apply_q_left(
        &mut self,
        packed: &Tensor,
        coeff: &Tensor,
        block: &Tensor,
        options: crate::QrOptions,
    ) -> tenferro_tensor::Result<Tensor> {
        let packed = &host_operand("householder_qr_apply_q_left", packed)?;
        let coeff = &host_operand("householder_qr_apply_q_left", coeff)?;
        let block = &host_operand("householder_qr_apply_q_left", block)?;
        self.with_linalg_pool(|exec, buffers| {
            householder_qr_apply_q_left_entered(exec, buffers, packed, coeff, block, options)
        })
    }

    fn eigh(&mut self, input: &Tensor) -> tenferro_tensor::Result<Eigh<Tensor, Tensor>> {
        let input = &host_operand("eigh", input)?;
        self.with_linalg_pool(|exec, buffers| eigh_entered(exec, buffers, input))
    }

    fn eigh_read(
        &mut self,
        input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Eigh<Tensor, Tensor>> {
        let input = input.try_host("eigh")?;
        ensure_supported_linalg_dtype("eigh", input.dtype())?;
        self.with_linalg_pool(move |exec, buffers| {
            if faer_strided_host_ok(&input) {
                return eigh_faer_view_entered(exec, buffers, input);
            }
            with_owned_layout(exec, buffers, "eigh", input, |input, buffers, exec| {
                eigh_entered(exec, buffers, input)
            })
        })
    }

    fn eigh_values_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        let input = input.try_host("eigh_values")?;
        ensure_supported_linalg_dtype("eigh_values", input.dtype())?;
        self.with_linalg_pool(move |exec, buffers| {
            if faer_strided_host_ok(&input) {
                return eigh_values_faer_view_entered(exec, buffers, input);
            }
            with_owned_layout(
                exec,
                buffers,
                "eigh_values",
                input,
                |input, buffers, exec| eigh_values_entered(exec, buffers, input),
            )
        })
    }

    fn cholesky_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        let domain = self.shared_allocation_domain().cloned();
        self.with_linalg_pool(move |exec, buffers| {
            if let Some(domain) = domain.as_deref()
                && input.backend_family().is_some()
            {
                return managed_cholesky(exec, buffers, input, domain);
            }
            let input = input.try_host("cholesky")?;
            ensure_supported_linalg_dtype("cholesky", input.dtype())?;
            if faer_strided_host_ok(&input) {
                return cholesky_faer_view_entered(exec, buffers, input);
            }
            with_owned_layout(exec, buffers, "cholesky", input, |input, buffers, exec| {
                cholesky_entered(exec, buffers, input)
            })
        })
    }

    fn lu_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Lu<Tensor, Tensor>> {
        let input = input.try_host("lu")?;
        ensure_supported_linalg_dtype("lu", input.dtype())?;
        self.with_linalg_pool(move |exec, buffers| {
            if faer_strided_host_ok(&input) {
                return lu_faer_view_entered(exec, buffers, input);
            }
            with_owned_layout(exec, buffers, "lu", input, |input, buffers, exec| {
                lu_entered(exec, buffers, input)
            })
        })
    }

    fn full_piv_lu_read(
        &mut self,
        input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<FullPivLu<Tensor, Tensor>> {
        let input = input.try_host("full_piv_lu")?;
        ensure_supported_linalg_dtype("full_piv_lu", input.dtype())?;
        self.with_linalg_pool(move |exec, buffers| {
            if faer_strided_host_ok(&input) {
                return full_piv_lu_faer_view_entered(exec, buffers, input);
            }
            with_owned_layout(
                exec,
                buffers,
                "full_piv_lu",
                input,
                |input, buffers, exec| full_piv_lu_entered(exec, buffers, input),
            )
        })
    }

    fn full_piv_lu_truncated_read(
        &mut self,
        input: TensorRead<'_>,
        truncation: crate::FullPivLuTruncation,
    ) -> tenferro_tensor::Result<FullPivLuTruncated<Tensor, Tensor, Tensor>> {
        validate_full_piv_lu_truncation("full_piv_lu_truncated", truncation)?;
        let input = input.try_host("full_piv_lu_truncated")?;
        ensure_supported_linalg_dtype("full_piv_lu_truncated", input.dtype())?;
        self.with_linalg_pool(move |exec, buffers| {
            // The same complete-pivoting kernel as `full_piv_lu` in both CPU builds (tlinalg, faer):
            // LAPACK has no rank-revealing complete-pivot LU.
            if faer_strided_host_ok(&input) {
                return full_piv_lu_truncated_entered(exec, buffers, &input, truncation);
            }
            with_owned_layout(
                exec,
                buffers,
                "full_piv_lu_truncated",
                input,
                |input, buffers, exec| {
                    full_piv_lu_truncated_entered(exec, buffers, input, truncation)
                },
            )
        })
    }

    fn eig_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Eig<Tensor>> {
        let input = input.try_host("eig")?;
        ensure_supported_linalg_dtype("eig", input.dtype())?;
        self.with_linalg_pool(move |exec, buffers| {
            if faer_strided_host_ok(&input) {
                return linalg::faer_linalg::eig(exec, buffers, &input);
            }
            with_owned_layout(exec, buffers, "eig", input, |input, buffers, exec| {
                eig_entered(exec, buffers, input)
            })
        })
    }

    fn eig_values_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        let input = input.try_host("eig_values")?;
        ensure_supported_linalg_dtype("eig_values", input.dtype())?;
        self.with_linalg_pool(move |exec, buffers| {
            if faer_strided_host_ok(&input) {
                return linalg::faer_linalg::eig_values(exec, buffers, &input);
            }
            with_owned_layout(
                exec,
                buffers,
                "eig_values",
                input,
                |input, buffers, exec| eig_values_entered(exec, buffers, input),
            )
        })
    }

    fn eigh_values(&mut self, input: &Tensor) -> tenferro_tensor::Result<Tensor> {
        let input = &host_operand("eigh_values", input)?;
        self.with_linalg_pool(|exec, buffers| eigh_values_entered(exec, buffers, input))
    }

    fn eig(&mut self, input: &Tensor) -> tenferro_tensor::Result<Eig<Tensor>> {
        let input = &host_operand("eig", input)?;
        ensure_supported_linalg_dtype("eig", input.dtype())?;
        self.with_linalg_pool(|exec, buffers| eig_entered(exec, buffers, input))
    }

    fn eig_values(&mut self, input: &Tensor) -> tenferro_tensor::Result<Tensor> {
        let input = &host_operand("eig_values", input)?;
        ensure_supported_linalg_dtype("eig_values", input.dtype())?;
        self.with_linalg_pool(|exec, buffers| eig_values_entered(exec, buffers, input))
    }

    fn lu_solve_prepared(
        &mut self,
        a: &Tensor,
        packed_lu: &Tensor,
        pivots: &Tensor,
        b: &Tensor,
        transpose_a: bool,
        conjugate_a: bool,
    ) -> tenferro_tensor::Result<Tensor> {
        const OP: &str = "lu_solve_prepared";

        let a = &host_operand(OP, a)?;
        let packed_lu_tensor = packed_lu;
        let packed_lu = &host_operand(OP, packed_lu)?;
        let pivots = &host_operand(OP, pivots)?;
        let b = &host_operand(OP, b)?;
        ensure_supported_linalg_pair(OP, a, b)?;
        ensure_supported_linalg_pair(OP, a, packed_lu)?;
        if !matches!(pivots.dtype(), DType::I32) {
            return Err(Error::dtype_mismatch(OP, DType::I32, pivots.dtype()));
        }
        validate_lu_solve_prepared_shapes(
            packed_lu.shape(),
            pivots.shape(),
            &packed_lu::rhs_matrix_shape(a.shape(), b.shape()),
        )?;
        validate_nonsingular_u(packed_lu_tensor)?;
        if has_zero_dim(a.shape()) || has_zero_dim(b.shape()) {
            return self.with_linalg_pool(|_, _| Tensor::zeros(b.dtype(), b.shape()));
        }
        // One pooled RHS copy becomes the output; the provider kernel applies
        // the stored pivots and both triangular solves per matrix in place.
        self.with_linalg_pool(|exec, buffers| {
            packed_lu::lu_solve_prepared_entered(
                exec,
                buffers,
                a,
                packed_lu,
                pivots,
                b,
                transpose_a,
                conjugate_a,
            )
        })
    }

    fn lu_factor_solve(
        &mut self,
        a: &Tensor,
        b: &Tensor,
    ) -> tenferro_tensor::Result<LuFactorSolve<Tensor>> {
        const OP: &str = "lu_factor_solve";

        let a = &host_operand(OP, a)?;
        let b = &host_operand(OP, b)?;
        ensure_supported_linalg_pair(OP, a, b)?;
        self.with_linalg_pool(|exec, buffers| {
            packed_lu::lu_factor_solve_entered(exec, buffers, a, b)
        })
    }

    fn solve(&mut self, a: &Tensor, b: &Tensor) -> tenferro_tensor::Result<Tensor> {
        let a = &host_operand("solve", a)?;
        let b = &host_operand("solve", b)?;
        ensure_supported_linalg_pair("solve", a, b)?;
        self.with_linalg_pool(|exec, buffers| solve_entered(exec, buffers, a, b))
    }

    fn solve_read(
        &mut self,
        a: TensorRead<'_>,
        b: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let a = a.try_host("solve")?;
        let b = b.try_host("solve")?;
        ensure_supported_linalg_dtypes("solve", a.dtype(), b.dtype())?;
        let direct = !has_zero_dim(a.shape())
            && !has_zero_dim(b.shape())
            && solve_shape_direct_eligible(a.shape(), b.shape());
        self.with_linalg_pool(move |exec, buffers| {
            if direct {
                solve_from_views_entered(exec, buffers, a, b)
            } else {
                with_owned_layout(exec, buffers, "solve", a, |a, buffers, exec| {
                    with_owned_layout(exec, buffers, "solve", b, |b, buffers, exec| {
                        solve_entered(exec, buffers, a, b)
                    })
                })
            }
        })
    }

    fn cholesky_read_into(
        &mut self,
        input: TensorRead<'_>,
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        read_into::cholesky(self, input, out)
    }

    fn eigh_read_into(
        &mut self,
        input: TensorRead<'_>,
        options: crate::EighOptions,
        out: Eigh<TensorWrite<'_>, TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        read_into::eigh(self, input, options, out)
    }

    fn eigh_values_read_into(
        &mut self,
        input: TensorRead<'_>,
        driver: crate::EighDriver,
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        read_into::eigh_values(self, input, driver, out)
    }

    fn svd_read_into(
        &mut self,
        input: TensorRead<'_>,
        options: crate::SvdOptions,
        out: Svd<TensorWrite<'_>, TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        read_into::svd(self, input, options, out)
    }

    fn svd_values_read_into(
        &mut self,
        input: TensorRead<'_>,
        driver: crate::SvdDriver,
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        read_into::svd_values(self, input, driver, out)
    }

    fn qr_read_into(
        &mut self,
        input: TensorRead<'_>,
        options: crate::QrOptions,
        out: Qr<TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        read_into::qr(self, input, options, out)
    }

    fn triangular_solve_read_into(
        &mut self,
        a: TensorRead<'_>,
        b: TensorRead<'_>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        read_into::triangular_solve(
            self,
            a,
            b,
            linalg::faer_linalg::TriangularFlags {
                left_side,
                lower,
                transpose_a,
                unit_diagonal,
            },
            out,
        )
    }

    fn lu_read_into(
        &mut self,
        input: TensorRead<'_>,
        out: Lu<TensorWrite<'_>, TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        read_into::lu(self, input, out)
    }

    fn full_piv_lu_read_into(
        &mut self,
        input: TensorRead<'_>,
        out: FullPivLu<TensorWrite<'_>, TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        read_into::full_piv_lu(self, input, out)
    }

    fn full_piv_lu_truncated_read_into(
        &mut self,
        input: TensorRead<'_>,
        truncation: crate::FullPivLuTruncation,
        out: FullPivLuTruncated<TensorWrite<'_>, TensorWrite<'_>, TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        read_into::full_piv_lu_truncated(self, input, truncation, out)
    }

    fn rank_revealing_qr_read_into(
        &mut self,
        input: TensorRead<'_>,
        options: crate::RankRevealingQrOptions,
        out: RankRevealingQrResult<TensorWrite<'_>, TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        read_into::rank_revealing_qr(self, input, options, out)
    }

    fn full_piv_lu_solve_read_into(
        &mut self,
        a: TensorRead<'_>,
        b: TensorRead<'_>,
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        read_into::full_piv_lu_solve(self, a, b, out)
    }

    fn solve_read_into(
        &mut self,
        a: TensorRead<'_>,
        b: TensorRead<'_>,
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        crate::provider::validate_solve_read_into("solve_read_into", &a, &b, &out)?;
        let a = a.try_host("solve_read_into")?;
        let b = b.try_host("solve_read_into")?;
        let out = out.try_mut_host("solve_read_into")?;
        ensure_supported_linalg_dtypes("solve_read_into", a.dtype(), b.dtype())?;

        if has_zero_dim(a.shape())
            || has_zero_dim(b.shape())
            || !solve_read_into_direct_eligible(&a, &b, &out)
        {
            // The default composes the public `solve_read`, which is a boundary of its own.
            return crate::provider::solve_read_into_default(
                self,
                TensorRead::from_view(a.into_dynamic()),
                TensorRead::from_view(b.into_dynamic()),
                TensorWrite::from_view(out.into_dynamic()),
            );
        }

        self.with_linalg_pool(move |exec, buffers| {
            solve_read_into_entered(exec, buffers, a, b, out)
        })
    }
}

fn solve_read_into_direct_eligible(
    a: &HostOperand<'_>,
    b: &HostOperand<'_>,
    out: &TensorViewMut<'_, Host>,
) -> bool {
    if !solve_shape_direct_eligible(a.shape(), b.shape()) || out.shape() != b.shape() {
        return false;
    }
    let strides = out.strides();
    match out.shape() {
        [_] => strides == [1],
        [rows, cols] => {
            strides.first().copied() == Some(1)
                && strides.get(1).copied().is_some_and(|stride| {
                    stride >= isize::try_from(*rows).unwrap_or(isize::MAX)
                        && (*cols <= 1 || stride > 0)
                })
        }
        _ => false,
    }
}

fn solve_shape_direct_eligible(a_shape: &[usize], b_shape: &[usize]) -> bool {
    a_shape.len() == 2 && matches!(b_shape.len(), 1 | 2)
}

fn tensor_uses_backend_storage(input: &Tensor) -> bool {
    input.is_backend_buffer()
}

fn managed_cholesky(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    domain: &dyn SharedTensorAllocationDomain,
) -> tenferro_tensor::Result<Tensor> {
    let dtype = input.dtype();
    ensure_supported_linalg_dtype("cholesky", dtype)?;
    match linalg_view("cholesky", input)? {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => managed_cholesky_typed(exec, buffers, &view, domain),
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => managed_cholesky_typed(exec, buffers, &view, domain),
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => managed_cholesky_typed(exec, buffers, &view, domain),
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => managed_cholesky_typed(exec, buffers, &view, domain),
        _ => Err(unsupported_dtype("cholesky", dtype)),
    }
}

trait ManagedCholeskyScalar: Copy + Send + Sync + TensorScalar + 'static {
    const DTYPE: DType;

    /// The factor as a pooled tensor: the staging copy into the managed domain borrows it, and its
    /// storage returns to the session pool when the copy is done.
    fn factor(
        exec: &mut Exec<'_>,
        buffers: &mut BufferPool,
        data: &[Self],
        n: usize,
    ) -> tenferro_tensor::Result<TypedTensor<Self>>;

    fn take_output(output: Tensor) -> tenferro_tensor::Result<TypedTensor<Self>>;
    fn wrap(output: TypedTensor<Self>) -> Tensor;
}

macro_rules! impl_managed_cholesky_scalar {
    ($scalar:ty, $dtype:ident, $variant:ident) => {
        impl ManagedCholeskyScalar for $scalar {
            const DTYPE: DType = DType::$dtype;

            fn factor(
                exec: &mut Exec<'_>,
                buffers: &mut BufferPool,
                data: &[Self],
                n: usize,
            ) -> tenferro_tensor::Result<TypedTensor<Self>> {
                {
                    {
                        {
                            linalg::faer_linalg::cholesky_compact_data(exec, buffers, data, n)
                        }
                    }
                }
            }

            fn take_output(output: Tensor) -> tenferro_tensor::Result<TypedTensor<Self>> {
                let Ok(output) = output.into_typed::<preset_scalar!($variant)>() else {
                    return Err(tenferro_tensor::Error::runtime_state(
                        "cholesky",
                        concat!(
                            "shared allocation owner returned a non-",
                            stringify!($variant),
                            " output"
                        ),
                    ));
                };
                Ok(output)
            }

            fn wrap(output: TypedTensor<Self>) -> Tensor {
                Tensor::from_typed::<preset_scalar!($variant)>(output)
            }
        }
    };
}

#[cfg(feature = "dtype-f32")]
impl_managed_cholesky_scalar!(f32, F32, F32);
#[cfg(feature = "dtype-f64")]
impl_managed_cholesky_scalar!(f64, F64, F64);
#[cfg(feature = "dtype-c32")]
impl_managed_cholesky_scalar!(Complex32, C32, C32);
#[cfg(feature = "dtype-c64")]
impl_managed_cholesky_scalar!(Complex64, C64, C64);

fn managed_cholesky_typed<T>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &tenferro_tensor::TypedTensorView<'_, T>,
    domain: &dyn SharedTensorAllocationDomain,
) -> tenferro_tensor::Result<Tensor>
where
    T: ManagedCholeskyScalar,
{
    let n = validate_managed_cholesky_input(input, domain.id())?;
    // The factor keeps its pool recycler: the copy below is its only use, and the staging storage
    // returns to the session pool immediately afterwards.
    let values = if n == 0 {
        None
    } else {
        Some(input.with_host_read(|read| T::factor(exec, buffers, read, n))??)
    };
    let mut typed = T::take_output(domain.allocate(T::DTYPE, &[n, n])?)?;
    let staged: &[T] = match &values {
        Some(values) => values.host_data()?,
        None => &[],
    };
    write_managed_cholesky_output(&mut typed, domain.id(), staged)?;
    Ok(T::wrap(typed))
}

fn validate_managed_cholesky_input<T: Copy + Send + Sync + TensorScalar + 'static>(
    input: &tenferro_tensor::TypedTensorView<'_, T>,
    expected_domain: AllocationDomainId,
) -> tenferro_tensor::Result<usize> {
    if input.rank() != 2 {
        return Err(tenferro_tensor::Error::rank_mismatch(
            "cholesky",
            2,
            input.rank(),
        ));
    }
    let rows = input.shape()[0];
    let cols = input.shape()[1];
    if rows != cols {
        return Err(tenferro_tensor::Error::shape_mismatch(
            "cholesky",
            vec![rows],
            vec![cols],
        ));
    }
    if !input.is_col_major_contiguous()? {
        return Err(tenferro_tensor::Error::invalid_argument(
            "cholesky",
            "input layout",
            "managed rank-2 Cholesky requires a compact column-major descriptor",
        ));
    }
    rows.checked_mul(cols).ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument(
            "cholesky",
            "input shape",
            "matrix element count overflows usize",
        )
    })?;
    if input.placement().memory_kind != MemoryKind::Managed {
        return Err(tenferro_tensor::Error::host_access(
            "cholesky",
            HostAccessError::Unsupported {
                backend: if matches!(
                    input.placement().memory_kind,
                    MemoryKind::PinnedHost | MemoryKind::UnpinnedHost
                ) {
                    "host"
                } else {
                    "backend"
                },
            },
        ));
    }
    match input.allocation_domain() {
        Some(actual) if actual == expected_domain => {}
        Some(actual) => {
            return Err(tenferro_tensor::Error::host_access(
                "cholesky",
                HostAccessError::ForeignDomain {
                    expected: expected_domain,
                    actual,
                },
            ));
        }
        None => {
            return Err(tenferro_tensor::Error::host_access(
                "cholesky",
                HostAccessError::Unsupported { backend: "backend" },
            ));
        }
    }
    Ok(rows)
}

fn write_managed_cholesky_output<T: TensorScalar + Copy + Send + Sync + 'static>(
    output: &mut TypedTensor<T>,
    expected_domain: AllocationDomainId,
    values: &[T],
) -> tenferro_tensor::Result<()> {
    if output.allocation_domain() != Some(expected_domain)
        || output.placement().memory_kind != MemoryKind::Managed
    {
        return Err(tenferro_tensor::Error::runtime_state(
            "cholesky",
            "shared allocation owner returned an output outside its managed domain",
        ));
    }
    if let Some(buffer) = output.backend_buffer_mut() {
        let mut write = buffer
            .map_write()
            .map_err(|source| tenferro_tensor::Error::host_access("cholesky", source))?;
        return write
            .copy_from_slice(values)
            .map_err(|source| tenferro_tensor::Error::host_access("cholesky", source));
    }
    output.with_host_write(|write| {
        if write.len() != values.len() {
            return Err(tenferro_tensor::Error::runtime_state(
                "cholesky",
                "shared allocation owner returned an output with the wrong length",
            ));
        }
        write.copy_from_slice(values);
        Ok(())
    })?
}

/// The typed operands behind a same-dtype pair, or this entry point's refusal.
fn q_columns_operands<'v, 'a, T: HostArm>(
    packed: &'v HostOperand<'a>,
    coeff: &'v HostOperand<'a>,
) -> Result<TypedOperandPair<'v, 'a, T>, tenferro_tensor::Error> {
    let p = packed.as_typed::<T>().ok_or_else(|| {
        Error::dtype_mismatch("householder_qr_q_columns", packed.dtype(), coeff.dtype())
    })?;
    let c = coeff.as_typed::<T>().ok_or_else(|| {
        Error::dtype_mismatch("householder_qr_q_columns", packed.dtype(), coeff.dtype())
    })?;
    Ok((p, c))
}

/// A pair of borrowed typed operands that share one scalar.
type TypedOperandPair<'v, 'a, T> = (&'v HostView<'a, T>, &'v HostView<'a, T>);

/// The typed operands behind a same-dtype pair, or the refusal this entry point reports.
///
/// The result type is spelled out because this module's imports resolve `TypedTensor` to its
/// two-parameter form and `Result` to the standard one at file scope.
fn qr_import_operands<'v, 'a, T: HostArm>(
    q: &'v HostOperand<'a>,
    r: &'v HostOperand<'a>,
) -> Result<TypedOperandPair<'v, 'a, T>, tenferro_tensor::Error> {
    let q_t = q
        .as_typed::<T>()
        .ok_or_else(|| unsupported_dtype("householder_qr_from_factors", q.dtype()))?;
    let r_t = r
        .as_typed::<T>()
        .ok_or_else(|| unsupported_dtype("householder_qr_from_factors", r.dtype()))?;
    Ok((q_t, r_t))
}

/// A triple of borrowed typed operands that share one scalar.
type TypedOperandTriple<'v, 'a, T> = (
    &'v HostView<'a, T>,
    &'v HostView<'a, T>,
    &'v HostView<'a, T>,
);

/// The typed operands behind a same-dtype triple, or the refusal this entry point reports.
fn append_operands<'v, 'a, T: HostArm>(
    packed: &'v HostOperand<'a>,
    coeff: &'v HostOperand<'a>,
    block: &'v HostOperand<'a>,
) -> Result<TypedOperandTriple<'v, 'a, T>, tenferro_tensor::Error> {
    let mismatch = || unsupported_dtype("householder_qr_append", packed.dtype());
    let packed_t = packed.as_typed::<T>().ok_or_else(mismatch)?;
    let coeff_t = coeff.as_typed::<T>().ok_or_else(mismatch)?;
    let block_t = block.as_typed::<T>().ok_or_else(mismatch)?;
    Ok((packed_t, coeff_t, block_t))
}

fn triangular_solve_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    a: &HostOperand<'_>,
    b: &HostOperand<'_>,
    options: TriangularSolveOptions,
) -> tenferro_tensor::Result<Tensor> {
    {
        {
            {
                same_variant_pair!(
                    a,
                    b,
                    |a, b| {
                        linalg::faer_linalg::triangular_solve(
                            exec,
                            buffers,
                            a,
                            b,
                            options.left_side,
                            options.lower,
                            options.transpose_a,
                            options.unit_diagonal,
                        )
                    },
                    unsupported_pair("triangular_solve", a, b)
                )
            }
        }
    }
}

fn solve_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    a: &HostOperand<'_>,
    b: &HostOperand<'_>,
) -> tenferro_tensor::Result<Tensor> {
    validate_square_matrix("solve", a.shape())?;
    linalg::faer_linalg::solve_shapes(
        "solve",
        a.shape(),
        &packed_lu::rhs_matrix_shape(a.shape(), b.shape()),
        true,
    )?;
    if has_zero_dim(a.shape()) || has_zero_dim(b.shape()) {
        return Tensor::zeros(b.dtype(), b.shape());
    }

    // A vector right-hand side is solved as a one-column matrix: a metadata reshape of the
    // compact host operand, restored on the result below.
    let (rhs, restore_shape) = match batched_vector_rhs_shape(a, b) {
        Some(matrix_rhs_shape) => (
            reshape_host(b, &matrix_rhs_shape)?,
            Some(b.shape().to_vec()),
        ),
        None => (b.clone(), None),
    };

    let result = {
        {
            {
                same_variant_pair!(
                    a,
                    &rhs,
                    |a, b| { linalg::faer_linalg::solve(exec, buffers, a, b, false) },
                    unsupported_pair("solve", a, &rhs)
                )
            }
        }
    }?;

    if let Some(shape) = restore_shape {
        tenferro_cpu::reshape_tensor(exec, buffers, &result, &shape)
    } else {
        Ok(result)
    }
}

fn solve_from_views_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    a: HostOperand<'_>,
    b: HostOperand<'_>,
) -> tenferro_tensor::Result<Tensor> {
    let a = a.into_dynamic();
    let b = b.into_dynamic();
    {
        {
            {
                match (a, b) {
                    #[cfg(feature = "dtype-f32")]
                    (TensorView::F32(a), TensorView::F32(b)) => {
                        linalg::faer_linalg::solve_from_views(exec, buffers, a, b, false)
                            .map(Tensor::from_typed::<f32>)
                    }
                    #[cfg(feature = "dtype-f64")]
                    (TensorView::F64(a), TensorView::F64(b)) => {
                        linalg::faer_linalg::solve_from_views(exec, buffers, a, b, false)
                            .map(Tensor::from_typed::<f64>)
                    }
                    #[cfg(feature = "dtype-c32")]
                    (TensorView::C32(a), TensorView::C32(b)) => {
                        linalg::faer_linalg::solve_from_views(exec, buffers, a, b, false)
                            .map(Tensor::from_typed::<Complex32>)
                    }
                    #[cfg(feature = "dtype-c64")]
                    (TensorView::C64(a), TensorView::C64(b)) => {
                        linalg::faer_linalg::solve_from_views(exec, buffers, a, b, false)
                            .map(Tensor::from_typed::<Complex64>)
                    }
                    _ => Err(Error::invalid_argument(
                        "solve",
                        "inputs",
                        "solve inputs must have the same dtype",
                    )),
                }
            }
        }
    }
}

fn solve_read_into_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    a: HostOperand<'_>,
    b: HostOperand<'_>,
    out: TensorViewMut<'_, Host>,
) -> tenferro_tensor::Result<()> {
    let a = a.into_dynamic();
    let b = b.into_dynamic();
    let out = out.into_dynamic();
    {
        {
            {
                match (a, b, out) {
                    #[cfg(feature = "dtype-f32")]
                    (TensorView::F32(a), TensorView::F32(b), TensorViewMut::F32(mut out)) => {
                        linalg::faer_linalg::solve_into(exec, buffers, a, b, &mut out, false)
                    }
                    #[cfg(feature = "dtype-f64")]
                    (TensorView::F64(a), TensorView::F64(b), TensorViewMut::F64(mut out)) => {
                        linalg::faer_linalg::solve_into(exec, buffers, a, b, &mut out, false)
                    }
                    #[cfg(feature = "dtype-c32")]
                    (TensorView::C32(a), TensorView::C32(b), TensorViewMut::C32(mut out)) => {
                        linalg::faer_linalg::solve_into(exec, buffers, a, b, &mut out, false)
                    }
                    #[cfg(feature = "dtype-c64")]
                    (TensorView::C64(a), TensorView::C64(b), TensorViewMut::C64(mut out)) => {
                        linalg::faer_linalg::solve_into(exec, buffers, a, b, &mut out, false)
                    }
                    _ => Err(Error::invalid_argument(
                        "solve_read_into",
                        "out",
                        "destination dtype does not match the solve inputs",
                    )),
                }
            }
        }
    }
}

fn cholesky_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &HostOperand<'_>,
) -> tenferro_tensor::Result<Tensor> {
    {
        {
            {
                match input.dtype() {
                    #[cfg(feature = "dtype-f32")]
                    DType::F32 => linalg::faer_linalg::cholesky(
                        exec,
                        buffers,
                        input
                            .as_typed::<f32>()
                            .ok_or_else(|| unsupported_dtype("cholesky", input.dtype()))?,
                    )
                    .map(Tensor::from_typed::<f32>),
                    #[cfg(feature = "dtype-f64")]
                    DType::F64 => linalg::faer_linalg::cholesky(
                        exec,
                        buffers,
                        input
                            .as_typed::<f64>()
                            .ok_or_else(|| unsupported_dtype("cholesky", input.dtype()))?,
                    )
                    .map(Tensor::from_typed::<f64>),
                    #[cfg(feature = "dtype-c32")]
                    DType::C32 => linalg::faer_linalg::cholesky(
                        exec,
                        buffers,
                        input
                            .as_typed::<Complex32>()
                            .ok_or_else(|| unsupported_dtype("cholesky", input.dtype()))?,
                    )
                    .map(Tensor::from_typed::<Complex32>),
                    #[cfg(feature = "dtype-c64")]
                    DType::C64 => linalg::faer_linalg::cholesky(
                        exec,
                        buffers,
                        input
                            .as_typed::<Complex64>()
                            .ok_or_else(|| unsupported_dtype("cholesky", input.dtype()))?,
                    )
                    .map(Tensor::from_typed::<Complex64>),
                    _ => Err(unsupported_dtype("cholesky", input.dtype())),
                }
            }
        }
    }
}

fn lu_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &HostOperand<'_>,
) -> tenferro_tensor::Result<Lu<Tensor, Tensor>> {
    macro_rules! run {
        ($scalar:ty) => {
            linalg::faer_linalg::lu(
                exec,
                buffers,
                input
                    .as_typed::<$scalar>()
                    .ok_or_else(|| unsupported_dtype("lu", input.dtype()))?,
            )
            .map(lu_public::<$scalar>)
        };
    }
    match input.dtype() {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => run!(f32),
        #[cfg(feature = "dtype-f64")]
        DType::F64 => run!(f64),
        #[cfg(feature = "dtype-c32")]
        DType::C32 => run!(Complex32),
        #[cfg(feature = "dtype-c64")]
        DType::C64 => run!(Complex64),
        _ => Err(unsupported_dtype("lu", input.dtype())),
    }
}

fn full_piv_lu_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &HostOperand<'_>,
) -> tenferro_tensor::Result<FullPivLu<Tensor, Tensor>> {
    // One complete-pivoting kernel (tlinalg, faer) serves both CPU builds: LAPACK has no
    // rank-revealing complete-pivot LU (`?getc2` errors on singular input, perturbs small
    // pivots and breaks ties toward the last maximum), and the factorization is level-2 work.
    macro_rules! run {
        ($scalar:ty, $public:expr) => {
            linalg::faer_linalg::full_piv_lu(
                exec,
                buffers,
                input
                    .as_typed::<$scalar>()
                    .ok_or_else(|| unsupported_dtype("full_piv_lu", input.dtype()))?,
            )
            .and_then($public)
        };
    }
    match input.dtype() {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => run!(f32, |o| Ok(full_piv_lu_same_scalar_public::<f32>(o))),
        #[cfg(feature = "dtype-f64")]
        DType::F64 => run!(f64, |o| Ok(full_piv_lu_same_scalar_public::<f64>(o))),
        #[cfg(feature = "dtype-c32")]
        DType::C32 => run!(Complex32, full_piv_lu_c32_outputs_to_public_tensors),
        #[cfg(feature = "dtype-c64")]
        DType::C64 => run!(Complex64, full_piv_lu_c64_outputs_to_public_tensors),
        _ => Err(unsupported_dtype("full_piv_lu", input.dtype())),
    }
}

fn svd_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &HostOperand<'_>,
) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
    {
        {
            {
                match input.dtype() {
                    #[cfg(feature = "dtype-f32")]
                    DType::F32 => linalg::faer_linalg::svd(
                        exec,
                        buffers,
                        input
                            .as_typed::<f32>()
                            .ok_or_else(|| unsupported_dtype("svd", input.dtype()))?,
                    )
                    .map(svd_erased),
                    #[cfg(feature = "dtype-f64")]
                    DType::F64 => linalg::faer_linalg::svd(
                        exec,
                        buffers,
                        input
                            .as_typed::<f64>()
                            .ok_or_else(|| unsupported_dtype("svd", input.dtype()))?,
                    )
                    .map(svd_erased),
                    #[cfg(feature = "dtype-c32")]
                    DType::C32 => linalg::faer_linalg::svd(
                        exec,
                        buffers,
                        input
                            .as_typed::<Complex32>()
                            .ok_or_else(|| unsupported_dtype("svd", input.dtype()))?,
                    )
                    .map(svd_erased),
                    #[cfg(feature = "dtype-c64")]
                    DType::C64 => linalg::faer_linalg::svd(
                        exec,
                        buffers,
                        input
                            .as_typed::<Complex64>()
                            .ok_or_else(|| unsupported_dtype("svd", input.dtype()))?,
                    )
                    .map(svd_erased),
                    _ => Err(unsupported_dtype("svd", input.dtype())),
                }
            }
        }
    }
}

fn svd_full_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &HostOperand<'_>,
) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
    {
        {
            {
                match input.dtype() {
                    #[cfg(feature = "dtype-f32")]
                    DType::F32 => linalg::faer_linalg::svd_full(
                        exec,
                        buffers,
                        input
                            .as_typed::<f32>()
                            .ok_or_else(|| unsupported_dtype("svd_full", input.dtype()))?,
                    )
                    .map(svd_erased),
                    #[cfg(feature = "dtype-f64")]
                    DType::F64 => linalg::faer_linalg::svd_full(
                        exec,
                        buffers,
                        input
                            .as_typed::<f64>()
                            .ok_or_else(|| unsupported_dtype("svd_full", input.dtype()))?,
                    )
                    .map(svd_erased),
                    #[cfg(feature = "dtype-c32")]
                    DType::C32 => linalg::faer_linalg::svd_full(
                        exec,
                        buffers,
                        input
                            .as_typed::<Complex32>()
                            .ok_or_else(|| unsupported_dtype("svd_full", input.dtype()))?,
                    )
                    .map(svd_erased),
                    #[cfg(feature = "dtype-c64")]
                    DType::C64 => linalg::faer_linalg::svd_full(
                        exec,
                        buffers,
                        input
                            .as_typed::<Complex64>()
                            .ok_or_else(|| unsupported_dtype("svd_full", input.dtype()))?,
                    )
                    .map(svd_erased),
                    _ => Err(unsupported_dtype("svd_full", input.dtype())),
                }
            }
        }
    }
}

fn svd_values_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &HostOperand<'_>,
) -> tenferro_tensor::Result<Tensor> {
    {
        {
            {
                match input.dtype() {
                    #[cfg(feature = "dtype-f32")]
                    DType::F32 => {
                        let t = input
                            .as_typed::<f32>()
                            .ok_or_else(|| unsupported_dtype("svd_values", input.dtype()))?;
                        linalg::faer_linalg::svd_values(exec, buffers, t)
                            .map(Tensor::from_typed::<f32>)
                    }
                    #[cfg(feature = "dtype-f64")]
                    DType::F64 => {
                        let t = input
                            .as_typed::<f64>()
                            .ok_or_else(|| unsupported_dtype("svd_values", input.dtype()))?;
                        linalg::faer_linalg::svd_values(exec, buffers, t)
                            .map(Tensor::from_typed::<f64>)
                    }
                    #[cfg(feature = "dtype-c32")]
                    DType::C32 => {
                        let t = input
                            .as_typed::<Complex32>()
                            .ok_or_else(|| unsupported_dtype("svd_values", input.dtype()))?;
                        linalg::faer_linalg::svd_values(exec, buffers, t)
                            .map(Tensor::from_typed::<f32>)
                    }
                    #[cfg(feature = "dtype-c64")]
                    DType::C64 => {
                        let t = input
                            .as_typed::<Complex64>()
                            .ok_or_else(|| unsupported_dtype("svd_values", input.dtype()))?;
                        linalg::faer_linalg::svd_values(exec, buffers, t)
                            .map(Tensor::from_typed::<f64>)
                    }
                    _ => Err(unsupported_dtype("svd_values", input.dtype())),
                }
            }
        }
    }
}

fn qr_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &HostOperand<'_>,
    positive: bool,
) -> tenferro_tensor::Result<Qr<Tensor>> {
    {
        {
            {
                match input.dtype() {
                    #[cfg(feature = "dtype-f32")]
                    DType::F32 => linalg::faer_linalg::qr(
                        exec,
                        buffers,
                        input
                            .as_typed::<f32>()
                            .ok_or_else(|| unsupported_dtype("qr", input.dtype()))?,
                        positive,
                    )
                    .map(qr_erased),
                    #[cfg(feature = "dtype-f64")]
                    DType::F64 => linalg::faer_linalg::qr(
                        exec,
                        buffers,
                        input
                            .as_typed::<f64>()
                            .ok_or_else(|| unsupported_dtype("qr", input.dtype()))?,
                        positive,
                    )
                    .map(qr_erased),
                    #[cfg(feature = "dtype-c32")]
                    DType::C32 => linalg::faer_linalg::qr(
                        exec,
                        buffers,
                        input
                            .as_typed::<Complex32>()
                            .ok_or_else(|| unsupported_dtype("qr", input.dtype()))?,
                        positive,
                    )
                    .map(qr_erased),
                    #[cfg(feature = "dtype-c64")]
                    DType::C64 => linalg::faer_linalg::qr(
                        exec,
                        buffers,
                        input
                            .as_typed::<Complex64>()
                            .ok_or_else(|| unsupported_dtype("qr", input.dtype()))?,
                        positive,
                    )
                    .map(qr_erased),
                    _ => Err(unsupported_dtype("qr", input.dtype())),
                }
            }
        }
    }
}

fn rank_revealing_qr_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &HostOperand<'_>,
    options: crate::RankRevealingQrOptions,
) -> tenferro_tensor::Result<RankRevealingQrResult<Tensor, Tensor>> {
    macro_rules! map_result {
        ($result:expr, $variant:ident) => {{
            $result.map(|result| RankRevealingQrResult {
                q: Tensor::from_typed::<preset_scalar!($variant)>(result.q),
                r: Tensor::from_typed::<preset_scalar!($variant)>(result.r),
                column_permutation: Tensor::from_typed::<i64>(result.column_permutation),
                rank: Tensor::from_typed::<i64>(result.rank),
            })
        }};
    }
    let outputs = {
        {
            {
                match input.dtype() {
                    #[cfg(feature = "dtype-f32")]
                    DType::F32 => map_result!(
                        linalg::faer_linalg::rank_revealing_qr(
                            exec,
                            buffers,
                            input.as_typed::<f32>().ok_or_else(|| unsupported_dtype(
                                "rank_revealing_qr",
                                input.dtype()
                            ))?,
                            options
                        ),
                        F32
                    ),
                    #[cfg(feature = "dtype-f64")]
                    DType::F64 => map_result!(
                        linalg::faer_linalg::rank_revealing_qr(
                            exec,
                            buffers,
                            input.as_typed::<f64>().ok_or_else(|| unsupported_dtype(
                                "rank_revealing_qr",
                                input.dtype()
                            ))?,
                            options
                        ),
                        F64
                    ),
                    #[cfg(feature = "dtype-c32")]
                    DType::C32 => {
                        map_result!(
                            linalg::faer_linalg::rank_revealing_qr(
                                exec,
                                buffers,
                                input.as_typed::<Complex32>().ok_or_else(|| {
                                    unsupported_dtype("rank_revealing_qr", input.dtype())
                                })?,
                                options
                            ),
                            C32
                        )
                    }
                    #[cfg(feature = "dtype-c64")]
                    DType::C64 => {
                        map_result!(
                            linalg::faer_linalg::rank_revealing_qr(
                                exec,
                                buffers,
                                input.as_typed::<Complex64>().ok_or_else(|| {
                                    unsupported_dtype("rank_revealing_qr", input.dtype())
                                })?,
                                options
                            ),
                            C64
                        )
                    }
                    _ => Err(unsupported_dtype("rank_revealing_qr", input.dtype())),
                }
            }
        }
    }?;
    rank_revealing_qr_gauge(outputs, options.gauge)
}

fn rank_revealing_qr_gauge(
    outputs: RankRevealingQrResult<Tensor, Tensor>,
    gauge: crate::options::QrGauge,
) -> tenferro_tensor::Result<RankRevealingQrResult<Tensor, Tensor>> {
    let RankRevealingQrResult {
        q,
        r,
        column_permutation,
        rank,
    } = outputs;
    let mut factors = [q, r];
    apply_qr_gauge(gauge, &mut factors)?;
    let [q, r] = factors;
    Ok(RankRevealingQrResult {
        q,
        r,
        column_permutation,
        rank,
    })
}

fn householder_qr_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &HostOperand<'_>,
) -> tenferro_tensor::Result<CompactQrResult> {
    {
        {
            {
                macro_rules! factor {
                    ($tensor:expr, $variant:ident) => {{
                        let (packed, coeff) =
                            linalg::faer_linalg::compact_factor_2d(exec, buffers, $tensor)?;
                        Ok(CompactQrResult {
                            packed: Tensor::from_typed::<preset_scalar!($variant)>(packed),
                            coeff: Tensor::from_typed::<preset_scalar!($variant)>(coeff),
                        })
                    }};
                }
                match input.dtype() {
                    #[cfg(feature = "dtype-f32")]
                    DType::F32 => factor!(
                        input
                            .as_typed::<f32>()
                            .ok_or_else(|| unsupported_dtype("householder_qr", input.dtype()))?,
                        F32
                    ),
                    #[cfg(feature = "dtype-f64")]
                    DType::F64 => factor!(
                        input
                            .as_typed::<f64>()
                            .ok_or_else(|| unsupported_dtype("householder_qr", input.dtype()))?,
                        F64
                    ),
                    #[cfg(feature = "dtype-c32")]
                    DType::C32 => factor!(
                        input
                            .as_typed::<Complex32>()
                            .ok_or_else(|| unsupported_dtype("householder_qr", input.dtype()))?,
                        C32
                    ),
                    #[cfg(feature = "dtype-c64")]
                    DType::C64 => factor!(
                        input
                            .as_typed::<Complex64>()
                            .ok_or_else(|| unsupported_dtype("householder_qr", input.dtype()))?,
                        C64
                    ),
                    _ => Err(unsupported_dtype("householder_qr", input.dtype())),
                }
            }
        }
    }
}

fn householder_qr_from_factors_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    q: &HostOperand<'_>,
    r: &HostOperand<'_>,
) -> tenferro_tensor::Result<CompactQrResult> {
    if q.dtype() != r.dtype() {
        return Err(Error::dtype_mismatch(
            "householder_qr_from_factors",
            q.dtype(),
            r.dtype(),
        ));
    }
    {
        {
            macro_rules! import {
                ($q:expr, $r:expr, $variant:ident) => {{
                    let (packed, coeff) =
                        linalg::faer_linalg::from_factors_2d(exec, buffers, $q, $r)?;
                    return Ok(CompactQrResult {
                        packed: Tensor::from_typed::<preset_scalar!($variant)>(packed),
                        coeff: Tensor::from_typed::<preset_scalar!($variant)>(coeff),
                    });
                }};
            }
            match (q.dtype(), r.dtype()) {
                #[cfg(feature = "dtype-f32")]
                (DType::F32, DType::F32) => {
                    let (q_t, r_t) = qr_import_operands::<f32>(q, r)?;
                    import!(q_t, r_t, F32)
                }
                #[cfg(feature = "dtype-f64")]
                (DType::F64, DType::F64) => {
                    let (q_t, r_t) = qr_import_operands::<f64>(q, r)?;
                    import!(q_t, r_t, F64)
                }
                #[cfg(feature = "dtype-c32")]
                (DType::C32, DType::C32) => {
                    let (q_t, r_t) = qr_import_operands::<Complex32>(q, r)?;
                    import!(q_t, r_t, C32)
                }
                #[cfg(feature = "dtype-c64")]
                (DType::C64, DType::C64) => {
                    let (q_t, r_t) = qr_import_operands::<Complex64>(q, r)?;
                    import!(q_t, r_t, C64)
                }
                _ => Err(unsupported_dtype("householder_qr_from_factors", q.dtype())),
            }
        }
    }
}

fn householder_qr_append_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    packed: &HostOperand<'_>,
    coeff: &HostOperand<'_>,
    block: &HostOperand<'_>,
) -> tenferro_tensor::Result<CompactQrResult> {
    if packed.dtype() != coeff.dtype() || packed.dtype() != block.dtype() {
        return Err(Error::dtype_mismatch(
            "householder_qr_append",
            packed.dtype(),
            block.dtype(),
        ));
    }
    {
        {
            macro_rules! append {
                ($packed:expr, $coeff:expr, $block:expr, $variant:ident) => {{
                    let (packed, coeff) =
                        linalg::faer_linalg::append_2d(exec, buffers, $packed, $coeff, $block)?;
                    return Ok(CompactQrResult {
                        packed: Tensor::from_typed::<preset_scalar!($variant)>(packed),
                        coeff: Tensor::from_typed::<preset_scalar!($variant)>(coeff),
                    });
                }};
            }
            match (packed.dtype(), coeff.dtype(), block.dtype()) {
                #[cfg(feature = "dtype-f32")]
                (DType::F32, DType::F32, DType::F32) => {
                    let (p, c, b) = append_operands::<f32>(packed, coeff, block)?;

                    append!(p, c, b, F32)
                }
                #[cfg(feature = "dtype-f64")]
                (DType::F64, DType::F64, DType::F64) => {
                    let (p, c, b) = append_operands::<f64>(packed, coeff, block)?;

                    append!(p, c, b, F64)
                }
                #[cfg(feature = "dtype-c32")]
                (DType::C32, DType::C32, DType::C32) => {
                    let (p, c, b) = append_operands::<Complex32>(packed, coeff, block)?;

                    append!(p, c, b, C32)
                }
                #[cfg(feature = "dtype-c64")]
                (DType::C64, DType::C64, DType::C64) => {
                    let (p, c, b) = append_operands::<Complex64>(packed, coeff, block)?;

                    append!(p, c, b, C64)
                }
                _ => Err(unsupported_dtype("householder_qr_append", packed.dtype())),
            }
        }
    }
}

fn householder_qr_r_entered(
    _context: &mut Exec<'_>,
    buffers: &mut BufferPool,
    packed: &HostOperand<'_>,
    coeff: &HostOperand<'_>,
    options: crate::QrOptions,
) -> tenferro_tensor::Result<Tensor> {
    let positive = options.gauge == crate::QrGauge::PositiveDiagonal;
    same_variant_pair!(
        packed,
        coeff,
        |p, c| linalg::faer_linalg::raw_r_2d(buffers, p, c, positive),
        Err(Error::dtype_mismatch(
            "householder_qr_r",
            packed.dtype(),
            coeff.dtype(),
        ))
    )
}

fn householder_qr_q_columns_entered(
    _context: &mut Exec<'_>,
    buffers: &mut BufferPool,
    packed: &HostOperand<'_>,
    coeff: &HostOperand<'_>,
    columns: std::ops::Range<usize>,
    options: crate::QrOptions,
) -> tenferro_tensor::Result<Tensor> {
    let positive = options.gauge == crate::QrGauge::PositiveDiagonal;
    match (packed.dtype(), coeff.dtype()) {
        #[cfg(feature = "dtype-f32")]
        (DType::F32, DType::F32) => {
            let (p, c) = q_columns_operands::<f32>(packed, coeff)?;
            linalg::faer_linalg::q_columns_2d(
                _context,
                buffers,
                p,
                c,
                columns.start,
                columns.end,
                positive,
            )
            .map(Tensor::from_typed::<f32>)
        }
        #[cfg(feature = "dtype-f64")]
        (DType::F64, DType::F64) => {
            let (p, c) = q_columns_operands::<f64>(packed, coeff)?;
            linalg::faer_linalg::q_columns_2d(
                _context,
                buffers,
                p,
                c,
                columns.start,
                columns.end,
                positive,
            )
            .map(Tensor::from_typed::<f64>)
        }
        #[cfg(feature = "dtype-c32")]
        (DType::C32, DType::C32) => {
            let (p, c) = q_columns_operands::<Complex32>(packed, coeff)?;
            linalg::faer_linalg::q_columns_2d(
                _context,
                buffers,
                p,
                c,
                columns.start,
                columns.end,
                positive,
            )
            .map(Tensor::from_typed::<Complex32>)
        }
        #[cfg(feature = "dtype-c64")]
        (DType::C64, DType::C64) => {
            let (p, c) = q_columns_operands::<Complex64>(packed, coeff)?;
            linalg::faer_linalg::q_columns_2d(
                _context,
                buffers,
                p,
                c,
                columns.start,
                columns.end,
                positive,
            )
            .map(Tensor::from_typed::<Complex64>)
        }
        _ => Err(Error::dtype_mismatch(
            "householder_qr_q_columns",
            packed.dtype(),
            coeff.dtype(),
        )),
    }
}

fn householder_qr_apply_q_left_entered(
    context: &mut Exec<'_>,
    buffers: &mut BufferPool,
    packed: &HostOperand<'_>,
    coeff: &HostOperand<'_>,
    block: &HostOperand<'_>,
    options: crate::QrOptions,
) -> tenferro_tensor::Result<Tensor> {
    let positive = options.gauge == crate::QrGauge::PositiveDiagonal;
    match (packed.dtype(), coeff.dtype(), block.dtype()) {
        #[cfg(feature = "dtype-f32")]
        (DType::F32, DType::F32, DType::F32) => {
            apply_q_left_typed::<f32>(context, buffers, packed, coeff, block, positive)
        }
        #[cfg(feature = "dtype-f64")]
        (DType::F64, DType::F64, DType::F64) => {
            apply_q_left_typed::<f64>(context, buffers, packed, coeff, block, positive)
        }
        #[cfg(feature = "dtype-c32")]
        (DType::C32, DType::C32, DType::C32) => {
            apply_q_left_typed::<Complex32>(context, buffers, packed, coeff, block, positive)
        }
        #[cfg(feature = "dtype-c64")]
        (DType::C64, DType::C64, DType::C64) => {
            apply_q_left_typed::<Complex64>(context, buffers, packed, coeff, block, positive)
        }
        _ => Err(Error::dtype_mismatch(
            "householder_qr_apply_q_left",
            packed.dtype(),
            block.dtype(),
        )),
    }
}

/// `Q * B` for one scalar arm whose packed state, coefficients and block share that scalar.
fn apply_q_left_typed<T: HostArm + linalg::faer_linalg::FaerLinalg>(
    context: &mut Exec<'_>,
    buffers: &mut BufferPool,
    packed: &HostOperand<'_>,
    coeff: &HostOperand<'_>,
    block: &HostOperand<'_>,
    positive: bool,
) -> tenferro_tensor::Result<Tensor> {
    const OP: &str = "householder_qr_apply_q_left";
    let mismatch = || Error::dtype_mismatch(OP, packed.dtype(), block.dtype());
    let p = packed.as_typed::<T>().ok_or_else(mismatch)?;
    let c = coeff.as_typed::<T>().ok_or_else(mismatch)?;
    let b = block.as_typed::<T>().ok_or_else(mismatch)?;
    linalg::faer_linalg::apply_q_left_2d(context, buffers, p, c, b, positive)
        .map(Tensor::from_typed::<T>)
}

fn eigh_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &HostOperand<'_>,
) -> tenferro_tensor::Result<Eigh<Tensor, Tensor>> {
    {
        {
            {
                match input.dtype() {
                    #[cfg(feature = "dtype-f32")]
                    DType::F32 => linalg::faer_linalg::eigh(
                        exec,
                        buffers,
                        input
                            .as_typed::<f32>()
                            .ok_or_else(|| unsupported_dtype("eigh", input.dtype()))?,
                    )
                    .map(eigh_erased),
                    #[cfg(feature = "dtype-f64")]
                    DType::F64 => linalg::faer_linalg::eigh(
                        exec,
                        buffers,
                        input
                            .as_typed::<f64>()
                            .ok_or_else(|| unsupported_dtype("eigh", input.dtype()))?,
                    )
                    .map(eigh_erased),
                    #[cfg(feature = "dtype-c32")]
                    DType::C32 => linalg::faer_linalg::eigh(
                        exec,
                        buffers,
                        input
                            .as_typed::<Complex32>()
                            .ok_or_else(|| unsupported_dtype("eigh", input.dtype()))?,
                    )
                    .map(eigh_erased),
                    #[cfg(feature = "dtype-c64")]
                    DType::C64 => linalg::faer_linalg::eigh(
                        exec,
                        buffers,
                        input
                            .as_typed::<Complex64>()
                            .ok_or_else(|| unsupported_dtype("eigh", input.dtype()))?,
                    )
                    .map(eigh_erased),
                    _ => Err(unsupported_dtype("eigh", input.dtype())),
                }
            }
        }
    }
}

fn eigh_values_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &HostOperand<'_>,
) -> tenferro_tensor::Result<Tensor> {
    {
        {
            {
                match input.dtype() {
                    #[cfg(feature = "dtype-f32")]
                    DType::F32 => {
                        let t = input
                            .as_typed::<f32>()
                            .ok_or_else(|| unsupported_dtype("eigh_values", input.dtype()))?;
                        linalg::faer_linalg::eigh_values(exec, buffers, t)
                            .map(Tensor::from_typed::<f32>)
                    }
                    #[cfg(feature = "dtype-f64")]
                    DType::F64 => {
                        let t = input
                            .as_typed::<f64>()
                            .ok_or_else(|| unsupported_dtype("eigh_values", input.dtype()))?;
                        linalg::faer_linalg::eigh_values(exec, buffers, t)
                            .map(Tensor::from_typed::<f64>)
                    }
                    #[cfg(feature = "dtype-c32")]
                    DType::C32 => {
                        let t = input
                            .as_typed::<Complex32>()
                            .ok_or_else(|| unsupported_dtype("eigh_values", input.dtype()))?;
                        linalg::faer_linalg::eigh_values(exec, buffers, t)
                            .map(Tensor::from_typed::<f32>)
                    }
                    #[cfg(feature = "dtype-c64")]
                    DType::C64 => {
                        let t = input
                            .as_typed::<Complex64>()
                            .ok_or_else(|| unsupported_dtype("eigh_values", input.dtype()))?;
                        linalg::faer_linalg::eigh_values(exec, buffers, t)
                            .map(Tensor::from_typed::<f64>)
                    }
                    _ => Err(unsupported_dtype("eigh_values", input.dtype())),
                }
            }
        }
    }
}

fn eig_values_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &HostOperand<'_>,
) -> tenferro_tensor::Result<Tensor> {
    {
        {
            {
                linalg::faer_linalg::eig_values(exec, buffers, input)
            }
        }
    }
}

fn eig_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &HostOperand<'_>,
) -> tenferro_tensor::Result<Eig<Tensor>> {
    {
        {
            {
                linalg::faer_linalg::eig(exec, buffers, input)
            }
        }
    }
}

fn faer_strided_host_ok(input: &HostOperand<'_>) -> bool {
    match input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => linalg::faer_linalg::faer_strided_ok(view),
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => linalg::faer_linalg::faer_strided_ok(view),
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => linalg::faer_linalg::faer_strided_ok(view),
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => linalg::faer_linalg::faer_strided_ok(view),
        // faer does not compute on the integer and boolean tags here.
        _ => false,
    }
}

/// Can this right-hand side be gathered directly by the faer view path?
///
/// The RHS is copied element by element, so strides may be arbitrary; only the
/// matrix rank every provider requires and a supported dtype matter (the host
/// type already rules out a backend buffer).
fn faer_rhs_host_ok(input: &HostOperand<'_>) -> bool {
    input.shape().len() == 2
        && matches!(
            input.dtype(),
            DType::F32 | DType::F64 | DType::C32 | DType::C64
        )
}

fn rank_revealing_qr_faer_view_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: HostOperand<'_>,
    options: crate::RankRevealingQrOptions,
) -> tenferro_tensor::Result<RankRevealingQrResult<Tensor, Tensor>> {
    macro_rules! factor {
        ($view:expr, $scalar:ty) => {
            linalg::faer_linalg::rank_revealing_qr(exec, buffers, &$view, options).map(|result| {
                RankRevealingQrResult {
                    q: Tensor::from_typed::<$scalar>(result.q),
                    r: Tensor::from_typed::<$scalar>(result.r),
                    column_permutation: Tensor::from_typed::<i64>(result.column_permutation),
                    rank: Tensor::from_typed::<i64>(result.rank),
                }
            })
        };
    }
    let outputs = match input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => factor!(view, f32),
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => factor!(view, f64),
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => factor!(view, Complex32),
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => factor!(view, Complex64),
        unsupported => Err(unsupported_dtype("rank_revealing_qr", unsupported.dtype())),
    }?;
    rank_revealing_qr_gauge(outputs, options.gauge)
}

fn triangular_solve_faer_view_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    a: HostOperand<'_>,
    b: HostOperand<'_>,
    options: TriangularSolveOptions,
) -> tenferro_tensor::Result<Tensor> {
    let TriangularSolveOptions {
        left_side,
        lower,
        transpose_a,
        unit_diagonal,
    } = options;
    macro_rules! solve {
        ($a:expr, $b:expr, $scalar:ty) => {
            linalg::faer_linalg::triangular_solve(
                exec,
                buffers,
                &$a,
                &$b,
                left_side,
                lower,
                transpose_a,
                unit_diagonal,
            )
            .map(Tensor::from_typed::<$scalar>)
        };
    }
    match (a, b) {
        #[cfg(feature = "dtype-f32")]
        (TensorView::F32(a), TensorView::F32(b)) => solve!(a, b, f32),
        #[cfg(feature = "dtype-f64")]
        (TensorView::F64(a), TensorView::F64(b)) => solve!(a, b, f64),
        #[cfg(feature = "dtype-c32")]
        (TensorView::C32(a), TensorView::C32(b)) => solve!(a, b, Complex32),
        #[cfg(feature = "dtype-c64")]
        (TensorView::C64(a), TensorView::C64(b)) => solve!(a, b, Complex64),
        (a, b) => Err(Error::dtype_mismatch(
            "triangular_solve",
            a.dtype(),
            b.dtype(),
        )),
    }
}

fn svd_faer_view_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: HostOperand<'_>,
) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
    match input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => linalg::faer_linalg::svd(exec, buffers, &view).map(svd_erased),
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => linalg::faer_linalg::svd(exec, buffers, &view).map(svd_erased),
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => linalg::faer_linalg::svd(exec, buffers, &view).map(svd_erased),
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => linalg::faer_linalg::svd(exec, buffers, &view).map(svd_erased),
        unsupported => Err(unsupported_dtype("svd", unsupported.dtype())),
    }
}

fn svd_full_faer_view_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: HostOperand<'_>,
) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
    match input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => {
            linalg::faer_linalg::svd_full(exec, buffers, &view).map(svd_erased)
        }
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => {
            linalg::faer_linalg::svd_full(exec, buffers, &view).map(svd_erased)
        }
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => {
            linalg::faer_linalg::svd_full(exec, buffers, &view).map(svd_erased)
        }
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => {
            linalg::faer_linalg::svd_full(exec, buffers, &view).map(svd_erased)
        }
        unsupported => Err(unsupported_dtype("svd_full", unsupported.dtype())),
    }
}

fn svd_values_faer_view_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: HostOperand<'_>,
) -> tenferro_tensor::Result<Tensor> {
    match input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => {
            linalg::faer_linalg::svd_values(exec, buffers, &view).map(Tensor::from_typed::<f32>)
        }
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => {
            linalg::faer_linalg::svd_values(exec, buffers, &view).map(Tensor::from_typed::<f64>)
        }
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => {
            linalg::faer_linalg::svd_values(exec, buffers, &view).map(Tensor::from_typed::<f32>)
        }
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => {
            linalg::faer_linalg::svd_values(exec, buffers, &view).map(Tensor::from_typed::<f64>)
        }
        unsupported => Err(unsupported_dtype("svd_values", unsupported.dtype())),
    }
}

fn qr_faer_view_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: HostOperand<'_>,
    positive: bool,
) -> tenferro_tensor::Result<Qr<Tensor>> {
    match input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => {
            linalg::faer_linalg::qr(exec, buffers, &view, positive).map(qr_erased)
        }
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => {
            linalg::faer_linalg::qr(exec, buffers, &view, positive).map(qr_erased)
        }
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => {
            linalg::faer_linalg::qr(exec, buffers, &view, positive).map(qr_erased)
        }
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => {
            linalg::faer_linalg::qr(exec, buffers, &view, positive).map(qr_erased)
        }
        unsupported => Err(unsupported_dtype("qr", unsupported.dtype())),
    }
}

fn eigh_faer_view_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: HostOperand<'_>,
) -> tenferro_tensor::Result<Eigh<Tensor, Tensor>> {
    match input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => linalg::faer_linalg::eigh(exec, buffers, &view).map(eigh_erased),
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => linalg::faer_linalg::eigh(exec, buffers, &view).map(eigh_erased),
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => linalg::faer_linalg::eigh(exec, buffers, &view).map(eigh_erased),
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => linalg::faer_linalg::eigh(exec, buffers, &view).map(eigh_erased),
        unsupported => Err(unsupported_dtype("eigh", unsupported.dtype())),
    }
}

fn eigh_values_faer_view_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: HostOperand<'_>,
) -> tenferro_tensor::Result<Tensor> {
    match input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => {
            linalg::faer_linalg::eigh_values(exec, buffers, &view).map(Tensor::from_typed::<f32>)
        }
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => {
            linalg::faer_linalg::eigh_values(exec, buffers, &view).map(Tensor::from_typed::<f64>)
        }
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => {
            linalg::faer_linalg::eigh_values(exec, buffers, &view).map(Tensor::from_typed::<f32>)
        }
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => {
            linalg::faer_linalg::eigh_values(exec, buffers, &view).map(Tensor::from_typed::<f64>)
        }
        unsupported => Err(unsupported_dtype("eigh_values", unsupported.dtype())),
    }
}

fn cholesky_faer_view_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: HostOperand<'_>,
) -> tenferro_tensor::Result<Tensor> {
    match input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => {
            linalg::faer_linalg::cholesky(exec, buffers, &view).map(Tensor::from_typed::<f32>)
        }
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => {
            linalg::faer_linalg::cholesky(exec, buffers, &view).map(Tensor::from_typed::<f64>)
        }
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => {
            linalg::faer_linalg::cholesky(exec, buffers, &view).map(Tensor::from_typed::<Complex32>)
        }
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => {
            linalg::faer_linalg::cholesky(exec, buffers, &view).map(Tensor::from_typed::<Complex64>)
        }
        unsupported => Err(unsupported_dtype("cholesky", unsupported.dtype())),
    }
}

fn lu_faer_view_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: HostOperand<'_>,
) -> tenferro_tensor::Result<Lu<Tensor, Tensor>> {
    match input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => {
            linalg::faer_linalg::lu(exec, buffers, &view).map(lu_public::<f32>)
        }
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => {
            linalg::faer_linalg::lu(exec, buffers, &view).map(lu_public::<f64>)
        }
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => {
            linalg::faer_linalg::lu(exec, buffers, &view).map(lu_public::<Complex32>)
        }
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => {
            linalg::faer_linalg::lu(exec, buffers, &view).map(lu_public::<Complex64>)
        }
        unsupported => Err(unsupported_dtype("lu", unsupported.dtype())),
    }
}

/// Rank-truncated complete-pivoting LU on one host operand: `[P, L, U, Q, parity, rank]`.
///
/// `parity` is real for every dtype and `rank` is an `i64` tensor of the batch shape. The owned
/// and the borrowed-view routes both end here, so they cannot disagree on the parity dtype.
fn full_piv_lu_truncated_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &HostOperand<'_>,
    truncation: crate::FullPivLuTruncation,
) -> tenferro_tensor::Result<FullPivLuTruncated<Tensor, Tensor, Tensor>> {
    const OP: &str = "full_piv_lu_truncated";
    let unsupported = || unsupported_dtype(OP, input.dtype());
    macro_rules! run {
        ($scalar:ty, $public:expr) => {{
            let (outputs, rank) = linalg::faer_linalg::full_piv_lu_truncated(
                exec,
                buffers,
                input.as_typed::<$scalar>().ok_or_else(unsupported)?,
                truncation,
            )?;
            ($public)(outputs).map(|f| truncated_public(f, rank))
        }};
    }
    match input.dtype() {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => run!(f32, |o| Ok(full_piv_lu_same_scalar_public::<f32>(o))),
        #[cfg(feature = "dtype-f64")]
        DType::F64 => run!(f64, |o| Ok(full_piv_lu_same_scalar_public::<f64>(o))),
        #[cfg(feature = "dtype-c32")]
        DType::C32 => run!(Complex32, full_piv_lu_c32_outputs_to_public_tensors),
        #[cfg(feature = "dtype-c64")]
        DType::C64 => run!(Complex64, full_piv_lu_c64_outputs_to_public_tensors),
        _ => Err(unsupported()),
    }
}

fn full_piv_lu_faer_view_entered(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: HostOperand<'_>,
) -> tenferro_tensor::Result<FullPivLu<Tensor, Tensor>> {
    // The borrowed-view route converts `parity` to the real scalar exactly like the owned
    // route: `LinalgBackend::full_piv_lu` promises `F32`/`F64` for every input dtype.
    match input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => linalg::faer_linalg::full_piv_lu(exec, buffers, &view)
            .map(full_piv_lu_same_scalar_public::<f32>),
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => linalg::faer_linalg::full_piv_lu(exec, buffers, &view)
            .map(full_piv_lu_same_scalar_public::<f64>),
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => linalg::faer_linalg::full_piv_lu(exec, buffers, &view)
            .and_then(full_piv_lu_c32_outputs_to_public_tensors),
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => linalg::faer_linalg::full_piv_lu(exec, buffers, &view)
            .and_then(full_piv_lu_c64_outputs_to_public_tensors),
        unsupported => Err(unsupported_dtype("full_piv_lu", unsupported.dtype())),
    }
}

fn ensure_supported_linalg_pair(
    op: &'static str,
    lhs: &HostOperand<'_>,
    rhs: &HostOperand<'_>,
) -> tenferro_tensor::Result<()> {
    ensure_supported_linalg_dtypes(op, lhs.dtype(), rhs.dtype())
}

fn ensure_supported_linalg_dtypes(
    op: &'static str,
    lhs: DType,
    rhs: DType,
) -> tenferro_tensor::Result<()> {
    if lhs != rhs {
        return Err(Error::dtype_mismatch(op, lhs, rhs));
    }
    ensure_supported_linalg_dtype(op, lhs)
}

/// Borrow `read` as a preset-scalar view for `op`.
///
/// [`TensorRead::tensor_view`] answers `None` for a caller-owned payload
/// (#2486). The entries call [`ensure_supported_linalg_dtype`] first, which
/// already refuses that payload, so this reports the same typed error should a
/// view ever be requested without that check.
fn linalg_view<'a>(
    op: &'static str,
    read: TensorRead<'a>,
) -> tenferro_tensor::Result<TensorView<'a>> {
    let dtype = read.dtype();
    read.tensor_view()
        .ok_or_else(|| unsupported_dtype(op, dtype))
}

fn ensure_supported_linalg_dtype(op: &'static str, dtype: DType) -> tenferro_tensor::Result<()> {
    match dtype {
        DType::F32 | DType::F64 | DType::C32 | DType::C64 => Ok(()),
        DType::I32 | DType::I64 | DType::Bool | DType::External(_) => {
            Err(unsupported_dtype(op, dtype))
        }
    }
}

fn has_zero_dim(shape: &[usize]) -> bool {
    shape.contains(&0)
}

fn batched_vector_rhs_shape(a: &HostOperand<'_>, b: &HostOperand<'_>) -> Option<Vec<usize>> {
    batched_vector_rhs_shape_of(a.shape(), b.shape())
}

/// The matrix RHS shape `[n, 1, batch...]` a vector RHS `b` is solved as.
fn batched_vector_rhs_shape_of(a_shape: &[usize], b_shape: &[usize]) -> Option<Vec<usize>> {
    if !is_vector_rhs(a_shape, b_shape) {
        return None;
    }

    let mut rhs_shape = vec![b_shape[0], 1];
    rhs_shape.extend_from_slice(&b_shape[1..]);
    Some(rhs_shape)
}

fn is_vector_rhs(a_shape: &[usize], b_shape: &[usize]) -> bool {
    b_shape.len() == 1
        || (a_shape.len() == b_shape.len() + 1
            && !b_shape.is_empty()
            && b_shape[0] == a_shape[0]
            && b_shape[1..] == a_shape[2..])
}

#[cfg(feature = "dtype-c32")]
fn complex32_real_part_tensor(
    values: TypedTensor<Complex32>,
) -> tenferro_tensor::Result<TypedTensor<f32>> {
    let mut out = TypedTensor::from_vec_col_major(
        values.shape().to_vec(),
        values.host_data()?.iter().map(|value| value.re).collect(),
    )?;
    out.set_placement(values.placement().clone())?;
    Ok(out)
}

#[cfg(feature = "dtype-c64")]
fn complex64_real_part_tensor(
    values: TypedTensor<Complex64>,
) -> tenferro_tensor::Result<TypedTensor<f64>> {
    let mut out = TypedTensor::from_vec_col_major(
        values.shape().to_vec(),
        values.host_data()?.iter().map(|value| value.re).collect(),
    )?;
    out.set_placement(values.placement().clone())?;
    Ok(out)
}

/// Erase a typed `(U, S, Vᴴ)`; the spectrum is already in the real scalar.
fn svd_erased<T: TensorScalar, R: TensorScalar>(
    (u, s, vt): (TypedTensor<T>, TypedTensor<R>, TypedTensor<T>),
) -> Svd<Tensor, Tensor> {
    Svd {
        u: Tensor::from_typed(u),
        s: Tensor::from_typed(s),
        vh: Tensor::from_typed(vt),
    }
}

/// Erase a typed `(Q, R)`.
fn qr_erased<A: TensorScalar>((q, r): (TypedTensor<A>, TypedTensor<A>)) -> Qr<Tensor> {
    Qr {
        q: Tensor::from_typed(q),
        r: Tensor::from_typed(r),
    }
}

/// Erase a typed `(values, vectors)`; the spectrum is already in the real scalar.
fn eigh_erased<A: TensorScalar, B: TensorScalar>(
    (values, vectors): (TypedTensor<A>, TypedTensor<B>),
) -> Eigh<Tensor, Tensor> {
    Eigh {
        values: Tensor::from_typed(values),
        vectors: Tensor::from_typed(vectors),
    }
}

fn lu_public<T: TensorScalar>([p, l, u, parity]: [TypedTensor<T>; 4]) -> Lu<Tensor, Tensor> {
    Lu {
        p: Tensor::from_typed(p),
        l: Tensor::from_typed(l),
        u: Tensor::from_typed(u),
        parity: Tensor::from_typed(parity),
    }
}

fn full_piv_lu_same_scalar_public<T: TensorScalar>(
    [p, l, u, q, parity]: [TypedTensor<T>; 5],
) -> FullPivLu<Tensor, Tensor> {
    FullPivLu {
        p: Tensor::from_typed(p),
        l: Tensor::from_typed(l),
        u: Tensor::from_typed(u),
        q: Tensor::from_typed(q),
        parity: Tensor::from_typed(parity),
    }
}

fn truncated_public(
    f: FullPivLu<Tensor, Tensor>,
    rank: TypedTensor<i64>,
) -> FullPivLuTruncated<Tensor, Tensor, Tensor> {
    FullPivLuTruncated {
        p: f.p,
        l: f.l,
        u: f.u,
        q: f.q,
        parity: f.parity,
        rank: Tensor::from_typed::<i64>(rank),
    }
}

#[cfg(feature = "dtype-c32")]
fn full_piv_lu_c32_outputs_to_public_tensors(
    [p, l, u, q, parity]: [TypedTensor<Complex32>; 5],
) -> tenferro_tensor::Result<FullPivLu<Tensor, Tensor>> {
    Ok(FullPivLu {
        p: Tensor::from_typed::<Complex32>(p),
        l: Tensor::from_typed::<Complex32>(l),
        u: Tensor::from_typed::<Complex32>(u),
        q: Tensor::from_typed::<Complex32>(q),
        parity: Tensor::from_typed::<f32>(complex32_real_part_tensor(parity)?),
    })
}

#[cfg(feature = "dtype-c64")]
fn full_piv_lu_c64_outputs_to_public_tensors(
    [p, l, u, q, parity]: [TypedTensor<Complex64>; 5],
) -> tenferro_tensor::Result<FullPivLu<Tensor, Tensor>> {
    Ok(FullPivLu {
        p: Tensor::from_typed::<Complex64>(p),
        l: Tensor::from_typed::<Complex64>(l),
        u: Tensor::from_typed::<Complex64>(u),
        q: Tensor::from_typed::<Complex64>(q),
        parity: Tensor::from_typed::<f64>(complex64_real_part_tensor(parity)?),
    })
}

fn validate_lu_solve_prepared_shapes(
    lu_shape: &[usize],
    pivots_shape: &[usize],
    b_shape: &[usize],
) -> tenferro_tensor::Result<()> {
    let n = square_matrix_dim("lu_solve_prepared", lu_shape)?;
    let (b_rows, _) = matrix_dims("lu_solve_prepared", b_shape)?;
    if b_rows != n {
        return Err(Error::invalid_argument(
            "lu_solve_prepared",
            "rhs rows",
            format!("expected {n}, got {b_rows}"),
        ));
    }
    if lu_shape[2..] != b_shape[2..] {
        return Err(Error::shape_mismatch(
            "lu_solve_prepared",
            lu_shape.to_vec(),
            b_shape.to_vec(),
        ));
    }
    let mut expected_pivots = vec![n];
    expected_pivots.extend_from_slice(&lu_shape[2..]);
    if pivots_shape != expected_pivots {
        return Err(Error::shape_mismatch(
            "lu_solve_prepared",
            expected_pivots,
            pivots_shape.to_vec(),
        ));
    }
    Ok(())
}

fn matrix_dims(op: &'static str, shape: &[usize]) -> tenferro_tensor::Result<(usize, usize)> {
    if shape.len() < 2 {
        return Err(Error::rank_mismatch(op, 2, shape.len()));
    }
    Ok((shape[0], shape[1]))
}

fn square_matrix_dim(op: &'static str, shape: &[usize]) -> tenferro_tensor::Result<usize> {
    let (rows, cols) = matrix_dims(op, shape)?;
    if rows != cols {
        return Err(Error::shape_mismatch(op, vec![rows], vec![cols]));
    }
    Ok(rows)
}

fn unsupported_pair(
    op: &'static str,
    lhs: &HostOperand<'_>,
    rhs: &HostOperand<'_>,
) -> tenferro_tensor::Result<Tensor> {
    if lhs.dtype() != rhs.dtype() {
        Err(Error::dtype_mismatch(op, lhs.dtype(), rhs.dtype()))
    } else {
        Err(unsupported_dtype(op, lhs.dtype()))
    }
}

mod packed_lu;
pub(crate) mod read_into;

#[cfg(test)]
mod tests;
