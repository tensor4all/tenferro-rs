//! CUDA provider for the borrowed linalg entries.
//!
//! # Borrowed operands
//!
//! The public `_read` contract in `ReadLinalg` makes no zero-copy
//! promise: a provider consumes the borrowed view without copying when its own
//! layout rules allow, and otherwise materialises it once inside its own
//! boundary. This provider is the strict case, because cuSOLVER needs compact
//! column-major device storage:
//!
//! - every borrowed operand goes through `CudaEngine::to_contiguous_view`, so a
//!   rank-2 view with arbitrary strides is gathered **once on the device** and
//!   never crosses the host boundary;
//! - a view that is already compact and device-resident is passed through
//!   without a gather;
//! - an operand that cannot be represented at all (a caller-owned payload with
//!   no preset view, or a dtype cuSOLVER does not cover) is a typed
//!   `UnsupportedDType` error, never a narrowed result.
//!
//! Which ranks and strides are eligible is therefore this provider's internal
//! decision and not part of the public contract; the CPU lane's predicate lives
//! in `cpu::linalg::faer_linalg::faer_strided_ok`.

mod linalg;

pub(crate) use linalg::ensure_device_resident_read;

use tenferro_gpu::cuda::CudaEngine;
use tenferro_tensor::{Tensor, TensorRead, TensorStructural, TensorView, TensorWrite};

use crate::error::gpu_error;
use crate::options::{
    apply_eigh_gauge, apply_svd_gauge, eigh_uplo_operand, validate_derivative_eps, EighBatchPolicy,
    EighDriver, EighOptions, SvdDriver, SvdOptions,
};
use crate::provider::{unsupported_dtype, validate_solve_read_into, LinalgBackend};
use crate::results::positional::{GaugeInPlace, Positional};
use crate::{
    Eig, Eigh, FullPivLu, Lu, LuFactor, Qr, QrOptions, RankRevealingQrOptions,
    RankRevealingQrResult, Svd,
};

/// Whether the loaded cuSOLVER can diagonalise a whole batch in one launch.
///
/// Loads cuSOLVER only: a capability question must not require cuBLAS.
pub(crate) fn batched_eigh_available() -> tenferro_tensor::Result<bool> {
    Ok(
        tlinalg_gpu::vendor::cuda::cusolver::CusolverDnHandle::load()
            .map_err(gpu_error)?
            .xsyev_batched_available(),
    )
}

/// The owned tensor behind a solve operand: an owned operand is used as it is, a borrowed view is
/// gathered once on the device into `gathered`.
fn owned_operand<'t>(
    session: &mut CudaEngine,
    operand: &'t TensorRead<'_>,
    gathered: &'t mut Option<Tensor>,
) -> tenferro_tensor::Result<&'t Tensor> {
    if let Some(tensor) = operand.as_tensor() {
        return Ok(tensor);
    }
    let compact = session.to_contiguous_read(operand.clone())?;
    Ok(gathered.insert(compact))
}

/// Checks a solve destination before any device work: shape and dtype of the right-hand side, no
/// overlap with an operand, and residency on this engine's runtime.
fn validate_solve_destination(
    session: &CudaEngine,
    op: &'static str,
    a: &TensorRead<'_>,
    b: &TensorRead<'_>,
    out: &TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    validate_solve_read_into(op, a, b, out)?;
    out.ensure_writable(op)?;
    ensure_device_resident_read(session, op, &out.as_read())
}

/// cuSOLVER needs compact column-major device storage, so a borrowed view is
/// made contiguous on the device and never crosses the host boundary.
fn svd_read_with_driver(
    session: &mut CudaEngine,
    input: TensorRead<'_>,
    driver: SvdDriver,
) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
    // A caller-owned payload has no preset view (#2486); refuse it like any
    // other dtype cuSOLVER does not cover.
    let dtype = input.dtype();
    let input = input
        .tensor_view()
        .ok_or_else(|| unsupported_dtype("svd", dtype))?;
    match input {
        TensorView::F32(view) => {
            let compact = session.to_contiguous_view(&view)?;
            let input = Tensor::from_typed::<f32>(compact);
            <Svd<Tensor, Tensor> as Positional>::from_outputs(
                "svd",
                linalg::svd(session, &input, driver)?,
            )
        }
        TensorView::F64(view) => {
            let compact = session.to_contiguous_view(&view)?;
            let input = Tensor::from_typed::<f64>(compact);
            <Svd<Tensor, Tensor> as Positional>::from_outputs(
                "svd",
                linalg::svd(session, &input, driver)?,
            )
        }
        TensorView::C32(view) => {
            let compact = session.to_contiguous_view(&view)?;
            let input = Tensor::from_typed::<num_complex::Complex32>(compact);
            <Svd<Tensor, Tensor> as Positional>::from_outputs(
                "svd",
                linalg::svd(session, &input, driver)?,
            )
        }
        TensorView::C64(view) => {
            let compact = session.to_contiguous_view(&view)?;
            let input = Tensor::from_typed::<num_complex::Complex64>(compact);
            <Svd<Tensor, Tensor> as Positional>::from_outputs(
                "svd",
                linalg::svd(session, &input, driver)?,
            )
        }
        TensorView::I32(_) | TensorView::I64(_) | TensorView::Bool(_) => {
            Err(unsupported_dtype("svd", input.dtype()))
        }
    }
}

fn svd_values_read_with_driver(
    session: &mut CudaEngine,
    input: TensorRead<'_>,
    driver: SvdDriver,
) -> tenferro_tensor::Result<Tensor> {
    // A caller-owned payload has no preset view (#2486); refuse it like any
    // other dtype cuSOLVER does not cover.
    let dtype = input.dtype();
    let input = input
        .tensor_view()
        .ok_or_else(|| unsupported_dtype("svd_values", dtype))?;
    match input {
        TensorView::F32(view) => session.to_contiguous_view(&view).and_then(|input| {
            linalg::svd_values(session, &Tensor::from_typed::<f32>(input), driver)
        }),
        TensorView::F64(view) => session.to_contiguous_view(&view).and_then(|input| {
            linalg::svd_values(session, &Tensor::from_typed::<f64>(input), driver)
        }),
        TensorView::C32(view) => session.to_contiguous_view(&view).and_then(|input| {
            linalg::svd_values(
                session,
                &Tensor::from_typed::<num_complex::Complex32>(input),
                driver,
            )
        }),
        TensorView::C64(view) => session.to_contiguous_view(&view).and_then(|input| {
            linalg::svd_values(
                session,
                &Tensor::from_typed::<num_complex::Complex64>(input),
                driver,
            )
        }),
        TensorView::I32(_) | TensorView::I64(_) | TensorView::Bool(_) => {
            Err(unsupported_dtype("svd_values", input.dtype()))
        }
    }
}

/// cuSOLVER needs compact column-major device storage, so a borrowed view is
/// made contiguous on the device and never crosses the host boundary.
fn eigh_read_with_driver(
    session: &mut CudaEngine,
    input: TensorRead<'_>,
    driver: EighDriver,
    batch_policy: EighBatchPolicy,
) -> tenferro_tensor::Result<Eigh<Tensor, Tensor>> {
    // A caller-owned payload has no preset view (#2486); refuse it like any
    // other dtype cuSOLVER does not cover.
    let dtype = input.dtype();
    let input = input
        .tensor_view()
        .ok_or_else(|| unsupported_dtype("eigh", dtype))?;
    match input {
        TensorView::F32(view) => {
            let compact = session.to_contiguous_view(&view)?;
            let input = Tensor::from_typed::<f32>(compact);
            <Eigh<Tensor, Tensor> as Positional>::from_outputs(
                "eigh",
                linalg::eigh(session, &input, driver, batch_policy)?,
            )
        }
        TensorView::F64(view) => {
            let compact = session.to_contiguous_view(&view)?;
            let input = Tensor::from_typed::<f64>(compact);
            <Eigh<Tensor, Tensor> as Positional>::from_outputs(
                "eigh",
                linalg::eigh(session, &input, driver, batch_policy)?,
            )
        }
        TensorView::C32(view) => {
            let compact = session.to_contiguous_view(&view)?;
            let input = Tensor::from_typed::<num_complex::Complex32>(compact);
            <Eigh<Tensor, Tensor> as Positional>::from_outputs(
                "eigh",
                linalg::eigh(session, &input, driver, batch_policy)?,
            )
        }
        TensorView::C64(view) => {
            let compact = session.to_contiguous_view(&view)?;
            let input = Tensor::from_typed::<num_complex::Complex64>(compact);
            <Eigh<Tensor, Tensor> as Positional>::from_outputs(
                "eigh",
                linalg::eigh(session, &input, driver, batch_policy)?,
            )
        }
        TensorView::I32(_) | TensorView::I64(_) | TensorView::Bool(_) => {
            Err(unsupported_dtype("eigh", input.dtype()))
        }
    }
}

fn eigh_values_read_with_driver(
    session: &mut CudaEngine,
    input: TensorRead<'_>,
    driver: EighDriver,
) -> tenferro_tensor::Result<Tensor> {
    // A caller-owned payload has no preset view (#2486); refuse it like any
    // other dtype cuSOLVER does not cover.
    let dtype = input.dtype();
    let input = input
        .tensor_view()
        .ok_or_else(|| unsupported_dtype("eigh_values", dtype))?;
    match input {
        TensorView::F32(view) => session.to_contiguous_view(&view).and_then(|input| {
            linalg::eigh_values(session, &Tensor::from_typed::<f32>(input), driver)
        }),
        TensorView::F64(view) => session.to_contiguous_view(&view).and_then(|input| {
            linalg::eigh_values(session, &Tensor::from_typed::<f64>(input), driver)
        }),
        TensorView::C32(view) => session.to_contiguous_view(&view).and_then(|input| {
            linalg::eigh_values(
                session,
                &Tensor::from_typed::<num_complex::Complex32>(input),
                driver,
            )
        }),
        TensorView::C64(view) => session.to_contiguous_view(&view).and_then(|input| {
            linalg::eigh_values(
                session,
                &Tensor::from_typed::<num_complex::Complex64>(input),
                driver,
            )
        }),
        TensorView::I32(_) | TensorView::I64(_) | TensorView::Bool(_) => {
            Err(unsupported_dtype("eigh_values", input.dtype()))
        }
    }
}

impl LinalgBackend for CudaEngine {
    fn cholesky(&mut self, input: &Tensor) -> tenferro_tensor::Result<Tensor> {
        linalg::cholesky(self, input)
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
        linalg::triangular_solve(self, a, b, left_side, lower, transpose_a, unit_diagonal)
    }

    fn lu(&mut self, input: &Tensor) -> tenferro_tensor::Result<Lu<Tensor, Tensor>> {
        <Lu<Tensor, Tensor> as Positional>::from_outputs("lu", linalg::lu(self, input)?)
    }

    fn lu_factor(&mut self, input: &Tensor) -> tenferro_tensor::Result<LuFactor<Tensor>> {
        <LuFactor<Tensor> as Positional>::from_outputs("lu_factor", linalg::lu_factor(self, input)?)
    }

    fn full_piv_lu(
        &mut self,
        input: &Tensor,
    ) -> tenferro_tensor::Result<FullPivLu<Tensor, Tensor>> {
        <FullPivLu<Tensor, Tensor> as Positional>::from_outputs(
            "full_piv_lu",
            linalg::full_piv_lu(self, input)?,
        )
    }

    fn full_piv_lu_solve(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        transpose_a: bool,
    ) -> tenferro_tensor::Result<Tensor> {
        linalg::full_piv_lu_solve(self, a, b, transpose_a)
    }

    fn svd(&mut self, input: &Tensor) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        <Svd<Tensor, Tensor> as Positional>::from_outputs(
            "svd",
            linalg::svd(self, input, SvdDriver::Auto)?,
        )
    }

    fn svd_with_options(
        &mut self,
        input: &Tensor,
        options: SvdOptions,
    ) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        validate_derivative_eps("svd_with_options", options.derivative_eps)?;
        let outputs = <Svd<Tensor, Tensor> as Positional>::from_outputs(
            "svd",
            linalg::svd(self, input, options.driver)?,
        )?;
        outputs.gauge(|outputs| apply_svd_gauge(options.gauge, outputs))
    }

    fn svd_full(&mut self, input: &Tensor) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        <Svd<Tensor, Tensor> as Positional>::from_outputs(
            "svd_full",
            linalg::svd_full(self, input)?,
        )
    }

    fn svd_values(&mut self, input: &Tensor) -> tenferro_tensor::Result<Tensor> {
        linalg::svd_values(self, input, SvdDriver::Auto)
    }

    fn svd_values_with_driver(
        &mut self,
        input: &Tensor,
        driver: SvdDriver,
    ) -> tenferro_tensor::Result<Tensor> {
        linalg::svd_values(self, input, driver)
    }

    fn svd_full_read(
        &mut self,
        input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        // Matches the existing CUDA `svd_read` contract: cuSOLVER needs compact
        // column-major device storage, so a view is canonicalized on the device
        // (never transferred across the host boundary) and then decomposed.
        // A caller-owned payload has no preset view (#2486); refuse it like any
        // other dtype cuSOLVER does not cover.
        let dtype = input.dtype();
        let input = input
            .tensor_view()
            .ok_or_else(|| unsupported_dtype("svd_full", dtype))?;
        match input {
            TensorView::F32(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<f32>(compact);
                self.svd_full(&input)
            }
            TensorView::F64(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<f64>(compact);
                self.svd_full(&input)
            }
            TensorView::C32(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<num_complex::Complex32>(compact);
                self.svd_full(&input)
            }
            TensorView::C64(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<num_complex::Complex64>(compact);
                self.svd_full(&input)
            }
            TensorView::I32(_) | TensorView::I64(_) | TensorView::Bool(_) => {
                Err(unsupported_dtype("svd_full", input.dtype()))
            }
        }
    }

    fn svd_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        svd_read_with_driver(self, input, SvdDriver::Auto)
    }

    fn svd_with_options_read(
        &mut self,
        input: TensorRead<'_>,
        options: SvdOptions,
    ) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        validate_derivative_eps("svd_with_options_read", options.derivative_eps)?;
        let outputs = svd_read_with_driver(self, input, options.driver)?;
        outputs.gauge(|outputs| apply_svd_gauge(options.gauge, outputs))
    }

    fn svd_values_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        svd_values_read_with_driver(self, input, SvdDriver::Auto)
    }

    fn svd_values_with_driver_read(
        &mut self,
        input: TensorRead<'_>,
        driver: SvdDriver,
    ) -> tenferro_tensor::Result<Tensor> {
        svd_values_read_with_driver(self, input, driver)
    }

    fn qr(&mut self, input: &Tensor) -> tenferro_tensor::Result<Qr<Tensor>> {
        <Qr<Tensor> as Positional>::from_outputs("qr", linalg::qr(self, input)?)
    }

    fn qr_with_options(
        &mut self,
        input: &Tensor,
        options: QrOptions,
    ) -> tenferro_tensor::Result<Qr<Tensor>> {
        <Qr<Tensor> as Positional>::from_outputs(
            "qr_with_options",
            linalg::qr_with_options(self, input, options)?,
        )
    }

    fn qr_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Qr<Tensor>> {
        // A caller-owned payload has no preset view (#2486); refuse it like any
        // other dtype cuSOLVER does not cover.
        let dtype = input.dtype();
        let input = input
            .tensor_view()
            .ok_or_else(|| unsupported_dtype("qr", dtype))?;
        match input {
            TensorView::F32(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<f32>(compact);
                self.qr(&input)
            }
            TensorView::F64(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<f64>(compact);
                self.qr(&input)
            }
            TensorView::C32(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<num_complex::Complex32>(compact);
                self.qr(&input)
            }
            TensorView::C64(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<num_complex::Complex64>(compact);
                self.qr(&input)
            }
            TensorView::I32(_) | TensorView::I64(_) | TensorView::Bool(_) => {
                Err(unsupported_dtype("qr", input.dtype()))
            }
        }
    }

    fn rank_revealing_qr(
        &mut self,
        input: &Tensor,
        options: RankRevealingQrOptions,
    ) -> tenferro_tensor::Result<RankRevealingQrResult<Tensor, Tensor>> {
        <RankRevealingQrResult<Tensor, Tensor> as Positional>::from_outputs(
            "rank_revealing_qr",
            linalg::rank_revealing_qr(self, input, options)?,
        )
    }

    fn rank_revealing_qr_read(
        &mut self,
        input: TensorRead<'_>,
        options: RankRevealingQrOptions,
    ) -> tenferro_tensor::Result<RankRevealingQrResult<Tensor, Tensor>> {
        // A caller-owned payload has no preset view (#2486); refuse it like any
        // other dtype cuSOLVER does not cover.
        let dtype = input.dtype();
        let input = input
            .tensor_view()
            .ok_or_else(|| unsupported_dtype("rank_revealing_qr", dtype))?;
        match input {
            TensorView::F32(view) => self.to_contiguous_view(&view).and_then(|input| {
                self.rank_revealing_qr(&Tensor::from_typed::<f32>(input), options)
            }),
            TensorView::F64(view) => self.to_contiguous_view(&view).and_then(|input| {
                self.rank_revealing_qr(&Tensor::from_typed::<f64>(input), options)
            }),
            TensorView::C32(view) => self.to_contiguous_view(&view).and_then(|input| {
                self.rank_revealing_qr(
                    &Tensor::from_typed::<num_complex::Complex32>(input),
                    options,
                )
            }),
            TensorView::C64(view) => self.to_contiguous_view(&view).and_then(|input| {
                self.rank_revealing_qr(
                    &Tensor::from_typed::<num_complex::Complex64>(input),
                    options,
                )
            }),
            TensorView::I32(_) | TensorView::I64(_) | TensorView::Bool(_) => {
                Err(unsupported_dtype("rank_revealing_qr", input.dtype()))
            }
        }
    }

    fn householder_qr(
        &mut self,
        input: &Tensor,
    ) -> tenferro_tensor::Result<crate::provider::CompactQrResult> {
        linalg::householder_qr(self, input)
    }

    fn householder_qr_from_factors(
        &mut self,
        q: &Tensor,
        r: &Tensor,
    ) -> tenferro_tensor::Result<crate::provider::CompactQrResult> {
        linalg::householder_qr_from_factors(self, q, r)
    }

    fn householder_qr_append(
        &mut self,
        packed: &Tensor,
        coeff: &Tensor,
        block: &Tensor,
    ) -> tenferro_tensor::Result<crate::provider::CompactQrResult> {
        linalg::householder_qr_append(self, packed, coeff, block)
    }

    fn householder_qr_q_columns(
        &mut self,
        packed: &Tensor,
        coeff: &Tensor,
        range: std::ops::Range<usize>,
        options: QrOptions,
    ) -> tenferro_tensor::Result<Tensor> {
        linalg::householder_qr_q_columns(self, packed, coeff, range.start, range.end, options)
    }

    fn householder_qr_r(
        &mut self,
        packed: &Tensor,
        coeff: &Tensor,
        options: QrOptions,
    ) -> tenferro_tensor::Result<Tensor> {
        linalg::householder_qr_r(self, packed, coeff, options)
    }

    fn qr_with_options_read(
        &mut self,
        input: TensorRead<'_>,
        options: QrOptions,
    ) -> tenferro_tensor::Result<Qr<Tensor>> {
        // A caller-owned payload has no preset view (#2486); refuse it like any
        // other dtype cuSOLVER does not cover.
        let dtype = input.dtype();
        let input = input
            .tensor_view()
            .ok_or_else(|| unsupported_dtype("qr_with_options_read", dtype))?;
        match input {
            TensorView::F32(view) => {
                let compact = self.to_contiguous_view(&view)?;
                <Qr<Tensor> as Positional>::from_outputs(
                    "qr_with_options",
                    linalg::qr_with_options(self, &Tensor::from_typed::<f32>(compact), options)?,
                )
            }
            TensorView::F64(view) => {
                let compact = self.to_contiguous_view(&view)?;
                <Qr<Tensor> as Positional>::from_outputs(
                    "qr_with_options",
                    linalg::qr_with_options(self, &Tensor::from_typed::<f64>(compact), options)?,
                )
            }
            TensorView::C32(view) => {
                let compact = self.to_contiguous_view(&view)?;
                <Qr<Tensor> as Positional>::from_outputs(
                    "qr_with_options",
                    linalg::qr_with_options(
                        self,
                        &Tensor::from_typed::<num_complex::Complex32>(compact),
                        options,
                    )?,
                )
            }
            TensorView::C64(view) => {
                let compact = self.to_contiguous_view(&view)?;
                <Qr<Tensor> as Positional>::from_outputs(
                    "qr_with_options",
                    linalg::qr_with_options(
                        self,
                        &Tensor::from_typed::<num_complex::Complex64>(compact),
                        options,
                    )?,
                )
            }
            TensorView::I32(_) | TensorView::I64(_) | TensorView::Bool(_) => {
                Err(unsupported_dtype("qr_with_options_read", input.dtype()))
            }
        }
    }

    fn eigh(&mut self, input: &Tensor) -> tenferro_tensor::Result<Eigh<Tensor, Tensor>> {
        <Eigh<Tensor, Tensor> as Positional>::from_outputs(
            "eigh",
            linalg::eigh(
                self,
                input,
                EighDriver::Auto,
                EighBatchPolicy::AllowPerMatrixFallback,
            )?,
        )
    }

    fn eigh_with_options(
        &mut self,
        input: &Tensor,
        options: EighOptions,
    ) -> tenferro_tensor::Result<Eigh<Tensor, Tensor>> {
        validate_derivative_eps("eigh_with_options", options.derivative_eps)?;
        let transposed = eigh_uplo_operand(self, TensorRead::from_tensor(input), options.uplo)?;
        let operand = transposed.as_ref().unwrap_or(input);
        let outputs = <Eigh<Tensor, Tensor> as Positional>::from_outputs(
            "eigh",
            linalg::eigh(self, operand, options.driver, options.batch_policy)?,
        )?;
        outputs.gauge(|outputs| apply_eigh_gauge(options.gauge, outputs))
    }

    fn eigh_with_options_read(
        &mut self,
        input: TensorRead<'_>,
        options: EighOptions,
    ) -> tenferro_tensor::Result<Eigh<Tensor, Tensor>> {
        validate_derivative_eps("eigh_with_options_read", options.derivative_eps)?;
        // `Uplo::Upper` is folded into `input` as its adjoint so the lower-reading
        // kernel sees the requested triangle; `input` then names the operand.
        let folded = eigh_uplo_operand(self, input.clone(), options.uplo)?;
        let input = match &folded {
            Some(folded) => TensorRead::from_tensor(folded),
            None => input,
        };
        let outputs = eigh_read_with_driver(self, input, options.driver, options.batch_policy)?;
        outputs.gauge(|outputs| apply_eigh_gauge(options.gauge, outputs))
    }

    fn eigh_read(
        &mut self,
        input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Eigh<Tensor, Tensor>> {
        eigh_read_with_driver(
            self,
            input,
            EighDriver::Auto,
            EighBatchPolicy::AllowPerMatrixFallback,
        )
    }

    fn cholesky_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        // A caller-owned payload has no preset view (#2486); refuse it like any
        // other dtype cuSOLVER does not cover.
        let dtype = input.dtype();
        let input = input
            .tensor_view()
            .ok_or_else(|| unsupported_dtype("cholesky", dtype))?;
        match input {
            TensorView::F32(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<f32>(compact);
                self.cholesky(&input)
            }
            TensorView::F64(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<f64>(compact);
                self.cholesky(&input)
            }
            TensorView::C32(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<num_complex::Complex32>(compact);
                self.cholesky(&input)
            }
            TensorView::C64(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<num_complex::Complex64>(compact);
                self.cholesky(&input)
            }
            TensorView::I32(_) | TensorView::I64(_) | TensorView::Bool(_) => {
                Err(unsupported_dtype("cholesky", input.dtype()))
            }
        }
    }

    fn lu_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Lu<Tensor, Tensor>> {
        // A caller-owned payload has no preset view (#2486); refuse it like any
        // other dtype cuSOLVER does not cover.
        let dtype = input.dtype();
        let input = input
            .tensor_view()
            .ok_or_else(|| unsupported_dtype("lu", dtype))?;
        match input {
            TensorView::F32(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<f32>(compact);
                self.lu(&input)
            }
            TensorView::F64(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<f64>(compact);
                self.lu(&input)
            }
            TensorView::C32(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<num_complex::Complex32>(compact);
                self.lu(&input)
            }
            TensorView::C64(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<num_complex::Complex64>(compact);
                self.lu(&input)
            }
            TensorView::I32(_) | TensorView::I64(_) | TensorView::Bool(_) => {
                Err(unsupported_dtype("lu", input.dtype()))
            }
        }
    }

    fn full_piv_lu_read(
        &mut self,
        input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<FullPivLu<Tensor, Tensor>> {
        // A caller-owned payload has no preset view (#2486); refuse it like any
        // other dtype cuSOLVER does not cover.
        let dtype = input.dtype();
        let input = input
            .tensor_view()
            .ok_or_else(|| unsupported_dtype("full_piv_lu", dtype))?;
        match input {
            TensorView::F32(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<f32>(compact);
                self.full_piv_lu(&input)
            }
            TensorView::F64(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<f64>(compact);
                self.full_piv_lu(&input)
            }
            TensorView::C32(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<num_complex::Complex32>(compact);
                self.full_piv_lu(&input)
            }
            TensorView::C64(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<num_complex::Complex64>(compact);
                self.full_piv_lu(&input)
            }
            TensorView::I32(_) | TensorView::I64(_) | TensorView::Bool(_) => {
                Err(unsupported_dtype("full_piv_lu", input.dtype()))
            }
        }
    }

    fn eig_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Eig<Tensor>> {
        // A caller-owned payload has no preset view (#2486); refuse it like any
        // other dtype cuSOLVER does not cover.
        let dtype = input.dtype();
        let input = input
            .tensor_view()
            .ok_or_else(|| unsupported_dtype("eig", dtype))?;
        match input {
            TensorView::F32(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<f32>(compact);
                self.eig(&input)
            }
            TensorView::F64(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<f64>(compact);
                self.eig(&input)
            }
            TensorView::C32(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<num_complex::Complex32>(compact);
                self.eig(&input)
            }
            TensorView::C64(view) => {
                let compact = self.to_contiguous_view(&view)?;
                let input = Tensor::from_typed::<num_complex::Complex64>(compact);
                self.eig(&input)
            }
            TensorView::I32(_) | TensorView::I64(_) | TensorView::Bool(_) => {
                Err(unsupported_dtype("eig", input.dtype()))
            }
        }
    }

    fn eigh_values(&mut self, input: &Tensor) -> tenferro_tensor::Result<Tensor> {
        linalg::eigh_values(self, input, EighDriver::Auto)
    }

    fn eigh_values_with_driver(
        &mut self,
        input: &Tensor,
        driver: EighDriver,
    ) -> tenferro_tensor::Result<Tensor> {
        linalg::eigh_values(self, input, driver)
    }

    fn eigh_values_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        eigh_values_read_with_driver(self, input, EighDriver::Auto)
    }

    fn eigh_values_with_driver_read(
        &mut self,
        input: TensorRead<'_>,
        driver: EighDriver,
    ) -> tenferro_tensor::Result<Tensor> {
        eigh_values_read_with_driver(self, input, driver)
    }

    fn eig(&mut self, input: &Tensor) -> tenferro_tensor::Result<Eig<Tensor>> {
        <Eig<Tensor> as Positional>::from_outputs("eig", linalg::eig(self, input)?)
    }

    fn solve(&mut self, a: &Tensor, b: &Tensor) -> tenferro_tensor::Result<Tensor> {
        linalg::solve(self, a, b)
    }

    // cuSOLVER and cuBLAS solve in place on a compact right-hand side, so there is no direct
    // write into a caller's destination: the owned solve runs and one device copy fills `out`.
    fn solve_read_into(
        &mut self,
        a: TensorRead<'_>,
        b: TensorRead<'_>,
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        validate_solve_destination(self, "solve_read_into", &a, &b, &out)?;
        let (mut a_gathered, mut b_gathered) = (None, None);
        let a = owned_operand(self, &a, &mut a_gathered)?;
        let b = owned_operand(self, &b, &mut b_gathered)?;
        let x = linalg::solve(self, a, b)?;
        self.copy_read_into(TensorRead::from_tensor(&x), out)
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
        validate_solve_destination(self, "triangular_solve_read_into", &a, &b, &out)?;
        let (mut a_gathered, mut b_gathered) = (None, None);
        let a = owned_operand(self, &a, &mut a_gathered)?;
        let b = owned_operand(self, &b, &mut b_gathered)?;
        let x = linalg::triangular_solve(self, a, b, left_side, lower, transpose_a, unit_diagonal)?;
        self.copy_read_into(TensorRead::from_tensor(&x), out)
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
        linalg::lu_solve_prepared(self, a, packed_lu, pivots, b, transpose_a, conjugate_a)
    }
}
