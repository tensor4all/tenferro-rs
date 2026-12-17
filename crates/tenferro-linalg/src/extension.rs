use std::any::Any;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use tenferro_cpu::with_cpu_engine;
use tenferro_runtime::extension::{
    define_extension_runtime, ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionOp,
    ExtensionShapeContext, SymDim,
};
use tenferro_tensor::{DType, Engine, Error, ErrorKind, Tensor, TensorRead};

#[cfg(feature = "cuda")]
use tenferro_gpu::cuda::raw::with_cuda_engine;

use crate::flags::Uplo;
use crate::options::{
    EighBatchPolicy, EighDriver, EighGauge, EighOptions, QrGauge, QrOptions, SvdDriver, SvdGauge,
    SvdOptions,
};
use crate::provider::LinalgBackend;
use crate::results::positional::Positional;
use crate::RankRevealingQrOptions;

#[cfg(all(test, feature = "cuda"))]
#[path = "extension/cuda_tests.rs"]
mod cuda_tests;
#[cfg(feature = "autodiff")]
pub(crate) mod eager;
#[cfg(all(test, not(feature = "cuda")))]
mod tests;

pub const LINALG_EXTENSION_FAMILY_ID: &str = "tenferro-linalg.linalg.v1";

/// The typed error of a module this family could not build for an engine.
///
/// [`extension_module`] derives the module identity from
/// [`LINALG_EXTENSION_FAMILY_ID`], so the only configuration failure is a
/// malformed identity. The mapping sits next to the identity it validates
/// rather than in each factory that builds a module.
#[cfg(feature = "autodiff")]
pub(crate) fn eager_runtime_config_error(
    source: tenferro_runtime::RuntimeConfigError,
) -> tenferro_ad::error::Error {
    tenferro_ad::error::Error::runtime_state_source(
        "tenferro_linalg::eager_extension_module",
        tenferro_runtime::ErrorPhase::Execution,
        source,
    )
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[doc(hidden)]
#[allow(dead_code)]
pub(crate) enum LinalgOp {
    Cholesky,
    Lu,
    LuFactor,
    LuSolvePrepared {
        transpose_a: bool,
        conjugate_a: bool,
    },
    SignDetFromLuFactor,
    LogAbsDetFromLuFactor,
    FullPivLu,
    FullPivLuSolve {
        transpose_a: bool,
    },
    /// Solve `a @ x = b` with partial-pivot LU (same kernel as
    /// `LinalgBackend::solve`). Two inputs (matrix, rhs) to one output.
    /// The untracked eager surface constructs this variant.
    Solve,
    /// Fused partial-pivot solve that also returns its factors: inputs
    /// `(a, b)`, outputs `(x, packed_lu, pivots)`, with the `LuFactor` packed
    /// layout and 1-based LAPACK pivots.
    ///
    /// Tracked eager and traced `solve` emit this op so one backend call both
    /// factors and solves while the factors stay available as AD residuals:
    /// the tangent and the transpose solve reuse them through
    /// [`LinalgOp::LuSolvePrepared`] instead of refactoring. It is never
    /// pruned to [`LinalgOp::Solve`]; see `prune_outputs`.
    LuFactorSolve,
    Svd {
        derivative_eps: f64,
        gauge: SvdGauge,
        driver: SvdDriver,
    },
    /// Full-matrices SVD: `U` is `m x m` and `Vh` is `n x n`, so the trailing
    /// `Vh` rows span the input's right nullspace. Value-only: AD is
    /// intentionally unsupported (see the linalg AD support manifest).
    SvdFull,
    /// Singular values only.
    SvdVals {
        derivative_eps: f64,
        driver: SvdDriver,
    },
    Qr {
        gauge: QrGauge,
    },
    RankRevealingQr {
        gauge: QrGauge,
        rtol: f64,
        atol: f64,
    },
    HouseholderQrFactor,
    HouseholderQrFromFactors,
    HouseholderQrAppend,
    HouseholderQrR {
        gauge: QrGauge,
    },
    HouseholderQrQColumns {
        start: usize,
        end: usize,
        gauge: QrGauge,
    },
    /// Internal AD residual operation for symbolic full thin-Q recovery.
    HouseholderQrThinQ {
        gauge: QrGauge,
    },
    /// Internal linear operation for abstract-state column append.
    HouseholderQrAppendTangent,
    /// Internal transpose operation that splits an appended state cotangent.
    HouseholderQrSplitTangent {
        right: bool,
    },
    Eigh {
        derivative_eps: f64,
        gauge: EighGauge,
        driver: EighDriver,
        batch_policy: EighBatchPolicy,
        uplo: Uplo,
    },
    /// Eigenvalues only.
    EighVals {
        derivative_eps: f64,
        driver: EighDriver,
    },
    Eig {
        input_dtype: DType,
    },
    EigVals {
        input_dtype: DType,
    },
    TriangularSolve {
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    },
}

impl LinalgOp {
    fn output_count(self) -> usize {
        match self {
            Self::Cholesky
            | Self::EighVals { .. }
            | Self::EigVals { .. }
            | Self::FullPivLuSolve { .. }
            | Self::LogAbsDetFromLuFactor
            | Self::LuSolvePrepared { .. }
            | Self::SignDetFromLuFactor
            | Self::Solve
            | Self::SvdVals { .. }
            | Self::TriangularSolve { .. } => 1,
            Self::Svd { .. } | Self::SvdFull | Self::LuFactorSolve => 3,
            Self::RankRevealingQr { .. } | Self::Lu => 4,
            Self::Qr { .. }
            | Self::HouseholderQrFactor
            | Self::HouseholderQrFromFactors
            | Self::HouseholderQrAppend
            | Self::Eigh { .. }
            | Self::Eig { .. } => 2,
            Self::HouseholderQrR { .. }
            | Self::HouseholderQrQColumns { .. }
            | Self::HouseholderQrThinQ { .. }
            | Self::HouseholderQrAppendTangent
            | Self::HouseholderQrSplitTangent { .. } => 1,
            Self::LuFactor => 3,
            Self::FullPivLu => 5,
        }
    }

    fn input_count(self) -> usize {
        match self {
            Self::FullPivLuSolve { .. }
            | Self::Solve
            | Self::LuFactorSolve
            | Self::TriangularSolve { .. }
            | Self::HouseholderQrFromFactors
            | Self::HouseholderQrR { .. }
            | Self::HouseholderQrQColumns { .. }
            | Self::HouseholderQrThinQ { .. } => 2,
            Self::LogAbsDetFromLuFactor => 2,
            Self::SignDetFromLuFactor | Self::HouseholderQrAppend => 3,
            Self::HouseholderQrAppendTangent => 4,
            Self::HouseholderQrSplitTangent { .. } => 3,
            Self::LuSolvePrepared { .. } => 4,
            _ => 1,
        }
    }

    fn tag(self) -> u8 {
        match self {
            Self::Cholesky => 0,
            Self::Lu => 1,
            Self::FullPivLu => 2,
            Self::FullPivLuSolve { .. } => 3,
            Self::Svd { .. } => 4,
            Self::Qr { .. } => 5,
            Self::Eigh { .. } => 6,
            Self::Eig { .. } => 7,
            Self::TriangularSolve { .. } => 9,
            Self::LuFactor => 10,
            Self::LuSolvePrepared { .. } => 11,
            Self::SvdVals { .. } => 12,
            Self::EighVals { .. } => 13,
            Self::EigVals { .. } => 14,
            Self::SvdFull => 15,
            Self::LogAbsDetFromLuFactor => 16,
            Self::SignDetFromLuFactor => 17,
            Self::Solve => 18,
            Self::HouseholderQrFactor => 19,
            Self::HouseholderQrFromFactors => 20,
            Self::HouseholderQrAppend => 21,
            Self::HouseholderQrR { .. } => 22,
            Self::HouseholderQrQColumns { .. } => 23,
            Self::HouseholderQrThinQ { .. } => 24,
            Self::HouseholderQrAppendTangent => 25,
            Self::HouseholderQrSplitTangent { .. } => 26,
            Self::RankRevealingQr { .. } => 27,
            Self::LuFactorSolve => 28,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
#[doc(hidden)]
pub(crate) struct LinalgExtensionOp {
    op: LinalgOp,
}

impl LinalgExtensionOp {
    pub(crate) fn new(op: LinalgOp) -> Self {
        Self { op }
    }

    pub(crate) fn op(&self) -> LinalgOp {
        self.op
    }
}

impl ExtensionOp for LinalgExtensionOp {
    fn family_id(&self) -> &'static str {
        LINALG_EXTENSION_FAMILY_ID
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(self.op.tag());
        match self.op {
            LinalgOp::Svd {
                derivative_eps,
                gauge,
                driver,
            } => {
                hasher.write_u64(derivative_eps.to_bits());
                hash_svd_gauge(hasher, gauge);
                hash_svd_driver(hasher, driver);
            }
            LinalgOp::SvdVals {
                derivative_eps,
                driver,
            } => {
                hasher.write_u64(derivative_eps.to_bits());
                hash_svd_driver(hasher, driver);
            }
            LinalgOp::EighVals {
                derivative_eps,
                driver,
            } => {
                hasher.write_u64(derivative_eps.to_bits());
                hash_eigh_driver(hasher, driver);
            }
            LinalgOp::Qr { gauge }
            | LinalgOp::HouseholderQrR { gauge }
            | LinalgOp::HouseholderQrThinQ { gauge } => {
                hash_qr_gauge(hasher, gauge);
            }
            LinalgOp::RankRevealingQr { gauge, rtol, atol } => {
                hash_qr_gauge(hasher, gauge);
                hasher.write_u64(rtol.to_bits());
                hasher.write_u64(atol.to_bits());
            }
            LinalgOp::HouseholderQrQColumns { start, end, gauge } => {
                hasher.write_usize(start);
                hasher.write_usize(end);
                hash_qr_gauge(hasher, gauge);
            }
            LinalgOp::Eigh {
                derivative_eps,
                gauge,
                driver,
                batch_policy,
                uplo,
            } => {
                hasher.write_u64(derivative_eps.to_bits());
                hash_eigh_gauge(hasher, gauge);
                hash_eigh_driver(hasher, driver);
                hash_eigh_batch_policy(hasher, batch_policy);
                hash_uplo(hasher, uplo);
            }
            LinalgOp::Eig { input_dtype } | LinalgOp::EigVals { input_dtype } => {
                hash_dtype(hasher, input_dtype);
            }
            LinalgOp::FullPivLuSolve { transpose_a }
            | LinalgOp::HouseholderQrSplitTangent { right: transpose_a } => {
                hasher.write_u8(u8::from(transpose_a));
            }
            LinalgOp::LuSolvePrepared {
                transpose_a,
                conjugate_a,
            } => {
                hasher.write_u8(u8::from(transpose_a));
                hasher.write_u8(u8::from(conjugate_a));
            }
            LinalgOp::TriangularSolve {
                left_side,
                lower,
                transpose_a,
                unit_diagonal,
            } => {
                hasher.write_u8(u8::from(left_side));
                hasher.write_u8(u8::from(lower));
                hasher.write_u8(u8::from(transpose_a));
                hasher.write_u8(u8::from(unit_diagonal));
            }
            LinalgOp::Cholesky
            | LinalgOp::Lu
            | LinalgOp::LuFactor
            | LinalgOp::LogAbsDetFromLuFactor
            | LinalgOp::SignDetFromLuFactor
            | LinalgOp::FullPivLu
            | LinalgOp::SvdFull
            | LinalgOp::Solve
            | LinalgOp::LuFactorSolve
            | LinalgOp::HouseholderQrFactor
            | LinalgOp::HouseholderQrFromFactors
            | LinalgOp::HouseholderQrAppend
            | LinalgOp::HouseholderQrAppendTangent => {}
        }
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|that| self == that)
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        self.op.input_count()
    }

    fn output_count(&self) -> usize {
        self.op.output_count()
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn prune_outputs(&self, live_outputs: &[bool]) -> Option<Arc<dyn ExtensionOp>> {
        match self.op {
            LinalgOp::Svd {
                derivative_eps,
                driver,
                ..
            } if live_outputs == [false, true, false] => {
                Some(Arc::new(Self::new(LinalgOp::SvdVals {
                    derivative_eps,
                    driver,
                })))
            }
            LinalgOp::Eigh {
                derivative_eps,
                driver,
                uplo: Uplo::Lower,
                ..
            } if live_outputs == [true, false] => Some(Arc::new(Self::new(LinalgOp::EighVals {
                derivative_eps,
                driver,
            }))),
            LinalgOp::Eig { input_dtype } if live_outputs == [true, false] => {
                Some(Arc::new(Self::new(LinalgOp::EigVals { input_dtype })))
            }
            // `LuFactorSolve` is deliberately never pruned to `Solve`. Traced
            // AD compiles its source program with this pruning before
            // differentiating, so a prune would drop the saved factors and
            // force the adjoint solve to refactor `A`. A primal only program
            // loses nothing by keeping the op: the fused CPU kernel does the
            // `Solve` kernel's work, and the factor buffer the plain solve
            // uses as scratch becomes the (pooled) LU output instead.
            _ => None,
        }
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        let input_dtypes = (0..self.input_count())
            .map(|input| ctx.input_dtype(input))
            .collect::<Result<Vec<_>, _>>()?;
        let input_shapes = (0..self.input_count())
            .map(|input| ctx.input_shape(input))
            .collect::<Result<Vec<_>, _>>()?;
        let metas = match self.op {
            LinalgOp::Cholesky => {
                require_matrix_meta("tenferro-linalg.cholesky", input_shapes[0])?;
                vec![(promote_dtypes(&input_dtypes), input_shapes[0].to_vec())]
            }
            LinalgOp::FullPivLuSolve { .. } => {
                require_matrix_meta("tenferro-linalg.full_piv_lu_solve", input_shapes[0])?;
                require_matrix_meta("tenferro-linalg.full_piv_lu_solve", input_shapes[1])?;
                vec![(promote_dtypes(&input_dtypes), input_shapes[1].to_vec())]
            }
            LinalgOp::Solve => {
                require_matrix_meta("tenferro-linalg.solve", input_shapes[0])?;
                require_matrix_meta("tenferro-linalg.solve", input_shapes[1])?;
                vec![(promote_dtypes(&input_dtypes), input_shapes[1].to_vec())]
            }
            LinalgOp::LuFactorSolve => {
                require_matrix_meta("tenferro-linalg.lu_factor_solve", input_shapes[1])?;
                let mut factors = lu_factor_meta(input_dtypes[0], input_shapes[0])?.into_iter();
                let (Some(packed_lu), Some(pivots)) = (factors.next(), factors.next()) else {
                    return Err(Error::Internal(
                        "lu_factor_solve: lu_factor metadata returned fewer than two outputs"
                            .into(),
                    ));
                };
                vec![
                    (promote_dtypes(&input_dtypes), input_shapes[1].to_vec()),
                    packed_lu,
                    pivots,
                ]
            }
            LinalgOp::TriangularSolve { .. } => {
                require_matrix_meta("tenferro-linalg.triangular_solve", input_shapes[0])?;
                require_matrix_meta("tenferro-linalg.triangular_solve", input_shapes[1])?;
                vec![(promote_dtypes(&input_dtypes), input_shapes[1].to_vec())]
            }
            LinalgOp::LuSolvePrepared { .. } => {
                require_matrix_meta("tenferro-linalg.lu_solve_prepared_lu", input_shapes[0])?;
                require_matrix_meta("tenferro-linalg.lu_solve_prepared_rhs", input_shapes[3])?;
                vec![(
                    promote_dtypes(&[input_dtypes[0], input_dtypes[3]]),
                    input_shapes[3].to_vec(),
                )]
            }
            LinalgOp::Lu => lu_meta(input_dtypes[0], input_shapes[0])?,
            LinalgOp::LuFactor => lu_factor_meta(input_dtypes[0], input_shapes[0])?,
            LinalgOp::SignDetFromLuFactor => {
                let input_shape = input_shapes[0].to_vec();
                let packed_shape = input_shapes[1].to_vec();
                let parity_shape = input_shapes[2].to_vec();
                require_matrix_meta("tenferro-linalg.signdet_from_lu_factor", &input_shape)?;
                ctx.require_axes_equal((0, 0), (0, 1))?;
                vec![signdet_from_lu_factor_meta(
                    input_dtypes[0],
                    &input_shape,
                    &packed_shape,
                    &parity_shape,
                )?]
            }
            LinalgOp::LogAbsDetFromLuFactor => {
                let input_shape = input_shapes[0].to_vec();
                let packed_shape = input_shapes[1].to_vec();
                require_matrix_meta("tenferro-linalg.logabsdet_from_lu_factor", &input_shape)?;
                ctx.require_axes_equal((0, 0), (0, 1))?;
                vec![logabsdet_from_lu_factor_meta(
                    input_dtypes[0],
                    &input_shape,
                    &packed_shape,
                )?]
            }
            LinalgOp::FullPivLu => full_piv_lu_meta(input_dtypes[0], input_shapes[0])?,
            LinalgOp::Svd { .. } => svd_meta(input_dtypes[0], input_shapes[0])?,
            LinalgOp::SvdFull => svd_full_meta(input_dtypes[0], input_shapes[0])?,
            LinalgOp::SvdVals { .. } => {
                vec![svd_values_meta(input_dtypes[0], input_shapes[0])?]
            }
            LinalgOp::Qr { .. } => qr_meta(input_dtypes[0], input_shapes[0])?,
            LinalgOp::RankRevealingQr { .. } => {
                rank_revealing_qr_meta(input_dtypes[0], input_shapes[0])?
            }
            LinalgOp::HouseholderQrFactor => {
                householder_qr_factor_meta(input_dtypes[0], input_shapes[0])?
            }
            LinalgOp::HouseholderQrFromFactors => {
                householder_qr_from_factors_meta(&input_dtypes, &input_shapes)?
            }
            LinalgOp::HouseholderQrAppend => {
                householder_qr_append_meta(&input_dtypes, &input_shapes)?
            }
            LinalgOp::HouseholderQrR { .. } => vec![householder_qr_r_meta(
                &input_dtypes,
                input_shapes[0],
                input_shapes[1],
            )?],
            LinalgOp::HouseholderQrQColumns { start, end, .. } => {
                vec![householder_qr_q_columns_meta(
                    &input_dtypes,
                    input_shapes[0],
                    input_shapes[1],
                    start,
                    end,
                )?]
            }
            LinalgOp::HouseholderQrThinQ { .. } => {
                vec![householder_qr_thin_q_meta(
                    &input_dtypes,
                    input_shapes[0],
                    input_shapes[1],
                )?]
            }
            LinalgOp::HouseholderQrAppendTangent => {
                vec![householder_qr_append_tangent_meta(
                    &input_dtypes,
                    &input_shapes,
                )?]
            }
            LinalgOp::HouseholderQrSplitTangent { right } => {
                vec![householder_qr_split_tangent_meta(
                    &input_dtypes,
                    &input_shapes,
                    right,
                )?]
            }
            LinalgOp::Eigh { .. } => eigh_meta(input_dtypes[0], input_shapes[0])?,
            LinalgOp::EighVals { .. } => vec![eigh_values_meta(input_dtypes[0], input_shapes[0])?],
            LinalgOp::Eig { input_dtype } => eig_meta(input_dtype, input_shapes[0])?,
            LinalgOp::EigVals { input_dtype } => {
                vec![eig_values_meta(input_dtype, input_shapes[0])?]
            }
        };
        Ok(metas)
    }
}

fn execute_linalg_extension_reads_on_session<B: Engine + ?Sized>(
    op: &LinalgExtensionOp,
    inputs: &[TensorRead<'_>],
    session: &mut B,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    if let Some(result) = with_cpu_engine(session, |session| {
        execute_linalg_extension_reads_in_session(op, inputs, session)
    }) {
        return result;
    }
    #[cfg(feature = "cuda")]
    if let Some(result) = with_cuda_engine(session, |session| {
        execute_linalg_extension_reads_in_session(op, inputs, session)
    }) {
        return result;
    }
    Err(Error::unsupported(
        "linalg_extension",
        "selected backend session does not expose a linalg execution capability",
    ))
}

fn execute_linalg_extension_reads_in_session<S: LinalgBackend>(
    op: &LinalgExtensionOp,
    inputs: &[TensorRead<'_>],
    session: &mut S,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    if op.op() == LinalgOp::HouseholderQrAppendTangent {
        return Ok(vec![
            session.concatenate_read(&[inputs[0].clone(), inputs[1].clone()], 1)?
        ]);
    }
    if let LinalgOp::HouseholderQrSplitTangent { right } = op.op() {
        let cotangent_shape = inputs[0].shape().to_vec();
        let left_shape = inputs[1].shape().to_vec();
        let right_shape = inputs[2].shape().to_vec();
        let config =
            householder_qr_split_config(&cotangent_shape, &left_shape, &right_shape, right)?;
        return Ok(vec![session.slice_read(inputs[0].clone(), &config)?]);
    }
    // Preserve borrowed layouts through the same provider hooks used by the
    // concrete read API. In particular, CPU Faer can consume strided views;
    // packing here would defeat that path before provider dispatch.
    match op.op() {
        LinalgOp::Cholesky => return Ok(vec![session.cholesky_read(inputs[0].clone())?]),
        LinalgOp::Lu => return Ok(session.lu_read(inputs[0].clone())?.into_outputs()),
        LinalgOp::FullPivLu => {
            return Ok(session.full_piv_lu_read(inputs[0].clone())?.into_outputs())
        }
        LinalgOp::Svd {
            derivative_eps,
            gauge,
            driver,
        } => {
            return Ok(session
                .svd_with_options_read(
                    inputs[0].clone(),
                    SvdOptions::default()
                        .derivative_eps(derivative_eps)
                        .gauge(gauge)
                        .driver(driver),
                )?
                .into_outputs());
        }
        LinalgOp::SvdFull => return Ok(session.svd_full_read(inputs[0].clone())?.into_outputs()),
        LinalgOp::SvdVals { driver, .. } => {
            return Ok(vec![
                session.svd_values_with_driver_read(inputs[0].clone(), driver)?
            ]);
        }
        LinalgOp::Qr { gauge } => {
            return Ok(session
                .qr_with_options_read(inputs[0].clone(), QrOptions { gauge })?
                .into_outputs());
        }
        LinalgOp::RankRevealingQr { gauge, rtol, atol } => {
            return Ok(session
                .rank_revealing_qr_read(
                    inputs[0].clone(),
                    RankRevealingQrOptions { gauge, rtol, atol },
                )?
                .into_outputs());
        }
        LinalgOp::Eigh {
            derivative_eps,
            gauge,
            driver,
            batch_policy,
            uplo,
        } => {
            return Ok(session
                .eigh_with_options_read(
                    inputs[0].clone(),
                    EighOptions {
                        derivative_eps,
                        gauge,
                        driver,
                        batch_policy,
                        uplo,
                    },
                )?
                .into_outputs());
        }
        LinalgOp::EighVals { driver, .. } => {
            return Ok(vec![
                session.eigh_values_with_driver_read(inputs[0].clone(), driver)?
            ]);
        }
        LinalgOp::Eig { .. } => return Ok(session.eig_read(inputs[0].clone())?.into_outputs()),
        LinalgOp::EigVals { .. } => return Ok(vec![session.eig_values_read(inputs[0].clone())?]),
        LinalgOp::Solve => match session.solve_read(inputs[0].clone(), inputs[1].clone()) {
            Ok(output) => return Ok(vec![output]),
            Err(error) if error.kind() == ErrorKind::Unsupported => {}
            Err(error) => return Err(error),
        },
        _ => {}
    }
    if let LinalgOp::TriangularSolve {
        left_side,
        lower,
        transpose_a,
        unit_diagonal,
    } = op.op()
    {
        match session.triangular_solve_read(
            inputs[0].clone(),
            inputs[1].clone(),
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        ) {
            Ok(output) => return Ok(vec![output]),
            Err(error) if error.kind() == ErrorKind::Unsupported => {}
            Err(error) => return Err(error),
        }
    }

    // The owned-only hooks need materialized views, not copies of inputs that
    // are already owned tensors (notably the saved matrix and LU in backward).
    let materialized_inputs = inputs
        .iter()
        .filter(|input| input.as_tensor().is_none())
        .cloned()
        .map(|input| session.to_contiguous_read(input))
        .collect::<tenferro_tensor::Result<Vec<_>>>()?;
    let mut views = materialized_inputs.iter();
    // INVARIANT: exactly one materialized tensor was produced per View, in
    // input order; every input therefore contributes exactly one reference.
    let input_refs: Vec<&Tensor> = inputs
        .iter()
        .filter_map(|input| input.as_tensor().or_else(|| views.next()))
        .collect();
    execute_linalg(op.op(), &input_refs, session)
}

fn linalg_borrowed_engine_supported<B: Engine + 'static>(
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] op: &LinalgExtensionOp,
) -> bool {
    // The `supports_borrowed_engine` contract (capability.rs) requires that an op is
    // admitted to a scheduler session only when the session executor genuinely
    // executes it without returning `Unsupported`. Admission is exactly
    // per-op/per-backend so `apply_eager` keeps the native prepared path for
    // every op the session can actually run (issue #1665).
    let type_id = std::any::TypeId::of::<B>();
    if type_id == std::any::TypeId::of::<tenferro_cpu::CpuEngine>() {
        // Every CPU linalg kernel, including full-matrices SVD, runs in-session
        // on the single faer backend, so the type-only seam admits the whole
        // family without inspecting a provider kind.
        return true;
    }
    #[cfg(feature = "cuda")]
    {
        if type_id == std::any::TypeId::of::<tenferro_gpu::cuda::CudaEngine>() {
            return match op.op() {
                // Complete-pivoting LU and general eig have no CUDA kernels.
                LinalgOp::FullPivLu | LinalgOp::FullPivLuSolve { .. } => false,
                LinalgOp::Eig { .. } | LinalgOp::EigVals { .. } => false,
                // Plain partial-pivot solve runs in-session via cuSOLVER
                // getrf plus prepared pivot/triangular solves
                // (`gpu/linalg.rs::solve` = lu_factor + lu_solve_prepared, no
                // Unsupported path for F32/F64/C32/C64), so it is admitted.
                LinalgOp::Solve => true,
                // The fused solve runs the trait default on CUDA: getrf then
                // the plain prepared solve, both admitted above.
                LinalgOp::LuFactorSolve => true,
                // Conjugate-only prepared LU solve is unsupported on CUDA.
                LinalgOp::LuSolvePrepared {
                    transpose_a: false,
                    conjugate_a: true,
                } => false,
                _ => true,
            };
        }
    }
    false
}

fn execute_linalg_extension_in_session(
    op: &LinalgExtensionOp,
    session: &mut dyn Engine,
    _extension_caches: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    // Reuse the existing session executor that the eager and scheduler paths
    // already share; it downcasts the borrowed session to the CPU/CUDA exec
    // session and runs the same forward kernel for every LinalgOp.
    execute_linalg_extension_reads_on_session(op, inputs, session)
}

define_extension_runtime! {
    runtime = LinalgRuntime,
    family_id = LINALG_EXTENSION_FAMILY_ID,
    op_type = LinalgExtensionOp,
    execute_on_borrowed_engine = execute_linalg_extension_in_session,
    borrowed_engine_supported = linalg_borrowed_engine_supported,
    backend_bound = Engine,
}

fn execute_linalg<B: LinalgBackend>(
    op: LinalgOp,
    inputs: &[&Tensor],
    backend: &mut B,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    match op {
        LinalgOp::Cholesky => Ok(vec![backend.cholesky(inputs[0])?]),
        LinalgOp::Lu => Ok(backend.lu(inputs[0])?.into_outputs()),
        LinalgOp::LuFactor => Ok(backend.lu_factor(inputs[0])?.into_outputs()),
        LinalgOp::SignDetFromLuFactor => {
            Ok(vec![signdet_from_lu_factor(inputs[1], inputs[2], backend)?])
        }
        LinalgOp::LogAbsDetFromLuFactor => Ok(vec![logabsdet_from_lu_factor(inputs[1], backend)?]),
        LinalgOp::LuSolvePrepared {
            transpose_a,
            conjugate_a,
        } => Ok(vec![backend.lu_solve_prepared(
            inputs[0],
            inputs[1],
            inputs[2],
            inputs[3],
            transpose_a,
            conjugate_a,
        )?]),
        LinalgOp::FullPivLu => Ok(backend.full_piv_lu(inputs[0])?.into_outputs()),
        LinalgOp::FullPivLuSolve { transpose_a } => Ok(vec![backend.full_piv_lu_solve(
            inputs[0],
            inputs[1],
            transpose_a,
        )?]),
        LinalgOp::Solve => Ok(vec![backend.solve(inputs[0], inputs[1])?]),
        LinalgOp::LuFactorSolve => Ok(backend
            .lu_factor_solve(inputs[0], inputs[1])?
            .into_outputs()),
        LinalgOp::Svd {
            derivative_eps,
            gauge,
            driver,
        } => Ok(backend
            .svd_with_options(
                inputs[0],
                SvdOptions::default()
                    .derivative_eps(derivative_eps)
                    .gauge(gauge)
                    .driver(driver),
            )?
            .into_outputs()),
        LinalgOp::SvdFull => Ok(backend.svd_full(inputs[0])?.into_outputs()),
        LinalgOp::SvdVals { driver, .. } => {
            Ok(vec![backend.svd_values_with_driver(inputs[0], driver)?])
        }
        LinalgOp::Qr { gauge } => Ok(backend
            .qr_with_options(inputs[0], QrOptions { gauge })?
            .into_outputs()),
        LinalgOp::RankRevealingQr { gauge, rtol, atol } => Ok(backend
            .rank_revealing_qr(inputs[0], RankRevealingQrOptions { gauge, rtol, atol })?
            .into_outputs()),
        LinalgOp::HouseholderQrFactor => {
            let state = backend.householder_qr(inputs[0])?;
            Ok(vec![state.packed, state.coeff])
        }
        LinalgOp::HouseholderQrFromFactors => {
            let state = backend.householder_qr_from_factors(inputs[0], inputs[1])?;
            Ok(vec![state.packed, state.coeff])
        }
        LinalgOp::HouseholderQrAppend => {
            let state = backend.householder_qr_append(inputs[0], inputs[1], inputs[2])?;
            Ok(vec![state.packed, state.coeff])
        }
        LinalgOp::HouseholderQrR { gauge } => Ok(vec![backend.householder_qr_r(
            inputs[0],
            inputs[1],
            QrOptions { gauge },
        )?]),
        LinalgOp::HouseholderQrQColumns { start, end, gauge } => Ok(vec![backend
            .householder_qr_q_columns(inputs[0], inputs[1], start..end, QrOptions { gauge })?]),
        LinalgOp::HouseholderQrThinQ { gauge } => {
            let end = inputs[1].shape().first().copied().ok_or_else(|| {
                Error::rank_mismatch("tenferro-linalg.householder_qr_thin_q", 1, 0)
            })?;
            Ok(vec![backend.householder_qr_q_columns(
                inputs[0],
                inputs[1],
                0..end,
                QrOptions { gauge },
            )?])
        }
        LinalgOp::HouseholderQrAppendTangent => Ok(vec![backend.concatenate_read(
            &[
                TensorRead::from_tensor(inputs[0]),
                TensorRead::from_tensor(inputs[1]),
            ],
            1,
        )?]),
        LinalgOp::HouseholderQrSplitTangent { right } => {
            let config = householder_qr_split_config(
                inputs[0].shape(),
                inputs[1].shape(),
                inputs[2].shape(),
                right,
            )?;
            Ok(vec![
                backend.slice_read(TensorRead::from_tensor(inputs[0]), &config)?
            ])
        }
        LinalgOp::Eigh {
            derivative_eps,
            gauge,
            driver,
            batch_policy,
            uplo,
        } => Ok(backend
            .eigh_with_options(
                inputs[0],
                EighOptions {
                    derivative_eps,
                    gauge,
                    driver,
                    batch_policy,
                    uplo,
                },
            )?
            .into_outputs()),
        LinalgOp::EighVals { driver, .. } => {
            Ok(vec![backend.eigh_values_with_driver(inputs[0], driver)?])
        }
        LinalgOp::Eig { .. } => Ok(backend.eig(inputs[0])?.into_outputs()),
        LinalgOp::EigVals { .. } => Ok(vec![backend.eig_values(inputs[0])?]),
        LinalgOp::TriangularSolve {
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        } => Ok(vec![backend.triangular_solve(
            inputs[0],
            inputs[1],
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        )?]),
    }
}

/// Sign (or complex phase) of the determinant from an LU factorization.
///
/// The sign is built from the per-pivot signs rather than from the determinant
/// product, so it is magnitude-independent: a determinant whose product would
/// underflow or overflow still reports its mathematical sign. `Sign` maps an
/// exactly zero pivot to zero, so finite singular LU factors report zero sign
/// for both real and complex inputs, matching the existing eager composite.
fn signdet_from_lu_factor<B: LinalgBackend + ?Sized>(
    packed_lu: &Tensor,
    parity: &Tensor,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    let diag = backend.extract_diagonal_read(TensorRead::from_tensor(packed_lu), 0, 1)?;
    let sign_diag = backend.sign_read(TensorRead::from_tensor(&diag))?;
    let sign_u = backend.reduce_prod_read(TensorRead::from_tensor(&sign_diag), &[0])?;
    backend.mul_read(
        TensorRead::from_tensor(parity),
        TensorRead::from_tensor(&sign_u),
    )
}

fn logabsdet_from_lu_factor<B: LinalgBackend + ?Sized>(
    packed_lu: &Tensor,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    let diag = backend.extract_diagonal_read(TensorRead::from_tensor(packed_lu), 0, 1)?;
    let abs = backend.abs_read(TensorRead::from_tensor(&diag))?;
    let log = backend.log_read(TensorRead::from_tensor(&abs))?;
    backend.reduce_sum_read(TensorRead::from_tensor(&log), &[0])
}

fn require_matrix_meta(op: &'static str, shape: &[SymDim]) -> tenferro_tensor::Result<()> {
    if shape.len() < 2 {
        return Err(Error::rank_mismatch(op, 2, shape.len()));
    }
    Ok(())
}

fn matrix_meta_parts<'a>(
    op: &'static str,
    shape: &'a [SymDim],
) -> tenferro_tensor::Result<(SymDim, SymDim, &'a [SymDim])> {
    require_matrix_meta(op, shape)?;
    Ok((shape[0].clone(), shape[1].clone(), &shape[2..]))
}

fn lu_meta(dtype: DType, shape: &[SymDim]) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    let (m, n, batch) = matrix_meta_parts("tenferro-linalg.lu", shape)?;
    let k = m.clone().min(n.clone());
    Ok(vec![
        (dtype, matrix_shape(m.clone(), m, batch)),
        (dtype, matrix_shape(shape[0].clone(), k.clone(), batch)),
        (dtype, matrix_shape(k, n, batch)),
        (dtype, batch.to_vec()),
    ])
}

fn lu_factor_meta(
    dtype: DType,
    shape: &[SymDim],
) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    let (m, n, batch) = matrix_meta_parts("tenferro-linalg.lu_factor", shape)?;
    let k = m.min(n);
    Ok(vec![
        (dtype, shape.to_vec()),
        (DType::I32, vector_shape(k, batch)),
        (dtype, batch.to_vec()),
    ])
}

fn signdet_from_lu_factor_meta(
    input_dtype: DType,
    input_shape: &[SymDim],
    packed_shape: &[SymDim],
    parity_shape: &[SymDim],
) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
    let (_, _, batch) = matrix_meta_parts("tenferro-linalg.signdet_from_lu_factor", input_shape)?;
    require_matrix_meta(
        "tenferro-linalg.signdet_from_lu_factor_packed",
        packed_shape,
    )?;
    if parity_shape.len() != batch.len() {
        return Err(Error::rank_mismatch(
            "tenferro-linalg.signdet_from_lu_factor_parity",
            batch.len(),
            parity_shape.len(),
        ));
    }
    Ok((input_dtype, batch.to_vec()))
}

fn logabsdet_from_lu_factor_meta(
    input_dtype: DType,
    input_shape: &[SymDim],
    packed_shape: &[SymDim],
) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
    let (_, _, batch) = matrix_meta_parts("tenferro-linalg.logabsdet_from_lu_factor", input_shape)?;
    require_matrix_meta(
        "tenferro-linalg.logabsdet_from_lu_factor_packed",
        packed_shape,
    )?;
    Ok((singular_values_dtype(input_dtype), batch.to_vec()))
}

fn full_piv_lu_meta(
    dtype: DType,
    shape: &[SymDim],
) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    // `P (m x m)`, `L (m x k)`, `U (k x n)`, `Q (n x n)`, `k = min(m, n)`, then the parity.
    let (m, n, batch) = matrix_meta_parts("tenferro-linalg.full_piv_lu", shape)?;
    let k = m.clone().min(n.clone());
    Ok(vec![
        (dtype, matrix_shape(m.clone(), m.clone(), batch)),
        (dtype, matrix_shape(m, k.clone(), batch)),
        (dtype, matrix_shape(k, n.clone(), batch)),
        (dtype, matrix_shape(n.clone(), n, batch)),
        (singular_values_dtype(dtype), batch.to_vec()),
    ])
}

fn svd_meta(dtype: DType, shape: &[SymDim]) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    let (m, n, batch) = matrix_meta_parts("tenferro-linalg.svd", shape)?;
    let k = m.clone().min(n.clone());
    Ok(vec![
        (dtype, matrix_shape(m, k.clone(), batch)),
        (singular_values_dtype(dtype), vector_shape(k.clone(), batch)),
        (dtype, matrix_shape(k, n, batch)),
    ])
}

fn svd_full_meta(
    dtype: DType,
    shape: &[SymDim],
) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    let (m, n, batch) = matrix_meta_parts("tenferro-linalg.svd_full", shape)?;
    let k = m.clone().min(n.clone());
    Ok(vec![
        (dtype, matrix_shape(m.clone(), m, batch)),
        (singular_values_dtype(dtype), vector_shape(k, batch)),
        (dtype, matrix_shape(n.clone(), n, batch)),
    ])
}

fn svd_values_meta(
    dtype: DType,
    shape: &[SymDim],
) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
    let (m, n, batch) = matrix_meta_parts("tenferro-linalg.svd_values", shape)?;
    let k = m.min(n);
    Ok((singular_values_dtype(dtype), vector_shape(k, batch)))
}

fn qr_meta(dtype: DType, shape: &[SymDim]) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    let (m, n, batch) = matrix_meta_parts("tenferro-linalg.qr", shape)?;
    let k = m.clone().min(n.clone());
    Ok(vec![
        (dtype, matrix_shape(m, k.clone(), batch)),
        (dtype, matrix_shape(k, n, batch)),
    ])
}

fn rank_revealing_qr_meta(
    dtype: DType,
    shape: &[SymDim],
) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    let (m, n, batch) = matrix_meta_parts("tenferro-linalg.rank_revealing_qr", shape)?;
    let k = m.clone().min(n.clone());
    Ok(vec![
        (dtype, matrix_shape(m, k.clone(), batch)),
        (dtype, matrix_shape(k, n.clone(), batch)),
        (DType::I64, vector_shape(n, batch)),
        (DType::I64, batch.to_vec()),
    ])
}

fn require_householder_rank2(op: &'static str, shape: &[SymDim]) -> tenferro_tensor::Result<()> {
    if shape.len() != 2 {
        return Err(Error::rank_mismatch(op, 2, shape.len()));
    }
    Ok(())
}

fn householder_qr_factor_meta(
    dtype: DType,
    shape: &[SymDim],
) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    require_householder_rank2("tenferro-linalg.householder_qr", shape)?;
    let k = shape[0].clone().min(shape[1].clone());
    Ok(vec![(dtype, shape.to_vec()), (dtype, vec![k])])
}

fn householder_qr_from_factors_meta(
    dtypes: &[DType],
    shapes: &[&[SymDim]],
) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    const OP: &str = "tenferro-linalg.householder_qr_from_factors";
    require_householder_rank2(OP, shapes[0])?;
    require_householder_rank2(OP, shapes[1])?;
    if dtypes[0] != dtypes[1] {
        return Err(Error::dtype_mismatch(OP, dtypes[0], dtypes[1]));
    }
    require_static_extent_equal(OP, "q.cols/r.rows", &shapes[0][1], &shapes[1][0])?;
    if let (Some(q_cols), Some(q_rows), Some(r_cols)) = (
        shapes[0][1].constant_value(),
        shapes[0][0].constant_value(),
        shapes[1][1].constant_value(),
    ) && q_cols > q_rows.min(r_cols)
    {
        return Err(Error::invalid_argument(
            OP,
            "shape",
            "Q column count exceeds min(Q rows, R columns)",
        ));
    }
    let m = shapes[0][0].clone();
    let n = shapes[1][1].clone();
    let k = m.clone().min(n.clone());
    Ok(vec![(dtypes[0], vec![m, n]), (dtypes[0], vec![k])])
}

fn householder_qr_append_meta(
    dtypes: &[DType],
    shapes: &[&[SymDim]],
) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    const OP: &str = "tenferro-linalg.householder_qr_append";
    require_householder_state_meta(OP, dtypes, shapes[0], shapes[1])?;
    require_householder_rank2(OP, shapes[2])?;
    if dtypes[0] != dtypes[2] {
        return Err(Error::dtype_mismatch(OP, dtypes[0], dtypes[2]));
    }
    require_static_extent_equal(OP, "rows", &shapes[0][0], &shapes[2][0])?;
    let m = shapes[0][0].clone();
    let width = shapes[0][1].clone() + shapes[2][1].clone();
    let k = m.clone().min(width.clone());
    Ok(vec![(dtypes[0], vec![m, width]), (dtypes[0], vec![k])])
}

fn require_static_extent_equal(
    op: &'static str,
    field: &'static str,
    lhs: &SymDim,
    rhs: &SymDim,
) -> tenferro_tensor::Result<()> {
    if let (Some(lhs), Some(rhs)) = (lhs.constant_value(), rhs.constant_value())
        && lhs != rhs
    {
        return Err(Error::invalid_argument(
            op,
            field,
            format!("expected equal extents, got {lhs} and {rhs}"),
        ));
    }
    Ok(())
}

fn require_householder_state_meta(
    op: &'static str,
    dtypes: &[DType],
    packed: &[SymDim],
    coeff: &[SymDim],
) -> tenferro_tensor::Result<()> {
    require_householder_rank2(op, packed)?;
    if coeff.len() != 1 {
        return Err(Error::rank_mismatch(op, 1, coeff.len()));
    }
    if dtypes[0] != dtypes[1] {
        return Err(Error::dtype_mismatch(op, dtypes[0], dtypes[1]));
    }
    let expected = packed[0].clone().min(packed[1].clone());
    require_static_extent_equal(op, "coeff", &coeff[0], &expected)
}

fn householder_qr_r_meta(
    dtypes: &[DType],
    packed: &[SymDim],
    coeff: &[SymDim],
) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
    require_householder_state_meta("tenferro-linalg.householder_qr_r", dtypes, packed, coeff)?;
    Ok((dtypes[0], vec![coeff[0].clone(), packed[1].clone()]))
}

fn householder_qr_q_columns_meta(
    dtypes: &[DType],
    packed: &[SymDim],
    coeff: &[SymDim],
    start: usize,
    end: usize,
) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
    require_householder_state_meta(
        "tenferro-linalg.householder_qr_q_columns",
        dtypes,
        packed,
        coeff,
    )?;
    if start > end {
        return Err(Error::invalid_argument(
            "tenferro-linalg.householder_qr_q_columns",
            "range",
            format!("invalid Q-column range {start}..{end}"),
        ));
    }
    // The reachable width is full Q, not thin Q: columns `k..m` span the
    // orthogonal complement of the input's column space.
    if packed[0].constant_value().is_some_and(|rows| end > rows) {
        return Err(Error::invalid_argument(
            "tenferro-linalg.householder_qr_q_columns",
            "range",
            format!("Q-column range {start}..{end} exceeds full-Q width"),
        ));
    }
    Ok((
        dtypes[0],
        vec![packed[0].clone(), SymDim::from(end - start)],
    ))
}

fn householder_qr_thin_q_meta(
    dtypes: &[DType],
    packed: &[SymDim],
    coeff: &[SymDim],
) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
    require_householder_state_meta(
        "tenferro-linalg.householder_qr_thin_q",
        dtypes,
        packed,
        coeff,
    )?;
    Ok((dtypes[0], vec![packed[0].clone(), coeff[0].clone()]))
}

fn householder_qr_split_config(
    cotangent: &[usize],
    left: &[usize],
    right_shape: &[usize],
    take_right: bool,
) -> tenferro_tensor::Result<tenferro_tensor::SliceConfig> {
    const OP: &str = "tenferro-linalg.householder_qr_split_tangent";
    for shape in [cotangent, left, right_shape] {
        if shape.len() != 2 {
            return Err(Error::rank_mismatch(OP, 2, shape.len()));
        }
    }
    let total_width = left[1]
        .checked_add(right_shape[1])
        .ok_or_else(|| Error::invalid_argument(OP, "shape", "column range overflow"))?;
    if cotangent[0] != left[0] || cotangent[0] != right_shape[0] || cotangent[1] != total_width {
        return Err(Error::invalid_argument(
            OP,
            "shape",
            "cotangent shape does not match appended factors",
        ));
    }
    let selected = if take_right { right_shape } else { left };
    let start = if take_right { left[1] } else { 0 };
    let end = start
        .checked_add(selected[1])
        .ok_or_else(|| Error::invalid_argument(OP, "shape", "column range overflow"))?;
    Ok(tenferro_tensor::SliceConfig {
        starts: vec![0, start],
        limits: vec![selected[0], end],
        strides: vec![1, 1],
    })
}

fn householder_qr_append_tangent_meta(
    dtypes: &[DType],
    shapes: &[&[SymDim]],
) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
    const OP: &str = "tenferro-linalg.householder_qr_append_tangent";
    for shape in shapes {
        require_householder_rank2(OP, shape)?;
    }
    if dtypes.iter().any(|dtype| *dtype != dtypes[0]) {
        return Err(Error::dtype_mismatch(OP, dtypes[0], dtypes[1]));
    }
    require_static_extent_equal(OP, "rows", &shapes[0][0], &shapes[1][0])?;
    require_static_extent_equal(OP, "left tangent", &shapes[0][0], &shapes[2][0])?;
    require_static_extent_equal(OP, "right tangent", &shapes[1][0], &shapes[3][0])?;
    require_static_extent_equal(OP, "anchor rows", &shapes[2][0], &shapes[3][0])?;
    Ok((
        dtypes[0],
        vec![
            shapes[2][0].clone(),
            shapes[2][1].clone() + shapes[3][1].clone(),
        ],
    ))
}

fn householder_qr_split_tangent_meta(
    dtypes: &[DType],
    shapes: &[&[SymDim]],
    right: bool,
) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
    const OP: &str = "tenferro-linalg.householder_qr_split_tangent";
    for shape in shapes {
        require_householder_rank2(OP, shape)?;
    }
    if dtypes.iter().any(|dtype| *dtype != dtypes[0]) {
        return Err(Error::dtype_mismatch(OP, dtypes[0], dtypes[1]));
    }
    require_static_extent_equal(OP, "left rows", &shapes[0][0], &shapes[1][0])?;
    require_static_extent_equal(OP, "right rows", &shapes[0][0], &shapes[2][0])?;
    let expected_width = shapes[1][1].clone() + shapes[2][1].clone();
    require_static_extent_equal(OP, "width", &shapes[0][1], &expected_width)?;
    let selected = if right { shapes[2] } else { shapes[1] };
    Ok((dtypes[0], selected.to_vec()))
}

fn eigh_meta(dtype: DType, shape: &[SymDim]) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    let (n, _, batch) = matrix_meta_parts("tenferro-linalg.eigh", shape)?;
    Ok(vec![
        (singular_values_dtype(dtype), vector_shape(n.clone(), batch)),
        (dtype, matrix_shape(n.clone(), n, batch)),
    ])
}

fn eigh_values_meta(
    dtype: DType,
    shape: &[SymDim],
) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
    let (n, _, batch) = matrix_meta_parts("tenferro-linalg.eigh_values", shape)?;
    Ok((singular_values_dtype(dtype), vector_shape(n, batch)))
}

fn eig_meta(
    input_dtype: DType,
    shape: &[SymDim],
) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
    let dtype = eig_output_dtype(input_dtype);
    let (n, _, batch) = matrix_meta_parts("tenferro-linalg.eig", shape)?;
    Ok(vec![
        (dtype, vector_shape(n.clone(), batch)),
        (dtype, matrix_shape(n.clone(), n, batch)),
    ])
}

fn eig_values_meta(
    input_dtype: DType,
    shape: &[SymDim],
) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
    let dtype = eig_output_dtype(input_dtype);
    let (n, _, batch) = matrix_meta_parts("tenferro-linalg.eig_values", shape)?;
    Ok((dtype, vector_shape(n, batch)))
}

fn matrix_shape(rows: SymDim, cols: SymDim, batch: &[SymDim]) -> Vec<SymDim> {
    let mut shape = vec![rows, cols];
    shape.extend_from_slice(batch);
    shape
}

fn vector_shape(len: SymDim, batch: &[SymDim]) -> Vec<SymDim> {
    let mut shape = vec![len];
    shape.extend_from_slice(batch);
    shape
}

fn eig_output_dtype(dtype: DType) -> DType {
    match dtype {
        DType::F64 | DType::C64 => DType::C64,
        DType::F32 | DType::C32 => DType::C32,
        DType::I32 | DType::I64 | DType::Bool => DType::C64,
        // INVARIANT: linalg validates its input dtype before mapping outputs, so
        // an externally defined scalar never reaches this mapping.
        DType::External(_) => unreachable!("linalg validates its input dtype first"),
    }
}

fn singular_values_dtype(dtype: DType) -> DType {
    match dtype {
        DType::C64 => DType::F64,
        DType::C32 => DType::F32,
        DType::External(id) => {
            // Singular values of an externally defined scalar have no declared
            // dtype, so the mapping keeps the identity rather than guessing one.
            DType::External(id)
        }
        other => other,
    }
}

fn promote_dtypes(dtypes: &[DType]) -> DType {
    dtypes
        .iter()
        .copied()
        .reduce(tenferro_tensor::validate::promote_dtype)
        .unwrap_or(DType::F64)
}

fn hash_dtype(hasher: &mut dyn Hasher, dtype: DType) {
    let tag = match dtype {
        DType::F64 => 0,
        DType::F32 => 1,
        DType::I64 => 2,
        DType::C64 => 3,
        DType::C32 => 4,
        DType::I32 => 5,
        DType::Bool => 6,
        DType::External(id) => {
            // The cache key must distinguish two externally defined scalars, so it
            // carries the scalar's own identity rather than one shared code.
            // `Hash` needs a sized hasher, so the identity is folded into a
            // concrete one first. It is stable within a process, which is the
            // scope of this cache.
            let mut identity = std::collections::hash_map::DefaultHasher::new();
            Hash::hash(&id, &mut identity);
            hasher.write_u8(7);
            hasher.write_u64(identity.finish());
            return;
        }
    };
    hasher.write_u8(tag);
}

fn hash_svd_gauge(hasher: &mut dyn Hasher, gauge: SvdGauge) {
    let tag = match gauge {
        SvdGauge::Raw => 0,
        SvdGauge::CanonicalPivot => 1,
    };
    hasher.write_u8(tag);
}

fn hash_svd_driver(hasher: &mut dyn Hasher, driver: SvdDriver) {
    let tag = match driver {
        SvdDriver::Auto => 0,
        SvdDriver::Jacobi => 1,
        SvdDriver::QrBased => 2,
        SvdDriver::Polar => 3,
        SvdDriver::Fast => 4,
    };
    hasher.write_u8(tag);
}

fn hash_eigh_driver(hasher: &mut dyn Hasher, driver: EighDriver) {
    let tag = match driver {
        EighDriver::Auto => 0,
        EighDriver::DivideAndConquer => 1,
        EighDriver::Jacobi => 2,
    };
    hasher.write_u8(tag);
}

fn hash_eigh_batch_policy(hasher: &mut dyn Hasher, policy: EighBatchPolicy) {
    let tag = match policy {
        EighBatchPolicy::AllowPerMatrixFallback => 0,
        EighBatchPolicy::RequireBatched => 1,
    };
    hasher.write_u8(tag);
}

fn hash_uplo(hasher: &mut dyn Hasher, uplo: Uplo) {
    let tag = match uplo {
        Uplo::Lower => 0,
        Uplo::Upper => 1,
    };
    hasher.write_u8(tag);
}

fn hash_eigh_gauge(hasher: &mut dyn Hasher, gauge: EighGauge) {
    let tag = match gauge {
        EighGauge::Raw => 0,
        EighGauge::CanonicalPivot => 1,
    };
    hasher.write_u8(tag);
}

fn hash_qr_gauge(hasher: &mut dyn Hasher, gauge: QrGauge) {
    let tag = match gauge {
        QrGauge::Raw => 0,
        QrGauge::PositiveDiagonal => 1,
    };
    hasher.write_u8(tag);
}
