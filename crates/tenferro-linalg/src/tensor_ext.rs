//! Crate-internal concrete linear algebra bodies behind `LinalgOps` (#2552).
//!
//! Owned tensors use [`OwnedLinalg`] and borrowed reads use [`ReadLinalg`];
//! the public grammar forwards to one of them. All methods dispatch internally to the built-in
//! CPU/CUDA execution sessions through an erased `&mut dyn Engine`
//! (issue #1680 Phase 3); third-party [`LinalgBackend`] implementations
//! remain supported through the SPI trait, but the concrete op path is
//! built-in-session only.

use tenferro_cpu::with_cpu_engine;
#[cfg(feature = "cuda")]
use tenferro_gpu::cuda::raw::with_cuda_engine;
use tenferro_tensor::{
    CompareDir, ContractionScalar, DType, DotGeneralConfig, Engine, Placement, ScalarBinaryOp,
    ScalarOperandSide, Tensor, TensorRead, TensorWrite,
};

use crate::dtype::real_values_dtype;
use crate::lane;
use crate::options::{EighOptions, QrOptions, SvdOptions};
use crate::provider::with_linalg_backend;
use crate::provider::LinalgBackend;
use crate::validation::validate_square_matrix;
use crate::{
    FullPivLuTruncated, FullPivLuTruncation, RankRevealingQrOptions, RankRevealingQrResult,
};

/// Crate-internal bodies of the owned-tensor linalg entries; the public
/// grammar is `LinalgOps` (#2552), which forwards here.
pub(crate) trait OwnedLinalg {
    fn svd(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor)>;
    fn svdvals(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn svd_with_options(
        &self,
        options: SvdOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor)>;
    fn svd_full(
        &self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor)>;
    fn qr(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)>;

    fn householder_qr(
        &self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<crate::HouseholderQr<Tensor>>;

    fn qr_with_options(
        &self,
        options: QrOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor)>;
    fn rank_revealing_qr(
        &self,
        options: RankRevealingQrOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<RankRevealingQrResult<Tensor>>;
    fn lu(
        &self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor, Tensor)>;
    fn full_piv_lu(
        &self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor, Tensor, Tensor)>;
    fn full_piv_lu_solve(
        &self,
        b: &Tensor,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor>;
    fn solve(&self, b: &Tensor, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn cholesky(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn eigh(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)>;
    fn eigh_with_options(
        &self,
        options: EighOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor)>;
    fn eig(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)>;
    #[allow(clippy::too_many_arguments)]
    fn triangular_solve(
        &self,
        b: &Tensor,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor>;
    fn slogdet(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)>;
    fn det(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn inv(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn eigvalsh(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn eigvals(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn pinv(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn pinv_with_rtol(
        &self,
        rtol: f64,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor>;
    fn norm(
        &self,
        ord: Option<f64>,
        dim: Option<&[usize]>,
        keepdim: bool,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor>;
}

/// Crate-internal bodies of the borrowed-read linalg entries; the public
/// grammar is `LinalgOps` (#2552), which forwards here.
pub(crate) trait ReadLinalg {
    fn svd_read(
        self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor)>;
    fn svdvals_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn svd_with_options_read(
        self,
        options: SvdOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor)>;
    fn svd_full_read(
        self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor)>;
    fn qr_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)>;
    fn qr_with_options_read(
        self,
        options: QrOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor)>;
    fn rank_revealing_qr_read(
        self,
        options: RankRevealingQrOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<RankRevealingQrResult<Tensor>>;
    fn lu_read(
        self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor, Tensor)>;
    fn full_piv_lu_read(
        self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor, Tensor, Tensor)>;
    fn full_piv_lu_truncated_read(
        self,
        truncation: FullPivLuTruncation,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<FullPivLuTruncated<Tensor>>;
    fn full_piv_lu_solve_read(
        self,
        b: TensorRead<'_>,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor>;
    fn solve_read(
        self,
        b: TensorRead<'_>,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor>;
    fn solve_read_into(
        self,
        b: TensorRead<'_>,
        out: TensorWrite<'_>,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<()>
    where
        Self: Sized,
    {
        let _ = (self, b, out, session);
        Err(tenferro_tensor::Error::unsupported(
            "solve_read_into",
            "this tensor-read extension implementation does not accept borrowed solve targets",
        ))
    }
    fn cholesky_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn eigh_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)>;
    fn eigh_with_options_read(
        self,
        options: EighOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor)>;
    fn eig_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)>;
    #[allow(clippy::too_many_arguments)]
    fn triangular_solve_read(
        self,
        b: TensorRead<'_>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor>;
    fn slogdet_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)>;
    fn det_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn inv_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn eigvalsh_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn eigvals_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn pinv_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor>;
    fn pinv_with_rtol_read(
        self,
        rtol: f64,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor>;
    fn norm_read(
        self,
        ord: Option<f64>,
        dim: Option<&[usize]>,
        keepdim: bool,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor>;
}

impl OwnedLinalg for Tensor {
    fn svd(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor)> {
        if let Some(result) =
            lane::try_lane_svd(session, TensorRead::from_tensor(self), false, None)
        {
            return result;
        }
        with_linalg_backend(session, "svd", |backend| three(backend.svd(self)?, "svd"))
    }
    fn svdvals(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        if let Some(result) = lane::try_lane_svdvals(session, TensorRead::from_tensor(self)) {
            return result;
        }
        with_linalg_backend(session, "svdvals", |backend| backend.svd_values(self))
    }

    fn svd_with_options(
        &self,
        options: SvdOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor)> {
        if let Some(result) = lane::try_lane_svd(
            session,
            TensorRead::from_tensor(self),
            false,
            Some(("svd_with_options", options)),
        ) {
            return result;
        }
        with_linalg_backend(session, "svd_with_options", |backend| {
            three(backend.svd_with_options(self, options)?, "svd_with_options")
        })
    }
    fn svd_full(
        &self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor)> {
        if let Some(result) = lane::try_lane_svd(session, TensorRead::from_tensor(self), true, None)
        {
            return result;
        }
        with_linalg_backend(session, "svd_full", |backend| {
            three(backend.svd_full(self)?, "svd_full")
        })
    }
    fn qr(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)> {
        if let Some(result) = lane::try_lane_qr(session, TensorRead::from_tensor(self)) {
            return result;
        }
        with_linalg_backend(session, "qr", |backend| two(backend.qr(self)?, "qr"))
    }
    fn householder_qr(
        &self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<crate::HouseholderQr<Tensor>> {
        with_linalg_backend(session, "householder_qr", |backend| {
            backend
                .householder_qr(self)
                .map(crate::HouseholderQr::from_backend)
        })
    }
    fn qr_with_options(
        &self,
        options: QrOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor)> {
        with_linalg_backend(session, "qr_with_options", |backend| {
            two(backend.qr_with_options(self, options)?, "qr_with_options")
        })
    }
    fn rank_revealing_qr(
        &self,
        options: RankRevealingQrOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<RankRevealingQrResult<Tensor>> {
        with_linalg_backend(session, "rank_revealing_qr", |backend| {
            backend.rank_revealing_qr(self, options)
        })
    }
    fn lu(
        &self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor, Tensor)> {
        with_linalg_backend(session, "lu", |backend| four(backend.lu(self)?, "lu"))
    }
    fn full_piv_lu(
        &self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        with_linalg_backend(session, "full_piv_lu", |backend| {
            five(backend.full_piv_lu(self)?, "full_piv_lu")
        })
    }
    fn full_piv_lu_solve(
        &self,
        b: &Tensor,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "full_piv_lu_solve", |backend| {
            backend.full_piv_lu_solve(self, b, false)
        })
    }
    fn solve(&self, b: &Tensor, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "solve", |backend| backend.solve(self, b))
    }
    fn cholesky(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "cholesky", |backend| backend.cholesky(self))
    }
    fn eigh(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)> {
        if let Some(result) = lane::try_lane_eigh(session, TensorRead::from_tensor(self), None) {
            return result;
        }
        with_linalg_backend(session, "eigh", |backend| two(backend.eigh(self)?, "eigh"))
    }
    fn eigh_with_options(
        &self,
        options: EighOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor)> {
        if let Some(result) = lane::try_lane_eigh(
            session,
            TensorRead::from_tensor(self),
            Some(("eigh_with_options", options)),
        ) {
            return result;
        }
        with_linalg_backend(session, "eigh_with_options", |backend| {
            two(
                backend.eigh_with_options(self, options)?,
                "eigh_with_options",
            )
        })
    }
    fn eig(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)> {
        with_linalg_backend(session, "eig", |backend| two(backend.eig(self)?, "eig"))
    }
    fn triangular_solve(
        &self,
        b: &Tensor,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "triangular_solve", |backend| {
            backend.triangular_solve(self, b, left_side, lower, transpose_a, unit_diagonal)
        })
    }
    fn slogdet(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)> {
        validate_square_matrix("slogdet", self.shape())?;
        if self.shape()[0] == 0 && self.shape()[1] == 0 {
            return empty_square_slogdet_on(session, "slogdet", TensorRead::from_tensor(self));
        }
        with_linalg_backend(session, "slogdet", |backend| {
            slogdet_from_lu(four(backend.lu(self)?, "slogdet")?, backend)
        })
    }
    fn det(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        validate_square_matrix("det", self.shape())?;
        with_linalg_backend(session, "det", |backend| {
            det_impl(self.slogdet(backend)?, backend)
        })
    }
    fn inv(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "inv", |backend| inv_owned(self, backend))
    }
    fn eigvalsh(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        if let Some(result) = lane::try_lane_eigvalsh(session, TensorRead::from_tensor(self)) {
            return result;
        }
        with_linalg_backend(session, "eigvalsh", |backend| backend.eigh_values(self))
    }
    fn eigvals(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        if let Some(result) = lane::try_lane_eigvals(session, TensorRead::from_tensor(self)) {
            return result;
        }
        with_linalg_backend(session, "eigvals", |backend| backend.eig_values(self))
    }
    fn pinv(&self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "pinv", |backend| pinv_owned(self, None, backend))
    }
    fn pinv_with_rtol(
        &self,
        rtol: f64,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "pinv_with_rtol", |backend| {
            pinv_owned(self, Some(rtol), backend)
        })
    }
    fn norm(
        &self,
        ord: Option<f64>,
        dim: Option<&[usize]>,
        keepdim: bool,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "norm", |backend| {
            norm_from_read(TensorRead::from_tensor(self), ord, dim, keepdim, backend)
        })
    }
}

impl ReadLinalg for TensorRead<'_> {
    fn svd_read(
        self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor)> {
        if let Some(result) = lane::try_lane_svd(session, self.clone(), false, None) {
            return result;
        }
        with_linalg_backend(session, "svd_read", |backend| {
            three(backend.svd_read(self)?, "svd_read")
        })
    }
    fn svdvals_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        if let Some(result) = lane::try_lane_svdvals(session, self.clone()) {
            return result;
        }
        with_linalg_backend(session, "svdvals_read", |backend| {
            backend.svd_values_read(self)
        })
    }

    fn svd_with_options_read(
        self,
        options: SvdOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor)> {
        if let Some(result) = lane::try_lane_svd(
            session,
            self.clone(),
            false,
            Some(("svd_with_options_read", options)),
        ) {
            return result;
        }
        with_linalg_backend(session, "svd_with_options_read", |backend| {
            three(
                backend.svd_with_options_read(self, options)?,
                "svd_with_options_read",
            )
        })
    }
    fn svd_full_read(
        self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor)> {
        if let Some(result) = lane::try_lane_svd(session, self.clone(), true, None) {
            return result;
        }
        with_linalg_backend(session, "svd_full_read", |backend| {
            three(backend.svd_full_read(self)?, "svd_full_read")
        })
    }
    fn qr_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)> {
        if let Some(result) = lane::try_lane_qr(session, self.clone()) {
            return result;
        }
        with_linalg_backend(session, "qr_read", |backend| {
            two(backend.qr_read(self)?, "qr_read")
        })
    }
    fn qr_with_options_read(
        self,
        options: QrOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor)> {
        with_linalg_backend(session, "qr_with_options_read", |backend| {
            two(
                backend.qr_with_options_read(self, options)?,
                "qr_with_options_read",
            )
        })
    }
    fn rank_revealing_qr_read(
        self,
        options: RankRevealingQrOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<RankRevealingQrResult<Tensor>> {
        with_linalg_backend(session, "rank_revealing_qr_read", |backend| {
            backend.rank_revealing_qr_read(self, options)
        })
    }
    fn lu_read(
        self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor, Tensor)> {
        with_linalg_backend(session, "lu_read", |backend| {
            four(backend.lu_read(self)?, "lu_read")
        })
    }
    fn full_piv_lu_read(
        self,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        with_linalg_backend(session, "full_piv_lu_read", |backend| {
            five(backend.full_piv_lu_read(self)?, "full_piv_lu_read")
        })
    }
    fn full_piv_lu_truncated_read(
        self,
        truncation: FullPivLuTruncation,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<FullPivLuTruncated<Tensor>> {
        with_linalg_backend(session, "full_piv_lu_truncated_read", |backend| {
            backend.full_piv_lu_truncated_read(self, truncation)
        })
    }
    fn full_piv_lu_solve_read(
        self,
        b: TensorRead<'_>,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "full_piv_lu_solve_read", |backend| {
            crate::provider::full_piv_lu_solve_gathered(backend, self, b)
        })
    }
    fn solve_read(
        self,
        b: TensorRead<'_>,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "solve_read", |backend| backend.solve_read(self, b))
    }
    fn solve_read_into(
        self,
        b: TensorRead<'_>,
        out: TensorWrite<'_>,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<()> {
        with_linalg_backend(session, "solve_read_into", |backend| {
            backend.solve_read_into(self, b, out)
        })
    }
    fn cholesky_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "cholesky_read", |backend| {
            backend.cholesky_read(self)
        })
    }
    fn eigh_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)> {
        if let Some(result) = lane::try_lane_eigh(session, self.clone(), None) {
            return result;
        }
        with_linalg_backend(session, "eigh_read", |backend| {
            two(backend.eigh_read(self)?, "eigh_read")
        })
    }
    fn eigh_with_options_read(
        self,
        options: EighOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<(Tensor, Tensor)> {
        if let Some(result) = lane::try_lane_eigh(
            session,
            self.clone(),
            Some(("eigh_with_options_read", options)),
        ) {
            return result;
        }
        with_linalg_backend(session, "eigh_with_options_read", |backend| {
            two(
                backend.eigh_with_options_read(self, options)?,
                "eigh_with_options_read",
            )
        })
    }
    fn eig_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)> {
        with_linalg_backend(session, "eig_read", |backend| {
            two(backend.eig_read(self)?, "eig_read")
        })
    }
    fn triangular_solve_read(
        self,
        b: TensorRead<'_>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "triangular_solve_read", |backend| {
            backend.triangular_solve_read(self, b, left_side, lower, transpose_a, unit_diagonal)
        })
    }
    fn slogdet_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)> {
        validate_square_matrix("slogdet_read", self.shape())?;
        if self.shape()[0] == 0 && self.shape()[1] == 0 {
            return empty_square_slogdet_on(session, "slogdet_read", self);
        }
        with_linalg_backend(session, "slogdet_read", |backend| {
            slogdet_from_lu(four(backend.lu_read(self)?, "slogdet_read")?, backend)
        })
    }
    fn det_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        validate_square_matrix("det_read", self.shape())?;
        with_linalg_backend(session, "det_read", |backend| {
            det_impl(self.slogdet_read(backend)?, backend)
        })
    }
    fn inv_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "inv_read", |backend| inv_read(self, backend))
    }
    fn eigvalsh_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        if let Some(result) = lane::try_lane_eigvalsh(session, self.clone()) {
            return result;
        }
        with_linalg_backend(session, "eigvalsh_read", |backend| {
            backend.eigh_values_read(self)
        })
    }
    fn eigvals_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        if let Some(result) = lane::try_lane_eigvals(session, self.clone()) {
            return result;
        }
        with_linalg_backend(session, "eigvals_read", |backend| {
            backend.eig_values_read(self)
        })
    }
    fn pinv_read(self, session: &mut dyn Engine) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "pinv_read", |backend| {
            pinv_read(self, None, backend)
        })
    }
    fn pinv_with_rtol_read(
        self,
        rtol: f64,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "pinv_with_rtol_read", |backend| {
            pinv_read(self, Some(rtol), backend)
        })
    }
    fn norm_read(
        self,
        ord: Option<f64>,
        dim: Option<&[usize]>,
        keepdim: bool,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "norm_read", |backend| {
            norm_from_read(self, ord, dim, keepdim, backend)
        })
    }
}

/// The empty-determinant shortcut, taken after the backend's own input-residency boundary.
///
/// An empty square input needs no factorization, but it still crosses the same boundary the LU
/// route would: a host session narrows it to host once and reads the output shape and dtype from
/// that host view, and a device session applies the device-residency check. Neither copies or
/// factorizes the input.
fn empty_square_slogdet_on(
    session: &mut dyn Engine,
    op: &'static str,
    input: TensorRead<'_>,
) -> tenferro_tensor::Result<(Tensor, Tensor)> {
    if with_cpu_engine(session, |_| ()).is_some() {
        return with_cpu_engine(session, |exec| {
            let input = input.try_host(op)?;
            empty_square_slogdet(input.shape(), input.dtype(), exec as &mut dyn LinalgBackend)
        })
        .expect("marker probe matched a CPU execution session");
    }
    #[cfg(feature = "cuda")]
    if with_cuda_engine(session, |_| ()).is_some() {
        return with_cuda_engine(session, |backend| {
            crate::gpu::ensure_device_resident_read(backend, op, &input)?;
            empty_square_slogdet(
                input.shape(),
                input.dtype(),
                backend as &mut dyn LinalgBackend,
            )
        })
        .expect("marker probe matched a CUDA execution session");
    }
    Err(tenferro_tensor::Error::unsupported(
        op,
        "selected backend session does not expose a linalg execution capability",
    ))
}

fn two(
    out: impl Into<(Tensor, Tensor)>,
    _name: &'static str,
) -> tenferro_tensor::Result<(Tensor, Tensor)> {
    Ok(out.into())
}
fn three(
    out: impl Into<(Tensor, Tensor, Tensor)>,
    _name: &'static str,
) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor)> {
    Ok(out.into())
}
fn five(
    out: impl Into<(Tensor, Tensor, Tensor, Tensor, Tensor)>,
    _name: &'static str,
) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
    Ok(out.into())
}
fn four(
    out: impl Into<(Tensor, Tensor, Tensor, Tensor)>,
    _name: &'static str,
) -> tenferro_tensor::Result<(Tensor, Tensor, Tensor, Tensor)> {
    Ok(out.into())
}

// Composite implementations are kept below the surface adapters so every
// backend-visible operation remains explicit and testable.
fn slogdet_from_lu<B: LinalgBackend + ?Sized>(
    (_p, _l, u, parity): (Tensor, Tensor, Tensor, Tensor),
    backend: &mut B,
) -> tenferro_tensor::Result<(Tensor, Tensor)> {
    let diag = backend.extract_diagonal_read(TensorRead::from_tensor(&u), 0, 1)?;
    let sign = backend.sign_read(TensorRead::from_tensor(&diag))?;
    let sign_u = backend.reduce_prod_read(TensorRead::from_tensor(&sign), &[0])?;
    let sign = backend.mul_read(
        TensorRead::from_tensor(&parity),
        TensorRead::from_tensor(&sign_u),
    )?;
    let abs = backend.abs_read(TensorRead::from_tensor(&diag))?;
    let log = backend.log_read(TensorRead::from_tensor(&abs))?;
    let logabsdet = backend.reduce_sum_read(TensorRead::from_tensor(&log), &[0])?;
    Ok((sign, logabsdet))
}
fn det_impl<B: LinalgBackend + ?Sized>(
    (sign, logabsdet): (Tensor, Tensor),
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    let magnitude = backend.exp_read(TensorRead::from_tensor(&logabsdet))?;
    // Complex inputs yield a complex `sign` and a real `logabsdet`; `mul_read`
    // requires matching dtypes for batched (non-scalar) outputs, so cast the
    // real magnitude to `sign`'s dtype before multiplying.
    let magnitude = if magnitude.dtype() == sign.dtype() {
        magnitude
    } else {
        backend.convert_read(TensorRead::from_tensor(&magnitude), sign.dtype())?
    };
    backend.mul_read(
        TensorRead::from_tensor(&sign),
        TensorRead::from_tensor(&magnitude),
    )
}
fn inv_owned<B: LinalgBackend + ?Sized>(
    a: &Tensor,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    let eye = eye_like(a.dtype(), a.shape(), backend)?;
    backend.solve(a, &eye)
}
fn inv_read<B: LinalgBackend + ?Sized>(
    a: TensorRead<'_>,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    let eye = eye_like(a.dtype(), a.shape(), backend)?;
    backend.solve_read(a, TensorRead::from_tensor(&eye))
}
fn pinv_owned<B: LinalgBackend + ?Sized>(
    a: &Tensor,
    rtol: Option<f64>,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    ensure_float_or_complex("pinv", a.dtype())?;
    let rtol = crate::options::validate_pinv_rtol(
        rtol.unwrap_or_else(|| default_pinv_rtol(a.dtype(), a.shape())),
    )?;
    let outputs = three(backend.svd(a)?, "pinv")?;
    pinv_from_svd(outputs, rtol, backend)
}
fn pinv_read<B: LinalgBackend + ?Sized>(
    a: TensorRead<'_>,
    rtol: Option<f64>,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    ensure_float_or_complex("pinv", a.dtype())?;
    let rtol = crate::options::validate_pinv_rtol(
        rtol.unwrap_or_else(|| default_pinv_rtol(a.dtype(), a.shape())),
    )?;
    let outputs = three(backend.svd_read(a)?, "pinv_read")?;
    pinv_from_svd(outputs, rtol, backend)
}

/// Which rule the closing step of a composite puts on a host destination.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClosingStep {
    /// A solve: the destination carries the placement the CPU engine gives its results.
    Solve,
    /// A contraction: any host memory; on CUDA the dot destination admission runs first.
    Contraction,
    /// A copy of an allocated result: any host memory, and no dot destination admission on
    /// CUDA (the copy path serves destination views above the dot copy ABI's rank limit).
    Copy,
}

/// Checks a composite's destination before anything is computed: shape, dtype and writability,
/// storage overlap with the operands, and residency on the engine that will write it.
pub(crate) fn validate_composite_destination_metadata(
    op: &'static str,
    shape: &[usize],
    dtype: DType,
    inputs: &[TensorRead<'_>],
    out: &TensorWrite<'_>,
    expected_placement: Option<&Placement>,
) -> tenferro_tensor::Result<()> {
    if out.shape() != shape {
        return Err(tenferro_tensor::Error::shape_mismatch(
            op,
            shape.to_vec(),
            out.shape().to_vec(),
        ));
    }
    if out.dtype() != dtype {
        return Err(tenferro_tensor::Error::dtype_mismatch(
            op,
            dtype,
            out.dtype(),
        ));
    }
    if let Some(expected_placement) = expected_placement
        && out.as_read().placement() != expected_placement
    {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            "out",
            format!(
                "destination placement {:?} does not match input placement {:?}",
                out.as_read().placement(),
                expected_placement
            ),
        ));
    }
    out.ensure_writable(op)?;
    tenferro_tensor::backend::validate_read_into_destination(op, inputs, out)
}

pub(crate) fn validate_composite_destination(
    session: &mut dyn Engine,
    op: &'static str,
    shape: &[usize],
    dtype: DType,
    inputs: &[TensorRead<'_>],
    out: &TensorWrite<'_>,
    closing: ClosingStep,
) -> tenferro_tensor::Result<bool> {
    validate_composite_destination_metadata(op, shape, dtype, inputs, out, None)?;
    validate_destination_residency(session, op, out, closing)
}

/// Refuses a destination the closing step could not write on `session`, so that no factorization
/// runs first. Returns whether the closing contraction must stage its result into an owned
/// temporary: the CUDA contraction writes through a raw submission whose seal can fail after
/// cuTENSOR has already enqueued the write, so computing into a temporary and copying only after
/// the contraction succeeds keeps `out` untouched on every error path. A session without a linalg
/// capability is left to [`with_linalg_backend`].
pub(crate) fn validate_destination_residency(
    session: &mut dyn Engine,
    op: &'static str,
    out: &TensorWrite<'_>,
    closing: ClosingStep,
) -> tenferro_tensor::Result<bool> {
    #[cfg(feature = "cuda")]
    if let Some(checked) = with_cuda_engine(session, |backend| -> tenferro_tensor::Result<bool> {
        crate::gpu::ensure_device_resident_read(backend, op, &out.as_read())?;
        let stage_contraction = closing == ClosingStep::Contraction;
        if stage_contraction {
            backend.preflight_dot_destination(op, out)?;
        }
        Ok(stage_contraction)
    }) {
        return checked;
    }
    let out = out.as_read();
    if with_cpu_engine(session, |_| ()).is_some() {
        let placement = out.placement().clone();
        out.try_host(op)?;
        let expected = Placement::default();
        if closing == ClosingStep::Solve && placement != expected {
            return Err(tenferro_tensor::Error::invalid_argument(
                op,
                "out",
                format!(
                    "destination placement {placement:?} does not match result placement {expected:?}"
                ),
            ));
        }
    }
    Ok(false)
}

/// [`inv_read`] into a caller-owned destination: the solve against the identity writes `out`.
pub(crate) fn inv_read_into(
    a: TensorRead<'_>,
    out: TensorWrite<'_>,
    session: &mut dyn Engine,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "inv_into";
    ensure_float_or_complex(OP, a.dtype())?;
    validate_square_matrix(OP, a.shape())?;
    validate_composite_destination(
        session,
        OP,
        a.shape(),
        a.dtype(),
        std::slice::from_ref(&a),
        &out,
        ClosingStep::Solve,
    )?;
    with_linalg_backend(session, OP, |backend| {
        let eye = eye_like(a.dtype(), a.shape(), backend)?;
        backend.solve_read_into(a, TensorRead::from_tensor(&eye), out)
    })
}

/// [`pinv_read`] into a caller-owned destination: the closing contraction writes `out`.
pub(crate) fn pinv_read_into(
    a: TensorRead<'_>,
    rtol: Option<f64>,
    out: TensorWrite<'_>,
    session: &mut dyn Engine,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "pinv_into";
    ensure_float_or_complex(OP, a.dtype())?;
    let rtol = crate::options::validate_pinv_rtol(
        rtol.unwrap_or_else(|| default_pinv_rtol(a.dtype(), a.shape())),
    )?;
    if a.shape().len() < 2 {
        return Err(tenferro_tensor::Error::rank_mismatch(
            OP,
            2,
            a.shape().len(),
        ));
    }
    let mut shape = a.shape().to_vec();
    shape.swap(0, 1);
    let stage_contraction = validate_composite_destination(
        session,
        OP,
        &shape,
        a.dtype(),
        std::slice::from_ref(&a),
        &out,
        ClosingStep::Contraction,
    )?;
    with_linalg_backend(session, OP, |backend| {
        let outputs = three(backend.svd_read(a)?, OP)?;
        let (vs, uh) = pinv_factors_from_svd(outputs, rtol, backend)?;
        let config = matmul_trailing_batch_config(vs.shape().len());
        if stage_contraction {
            let result = backend.dot_general_read(
                TensorRead::from_tensor(&vs),
                TensorRead::from_tensor(&uh),
                &config,
            )?;
            backend.copy_read_into(TensorRead::from_tensor(&result), out)
        } else {
            backend.dot_general_read_into(
                TensorRead::from_tensor(&vs),
                TensorRead::from_tensor(&uh),
                &config,
                out,
            )
        }
    })
}
fn norm_from_read<B: LinalgBackend + ?Sized>(
    input: TensorRead<'_>,
    ord: Option<f64>,
    dim: Option<&[usize]>,
    keepdim: bool,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    ensure_float_or_complex("norm", input.dtype())?;
    let original_shape = input.shape().to_vec();
    let axes = dim.map_or_else(
        || (0..original_shape.len()).collect::<Vec<_>>(),
        <[usize]>::to_vec,
    );
    validate_axes("norm", original_shape.len(), &axes)?;
    if axes.is_empty() {
        // `dim = []` reduces over no axes, so each entry is normed on its own: the
        // elementwise modulus, with the shape unchanged and a complex input
        // answered in its real dtype. `ord = 0` takes the same route by the
        // chosen contract (#2636 item 2, owner decision A). The operand is read
        // where it lives, so a device tensor stays on its device.
        return backend.abs_read(input);
    }
    let reduced = if ord.is_none() && axes.len() == original_shape.len() {
        // Full Frobenius reduction: one fused `|x|^2` pass with no `abs`
        // temporary and no leading-axis layout copy. Every backend that owns
        // the norm surface implements the fused primitive.
        let squared = backend.norm_squared_read(input.clone())?;
        backend.sqrt_read(TensorRead::from_tensor(&squared))?
    } else if can_square_without_abs(input.dtype(), axes.len(), ord) {
        frobenius_norm_read(input.clone(), &axes, backend)?
    } else if axes.len() == 2 {
        matrix_norm(input, &axes, ord, backend)?
    } else {
        let abs = backend.abs_read(input)?;
        norm_over_axes(&abs, &axes, ord, backend)?
    };
    if !keepdim {
        return Ok(reduced);
    }
    let mut shape = original_shape;
    for &axis in &axes {
        shape[axis] = 1;
    }
    reshape(&reduced, &shape, backend)
}

/// Sign and log-absolute determinant of the empty `0 x 0` batch, whose
/// determinant is the empty product `1` and whose log-absolute determinant is
/// therefore `0`. The batch axes become the output shape.
fn empty_square_slogdet<B: LinalgBackend + ?Sized>(
    shape: &[usize],
    dtype: DType,
    backend: &mut B,
) -> tenferro_tensor::Result<(Tensor, Tensor)> {
    // `Tensor::full` also fills integer dtypes; the empty determinant is float or complex only.
    ensure_float_or_complex("slogdet", dtype)?;
    let batch_shape = &shape[2..];
    let sign_scalar = resident(Tensor::full(dtype, [0_usize; 0], 1.0)?, backend)?;
    let sign = broadcast(&sign_scalar, batch_shape, &[], backend)?;
    let log_scalar = resident(
        Tensor::full(real_values_dtype(dtype), [0_usize; 0], 0.0)?,
        backend,
    )?;
    let logabsdet = broadcast(&log_scalar, batch_shape, &[], backend)?;
    Ok((sign, logabsdet))
}

/// Make a freshly built host tensor resident on `backend`.
///
/// The composite helpers below build their internal constants on the host - a
/// ones scalar, a pseudoinverse threshold, a norm order - and a device backend
/// rejects a host tensor at the first operation that reads it; the caller has no
/// way to supply a replacement (#2147). This is the concrete-session counterpart
/// of the eager composites' `constant_from_host`: on a CPU backend it is a host
/// copy, and every constant here is rank-0 or a broadcast of one, so the copy is
/// a scalar.
fn resident<B: LinalgBackend + ?Sized>(
    tensor: Tensor,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    backend.upload_host_tensor(TensorRead::from_tensor(&tensor))
}

fn broadcast<B: LinalgBackend + ?Sized>(
    input: &Tensor,
    shape: &[usize],
    dims: &[usize],
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    if input.shape() == shape {
        return input.duplicate();
    }
    backend.broadcast_in_dim_read(TensorRead::from_tensor(input), shape, dims)
}

fn eye_like<B: LinalgBackend + ?Sized>(
    dtype: DType,
    shape: &[usize],
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    if shape.len() < 2 {
        return Err(tenferro_tensor::Error::rank_mismatch("inv", 2, shape.len()));
    }
    let mut diagonal_shape = vec![shape[0]];
    diagonal_shape.extend_from_slice(&shape[2..]);
    // The ones are filled from a host scalar the engine may keep resident (#2701).
    let diagonal =
        backend.fill_scalar(&diagonal_shape, ContractionScalar::from_f64(dtype, 1.0)?)?;
    backend.embed_diagonal_read(TensorRead::from_tensor(&diagonal), 0, 1)
}

pub(crate) fn ensure_float_or_complex(
    op: &'static str,
    dtype: DType,
) -> tenferro_tensor::Result<()> {
    match dtype {
        DType::F32 | DType::F64 | DType::C32 | DType::C64 => Ok(()),
        _ => Err(crate::error::unsupported_dtype(op, dtype)),
    }
}

fn can_square_without_abs(dtype: DType, axes_len: usize, ord: Option<f64>) -> bool {
    matches!(dtype, DType::F32 | DType::F64)
        && (ord.is_none() || (ord == Some(2.0) && axes_len != 2))
}

fn validate_axes(op: &'static str, rank: usize, axes: &[usize]) -> tenferro_tensor::Result<()> {
    tenferro_tensor::validate::validate_unique_axes(op, "dim", rank, axes)
}

fn default_pinv_rtol(dtype: DType, shape: &[usize]) -> f64 {
    let max_dim = shape
        .first()
        .copied()
        .unwrap_or(0)
        .max(shape.get(1).copied().unwrap_or(0));
    let eps = match dtype {
        DType::F32 | DType::C32 => f32::EPSILON as f64,
        DType::F64 | DType::C64 => f64::EPSILON,
        _ => 0.0,
    };
    eps * max_dim as f64
}

fn pinv_from_svd<B: LinalgBackend + ?Sized>(
    outputs: (Tensor, Tensor, Tensor),
    rtol: f64,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    let (vs, uh) = pinv_factors_from_svd(outputs, rtol, backend)?;
    matmul_preserve_trailing_batch(&vs, &uh, backend)
}

/// The factors `(v diag(s⁺), uᴴ)` whose product is the pseudoinverse.
fn pinv_factors_from_svd<B: LinalgBackend + ?Sized>(
    (u, s, vt): (Tensor, Tensor, Tensor),
    rtol: f64,
    backend: &mut B,
) -> tenferro_tensor::Result<(Tensor, Tensor)> {
    let abs_s = backend.abs_read(TensorRead::from_tensor(&s))?;
    let s_max = reduce_max(&abs_s, &[0], backend)?;
    // `s_max * rtol` with `rtol` a host scalar, so a device engine that keeps its scalars
    // resident does not upload it per call (#2701).
    let threshold = backend.binary_scalar_read(
        ScalarBinaryOp::Multiply,
        TensorRead::from_tensor(&s_max),
        ContractionScalar::from_f64(abs_s.dtype(), rtol)?,
        ScalarOperandSide::Right,
    )?;
    let threshold = broadcast_batch_scalar_to_leading_axis(&threshold, s.shape(), backend)?;
    let mask = {
        let mask = backend.compare_read(
            TensorRead::from_tensor(&abs_s),
            TensorRead::from_tensor(&threshold),
            &CompareDir::Gt,
        )?;
        backend.convert_read(TensorRead::from_tensor(&mask), s.dtype())?
    };
    let ones = backend.fill_scalar(s.shape(), ContractionScalar::from_f64(s.dtype(), 1.0)?)?;
    let neg_mask = backend.neg_read(TensorRead::from_tensor(&mask))?;
    let offset = binary_add(&ones, &neg_mask, backend)?;
    let denom = binary_add(&s, &offset, backend)?;
    let s_inv = backend.div_read(
        TensorRead::from_tensor(&mask),
        TensorRead::from_tensor(&denom),
    )?;
    let v = conjugate_transpose(&vt, backend)?;
    let uh = conjugate_transpose(&u, backend)?;
    // A complex input has real singular values, so `s_inv` is real while `v` is
    // complex, and `scale_matrix_columns` multiplies them through `binary_mul`,
    // which requires one dtype. Casting the real factor into the complex type is
    // exact (#2049).
    let s_inv = if s_inv.dtype() == v.dtype() {
        s_inv
    } else {
        backend.convert_read(TensorRead::from_tensor(&s_inv), v.dtype())?
    };
    let vs = scale_matrix_columns(&v, &s_inv, backend)?;
    Ok((vs, uh))
}

fn binary_add<B: LinalgBackend + ?Sized>(
    lhs: &Tensor,
    rhs: &Tensor,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    backend.add_read(TensorRead::from_tensor(lhs), TensorRead::from_tensor(rhs))
}

fn binary_mul<B: LinalgBackend + ?Sized>(
    lhs: &Tensor,
    rhs: &Tensor,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    backend.mul_read(TensorRead::from_tensor(lhs), TensorRead::from_tensor(rhs))
}

fn reduce_max<B: LinalgBackend + ?Sized>(
    input: &Tensor,
    axes: &[usize],
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    backend.reduce_max_read(TensorRead::from_tensor(input), axes)
}

fn reduce_sum<B: LinalgBackend + ?Sized>(
    input: &Tensor,
    axes: &[usize],
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    backend.reduce_sum_read(TensorRead::from_tensor(input), axes)
}

fn reduce_min<B: LinalgBackend + ?Sized>(
    input: &Tensor,
    axes: &[usize],
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    backend.reduce_min_read(TensorRead::from_tensor(input), axes)
}

fn reshape<B: LinalgBackend + ?Sized>(
    input: &Tensor,
    shape: &[usize],
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    backend.reshape_read(TensorRead::from_tensor(input), shape)
}

fn transpose<B: LinalgBackend + ?Sized>(
    input: &Tensor,
    perm: &[usize],
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    backend.transpose_read(TensorRead::from_tensor(input), perm)
}

fn broadcast_batch_scalar_to_leading_axis<B: LinalgBackend + ?Sized>(
    input: &Tensor,
    shape: &[usize],
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    let dims: Vec<usize> = (1..shape.len()).collect();
    broadcast(input, shape, &dims, backend)
}

fn conjugate_transpose<B: LinalgBackend + ?Sized>(
    input: &Tensor,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    let conj = backend.conj_read(TensorRead::from_tensor(input))?;
    let mut perm: Vec<usize> = (0..input.shape().len()).collect();
    perm.swap(0, 1);
    transpose(&conj, &perm, backend)
}

fn scale_matrix_columns<B: LinalgBackend + ?Sized>(
    matrix: &Tensor,
    scale: &Tensor,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    let mut scale_shape = vec![1, scale.shape()[0]];
    scale_shape.extend_from_slice(&matrix.shape()[2..]);
    let reshaped = reshape(scale, &scale_shape, backend)?;
    let dims: Vec<usize> = (0..matrix.shape().len()).collect();
    let expanded = broadcast(&reshaped, matrix.shape(), &dims, backend)?;
    binary_mul(matrix, &expanded, backend)
}

fn matmul_preserve_trailing_batch<B: Engine + ?Sized>(
    lhs: &Tensor,
    rhs: &Tensor,
    session: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    matmul_preserve_trailing_batch_read(lhs, TensorRead::from_tensor(rhs), session)
}

fn matmul_preserve_trailing_batch_read<B: Engine + ?Sized>(
    lhs: &Tensor,
    rhs: TensorRead<'_>,
    session: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    let config = matmul_trailing_batch_config(lhs.shape().len());
    session.dot_general_read(TensorRead::from_tensor(lhs), rhs, &config)
}

/// Matrix product over the two leading axes with every trailing axis of a rank-`rank` left
/// operand as a batch axis.
fn matmul_trailing_batch_config(rank: usize) -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: (2..rank).collect(),
        rhs_batch_dims: (2..rank).collect(),
    }
}

/// Compact Householder QR of a borrowed operand.
///
/// The backend factors a compact borrowed operand straight into its packed
/// state; only a non-compact operand is gathered first.
pub(crate) fn householder_qr_read(
    a: TensorRead<'_>,
    session: &mut dyn Engine,
) -> tenferro_tensor::Result<crate::HouseholderQr<Tensor>> {
    with_linalg_backend(session, "householder_qr", |backend| {
        backend
            .householder_qr_read(a)
            .map(crate::HouseholderQr::from_backend)
    })
}

/// Least squares `argmin_x |a x - b|` for a tall or square full-column-rank `a`.
///
/// The same composition the traced and eager `lstsq` build: thin QR `a = q r`,
/// then the triangular solve `r x = qᴴ b`. `a` is read like `qr_read` reads it;
/// `b` is read in place by the contraction.
pub(crate) fn lstsq_read(
    a: TensorRead<'_>,
    b: TensorRead<'_>,
    session: &mut dyn Engine,
) -> tenferro_tensor::Result<Tensor> {
    const OP: &str = "lstsq";
    validate_lstsq_operands(OP, &a, &b)?;
    with_linalg_backend(session, OP, |backend| {
        let (r, qh_b) = lstsq_triangular_system(OP, a, b, backend)?;
        backend.triangular_solve(&r, &qh_b, true, false, false, false)
    })
}

/// [`lstsq_read`] into a caller-owned destination: the closing triangular solve writes `out`.
pub(crate) fn lstsq_read_into(
    a: TensorRead<'_>,
    b: TensorRead<'_>,
    out: TensorWrite<'_>,
    session: &mut dyn Engine,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "lstsq_into";
    validate_lstsq_operands(OP, &a, &b)?;
    let mut shape = b.shape().to_vec();
    shape[0] = a.shape()[1];
    validate_composite_destination(
        session,
        OP,
        &shape,
        a.dtype(),
        &[a.clone(), b.clone()],
        &out,
        ClosingStep::Solve,
    )?;
    with_linalg_backend(session, OP, |backend| {
        let (r, qh_b) = lstsq_triangular_system(OP, a, b, backend)?;
        backend.triangular_solve_read_into(
            TensorRead::from_tensor(&r),
            TensorRead::from_tensor(&qh_b),
            true,
            false,
            false,
            false,
            out,
        )
    })
}

/// The triangular system `r x = qᴴ b` of the thin QR `a = q r`, as `(r, qᴴ b)`.
fn lstsq_triangular_system<B: LinalgBackend + ?Sized>(
    op: &'static str,
    a: TensorRead<'_>,
    b: TensorRead<'_>,
    backend: &mut B,
) -> tenferro_tensor::Result<(Tensor, Tensor)> {
    let (q, r) = two(backend.qr_read(a)?, op)?;
    let qh = conjugate_transpose(&q, backend)?;
    let qh_b = matmul_preserve_trailing_batch_read(&qh, b, backend)?;
    Ok((r, qh_b))
}

/// The dtype, rank and tall-or-square checks of `lstsq`, before any factorization.
fn validate_lstsq_operands(
    op: &'static str,
    a: &TensorRead<'_>,
    b: &TensorRead<'_>,
) -> tenferro_tensor::Result<()> {
    ensure_float_or_complex(op, a.dtype())?;
    for rank in [a.shape().len(), b.shape().len()] {
        if rank < 2 {
            return Err(tenferro_tensor::Error::rank_mismatch(op, 2, rank));
        }
    }
    let (m, n) = (a.shape()[0], a.shape()[1]);
    if m < n {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            "shape",
            format!(
                "lstsq requires a tall or square matrix (rows {m} >= cols {n}); \
                 underdetermined (wide) systems are not supported"
            ),
        ));
    }
    Ok(())
}

fn frobenius_norm<B: LinalgBackend + ?Sized>(
    abs: &Tensor,
    axes: &[usize],
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    let sum = backend.reduce_sum_squares_read(TensorRead::from_tensor(abs), axes)?;
    backend.sqrt_read(TensorRead::from_tensor(&sum))
}

fn frobenius_norm_read<B: LinalgBackend + ?Sized>(
    input: TensorRead<'_>,
    axes: &[usize],
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    let sum = backend.reduce_sum_squares_read(input, axes)?;
    backend.sqrt_read(TensorRead::from_tensor(&sum))
}

fn p_norm<B: LinalgBackend + ?Sized>(
    abs: &Tensor,
    axes: &[usize],
    p: f64,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    if !p.is_finite() || p == 0.0 {
        return Err(tenferro_tensor::Error::invalid_argument(
            "norm",
            "p",
            format!("p-norm order must be finite and nonzero, got {p}"),
        ));
    }
    if p == 2.0 {
        return frobenius_norm(abs, axes, backend);
    }
    let power = resident(Tensor::full(abs.dtype(), [0_usize; 0], p)?, backend)?;
    let powered = backend.pow_read(
        TensorRead::from_tensor(abs),
        TensorRead::from_tensor(&power),
    )?;
    let sum = reduce_sum(&powered, axes, backend)?;
    let inverse = resident(Tensor::full(abs.dtype(), [0_usize; 0], 1.0 / p)?, backend)?;
    backend.pow_read(
        TensorRead::from_tensor(&sum),
        TensorRead::from_tensor(&inverse),
    )
}

fn count_nonzero<B: LinalgBackend + ?Sized>(
    abs: &Tensor,
    axes: &[usize],
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    let zero = backend.fill_scalar(abs.shape(), ContractionScalar::from_f64(abs.dtype(), 0.0)?)?;
    // `ord = 0` counts `x != 0` (#2359). Equality with zero, then negated,
    // keeps NaN entries in the count: IEEE 754 makes `NaN > 0` false while
    // `NaN != 0` is true, so the former `Gt` mask dropped them.
    let is_zero = backend.compare_read(
        TensorRead::from_tensor(abs),
        TensorRead::from_tensor(&zero),
        &CompareDir::Eq,
    )?;
    let is_zero = backend.convert_read(TensorRead::from_tensor(&is_zero), abs.dtype())?;
    let ones = backend.fill_scalar(abs.shape(), ContractionScalar::from_f64(abs.dtype(), 1.0)?)?;
    let mask = backend.sub_read(
        TensorRead::from_tensor(&ones),
        TensorRead::from_tensor(&is_zero),
    )?;
    reduce_sum(&mask, axes, backend)
}

fn norm_over_axes<B: LinalgBackend + ?Sized>(
    abs: &Tensor,
    axes: &[usize],
    ord: Option<f64>,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    match ord {
        None => frobenius_norm(abs, axes, backend),
        Some(p) if p == f64::INFINITY => reduce_max(abs, axes, backend),
        Some(p) if p == f64::NEG_INFINITY => reduce_min(abs, axes, backend),
        Some(0.0) => count_nonzero(abs, axes, backend),
        Some(p) => p_norm(abs, axes, p, backend),
    }
}

fn abs_sum_or_fallback<T>(
    fused: tenferro_tensor::Result<T>,
    fallback: impl FnOnce() -> tenferro_tensor::Result<T>,
) -> tenferro_tensor::Result<T> {
    match fused {
        Ok(value) => Ok(value),
        Err(tenferro_tensor::Error::Unsupported {
            op: "reduce_abs_sum",
            ..
        }) => fallback(),
        Err(error) => Err(error),
    }
}

/// Matrix norm over two reduction axes.
///
/// `ord = 2` (largest singular value) and `ord = -2` (smallest singular value)
/// need an SVD; every other order is an elementwise reduction of `|input|`.
///
/// For `ord = ±2`, host inputs whose axes already lead are read in place
/// (#2636): a compact column-major owner is borrowed as `&Tensor`, and any
/// other host input on CPU goes through the SVD read hooks, so a rank-2 strided
/// view with non-negative strides is decomposed without a staging copy. A
/// batched or negative-stride view is gathered once by the provider, and a
/// non-leading axis order still stages through `move_axes_to_front`. For
/// `ord = 2` on a nonempty CPU matrix, SVD computes only singular values. A
/// numerical failure retries with the SVD that also computes singular vectors,
/// which is the route for `ord = -2`, empty inputs, and other backends.
/// Compiled-out CPU dtypes stay on the staged path and go through `svd` to keep
/// their established unsupported-operation error.
///
/// CUDA inputs go through `move_axes_to_front` (#2636 item 1). With leading
/// axes, `to_contiguous_read` makes a device-to-device staging copy before the
/// separate cuSOLVER work copy. SVD and reduction run on the device. Only the
/// solver's `info` status is read back. If such an input is passed to a CPU
/// engine, the staging call reports the refusal against `to_contiguous_read`
/// for leading axes or `transpose_read` for other axes.
fn matrix_norm<B: LinalgBackend + ?Sized>(
    input: TensorRead<'_>,
    axes: &[usize],
    ord: Option<f64>,
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    let identity_axes = axes.iter().enumerate().all(|(index, &axis)| index == axis);
    if matches!(ord, Some(2.0) | Some(-2.0)) {
        // The SVD hooks take `&Tensor` for a compact owned host input. Other
        // host inputs with leading matrix axes use the borrowed SVD hooks on
        // CPU, so a strided host view is read in place instead of staged.
        let host_leading_axes = identity_axes && input.is_host_memory();
        let borrowed = match input.as_tensor() {
            Some(tensor) if host_leading_axes && tensor.is_col_major_contiguous()? => Some(tensor),
            _ => None,
        };
        if host_leading_axes
            && borrowed.is_none()
            && crate::error::disabled_dtype_feature(|| input.dtype()).is_none()
            && with_cpu_engine(backend, |_| ()).is_some()
        {
            let singular_values = if ord == Some(2.0) && !input.shape().contains(&0) {
                match backend.svd_values_read(input.clone()) {
                    Ok(values) => values,
                    Err(error) if error.kind() == tenferro_tensor::ErrorKind::NumericalFailure => {
                        three(backend.svd_read(input.clone())?, "norm")?.1
                    }
                    Err(error) => return Err(error),
                }
            } else {
                three(backend.svd_read(input)?, "norm")?.1
            };
            return if ord == Some(2.0) {
                reduce_max(&singular_values, &[0], backend)
            } else {
                reduce_min(&singular_values, &[0], backend)
            };
        }
        let staged;
        let matrix = match borrowed {
            Some(tensor) => tensor,
            None => {
                staged = move_axes_to_front(input, axes, backend)?;
                &staged
            }
        };
        let singular_values = if ord == Some(2.0)
            && matrix.is_host_memory()
            && !matrix.shape().contains(&0)
            && with_cpu_engine(backend, |_| ()).is_some()
            && crate::error::disabled_dtype_feature(|| matrix.dtype()).is_none()
        {
            match backend.svd_values(matrix) {
                Ok(values) => values,
                Err(error) if error.kind() == tenferro_tensor::ErrorKind::NumericalFailure => {
                    three(backend.svd(matrix)?, "norm")?.1
                }
                Err(error) => return Err(error),
            }
        } else {
            three(backend.svd(matrix)?, "norm")?.1
        };
        return if ord == Some(2.0) {
            reduce_max(&singular_values, &[0], backend)
        } else {
            reduce_min(&singular_values, &[0], backend)
        };
    }

    // The 1/inf matrix norms need one axis sum of `|x|`, then the extreme over
    // the other axis. Prefer the fused absolute-sum hook so the absolute value
    // is folded into that reduction; backends without the hook keep the
    // `abs_read` + `reduce_sum` fallback (#3158).
    let sum_norm = match ord {
        Some(p) if p == f64::INFINITY => Some((1, true)),
        Some(p) if p == f64::NEG_INFINITY => Some((1, false)),
        Some(1.0) => Some((0, true)),
        Some(-1.0) => Some((0, false)),
        _ => None,
    };
    if let Some((axis, take_max)) = sum_norm {
        let staged;
        let source = if identity_axes {
            input
        } else {
            staged = move_axes_to_front(input, axes, backend)?;
            TensorRead::from_tensor(&staged)
        };
        let sums =
            abs_sum_or_fallback(backend.reduce_abs_sum_read(source.clone(), &[axis]), || {
                let abs = backend.abs_read(source)?;
                reduce_sum(&abs, &[axis], backend)
            })?;
        return if take_max {
            reduce_max(&sums, &[0], backend)
        } else {
            reduce_min(&sums, &[0], backend)
        };
    }

    // `abs_read` takes any read, so an identity axis order needs no staging copy.
    let abs = if identity_axes {
        backend.abs_read(input)?
    } else {
        let matrix = move_axes_to_front(input, axes, backend)?;
        backend.abs_read(TensorRead::from_tensor(&matrix))?
    };
    match ord {
        None => frobenius_norm(&abs, &[0, 1], backend),
        Some(0.0) => count_nonzero(&abs, &[0, 1], backend),
        Some(p) => p_norm(&abs, &[0, 1], p, backend),
    }
}

fn move_axes_to_front<B: LinalgBackend + ?Sized>(
    input: TensorRead<'_>,
    axes: &[usize],
    backend: &mut B,
) -> tenferro_tensor::Result<Tensor> {
    if axes.iter().enumerate().all(|(index, &axis)| index == axis) {
        return backend.to_contiguous_read(input);
    }
    let mut selected = vec![false; input.shape().len()];
    for &axis in axes {
        selected[axis] = true;
    }
    let mut perm = axes.to_vec();
    perm.extend(
        selected
            .iter()
            .enumerate()
            .filter_map(|(axis, selected)| (!selected).then_some(axis)),
    );
    backend.transpose_read(input, &perm)
}

#[cfg(test)]
mod tests;
