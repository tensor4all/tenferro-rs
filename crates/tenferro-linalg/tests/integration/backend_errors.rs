use std::error::Error as _;
use std::panic::{catch_unwind, AssertUnwindSafe};

use num_complex::{Complex32, Complex64};
use tenferro_linalg::provider::LinalgBackend;
use tenferro_linalg::{LinalgOps, QrOptions};
use tenferro_tensor::{
    BackendStorageHandle, CompareDir, DType, DotGeneralConfig, ElementwiseReadOp, Engine, Error,
    ErrorKind, GatherConfig, MemoryKind, PadConfig, Placement, ScatterConfig, SliceConfig,
    StorageBuffer, Tensor, TensorAnalytic, TensorBuffer, TensorDeviceTransfer, TensorDot,
    TensorElementwise, TensorFusion, TensorIndexing, TensorRead, TensorReduction, TensorStructural,
    TensorView, TensorWrite, TypedTensor, TypedTensorView, ValidationError,
};

use super::support;

fn f64_tensor(shape: Vec<usize>, data: Vec<f64>) -> Tensor {
    Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(shape, data).unwrap())
}

fn f32_tensor(shape: Vec<usize>, data: Vec<f32>) -> Tensor {
    Tensor::from_typed::<f32>(TypedTensor::from_vec_col_major(shape, data).unwrap())
}

fn c64_tensor(shape: Vec<usize>, data: Vec<Complex64>) -> Tensor {
    Tensor::from_typed::<tenferro_tensor::Complex64>(
        TypedTensor::from_vec_col_major(shape, data).unwrap(),
    )
}

fn c32_tensor(shape: Vec<usize>, data: Vec<Complex32>) -> Tensor {
    Tensor::from_typed::<tenferro_tensor::Complex32>(
        TypedTensor::from_vec_col_major(shape, data).unwrap(),
    )
}

fn i32_tensor(shape: Vec<usize>, data: Vec<i32>) -> Tensor {
    Tensor::from_typed::<i32>(TypedTensor::from_vec_col_major(shape, data).unwrap())
}

fn f64_values(tensor: &Tensor) -> Vec<f64> {
    tensor
        .as_typed::<f64>()
        .expect("the dtype guard selects this arm")
        .host_data()
        .unwrap()
        .to_vec()
}

fn c64_values(tensor: &Tensor) -> Vec<Complex64> {
    tensor
        .as_typed::<Complex64>()
        .expect("the dtype guard selects this arm")
        .host_data()
        .unwrap()
        .to_vec()
}

fn opaque_backend_placement() -> Placement {
    Placement {
        memory_kind: MemoryKind::Device,
        device: None,
        cpu_affinity: None,
    }
}

fn backend_f64_tensor(shape: Vec<usize>, handle_id: u64) -> Tensor {
    let len = shape.iter().product();
    Tensor::from_typed::<f64>(
        TypedTensor::<f64>::from_buffer_col_major(
            shape,
            StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(
                handle_id, len,
            ))),
            opaque_backend_placement(),
        )
        .unwrap(),
    )
}

fn assert_backend_download_error<T>(result: tenferro_tensor::Result<T>, expected_op: &'static str) {
    let err = match result {
        Ok(_) => panic!("expected {expected_op} to reject backend buffer"),
        Err(err) => err,
    };

    assert!(matches!(
        err,
        Error::RuntimeState {
            op,
            ref message,
        } if op == expected_op && message.contains("download")
    ));
}

fn assert_no_panic_backend_download_error<T>(
    expected_op: &'static str,
    f: impl FnOnce() -> tenferro_tensor::Result<T>,
) {
    let result = catch_unwind(AssertUnwindSafe(f));

    assert!(
        result.is_ok(),
        "{expected_op} should return Err for backend buffers, not panic"
    );
    assert_backend_download_error(result.unwrap(), expected_op);
}

struct DefaultOnlyLinalgBackend<const FORWARD: bool = false> {
    eig_values_result: Option<Tensor>,
    eig_values_calls: usize,
    inner: Option<tenferro_cpu::CpuEngine>,
}

macro_rules! panic_backend_methods {
    ($($name:ident($($arg:ident : $argty:ty),*) -> $ret:ty;)+) => {
        $(
            fn $name(&mut self, $($arg: $argty),*) -> $ret {
                $(let _ = &$arg;)*
                panic!(concat!(stringify!($name), " should not be called by this test"))
            }
        )+
    };
}

impl<const FORWARD: bool> TensorElementwise for DefaultOnlyLinalgBackend<FORWARD> {
    fn elementwise_read_into(
        &mut self,
        op: ElementwiseReadOp,
        inputs: &[TensorRead<'_>],
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        let _ = (op, inputs, out);
        panic!("elementwise_read_into should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn add_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("add", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("add", rhs)?;
        panic!("add should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn sub_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("sub", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("sub", rhs)?;
        panic!("sub should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn mul_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("mul", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("mul", rhs)?;
        panic!("mul should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn neg_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("neg", input)?;
        panic!("neg should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn conj_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("conj", input)?;
        panic!("conj should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn div_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("div", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("div", rhs)?;
        panic!("div should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn abs_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("abs", input)?;
        panic!("abs should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn sign_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("sign", input)?;
        panic!("sign should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn maximum_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("maximum", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("maximum", rhs)?;
        panic!("maximum should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn minimum_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("minimum", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("minimum", rhs)?;
        panic!("minimum should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn compare_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        dir: &CompareDir,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("compare", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("compare", rhs)?;
        let _ = dir;
        panic!("compare should not be called in this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn select_read(
        &mut self,
        pred: TensorRead<'_>,
        on_true: TensorRead<'_>,
        on_false: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("select", pred)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("select", on_true)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("select", on_false)?;
        panic!("select should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn clamp_read(
        &mut self,
        input: TensorRead<'_>,
        lower: TensorRead<'_>,
        upper: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("clamp", input)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("clamp", lower)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("clamp", upper)?;
        panic!("clamp should not be called in this test")
    }
}

impl<const FORWARD: bool> TensorAnalytic for DefaultOnlyLinalgBackend<FORWARD> {
    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn exp_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("exp", input)?;
        panic!("exp should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn log_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("log", input)?;
        panic!("log should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn sin_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("sin", input)?;
        panic!("sin should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn cos_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("cos", input)?;
        panic!("cos should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn tanh_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("tanh", input)?;
        panic!("tanh should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn sqrt_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("sqrt", input)?;
        panic!("sqrt should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn rsqrt_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("rsqrt", input)?;
        panic!("rsqrt should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn pow_read(
        &mut self,
        lhs: tenferro_tensor::TensorRead<'_>,
        rhs: tenferro_tensor::TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("pow", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("pow", rhs)?;
        panic!("pow should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn expm1_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("expm1", input)?;
        panic!("expm1 should not be called by this test")
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn log1p_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("log1p", input)?;
        panic!("log1p should not be called by this test")
    }

    fn erf_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("erf", input)?;
        panic!("erf should not be called by this test")
    }

    fn erfc_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("erfc", input)?;
        panic!("erfc should not be called by this test")
    }

    fn xlogy_read(
        &mut self,
        lhs: tenferro_tensor::TensorRead<'_>,
        rhs: tenferro_tensor::TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("xlogy", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("xlogy", rhs)?;
        panic!("xlogy should not be called by this test")
    }
}

impl<const FORWARD: bool> TensorStructural for DefaultOnlyLinalgBackend<FORWARD> {
    panic_backend_methods! {
        cast_read(input: TensorRead<'_>, to: DType) -> tenferro_tensor::Result<Tensor>;
        extract_diagonal_read(input: TensorRead<'_>, axis_a: usize, axis_b: usize) -> tenferro_tensor::Result<Tensor>;
        embed_diagonal_read(input: TensorRead<'_>, axis_a: usize, axis_b: usize) -> tenferro_tensor::Result<Tensor>;
        tril_read(input: TensorRead<'_>, k: i64) -> tenferro_tensor::Result<Tensor>;
        triu_read(input: TensorRead<'_>, k: i64) -> tenferro_tensor::Result<Tensor>;
    }

    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly rather than
    // forwarding a view, which would widen the accepted input surface.
    fn transpose_read(
        &mut self,
        input: TensorRead<'_>,
        perm: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("transpose", input)?;
        let _ = perm;
        panic!("transpose should not be called in this test")
    }

    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly rather than
    // forwarding a view, which would widen the accepted input surface.
    fn reshape_read(
        &mut self,
        input: TensorRead<'_>,
        shape: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("reshape", input)?;
        let _ = shape;
        panic!("reshape should not be called in this test")
    }

    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly rather than
    // forwarding a view, which would widen the accepted input surface.
    fn broadcast_in_dim_read(
        &mut self,
        input: TensorRead<'_>,
        shape: &[usize],
        dims: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("broadcast_in_dim", input)?;
        let _ = (shape, dims);
        panic!("broadcast_in_dim should not be called in this test")
    }

    fn copy_read_into(
        &mut self,
        src: TensorRead<'_>,
        dst: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        let Some(src) = src.as_tensor().and_then(|tensor| tensor.as_typed::<f64>()) else {
            panic!("the default solve_read_into test uses an owned f64 source")
        };
        let TensorWrite::Tensor(dst) = dst else {
            panic!("the default solve_read_into test uses an owned f64 destination")
        };
        let Some(dst) = dst.as_typed_mut::<f64>() else {
            panic!("the default solve_read_into test uses an owned f64 destination")
        };
        dst.host_data_mut()?.copy_from_slice(src.host_data()?);
        Ok(())
    }
}

impl<const FORWARD: bool> TensorReduction for DefaultOnlyLinalgBackend<FORWARD> {
    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly.
    fn reduce_sum_read(
        &mut self,
        input: TensorRead<'_>,
        axes: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("reduce_sum", input)?;
        let _ = axes;
        panic!("reduce_sum should not be called in this test")
    }

    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly.
    fn reduce_prod_read(
        &mut self,
        input: TensorRead<'_>,
        axes: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("reduce_prod", input)?;
        let _ = axes;
        panic!("reduce_prod should not be called in this test")
    }

    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly.
    fn reduce_max_read(
        &mut self,
        input: TensorRead<'_>,
        axes: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("reduce_max", input)?;
        let _ = axes;
        panic!("reduce_max should not be called in this test")
    }

    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly.
    fn reduce_min_read(
        &mut self,
        input: TensorRead<'_>,
        axes: &[usize],
    ) -> tenferro_tensor::Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("reduce_min", input)?;
        let _ = axes;
        panic!("reduce_min should not be called in this test")
    }
}

impl<const FORWARD: bool> TensorIndexing for DefaultOnlyLinalgBackend<FORWARD> {
    panic_backend_methods! {
        gather_read(operand: TensorRead<'_>, start_indices: TensorRead<'_>, config: &GatherConfig) -> tenferro_tensor::Result<Tensor>;
        scatter_read(operand: TensorRead<'_>, scatter_indices: TensorRead<'_>, updates: TensorRead<'_>, config: &ScatterConfig) -> tenferro_tensor::Result<Tensor>;
        slice_read(input: TensorRead<'_>, config: &SliceConfig) -> tenferro_tensor::Result<Tensor>;
        dynamic_slice_read(input: TensorRead<'_>, starts: TensorRead<'_>, slice_sizes: &[usize]) -> tenferro_tensor::Result<Tensor>;
        dynamic_update_slice_read(operand: TensorRead<'_>, update: TensorRead<'_>, starts: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        pad_read(input: TensorRead<'_>, config: &PadConfig) -> tenferro_tensor::Result<Tensor>;
        concatenate_read(inputs: &[TensorRead<'_>], axis: usize) -> tenferro_tensor::Result<Tensor>;
        reverse_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
    }
}

impl<const FORWARD: bool> TensorDot for DefaultOnlyLinalgBackend<FORWARD> {
    // The previous read-half default delegated an owned pair to the one-shot
    // method and materialized borrowed views through to_contiguous_read before
    // contracting. Reproduce that exactly rather than forwarding a view.
    fn dot_general_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        _config: &DotGeneralConfig,
    ) -> tenferro_tensor::Result<Tensor> {
        match (lhs.as_tensor(), rhs.as_tensor()) {
            (Some(_), Some(_)) => panic!("dot_general should not be called by this test"),
            _ => {
                let _ = self.to_contiguous_read(lhs)?;
                let _ = self.to_contiguous_read(rhs)?;
                panic!("dot_general should not be called by this test")
            }
        }
    }
}

impl<const FORWARD: bool> TensorFusion for DefaultOnlyLinalgBackend<FORWARD> {}
impl<const FORWARD: bool> TensorBuffer for DefaultOnlyLinalgBackend<FORWARD> {}
impl<const FORWARD: bool> TensorDeviceTransfer for DefaultOnlyLinalgBackend<FORWARD> {
    fn download_to_host(&mut self, _tensor: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        Err(Error::unsupported(
            "DefaultOnlyLinalgBackend::download_to_host",
            "test backend does not transfer tensors",
        ))
    }

    fn upload_host_tensor(&mut self, _tensor: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        Err(Error::unsupported(
            "DefaultOnlyLinalgBackend::upload_host_tensor",
            "test backend does not transfer tensors",
        ))
    }
}
impl<const FORWARD: bool> tenferro_tensor::SessionCachedDot for DefaultOnlyLinalgBackend<FORWARD> {}

impl<const FORWARD: bool> Engine for DefaultOnlyLinalgBackend<FORWARD> {}

impl LinalgBackend for DefaultOnlyLinalgBackend<false> {
    panic_backend_methods! {
        cholesky(input: &Tensor) -> tenferro_tensor::Result<Tensor>;
        triangular_solve(a: &Tensor, b: &Tensor, left_side: bool, lower: bool, transpose_a: bool, unit_diagonal: bool) -> tenferro_tensor::Result<Tensor>;
        lu(input: &Tensor) -> tenferro_tensor::Result<tenferro_linalg::Lu<Tensor>>;
        full_piv_lu(input: &Tensor) -> tenferro_tensor::Result<tenferro_linalg::FullPivLu<Tensor>>;
        full_piv_lu_solve(a: &Tensor, b: &Tensor, transpose_a: bool) -> tenferro_tensor::Result<Tensor>;
        svd(input: &Tensor) -> tenferro_tensor::Result<tenferro_linalg::Svd<Tensor>>;
        qr(input: &Tensor) -> tenferro_tensor::Result<tenferro_linalg::Qr<Tensor>>;
        eigh(input: &Tensor) -> tenferro_tensor::Result<tenferro_linalg::Eigh<Tensor>>;
        eig(input: &Tensor) -> tenferro_tensor::Result<tenferro_linalg::Eig<Tensor>>;
        solve(a: &Tensor, b: &Tensor) -> tenferro_tensor::Result<Tensor>;
    }

    fn solve_read(
        &mut self,
        _a: TensorRead<'_>,
        b: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        Ok(Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(b.shape().to_vec(), vec![2.0, 3.0]).unwrap(),
        ))
    }

    fn eig_values(&mut self, _input: &Tensor) -> tenferro_tensor::Result<Tensor> {
        self.eig_values_calls += 1;
        Ok(self
            .eig_values_result
            .take()
            .expect("eig_values result configured by the test"))
    }
}

/// The same SPI-only backend with its linalg methods forwarded to a CPU engine, so that the
/// portable `*_read_into` defaults of `LinalgBackend` run end to end (#2770).
impl DefaultOnlyLinalgBackend<true> {
    fn cpu(&mut self) -> &mut tenferro_cpu::CpuEngine {
        self.inner
            .as_mut()
            .expect("the forwarding backend owns a CPU engine")
    }
}

impl LinalgBackend for DefaultOnlyLinalgBackend<true> {
    fn cholesky(&mut self, input: &Tensor) -> tenferro_tensor::Result<Tensor> {
        LinalgBackend::cholesky(self.cpu(), input)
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
        LinalgBackend::triangular_solve(
            self.cpu(),
            a,
            b,
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        )
    }
    fn lu(&mut self, input: &Tensor) -> tenferro_tensor::Result<tenferro_linalg::Lu<Tensor>> {
        LinalgBackend::lu(self.cpu(), input)
    }
    fn full_piv_lu(
        &mut self,
        input: &Tensor,
    ) -> tenferro_tensor::Result<tenferro_linalg::FullPivLu<Tensor>> {
        LinalgBackend::full_piv_lu(self.cpu(), input)
    }
    fn full_piv_lu_solve(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        transpose_a: bool,
    ) -> tenferro_tensor::Result<Tensor> {
        LinalgBackend::full_piv_lu_solve(self.cpu(), a, b, transpose_a)
    }
    fn svd(&mut self, input: &Tensor) -> tenferro_tensor::Result<tenferro_linalg::Svd<Tensor>> {
        LinalgBackend::svd(self.cpu(), input)
    }
    fn qr(&mut self, input: &Tensor) -> tenferro_tensor::Result<tenferro_linalg::Qr<Tensor>> {
        LinalgBackend::qr(self.cpu(), input)
    }
    fn eigh(&mut self, input: &Tensor) -> tenferro_tensor::Result<tenferro_linalg::Eigh<Tensor>> {
        LinalgBackend::eigh(self.cpu(), input)
    }
    fn eig(&mut self, input: &Tensor) -> tenferro_tensor::Result<tenferro_linalg::Eig<Tensor>> {
        LinalgBackend::eig(self.cpu(), input)
    }
    fn solve(&mut self, a: &Tensor, b: &Tensor) -> tenferro_tensor::Result<Tensor> {
        LinalgBackend::solve(self.cpu(), a, b)
    }

    fn lu_factor(
        &mut self,
        input: &Tensor,
    ) -> tenferro_tensor::Result<tenferro_linalg::LuFactor<Tensor>> {
        LinalgBackend::lu_factor(self.cpu(), input)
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
        LinalgBackend::lu_solve_prepared(
            self.cpu(),
            a,
            packed_lu,
            pivots,
            b,
            transpose_a,
            conjugate_a,
        )
    }

    fn cholesky_read(&mut self, input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        LinalgBackend::cholesky_read(self.cpu(), input)
    }
    fn eigh_with_options_read(
        &mut self,
        input: TensorRead<'_>,
        options: tenferro_linalg::EighOptions,
    ) -> tenferro_tensor::Result<tenferro_linalg::Eigh<Tensor>> {
        LinalgBackend::eigh_with_options_read(self.cpu(), input, options)
    }
    fn eigh_values_with_driver_read(
        &mut self,
        input: TensorRead<'_>,
        driver: tenferro_linalg::EighDriver,
    ) -> tenferro_tensor::Result<Tensor> {
        LinalgBackend::eigh_values_with_driver_read(self.cpu(), input, driver)
    }
    fn svd_read(
        &mut self,
        input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<tenferro_linalg::Svd<Tensor>> {
        LinalgBackend::svd_read(self.cpu(), input)
    }
    fn svd_with_options_read(
        &mut self,
        input: TensorRead<'_>,
        options: tenferro_linalg::SvdOptions,
    ) -> tenferro_tensor::Result<tenferro_linalg::Svd<Tensor>> {
        LinalgBackend::svd_with_options_read(self.cpu(), input, options)
    }
    fn svd_full_read(
        &mut self,
        input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<tenferro_linalg::Svd<Tensor>> {
        LinalgBackend::svd_full_read(self.cpu(), input)
    }
    fn svd_values_with_driver_read(
        &mut self,
        input: TensorRead<'_>,
        driver: tenferro_linalg::SvdDriver,
    ) -> tenferro_tensor::Result<Tensor> {
        LinalgBackend::svd_values_with_driver_read(self.cpu(), input, driver)
    }
    fn qr_with_options_read(
        &mut self,
        input: TensorRead<'_>,
        options: QrOptions,
    ) -> tenferro_tensor::Result<tenferro_linalg::Qr<Tensor>> {
        LinalgBackend::qr_with_options_read(self.cpu(), input, options)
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
        LinalgBackend::triangular_solve_read(
            self.cpu(),
            a,
            b,
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        )
    }
    fn solve_read(
        &mut self,
        a: TensorRead<'_>,
        b: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        LinalgBackend::solve_read(self.cpu(), a, b)
    }
}

/// A backend that implements only the allocating entries gets every `*_read_into` from the
/// portable defaults: compute, validate every destination, then copy.
#[test]
fn portable_read_into_defaults_write_what_the_allocating_entries_return() {
    use tenferro_linalg::{
        Eigh, EighDriver, EighOptions, Qr, Svd, SvdDriver, SvdOptions, SvdShape,
    };

    let mut backend = DefaultOnlyLinalgBackend::<true> {
        eig_values_result: None,
        eig_values_calls: 0,
        inner: Some(tenferro_cpu::CpuEngine::serial()),
    };
    let nan = |shape: &[usize]| {
        let len = shape.iter().product();
        f64_tensor(shape.to_vec(), vec![f64::NAN; len])
    };
    let spd = f64_tensor(
        vec![3, 3],
        vec![4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0],
    );
    let tall = f64_tensor(vec![3, 2], vec![1.0, 2.0, 0.5, -1.0, 0.25, 3.0]);
    let rhs = f64_tensor(vec![3, 2], vec![1.0, -2.0, 3.0, 0.5, 4.0, -1.0]);
    fn read(t: &Tensor) -> TensorRead<'_> {
        TensorRead::from_tensor(t)
    }
    let same = |got: &Tensor, want: &Tensor| assert_eq!(f64_values(got), f64_values(want));

    let want = backend.cholesky_read(read(&spd)).unwrap();
    let mut out = nan(&[3, 3]);
    backend
        .cholesky_read_into(read(&spd), TensorWrite::from_tensor(&mut out))
        .unwrap();
    same(&out, &want);

    let want = backend
        .eigh_with_options_read(read(&spd), EighOptions::default())
        .unwrap();
    let (mut values, mut vectors) = (nan(&[3]), nan(&[3, 3]));
    backend
        .eigh_read_into(
            read(&spd),
            EighOptions::default(),
            Eigh {
                values: TensorWrite::from_tensor(&mut values),
                vectors: TensorWrite::from_tensor(&mut vectors),
            },
        )
        .unwrap();
    same(&values, &want.values);
    same(&vectors, &want.vectors);

    let want = backend
        .eigh_values_with_driver_read(read(&spd), EighDriver::default())
        .unwrap();
    let mut out = nan(&[3]);
    backend
        .eigh_values_read_into(
            read(&spd),
            EighDriver::default(),
            TensorWrite::from_tensor(&mut out),
        )
        .unwrap();
    same(&out, &want);

    let thin_options = SvdOptions::default().derivative_eps(1.0e-3);
    let full_options = SvdOptions::default().shape(SvdShape::Full);
    for options in [SvdOptions::default(), thin_options, full_options] {
        let want = match options.shape {
            SvdShape::Full => backend.svd_full_read(read(&tall)).unwrap(),
            SvdShape::Thin => backend.svd_with_options_read(read(&tall), options).unwrap(),
        };
        let (mut u, mut s, mut vh) = (
            nan(want.u.shape()),
            nan(want.s.shape()),
            nan(want.vh.shape()),
        );
        backend
            .svd_read_into(
                read(&tall),
                options,
                Svd {
                    u: TensorWrite::from_tensor(&mut u),
                    s: TensorWrite::from_tensor(&mut s),
                    vh: TensorWrite::from_tensor(&mut vh),
                },
            )
            .unwrap();
        same(&u, &want.u);
        same(&s, &want.s);
        same(&vh, &want.vh);
    }

    let want = backend
        .svd_values_with_driver_read(read(&tall), SvdDriver::default())
        .unwrap();
    let mut out = nan(&[2]);
    backend
        .svd_values_read_into(
            read(&tall),
            SvdDriver::default(),
            TensorWrite::from_tensor(&mut out),
        )
        .unwrap();
    same(&out, &want);

    let want = backend
        .qr_with_options_read(read(&tall), QrOptions::default())
        .unwrap();
    let (mut q, mut r) = (nan(want.q.shape()), nan(want.r.shape()));
    backend
        .qr_read_into(
            read(&tall),
            QrOptions::default(),
            Qr {
                q: TensorWrite::from_tensor(&mut q),
                r: TensorWrite::from_tensor(&mut r),
            },
        )
        .unwrap();
    same(&q, &want.q);
    same(&r, &want.r);

    let want = backend
        .triangular_solve_read(read(&spd), read(&rhs), true, true, false, false)
        .unwrap();
    let mut x = nan(&[3, 2]);
    backend
        .triangular_solve_read_into(
            read(&spd),
            read(&rhs),
            true,
            true,
            false,
            false,
            TensorWrite::from_tensor(&mut x),
        )
        .unwrap();
    same(&x, &want);

    let want = backend.solve_read(read(&spd), read(&rhs)).unwrap();
    let mut x = nan(&[3, 2]);
    backend
        .solve_read_into(read(&spd), read(&rhs), TensorWrite::from_tensor(&mut x))
        .unwrap();
    same(&x, &want);

    // The fused factor-and-solve default composes `lu_factor` with `lu_solve_prepared`.
    let fused = backend.lu_factor_solve(&spd, &rhs).unwrap();
    same(&fused.x, &want);

    // A destination of the wrong shape is refused before any value is written.
    let mut bad = nan(&[2, 2]);
    assert!(backend
        .cholesky_read_into(read(&spd), TensorWrite::from_tensor(&mut bad))
        .is_err());
    assert!(f64_values(&bad).iter().all(|x| x.is_nan()));
}

#[test]
fn default_svd_read_returns_explicit_backend_boundary_error() {
    let input =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0, 0.0, 0.0, 2.0]).unwrap();
    let mut backend = DefaultOnlyLinalgBackend::<false> {
        eig_values_result: None,
        eig_values_calls: 0,
        inner: None,
    };
    let state_tensor = Tensor::from_typed::<f64>(input.duplicate().unwrap());
    let unsupported = [
        (
            LinalgBackend::householder_qr(&mut backend, &state_tensor).unwrap_err(),
            "householder_qr",
        ),
        (
            LinalgBackend::householder_qr_from_factors(&mut backend, &state_tensor, &state_tensor)
                .unwrap_err(),
            "householder_qr_from_factors",
        ),
        (
            LinalgBackend::householder_qr_append(
                &mut backend,
                &state_tensor,
                &state_tensor,
                &state_tensor,
            )
            .unwrap_err(),
            "householder_qr_append",
        ),
        (
            LinalgBackend::householder_qr_r(
                &mut backend,
                &state_tensor,
                &state_tensor,
                QrOptions::default(),
            )
            .unwrap_err(),
            "householder_qr_r",
        ),
        (
            LinalgBackend::householder_qr_q_columns(
                &mut backend,
                &state_tensor,
                &state_tensor,
                0..1,
                QrOptions::default(),
            )
            .unwrap_err(),
            "householder_qr_q_columns",
        ),
    ];
    for (error, expected_op) in unsupported {
        assert!(matches!(
            error,
            Error::Unsupported { op, .. } if op == expected_op
        ));
    }

    // The concrete linalg traits dispatch internally to the built-in
    // CPU/CUDA execution sessions; a session without a linalg capability
    // returns a typed capability error instead of accepting the arbitrary
    // backend (issue #1680 Phase 3). The custom backend here is SPI-only.
    let error = Tensor::from_typed::<f64>(input.duplicate().unwrap())
        .eigvals(&mut backend)
        .unwrap_err();
    assert!(matches!(
        error,
        Error::Unsupported {
            op: "eigvals",
            ref message,
        } if message.contains("does not expose a linalg execution capability")
    ));
    assert_eq!(backend.eig_values_calls, 0);

    let err = backend
        .lu_factor(&Tensor::from_typed::<f64>(input.duplicate().unwrap()))
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Unsupported {
            op: "lu_factor",
            ref message,
        } if message.contains("does not implement")
    ));

    let err = backend
        .full_piv_lu_truncated_read(
            tenferro_tensor::TensorRead::from_tensor(&Tensor::from_typed::<f64>(
                input.duplicate().unwrap(),
            )),
            tenferro_linalg::FullPivLuTruncation::default(),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Unsupported {
            op: "full_piv_lu_truncated",
            ref message,
        } if message.contains("does not implement")
    ));

    let err = backend
        .svd_values(&Tensor::from_typed::<f64>(input.duplicate().unwrap()))
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Unsupported {
            op: "svd_values",
            ref message,
        } if message.contains("does not implement")
    ));

    // Full-matrices SVD is refused explicitly on both the owned and the
    // borrowed boundary rather than silently falling back to the thin variant.
    let full_input = Tensor::from_typed::<f64>(input.duplicate().unwrap());
    for error in [
        backend.svd_full(&full_input).unwrap_err(),
        backend
            .svd_full_read(TensorRead::from_tensor(&full_input))
            .unwrap_err(),
    ] {
        assert!(matches!(
            error,
            Error::Unsupported {
                op: "svd_full",
                ref message,
            } if message.contains("full-matrices SVD")
        ));
    }

    // The hidden borrowed values-only hooks report the read boundary rather
    // than the owned one, so a backend that implements neither is told which
    // capability it is missing.
    let borrowed_input = Tensor::from_typed::<f64>(input.duplicate().unwrap());
    for (error, expected_op) in [
        (
            backend
                .eig_values_read(TensorRead::from_tensor(&borrowed_input))
                .unwrap_err(),
            "eig_values",
        ),
        (
            backend
                .eigh_values_read(TensorRead::from_tensor(&borrowed_input))
                .unwrap_err(),
            "eigh_values",
        ),
        (
            backend
                .svd_values_read(TensorRead::from_tensor(&borrowed_input))
                .unwrap_err(),
            "svd_values",
        ),
    ] {
        assert!(matches!(
            error,
            Error::Unsupported {
                op,
                ref message,
            } if op == expected_op && message.contains("borrowed")
        ));
    }

    let owned_input = Tensor::from_typed::<f64>(input.duplicate().unwrap());

    let rhs = Tensor::from_vec_col_major(vec![2, 1], vec![7.0_f64, 11.0]).unwrap();
    let mut output = Tensor::from_vec_col_major(vec![2, 1], vec![-1.0_f64; 2]).unwrap();
    backend
        .solve_read_into(
            TensorRead::from_tensor(&owned_input),
            TensorRead::from_tensor(&rhs),
            TensorWrite::from_tensor(&mut output),
        )
        .unwrap();
    assert_eq!(output.as_slice::<f64>().unwrap(), &[2.0, 3.0]);

    let mut bad_dtype = Tensor::from_vec_col_major(vec![2, 1], vec![0_i32; 2]).unwrap();
    let err = backend
        .solve_read_into(
            TensorRead::from_tensor(&owned_input),
            TensorRead::from_tensor(&rhs),
            TensorWrite::from_tensor(&mut bad_dtype),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            op: "solve_read_into",
            source: ValidationError::DTypeMismatch { .. },
        }
    ));

    let mut wrong_placement = backend_f64_tensor(vec![2, 1], 180);
    let err = backend
        .solve_read_into(
            TensorRead::from_tensor(&owned_input),
            TensorRead::from_tensor(&rhs),
            TensorWrite::from_tensor(&mut wrong_placement),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            op: "solve_read_into",
            source: ValidationError::InvalidArgument {
                argument: "out",
                ..
            },
        }
    ));

    let err = backend
        .svd_read(tenferro_tensor::TensorRead::from_tensor(&owned_input))
        .unwrap_err();

    assert!(matches!(
        err,
        Error::Unsupported {
            op: "svd",
            ref message,
        } if message.contains("tensor reads")
    ));

    let err = backend
        .svd_values_read(TensorRead::from_tensor(&owned_input))
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Unsupported {
            op: "svd_values",
            ref message,
        } if message.contains("borrowed singular-values-only")
    ));

    let err = backend
        .eigh_values_read(TensorRead::from_tensor(&owned_input))
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Unsupported {
            op: "eigh_values",
            ref message,
        } if message.contains("borrowed Hermitian")
    ));

    let err = backend
        .qr_read(TensorRead::from_view(TensorView::F64(input.as_view())))
        .unwrap_err();

    assert!(matches!(
        err,
        Error::Unsupported {
            op: "qr",
            ref message,
        } if message.contains("tensor reads")
    ));

    let err = backend
        .eigh_read(TensorRead::from_view(TensorView::F64(input.as_view())))
        .unwrap_err();

    assert!(matches!(
        err,
        Error::Unsupported {
            op: "eigh",
            ref message,
        } if message.contains("tensor reads")
    ));

    let err = backend
        .eigh_values(&Tensor::from_typed::<f64>(input.duplicate().unwrap()))
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Unsupported {
            op: "eigh_values",
            ref message,
        } if message.contains("does not implement")
    ));

    let pivots =
        Tensor::from_typed::<i32>(TypedTensor::from_vec_col_major(vec![2], vec![1, 2]).unwrap());
    let err = backend
        .lu_solve_prepared(
            &Tensor::from_typed::<f64>(input.duplicate().unwrap()),
            &Tensor::from_typed::<f64>(input.duplicate().unwrap()),
            &pivots,
            &Tensor::from_typed::<f64>(input.duplicate().unwrap()),
            false,
            false,
        )
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Unsupported {
            op: "lu_solve_prepared",
            ref message,
        } if message.contains("does not implement")
    ));

    let err = backend
        .cholesky_read(TensorRead::from_view(TensorView::F64(input.as_view())))
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Unsupported {
            op: "cholesky",
            ref message,
        } if message.contains("tensor reads")
    ));

    let err = backend
        .lu_read(TensorRead::from_view(TensorView::F64(input.as_view())))
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Unsupported {
            op: "lu",
            ref message,
        } if message.contains("tensor reads")
    ));

    let err = backend
        .full_piv_lu_read(TensorRead::from_view(TensorView::F64(input.as_view())))
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Unsupported {
            op: "full_piv_lu",
            ref message,
        } if message.contains("tensor reads")
    ));

    let err = backend
        .eig_read(TensorRead::from_view(TensorView::F64(input.as_view())))
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Unsupported {
            op: "eig",
            ref message,
        } if message.contains("tensor reads")
    ));

    let rhs = Tensor::from_typed::<f64>(
        TypedTensor::<f64>::from_vec_col_major(vec![2, 1], vec![1.0, 2.0]).unwrap(),
    );
    let solved = backend
        .solve_read(
            TensorRead::from_tensor(&owned_input),
            TensorRead::from_tensor(&rhs),
        )
        .unwrap();
    assert_eq!(solved.as_slice::<f64>().unwrap(), &[2.0, 3.0]);

    let err = backend
        .triangular_solve_read(
            TensorRead::from_tensor(&owned_input),
            TensorRead::from_tensor(&rhs),
            true,
            true,
            false,
            false,
        )
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Unsupported {
            op: "triangular_solve",
            ref message,
        } if message.contains("tensor reads")
    ));
}

#[test]
fn cpu_lu_solve_prepared_consumes_packed_factor_outputs() {
    let mut backend = tenferro_cpu::CpuEngine::serial();

    support::with_cpu_linalg(&mut backend, |backend| {
        let a = f64_tensor(vec![2, 2], vec![2.0, 0.0, 0.0, 3.0]);
        let b = f64_tensor(vec![2, 1], vec![4.0, 9.0]);
        let factors = backend.lu_factor(&a).unwrap();
        let x = backend
            .lu_solve_prepared(&a, &factors.packed_lu, &factors.pivots, &b, false, false)
            .unwrap();
        assert_eq!(f64_values(&x), vec![2.0, 3.0]);

        let a = f64_tensor(vec![2, 2], vec![1.0, 0.0, 2.0, 3.0]);
        let b = f64_tensor(vec![2, 1], vec![5.0, 31.0]);
        let factors = backend.lu_factor(&a).unwrap();
        let x = backend
            .lu_solve_prepared(&a, &factors.packed_lu, &factors.pivots, &b, true, false)
            .unwrap();
        let values = f64_values(&x);
        assert!((values[0] - 5.0).abs() < 1.0e-12);
        assert!((values[1] - 7.0).abs() < 1.0e-12);

        let a = c64_tensor(
            vec![2, 2],
            vec![
                Complex64::new(1.0, 1.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(2.0, -1.0),
            ],
        );
        let b = c64_tensor(
            vec![2, 1],
            vec![Complex64::new(2.0, -2.0), Complex64::new(6.0, 3.0)],
        );
        let factors = backend.lu_factor(&a).unwrap();
        let x = backend
            .lu_solve_prepared(&a, &factors.packed_lu, &factors.pivots, &b, true, true)
            .unwrap();
        let values = c64_values(&x);
        assert!((values[0] - Complex64::new(2.0, 0.0)).norm() < 1.0e-12);
        assert!((values[1] - Complex64::new(3.0, 0.0)).norm() < 1.0e-12);
    });
}

#[test]
fn cpu_lu_factor_covers_pivoted_real_and_complex_dtypes() {
    let mut backend = tenferro_cpu::CpuEngine::serial();

    support::with_cpu_linalg(&mut backend, |backend| {
        let a = f32_tensor(vec![2, 2], vec![0.0, 1.0, 1.0, 0.0]);
        let factors = backend.lu_factor(&a).unwrap();
        assert!(matches!(&factors.packed_lu.as_typed::<f32>(), Some(t) if t.shape() == [2, 2]));
        assert!(
            matches!(&factors.pivots.as_typed::<i32>(), Some(t) if t.host_data().unwrap() == [2, 2])
        );
        assert!(
            matches!(&factors.parity.as_typed::<f32>(), Some(t) if t.host_data().unwrap() == [-1.0])
        );

        let a = c32_tensor(
            vec![2, 2],
            vec![
                Complex32::new(2.0, 0.0),
                Complex32::new(0.0, 0.0),
                Complex32::new(0.0, 0.0),
                Complex32::new(3.0, 1.0),
            ],
        );
        let factors = backend.lu_factor(&a).unwrap();
        assert!(
            matches!(&factors.packed_lu.as_typed::<Complex32>(), Some(t) if t.shape() == [2, 2])
        );
        assert!(
            matches!(&factors.pivots.as_typed::<i32>(), Some(t) if t.host_data().unwrap() == [1, 2])
        );
        assert!(
            matches!(&factors.parity.as_typed::<Complex32>(), Some(t) if t.host_data().unwrap() == [Complex32::new(1.0, 0.0)])
        );
    });
}

#[test]
fn cpu_values_only_decompositions_cover_real_complex_and_batched_inputs() {
    let mut backend = tenferro_cpu::CpuEngine::serial();

    support::with_cpu_linalg(&mut backend, |backend| {
        let s = backend
            .svd_values(&f32_tensor(vec![2, 2], vec![3.0, 0.0, 0.0, 4.0]))
            .unwrap();
        assert!(matches!(s.as_typed::<f32>(), Some(t) if t.shape() == [2]));

        let s = backend
            .svd_values(&f64_tensor(
                vec![2, 2, 2],
                vec![3.0, 0.0, 0.0, 4.0, 5.0, 0.0, 0.0, 6.0],
            ))
            .unwrap();
        assert!(matches!(s.as_typed::<f64>(), Some(t) if t.shape() == [2, 2]));

        let s = backend
            .svd_values(&c32_tensor(
                vec![2, 2],
                vec![
                    Complex32::new(3.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(4.0, 0.0),
                ],
            ))
            .unwrap();
        assert!(matches!(s.as_typed::<f32>(), Some(t) if t.shape() == [2]));

        let s = backend
            .svd_values(&c64_tensor(
                vec![2, 2],
                vec![
                    Complex64::new(3.0, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(4.0, 0.0),
                ],
            ))
            .unwrap();
        assert!(matches!(s.as_typed::<f64>(), Some(t) if t.shape() == [2]));

        let values = backend
            .eigh_values(&f32_tensor(vec![2, 2], vec![3.0, 0.0, 0.0, 4.0]))
            .unwrap();
        assert!(matches!(values.as_typed::<f32>(), Some(t) if t.shape() == [2]));

        let values = backend
            .eigh_values(&f64_tensor(
                vec![2, 2, 2],
                vec![3.0, 0.0, 0.0, 4.0, 5.0, 0.0, 0.0, 6.0],
            ))
            .unwrap();
        assert!(matches!(values.as_typed::<f64>(), Some(t) if t.shape() == [2, 2]));

        let values = backend
            .eigh_values(&c32_tensor(
                vec![2, 2],
                vec![
                    Complex32::new(3.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(4.0, 0.0),
                ],
            ))
            .unwrap();
        assert!(matches!(values.as_typed::<f32>(), Some(t) if t.shape() == [2]));

        let values = backend
            .eigh_values(&c64_tensor(
                vec![2, 2],
                vec![
                    Complex64::new(3.0, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(4.0, 0.0),
                ],
            ))
            .unwrap();
        assert!(matches!(values.as_typed::<f64>(), Some(t) if t.shape() == [2]));
    });
}

#[test]
fn cpu_lu_solve_prepared_restores_vector_rhs_and_validates_inputs() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    support::with_cpu_linalg(&mut backend, |backend| {
        let a = f64_tensor(vec![2, 2], vec![2.0, 0.0, 0.0, 4.0]);
        let factors = backend.lu_factor(&a).unwrap();
        let b = f64_tensor(vec![2], vec![6.0, 20.0]);

        let x = backend
            .lu_solve_prepared(&a, &factors.packed_lu, &factors.pivots, &b, false, false)
            .unwrap();
        assert_eq!(x.shape(), &[2]);
        assert_eq!(f64_values(&x), vec![3.0, 5.0]);

        let empty_a = f64_tensor(vec![0, 0], Vec::new());
        let empty_b = f64_tensor(vec![0, 1], Vec::new());
        let empty_pivots = i32_tensor(vec![0], Vec::new());
        let x = backend
            .lu_solve_prepared(&empty_a, &empty_a, &empty_pivots, &empty_b, false, false)
            .unwrap();
        assert_eq!(x.shape(), &[0, 1]);

        let bad_pivots = f64_tensor(vec![2], vec![1.0, 2.0]);
        let err = backend
            .lu_solve_prepared(&a, &factors.packed_lu, &bad_pivots, &b, false, false)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::Validation {
                op: "lu_solve_prepared",
                source: ValidationError::DTypeMismatch { .. },
            }
        ));

        let bad_b = c64_tensor(
            vec![2, 1],
            vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
        );
        let err = backend
            .lu_solve_prepared(
                &a,
                &factors.packed_lu,
                &factors.pivots,
                &bad_b,
                false,
                false,
            )
            .unwrap_err();
        assert!(matches!(
            err,
            Error::Validation {
                op: "lu_solve_prepared",
                source: ValidationError::DTypeMismatch { .. },
            }
        ));

        let bad_pivots = i32_tensor(vec![2], vec![0, 2]);
        let err = backend
            .lu_solve_prepared(&a, &a, &bad_pivots, &b, false, false)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::Validation {
                op: "lu_solve_prepared",
                source: ValidationError::InvalidArgument {
                    argument: "pivot",
                    ..
                },
            }
        ));
    });
}

#[test]
fn cpu_lu_solve_prepared_validates_before_zero_dim_fast_path() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    support::with_cpu_linalg(&mut backend, |backend| {
        let a = f64_tensor(vec![2, 2], vec![2.0, 0.0, 0.0, 4.0]);
        let factors = backend.lu_factor(&a).unwrap();

        // RHS rows 3 != n = 2, but the zero-extent second dimension used to
        // take the empty-solve shortcut before the shape check.
        let b = f64_tensor(vec![3, 0], Vec::new());
        let err = backend
            .lu_solve_prepared(&a, &factors.packed_lu, &factors.pivots, &b, false, false)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::Validation {
                op: "lu_solve_prepared",
                source: ValidationError::InvalidArgument { .. },
            }
        ));

        // A singular packed factor is rejected even when the RHS is zero-extent.
        let singular = f64_tensor(vec![2, 2], vec![0.0, 0.0, 0.0, 4.0]);
        let zero_b = f64_tensor(vec![2, 0], Vec::new());
        assert!(backend
            .lu_solve_prepared(&a, &singular, &factors.pivots, &zero_b, false, false)
            .is_err());
    });
}

#[test]
fn full_piv_lu_solve_validates_rhs_before_zero_dim_fast_path() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    support::with_cpu_linalg(&mut backend, |backend| {
        let a = f64_tensor(vec![2, 2], vec![2.0, 0.0, 0.0, 4.0]);
        let b = f64_tensor(vec![3, 0], Vec::new());
        let err = backend.full_piv_lu_solve(&a, &b, false).unwrap_err();
        assert!(matches!(
            err,
            Error::Validation {
                op: "full_piv_lu_solve",
                source: ValidationError::ShapeMismatch { .. },
            }
        ));
    });
}

#[test]
fn cpu_lu_solve_prepared_rejects_rank_less_than_two() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    support::with_cpu_linalg(&mut backend, |backend| {
        let a = f64_tensor(vec![2], vec![1.0, 2.0]);
        let b = f64_tensor(vec![2], vec![1.0, 2.0]);
        let pivots = i32_tensor(vec![2], vec![1, 2]);

        let err = backend
            .lu_solve_prepared(&a, &a, &pivots, &b, true, false)
            .unwrap_err();

        assert!(matches!(
            err,
            Error::Validation {
                op: "lu_solve_prepared",
                source: ValidationError::RankMismatch { .. },
            }
        ));
    });
}

#[test]
fn cpu_linalg_rejects_backend_buffers_without_panicking_or_downloading() {
    let a = backend_f64_tensor(vec![2, 2], 101);
    let b = backend_f64_tensor(vec![2, 1], 102);
    let mut backend = tenferro_cpu::CpuEngine::serial();

    support::with_cpu_linalg(&mut backend, |backend| {
        assert_no_panic_backend_download_error("cholesky", || backend.cholesky(&a));
        assert_no_panic_backend_download_error("triangular_solve", || {
            backend.triangular_solve(&a, &b, true, true, false, false)
        });
        assert_no_panic_backend_download_error("lu", || backend.lu(&a));
        assert_no_panic_backend_download_error("full_piv_lu", || backend.full_piv_lu(&a));
        assert_no_panic_backend_download_error("full_piv_lu_solve", || {
            backend.full_piv_lu_solve(&a, &b, false)
        });
        assert_no_panic_backend_download_error("svd", || backend.svd(&a));
        assert_no_panic_backend_download_error("qr", || backend.qr(&a));
        assert_no_panic_backend_download_error("eigh", || backend.eigh(&a));
        assert_no_panic_backend_download_error("eig", || backend.eig(&a));
        assert_no_panic_backend_download_error("solve", || backend.solve(&a, &b));
        assert_no_panic_backend_download_error("solve", || {
            backend.solve_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&b))
        });
        assert_no_panic_backend_download_error("triangular_solve", || {
            backend.triangular_solve_read(
                TensorRead::from_tensor(&a),
                TensorRead::from_tensor(&b),
                true,
                true,
                false,
                false,
            )
        });

        let host_c64 = c64_tensor(
            vec![2, 1],
            vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
        );
        assert_no_panic_backend_download_error("solve", || {
            backend.solve_read(
                TensorRead::from_tensor(&a),
                TensorRead::from_tensor(&host_c64),
            )
        });
    });
}

#[test]
fn cpu_linalg_rejects_backend_rhs_before_zero_dim_fast_paths() {
    let a = f64_tensor(vec![0, 0], Vec::new());
    let b = backend_f64_tensor(vec![0, 1], 103);
    let mut backend = tenferro_cpu::CpuEngine::serial();

    support::with_cpu_linalg(&mut backend, |backend| {
        assert_no_panic_backend_download_error("solve", || backend.solve(&a, &b));
        assert_no_panic_backend_download_error("full_piv_lu_solve", || {
            backend.full_piv_lu_solve(&a, &b, false)
        });
    });
}

#[test]
fn solve_rejects_invalid_dtype_pairs_before_zero_dim_fast_path() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    support::with_cpu_linalg(&mut backend, |backend| {
        let f64_a = f64_tensor(vec![0, 0], Vec::new());
        let c64_b = c64_tensor(vec![0, 1], Vec::new());
        let i32_a = i32_tensor(vec![0, 0], Vec::new());
        let i32_b = i32_tensor(vec![0, 1], Vec::new());

        let err = backend.solve(&f64_a, &c64_b).unwrap_err();
        assert!(matches!(
            err,
            Error::Validation {
                op: "solve",
                source: ValidationError::DTypeMismatch { .. },
            }
        ));

        let err = backend
            .solve_read(
                TensorRead::from_tensor(&f64_a),
                TensorRead::from_tensor(&c64_b),
            )
            .unwrap_err();
        assert!(matches!(
            err,
            Error::Validation {
                op: "solve",
                source: ValidationError::DTypeMismatch { .. },
            }
        ));

        let err = backend.solve(&i32_a, &i32_b).unwrap_err();
        assert!(matches!(
            err,
            Error::Extension {
                op: "solve",
                family: tenferro_linalg::LINALG_EXTENSION_FAMILY_ID,
                kind: tenferro_tensor::ErrorKind::Unsupported,
                ..
            }
        ));
    });
}

#[test]
fn full_piv_lu_solve_rejects_invalid_dtype_pairs_before_zero_dim_fast_path() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    support::with_cpu_linalg(&mut backend, |backend| {
        let f64_a = f64_tensor(vec![0, 0], Vec::new());
        let c64_b = c64_tensor(vec![0, 1], Vec::new());
        let i32_a = i32_tensor(vec![0, 0], Vec::new());
        let i32_b = i32_tensor(vec![0, 1], Vec::new());

        let err = backend
            .full_piv_lu_solve(&f64_a, &c64_b, false)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::Validation {
                op: "full_piv_lu_solve",
                source: ValidationError::DTypeMismatch { .. },
            }
        ));

        let err = backend
            .full_piv_lu_solve(&i32_a, &i32_b, false)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::Extension {
                op: "full_piv_lu_solve",
                family: tenferro_linalg::LINALG_EXTENSION_FAMILY_ID,
                kind: tenferro_tensor::ErrorKind::Unsupported,
                ..
            }
        ));
    });
}

#[test]
fn cholesky_rejects_rank_less_than_two_even_when_zero_dim() {
    let input = f64_tensor(vec![0], Vec::new());
    let mut backend = tenferro_cpu::CpuEngine::serial();

    support::with_cpu_linalg(&mut backend, |backend| {
        let result = catch_unwind(AssertUnwindSafe(|| backend.cholesky(&input)));

        assert!(result.is_ok(), "cholesky should return Err, not panic");
        let err = result.unwrap().unwrap_err();
        assert!(matches!(
            err,
            Error::Validation {
                op: "cholesky",
                source: ValidationError::RankMismatch {
                    expected: 2,
                    actual: 1,
                },
            }
        ));
    });
}

#[test]
fn solve_rejects_singular_matrix() {
    let a = f64_tensor(vec![2, 2], vec![1.0, 2.0, 2.0, 4.0]);
    let b = f64_tensor(vec![2, 1], vec![1.0, 2.0]);
    let mut backend = tenferro_cpu::CpuEngine::serial();

    support::with_cpu_linalg(&mut backend, |backend| {
        let err = backend.solve(&a, &b).unwrap_err();

        assert_eq!(err.kind(), ErrorKind::NumericalFailure);
        assert!(matches!(
            err.source()
                .and_then(|source| source.downcast_ref::<tenferro_linalg::Error>()),
            Some(tenferro_linalg::Error::Singular { op: "solve" })
        ));

        let err = backend
            .solve_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&b))
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::NumericalFailure);
        assert!(matches!(
            err.source()
                .and_then(|source| source.downcast_ref::<tenferro_linalg::Error>()),
            Some(tenferro_linalg::Error::Singular { op: "solve" })
        ));
    });
}

#[test]
fn triangular_solve_rejects_batch_mismatch_without_backend_panic() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let a = f64_tensor(vec![2, 2, 2], vec![1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]);
    let b = f64_tensor(vec![2, 1, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    support::with_cpu_linalg(&mut backend, |backend| {
        let result = catch_unwind(AssertUnwindSafe(|| {
            backend.triangular_solve(&a, &b, true, true, false, false)
        }));

        assert!(
            result.is_ok(),
            "triangular_solve should return Err on batch mismatch, not panic"
        );
        let err = result.unwrap().unwrap_err();
        assert!(matches!(
            err,
            Error::Validation {
                op: "triangular_solve",
                source: ValidationError::ShapeMismatch(_),
            }
        ));
    });
}

#[test]
fn full_piv_lu_solve_rejects_batch_mismatch_without_backend_panic() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let a = f64_tensor(vec![2, 2, 2], vec![1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]);
    let b = f64_tensor(vec![2, 1, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    support::with_cpu_linalg(&mut backend, |backend| {
        let result = catch_unwind(AssertUnwindSafe(|| {
            backend.full_piv_lu_solve(&a, &b, false)
        }));

        assert!(
            result.is_ok(),
            "full_piv_lu_solve should return Err on batch mismatch, not panic"
        );
        let err = result.unwrap().unwrap_err();
        assert!(matches!(
            err,
            Error::Validation {
                op: "full_piv_lu_solve",
                source: ValidationError::ShapeMismatch(_),
            }
        ));
    });
}

#[test]
fn cpu_solve_read_covers_direct_vector_and_matrix_rhs_views() {
    let a = f64_tensor(vec![2, 2], vec![2.0, 0.0, 0.0, 3.0]);
    let vector = f64_tensor(vec![2], vec![4.0, 6.0]);
    let mut backend = tenferro_cpu::CpuEngine::serial();

    support::with_cpu_linalg(&mut backend, |backend| {
        let vector_output = backend
            .solve_read(
                TensorRead::from_tensor(&a),
                TensorRead::from_tensor(&vector),
            )
            .unwrap();
        assert_eq!(f64_values(&vector_output), vec![2.0, 2.0]);

        let mut storage = vec![-1.0_f64; 8];
        storage[1] = 4.0;
        storage[2] = 6.0;
        storage[5] = 8.0;
        storage[6] = 9.0;
        let matrix_view = TypedTensorView::from_slice(vec![2, 2], vec![1, 4], 1, &storage).unwrap();
        let matrix_output = backend
            .solve_read(
                TensorRead::from_tensor(&a),
                TensorRead::from_view(TensorView::F64(matrix_view)),
            )
            .unwrap();
        assert_eq!(f64_values(&matrix_output), vec![2.0, 2.0, 4.0, 3.0]);
    });
}

/// One tensor, two entry points, one verdict (#2484).
///
/// The CPU provider used to ask `Placement::memory_kind` while linalg asked
/// `TensorRead::try_host`, so the same tensor could be host memory to one and
/// device memory to the other. Both now ask `is_host_memory`, which reads the
/// payload, so this test pins the agreement: accepted together, refused
/// together, with the same error kind.
#[test]
fn cpu_and_linalg_give_one_verdict_for_the_same_tensor() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    support::with_cpu_linalg(&mut backend, |backend| {
        // Host payload: both entry points accept it, and the answer is the
        // payload's, not a label's.
        let host = f64_tensor(vec![2, 2], vec![4.0, 2.0, 2.0, 3.0]);
        assert!(host.is_host_memory(), "a plain host owner is host memory");
        assert!(
            TensorRead::from_tensor(&host).is_host_memory(),
            "the read target answers what the owner answers"
        );
        backend
            .to_contiguous_read(TensorRead::from_tensor(&host))
            .expect("the CPU provider accepts a host payload");
        host.cholesky(backend)
            .expect("linalg accepts the same host payload");

        // A host payload labelled with a memory class the label check used to
        // refuse: `Other` is not `PinnedHost` or `UnpinnedHost`, so the retired
        // CPU rule rejected it while linalg already accepted it. The payload
        // decides now, so both accept.
        let mut other_labelled = f64_tensor(vec![2, 2], vec![4.0, 2.0, 2.0, 3.0]);
        other_labelled
            .as_typed_mut::<f64>()
            .expect("an f64 tensor")
            .set_placement(Placement {
                memory_kind: MemoryKind::Other("shared-host".to_owned()),
                device: None,
                cpu_affinity: None,
            })
            .expect("an unmodelled class may label a host payload");
        backend
            .to_contiguous_read(TensorRead::from_tensor(&other_labelled))
            .expect("the CPU provider accepts the payload whatever the unmodelled class");
        other_labelled
            .cholesky(backend)
            .expect("linalg accepts the same payload");

        // Device payload: both entry points refuse it as "download first", and
        // with the same error kind, so no surface silently copies.
        let device = backend_f64_tensor(vec![2, 2], 907);
        assert!(
            !device.is_host_memory(),
            "a backend buffer is not host memory"
        );
        let cpu_err = backend
            .to_contiguous_read(TensorRead::from_tensor(&device))
            .expect_err("the CPU provider must refuse device memory");
        let linalg_err = device
            .cholesky(backend)
            .expect_err("linalg must refuse device memory");
        assert_eq!(
            cpu_err.kind(),
            ErrorKind::RuntimeState,
            "the CPU refusal is a runtime-state error"
        );
        assert_eq!(
            cpu_err.kind(),
            linalg_err.kind(),
            "both surfaces report the same verdict kind for one tensor"
        );
        assert!(
            cpu_err.to_string().contains("download") && linalg_err.to_string().contains("download"),
            "both refusals name the download: {cpu_err} / {linalg_err}"
        );
    });
}

/// The contradictory label the CPU and linalg used to disagree about is refused
/// where it is written, so the disagreement cannot be constructed at all.
#[test]
fn a_host_payload_cannot_be_relabelled_as_device_memory() {
    let mut tensor = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap();
    let err = tensor
        .set_placement(Placement {
            memory_kind: MemoryKind::Device,
            device: None,
            cpu_affinity: None,
        })
        .expect_err("a device label contradicts a plain host payload");
    assert_eq!(err.kind(), ErrorKind::RuntimeState);
    assert_eq!(
        tensor.placement().memory_kind,
        MemoryKind::UnpinnedHost,
        "the refused relabel stores nothing"
    );
}
