use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    CompareDir, DotGeneralConfig, ElementwiseReadOp, Engine, Error, GatherConfig, PadConfig,
    Result, ScatterConfig, SessionCachedDot, SliceConfig, Tensor, TensorAnalytic, TensorBuffer,
    TensorDeviceTransfer, TensorDot, TensorElementwise, TensorFusion, TensorIndexing, TensorRead,
    TensorReduction, TensorStructural, TensorView, TensorWrite,
};

use super::{binary_contract, eager_einsum_exec_read, LabeledTensor, TensorValue};
use crate::{ContractionTree, Subscripts};

#[test]
fn tensor_value_view_paths_materialize_and_read() {
    let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let view_shape = [2usize];
    let view_data = [3.0_f64, 4.0];
    let view = TensorView::f64(&view_shape, &view_data).unwrap();

    let mut backend = CpuEngine::serial();
    for (value, expected) in [
        (TensorValue::Borrowed(&tensor), [1.0, 2.0]),
        (TensorValue::Owned(tensor.duplicate().unwrap()), [1.0, 2.0]),
        (TensorValue::View(view), [3.0, 4.0]),
    ] {
        assert_eq!(value.tensor_read().shape(), &[2]);
        let labeled = LabeledTensor {
            tensor: value,
            labels: vec![0],
        };
        let copied = labeled.tensor_owned(&mut backend).unwrap();
        assert_eq!(copied.as_slice::<f64>().unwrap(), expected);
        let owned = labeled.tensor.into_tensor(&mut backend).unwrap();
        assert_eq!(owned.as_slice::<f64>().unwrap(), expected);
    }
}

#[test]
fn generic_outer_product_with_views_uses_broadcast_path() {
    let lhs_shape = [2usize];
    let lhs_data = [1.0_f64, 2.0];
    let rhs_shape = [3usize];
    let rhs_data = [3.0_f64, 4.0, 5.0];
    let lhs_view = TensorView::f64(&lhs_shape, &lhs_data).unwrap();
    let rhs_view = TensorView::f64(&rhs_shape, &rhs_data).unwrap();
    let lhs = LabeledTensor {
        tensor: TensorValue::View(lhs_view),
        labels: vec![0],
    };
    let rhs = LabeledTensor {
        tensor: TensorValue::View(rhs_view),
        labels: vec![1],
    };

    let mut ctx = CpuEngine::serial();
    let result = {
        let exec = &mut ctx;
        binary_contract(exec, lhs, rhs, &[0, 1], true)
    }
    .unwrap();
    let labels = result.labels;
    let tensor = {
        let exec = &mut ctx;
        result.tensor.into_tensor(exec)
    }
    .unwrap();

    assert_eq!(labels, vec![0, 1]);
    assert_eq!(tensor.shape(), &[2, 3]);
    assert_eq!(
        tensor.as_slice::<f64>().unwrap(),
        &[3.0, 6.0, 4.0, 8.0, 5.0, 10.0]
    );
}

#[test]
fn generic_outer_product_uses_broadcast_views_without_materialized_broadcast_ops() {
    let lhs = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let rhs = Tensor::from_vec_col_major(vec![3], vec![3.0_f64, 4.0, 5.0]).unwrap();
    let lhs = LabeledTensor {
        tensor: TensorValue::Borrowed(&lhs),
        labels: vec![0],
    };
    let rhs = LabeledTensor {
        tensor: TensorValue::Borrowed(&rhs),
        labels: vec![1],
    };
    let mut backend = NoBroadcastMaterializationBackend {
        shape: &[2, 3],
        lhs_strides: &[1, 0],
        rhs_strides: &[0, 1],
    };

    let result = binary_contract(&mut backend, lhs, rhs, &[0, 1], true).unwrap();
    let tensor = result.tensor.into_tensor(&mut backend).unwrap();

    assert_eq!(result.labels, vec![0, 1]);
    assert_eq!(tensor.shape(), &[2, 3]);
    assert_eq!(
        tensor.as_slice::<f64>().unwrap(),
        &[3.0, 6.0, 4.0, 8.0, 5.0, 10.0]
    );
}

#[test]
fn generic_outer_product_uses_target_order_without_final_transpose() {
    let lhs = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let rhs = Tensor::from_vec_col_major(vec![3], vec![3.0_f64, 4.0, 5.0]).unwrap();
    let lhs = LabeledTensor {
        tensor: TensorValue::Borrowed(&lhs),
        labels: vec![0],
    };
    let rhs = LabeledTensor {
        tensor: TensorValue::Borrowed(&rhs),
        labels: vec![1],
    };
    let mut backend = NoBroadcastMaterializationBackend {
        shape: &[3, 2],
        lhs_strides: &[0, 1],
        rhs_strides: &[1, 0],
    };

    let result = binary_contract(&mut backend, lhs, rhs, &[1, 0], true).unwrap();
    let tensor = result.tensor.into_tensor(&mut backend).unwrap();

    assert_eq!(result.labels, vec![1, 0]);
    assert_eq!(tensor.shape(), &[3, 2]);
    assert_eq!(
        tensor.as_slice::<f64>().unwrap(),
        &[3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
    );
}

#[test]
fn generic_binary_contract_reduces_then_builds_dot_config() {
    let lhs = Tensor::from_vec_col_major(vec![2, 3, 4], vec![1.0_f64; 24]).unwrap();
    let rhs = Tensor::from_vec_col_major(vec![3, 5], vec![2.0_f64; 15]).unwrap();
    let lhs = LabeledTensor {
        tensor: TensorValue::Borrowed(&lhs),
        labels: vec![0, 1, 9],
    };
    let rhs = LabeledTensor {
        tensor: TensorValue::Borrowed(&rhs),
        labels: vec![1, 2],
    };

    let mut ctx = CpuEngine::serial();
    let result = {
        let exec = &mut ctx;
        binary_contract(exec, lhs, rhs, &[0, 2], false)
    }
    .unwrap();
    let labels = result.labels;
    let tensor = {
        let exec = &mut ctx;
        result.tensor.into_tensor(exec)
    }
    .unwrap();

    assert_eq!(labels, vec![0, 2]);
    assert_eq!(tensor.shape(), &[2, 5]);
    assert_eq!(tensor.as_slice::<f64>().unwrap(), &[24.0; 10]);
}

struct NoBroadcastMaterializationBackend {
    shape: &'static [usize],
    lhs_strides: &'static [isize],
    rhs_strides: &'static [isize],
}

impl Engine for NoBroadcastMaterializationBackend {}

fn unexpected(op: &'static str) -> Error {
    Error::backend_failure(op, "unexpected backend operation in outer-product test")
}

impl TensorElementwise for NoBroadcastMaterializationBackend {
    fn elementwise_read_into(
        &mut self,
        op: ElementwiseReadOp,
        inputs: &[TensorRead<'_>],
        out: TensorWrite<'_>,
    ) -> Result<()> {
        let _ = (op, inputs, out);
        Err(unexpected("elementwise_read_into"))
    }

    fn mul_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor> {
        match (&lhs, &rhs) {
            (
                TensorRead::View(TensorView::F64(lhs_view)),
                TensorRead::View(TensorView::F64(rhs_view)),
            ) => {
                assert_eq!(lhs_view.shape(), self.shape);
                assert_eq!(rhs_view.shape(), self.shape);
                assert_eq!(lhs_view.strides(), self.lhs_strides);
                assert_eq!(rhs_view.strides(), self.rhs_strides);
            }
            _ => panic!("outer product should pass f64 broadcast views to mul_read"),
        }
        {
            let __s = &mut CpuEngine::serial();
            __s.mul_read(lhs, rhs)
        }
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn add_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("add", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("add", rhs)?;
        Err(unexpected("add"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn sub_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("sub", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("sub", rhs)?;
        Err(unexpected("sub"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn neg_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("neg", input)?;
        Err(unexpected("neg"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn conj_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("conj", input)?;
        Err(unexpected("conj"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn div_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("div", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("div", rhs)?;
        Err(unexpected("div"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn abs_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("abs", input)?;
        Err(unexpected("abs"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn sign_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("sign", input)?;
        Err(unexpected("sign"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn maximum_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("maximum", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("maximum", rhs)?;
        Err(unexpected("maximum"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn minimum_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("minimum", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("minimum", rhs)?;
        Err(unexpected("minimum"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn compare_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        dir: &CompareDir,
    ) -> Result<Tensor> {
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
    ) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("select", pred)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("select", on_true)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("select", on_false)?;
        Err(unexpected("select"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn clamp_read(
        &mut self,
        input: TensorRead<'_>,
        lower: TensorRead<'_>,
        upper: TensorRead<'_>,
    ) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("clamp", input)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("clamp", lower)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("clamp", upper)?;
        panic!("clamp should not be called in this test")
    }
}

impl TensorAnalytic for NoBroadcastMaterializationBackend {
    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn exp_read(&mut self, input: tenferro_tensor::TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("exp", input)?;
        Err(unexpected("exp"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn log_read(&mut self, input: tenferro_tensor::TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("log", input)?;
        Err(unexpected("log"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn sin_read(&mut self, input: tenferro_tensor::TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("sin", input)?;
        Err(unexpected("sin"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn cos_read(&mut self, input: tenferro_tensor::TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("cos", input)?;
        Err(unexpected("cos"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn tanh_read(&mut self, input: tenferro_tensor::TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("tanh", input)?;
        Err(unexpected("tanh"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn sqrt_read(&mut self, input: tenferro_tensor::TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("sqrt", input)?;
        Err(unexpected("sqrt"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn rsqrt_read(&mut self, input: tenferro_tensor::TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("rsqrt", input)?;
        Err(unexpected("rsqrt"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn pow_read(
        &mut self,
        lhs: tenferro_tensor::TensorRead<'_>,
        rhs: tenferro_tensor::TensorRead<'_>,
    ) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("pow", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("pow", rhs)?;
        Err(unexpected("pow"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn expm1_read(&mut self, input: tenferro_tensor::TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("expm1", input)?;
        Err(unexpected("expm1"))
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn log1p_read(&mut self, input: tenferro_tensor::TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("log1p", input)?;
        Err(unexpected("log1p"))
    }

    fn erf_read(&mut self, input: tenferro_tensor::TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("erf", input)?;
        Err(unexpected("erf"))
    }

    fn erfc_read(&mut self, input: tenferro_tensor::TensorRead<'_>) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("erfc", input)?;
        Err(unexpected("erfc"))
    }

    fn xlogy_read(
        &mut self,
        lhs: tenferro_tensor::TensorRead<'_>,
        rhs: tenferro_tensor::TensorRead<'_>,
    ) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("xlogy", lhs)?;
        let _ = tenferro_tensor::backend::read_owned_tensor("xlogy", rhs)?;
        Err(unexpected("xlogy"))
    }
}

impl TensorStructural for NoBroadcastMaterializationBackend {
    fn cast_read(&mut self, _input: TensorRead<'_>, _to: tenferro_tensor::DType) -> Result<Tensor> {
        Err(unexpected("cast_read"))
    }

    fn extract_diagonal_read(
        &mut self,
        _input: TensorRead<'_>,
        _axis_a: usize,
        _axis_b: usize,
    ) -> Result<Tensor> {
        Err(unexpected("extract_diagonal_read"))
    }

    fn embed_diagonal_read(
        &mut self,
        _input: TensorRead<'_>,
        _axis_a: usize,
        _axis_b: usize,
    ) -> Result<Tensor> {
        Err(unexpected("embed_diagonal_read"))
    }

    fn tril_read(&mut self, _input: TensorRead<'_>, _k: i64) -> Result<Tensor> {
        Err(unexpected("tril_read"))
    }

    fn triu_read(&mut self, _input: TensorRead<'_>, _k: i64) -> Result<Tensor> {
        Err(unexpected("triu_read"))
    }

    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly rather than
    // forwarding a view, which would widen the accepted input surface.
    fn transpose_read(&mut self, input: TensorRead<'_>, perm: &[usize]) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("transpose", input)?;
        let _ = perm;
        panic!("transpose should not be called in this test")
    }

    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly rather than
    // forwarding a view, which would widen the accepted input surface.
    fn reshape_read(&mut self, input: TensorRead<'_>, shape: &[usize]) -> Result<Tensor> {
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
    ) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("broadcast_in_dim", input)?;
        let _ = (shape, dims);
        panic!("broadcast_in_dim should not be called in this test")
    }
}

impl TensorReduction for NoBroadcastMaterializationBackend {
    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly.
    fn reduce_sum_read(&mut self, input: TensorRead<'_>, axes: &[usize]) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("reduce_sum", input)?;
        let _ = axes;
        panic!("reduce_sum should not be called in this test")
    }

    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly.
    fn reduce_prod_read(&mut self, input: TensorRead<'_>, axes: &[usize]) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("reduce_prod", input)?;
        let _ = axes;
        panic!("reduce_prod should not be called in this test")
    }

    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly.
    fn reduce_max_read(&mut self, input: TensorRead<'_>, axes: &[usize]) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("reduce_max", input)?;
        let _ = axes;
        panic!("reduce_max should not be called in this test")
    }

    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly.
    fn reduce_min_read(&mut self, input: TensorRead<'_>, axes: &[usize]) -> Result<Tensor> {
        let _ = tenferro_tensor::backend::read_owned_tensor("reduce_min", input)?;
        let _ = axes;
        panic!("reduce_min should not be called in this test")
    }
}

impl TensorIndexing for NoBroadcastMaterializationBackend {
    fn gather_read(
        &mut self,
        _operand: TensorRead<'_>,
        _start_indices: TensorRead<'_>,
        _config: &GatherConfig,
    ) -> Result<Tensor> {
        Err(unexpected("gather_read"))
    }

    fn scatter_read(
        &mut self,
        _operand: TensorRead<'_>,
        _scatter_indices: TensorRead<'_>,
        _updates: TensorRead<'_>,
        _config: &ScatterConfig,
    ) -> Result<Tensor> {
        Err(unexpected("scatter_read"))
    }

    fn slice_read(&mut self, _input: TensorRead<'_>, _config: &SliceConfig) -> Result<Tensor> {
        Err(unexpected("slice_read"))
    }

    fn dynamic_slice_read(
        &mut self,
        _input: TensorRead<'_>,
        _starts: TensorRead<'_>,
        _slice_sizes: &[usize],
    ) -> Result<Tensor> {
        Err(unexpected("dynamic_slice_read"))
    }

    fn dynamic_update_slice_read(
        &mut self,
        _operand: TensorRead<'_>,
        _update: TensorRead<'_>,
        _starts: TensorRead<'_>,
    ) -> Result<Tensor> {
        Err(unexpected("dynamic_update_slice_read"))
    }

    fn pad_read(&mut self, _input: TensorRead<'_>, _config: &PadConfig) -> Result<Tensor> {
        Err(unexpected("pad_read"))
    }

    fn concatenate_read(&mut self, _inputs: &[TensorRead<'_>], _axis: usize) -> Result<Tensor> {
        Err(unexpected("concatenate_read"))
    }

    fn reverse_read(&mut self, _input: TensorRead<'_>, _axes: &[usize]) -> Result<Tensor> {
        Err(unexpected("reverse_read"))
    }
}

impl TensorDot for NoBroadcastMaterializationBackend {
    // The previous read-half default delegated an owned pair to the one-shot
    // method and materialized borrowed views through to_contiguous_read before
    // contracting. Reproduce that exactly rather than forwarding a view.
    fn dot_general_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        _config: &DotGeneralConfig,
    ) -> Result<Tensor> {
        match (lhs.as_tensor(), rhs.as_tensor()) {
            (Some(_), Some(_)) => Err(unexpected("dot_general")),
            _ => {
                let _ = self.to_contiguous_read(lhs)?;
                let _ = self.to_contiguous_read(rhs)?;
                Err(unexpected("dot_general"))
            }
        }
    }
}

impl tenferro_tensor::TensorRandom for NoBroadcastMaterializationBackend {}

impl TensorFusion for NoBroadcastMaterializationBackend {}
impl TensorBuffer for NoBroadcastMaterializationBackend {}
impl SessionCachedDot for NoBroadcastMaterializationBackend {}
impl TensorDeviceTransfer for NoBroadcastMaterializationBackend {
    fn download_to_host(&mut self, _tensor: TensorRead<'_>) -> Result<Tensor> {
        Err(unexpected("download_to_host"))
    }

    fn upload_host_tensor(&mut self, _tensor: TensorRead<'_>) -> Result<Tensor> {
        Err(unexpected("upload_host_tensor"))
    }
}

#[test]
fn generic_read_exec_reduces_single_view_input() {
    let shape = [2usize, 3];
    let data = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let view = TensorView::f64(&shape, &data).unwrap();
    let inputs = [TensorRead::from_view(view)];
    let subscripts = Subscripts::parse("ij->i").unwrap();
    let tree = ContractionTree::optimize(&subscripts, &[&shape]).unwrap();

    let mut ctx = CpuEngine::serial();
    let result = {
        let exec = &mut ctx;
        eager_einsum_exec_read(exec, &inputs, &tree)
    }
    .unwrap();

    assert_eq!(result.shape(), &[2]);
    assert_eq!(result.as_slice::<f64>().unwrap(), &[9.0, 12.0]);
}

/// #2223 (T4): repeated-label diagonal extraction and embedding in eager einsum
/// pass `TensorRead` straight to `extract_diagonal_read` / `embed_diagonal_read`
/// without calling `to_contiguous_read`, with a live control proving `tensor_owned`
/// increments the counter.
#[test]
fn eager_einsum_repeated_label_diagonal_reads_without_to_contiguous_staging() {
    struct CountingDiagonalBackend {
        inner: CpuEngine,
        to_contiguous_calls: usize,
        extract_diagonal_calls: usize,
        embed_diagonal_calls: usize,
    }

    impl CountingDiagonalBackend {
        fn new() -> Self {
            Self {
                inner: CpuEngine::serial(),
                to_contiguous_calls: 0,
                extract_diagonal_calls: 0,
                embed_diagonal_calls: 0,
            }
        }
    }

    impl Engine for CountingDiagonalBackend {}

    impl TensorStructural for CountingDiagonalBackend {
        fn to_contiguous_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.to_contiguous_calls += 1;
            self.inner.to_contiguous_read(input)
        }

        fn copy_read_into(&mut self, src: TensorRead<'_>, dst: TensorWrite<'_>) -> Result<()> {
            self.inner.copy_read_into(src, dst)
        }

        fn reshape_read(&mut self, input: TensorRead<'_>, shape: &[usize]) -> Result<Tensor> {
            self.inner.reshape_read(input, shape)
        }

        fn transpose_read(&mut self, input: TensorRead<'_>, perm: &[usize]) -> Result<Tensor> {
            self.inner.transpose_read(input, perm)
        }

        fn broadcast_in_dim_read(
            &mut self,
            input: TensorRead<'_>,
            shape: &[usize],
            dims: &[usize],
        ) -> Result<Tensor> {
            self.inner.broadcast_in_dim_read(input, shape, dims)
        }

        fn cast_read(
            &mut self,
            input: TensorRead<'_>,
            to: tenferro_tensor::DType,
        ) -> Result<Tensor> {
            self.inner.cast_read(input, to)
        }

        fn extract_diagonal_read(
            &mut self,
            input: TensorRead<'_>,
            axis_a: usize,
            axis_b: usize,
        ) -> Result<Tensor> {
            self.extract_diagonal_calls += 1;
            self.inner.extract_diagonal_read(input, axis_a, axis_b)
        }

        fn embed_diagonal_read(
            &mut self,
            input: TensorRead<'_>,
            axis_a: usize,
            axis_b: usize,
        ) -> Result<Tensor> {
            self.embed_diagonal_calls += 1;
            self.inner.embed_diagonal_read(input, axis_a, axis_b)
        }

        fn tril_read(&mut self, input: TensorRead<'_>, k: i64) -> Result<Tensor> {
            self.inner.tril_read(input, k)
        }

        fn triu_read(&mut self, input: TensorRead<'_>, k: i64) -> Result<Tensor> {
            self.inner.triu_read(input, k)
        }
    }

    impl TensorElementwise for CountingDiagonalBackend {
        fn elementwise_read_into(
            &mut self,
            op: ElementwiseReadOp,
            inputs: &[TensorRead<'_>],
            out: TensorWrite<'_>,
        ) -> Result<()> {
            self.inner.elementwise_read_into(op, inputs, out)
        }
        fn add_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor> {
            self.inner.add_read(lhs, rhs)
        }
        fn sub_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor> {
            self.inner.sub_read(lhs, rhs)
        }
        fn mul_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor> {
            self.inner.mul_read(lhs, rhs)
        }
        fn neg_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.neg_read(input)
        }
        fn conj_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.conj_read(input)
        }
        fn div_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor> {
            self.inner.div_read(lhs, rhs)
        }
        fn abs_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.abs_read(input)
        }
        fn sign_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.sign_read(input)
        }
        fn maximum_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor> {
            self.inner.maximum_read(lhs, rhs)
        }
        fn minimum_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor> {
            self.inner.minimum_read(lhs, rhs)
        }
        fn compare_read(
            &mut self,
            lhs: TensorRead<'_>,
            rhs: TensorRead<'_>,
            dir: &CompareDir,
        ) -> Result<Tensor> {
            self.inner.compare_read(lhs, rhs, dir)
        }
        fn select_read(
            &mut self,
            pred: TensorRead<'_>,
            on_true: TensorRead<'_>,
            on_false: TensorRead<'_>,
        ) -> Result<Tensor> {
            self.inner.select_read(pred, on_true, on_false)
        }
        fn clamp_read(
            &mut self,
            input: TensorRead<'_>,
            lower: TensorRead<'_>,
            upper: TensorRead<'_>,
        ) -> Result<Tensor> {
            self.inner.clamp_read(input, lower, upper)
        }
    }

    impl TensorAnalytic for CountingDiagonalBackend {
        fn exp_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.exp_read(input)
        }
        fn log_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.log_read(input)
        }
        fn sin_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.sin_read(input)
        }
        fn cos_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.cos_read(input)
        }
        fn tanh_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.tanh_read(input)
        }
        fn sqrt_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.sqrt_read(input)
        }
        fn rsqrt_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.rsqrt_read(input)
        }
        fn pow_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor> {
            self.inner.pow_read(lhs, rhs)
        }
        fn expm1_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.expm1_read(input)
        }
        fn log1p_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.log1p_read(input)
        }
        fn erf_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.erf_read(input)
        }
        fn erfc_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
            self.inner.erfc_read(input)
        }
        fn xlogy_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> Result<Tensor> {
            self.inner.xlogy_read(lhs, rhs)
        }
    }

    impl TensorReduction for CountingDiagonalBackend {
        fn reduce_sum_read(&mut self, input: TensorRead<'_>, axes: &[usize]) -> Result<Tensor> {
            self.inner.reduce_sum_read(input, axes)
        }
        fn reduce_prod_read(&mut self, input: TensorRead<'_>, axes: &[usize]) -> Result<Tensor> {
            self.inner.reduce_prod_read(input, axes)
        }
        fn reduce_max_read(&mut self, input: TensorRead<'_>, axes: &[usize]) -> Result<Tensor> {
            self.inner.reduce_max_read(input, axes)
        }
        fn reduce_min_read(&mut self, input: TensorRead<'_>, axes: &[usize]) -> Result<Tensor> {
            self.inner.reduce_min_read(input, axes)
        }
    }

    impl TensorIndexing for CountingDiagonalBackend {
        fn gather_read(
            &mut self,
            operand: TensorRead<'_>,
            start_indices: TensorRead<'_>,
            config: &GatherConfig,
        ) -> Result<Tensor> {
            self.inner.gather_read(operand, start_indices, config)
        }
        fn scatter_read(
            &mut self,
            operand: TensorRead<'_>,
            scatter_indices: TensorRead<'_>,
            updates: TensorRead<'_>,
            config: &ScatterConfig,
        ) -> Result<Tensor> {
            self.inner
                .scatter_read(operand, scatter_indices, updates, config)
        }
        fn slice_read(&mut self, input: TensorRead<'_>, config: &SliceConfig) -> Result<Tensor> {
            self.inner.slice_read(input, config)
        }
        fn dynamic_slice_read(
            &mut self,
            input: TensorRead<'_>,
            starts: TensorRead<'_>,
            slice_sizes: &[usize],
        ) -> Result<Tensor> {
            self.inner.dynamic_slice_read(input, starts, slice_sizes)
        }
        fn dynamic_update_slice_read(
            &mut self,
            operand: TensorRead<'_>,
            update: TensorRead<'_>,
            starts: TensorRead<'_>,
        ) -> Result<Tensor> {
            self.inner
                .dynamic_update_slice_read(operand, update, starts)
        }
        fn pad_read(&mut self, input: TensorRead<'_>, config: &PadConfig) -> Result<Tensor> {
            self.inner.pad_read(input, config)
        }
        fn concatenate_read(&mut self, inputs: &[TensorRead<'_>], axis: usize) -> Result<Tensor> {
            self.inner.concatenate_read(inputs, axis)
        }
        fn reverse_read(&mut self, input: TensorRead<'_>, axes: &[usize]) -> Result<Tensor> {
            self.inner.reverse_read(input, axes)
        }
    }

    impl TensorDot for CountingDiagonalBackend {
        fn dot_general_read(
            &mut self,
            lhs: TensorRead<'_>,
            rhs: TensorRead<'_>,
            config: &DotGeneralConfig,
        ) -> Result<Tensor> {
            self.inner.dot_general_read(lhs, rhs, config)
        }
    }

    impl tenferro_tensor::TensorRandom for CountingDiagonalBackend {}

    impl TensorFusion for CountingDiagonalBackend {}
    impl TensorBuffer for CountingDiagonalBackend {}
    impl SessionCachedDot for CountingDiagonalBackend {}
    impl TensorDeviceTransfer for CountingDiagonalBackend {
        fn download_to_host(&mut self, tensor: TensorRead<'_>) -> Result<Tensor> {
            self.inner.download_to_host(tensor)
        }
        fn upload_host_tensor(&mut self, tensor: TensorRead<'_>) -> Result<Tensor> {
            self.inner.upload_host_tensor(tensor)
        }
    }

    let mut backend = CountingDiagonalBackend::new();

    // 1. Extract diagonal (`ii->i`) on a borrowed view: 0 `to_contiguous_read` calls.
    let mat_data = [1.0_f64, 2.0, 3.0, 4.0];
    let mat_shape = [2usize, 2];
    let mat_view = TensorView::f64(&mat_shape, &mat_data).unwrap();
    let diag_subscripts = Subscripts::parse("ii->i").unwrap();
    let diag_tree = ContractionTree::optimize(&diag_subscripts, &[&mat_shape]).unwrap();
    let diag = eager_einsum_exec_read(
        &mut backend,
        &[TensorRead::from_view(mat_view.clone())],
        &diag_tree,
    )
    .unwrap();
    assert_eq!(diag.shape(), &[2]);
    assert_eq!(diag.as_slice::<f64>().unwrap(), &[1.0, 4.0]);
    assert_eq!(backend.extract_diagonal_calls, 1);
    assert_eq!(backend.to_contiguous_calls, 0);

    // 2. Embed diagonal (`i->ii`) on a borrowed view: 0 `to_contiguous_read` calls.
    let vec_data = [2.0_f64, 5.0];
    let vec_shape = [2usize];
    let vec_view = TensorView::f64(&vec_shape, &vec_data).unwrap();
    let embed_subscripts = Subscripts::parse("i->ii").unwrap();
    let embed_tree = ContractionTree::optimize(&embed_subscripts, &[&vec_shape]).unwrap();
    let embedded = eager_einsum_exec_read(
        &mut backend,
        &[TensorRead::from_view(vec_view)],
        &embed_tree,
    )
    .unwrap();
    assert_eq!(embedded.shape(), &[2, 2]);
    assert_eq!(embedded.as_slice::<f64>().unwrap(), &[2.0, 0.0, 0.0, 5.0]);
    assert_eq!(backend.embed_diagonal_calls, 1);
    assert_eq!(backend.to_contiguous_calls, 0);

    // 3. Live positive control: the old `tensor_owned` path increments `to_contiguous_read` by 1.
    let labeled = LabeledTensor {
        tensor: TensorValue::View(mat_view),
        labels: vec![0, 0],
    };
    let _ = labeled.tensor_owned(&mut backend).unwrap();
    assert_eq!(backend.to_contiguous_calls, 1);
}
