use super::{single_output_tensor, XlaExecutor, XlaExecutorOptions};
use crate::Error;
use tenferro_runtime::GraphCompiler;
use tenferro_tensor::Tensor;

#[test]
fn executor_options_and_debug_are_directly_covered() {
    let options = XlaExecutorOptions::default();
    let executor = XlaExecutor::new(options);

    assert_eq!(executor.options(), options);
    assert!(!executor.has_loaded_pjrt_plugin());
    assert_eq!(format!("{options:?}"), "XlaExecutorOptions");
    assert!(format!("{executor:?}").contains("has_loaded_pjrt_plugin"));
}

#[test]
fn default_executor_reports_missing_pjrt_before_dispatch() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.from_vec_col_major(vec![1], vec![2.0_f64]).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&x.neg().unwrap()], &[]).unwrap();
    let input = Tensor::from_vec_col_major(vec![1], vec![2.0_f64]).unwrap();

    let err = XlaExecutor::default()
        .run_many_with_inputs(program.program(), &[&input])
        .unwrap_err();
    assert!(matches!(
        err,
        Error::PjrtFeatureDisabled | Error::PjrtPluginNotLoaded
    ));
    let err = XlaExecutor::default()
        .run_with_inputs(program.program(), &[&input])
        .unwrap_err();
    assert!(matches!(
        err,
        Error::PjrtFeatureDisabled | Error::PjrtPluginNotLoaded
    ));

    #[cfg(feature = "pjrt")]
    {
        let err = XlaExecutor::default()
            .compile(program.program())
            .unwrap_err();
        assert!(matches!(err, Error::PjrtPluginNotLoaded));
        let err = XlaExecutor::default()
            .compile_compiled(&program)
            .unwrap_err();
        assert!(matches!(err, Error::PjrtPluginNotLoaded));
    }
}

#[test]
fn single_output_tensor_rejects_zero_or_multiple_outputs() {
    let tensor = Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap();
    assert_eq!(
        single_output_tensor(vec![tensor.duplicate().unwrap()])
            .unwrap()
            .as_slice::<f64>()
            .unwrap(),
        &[1.0]
    );

    let err = single_output_tensor(Vec::new()).unwrap_err();
    assert!(
        err.to_string().contains("got 0"),
        "expected zero-output error, got {err:?}"
    );

    let err = single_output_tensor(vec![tensor.duplicate().unwrap(), tensor]).unwrap_err();
    assert!(
        err.to_string().contains("got 2"),
        "expected multi-output error, got {err:?}"
    );
}
