use super::abs_sum_or_fallback;
use tenferro_tensor::Error;

#[test]
fn fallback_runs_only_for_the_fused_hook_refusal() {
    let refused: tenferro_tensor::Result<u8> = Err(Error::unsupported(
        "reduce_abs_sum",
        "backend does not implement fused absolute-sum reduction",
    ));
    assert_eq!(abs_sum_or_fallback(refused, || Ok(7)).unwrap(), 7);

    let unrelated: tenferro_tensor::Result<u8> =
        Err(Error::unsupported("reduce_sum", "some other hook"));
    let error = abs_sum_or_fallback(unrelated, || Ok(7)).unwrap_err();
    assert!(matches!(
        error,
        Error::Unsupported {
            op: "reduce_sum",
            ..
        }
    ));
}
