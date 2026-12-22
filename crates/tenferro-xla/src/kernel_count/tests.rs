use super::*;

/// Optimized HLO in the shape XLA:GPU writes for a stable softmax over the
/// contiguous axis: one row-reduction fusion for the max, one for the sum,
/// one loop fusion for the normalization.
const SOFTMAX_THREE_FUSIONS: &str = "\
HloModule jit_main, entry_computation_layout={(f64[2,3]{1,0})->f64[2,3]{1,0}}

%region_max (a: f64[], b: f64[]) -> f64[] {
  %a = f64[] parameter(0)
  %b = f64[] parameter(1)
  ROOT %m = f64[] maximum(%a, %b)
}

%fused_max (p0: f64[2,3]) -> f64[3] {
  %p0 = f64[2,3]{1,0} parameter(0)
  %c = f64[] constant(-inf)
  ROOT %r = f64[3]{0} reduce(%p0, %c), dimensions={0}, to_apply=%region_max
}

ENTRY %main.12 (Arg_0.1: f64[2,3]) -> f64[2,3] {
  %Arg_0.1 = f64[2,3]{1,0} parameter(0)
  %max_fusion = f64[3]{0} fusion(%Arg_0.1), kind=kInput, calls=%fused_max
  %sum_fusion = f64[3]{0} fusion(%Arg_0.1, %max_fusion), kind=kInput, calls=%fused_sum
  ROOT %div_fusion = f64[2,3]{1,0} fusion(%Arg_0.1, %max_fusion, %sum_fusion), kind=kLoop, calls=%fused_div
}
";

#[test]
fn counts_entry_fusions_and_skips_nested_computations() {
    let count = count_optimized_hlo_kernels(SOFTMAX_THREE_FUSIONS).unwrap();
    assert_eq!(
        count,
        HloKernelCount {
            kernels: 3,
            fusions: 3,
            custom_calls: 0,
            opcodes: vec!["fusion".into(), "fusion".into(), "fusion".into()],
        }
    );
}

#[test]
fn counts_custom_calls_and_unfused_ops_but_not_free_ops() {
    let hlo = "\
HloModule m
ENTRY main {
  p0 = f32[2,3]{1,0} parameter(0)
  p1 = f32[3,4]{1,0} parameter(1)
  c = f32[] constant(1)
  gemm = (f32[2,4]{1,0}, s8[0]{0}) custom-call(p0, p1), custom_call_target=\"__cublas$gemm\"
  gte = f32[2,4]{1,0} get-tuple-element(gemm), index=0
  b = f32[8]{0} bitcast(gte)
  cp = f32[8]{0} copy(b)
  ROOT t = (f32[8]{0}, f32[]) tuple(cp, c)
}
";
    let count = count_optimized_hlo_kernels(hlo).unwrap();
    assert_eq!(count.kernels, 2);
    assert_eq!(count.fusions, 0);
    assert_eq!(count.custom_calls, 1);
    assert_eq!(count.opcodes, vec!["custom-call", "copy"]);
}

#[test]
fn empty_entry_has_zero_kernels() {
    let hlo = "HloModule m\nENTRY %e (p: f32[]) -> f32[] {\n  ROOT %p = f32[] parameter(0)\n}\n";
    assert_eq!(
        count_optimized_hlo_kernels(hlo).unwrap(),
        HloKernelCount::default()
    );
}

#[test]
fn rejects_missing_entry_unclosed_entry_and_unreadable_lines() {
    for text in [
        "HloModule m\n",
        "HloModule m\nENTRY e {\n  p = f32[] parameter(0)\n",
        "HloModule m\nENTRY e {\n  not an instruction\n}\n",
        "HloModule m\nENTRY e {\n  t = (f32[], f32[] tuple(a, b)\n}\n",
    ] {
        let err = count_optimized_hlo_kernels(text).unwrap_err();
        assert!(
            matches!(err, Error::InvalidProgram { .. }),
            "unexpected error {err:?} for {text:?}"
        );
    }
}

#[test]
fn unfused_count_skips_constants_and_non_stablehlo_lines() {
    let module = StableHloModule::new(
        "module {\n\
         \x20 func.func @main(%arg0: tensor<3xf64>) -> tensor<3xf64> {\n\
         \x20   %0 = stablehlo.constant dense<1.0> : tensor<3xf64>\n\
         \x20   %1 = stablehlo.add %arg0, %0 : tensor<3xf64>\n\
         \x20   %2 = \"stablehlo.reduce\"(%1) : (tensor<3xf64>) -> tensor<f64>\n\
         \x20   %3 = stablehlo.exponential %1 : tensor<3xf64>\n\
         \x20   return %3 : tensor<3xf64>\n\
         \x20 }\n\
         }\n"
        .to_string(),
    );
    assert_eq!(count_unfused_stablehlo_ops(&module), 3);
}
