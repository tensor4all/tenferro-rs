use std::mem::MaybeUninit;

use crate::simd_math::{self, VectorKernel};
use crate::tests::simd_math_cases as cases;
use crate::CpuEngine;
use tenferro_tensor::{Tensor, TensorAnalytic, TensorRead, TensorView, TypedTensorView};

const ROUTED_PATH: &str = if cfg!(feature = "simd-math") {
    "cpu-operator/contiguous-simd-math-on"
} else {
    "cpu-operator/contiguous-simd-math-off"
};
const STRIDED_PATH: &str = "cpu-operator/strided-scalar";

fn f64_log1p_provider_table() -> Vec<(u64, u64)> {
    #[cfg(feature = "simd-math")]
    {
        cases::without_min_subnormal::<f64>(cases::F64_LOG1P)
    }
    #[cfg(not(feature = "simd-math"))]
    {
        cases::F64_LOG1P.to_vec()
    }
}

fn f32_log1p_provider_table() -> Vec<(u32, u32)> {
    #[cfg(feature = "simd-math")]
    {
        cases::without_min_subnormal::<f32>(cases::F32_LOG1P)
    }
    #[cfg(not(feature = "simd-math"))]
    {
        cases::F32_LOG1P.to_vec()
    }
}

fn run_f64_operator(engine: &mut CpuEngine, op: &'static str, input: &[f64]) -> Vec<f64> {
    let tensor = Tensor::from_vec_col_major(vec![input.len()], input.to_vec()).unwrap();
    let out = match op {
        "log1p" => engine.log1p_read(TensorRead::from_tensor(&tensor)),
        "expm1" => engine.expm1_read(TensorRead::from_tensor(&tensor)),
        _ => unreachable!("unsupported op"),
    }
    .unwrap();
    out.as_slice::<f64>().unwrap().to_vec()
}

fn run_f32_operator(engine: &mut CpuEngine, op: &'static str, input: &[f32]) -> Vec<f32> {
    let tensor = Tensor::from_vec_col_major(vec![input.len()], input.to_vec()).unwrap();
    let out = match op {
        "log1p" => engine.log1p_read(TensorRead::from_tensor(&tensor)),
        "expm1" => engine.expm1_read(TensorRead::from_tensor(&tensor)),
        _ => unreachable!("unsupported op"),
    }
    .unwrap();
    out.as_slice::<f32>().unwrap().to_vec()
}

fn run_f64_strided_operator(engine: &mut CpuEngine, op: &'static str, input: &[f64]) -> Vec<f64> {
    let mut storage = Vec::with_capacity(input.len() * 2);
    for &value in input {
        storage.push(value);
        storage.push(f64::from_bits(0x3ff0_0000_0000_0000));
    }
    let view = TypedTensorView::from_slice(vec![input.len()], vec![2isize], 0, &storage).unwrap();
    let out = match op {
        "log1p" => engine.log1p_read(TensorRead::from_view(TensorView::F64(view))),
        "expm1" => engine.expm1_read(TensorRead::from_view(TensorView::F64(view))),
        _ => unreachable!("unsupported op"),
    }
    .unwrap();
    out.as_slice::<f64>().unwrap().to_vec()
}

fn run_f32_strided_operator(engine: &mut CpuEngine, op: &'static str, input: &[f32]) -> Vec<f32> {
    let mut storage = Vec::with_capacity(input.len() * 2);
    for &value in input {
        storage.push(value);
        storage.push(f32::from_bits(0x3f80_0000));
    }
    let view = TypedTensorView::from_slice(vec![input.len()], vec![2isize], 0, &storage).unwrap();
    let out = match op {
        "log1p" => engine.log1p_read(TensorRead::from_view(TensorView::F32(view))),
        "expm1" => engine.expm1_read(TensorRead::from_view(TensorView::F32(view))),
        _ => unreachable!("unsupported op"),
    }
    .unwrap();
    out.as_slice::<f32>().unwrap().to_vec()
}

#[test]
fn cpu_operator_log1p_expm1_match_the_mpfr_table() {
    let mut engine = CpuEngine::serial();
    let f64_log1p = f64_log1p_provider_table();
    let worst_f64_log1p =
        cases::check_cycles::<f64, _>("log1p", ROUTED_PATH, &f64_log1p, |input| {
            run_f64_operator(&mut engine, "log1p", input)
        });
    let worst_f64_expm1 =
        cases::check_cycles::<f64, _>("expm1", ROUTED_PATH, cases::F64_EXPM1, |input| {
            run_f64_operator(&mut engine, "expm1", input)
        });
    let f32_log1p = f32_log1p_provider_table();
    let worst_f32_log1p =
        cases::check_cycles::<f32, _>("log1p", ROUTED_PATH, &f32_log1p, |input| {
            run_f32_operator(&mut engine, "log1p", input)
        });
    let worst_f32_expm1 =
        cases::check_cycles::<f32, _>("expm1", ROUTED_PATH, cases::F32_EXPM1, |input| {
            run_f32_operator(&mut engine, "expm1", input)
        });
    println!(
        "contiguous operator ({ROUTED_PATH}) worst distances: \
         f64 log1p={worst_f64_log1p} expm1={worst_f64_expm1} \
         f32 log1p={worst_f32_log1p} expm1={worst_f32_expm1}"
    );
    assert!(
        worst_f64_log1p <= 2
            && worst_f64_expm1 <= 2
            && worst_f32_log1p <= 2
            && worst_f32_expm1 <= 2
    );
}

#[test]
fn cpu_operator_strided_scalar_path_matches_the_mpfr_table() {
    let mut engine = CpuEngine::serial();
    // A length-one layout is contiguous whatever its stride, so in the
    // `simd-math` build it takes the SIMD route; the no-default run covers the
    // scalar length-one case. Nondegenerate strided buffers keep the full table.
    let strided_lengths: &[usize] = if cfg!(feature = "simd-math") {
        &cases::BUFFER_LENGTHS[1..]
    } else {
        &cases::BUFFER_LENGTHS
    };
    let worst_f64_log1p = cases::check_cycles_over_lengths::<f64, _>(
        "log1p",
        STRIDED_PATH,
        strided_lengths,
        cases::F64_LOG1P,
        |input| run_f64_strided_operator(&mut engine, "log1p", input),
    );
    let worst_f64_expm1 =
        cases::check_cycles::<f64, _>("expm1", STRIDED_PATH, cases::F64_EXPM1, |input| {
            run_f64_strided_operator(&mut engine, "expm1", input)
        });
    let worst_f32_log1p = cases::check_cycles_over_lengths::<f32, _>(
        "log1p",
        STRIDED_PATH,
        strided_lengths,
        cases::F32_LOG1P,
        |input| run_f32_strided_operator(&mut engine, "log1p", input),
    );
    let worst_f32_expm1 =
        cases::check_cycles::<f32, _>("expm1", STRIDED_PATH, cases::F32_EXPM1, |input| {
            run_f32_strided_operator(&mut engine, "expm1", input)
        });
    println!(
        "strided scalar operator worst distances: \
         f64 log1p={worst_f64_log1p} expm1={worst_f64_expm1} \
         f32 log1p={worst_f32_log1p} expm1={worst_f32_expm1}"
    );
    assert!(
        worst_f64_log1p <= 2
            && worst_f64_expm1 <= 2
            && worst_f32_log1p <= 2
            && worst_f32_expm1 <= 2
    );
}

#[test]
fn simd_adapter_accepts_supported_inputs_when_enabled_and_declines_when_disabled() {
    let src64 = [0.5f64, 1.0];
    let mut dst64 = vec![MaybeUninit::<f64>::uninit(); src64.len()];
    let applied64 = simd_math::apply(VectorKernel::Log1p, &src64, &mut dst64);
    #[cfg(feature = "simd-math")]
    {
        assert!(applied64);
        for slot in &dst64 {
            // SAFETY: the enabled adapter returned `true`, so every slot was written.
            let value = unsafe { slot.assume_init() };
            assert!(value.is_finite());
        }
    }
    #[cfg(not(feature = "simd-math"))]
    {
        assert!(!applied64);
        // The destination is unwritten after a decline: inspect nothing in it.
        let _ = &mut dst64;
    }

    let src32 = [0.5f32, 1.0];
    let mut dst32 = vec![MaybeUninit::<f32>::uninit(); src32.len()];
    let applied32 = simd_math::apply(VectorKernel::Expm1, &src32, &mut dst32);
    #[cfg(feature = "simd-math")]
    {
        assert!(applied32);
        for slot in &dst32 {
            // SAFETY: the enabled adapter returned `true`, so every slot was written.
            let value = unsafe { slot.assume_init() };
            assert!(value.is_finite());
        }
    }
    #[cfg(not(feature = "simd-math"))]
    {
        assert!(!applied32);
        // The destination is unwritten after a decline: inspect nothing in it.
        let _ = &mut dst32;
    }

    // Unsupported element types decline in both configurations.
    let isrc = [1i32, 2];
    let mut idst = vec![MaybeUninit::<i32>::uninit(); isrc.len()];
    assert!(!simd_math::apply(VectorKernel::Log1p, &isrc, &mut idst));
}

#[test]
fn comparator_rejects_zero_for_a_tiny_nonzero_reference() {
    let (input64, expected64) = *cases::F64_LOG1P
        .iter()
        .find(|(input, expected)| *input == 1 && *expected == 1)
        .unwrap();
    let err64 =
        cases::check_case::<f64>("log1p", "comparator-negative", input64, 0, expected64, 0.0)
            .unwrap_err();
    assert!(
        err64.contains("expected a finite nonzero result"),
        "comparator accepted zero for a min-subnormal reference: {err64}"
    );

    let (input32, expected32) = *cases::F32_EXPM1
        .iter()
        .find(|(input, expected)| *input == 1 && *expected == 1)
        .unwrap();
    let err32 =
        cases::check_case::<f32>("expm1", "comparator-negative", input32, 0, expected32, 0.0)
            .unwrap_err();
    assert!(
        err32.contains("expected a finite nonzero result"),
        "comparator accepted zero for a min-subnormal reference: {err32}"
    );
}

/// Reproducer through the routed CPU operator; ignored until the provider is corrected.
#[test]
#[ignore = "blocked on elem-simd-math 0.1.3: log1p(±min_subnormal) returns +0; separate correction"]
fn f64_log1p_min_subnormal_cpu_operator_provider_reproducer() {
    let mut engine = CpuEngine::serial();
    let worst = cases::check_cycles::<f64, _>("log1p", ROUTED_PATH, cases::F64_LOG1P, |input| {
        run_f64_operator(&mut engine, "log1p", input)
    });
    assert!(worst <= 2);
}

#[test]
#[ignore = "blocked on elem-simd-math 0.1.3: log1p(±min_subnormal) returns +0; separate correction"]
fn f32_log1p_min_subnormal_cpu_operator_provider_reproducer() {
    let mut engine = CpuEngine::serial();
    let worst = cases::check_cycles::<f32, _>("log1p", ROUTED_PATH, cases::F32_LOG1P, |input| {
        run_f32_operator(&mut engine, "log1p", input)
    });
    assert!(worst <= 2);
}
