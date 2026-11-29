//! The gathered-pairs step of a sampled einsum on a CUDA engine (#2808).
//!
//! The step result has one axis per label plus the configuration axis. The CUDA dot
//! takes a destination *view* of at most 8 modes, so a result of rank 11 was refused
//! when the executor wrote each chunk through a window view of it (a chunk that is a
//! plain batched dot with a contracted label: "destination view rank .. is not served";
//! one without a contracted label: the host-side accumulate, which cannot read a device
//! destination). The executor now contracts each chunk into an owned tensor and copies
//! it into its window. Both kinds of chunk are covered.
#![cfg(feature = "cuda")]

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::{
    EinsumSubscripts, SampleOptions, SampledEinsumPlan, SampledStepKind, Samples,
};
use tenferro_gpu::cuda::{download_tensor, gpu_available, upload_tensor, CudaDeviceId, CudaEngine};
use tenferro_tensor::Tensor;

use super::sampled_einsum::{operands, sizes, Lcg, Network};
use tenferro_tensor::DType;

/// `a[i, x0..x9]`, `b[k, x0..x9]` -> `[i, k, x0..x9]`, sampled on `(i, k)`: the
/// pairs step keeps the 10 batch labels, so its result has 11 modes.
///
/// With `contracted`, both operands also carry a label `12` of extent 3 that is
/// summed, so each chunk is a plain batched dot (the route of the rank error).
fn wide_pairs(contracted: bool) -> (Network, Samples) {
    let batch: Vec<u32> = (2..12).collect();
    let mut a = vec![0];
    a.extend(&batch);
    let mut b = vec![1];
    b.extend(&batch);
    if contracted {
        a.push(12);
        b.push(12);
    }
    let mut output = vec![0, 1];
    output.extend(&batch);
    let mut extents = vec![(0, 4), (1, 3)];
    extents.extend(batch.iter().map(|&l| (l, 2)));
    if contracted {
        extents.push((12, 3));
    }
    let net = Network {
        inputs: vec![a, b],
        output,
        sizes: sizes(&extents),
    };
    // Six distinct (i, k) pairs of the twelve: neither the full product nor an
    // outer select, so the step gathers pairs.
    let samples = Samples::new([0, 1], 6, vec![0, 3, 1, 2, 2, 3, 2, 0, 1, 1, 0, 2]);
    (net, samples)
}

fn run(dtype: DType, contracted: bool) {
    assert!(gpu_available(), "this test requires a CUDA device");
    let (net, samples) = wide_pairs(contracted);
    let mut rng = Lcg(2808);
    let host = operands(&mut rng, &net, dtype);
    let refs: Vec<&Tensor> = host.iter().collect();
    // A cap of 2048 elements: two pairs per chunk without the contracted label
    // (1024 elements per operand row), one pair per chunk with it (3072); either
    // way several chunks, so every window position is written.
    let options = SampleOptions::default()
        .max_chunk_elements(2 * 1024)
        .outer_select_ratio(0.0);
    let spec: EinsumSubscripts = net.subscripts();
    let plan = SampledEinsumPlan::prepare(refs.as_slice(), &spec, &samples, &options).unwrap();
    let step = &plan.report().steps[0];
    assert!(
        matches!(step.kind, SampledStepKind::Pairs { chunks } if chunks > 1),
        "the step must gather pairs in several chunks, got {:?}",
        step.kind
    );
    assert_eq!(plan.output_shape().len(), 11, "rows plus ten batch labels");

    let expected = plan
        .execute_with_stats(refs.as_slice(), &mut CpuEngine::serial())
        .unwrap()
        .0;

    let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let device: Vec<Tensor> = host
        .iter()
        .map(|t| upload_tensor(engine.runtime(), t).unwrap())
        .collect();
    let device_refs: Vec<&Tensor> = device.iter().collect();
    let (y, stats) = plan
        .execute_with_stats(device_refs.as_slice(), &mut engine)
        .unwrap();
    assert!(stats.gathered_rows > 0, "the run gathered nothing");
    assert!(stats.chunks > 1);
    let got = download_tensor(engine.runtime(), &y).unwrap();
    assert_eq!(got.shape(), expected.shape());
    match dtype {
        DType::F64 => {
            let (g, e) = (
                got.as_slice::<f64>().unwrap(),
                expected.as_slice::<f64>().unwrap(),
            );
            for (g, e) in g.iter().zip(e) {
                assert!((g - e).abs() <= 1e-12 * (1.0 + e.abs()), "{g} vs {e}");
            }
        }
        DType::C64 => {
            let (g, e) = (
                got.as_slice::<Complex64>().unwrap(),
                expected.as_slice::<Complex64>().unwrap(),
            );
            for (g, e) in g.iter().zip(e) {
                assert!((g - e).norm() <= 1e-12 * (1.0 + e.norm()), "{g} vs {e}");
            }
        }
        other => panic!("unexpected dtype {other:?}"),
    }
}

#[test]
#[ignore]
fn cuda_pairs_step_with_a_rank_eleven_result_matches_the_host_f64() {
    run(DType::F64, false);
    run(DType::F64, true);
}

#[test]
#[ignore]
fn cuda_pairs_step_with_a_rank_eleven_result_matches_the_host_c64() {
    run(DType::C64, false);
    run(DType::C64, true);
}
