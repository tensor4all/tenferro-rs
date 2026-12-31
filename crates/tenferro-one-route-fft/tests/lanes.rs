//! The FFT in the lanes of a CPU engine (E4).

use num_complex::Complex64;
use tenferro_core::{op::apply, tensor::Tensor};
use tenferro_cpu::one_route::{engine, serial, CpuEngineExt};
use tenferro_one_route_fft::{C2c, Direction, Normalisation};

fn values(tensor: &Tensor) -> Vec<Complex64> {
    let tensor = tensor.map().unwrap();
    let host = tensor.host::<Complex64>().unwrap();
    host.data().to_vec()
}

#[test]
fn transforms_in_lanes_equal_serial_ones_and_reuse_plans_and_scratch() {
    let pool = threadteam::Pool::builder().threads(4).build().unwrap();
    let mut pooled = engine(pool);
    let shares = [1, 2, 1];
    // Along the second axis the kernel gathers every line in scratch.
    let op = C2c {
        axis: 1,
        direction: Direction::Forward,
        normalisation: Normalisation::Ortho,
    };
    let inputs: Vec<Tensor> = (0..shares.len())
        .map(|lane| {
            let value = |i: usize| Complex64::new((i * i % 7) as f64, (i + lane) as f64);
            let data: Vec<_> = (0..3 * 127).map(value).collect();
            Tensor::new([3, 127], &data).unwrap().into_dyn()
        })
        .collect();
    let expected: Vec<_> = inputs
        .iter()
        .map(|x| values(&apply(&op, &mut serial(), [x]).unwrap()))
        .collect();

    let mut scratch = 0;
    for round in 0..3 {
        let results = pooled.with_lanes(&shares, |i, lane| {
            values(&apply(&op, lane, [&inputs[i]]).unwrap())
        });
        // The same kernel on one thread each: equal bit by bit.
        assert_eq!(results.unwrap(), expected);
        let usage = pooled.cache_usage();
        assert_eq!(usage.plans, 1);
        assert!(usage.scratch_bytes >= shares.len() * 127 * size_of::<Complex64>());
        assert!(round == 0 || usage.scratch_bytes == scratch);
        scratch = usage.scratch_bytes;
    }
}
