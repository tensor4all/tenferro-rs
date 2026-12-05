//! Reproduce the accumulating CPU stencil comparison from tenferro-rs#2746.
#[path = "../tests/support/destination_stencil.rs"]
mod stencil;

use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

use tenferro_cpu::CpuEngine;
use tenferro_runtime::{
    ErasedExecutionContext, ExecutionEngine, InputSignature, PrepareCapability, Tensor, TensorRead,
};
use tenferro_tensor::{Dest, TensorWrite};

use stencil::{
    accumulate, accumulate_read, assert_bits, fixture, prepare_seeded, runtime, seeded_output,
    Stencil,
};

const SAMPLES: usize = 25;
const ARMS: [&str; 7] = [
    "raw",
    "borrow_once",
    "direct_checked",
    "provider_dispatch",
    "runtime_destination",
    "direct_allocate_copy",
    "runtime_owned_copy",
];

fn prime() {
    let start = Instant::now();
    while start.elapsed() < Duration::from_millis(250) {
        black_box(());
    }
}

fn bench(len: usize) {
    let (source, seed) = fixture(len);
    let mut raw = seed.clone();
    let x = Tensor::from_vec_col_major([source.len()], source.clone()).unwrap();
    let [mut borrowed, mut direct, mut provider, mut destination, mut copied, mut owned] =
        std::array::from_fn(|_| Tensor::from_vec_col_major([len], seed.clone()).unwrap());

    let mut engine = CpuEngine::serial();
    assert_eq!(engine.num_threads(), 1);
    let runtime = runtime(&engine);
    let target = engine.target();
    let reads = [TensorRead::from_tensor(&x)];
    let signature = InputSignature::from_reads(&reads).unwrap();
    let destination_plan = runtime
        .prepare_extension_destination(&target, &Stencil::Contribution, &signature)
        .unwrap();
    let PrepareCapability::Prepared(provider_plan) = runtime
        .prepare_extension_immediate(target.engine_id(), &Stencil::Contribution, &signature)
        .unwrap()
    else {
        panic!("expected prepared stencil")
    };
    let executor = provider_plan.executor().unwrap();
    let owned_plan = prepare_seeded(&runtime, &engine, &x, &owned);
    let x_slice = x.as_slice::<f64>().unwrap();
    let borrowed_slice = borrowed.as_slice_mut::<f64>().unwrap();

    let mut invoke = |arm: usize| {
        match arm {
            0 => accumulate(black_box(&source), black_box(&mut raw)),
            1 => accumulate(black_box(x_slice), black_box(&mut *borrowed_slice)),
            2 => accumulate_read(
                &TensorRead::from_tensor(black_box(&x)),
                TensorWrite::from_tensor(black_box(&mut direct)),
            )
            .unwrap(),
            3 => {
                // A control for the same provider bridge, including the cache
                // hand-off and unwind boundary, with prevalidated buffers.
                let inputs = [TensorRead::from_tensor(black_box(&x))];
                let dest = Dest::accumulate(black_box(&mut provider));
                let identity = engine.target().context_identity();
                let mut caches = engine.take_extension_caches();
                let result = catch_unwind(AssertUnwindSafe(|| {
                    let mut context =
                        ErasedExecutionContext::from_dyn(identity, engine.as_any_mut());
                    executor.execute_into(&mut context, &mut caches, &inputs, dest)
                }));
                engine.restore_extension_caches(caches);
                result.unwrap().unwrap();
            }
            4 => {
                let inputs = [TensorRead::from_tensor(black_box(&x))];
                runtime
                    .run_extension_into(
                        &mut engine,
                        &destination_plan,
                        &inputs,
                        Dest::accumulate(black_box(&mut destination)),
                    )
                    .unwrap();
            }
            5 => {
                let x = TensorRead::from_tensor(black_box(&x));
                let seed = TensorRead::from_tensor(black_box(&copied));
                let result = seeded_output(
                    x.as_slice::<f64>().unwrap(),
                    seed.as_slice::<f64>().unwrap(),
                )
                .unwrap();
                copied
                    .as_slice_mut::<f64>()
                    .unwrap()
                    .copy_from_slice(result.as_slice::<f64>().unwrap());
            }
            6 => {
                let inputs = [
                    TensorRead::from_tensor(black_box(&x)),
                    TensorRead::from_tensor(black_box(&owned)),
                ];
                let result = runtime
                    .run(&mut [&mut engine], &owned_plan, &inputs)
                    .unwrap()
                    .pop()
                    .unwrap()
                    .into_tensor(&mut engine)
                    .unwrap();
                owned
                    .as_slice_mut::<f64>()
                    .unwrap()
                    .copy_from_slice(result.as_slice::<f64>().unwrap());
            }
            _ => unreachable!(),
        }
    };

    for arm in 0..ARMS.len() {
        invoke(arm);
    }
    let calls = (262_144 / len).clamp(8, 2_048);
    let mut times = [[0.0; ARMS.len()]; SAMPLES];
    prime();
    for (sample, times) in times.iter_mut().enumerate() {
        for offset in 0..ARMS.len() {
            let arm = (sample + offset) % ARMS.len();
            let start = Instant::now();
            for _ in 0..calls {
                invoke(arm);
            }
            times[arm] = start.elapsed().as_secs_f64() * 1e9 / calls as f64;
        }
    }

    for output in [&borrowed, &direct, &provider, &destination, &copied, &owned] {
        assert_bits(output.as_slice::<f64>().unwrap(), &raw);
    }
    for (index, arm) in ARMS.into_iter().enumerate() {
        for (sample, times) in times.iter().enumerate() {
            let ns = times[index];
            println!("{len}\t{arm}\t{calls}\t{sample}\t{ns:.3}");
        }
    }
}

fn main() {
    for var in [
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ] {
        assert!(
            std::env::var_os(var).is_none(),
            "unset {var} before measurement"
        );
    }
    println!("elements\tarm\tcalls_per_sample\tsample\tns_per_update");
    for len in [16, 256, 4_096, 65_536] {
        bench(len);
    }
}
