//! The CUDA kernel against that of the host: operands with gaps, conjugates,
//! scaling and every kind of target (K4, O1).
//!
//! Run each allocator once:
//!
//! ```text
//! TENFERRO_CUDA_ALLOCATOR=<vmm|pool> cargo test --locked -j4 -p tenferro-one-route-fft \
//!   --features cuda --test cuda_fft_matrix -- --ignored --nocapture --test-threads=1
//! ```
//!
//! A test fails without a device; it never skips itself.

#![cfg(feature = "cuda")]

mod device;

use device::{close, compact, on_device, plans, stats, tensor, values, wave};
use num_complex::{Complex, Complex32, Complex64};
use tenferro_core::{
    engine::{Capability, Engine, EngineTarget},
    layout::Layout,
    op::{
        apply, run_into, run_into_with_modes, Call, Combine, Dims, Error, Input, Meta, Metas, Op,
        Operand, Shapes, Support,
    },
    storage::Domain,
    target::{Coeff, TargetMeta, TargetMode},
    tensor::{DType, Tensor, TensorError},
};
use tenferro_cpu::one_route::serial;
use tenferro_gpu::cuda::{
    cudarc::driver::sys,
    one_route::{CudaExt, Memory},
};
use tenferro_one_route_fft::{cuda::plan_stats, C2c, Direction, Normalisation};

/// All six conventions along `axis`.
fn ops(axis: usize) -> Vec<C2c> {
    let mut ops = Vec::new();
    for direction in [Direction::Forward, Direction::Inverse] {
        for normalisation in [
            Normalisation::Forward,
            Normalisation::Backward,
            Normalisation::Ortho,
        ] {
            ops.push(C2c {
                axis: axis as isize,
                direction,
                normalisation,
            });
        }
    }
    ops
}

fn single(x: &Tensor) -> Tensor {
    let narrow = |v: Complex64| Complex::new(v.re as f32, v.im as f32);
    let x_values: Vec<Complex32> = values::<Complex64>(x).into_iter().map(narrow).collect();
    compact(x.layout().dims(), &x_values)
}

fn input(x: &Tensor, conj: bool) -> Input<'_> {
    if conj {
        Input::from(x).conj()
    } else {
        Input::from(x)
    }
}

type Part = fn(&Tensor) -> Result<Tensor, TensorError>;

/// Parts of a tensor of rank three whose extents are at least two.
const PARTS: [Part; 5] = [
    |x| x.slice(2, 1..2, 1),
    |x| x.slice(0, 1..x.layout().dims()[0], 1),
    |x| x.slice(1, 0..x.layout().dims()[1], 2),
    |x| x.permute(&[2, 0, 1]),
    |x| x.slice(0, 0..x.layout().dims()[0], -1)?.permute(&[1, 0, 2]),
];

#[test]
fn a_device_supports_what_the_host_supports() {
    let targets = [
        EngineTarget::host(),
        EngineTarget::device(Domain::new()).with(Capability::COMBINE),
    ];
    let meta = Meta::new(DType::C64, Dims::new(&[4, 3]));
    let layouts = [
        Layout::compact(&[4, 3]).unwrap(),
        Layout::new(&[4, 3], &[1, 5], 0).unwrap(),
    ];
    let combine = TargetMode::Combine {
        alpha: Coeff::real(2.0),
        beta: Coeff::real(0.0),
    };
    for op in ops(0) {
        for (index, layout) in layouts.iter().enumerate() {
            for mode in [TargetMode::Overwrite, combine] {
                let [host, device] = targets.each_ref().map(|target| {
                    let y = TargetMeta {
                        placement: target.placement(),
                        ..TargetMeta::host(&meta, layout, mode)
                    };
                    op.support(target, std::slice::from_ref(&meta), &[y])
                });
                assert_eq!(host, device);
                let direct = index == 0 && mode == TargetMode::Overwrite;
                assert_eq!(host == Support::Native, direct);
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn every_operand_and_normalisation_agrees_with_the_cpu() {
    on_device(|mut gpu| {
        let mut cpu = serial();
        let mut cases = 0;
        for dims in [[8, 3, 2], [3, 5, 2], [2, 7, 4], [31, 2, 2]] {
            let double = tensor(&dims);
            for x in [single(&double), double] {
                let there = x.to_device(&mut gpu).unwrap();
                let whole: Part = |x| x.permute(&[0, 1, 2]);
                for part in PARTS.into_iter().chain([whole]) {
                    let (x, there) = (part(&x).unwrap(), part(&there).unwrap());
                    for op in (0..3).flat_map(ops) {
                        for conj in [false, true] {
                            let before = (cpu.usage().packed, gpu.usage().packed);
                            let expected = apply(&op, &mut cpu, [input(&x, conj)]).unwrap();
                            let y = apply(&op, &mut gpu, [input(&there, conj)]).unwrap();
                            let packed = cpu.usage().packed - before.0;
                            assert_eq!(gpu.usage().packed - before.1, packed, "{op:?}");
                            close(&y.to_host(&mut gpu).unwrap(), &expected);
                            cases += 1;
                        }
                    }
                }
            }
        }
        println!("{cases} cases");
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_donated_operand_is_conjugated_transformed_and_scaled_in_place() {
    on_device(|mut gpu| {
        let x = tensor(&[6, 5, 2]);
        for x in [single(&x), x] {
            for op in (0..3).flat_map(ops) {
                for conj in [false, true] {
                    let expected = apply(&op, &mut serial(), [input(&x, conj)]).unwrap();
                    let there = Input::from(x.to_device(&mut gpu).unwrap());
                    let there = if conj { there.conj() } else { there };
                    let before = stats(&mut gpu);
                    let y = apply(&op, &mut gpu, [there]).unwrap();
                    let after = stats(&mut gpu);
                    assert_eq!(after.barriers, before.barriers + 1);
                    let scales = !matches!(
                        (op.normalisation, op.direction),
                        (Normalisation::Forward, Direction::Inverse)
                            | (Normalisation::Backward, Direction::Forward)
                    );
                    let launches = u64::from(conj) + u64::from(scales);
                    assert_eq!(after.launches, before.launches + launches, "{op:?}");
                    close(&y.to_host(&mut gpu).unwrap(), &expected);
                }
            }
        }
    });
}

/// All `C64` elements of the memory of its operand, gaps included.
#[derive(Debug)]
struct Whole(usize);

impl Op for Whole {
    fn infer(&self, _: &mut Shapes, _: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(Meta::new(DType::C64, Dims::new(&[self.0])));
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        Support::Native
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let [Operand::Read { view, .. }] = x else {
            return Err(Error::Shape);
        };
        let token = e.submission_token(&mut y[0])?;
        let from = view.device::<Memory>().ok_or(Error::Placement)?;
        let to = y[0].device::<Memory>().ok_or(Error::Placement)?;
        // SAFETY: both memories hold so many elements, and all are written.
        unsafe {
            e.with_raw(Vec::new(), |scope| {
                let (from, to) = (scope.read(from)?, scope.write(to)?);
                sys::cuMemcpyDtoDAsync_v2(to, from, 16 * self.0, scope.stream())
                    .result()
                    .map_err(|error| Error::Device(error.to_string()))
            })?;
            y[0].finish_enqueued(token)
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn every_target_agrees_with_the_cpu_and_keeps_its_gaps() {
    on_device(|mut gpu| {
        let x = tensor(&[4, 6]);
        let there = x.to_device(&mut gpu).unwrap();
        // The targets are parts of a tensor with these extents.
        let whole = [7, 13];
        let count: usize = whole.iter().product();
        let old: Vec<Complex64> = wave(count).iter().map(|v| v * 3.0 + 1.0).collect();
        let index: Vec<i64> = (0..count as i64).collect();
        let targets: [Part; 4] = [
            |y| y.slice(0, 0..4, 1)?.slice(1, 0..6, 1),
            |y| y.slice(0, 2..6, 1)?.slice(1, 1..13, 2),
            |y| y.slice(0, 1..7, 1)?.slice(1, 3..7, -1)?.permute(&[1, 0]),
            |y| y.slice(1, 0..4, 1)?.slice(0, 0..6, 1)?.permute(&[1, 0]),
        ];
        let combine = |alpha, beta| TargetMode::Combine { alpha, beta };
        let modes = [
            TargetMode::Overwrite,
            combine(Coeff::complex(0.5, -2.0), Coeff::real(0.0)),
            combine(Coeff::real(1.0), Coeff::real(1.0)),
            combine(Coeff::complex(-1.5, 0.5), Coeff::complex(0.25, 3.0)),
        ];
        for (target, mode) in targets.iter().flat_map(|y| modes.map(|mode| (y, mode))) {
            for op in (0..2).flat_map(ops) {
                let run = |engine: &mut Engine, x: &Tensor, y: &mut Tensor| {
                    let staged = engine.usage().staged;
                    let y = std::slice::from_mut(y);
                    run_into_with_modes(&op, engine, [x], y, &[mode]).unwrap();
                    engine.usage().staged - staged
                };
                let mut cpu_y = target(&compact(&whole, &old)).unwrap();
                assert_eq!(run(&mut serial(), &x, &mut cpu_y), 24);
                let made = compact(&whole, &old).to_device(&mut gpu).unwrap();
                let mut y = target(&made).unwrap();
                drop(made);
                assert_eq!(run(&mut gpu, &there, &mut y), 24);

                // Also reads the target back through its gaps.
                let packed = apply(&Combine, &mut serial(), [&cpu_y]).unwrap();
                close(&y.to_host(&mut gpu).unwrap(), &packed);
                let places = target(&compact(&whole, &index)).unwrap();
                let places = apply(&Combine, &mut serial(), [&places]).unwrap();
                let places = values::<i64>(&places);
                let all = apply(&Whole(count), &mut gpu, [&y]).unwrap();
                let all = values::<Complex64>(&all.to_host(&mut gpu).unwrap());
                for (index, (now, old)) in all.iter().zip(&old).enumerate() {
                    let written = places.contains(&(index as i64));
                    assert!(written || now == old, "the gap {index} has changed");
                }
            }
        }
    });
}

#[test]
#[ignore = "requires CUDA"]
fn beta_zero_never_reads_the_old_values() {
    on_device(|mut gpu| {
        let x = tensor(&[8, 3]);
        let there = x.to_device(&mut gpu).unwrap();
        let nan = Complex64::new(f64::NAN, f64::NAN);
        let old = compact(&[8, 3], &[nan; 24]);
        let mode = TargetMode::Combine {
            alpha: Coeff::real(1.0),
            beta: Coeff::real(0.0),
        };
        for op in ops(0) {
            let expected = apply(&op, &mut serial(), [&x]).unwrap();
            let mut y = old.to_device(&mut gpu).unwrap();
            let staged = gpu.usage().staged;
            let out = std::slice::from_mut(&mut y);
            run_into_with_modes(&op, &mut gpu, [&there], out, &[mode]).unwrap();
            assert_eq!(gpu.usage().staged, staged + 24);
            close(&y.to_host(&mut gpu).unwrap(), &expected);
            // A compact target is overwritten without a temporary.
            let mut y = old.to_device(&mut gpu).unwrap();
            let staged = gpu.usage().staged;
            run_into(&op, &mut gpu, [&there], std::slice::from_mut(&mut y)).unwrap();
            assert_eq!(gpu.usage().staged, staged);
            close(&y.to_host(&mut gpu).unwrap(), &expected);
        }
    });
}

#[test]
#[ignore = "requires CUDA"]
fn an_empty_batch_launches_nothing_and_an_empty_line_is_refused() {
    on_device(|mut gpu| {
        let none: &[Complex64] = &[];
        let empty = compact(&[0, 4], none).to_device(&mut gpu).unwrap();
        let (made, before) = (plan_stats(), stats(&mut gpu));
        for op in ops(1) {
            let y = apply(&op, &mut gpu, [Input::from(&empty).conj()]).unwrap();
            assert_eq!(y.layout().dims(), [0, 4]);
        }
        for op in ops(0) {
            let refused = apply(&op, &mut gpu, [&empty]);
            assert!(matches!(refused, Err(Error::Shape)));
        }
        let after = stats(&mut gpu);
        assert_eq!(plans(made), [0, 0, 0]);
        assert_eq!(after.launches, before.launches);
        assert_eq!(after.barriers, before.barriers);
        // A line of one element needs a copy, but no plan and no wait.
        let x = tensor(&[1, 4]);
        let there = x.to_device(&mut gpu).unwrap();
        for op in ops(0) {
            let before = stats(&mut gpu);
            let y = apply(&op, &mut gpu, [&there]).unwrap();
            let after = stats(&mut gpu);
            assert_eq!(after.launches, before.launches + 1);
            assert_eq!(after.barriers, before.barriers);
            close(&y.to_host(&mut gpu).unwrap(), &x);
        }
        assert_eq!(plans(made), [0, 0, 0]);
    });
}
