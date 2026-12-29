use std::sync::Mutex;

use num_complex::Complex64;
use tenferro_core::{
    engine::{Device, Engine},
    layout::Layout,
    op::{apply, apply_outputs, run_into, run_into_with_modes, Call, Error, Meta, Op},
    storage::ReadOnlyHost,
    target::{Coeff, Target, TargetMode},
    tensor::{DType, Dyn, Tensor, TensorError},
};

#[derive(Debug)]
struct Host;
impl Device for Host {}

fn engine() -> Engine {
    Engine::new(Host)
}

fn read_f64(tensor: &Tensor) -> Vec<f64> {
    tensor.map().unwrap().host::<f64>().unwrap().data().to_vec()
}

fn fill_target(target: &mut Target<'_>, values: &[f64]) -> Result<(), Error> {
    match target.acquire_fresh::<f64>() {
        Ok(guard) => guard.copy_from(values),
        Err(Error::NotFresh) => target.acquire_mut::<f64>()?.copy_from(values),
        Err(error) => Err(error),
    }
}

#[derive(Debug)]
struct Constant {
    dims: Vec<usize>,
    values: Vec<f64>,
}

impl Op for Constant {
    fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
        Ok(vec![Meta {
            dtype: DType::F64,
            dims: self.dims.clone(),
        }])
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, _, mut targets) = call.open(self)?;
        fill_target(&mut targets[0], &self.values)
    }
}

fn constant(dims: &[usize], value: f64) -> Constant {
    let count: usize = dims.iter().product();
    Constant {
        dims: dims.to_vec(),
        values: vec![value; count],
    }
}

#[test]
fn k3_shape_and_dtype_checks_fail_before_writing() {
    let mut engine = engine();
    let op = constant(&[3], 9.0);

    let mut wrong_shape: Tensor = Tensor::new([2], &[1.0_f64, 2.0])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    assert!(matches!(
        run_into(
            &op,
            &mut engine,
            &[],
            std::slice::from_mut(&mut wrong_shape)
        ),
        Err(Error::Shape)
    ));
    assert_eq!(read_f64(&wrong_shape), [1.0, 2.0]);

    let mut wrong_dtype: Tensor = Tensor::new([3], &[1.0_f32, 2.0, 3.0])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    assert!(matches!(
        run_into(
            &op,
            &mut engine,
            &[],
            std::slice::from_mut(&mut wrong_dtype)
        ),
        Err(Error::Tensor(TensorError::DType))
    ));
    assert_eq!(
        wrong_dtype.map().unwrap().host::<f32>().unwrap().data(),
        &[1.0, 2.0, 3.0]
    );
}

#[test]
fn k3_rejects_shared_read_only_and_non_injective_destinations_before_writing() {
    let mut engine = engine();
    let op = constant(&[2], 7.0);

    let mut shared: Tensor = Tensor::new([2], &[1.0_f64, 2.0])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let alias = shared.cast::<Dyn, Dyn>().unwrap();
    assert!(matches!(
        run_into(&op, &mut engine, &[], std::slice::from_mut(&mut shared)),
        Err(Error::Tensor(TensorError::SharedStorage))
    ));
    assert_eq!(read_f64(&shared), [1.0, 2.0]);
    drop(alias);

    let mut values = vec![1.0_f64, 2.0];
    let ptr = std::ptr::NonNull::new(values.as_mut_ptr()).unwrap();
    // SAFETY: the boxed vector stays alive and immutable until release.
    let owner = unsafe {
        ReadOnlyHost::new(ptr, 2, true, move || {
            drop(values);
        })
    };
    let mut read_only: Tensor = Tensor::from_read_only_host(Layout::compact(&[2]).unwrap(), owner)
        .ok()
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    assert!(matches!(
        run_into(&op, &mut engine, &[], std::slice::from_mut(&mut read_only)),
        Err(Error::Tensor(TensorError::ReadOnly))
    ));
    assert_eq!(read_f64(&read_only), [1.0, 2.0]);

    let buffer = hostbuf::Buffer::from(vec![1.0_f64, 2.0, 3.0, 4.0]);
    let mut interleaved: Tensor =
        Tensor::from_host_buffer(Layout::new(&[2, 2], &[1, 1], 0).unwrap(), buffer)
            .ok()
            .unwrap()
            .cast::<Dyn, Dyn>()
            .unwrap();
    let two_d = constant(&[2, 2], 5.0);
    assert!(matches!(
        run_into(
            &two_d,
            &mut engine,
            &[],
            std::slice::from_mut(&mut interleaved)
        ),
        Err(Error::Layout)
    ));
    assert_eq!(read_f64(&interleaved), [1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn k3_rejects_overlapping_multi_output_destinations_before_writing() {
    #[derive(Debug)]
    struct Two;
    impl Op for Two {
        fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
            Ok(vec![
                Meta {
                    dtype: DType::F64,
                    dims: vec![1],
                },
                Meta {
                    dtype: DType::F64,
                    dims: vec![1],
                },
            ])
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let (_, _, mut targets) = call.open(self)?;
            fill_target(&mut targets[0], &[1.0])?;
            fill_target(&mut targets[1], &[2.0])
        }
    }

    let mut engine = engine();
    let first: Tensor = Tensor::new([1], &[4.0_f64])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let second = first.cast::<Dyn, Dyn>().unwrap();
    let result = run_into(&Two, &mut engine, &[], &mut [first, second]);
    assert!(matches!(
        result,
        Err(Error::Tensor(TensorError::SharedStorage)) | Err(Error::Overlap)
    ));
}

#[test]
fn call_open_rejects_another_type_or_instance_but_accepts_zero_sized_ops() {
    #[derive(Debug)]
    struct Other;
    impl Op for Other {
        fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
            Ok(vec![Meta {
                dtype: DType::F64,
                dims: vec![1],
            }])
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let _ = call.open(self)?;
            Ok(())
        }
    }

    #[derive(Debug)]
    struct ForwardOther;
    impl Op for ForwardOther {
        fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
            Ok(vec![Meta {
                dtype: DType::F64,
                dims: vec![1],
            }])
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let _ = call.open(&Other)?;
            Ok(())
        }
    }

    #[derive(Debug)]
    struct ForwardSame {
        id: u64,
    }
    impl Op for ForwardSame {
        fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
            Ok(vec![Meta {
                dtype: DType::F64,
                dims: vec![1],
            }])
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let other = ForwardSame { id: self.id + 1 };
            let _ = call.open(&other)?;
            Ok(())
        }
    }

    #[derive(Debug)]
    struct Zst;
    impl Op for Zst {
        fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
            Ok(vec![Meta {
                dtype: DType::F64,
                dims: vec![1],
            }])
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let (_, _, mut targets) = call.open(self)?;
            fill_target(&mut targets[0], &[42.0])
        }
    }

    let mut engine = engine();
    assert!(matches!(
        apply(&ForwardOther, &mut engine, &[]),
        Err(Error::WrongOp)
    ));
    assert!(matches!(
        apply(&ForwardSame { id: 0 }, &mut engine, &[]),
        Err(Error::WrongOp)
    ));
    assert_eq!(read_f64(&apply(&Zst, &mut engine, &[]).unwrap()), [42.0]);
}

#[test]
fn configuration_changed_after_inference_cannot_change_validated_target() {
    #[derive(Debug)]
    struct Changing {
        dims: Mutex<usize>,
    }
    impl Op for Changing {
        fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
            let dims = *self.dims.lock().unwrap();
            Ok(vec![Meta {
                dtype: DType::F64,
                dims: vec![dims],
            }])
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            *self.dims.lock().unwrap() = 99;
            let (_, _, mut targets) = call.open(self)?;
            let target = &mut targets[0];
            assert_eq!(target.layout().dims(), &[2]);
            fill_target(target, &[3.0, 4.0])
        }
    }

    let mut engine = engine();
    let op = Changing {
        dims: Mutex::new(2),
    };
    let output = apply(&op, &mut engine, &[]).unwrap();
    assert_eq!(output.layout().dims(), &[2]);
    assert_eq!(read_f64(&output), [3.0, 4.0]);
}

#[test]
fn unfinished_reacquired_and_forgotten_guards_leave_outputs_unwritten() {
    #[derive(Debug)]
    struct Unfinished;
    impl Op for Unfinished {
        fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
            Ok(vec![Meta {
                dtype: DType::F64,
                dims: vec![1],
            }])
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let (_, _, mut targets) = call.open(self)?;
            let _guard = targets[0].acquire_fresh::<f64>()?;
            Ok(())
        }
    }

    #[derive(Debug)]
    struct Reacquire;
    impl Op for Reacquire {
        fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
            Ok(vec![Meta {
                dtype: DType::F64,
                dims: vec![1],
            }])
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let (_, _, mut targets) = call.open(self)?;
            let target = &mut targets[0];
            target.acquire_fresh::<f64>()?.fill(1.0);
            let _second = target.acquire_fresh::<f64>()?;
            Ok(())
        }
    }

    #[derive(Debug)]
    struct Forgotten;
    #[allow(clippy::forget_non_drop)]
    impl Op for Forgotten {
        fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
            Ok(vec![Meta {
                dtype: DType::F64,
                dims: vec![1],
            }])
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let (_, _, mut targets) = call.open(self)?;
            let guard = targets[0].acquire_fresh::<f64>()?;
            std::mem::forget(guard);
            Ok(())
        }
    }

    let mut engine = engine();
    assert!(matches!(
        apply(&Unfinished, &mut engine, &[]),
        Err(Error::Unwritten)
    ));
    assert!(matches!(
        apply(&Reacquire, &mut engine, &[]),
        Err(Error::Unwritten)
    ));
    assert!(matches!(
        apply(&Forgotten, &mut engine, &[]),
        Err(Error::Unwritten)
    ));
}

#[test]
fn error_halfway_keeps_caller_initialized_and_engine_usable() {
    #[derive(Debug)]
    struct HalfError;
    impl Op for HalfError {
        fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
            Ok(vec![Meta {
                dtype: DType::F64,
                dims: vec![2],
            }])
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let (_, _, mut targets) = call.open(self)?;
            let target = &mut targets[0];
            match target.acquire_mut::<f64>() {
                Ok(mut guard) => {
                    guard.as_mut_slice()[0] = 7.0;
                    Err(Error::Unsupported)
                }
                Err(_) => Err(Error::NotInitialised),
            }
        }
    }

    let mut engine = engine();
    let mut dest: Tensor = Tensor::new([2], &[1.0_f64, 2.0])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    assert!(matches!(
        run_into(
            &HalfError,
            &mut engine,
            &[],
            std::slice::from_mut(&mut dest)
        ),
        Err(Error::Unsupported)
    ));
    assert_eq!(read_f64(&dest), [7.0, 2.0]);
    // An ordinary error does not break the engine.
    let ok = apply(&constant(&[1], 5.0), &mut engine, &[]).unwrap();
    assert_eq!(read_f64(&ok), [5.0]);
}

#[test]
fn panic_halfway_breaks_engine_and_recovery_restores_it() {
    #[derive(Debug)]
    struct HalfPanic;
    impl Op for HalfPanic {
        fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
            Ok(vec![Meta {
                dtype: DType::F64,
                dims: vec![2],
            }])
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let (_, _, mut targets) = call.open(self)?;
            let mut guard = targets[0].acquire_mut::<f64>()?;
            guard.as_mut_slice()[0] = 8.0;
            panic!("kernel panic halfway");
        }
    }

    let mut engine = engine();
    let mut dest: Tensor = Tensor::new([2], &[1.0_f64, 2.0])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let result = run_into(
        &HalfPanic,
        &mut engine,
        &[],
        std::slice::from_mut(&mut dest),
    );
    assert!(matches!(result, Err(Error::EngineBroken(_))));
    assert_eq!(read_f64(&dest), [8.0, 2.0]);

    let broken = apply(&constant(&[1], 5.0), &mut engine, &[]);
    assert!(matches!(broken, Err(Error::EngineBroken(_))));
    assert_eq!(read_f64(&dest), [8.0, 2.0]);

    engine.recover();
    let ok = apply(&constant(&[1], 5.0), &mut engine, &[]).unwrap();
    assert_eq!(read_f64(&ok), [5.0]);
}

#[test]
fn two_output_failure_after_finishing_first_is_observable_by_caller() {
    #[derive(Debug)]
    struct TwoFailure;
    impl Op for TwoFailure {
        fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
            Ok(vec![
                Meta {
                    dtype: DType::F64,
                    dims: vec![1],
                },
                Meta {
                    dtype: DType::F64,
                    dims: vec![1],
                },
            ])
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let (_, _, mut targets) = call.open(self)?;
            fill_target(&mut targets[0], &[10.0])?;
            let mut guard = targets[1].acquire_mut::<f64>()?;
            guard.as_mut_slice()[0] = 20.0;
            Err(Error::Unsupported)
        }
    }

    let mut engine = engine();
    let mut outputs: [Tensor; 2] = [
        Tensor::new([1], &[1.0_f64])
            .unwrap()
            .cast::<Dyn, Dyn>()
            .unwrap(),
        Tensor::new([1], &[2.0_f64])
            .unwrap()
            .cast::<Dyn, Dyn>()
            .unwrap(),
    ];
    let result = run_into(&TwoFailure, &mut engine, &[], &mut outputs);
    assert!(matches!(result, Err(Error::Unsupported)));
    assert_eq!(read_f64(&outputs[0]), [10.0]);
    assert_eq!(read_f64(&outputs[1]), [20.0]);
}

#[test]
fn overwrite_and_beta_zero_ignore_nan_and_combine_handles_complex() {
    let mut engine = engine();
    let op = constant(&[1], 2.0);

    let mut dest: Tensor = Tensor::new([1], &[f64::NAN])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    run_into(&op, &mut engine, &[], std::slice::from_mut(&mut dest)).unwrap();
    assert_eq!(read_f64(&dest), [2.0]);

    let mut dest: Tensor = Tensor::new([1], &[f64::NAN])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    run_into_with_modes(
        &op,
        &mut engine,
        &[],
        std::slice::from_mut(&mut dest),
        &[TargetMode::Combine {
            alpha: Coeff::real(3.0),
            beta: Coeff::real(0.0),
        }],
    )
    .unwrap();
    assert_eq!(read_f64(&dest), [6.0]);

    #[derive(Debug)]
    struct ComplexConstant;
    impl Op for ComplexConstant {
        fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
            Ok(vec![Meta {
                dtype: DType::C64,
                dims: vec![1],
            }])
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let (_, _, mut targets) = call.open(self)?;
            targets[0]
                .acquire_fresh::<Complex64>()?
                .copy_from(&[Complex64::new(2.0, 3.0)])
        }
    }

    let mut dest: Tensor = Tensor::new([1], &[Complex64::new(1.0, 2.0)])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let alpha = Complex64::new(2.0, 1.0);
    let beta = Complex64::new(0.5, -1.0);
    run_into_with_modes(
        &ComplexConstant,
        &mut engine,
        &[],
        std::slice::from_mut(&mut dest),
        &[TargetMode::Combine {
            alpha: Coeff::complex(alpha.re, alpha.im),
            beta: Coeff::complex(beta.re, beta.im),
        }],
    )
    .unwrap();
    let expected = alpha * Complex64::new(2.0, 3.0) + beta * Complex64::new(1.0, 2.0);
    let got = dest
        .map()
        .unwrap()
        .host::<Complex64>()
        .unwrap()
        .data()
        .to_vec();
    assert_eq!(got, [expected]);
}

#[test]
fn invalid_coefficient_fails_before_destination_changes() {
    let mut engine = engine();
    let op = constant(&[1], 2.0);
    let mut dest: Tensor = Tensor::new([1], &[1.0_f64])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let result = run_into_with_modes(
        &op,
        &mut engine,
        &[],
        std::slice::from_mut(&mut dest),
        &[TargetMode::Combine {
            alpha: Coeff::complex(1.0, 1.0),
            beta: Coeff::real(0.0),
        }],
    );
    assert!(matches!(result, Err(Error::Coefficient)));
    assert_eq!(read_f64(&dest), [1.0]);
}

#[test]
fn apply_outputs_returns_all_fresh_outputs_and_counter_checks() {
    #[derive(Debug)]
    struct Two;
    impl Op for Two {
        fn infer(&self, _: &[&Tensor]) -> Result<Vec<Meta>, Error> {
            Ok(vec![
                Meta {
                    dtype: DType::F64,
                    dims: vec![2],
                },
                Meta {
                    dtype: DType::F64,
                    dims: vec![1],
                },
            ])
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let (_, _, mut targets) = call.open(self)?;
            fill_target(&mut targets[0], &[1.0, 2.0])?;
            fill_target(&mut targets[1], &[3.0])
        }
    }

    let mut engine = engine();
    let outputs = apply_outputs(&Two, &mut engine, &[]).unwrap();
    assert_eq!(outputs.len(), 2);
    assert_eq!(read_f64(&outputs[0]), [1.0, 2.0]);
    assert_eq!(read_f64(&outputs[1]), [3.0]);
    assert!(matches!(apply(&Two, &mut engine, &[]), Err(Error::Shape)));
}
