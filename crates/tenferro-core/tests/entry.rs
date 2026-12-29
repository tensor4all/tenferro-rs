use std::sync::Mutex;

use num_complex::Complex64;
use tenferro_core::{
    engine::{Device, Engine, EngineTarget},
    layout::Layout,
    op::{
        apply, apply_outputs, apply_owned, run_into, run_into_with_modes, Alias, AliasKind, Call,
        Dims, Error, Meta, Metas, Op, Operand, Shapes, Support,
    },
    storage::ReadOnlyHost,
    target::{Coeff, Target, TargetMeta, TargetMode},
    tensor::{DType, Dyn, Element, Tensor, TensorError},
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
    fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
        outputs.push(Meta {
            dtype: DType::F64,
            dims: Dims::new(&self.dims),
        });
        Ok(())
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
    // The layout reaches three of the four elements.
    assert_eq!(read_f64(&interleaved), [1.0, 2.0, 3.0]);
}

#[test]
fn k3_rejects_overlapping_multi_output_destinations_before_writing() {
    #[derive(Debug)]
    struct Two;
    impl Op for Two {
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[1]),
            });
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[1]),
            });
            Ok(())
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
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[1]),
            });
            Ok(())
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let _ = call.open(self)?;
            Ok(())
        }
    }

    #[derive(Debug)]
    struct ForwardOther;
    impl Op for ForwardOther {
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[1]),
            });
            Ok(())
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
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[1]),
            });
            Ok(())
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
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[1]),
            });
            Ok(())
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
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            let dims = *self.dims.lock().unwrap();
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[dims]),
            });
            Ok(())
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
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[1]),
            });
            Ok(())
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
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[1]),
            });
            Ok(())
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
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[1]),
            });
            Ok(())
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
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[2]),
            });
            Ok(())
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
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[2]),
            });
            Ok(())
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
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[1]),
            });
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[1]),
            });
            Ok(())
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
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta {
                dtype: DType::C64,
                dims: Dims::new(&[1]),
            });
            Ok(())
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
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[2]),
            });
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[1]),
            });
            Ok(())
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

fn read_logical_f64(tensor: &Tensor) -> Vec<f64> {
    let guard = tensor.map().unwrap();
    let view = guard.host::<f64>().unwrap();
    let count: usize = view.dims().iter().product();
    let mut values = Vec::with_capacity(count);
    for linear in 0..count {
        let mut rest = linear;
        let mut offset = view.offset() as i128;
        for (&dim, &stride) in view.dims().iter().zip(view.strides()) {
            offset += (rest % dim) as i128 * stride as i128;
            rest /= dim;
        }
        values.push(view.data()[offset as usize]);
    }
    values
}

fn linear_offset(layout: &Layout, linear: usize) -> usize {
    let mut rest = linear;
    let mut offset = layout.offset() as i128;
    for (&dim, &stride) in layout.dims().iter().zip(layout.strides()) {
        offset += (rest % dim) as i128 * stride as i128;
        rest /= dim;
    }
    offset as usize
}

#[derive(Debug)]
struct Echo;

impl Op for Echo {
    fn infer(&self, _: &mut Shapes, inputs: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
        let [x] = inputs else {
            return Err(Error::Shape);
        };
        if x.dtype != DType::F64 {
            return Err(Error::Unsupported);
        }
        outputs.push(Meta {
            dtype: x.dtype,
            dims: x.dims.clone(),
        });
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, inputs, mut targets) = call.open(self)?;
        echo_operand(inputs[0], &mut targets[0])
    }

    fn aliases(&self) -> &[Alias] {
        &[Alias {
            input: 0,
            output: 0,
            kind: AliasKind::SameLayout,
        }]
    }
}

fn echo_operand(input: Operand<'_>, target: &mut Target<'_>) -> Result<(), Error> {
    match input {
        Operand::Read { view, .. } => target
            .acquire_fresh::<f64>()?
            .copy_from(&read_logical_f64(view)),
        Operand::InTarget { output: 0, .. } => {
            assert!(matches!(
                target.acquire_fresh::<f64>(),
                Err(Error::NotFresh)
            ));
            let guard = target.acquire_mut::<f64>()?;
            // SAFETY: the initialized donated elements are unchanged.
            unsafe { guard.finish() };
            Ok(())
        }
        _ => Err(Error::Shape),
    }
}

#[derive(Debug)]
struct TwoEcho;

impl Op for TwoEcho {
    fn infer(&self, _: &mut Shapes, inputs: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
        let [x, _] = inputs else {
            return Err(Error::Shape);
        };
        outputs.push(Meta {
            dtype: x.dtype,
            dims: x.dims.clone(),
        });
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, inputs, mut targets) = call.open(self)?;
        echo_operand(inputs[0], &mut targets[0])
    }

    fn aliases(&self) -> &[Alias] {
        &[Alias {
            input: 0,
            output: 0,
            kind: AliasKind::SameLayout,
        }]
    }
}

#[test]
fn donation_does_not_reuse_adopted_external_storage() {
    let mut engine = engine();
    let buffer = hostbuf::Buffer::from(vec![7.0_f64, 8.0]);
    let input: Tensor = Tensor::from_host_buffer(Layout::compact(&[2]).unwrap(), buffer)
        .ok()
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let original = input.map().unwrap().host::<f64>().unwrap().ptr();
    let output = apply_owned(&Echo, &mut engine, vec![input]).unwrap();
    assert_ne!(output.map().unwrap().host::<f64>().unwrap().ptr(), original);
    assert_eq!(read_f64(&output), [7.0, 8.0]);
}

#[test]
fn k3_overlap_uses_enclosing_byte_spans_across_separate_descriptors() {
    #[derive(Debug)]
    struct OverlapProbe;
    impl Op for OverlapProbe {
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta {
                dtype: DType::F64,
                dims: Dims::new(&[3]),
            });
            Ok(())
        }
        fn run(&self, _: Call<'_>) -> Result<(), Error> {
            Err(Error::Unsupported)
        }
    }

    let mut engine = engine();
    let mut buffer = hostbuf::Buffer::from(vec![10.0_f64, 20.0, 30.0]);
    let ptr = std::ptr::NonNull::new(buffer.as_mut_slice().as_mut_ptr()).unwrap();
    // SAFETY: the backing buffer stays alive and immutable for the duration of
    // this test; OverlapProbe never writes.
    let owner = unsafe { ReadOnlyHost::new(ptr, 3, true, || {}) };
    let input: Tensor = Tensor::from_read_only_host(Layout::new(&[2], &[1], 1).unwrap(), owner)
        .ok()
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let mut dest: Tensor = Tensor::from_host_buffer(Layout::compact(&[3]).unwrap(), buffer)
        .ok()
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let result = run_into(
        &OverlapProbe,
        &mut engine,
        &[&input],
        std::slice::from_mut(&mut dest),
    );
    assert!(matches!(result, Err(Error::Overlap)));
    assert_eq!(read_f64(&dest), [10.0, 20.0, 30.0]);
}

#[test]
fn k3_accepts_disjoint_spans_of_one_allocation() {
    // Two owners of one allocation. Neither guard may form a reference to the
    // other's elements; Miri checks that while the op holds both.
    let mut engine = engine();
    let mut backing = hostbuf::Buffer::from(vec![1.0_f64, 2.0, 3.0, 4.0]);
    let base = std::ptr::NonNull::new(backing.as_mut_slice().as_mut_ptr()).unwrap();
    // SAFETY: `dest` keeps the allocation alive, and nobody writes the last
    // two elements while `input` exists.
    let owner = unsafe { ReadOnlyHost::new(base.add(2), 2, true, || {}) };
    let input: Tensor = Tensor::from_read_only_host(Layout::compact(&[2]).unwrap(), owner)
        .ok()
        .unwrap()
        .cast()
        .unwrap();
    // SAFETY: `backing` outlives `dest` and is not used while it exists.
    let buffer = unsafe { hostbuf::Buffer::from_foreign(base.as_ptr(), 4, || {}) }
        .ok()
        .unwrap();
    let mut dest: Tensor = Tensor::from_host_buffer(Layout::compact(&[2]).unwrap(), buffer)
        .ok()
        .unwrap()
        .cast()
        .unwrap();
    run_into(
        &HoldBoth,
        &mut engine,
        &[&input],
        std::slice::from_mut(&mut dest),
    )
    .unwrap();
    assert_eq!(read_f64(&dest), [3.0, 4.0]);
    drop((input, dest));
    assert_eq!(backing.as_slice(), [3.0, 4.0, 3.0, 4.0]);
}

/// Copies while the read descriptor and the write guard are both alive.
#[derive(Debug)]
struct HoldBoth;

impl Op for HoldBoth {
    fn infer(&self, _: &mut Shapes, inputs: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
        outputs.push(inputs[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, inputs, mut targets) = call.open(self)?;
        let Operand::Read { view, .. } = inputs[0] else {
            return Err(Error::Shape);
        };
        let guard = view.map()?;
        let source = guard.host::<f64>()?;
        let mut target = targets[0].acquire_mut::<f64>()?;
        target.as_mut_slice().copy_from_slice(source.data());
        // SAFETY (K2): both spans are compact and equally long.
        unsafe { target.finish() };
        Ok(())
    }
}

#[test]
fn k3_overlap_rejects_interleaved_views_on_enclosing_spans() {
    let mut engine = engine();
    // Two separately described views over one allocation. Their logical
    // elements are interleaved (0,2 and 1,3), but the enclosing spans overlap.
    let mut backing = hostbuf::Buffer::from(vec![1.0_f64, 2.0, 3.0, 4.0]);
    let ptr = std::ptr::NonNull::new(backing.as_mut_slice().as_mut_ptr()).unwrap();
    // SAFETY: the adopted destination keeps the allocation alive and the test
    // asserts rejection before any write.
    let owner = unsafe { ReadOnlyHost::new(ptr, 4, true, || {}) };
    let input: Tensor = Tensor::from_read_only_host(Layout::new(&[2], &[2], 0).unwrap(), owner)
        .ok()
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let mut dest: Tensor = Tensor::from_host_buffer(Layout::new(&[2], &[2], 1).unwrap(), backing)
        .ok()
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let result = run_into(
        &constant(&[2], 5.0),
        &mut engine,
        &[&input],
        std::slice::from_mut(&mut dest),
    );
    assert!(matches!(result, Err(Error::Overlap)));
    assert_eq!(read_logical_f64(&dest), [2.0, 4.0]);
}

#[test]
fn donation_is_skipped_when_another_owned_input_overlaps_its_span() {
    let mut engine = engine();
    let donor: Tensor = Tensor::new([2], &[1.0_f64, 2.0])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let donor_ptr = donor.map().unwrap().host::<f64>().unwrap().ptr();
    // SAFETY: `donor` keeps the allocation alive; after overlap rejection the
    // op writes to a fresh output and leaves `donor` unchanged.
    let owner = unsafe {
        ReadOnlyHost::new(
            std::ptr::NonNull::new(donor_ptr.cast_mut()).unwrap(),
            2,
            true,
            || {},
        )
    };
    let overlapping: Tensor = Tensor::from_read_only_host(Layout::compact(&[2]).unwrap(), owner)
        .ok()
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let output = apply_owned(&TwoEcho, &mut engine, vec![donor, overlapping]).unwrap();
    assert_ne!(
        output.map().unwrap().host::<f64>().unwrap().ptr(),
        donor_ptr
    );
    assert_eq!(read_f64(&output), [1.0, 2.0]);
}

#[test]
fn donation_happens_only_when_s2_holds_and_result_matches() {
    let mut engine = engine();
    let input: Tensor = Tensor::new([2], &[1.0_f64, 2.0])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let original = input.map().unwrap().host::<f64>().unwrap().ptr();
    let donated = apply_owned(&Echo, &mut engine, vec![input]).unwrap();
    assert_eq!(
        donated.map().unwrap().host::<f64>().unwrap().ptr(),
        original
    );
    assert_eq!(read_f64(&donated), [1.0, 2.0]);

    let shared: Tensor = Tensor::new([2], &[1.0_f64, 2.0])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let alias = shared.cast::<Dyn, Dyn>().unwrap();
    let original = shared.map().unwrap().host::<f64>().unwrap().ptr();
    let not_donated = apply_owned(&Echo, &mut engine, vec![shared]).unwrap();
    assert_ne!(
        not_donated.map().unwrap().host::<f64>().unwrap().ptr(),
        original
    );
    assert_eq!(read_f64(&not_donated), [1.0, 2.0]);
    assert_eq!(read_f64(&alias), [1.0, 2.0]);

    let first: Tensor = Tensor::new([2], &[3.0_f64, 4.0])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let second = first.cast::<Dyn, Dyn>().unwrap();
    let original = first.map().unwrap().host::<f64>().unwrap().ptr();
    let repeated = apply_owned(&TwoEcho, &mut engine, vec![first, second]).unwrap();
    assert_ne!(
        repeated.map().unwrap().host::<f64>().unwrap().ptr(),
        original
    );
    assert_eq!(read_f64(&repeated), [3.0, 4.0]);

    let mut values = vec![5.0_f64, 6.0];
    let ptr = std::ptr::NonNull::new(values.as_mut_ptr()).unwrap();
    // SAFETY: the vector stays alive and immutable until release.
    let owner = unsafe { ReadOnlyHost::new(ptr, 2, true, move || drop(values)) };
    let read_only: Tensor = Tensor::from_read_only_host(Layout::compact(&[2]).unwrap(), owner)
        .ok()
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let original = read_only.map().unwrap().host::<f64>().unwrap().ptr();
    let copied = apply_owned(&Echo, &mut engine, vec![read_only]).unwrap();
    assert_ne!(copied.map().unwrap().host::<f64>().unwrap().ptr(), original);
    assert_eq!(read_f64(&copied), [5.0, 6.0]);

    let buffer = hostbuf::Buffer::from(vec![7.0_f64, 0.0, 8.0, 0.0]);
    let padded: Tensor = Tensor::from_host_buffer(Layout::new(&[2], &[2], 0).unwrap(), buffer)
        .ok()
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let original = padded.map().unwrap().host::<f64>().unwrap().ptr();
    let compacted = apply_owned(&Echo, &mut engine, vec![padded]).unwrap();
    assert_ne!(
        compacted.map().unwrap().host::<f64>().unwrap().ptr(),
        original
    );
    assert_eq!(read_f64(&compacted), [7.0, 8.0]);
    let borrowed = apply(&Echo, &mut engine, &[&compacted]).unwrap();
    assert_eq!(read_f64(&borrowed), read_f64(&compacted));
}

trait TestScalar: Element {
    fn from_parts(re: f64, im: f64) -> Self;
    fn scale(new: Self, alpha: Self) -> Self;
    fn combine(new: Self, old: Self, alpha: Self, beta: Self) -> Self;
    fn zero() -> Self;
    fn is_zero(self) -> bool;
}
impl TestScalar for f64 {
    fn from_parts(re: f64, _im: f64) -> Self {
        re
    }
    fn scale(new: Self, alpha: Self) -> Self {
        alpha * new
    }
    fn combine(new: Self, old: Self, alpha: Self, beta: Self) -> Self {
        alpha * new + beta * old
    }
    fn zero() -> Self {
        0.0
    }
    fn is_zero(self) -> bool {
        self == 0.0
    }
}
impl TestScalar for Complex64 {
    fn from_parts(re: f64, im: f64) -> Self {
        Complex64::new(re, im)
    }
    fn scale(new: Self, alpha: Self) -> Self {
        alpha * new
    }
    fn combine(new: Self, old: Self, alpha: Self, beta: Self) -> Self {
        alpha * new + beta * old
    }
    fn zero() -> Self {
        Complex64::new(0.0, 0.0)
    }
    fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }
}

#[derive(Debug)]
struct NativeCombine;

fn combine_typed<T: TestScalar>(x: &Tensor, target: &mut Target<'_>) -> Result<(), Error> {
    let values = {
        let guard = x.map()?;
        let view = guard.host::<T>()?;
        let count: usize = view.dims().iter().product();
        let mut values = Vec::with_capacity(count);
        for linear in 0..count {
            let mut rest = linear;
            let mut offset = view.offset() as i128;
            for (&dim, &stride) in view.dims().iter().zip(view.strides()) {
                offset += (rest % dim) as i128 * stride as i128;
                rest /= dim;
            }
            values.push(view.data()[offset as usize]);
        }
        values
    };
    let mode = target.mode();
    let (alpha, beta) = match mode {
        TargetMode::Combine { alpha, beta } => (
            T::from_parts(alpha.re, alpha.im),
            T::from_parts(beta.re, beta.im),
        ),
        TargetMode::Overwrite => (T::from_parts(1.0, 0.0), T::zero()),
    };
    let beta_zero = beta.is_zero();
    let layout = target.layout().clone();
    if target.is_fresh() {
        let mut guard = target.acquire_fresh::<T>()?;
        for (linear, &new) in values.iter().enumerate() {
            let index = linear_offset(&layout, linear);
            let value = if beta_zero {
                T::scale(new, alpha)
            } else {
                T::combine(new, T::zero(), alpha, beta)
            };
            guard.as_mut_slice()[index].write(value);
        }
        // SAFETY (K2): every logical element was written above.
        unsafe { guard.finish() };
    } else {
        let mut guard = target.acquire_mut::<T>()?;
        let slice = guard.as_mut_slice();
        for (linear, &new) in values.iter().enumerate() {
            let index = linear_offset(&layout, linear);
            slice[index] = if beta_zero {
                T::scale(new, alpha)
            } else {
                T::combine(new, slice[index], alpha, beta)
            };
        }
        // SAFETY (K2): every logical element was written above.
        unsafe { guard.finish() };
    }
    Ok(())
}

impl Op for NativeCombine {
    fn infer(&self, _: &mut Shapes, inputs: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
        let [x] = inputs else {
            return Err(Error::Shape);
        };
        if !matches!(x.dtype, DType::F64 | DType::C64) {
            return Err(Error::Unsupported);
        }
        outputs.push(Meta {
            dtype: x.dtype,
            dims: x.dims.clone(),
        });
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, inputs, mut targets) = call.open(self)?;
        let Operand::Read { view, .. } = inputs[0] else {
            return Err(Error::Shape);
        };
        match view.dtype() {
            DType::F64 => combine_typed::<f64>(view, &mut targets[0]),
            DType::C64 => combine_typed::<Complex64>(view, &mut targets[0]),
            _ => Err(Error::Unsupported),
        }
    }

    fn support(&self, target: &EngineTarget, inputs: &[Meta], outputs: &[TargetMeta]) -> Support {
        if !target.is_host()
            || inputs.len() != 1
            || outputs.len() != 1
            || !matches!(outputs[0].dtype, DType::F64 | DType::C64)
        {
            return Support::Unsupported;
        }
        match Layout::compact(outputs[0].layout.dims()) {
            Ok(compact) if compact == outputs[0].layout => Support::Native,
            Ok(_) => Support::WithTemporary,
            Err(_) => Support::Unsupported,
        }
    }
}

#[test]
fn native_combine_runs_directly_and_padded_destinations_use_a_temporary() {
    let mut engine = engine();
    let x = Tensor::new([2], &[2.0_f64, 4.0]).unwrap();
    let meta = Meta {
        dtype: DType::F64,
        dims: Dims::new(&[2]),
    };
    let compact = TargetMeta {
        dtype: DType::F64,
        layout: Layout::compact(&[2]).unwrap(),
        mode: TargetMode::Combine {
            alpha: Coeff::real(3.0),
            beta: Coeff::real(0.0),
        },
    };
    assert_eq!(
        NativeCombine.support(
            &engine.engine_target(),
            std::slice::from_ref(&meta),
            &[compact]
        ),
        Support::Native
    );
    let padded_meta = TargetMeta {
        dtype: DType::F64,
        layout: Layout::new(&[2], &[2], 0).unwrap(),
        mode: TargetMode::Combine {
            alpha: Coeff::real(1.0),
            beta: Coeff::real(1.0),
        },
    };
    assert_eq!(
        NativeCombine.support(
            &engine.engine_target(),
            std::slice::from_ref(&meta),
            &[padded_meta]
        ),
        Support::WithTemporary
    );

    let mut dest: Tensor = Tensor::new([2], &[f64::NAN, 7.0])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    run_into_with_modes(
        &NativeCombine,
        &mut engine,
        &[&x],
        std::slice::from_mut(&mut dest),
        &[TargetMode::Combine {
            alpha: Coeff::real(3.0),
            beta: Coeff::real(0.0),
        }],
    )
    .unwrap();
    assert_eq!(read_f64(&dest), [6.0, 12.0]);

    let cx = Tensor::new([1], &[Complex64::new(2.0, 3.0)]).unwrap();
    let mut cdest: Tensor = Tensor::new([1], &[Complex64::new(1.0, 2.0)])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let alpha = Complex64::new(2.0, 1.0);
    let beta = Complex64::new(0.5, -1.0);
    run_into_with_modes(
        &NativeCombine,
        &mut engine,
        &[&cx],
        std::slice::from_mut(&mut cdest),
        &[TargetMode::Combine {
            alpha: Coeff::complex(alpha.re, alpha.im),
            beta: Coeff::complex(beta.re, beta.im),
        }],
    )
    .unwrap();
    let expected = alpha * Complex64::new(2.0, 3.0) + beta * Complex64::new(1.0, 2.0);
    assert_eq!(
        cdest.map().unwrap().host::<Complex64>().unwrap().data(),
        &[expected]
    );

    let buffer = hostbuf::Buffer::from(vec![
        Complex64::new(1.0, 0.0),
        Complex64::new(99.0, 0.0),
        Complex64::new(2.0, 0.0),
    ]);
    let mut padded: Tensor = Tensor::from_host_buffer(Layout::new(&[2], &[2], 0).unwrap(), buffer)
        .ok()
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let cx2 = Tensor::new([2], &[Complex64::new(3.0, 1.0), Complex64::new(4.0, -1.0)]).unwrap();
    run_into_with_modes(
        &NativeCombine,
        &mut engine,
        &[&cx2],
        std::slice::from_mut(&mut padded),
        &[TargetMode::Combine {
            alpha: Coeff::real(2.0),
            beta: Coeff::real(1.0),
        }],
    )
    .unwrap();
    let raw = padded.map().unwrap();
    let data = raw.host::<Complex64>().unwrap().data();
    assert_eq!(
        data[0],
        2.0 * Complex64::new(3.0, 1.0) + Complex64::new(1.0, 0.0)
    );
    assert_eq!(
        data[2],
        2.0 * Complex64::new(4.0, -1.0) + Complex64::new(2.0, 0.0)
    );
    assert_eq!(data[1], Complex64::new(99.0, 0.0));
}

#[derive(Debug)]
struct TokenProbe;

impl Op for TokenProbe {
    fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
        outputs.push(Meta {
            dtype: DType::F64,
            dims: Dims::new(&[1]),
        });
        outputs.push(Meta {
            dtype: DType::F64,
            dims: Dims::new(&[1]),
        });
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut engine, _, mut targets) = call.open(self)?;
        let first_token = engine.submission_token(&mut targets[0])?;
        let second_token = engine.submission_token(&mut targets[1])?;
        assert!(matches!(
            unsafe { targets[1].finish_enqueued(first_token) },
            Err(Error::WrongTarget)
        ));
        assert!(matches!(
            unsafe { targets[0].finish_enqueued(second_token) },
            Err(Error::WrongTarget)
        ));
        let stale = engine.submission_token(&mut targets[0])?;
        let current = engine.submission_token(&mut targets[0])?;
        assert!(matches!(
            unsafe { targets[0].finish_enqueued(stale) },
            Err(Error::StaleToken)
        ));
        // SAFETY: the destinations are already initialized caller outputs.
        unsafe { targets[0].finish_enqueued(current)? };
        // SAFETY: the destination is already initialized.
        unsafe { targets[1].finish_enqueued(second_token)? };
        Ok(())
    }
}

#[test]
fn submission_tokens_bind_target_and_generation() {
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
    run_into(&TokenProbe, &mut engine, &[], &mut outputs).unwrap();
    assert_eq!(read_f64(&outputs[0]), [1.0]);
    assert_eq!(read_f64(&outputs[1]), [2.0]);
}

#[derive(Debug)]
struct PoolPanic;

impl Op for PoolPanic {
    fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
        outputs.push(Meta {
            dtype: DType::F64,
            dims: Dims::new(&[2]),
        });
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, _, _targets) = call.open(self)?;
        let worker = std::thread::spawn(|| -> Result<(), Error> { panic!("pool worker panic") });
        let Err(payload) = worker.join() else {
            return Err(Error::Unsupported);
        };
        std::panic::resume_unwind(payload);
    }
}

#[test]
fn pool_worker_panic_breaks_engine_and_recovery_restores_it() {
    let mut engine = engine();
    let input = Tensor::new([2], &[1.0_f64, 2.0]).unwrap();
    let mut dest: Tensor = Tensor::new([2], &[3.0_f64, 4.0])
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let result = run_into(
        &PoolPanic,
        &mut engine,
        &[&input],
        std::slice::from_mut(&mut dest),
    );
    let Err(Error::EngineBroken(cause)) = result else {
        panic!("expected broken engine");
    };
    assert!(cause.contains("pool worker panic"));
    assert_eq!(read_f64(&input), [1.0, 2.0]);
    assert_eq!(read_f64(&dest), [3.0, 4.0]);
    assert!(matches!(
        apply(&constant(&[1], 5.0), &mut engine, &[]),
        Err(Error::EngineBroken(_))
    ));
    engine.recover();
    let ok = apply(&constant(&[1], 5.0), &mut engine, &[]).unwrap();
    assert_eq!(read_f64(&ok), [5.0]);
}

#[test]
fn high_rank_tensors_pass_through_the_validated_entry() {
    let mut engine = engine();
    for rank in [8usize, 9, 32] {
        let dims = vec![1usize; rank];
        let buffer = hostbuf::Buffer::from(vec![7.0_f64]);
        let input: Tensor = Tensor::from_host_buffer(Layout::compact(&dims).unwrap(), buffer)
            .ok()
            .unwrap()
            .cast::<Dyn, Dyn>()
            .unwrap();
        let output = apply(&Echo, &mut engine, &[&input]).unwrap();
        assert_eq!(output.layout().dims(), dims.as_slice());
        assert_eq!(read_logical_f64(&output), [7.0]);
    }
}

/// Collapses its input to one axis; the output may keep the input's block.
#[derive(Debug)]
struct Flatten;

impl Op for Flatten {
    fn infer(&self, _: &mut Shapes, inputs: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
        outputs.push(Meta {
            dtype: inputs[0].dtype,
            dims: Dims::new(&[inputs[0].dims.iter().product()]),
        });
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, inputs, mut targets) = call.open(self)?;
        echo_operand(inputs[0], &mut targets[0])
    }

    fn aliases(&self) -> &[Alias] {
        &[Alias {
            input: 0,
            output: 0,
            kind: AliasKind::CompactRelabel,
        }]
    }
}

#[test]
fn compact_relabel_donates_between_different_shapes() {
    let mut engine = engine();
    let values = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let input: Tensor = Tensor::new([2, 3], &values).unwrap().cast().unwrap();
    let original = input.map().unwrap().host::<f64>().unwrap().ptr();
    let output = apply_owned(&Flatten, &mut engine, vec![input]).unwrap();
    assert_eq!(output.layout().dims(), &[6]);
    assert_eq!(output.map().unwrap().host::<f64>().unwrap().ptr(), original);
    assert_eq!(read_f64(&output), values);
}

static STASH: Mutex<Vec<Tensor>> = Mutex::new(Vec::new());

/// Keeps every tensor handle that safe kernel code can obtain, then writes.
#[derive(Debug)]
struct Stash;

impl Op for Stash {
    fn infer(&self, _: &mut Shapes, inputs: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
        outputs.push(inputs[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, inputs, mut targets) = call.open(self)?;
        for input in inputs {
            if let Operand::Read { view, .. } = input {
                STASH.lock().unwrap().push(view.cast()?);
            }
        }
        if targets[0].is_donated() {
            // The donated elements are reachable here only, as initialised
            // values: no `MaybeUninit` access exists for them (S6).
            assert!(matches!(
                targets[0].acquire_fresh::<f64>(),
                Err(Error::NotFresh)
            ));
        }
        fill_target(&mut targets[0], &[5.0, 6.0])
    }

    fn aliases(&self) -> &[Alias] {
        &[Alias {
            input: 0,
            output: 0,
            kind: AliasKind::SameLayout,
        }]
    }
}

#[test]
fn a_kernel_cannot_keep_or_read_a_donated_operand() {
    let mut engine = engine();
    let new = || -> Tensor {
        Tensor::new([2], &[1.0_f64, 2.0])
            .unwrap()
            .cast::<Dyn, Dyn>()
            .unwrap()
    };
    let donated = apply_owned(&Stash, &mut engine, vec![new()]).unwrap();
    assert_eq!(read_f64(&donated), [5.0, 6.0]);
    drop(donated);
    assert!(STASH.lock().unwrap().is_empty());

    // A borrowed operand may be kept: the handle owns its storage.
    let input = new();
    drop(apply(&Stash, &mut engine, &[&input]).unwrap());
    drop(input);
    let kept = STASH.lock().unwrap().pop().unwrap();
    assert_eq!(read_f64(&kept), [1.0, 2.0]);
}
