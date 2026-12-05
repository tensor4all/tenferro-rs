#[path = "destination_stencil.rs"]
mod stencil;

use tenferro_cpu::CpuEngine;
use tenferro_runtime::{
    EngineId, ExecutionEngine, ExtensionCacheKey, InputSignature, Runtime, Tensor, TensorRead,
};
use tenferro_tensor::{
    BackendStorageHandle, Dest, DynRank, ErrorKind, Gpu, MemoryKind, Placement, StorageBuffer,
    TensorView, TensorViewMut, TypedTensor, TypedTensorView, TypedTensorViewMut, ValidationKind,
};

use stencil::{accumulate, assert_bits, fixture, prepare_seeded, runtime, Stencil};

#[test]
fn prepared_extension_accumulates_without_a_result_allocation() {
    let _serial = super::serialize();
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let (input, seed) = fixture(super::LEN);
    let mut expected = seed.clone();
    accumulate(&input, &mut expected);
    let x = Tensor::from_vec_col_major([input.len()], input).unwrap();
    let mut dest = Tensor::from_vec_col_major([seed.len()], seed).unwrap();
    let ptr = dest.as_slice::<f64>().unwrap().as_ptr();
    let inputs = [TensorRead::from_tensor(&x)];
    let signature = InputSignature::from_reads(&inputs).unwrap();
    let prepared = runtime
        .prepare_extension_destination(&engine.target(), &Stencil::Contribution, &signature)
        .unwrap();
    let seeded = prepare_seeded(&runtime, &engine, &x, &dest);
    let (owned, owned_allocs) = super::allocations(|| {
        let reads = [inputs[0].clone(), TensorRead::from_tensor(&dest)];
        runtime
            .run(&mut [&mut engine], &seeded, &reads)
            .unwrap()
            .pop()
            .unwrap()
            .into_tensor(&mut engine)
            .unwrap()
    });
    let (dest, destination_allocs) = super::allocations(|| {
        runtime
            .run_extension_into(&mut engine, &prepared, &inputs, Dest::accumulate(&mut dest))
            .unwrap();
        dest
    });
    assert!(
        owned_allocs >= 1,
        "allocation counter must see the legacy result allocation"
    );
    assert_eq!(destination_allocs, 0);
    let actual = dest.as_slice::<f64>().unwrap();
    assert_eq!(actual.as_ptr(), ptr);
    assert_bits(actual, &expected);
    assert_bits(owned.as_slice::<f64>().unwrap(), &expected);
}

#[test]
fn prepared_extension_accumulates_into_disjoint_offset_views() {
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let mut data = [71.0_f64, 1.0, 4.0, 4.0, 7.0, 72.0, 10.0, 20.0, 73.0];
    let (read_storage, write_storage) = data.split_at_mut(5);
    let x = TensorRead::from_view(TensorView::F64(
        TypedTensorView::from_slice(vec![4], vec![1], 1, read_storage).unwrap(),
    ));
    let inputs = [x];
    let signature = InputSignature::from_reads(&inputs).unwrap();
    let prepared = runtime
        .prepare_extension_destination(&engine.target(), &Stencil::Contribution, &signature)
        .unwrap();
    for _ in 0..2 {
        let out = TensorViewMut::F64(
            TypedTensorViewMut::from_slice(vec![2], vec![1], 1, write_storage).unwrap(),
        );
        runtime
            .run_extension_into(&mut engine, &prepared, &inputs, Dest::accumulate(out))
            .unwrap();
    }
    assert_bits(&data, &[71.0, 1.0, 4.0, 4.0, 7.0, 72.0, 9.25, 20.75, 73.0]);
}

#[test]
fn prepared_extension_checks_input_and_destination_metadata_before_writing() {
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let input = Tensor::from_vec_col_major([4], vec![1.0_f64, 4.0, 4.0, 7.0]).unwrap();
    let inputs = [TensorRead::from_tensor(&input)];
    let signature = InputSignature::from_reads(&inputs).unwrap();
    let prepared = runtime
        .prepare_extension_destination(&engine.target(), &Stencil::Contribution, &signature)
        .unwrap();
    let mut dest = Tensor::from_vec_col_major([2], vec![10.0_f64, 20.0]).unwrap();
    let invalid = ErrorKind::Validation(ValidationKind::InvalidArgument);
    let wrong_dtype = ErrorKind::Validation(ValidationKind::DTypeMismatch);
    let wrong_shape = ErrorKind::Validation(ValidationKind::ShapeMismatch);
    let wrong_input_dtype = Tensor::from_vec_col_major([4], vec![1.0_f32; 4]).unwrap();
    let wrong_input_shape = Tensor::from_vec_col_major([3], vec![1.0_f64; 3]).unwrap();
    let mut wrong_input_placement =
        TypedTensor::<f64>::from_vec_col_major([4], vec![2.0; 4]).unwrap();
    wrong_input_placement
        .set_placement(Placement {
            memory_kind: MemoryKind::PinnedHost,
            ..Placement::default()
        })
        .unwrap();
    let wrong_input_placement = Tensor::from_typed(wrong_input_placement);
    let strided_input_backing = [3.0_f64; 8];
    let strided_input = TensorRead::from_view(TensorView::F64(
        TypedTensorView::from_slice(vec![4], vec![2], 0, &strided_input_backing).unwrap(),
    ));
    let strided_signature =
        InputSignature::from_reads(std::slice::from_ref(&strided_input)).unwrap();
    assert_eq!(
        runtime
            .prepare_extension_destination(
                &engine.target(),
                &Stencil::Contribution,
                &strided_signature
            )
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported,
    );
    for (reads, expected) in [
        (vec![], invalid),
        (
            vec![TensorRead::from_tensor(&wrong_input_dtype)],
            wrong_dtype,
        ),
        (
            vec![TensorRead::from_tensor(&wrong_input_shape)],
            wrong_shape,
        ),
        (
            vec![TensorRead::from_tensor(&wrong_input_placement)],
            invalid,
        ),
        (vec![strided_input], invalid),
    ] {
        let error = runtime
            .run_extension_into(&mut engine, &prepared, &reads, Dest::accumulate(&mut dest))
            .unwrap_err();
        assert_eq!(error.kind(), expected, "{error:?}");
        assert_bits(dest.as_slice::<f64>().unwrap(), &[10.0, 20.0]);
    }

    let mut wrong_dest_dtype = Tensor::from_vec_col_major([2], vec![10.0_f32, 20.0]).unwrap();
    let mut wrong_dest_shape = Tensor::from_vec_col_major([1, 2], vec![10.0_f64, 20.0]).unwrap();
    let mut wrong_dest_placement =
        TypedTensor::<f64>::from_vec_col_major([2], vec![10.0, 20.0]).unwrap();
    wrong_dest_placement
        .set_placement(Placement {
            memory_kind: MemoryKind::Other("example".into()),
            ..Placement::default()
        })
        .unwrap();
    let mut wrong_dest_placement = Tensor::from_typed(wrong_dest_placement);
    for (target, expected) in [
        (&mut wrong_dest_dtype, wrong_dtype),
        (&mut wrong_dest_shape, wrong_shape),
        (&mut wrong_dest_placement, invalid),
    ] {
        let error = runtime
            .run_extension_into(&mut engine, &prepared, &inputs, Dest::accumulate(target))
            .unwrap_err();
        assert_eq!(error.kind(), expected, "{error:?}");
    }
    assert_eq!(wrong_dest_dtype.as_slice::<f32>().unwrap(), &[10.0, 20.0]);
    assert_bits(wrong_dest_shape.as_slice::<f64>().unwrap(), &[10.0, 20.0]);
    assert_bits(
        wrong_dest_placement.as_slice::<f64>().unwrap(),
        &[10.0, 20.0],
    );

    let mut strided_storage = [10.0_f64, 30.0, 20.0];
    let out = TensorViewMut::F64(
        TypedTensorViewMut::from_slice(vec![2], vec![2], 0, &mut strided_storage).unwrap(),
    );
    let error = runtime
        .run_extension_into(&mut engine, &prepared, &inputs, Dest::accumulate(out))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert_bits(&strided_storage, &[10.0, 30.0, 20.0]);

    let backend_buffer =
        StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(1, 2)));
    let mut device_dest = Tensor::from_typed(
        TypedTensor::<f64, DynRank, Gpu>::from_backend_buffer_col_major(
            [2],
            backend_buffer,
            Placement {
                memory_kind: MemoryKind::Device,
                ..Placement::default()
            },
        )
        .unwrap()
        .into_dynamic(),
    );
    assert_eq!(
        runtime
            .run_extension_into(
                &mut engine,
                &prepared,
                &inputs,
                Dest::accumulate(&mut device_dest)
            )
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported,
    );

    for dest in [
        Dest::overwrite(&mut dest),
        Dest::scaled(&mut wrong_dest_shape, 1.0, 1.0),
    ] {
        let error = runtime
            .run_extension_into(&mut engine, &prepared, &inputs, dest)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }
    assert_bits(dest.as_slice::<f64>().unwrap(), &[10.0, 20.0]);
    assert_bits(wrong_dest_shape.as_slice::<f64>().unwrap(), &[10.0, 20.0]);
}

#[test]
fn prepared_extension_rejects_nonmatching_engine_runtime_epoch_and_provider() {
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let input = Tensor::from_vec_col_major([4], vec![1.0_f64; 4]).unwrap();
    let mut dest = Tensor::from_vec_col_major([2], vec![10.0_f64, 20.0]).unwrap();
    let inputs = [TensorRead::from_tensor(&input)];
    let signature = InputSignature::from_reads(&inputs).unwrap();
    let target = engine.target();
    let prepared = runtime
        .prepare_extension_destination(&target, &Stencil::Contribution, &signature)
        .unwrap();
    let mut other_engine =
        CpuEngine::serial().with_runtime_engine_id(EngineId::new("example.cpu.v1").unwrap());
    assert_eq!(
        runtime
            .prepare_extension_destination(
                &other_engine.target(),
                &Stencil::Contribution,
                &signature
            )
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported,
    );
    assert_eq!(
        runtime
            .run_extension_into(
                &mut other_engine,
                &prepared,
                &inputs,
                Dest::accumulate(&mut dest)
            )
            .unwrap_err()
            .kind(),
        ErrorKind::Validation(ValidationKind::InvalidArgument)
    );
    let other_runtime = Runtime::builder().build().unwrap();
    assert_eq!(
        other_runtime
            .run_extension_into(&mut engine, &prepared, &inputs, Dest::accumulate(&mut dest))
            .unwrap_err()
            .kind(),
        ErrorKind::RuntimeState
    );
    let seeded_signature =
        InputSignature::from_reads(&[inputs[0].clone(), TensorRead::from_tensor(&dest)]).unwrap();
    assert_eq!(
        runtime
            .prepare_extension_destination(&target, &Stencil::Seeded, &seeded_signature)
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    let unequal_signature =
        InputSignature::from_reads(&[inputs[0].clone(), inputs[0].clone()]).unwrap();
    assert_eq!(
        runtime
            .prepare_extension_destination(&target, &Stencil::Seeded, &unequal_signature)
            .unwrap_err()
            .kind(),
        ErrorKind::Validation(ValidationKind::ShapeMismatch)
    );

    let module = stencil::extension_module::<CpuEngine>(target.engine_id().clone()).unwrap();
    runtime
        .reconfigure(|edit| {
            edit.remove_extension_module(module.module_id())?;
            Ok(())
        })
        .unwrap();
    assert_eq!(
        runtime
            .run_extension_into(&mut engine, &prepared, &inputs, Dest::accumulate(&mut dest))
            .unwrap_err()
            .kind(),
        ErrorKind::RuntimeState
    );
    assert_eq!(
        runtime
            .prepare_extension_destination(&target, &Stencil::Contribution, &signature)
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    assert_bits(dest.as_slice::<f64>().unwrap(), &[10.0, 20.0]);
}

#[test]
fn prepared_extension_rejects_an_invalid_inferred_extent() {
    let engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let short = Tensor::from_vec_col_major([1], vec![1.0_f64]).unwrap();
    let signature = InputSignature::from_reads(&[TensorRead::from_tensor(&short)]).unwrap();
    let error = runtime
        .prepare_extension_destination(&engine.target(), &Stencil::Contribution, &signature)
        .unwrap_err();
    assert_eq!(
        error.kind(),
        ErrorKind::Validation(ValidationKind::InvalidArgument)
    );
}

#[test]
fn prepared_extension_panic_restores_caches_and_refuses_later_callbacks() {
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let input = Tensor::from_vec_col_major([4], vec![1.0_f64; 4]).unwrap();
    let mut dest = Tensor::from_vec_col_major([2], vec![10.0_f64, 20.0]).unwrap();
    let inputs = [TensorRead::from_tensor(&input)];
    let signature = InputSignature::from_reads(&inputs).unwrap();
    let prepared = runtime
        .prepare_extension_destination(&engine.target(), &Stencil::Panic, &signature)
        .unwrap();
    let key = ExtensionCacheKey::new("tenferro-tests.destination-stencil.v1", "test", 0);
    let mut caches = engine.take_extension_caches();
    caches.put(key, 7_u64, size_of::<u64>());
    engine.restore_extension_caches(caches);

    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        runtime.run_extension_into(&mut engine, &prepared, &inputs, Dest::accumulate(&mut dest))
    }));
    assert!(panic.is_err());
    assert!(engine.is_broken());
    let mut caches = engine.take_extension_caches();
    assert_eq!(caches.get::<u64>(&key), Some(&7));
    engine.restore_extension_caches(caches);
    assert_bits(dest.as_slice::<f64>().unwrap(), &[10.0, 20.0]);

    // The contribution callback only reads and writes host slices, so the
    // runtime itself must refuse the broken engine before entering it.
    let contribution = runtime
        .prepare_extension_destination(&engine.target(), &Stencil::Contribution, &signature)
        .unwrap();
    let error = runtime
        .run_extension_into(
            &mut engine,
            &contribution,
            &inputs,
            Dest::accumulate(&mut dest),
        )
        .expect_err("a broken engine refuses a host-slice extension");
    assert_eq!(error.kind(), ErrorKind::RuntimeState);
    assert_bits(dest.as_slice::<f64>().unwrap(), &[10.0, 20.0]);

    // The graph extension uses the same host-only callback and must also stop
    // before entering it when the engine is broken.
    let seeded = prepare_seeded(&runtime, &engine, &input, &dest);
    let graph_inputs = [inputs[0].clone(), TensorRead::from_tensor(&dest)];
    let error = match runtime.run(&mut [&mut engine], &seeded, &graph_inputs) {
        Ok(_) => panic!("a broken engine refuses a graph extension callback"),
        Err(error) => error,
    };
    assert_eq!(error.kind(), ErrorKind::RuntimeState);
    assert_bits(dest.as_slice::<f64>().unwrap(), &[10.0, 20.0]);
    let mut caches = engine.take_extension_caches();
    assert_eq!(caches.get::<u64>(&key), Some(&7));
    engine.restore_extension_caches(caches);
}

#[test]
fn prepared_extension_rejects_multiple_outputs() {
    use std::{any::Any, hash::Hasher, sync::Arc};
    use tenferro_runtime::extension::{ExtensionOp, ExtensionShapeContext};
    use tenferro_runtime::{DType, SymDim};

    #[derive(Debug, Clone)]
    struct TwoOutputs;

    impl ExtensionOp for TwoOutputs {
        fn family_id(&self) -> &'static str {
            Stencil::Contribution.family_id()
        }

        fn payload_hash(&self, _: &mut dyn Hasher) {}

        fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
            other.as_any().is::<Self>()
        }

        fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
            Arc::new(self.clone())
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn input_count(&self) -> usize {
            1
        }

        fn output_count(&self) -> usize {
            2
        }

        fn infer_output_meta(
            &self,
            ctx: &mut ExtensionShapeContext<'_>,
        ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
            Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec()); 2])
        }
    }

    let engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let input = Tensor::from_vec_col_major([4], vec![1.0_f64; 4]).unwrap();
    let signature = InputSignature::from_reads(&[TensorRead::from_tensor(&input)]).unwrap();
    let error = runtime
        .prepare_extension_destination(&engine.target(), &TwoOutputs, &signature)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert!(error.to_string().contains("requires one output"));
}
