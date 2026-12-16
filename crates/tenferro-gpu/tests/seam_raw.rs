#![cfg(feature = "cuda")]

//! The extension session: the addresses it hands out, the scratch it allocates, and the membership
//! check a vendor call relies on (issue #2208 U6).

use tenferro_gpu::cuda::{gpu_available, upload_tensor, CudaDeviceId, CudaEngine};
use tenferro_tensor::{DType, ErrorKind, Tensor, TensorWrite, TypedTensorWrite, ValidationError};

fn engine() -> Option<CudaEngine> {
    if !gpu_available() {
        return None;
    }
    Some(CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("CUDA engine"))
}

fn device(engine: &CudaEngine, values: Vec<f32>) -> Tensor {
    let host = Tensor::from_vec_col_major(vec![values.len()], values).expect("host tensor");
    upload_tensor(engine.runtime(), &host).expect("upload")
}

#[test]
#[ignore = "requires CUDA"]
fn the_session_hands_out_scratch_and_tensor_addresses() {
    let Some(mut engine) = engine() else { return };
    let input = device(&engine, vec![1.0, 2.0, 3.0, 4.0]);
    let output = device(&engine, vec![0.0; 4]);

    let (scratch, read, write, retained) = engine
        .with_raw("seam_raw", |session| {
            let scratch = session.alloc_bytes(256, "seam_raw")?;
            assert_eq!(scratch.byte_len(), 256);
            let read = session.tensor(input.as_typed::<f32>().expect("f32 input"))?;
            let write = session.tensor_mut(output.as_typed::<f32>().expect("f32 output"))?;
            let retained = unsafe {
                session.retain_tensor(input.as_typed::<f32>().expect("f32 input"), "seam_raw")?
            };
            Ok((
                scratch.with_ptr(|pointer| pointer as usize),
                read.with_ptr(|pointer| pointer as usize),
                write.with_ptr(|pointer| pointer as usize),
                retained.with_ptr(|pointer| pointer as usize),
            ))
        })
        .expect("raw session");

    assert_ne!(scratch, 0);
    assert_ne!(read, 0);
    assert_ne!(write, 0);
    // A retained tensor names the same allocation as its read view.
    assert_eq!(retained, read);
    assert_ne!(scratch, read, "scratch is its own allocation");
    assert_ne!(read, write, "the input and output are distinct allocations");
}

#[test]
#[ignore = "requires CUDA"]
fn a_tensor_of_another_engine_is_refused() {
    let Some(mut engine) = engine() else { return };
    let other = CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("second engine");
    // Each engine owns its runtime, so each has its own allocation domain.
    let foreign = device(&other, vec![1.0f32, 2.0]);

    let refused = engine.with_raw("seam_raw", |session| unsafe {
        session.retain_tensor(foreign.as_typed::<f32>().expect("f32 input"), "seam_raw")
    });
    assert!(
        refused.is_err(),
        "a tensor of another runtime must be refused, not addressed"
    );
}

#[test]
#[ignore = "requires CUDA"]
fn the_runtime_runs_a_plan_setup_with_its_context_current() {
    let Some(engine) = engine() else { return };
    // A plan is created outside any scope: the context has to be current for the vendor call, and
    // the closure's failure has to come back unchanged.
    let value = engine
        .runtime()
        .with_current_context("seam_raw", || 7u32)
        .expect("context scope");
    assert_eq!(value, 7);
    // The closure's own error travels inside its value: the context wrapper only reports whether
    // the context could be activated.
    let refused = engine.runtime().with_current_context("seam_raw", || {
        Err::<u32, _>(tenferro_tensor::Error::unsupported(
            "seam_raw",
            "the vendor refused the plan",
        ))
    });
    assert!(
        matches!(refused, Ok(Err(_))),
        "the closure's failure is reported"
    );
}

#[test]
#[ignore = "requires CUDA"]
fn an_extension_reaches_the_concrete_engine_through_the_engine_trait() {
    use tenferro_gpu::cuda::raw::with_cuda_engine;

    let Some(mut engine) = engine() else { return };
    let domain = engine.runtime().allocation_domain_id();
    // As an extension does: it holds `&mut dyn Engine`, and reaches this engine's own surface.
    let visited = with_cuda_engine(&mut engine, |concrete| {
        concrete.runtime().allocation_domain_id()
    })
    .expect("the engine is this backend's");
    assert_eq!(visited, domain);
}

#[test]
#[ignore = "requires CUDA"]
fn a_nested_context_activation_does_not_block() {
    let Some(engine) = engine() else { return };
    // A cuFFT plan's rollback runs inside the context that created it, so activation nests. Without
    // re-entrancy tracking the inner call would wait on the submission lock the outer one holds.
    let value = engine
        .runtime()
        .with_current_context("seam_raw", || {
            engine
                .runtime()
                .with_current_context("seam_raw", || 41u32)
                .map(|inner| inner + 1)
        })
        .expect("outer context");
    assert!(matches!(value, Ok(42)), "the nested closure ran: {value:?}");
    // And a later, non-nested activation still enters the context normally.
    let later = engine.runtime().with_current_context("seam_raw", || 7u32);
    assert!(matches!(later, Ok(7)), "a later activation starts fresh");
}

#[test]
#[ignore = "requires CUDA"]
fn the_session_copies_uploads_and_downloads() {
    let Some(mut engine) = engine() else { return };
    let source = device(&engine, vec![3.0, 1.0, 2.0]);
    let destination = device(&engine, vec![0.0; 3]);

    // A device-to-device copy between two registered spans, then a download to host.
    let copied = engine
        .with_raw("seam_raw", |session| {
            let from = session.tensor(source.as_typed::<f32>().expect("f32 source"))?;
            let to = session.tensor_mut(destination.as_typed::<f32>().expect("f32 destination"))?;
            unsafe {
                session.copy_bytes(to.raw_ptr(), from.raw_ptr(), from.byte_len(), "seam_raw")?
            };
            session.download_tensor(
                destination.as_typed::<f32>().expect("f32 destination"),
                "seam_raw",
            )
        })
        .expect("raw session");
    assert_eq!(copied.as_slice().expect("host values"), &[3.0, 1.0, 2.0]);

    // An upload lands in fresh scratch the session owns.
    let uploaded = engine
        .with_raw("seam_raw", |session| {
            let scratch = session.upload_bytes(&7u64.to_ne_bytes(), "seam_raw")?;
            Ok(scratch.byte_len())
        })
        .expect("raw session");
    assert_eq!(uploaded, 8);
}

#[test]
#[ignore = "requires CUDA"]
fn a_vendor_resource_is_created_once_per_engine() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let Some(mut engine) = engine() else { return };
    let created = AtomicUsize::new(0);
    // Two sessions on the same engine share the handle: the initialiser runs once.
    for _ in 0..2 {
        let value = engine
            .with_raw("seam_raw", |session| {
                let handle = session.resource(|| {
                    created.fetch_add(1, Ordering::SeqCst);
                    Ok::<u64, tenferro_tensor::Error>(42)
                })?;
                Ok(*handle)
            })
            .expect("vendor resource");
        assert_eq!(value, 42);
    }
    assert_eq!(created.load(Ordering::SeqCst), 1);
}

#[test]
#[ignore = "requires CUDA"]
fn a_borrowed_view_canonicalizes_into_owned_storage() {
    use tenferro_gpu::cuda::download_tensor;
    let Some(mut engine) = engine() else { return };
    // A transposed view names the same allocation with swapped strides; canonicalizing it must
    // produce a compact tensor holding the transposed values.
    let host = Tensor::from_vec_col_major(vec![2, 3], vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])
        .expect("host");
    let source = upload_tensor(engine.runtime(), &host).expect("upload");
    let transposed = {
        use tenferro_tensor::TensorStructural as _;
        engine
            .transpose_read(tenferro_tensor::TensorRead::from_tensor(&source), &[1, 0])
            .expect("transpose")
    };
    // A borrowed view of the transposed tensor, canonicalized through the entry an extension uses.
    let view = transposed.as_typed::<f32>().expect("f32 payload").as_view();
    let compact = engine.to_contiguous_view(&view).expect("canonicalize");
    let back = download_tensor(engine.runtime(), &Tensor::from_typed(compact)).expect("download");
    // Column-major `[3, 2]`: the source matrix is row0 = [1, 3, 5], row1 = [2, 4, 6].
    assert_eq!(
        back.as_slice::<f32>().expect("f32 payload"),
        &[1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
    );
}

/// Overwrite the span `tensor_write` hands out with `values`.
fn fill(engine: &mut CudaEngine, data: &mut TensorWrite<'_>, values: &[f32]) {
    let source = device(engine, values.to_vec());
    engine
        .with_raw("tensor_write", |session| {
            let from = session.tensor(source.as_typed::<f32>().expect("f32"))?;
            let to = session.tensor_write::<f32>(data, "tensor_write")?;
            assert_eq!(to.byte_len(), std::mem::size_of_val(values));
            // SAFETY: both are live spans of this engine's runtime and hold `byte_len` bytes.
            unsafe {
                session.copy_bytes(to.raw_ptr(), from.raw_ptr(), to.byte_len(), "tensor_write")
            }
        })
        .expect("write through the span");
}

fn read_f32(engine: &CudaEngine, tensor: &Tensor) -> Vec<f32> {
    tenferro_gpu::cuda::download_tensor(engine.runtime(), tensor)
        .expect("download")
        .as_slice::<f32>()
        .expect("f32")
        .to_vec()
}

#[test]
#[ignore = "requires CUDA"]
fn tensor_write_spans_an_owned_tensor_and_only_the_window_of_an_offset_view() {
    let Some(mut engine) = engine() else {
        return;
    };
    let mut owned = device(&engine, vec![0.0; 3]);
    fill(
        &mut engine,
        &mut TensorWrite::from_tensor(&mut owned),
        &[1.0, 2.0, 3.0],
    );
    assert_eq!(read_f32(&engine, &owned), [1.0, 2.0, 3.0]);

    let mut root = device(&engine, (0..8).map(|i| -(i as f32)).collect());
    let view = root
        .as_typed_mut::<f32>()
        .expect("f32")
        .backend_region_view_mut(vec![2, 2], vec![1, 2], 3)
        .expect("compact offset view");
    let mut data = TypedTensorWrite::from_view(view).into_tensor_write();
    fill(&mut engine, &mut data, &[10.0, 11.0, 12.0, 13.0]);
    assert_eq!(
        read_f32(&engine, &root),
        [-0.0, -1.0, -2.0, 10.0, 11.0, 12.0, 13.0, -7.0]
    );

    // An empty view spans zero bytes, whatever its offset.
    let view = root
        .as_typed_mut::<f32>()
        .expect("f32")
        .backend_region_view_mut(vec![0, 2], vec![1, 0], 8)
        .expect("empty view at the end");
    let mut data = TypedTensorWrite::from_view(view).into_tensor_write();
    let bytes = engine
        .with_raw("tensor_write", |session| {
            Ok(session
                .tensor_write::<f32>(&mut data, "tensor_write")?
                .byte_len())
        })
        .expect("empty span");
    assert_eq!(bytes, 0);
}

/// The error `tensor_write::<T>` gives for a destination it must refuse.
fn refusal<T: tenferro_tensor::TensorScalar>(
    engine: &mut CudaEngine,
    data: &mut TensorWrite<'_>,
) -> tenferro_tensor::Error {
    engine
        .with_raw("tensor_write", |session| {
            session.tensor_write::<T>(data, "tensor_write").map(drop)
        })
        .expect_err("the destination must be refused")
}

#[test]
#[ignore = "requires CUDA"]
fn tensor_write_refuses_noncompact_wrong_dtype_host_and_foreign_destinations() {
    let Some(mut engine) = engine() else {
        return;
    };
    let owner = CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("second engine");
    let mut foreign = device(&owner, vec![0.0; 2]);
    let error = refusal::<f32>(&mut engine, &mut TensorWrite::from_tensor(&mut foreign));
    assert_eq!(error.kind(), ErrorKind::RuntimeState, "{error}");
    let view = foreign
        .as_typed_mut::<f32>()
        .expect("f32")
        .backend_region_view_mut(vec![1], vec![1], 1)
        .expect("view");
    let error = refusal::<f32>(
        &mut engine,
        &mut TypedTensorWrite::from_view(view).into_tensor_write(),
    );
    assert_eq!(error.kind(), ErrorKind::RuntimeState, "{error}");

    let mut host = Tensor::from_vec_col_major(vec![2], vec![0.0_f32; 2]).expect("host");
    let error = refusal::<f32>(&mut engine, &mut TensorWrite::from_tensor(&mut host));
    assert_eq!(error.kind(), ErrorKind::RuntimeState, "{error}");

    let mut root = device(&engine, vec![0.0; 4]);
    let view = root
        .as_typed_mut::<f32>()
        .expect("f32")
        .backend_region_view_mut(vec![2], vec![2], 0)
        .expect("strided view");
    let mut data = TypedTensorWrite::from_view(view).into_tensor_write();
    let error = refusal::<f32>(&mut engine, &mut data);
    assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
    let error = refusal::<f64>(&mut engine, &mut TensorWrite::from_tensor(&mut root));
    assert!(
        matches!(
            error,
            tenferro_tensor::Error::Validation {
                source: ValidationError::DTypeMismatch {
                    expected: DType::F64,
                    actual: DType::F32,
                },
                ..
            }
        ),
        "{error}"
    );
}

#[test]
#[ignore = "requires CUDA"]
fn a_session_allocates_a_typed_output_the_extension_owns() {
    use tenferro_gpu::cuda::download_tensor;
    let Some(mut engine) = engine() else { return };
    let output = engine
        .with_raw("seam_raw", |session| session.alloc_output::<f32>(&[2, 3]))
        .expect("typed output");
    assert_eq!(output.shape(), &[2, 3]);
    let host = download_tensor(engine.runtime(), &Tensor::from_typed(output)).expect("download");
    assert_eq!(host.as_slice::<f32>().expect("f32 payload"), &[0.0; 6]);
}

#[test]
#[ignore = "requires CUDA"]
fn uninit_output_written_on_session_stream_reads_back_unchanged() {
    use tenferro_gpu::cuda::download_tensor;
    let Some(mut engine) = engine() else { return };

    // Drop a same-sized sentinel tensor first so pooled reuse would expose any partial write.
    let sentinel = f32::from_bits(0x7fc0_1234);
    drop(device(&engine, vec![sentinel; 6]));

    let expected = vec![1.5f32, -2.25, 3.75, 4.0, 5.5, -6.125];
    let source = device(&engine, expected.clone());
    let scalar_source = device(&engine, vec![42.5f32]);

    let (direct, via_scratch, scalar_out, empty_out) = engine
        .with_raw("seam_raw_uninit_roundtrip", |session| {
            let src_ref = session.tensor(
                source
                    .as_typed::<f32>()
                    .expect("f32 source payload for uninit roundtrip"),
            )?;

            // Direct write into `alloc_output_uninit` on the session stream.
            let out = session.alloc_output_uninit::<f32>(&[2, 3])?;
            assert_eq!(out.shape(), &[2, 3]);
            assert_eq!(out.byte_len(), 6 * std::mem::size_of::<f32>());
            assert!(!out.raw_ptr().is_null());
            assert_eq!(out.with_ptr(|ptr| ptr), out.raw_ptr());
            let direct = unsafe {
                session.copy_bytes(
                    out.raw_ptr(),
                    src_ref.raw_ptr(),
                    out.byte_len(),
                    "seam_raw_uninit_direct_copy",
                )?;
                out.assume_init()?
            };

            // Round-trip through `alloc_bytes_uninit` scratch into a second `alloc_output_uninit`.
            let scratch = session.alloc_bytes_uninit(out_bytes_len::<f32>(6), "seam_raw_uninit")?;
            assert_eq!(scratch.byte_len(), 6 * std::mem::size_of::<f32>());
            let out2 = session.alloc_output_uninit::<f32>(&[2, 3])?;
            let via_scratch = unsafe {
                scratch.with_ptr(|scratch_ptr| {
                    session.copy_bytes(
                        scratch_ptr,
                        src_ref.raw_ptr(),
                        scratch.byte_len(),
                        "seam_raw_uninit_to_scratch",
                    )?;
                    session.copy_bytes(
                        out2.raw_ptr(),
                        scratch_ptr,
                        out2.byte_len(),
                        "seam_raw_uninit_from_scratch",
                    )
                })?;
                out2.assume_init()?
            };

            // Rank-0 scalar output.
            let scalar_ref = session.tensor(
                scalar_source
                    .as_typed::<f32>()
                    .expect("f32 scalar source for uninit roundtrip"),
            )?;
            let scalar = session.alloc_output_uninit::<f32>(&[])?;
            assert_eq!(scalar.shape(), &[] as &[usize]);
            assert_eq!(scalar.byte_len(), std::mem::size_of::<f32>());
            let scalar_out = unsafe {
                session.copy_bytes(
                    scalar.raw_ptr(),
                    scalar_ref.raw_ptr(),
                    scalar.byte_len(),
                    "seam_raw_uninit_scalar_copy",
                )?;
                scalar.assume_init()?
            };

            // Zero-element output needs no element writes before `assume_init`.
            let empty = session.alloc_output_uninit::<f32>(&[0, 3])?;
            assert_eq!(empty.shape(), &[0, 3]);
            assert_eq!(empty.byte_len(), 0);
            let empty_out = unsafe { empty.assume_init()? };

            Ok((direct, via_scratch, scalar_out, empty_out))
        })
        .expect("uninit roundtrip raw session");

    assert_eq!(direct.shape(), &[2, 3]);
    let host_direct = download_tensor(engine.runtime(), &Tensor::from_typed(direct))
        .expect("download direct uninit output");
    assert_eq!(
        host_direct
            .as_slice::<f32>()
            .expect("host direct uninit f32 slice"),
        expected.as_slice()
    );

    assert_eq!(via_scratch.shape(), &[2, 3]);
    let host_scratch = download_tensor(engine.runtime(), &Tensor::from_typed(via_scratch))
        .expect("download scratch-routed uninit output");
    assert_eq!(
        host_scratch
            .as_slice::<f32>()
            .expect("host scratch-routed uninit f32 slice"),
        expected.as_slice()
    );

    assert_eq!(scalar_out.shape(), &[] as &[usize]);
    let host_scalar = download_tensor(engine.runtime(), &Tensor::from_typed(scalar_out))
        .expect("download scalar uninit output");
    assert_eq!(
        host_scalar
            .as_slice::<f32>()
            .expect("host scalar uninit f32 slice"),
        &[42.5f32]
    );

    assert_eq!(empty_out.shape(), &[0, 3]);
    let host_empty = download_tensor(engine.runtime(), &Tensor::from_typed(empty_out))
        .expect("download empty uninit output");
    assert!(host_empty
        .as_slice::<f32>()
        .expect("host empty uninit f32 slice")
        .is_empty());
}

fn out_bytes_len<T>(count: usize) -> usize {
    count * std::mem::size_of::<T>()
}

#[test]
#[ignore = "requires CUDA"]
fn uninit_allocations_submit_zero_memsets_and_free_when_dropped_unwritten() {
    let Some(mut engine) = engine() else { return };
    let runtime = engine.runtime().clone();
    let source = device(&engine, vec![1.0f32, 2.0, 3.0, 4.0]);

    // `CudaRuntime::stats()` takes the runtime's submission lock, which `engine.with_raw` holds
    // for the duration of the closure, so calling `stats()` inside `with_raw` fails fast with
    // `RuntimeState` and every stats snapshot happens outside `with_raw`.
    let before_drop_scope = runtime.stats().expect("runtime stats before drop scope");
    engine
        .with_raw("seam_raw_uninit_drop_unwritten", |session| {
            let reentrant = runtime
                .stats()
                .expect_err("CudaRuntime::stats inside with_raw must fail fast");
            assert_eq!(
                reentrant.kind(),
                tenferro_tensor::ErrorKind::RuntimeState,
                "re-entrant stats() must report RuntimeState, got {reentrant:?}"
            );
            let unwritten = session.alloc_output_uninit::<f64>(&[4, 8])?;
            assert_eq!(unwritten.shape(), &[4, 8]);
            assert_eq!(unwritten.byte_len(), 256);
            assert!(!unwritten.raw_ptr().is_null());
            // Dropping unwritten frees through the same stream-ordered release path as
            // `alloc_output`.
            drop(unwritten);
            Ok(())
        })
        .expect("unwritten drop raw session");

    let after_drop_scope = runtime.stats().expect("runtime stats after drop scope");
    assert_eq!(
        after_drop_scope.retirement.allocations,
        before_drop_scope.retirement.allocations + 1,
        "alloc_output_uninit must perform one device allocation"
    );
    assert_eq!(
        after_drop_scope.retirement.zero_fills, before_drop_scope.retirement.zero_fills,
        "alloc_output_uninit must submit zero cuMemsetD8Async calls"
    );
    assert_eq!(
        after_drop_scope.live_allocations, before_drop_scope.live_allocations,
        "dropping an unwritten UninitOutput must release its live allocation"
    );

    let assumed = engine
        .with_raw("seam_raw_uninit_counter", |session| {
            let scratch = session.alloc_bytes_uninit(1024, "seam_raw_uninit_counter")?;
            assert_eq!(scratch.byte_len(), 1024);
            assert!(!scratch.with_ptr(|ptr| ptr).is_null());

            let src_ref = session.tensor(
                source
                    .as_typed::<f32>()
                    .expect("f32 source for uninit counter test"),
            )?;
            let out = session.alloc_output_uninit::<f32>(&[4])?;
            unsafe {
                session.copy_bytes(
                    out.raw_ptr(),
                    src_ref.raw_ptr(),
                    out.byte_len(),
                    "seam_raw_uninit_counter_copy",
                )?;
                out.assume_init()
            }
        })
        .expect("uninit counter raw session");

    let after_counter_scope = runtime.stats().expect("runtime stats after counter scope");
    assert_eq!(
        after_counter_scope.retirement.allocations,
        after_drop_scope.retirement.allocations + 2,
        "alloc_bytes_uninit and alloc_output_uninit must perform two device allocations"
    );
    assert_eq!(
        after_counter_scope.retirement.zero_fills, before_drop_scope.retirement.zero_fills,
        "uninitialized raw session allocations must submit zero cuMemsetD8Async calls"
    );
    assert!(
        after_counter_scope.live_allocations > before_drop_scope.live_allocations,
        "the assumed TypedTensor must keep at least one live allocation before drop"
    );

    drop(assumed);
    // First synchronize drains the stream so the raw scope's sealed epoch event completes;
    // second synchronize observes the completed epoch and drops its retained scratch keepalive.
    runtime
        .synchronize()
        .expect("drain stream after uninit counter test");
    runtime
        .synchronize()
        .expect("retire keepalives after uninit counter test");
    assert_eq!(
        runtime
            .stats()
            .expect("runtime stats after synchronize")
            .live_allocations,
        before_drop_scope.live_allocations,
        "all temporary uninit allocations must be released after synchronize"
    );
}

#[test]
#[ignore = "requires CUDA"]
fn zeroed_alloc_bytes_and_alloc_output_zero_fill_and_increment_counter() {
    use tenferro_gpu::cuda::download_tensor;
    let Some(mut engine) = engine() else { return };
    let runtime = engine.runtime().clone();

    // Drop a matching 256-byte non-zero tensor before each zeroed allocation to exercise pool
    // reuse with non-zero bytes; the `retirement.zero_fills` counter delta below is the direct
    // proof that each zeroed entry submitted `cuMemsetD8Async` (recorded synchronously on
    // enqueue in `RawScope::alloc_zeroed`).
    drop(device(&engine, vec![-42.0f32; 64]));
    let before_bytes = runtime
        .stats()
        .expect("runtime stats before alloc_bytes")
        .retirement
        .zero_fills;

    // Copy `alloc_bytes` into an uninit output so we observe its zeroed contents without adding
    // a second zero fill in this scope.
    let from_alloc_bytes = engine
        .with_raw("seam_raw_zero_fill_bytes", |session| {
            let scratch = session.alloc_bytes(256, "seam_raw_zero_fill_bytes")?;
            let captured = session.alloc_output_uninit::<f32>(&[64])?;
            unsafe {
                scratch.with_ptr(|scratch_ptr| {
                    session.copy_bytes(
                        captured.raw_ptr(),
                        scratch_ptr,
                        captured.byte_len(),
                        "seam_raw_capture_zero_bytes",
                    )
                })?;
                captured.assume_init()
            }
        })
        .expect("zero fill alloc_bytes raw session");

    let after_bytes = runtime
        .stats()
        .expect("runtime stats after alloc_bytes")
        .retirement
        .zero_fills;
    assert_eq!(
        after_bytes,
        before_bytes + 1,
        "alloc_bytes must submit one cuMemsetD8Async zero fill and alloc_output_uninit must submit zero"
    );

    let host_bytes = download_tensor(engine.runtime(), &Tensor::from_typed(from_alloc_bytes))
        .expect("download captured alloc_bytes");
    assert_eq!(
        host_bytes
            .as_slice::<f32>()
            .expect("host captured alloc_bytes slice"),
        &[0.0f32; 64]
    );

    // Release the previous scope's retained scratch and drop another matching 256-byte non-zero
    // tensor so `alloc_output` runs with no competing live 256-byte allocation in flight.
    runtime
        .synchronize()
        .expect("drain stream before alloc_output zero-fill check");
    runtime
        .synchronize()
        .expect("retire keepalives before alloc_output zero-fill check");
    drop(device(&engine, vec![-42.0f32; 64]));
    let before_output = runtime
        .stats()
        .expect("runtime stats before alloc_output")
        .retirement
        .zero_fills;
    assert_eq!(
        before_output, after_bytes,
        "uploading a non-zero tensor must not increment zero_fills"
    );

    let from_alloc_output = engine
        .with_raw("seam_raw_zero_fill_output", |session| {
            session.alloc_output::<f32>(&[64])
        })
        .expect("zero fill alloc_output raw session");

    assert_eq!(
        runtime
            .stats()
            .expect("runtime stats after alloc_output")
            .retirement
            .zero_fills,
        before_output + 1,
        "alloc_output must submit one cuMemsetD8Async zero fill"
    );

    let host_output = download_tensor(engine.runtime(), &Tensor::from_typed(from_alloc_output))
        .expect("download zeroed alloc_output");
    assert_eq!(
        host_output
            .as_slice::<f32>()
            .expect("host zeroed alloc_output slice"),
        &[0.0f32; 64]
    );
}

#[test]
#[ignore = "requires CUDA"]
fn foreign_module_persists_across_processes_via_artifact_cache() {
    use std::ffi::c_void;
    use tenferro_gpu::cuda::raw::ModuleOptions;

    const ROLE_ENV: &str = "TENFERRO_TEST_FOREIGN_MODULE_XPROC_ROLE";
    const TEST_NAME: &str = "foreign_module_persists_across_processes_via_artifact_cache";
    const SOURCE: &str = r#"
extern "C" __global__ void add_one_f32(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = in[i] + 1.0f;
    }
}
"#;

    let fmad_false = ModuleOptions {
        fmad: false,
        max_registers: None,
        extra_options: Vec::new(),
    };
    let fmad_true = ModuleOptions {
        fmad: true,
        max_registers: None,
        extra_options: Vec::new(),
    };

    let run_kernel = |engine: &mut CudaEngine, options: &ModuleOptions| -> Vec<f32> {
        let input = device(engine, vec![1.0, 2.0, 3.0, 4.0]);
        let output = device(engine, vec![0.0; 4]);
        let downloaded = engine
            .with_raw("seam_raw_foreign_module", |session| {
                let module = session.module(SOURCE, &["add_one_f32"], options)?;
                let in_ref = session.tensor(input.as_typed::<f32>().expect("f32 foreign input"))?;
                let out_mut =
                    session.tensor_mut(output.as_typed::<f32>().expect("f32 foreign output"))?;
                let mut in_ptr = in_ref.raw_ptr();
                let mut out_ptr = out_mut.raw_ptr();
                let mut n: i32 = 4;
                let mut params: [*mut c_void; 3] = [
                    (&mut in_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut out_ptr as *mut *mut c_void).cast::<c_void>(),
                    (&mut n as *mut i32).cast::<c_void>(),
                ];
                // SAFETY: `add_one_f32` takes `(const float*, float*, int)` and both buffers hold
                // 4 `f32` elements on this runtime's stream.
                unsafe {
                    module.launch("add_one_f32", (1, 1, 1), (4, 1, 1), 0, &mut params)?;
                }
                session.download_tensor(
                    output
                        .as_typed::<f32>()
                        .expect("f32 foreign output download"),
                    "seam_raw_foreign_module",
                )
            })
            .expect("foreign module launch session");
        downloaded
            .as_slice()
            .expect("downloaded foreign output slice")
            .to_vec()
    };

    if let Ok(role) = std::env::var(ROLE_ENV) {
        let Some(mut engine) = engine() else { return };
        match role.as_str() {
            "writer" => {
                assert_eq!(engine.runtime().compile_attempts(), 0);
                assert_eq!(engine.runtime().module_loads(), 0);
                let first = run_kernel(&mut engine, &fmad_false);
                assert_eq!(first, vec![2.0, 3.0, 4.0, 5.0]);
                assert_eq!(
                    engine.runtime().compile_attempts(),
                    1,
                    "writer process should compile once on a cold artifact dir"
                );
                assert_eq!(engine.runtime().module_loads(), 1);
                assert_eq!(
                    engine
                        .runtime()
                        .artifact_dir_stats()
                        .expect("writer artifact dir stats")
                        .entries,
                    1
                );

                // Second call in the same process hits the per-runtime in-memory module cache.
                let second = run_kernel(&mut engine, &fmad_false);
                assert_eq!(second, vec![2.0, 3.0, 4.0, 5.0]);
                assert_eq!(engine.runtime().compile_attempts(), 1);
                assert_eq!(
                    engine.runtime().module_loads(),
                    1,
                    "second call in writer process must skip module load"
                );
            }
            "reader" => {
                assert_eq!(engine.runtime().compile_attempts(), 0);
                assert_eq!(engine.runtime().module_loads(), 0);
                let warm = run_kernel(&mut engine, &fmad_false);
                assert_eq!(warm, vec![2.0, 3.0, 4.0, 5.0]);
                assert_eq!(
                    engine.runtime().compile_attempts(),
                    0,
                    "reader process must read back the artifact with zero NVRTC compiles"
                );
                assert_eq!(
                    engine.runtime().module_loads(),
                    1,
                    "reader process loads the cached image once"
                );

                // Second call in the reader process skips both NVRTC and disk/module load.
                let warm_again = run_kernel(&mut engine, &fmad_false);
                assert_eq!(warm_again, vec![2.0, 3.0, 4.0, 5.0]);
                assert_eq!(engine.runtime().compile_attempts(), 0);
                assert_eq!(engine.runtime().module_loads(), 1);

                // Changing fmad must miss the artifact cache and compile a distinct image.
                let flipped = run_kernel(&mut engine, &fmad_true);
                assert_eq!(flipped, vec![2.0, 3.0, 4.0, 5.0]);
                assert_eq!(
                    engine.runtime().compile_attempts(),
                    1,
                    "changing fmad must miss the persistent cache"
                );
                assert_eq!(engine.runtime().module_loads(), 2);
                assert_eq!(
                    engine
                        .runtime()
                        .artifact_dir_stats()
                        .expect("reader artifact dir stats after fmad flip")
                        .entries,
                    2
                );

                // `clear_artifact_dir` removes both foreign images.
                let removed = engine
                    .runtime()
                    .clear_artifact_dir()
                    .expect("clear foreign artifact dir");
                assert_eq!(removed.entries, 2);
                assert_eq!(
                    engine
                        .runtime()
                        .artifact_dir_stats()
                        .expect("artifact dir empty after clear")
                        .entries,
                    0
                );
            }
            other => panic!("unexpected foreign-module child role: {other}"),
        }
        return;
    }

    if !gpu_available() {
        return;
    }

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let cache_dir = std::env::temp_dir().join(format!(
        "tenferro-foreign-module-xproc-cuda-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&cache_dir);
    std::fs::create_dir_all(&cache_dir).expect("create cross-process CUDA cache dir");
    let _cleanup = Cleanup(cache_dir.clone());

    let exe = std::env::current_exe().expect("locate seam_raw test binary");
    for role in ["writer", "reader"] {
        let output = std::process::Command::new(&exe)
            .args(["--exact", TEST_NAME, "--ignored", "--nocapture"])
            .env(ROLE_ENV, role)
            .env("TENFERRO_CUDA_ARTIFACT_CACHE", &cache_dir)
            .output()
            .expect("spawn cross-process foreign-module child");
        assert!(
            output.status.success(),
            "cross-process foreign-module `{role}` child failed ({:?})\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
