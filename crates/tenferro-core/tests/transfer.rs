//! Explicit transfers between the host and one device domain (S4, S6, T7, E5).

mod queue_device;

use std::ptr::NonNull;

use num_complex::{Complex32, Complex64};
use queue_device::*;
use tenferro_core::{
    engine::{Device, Engine},
    layout::Layout,
    op::Error,
    storage::{Domain, ExternalPayload, ReadOnlyHost},
    tensor::{DType, Element, Rank, Tensor, TensorError},
};

struct Host;
impl Device for Host {}

fn host_values<T: Element>(x: &Tensor) -> Vec<T> {
    assert!(x.layout().is_compact());
    x.map().unwrap().host::<T>().unwrap().data().to_vec()
}

#[test]
fn every_dtype_survives_a_round_trip_with_its_claims() {
    fn check<T: Element + PartialEq + std::fmt::Debug>(values: [T; 3]) {
        let mut gpu = gpu(true);
        let x: Tensor<T, Rank<2>> = Tensor::new([3, 1], &values).unwrap();
        let there: Tensor<T, Rank<2>> = x.to_device(&mut gpu.engine).unwrap();
        assert!(matches!(there.map().err(), Some(TensorError::NotHost)));
        let back: Tensor<T, Rank<2>> = there.to_host(&mut gpu.engine).unwrap();
        assert_eq!(back.layout().dims(), [3, 1]);
        assert_eq!(host_values::<T>(&back), values);
        assert_eq!(gpu.engine.usage().packed, 0);
    }
    check([1.5_f32, -2.0, 3.0]);
    check([1.5_f64, -2.0, 3.0]);
    check([1_i32, -2, 3]);
    check([1_i64, -2, i64::MAX]);
    check([true, false, true]);
    check([1.0, -2.0, 3.0].map(|re| Complex32::new(re, -re)));
    check([1.0, -2.0, 3.0].map(|re| Complex64::new(re, -re)));
}

#[test]
fn a_queued_upload_does_not_read_the_host_memory_of_the_caller() {
    let mut gpu = gpu(true);
    let mut x = Tensor::new([2], &[1.0, 2.0]).unwrap();
    let there = x.to_device(&mut gpu.engine).unwrap();
    assert_eq!(gpu.queue.0.borrow().len(), 1, "the copy is still queued");
    // The upload keeps no handle, so the caller may write and drop at once.
    let mut guard = x.map_mut().unwrap();
    guard.host().unwrap().data_mut().fill(9.0);
    guard.commit();
    drop(x);
    let back = there.to_host(&mut gpu.engine).unwrap();
    assert_eq!(host_values::<f64>(&back), [1.0, 2.0]);
}

#[test]
fn host_views_arrive_compact_and_are_packed_only_if_they_have_gaps() {
    let mut gpu = gpu(true);
    let x = Tensor::new([2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let mut send = |x: &Tensor| {
        let before = gpu.engine.usage().packed;
        let there = x.to_device(&mut gpu.engine).unwrap();
        gpu.queue.drain();
        assert_eq!(there.layout(), &compact(x.layout().dims()));
        (cells(&there), gpu.engine.usage().packed - before)
    };
    // A contiguous part with an offset is copied as it is, and nothing else.
    assert_eq!(
        send(&x.slice(1, 1..3, 1).unwrap()),
        (vec![3.0, 4.0, 5.0, 6.0], 0)
    );
    assert_eq!(send(&x.t()), (vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0], 6));
    assert_eq!(
        send(&x.slice(0, 1..2, 1).unwrap()),
        (vec![2.0, 4.0, 6.0], 3)
    );
    let reversed = x.slice(1, 0..3, -1).unwrap();
    assert_eq!(send(&reversed), (vec![5.0, 6.0, 3.0, 4.0, 1.0, 2.0], 6));
    let row = Tensor::new([1], &[7.0]).unwrap();
    let repeated = row.broadcast_in_dim([3], &[0]).unwrap();
    assert_eq!(send(&repeated), (vec![7.0; 3], 3));
}

#[test]
fn device_views_are_gathered_on_the_device_before_the_download() {
    let mut gpu = gpu(true);
    let x = Tensor::new([2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let there = x.to_device(&mut gpu.engine).unwrap();
    let part = there.slice(1, 1..3, 1).unwrap();
    let back = part.to_host(&mut gpu.engine).unwrap();
    assert_eq!(host_values::<f64>(&back), [3.0, 4.0, 5.0, 6.0]);
    assert_eq!(gpu.engine.usage().packed, 0);
    let back = part.t().to_host(&mut gpu.engine).unwrap();
    assert_eq!(back.layout().dims(), [2, 2]);
    assert_eq!(host_values::<f64>(&back), [3.0, 5.0, 4.0, 6.0]);
    assert_eq!(gpu.engine.usage().packed, 4);

    let z = [1.0, 2.0, 3.0, 4.0].map(|re| Complex64::new(re, -re));
    let there = Tensor::new([2, 2], &z).unwrap().to_device(&mut gpu.engine);
    let back = there.unwrap().t().to_host(&mut gpu.engine).unwrap();
    assert_eq!(host_values::<Complex64>(&back), [z[0], z[2], z[1], z[3]]);

    // Without a combine kernel only contiguous elements can be fetched.
    let mut plain = self::gpu(false);
    let there = x.to_device(&mut plain.engine).unwrap();
    let refused = there.t().to_host(&mut plain.engine);
    assert!(matches!(refused, Err(Error::Unsupported)));
    let back = there.to_host(&mut plain.engine).unwrap();
    assert_eq!(host_values::<f64>(&back), host_values::<f64>(&x));
}

#[test]
fn memory_that_is_already_there_is_shared() {
    let mut gpu = gpu(true);
    let x = Tensor::new([2], &[1.0, 2.0]).unwrap();
    let same = x.to_host(&mut gpu.engine).unwrap();
    assert_eq!(
        same.map().unwrap().host().unwrap().data().as_ptr(),
        x.map().unwrap().host().unwrap().data().as_ptr()
    );
    assert!(x.to_host(&mut Engine::new(Host)).is_ok());

    let there = x.to_device(&mut gpu.engine).unwrap();
    let jobs = gpu.queue.0.borrow().len();
    let again = there.to_device(&mut gpu.engine).unwrap();
    let allocation = |x: &Tensor| x.device::<Memory>().unwrap().allocation.clone();
    assert_eq!(allocation(&again), allocation(&there));
    assert_eq!(gpu.queue.0.borrow().len(), jobs);
}

#[test]
fn a_transfer_refuses_memory_that_the_engine_cannot_use() {
    let (mut one, mut two) = (gpu(true), gpu(true));
    let mut host = Engine::new(Host);
    let x = Tensor::new([1], &[1.0]).unwrap();
    let there = x.to_device(&mut one.engine).unwrap();

    let refused = |result: Result<Tensor<f64, Rank<1>>, Error>| result.unwrap_err();
    assert!(matches!(refused(x.to_device(&mut host)), Error::Placement));
    assert!(matches!(
        refused(there.to_host(&mut host)),
        Error::Placement
    ));
    // Only a transfer that borrows both engines crosses domains (S4).
    for result in [
        there.to_device(&mut two.engine),
        there.to_host(&mut two.engine),
    ] {
        assert!(matches!(refused(result), Error::Domain));
    }
    assert!(two.queue.0.borrow().is_empty());

    let memory = there.device::<Memory>().unwrap();
    *memory.lost.lock().unwrap() = Some("stream error".into());
    for result in [
        there.to_device(&mut one.engine),
        there.to_host(&mut one.engine),
    ] {
        assert!(matches!(refused(result), Error::Quarantined(cause) if cause == "stream error"));
    }

    let payload = Tensor::from_external([1], ExternalPayload::new(7_u8)).unwrap();
    for result in [
        payload.to_device(&mut one.engine),
        payload.to_host(&mut one.engine),
    ] {
        assert!(matches!(result, Err(Error::Unsupported)));
    }

    let mut backing = [1.0_f64];
    // SAFETY: the array outlives the tensor and is not written meanwhile.
    let foreign = unsafe { ReadOnlyHost::new(NonNull::from(&mut backing[0]), 1, false, || {}) };
    let unknown = Tensor::from_read_only_host(compact(&[1]), foreign).unwrap();
    for result in [
        unknown.to_device(&mut one.engine),
        unknown.to_host(&mut one.engine),
    ] {
        let uninitialised = Error::Tensor(TensorError::Uninitialised).to_string();
        assert_eq!(result.unwrap_err().to_string(), uninitialised);
    }
}

#[test]
fn an_empty_transfer_does_not_reach_the_device() {
    let mut gpu = gpu(true);
    let x = Tensor::<f64, Rank<2>>::new([0, 3], &[]).unwrap();
    // The first call of a hook would fail; only the allocation is one.
    let there = x.to_device(&mut gpu.engine).unwrap();
    gpu.fault.set(Some(Fault::Panic));
    let back = there.t().to_host(&mut gpu.engine).unwrap();
    assert_eq!(back.layout().dims(), [3, 0]);
    assert!(host_values::<f64>(&back).is_empty());
    assert!(gpu.queue.0.borrow().is_empty());
}

#[test]
fn a_failed_transfer_leaves_the_engine_usable_unless_completion_is_unproven() {
    let x = Tensor::new([2], &[1.0, 2.0]).unwrap();
    for upload in [true, false] {
        let mut gpu = gpu(true);
        let there = x.to_device(&mut gpu.engine).unwrap();
        let mut run = |fault: Option<Fault>| {
            gpu.fault.set(fault);
            if upload {
                x.to_device(&mut gpu.engine)
            } else {
                there.to_host(&mut gpu.engine)
            }
        };
        let refused = run(Some(Fault::Refused)).unwrap_err();
        assert_eq!(refused.to_string(), "device error: out of memory");
        let incomplete = run(Some(Fault::Incomplete)).unwrap_err();
        match incomplete {
            Error::Layout => assert!(upload),
            Error::Unwritten => assert!(!upload),
            other => panic!("{other}"),
        }
        run(None).unwrap();

        for (fault, first) in [
            (Fault::Unproven, "event is lost"),
            (Fault::Panic, "bug in the device"),
        ] {
            let broken = |result: Result<Tensor<f64, Rank<1>>, Error>| matches!(result, Err(Error::EngineBroken(cause)) if cause == first);
            let mut gpu = self::gpu(true);
            let there = x.to_device(&mut gpu.engine).unwrap();
            gpu.fault.set(Some(fault));
            assert!(broken(if upload {
                x.to_device(&mut gpu.engine)
            } else {
                there.to_host(&mut gpu.engine)
            }));
            // Every transfer is refused now, even one that would only share.
            assert!(broken(x.to_device(&mut gpu.engine)));
            assert!(broken(there.to_host(&mut gpu.engine)));
            assert!(broken(x.to_host(&mut gpu.engine)));
            gpu.engine.recover().unwrap();
            let back = there.to_host(&mut gpu.engine).unwrap();
            assert_eq!(host_values::<f64>(&back), [1.0, 2.0]);
        }
    }
}

#[test]
fn uploaded_memory_obeys_the_rules_of_an_allocation() {
    let mut gpu = gpu(true);
    let x = Tensor::new([2], &[1.0, 2.0]).unwrap();
    let defects: [(Defect, &str); 3] = [
        (|m| m.writable = false, "destination storage is read-only"),
        (
            |m| m.domain = Domain::new(),
            "device operand belongs to another domain",
        ),
        (
            |m| m.alignment = 4,
            "device memory is not aligned for the dtype",
        ),
    ];
    for (defect, message) in defects {
        gpu.defect.set(Some(defect));
        let error = x.to_device(&mut gpu.engine).unwrap_err();
        assert_eq!(error.to_string(), message);
    }
    gpu.defect.set(None);
    assert!(x.to_device(&mut gpu.engine).is_ok());
}

#[test]
fn a_backend_without_transfers_refuses_them() {
    struct Plain(Domain);
    impl Device for Plain {
        fn target(&self) -> tenferro_core::engine::EngineTarget {
            tenferro_core::engine::EngineTarget::device(self.0)
        }
    }
    let domain = Domain::new();
    let mut engine = Engine::new(Plain(domain));
    let x = Tensor::new([1], &[1.0]).unwrap();
    assert!(matches!(x.to_device(&mut engine), Err(Error::Unsupported)));
    let there = Memory::new(domain, &[1.0]).tensor(Layout::compact(&[1]).unwrap());
    assert_eq!(there.dtype(), DType::F64);
    assert!(matches!(
        there.to_host(&mut engine),
        Err(Error::Unsupported)
    ));
}
