//! Host fixture for the device retirement boundary. RustFFT does the actual
//! computation; the explicit queue models work that cannot complete until drain.

use rustfft::{num_complex::Complex64, Fft, FftPlanner};
use std::{
    sync::{Arc, Mutex},
    thread::{self, ThreadId},
};

type Trace = Arc<Mutex<Vec<(usize, Event)>>>;

#[derive(Debug, PartialEq)]
enum Event {
    Completed,
    Destroyed,
}

struct Plan {
    id: usize,
    fft: Arc<dyn Fft<f64>>,
    runtime_lock: Arc<Mutex<()>>,
    trace: Trace,
}

impl Drop for Plan {
    fn drop(&mut self) {
        // Model a vendor destructor that must re-enter the context lock.
        let _context = self
            .runtime_lock
            .try_lock()
            .expect("destruction under runtime lock");
        self.trace.lock().unwrap().push((self.id, Event::Destroyed));
    }
}

struct Submission {
    lease: Arc<Plan>,
    output: Arc<Mutex<Vec<Complex64>>>,
}

struct HostFixture {
    runtime_lock: Arc<Mutex<()>>,
    cached: Option<Arc<Plan>>,
    pending: Vec<Submission>,
    trace: Trace,
    caller: ThreadId,
}

impl HostFixture {
    fn submit(&mut self, id: usize, len: usize) -> Arc<Mutex<Vec<Complex64>>> {
        let lease = Arc::new(Plan {
            id,
            fft: FftPlanner::new().plan_fft_forward(len),
            runtime_lock: self.runtime_lock.clone(),
            trace: self.trace.clone(),
        });
        let mut data = vec![Complex64::default(); len];
        data[0] = Complex64::new(id as f64, 0.0);
        let output = Arc::new(Mutex::new(data));
        self.pending.push(Submission {
            lease: lease.clone(),
            output: output.clone(),
        });
        self.cached = Some(lease);
        output
    }
}

impl Drop for HostFixture {
    fn drop(&mut self) {
        assert_eq!(thread::current().id(), self.caller);
        let completed = {
            let _runtime = self.runtime_lock.lock().unwrap();
            for job in &self.pending {
                job.lease.fft.process(&mut job.output.lock().unwrap());
                self.trace
                    .lock()
                    .unwrap()
                    .push((job.lease.id, Event::Completed));
            }
            std::mem::take(&mut self.pending)
        };
        drop(completed);
        drop(self.cached.take());
    }
}

#[test]
fn delayed_fft_eviction_and_shutdown_retire_outside_runtime_lock() {
    let trace = Trace::default();
    let mut engine = HostFixture {
        runtime_lock: Arc::default(),
        cached: None,
        pending: Vec::new(),
        trace: trace.clone(),
        caller: thread::current().id(),
    };
    let first = engine.submit(1, 4);
    let second = engine.submit(2, 8);
    assert_eq!(engine.cached.as_ref().unwrap().id, 2);
    assert_eq!(Arc::strong_count(&engine.pending[0].lease), 1);
    assert!(trace.lock().unwrap().is_empty());
    assert_eq!(first.lock().unwrap()[1], Complex64::default());
    drop(engine);
    assert_eq!(
        *trace.lock().unwrap(),
        [
            (1, Event::Completed),
            (2, Event::Completed),
            (1, Event::Destroyed),
            (2, Event::Destroyed)
        ]
    );
    assert_eq!(*first.lock().unwrap(), [Complex64::new(1.0, 0.0); 4]);
    assert_eq!(*second.lock().unwrap(), [Complex64::new(2.0, 0.0); 8]);
}
