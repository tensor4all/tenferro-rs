//! Per-step device live bytes and cuTENSOR workspace for the largest n30m14 step (#2998).
//!
//! #2998 reports a 34.1 GB device peak for the n30m14 sampled-einsum workload, where the
//! largest tensor is 2^30 complex64 (8 GiB). The attribution in #2999 splits that peak into
//! the contraction's two operands (A and the result D, 2 x 8 GiB), the six-qubit block
//! (2^12 elements) and cuTENSOR's own contraction workspace, which is the one term that
//! depends on the cuTENSOR version. This example measures exactly that shape, without the
//! fixture the workload needs:
//!
//! * one step is the largest step of the scheme: `A[0..Q)` contracted with a `K`-qubit block
//!   over qubits `0..K` and written to `D[K..Q) + [Q..Q+K)`, both `A` and `D` holding `2^Q`
//!   elements of the requested dtype;
//! * `--steps` such steps run on one engine and one cuTENSOR handle, after `--warmup` untimed
//!   ones, so the reported steady time per step is the warm plan's;
//! * after each step the example samples [`CudaRuntime::stats`] `live_bytes` and
//!   [`Cutensor::workspace_bytes`] (the workspace that step borrowed), feeds both to [`LiveBytesTrace`], and prints the `--top`
//!   steps by each of the two numbers, then one JSON line with the observed peak live bytes
//!   and the steady time per step.
//!
//! Nothing here changes an allocation policy: it measures the shipped path, so a reading is
//! the same number the workload pays. The operands are allocated and filled by the engine
//! (`fill_scalar`), so the host memory the run needs is the `K`-qubit block's only.
//!
//! ```text
//! cargo run --release -p tenferro-gpu --features cuda --example cuda_live_bytes -- \
//!     --backend cuda --dtype c32 --qubits 30 --block-qubits 6 --steps 3
//! ```
//!
//! `--qubits` scales the measured tensor (`2^Q` elements); the acceptance figures in #2998
//! are for `--qubits 30 --dtype c32` (the default; 2 x 8 GiB of device memory before the
//! workspace). `--dtype c32` is the NumPy `complex64` of #2998, 8 bytes per element;
//! tenferro's `--dtype c64` is double precision, 16 bytes per element, and doubles the
//! footprint (2 x 16 GiB). `--dtype f64` is 8 bytes per element. Lower it to fit a smaller card, but then the peak is not the n30m14 one.

use std::time::Instant;

use num_complex::{Complex32, Complex64};
use t4a_cuda_kernels::DType;
use tenferro_gpu::cuda::{
    device_buffer, gpu_available, upload_tensor, Contraction, CudaDeviceId, CudaEngine, Cutensor,
    LiveBytesTrace, Operand,
};
use tenferro_tensor::{ContractionScalar, Engine, Tensor};

/// The `--top` default: how many steps of the trace to print.
const DEFAULT_TOP: usize = 10;

/// One run's settings, in the shape of the repository's benchmark drivers:
/// `--backend`, `--dtype`, `--steps` plus the case's own sizes.
struct Config {
    /// The backend to measure; only `cuda` exists for this example.
    backend: String,
    /// The dtype of every contraction operand and of the result.
    dtype: DType,
    /// `--dtype` as it was written (`c32`, `c64` or `f64`), for the record line.
    dtype_name: &'static str,
    /// `Q`: each of `A` and `D` holds `2^Q` elements, one two-dimensional mode per qubit.
    qubits: usize,
    /// `K`: how many qubits the contracted block acts on (a gate is `1`, the largest step's
    /// block is `6`).
    block_qubits: usize,
    /// Timed steps.
    steps: usize,
    /// Untimed steps before the timed ones (the cold plan).
    warmup: usize,
    /// Steps to list, highest first.
    top: usize,
    /// Device ordinal.
    device: u32,
}

impl Config {
    /// Parse `--flag value` pairs, ignoring the `--bench` argument `cargo bench` appends.
    fn parse() -> Result<Config, String> {
        let mut backend = None;
        let mut dtype_name: &'static str = "c32";
        let mut qubits = 30usize;
        let mut block_qubits = 6usize;
        let mut steps = 3usize;
        let mut warmup = 1usize;
        let mut top = DEFAULT_TOP;
        let mut device = 0u32;
        let args = std::env::args()
            .skip(1)
            .filter(|argument| argument != "--bench")
            .collect::<Vec<_>>();
        let mut index = 0;
        while index < args.len() {
            let value = args
                .get(index + 1)
                .ok_or_else(|| format!("missing value after {}", args[index]))?;
            match args[index].as_str() {
                "--backend" => backend = Some(value.clone()),
                "--dtype" => {
                    dtype_name = match value.as_str() {
                        "c32" => "c32",
                        "c64" => "c64",
                        "f64" => "f64",
                        other => return Err(format!("unknown dtype {other:?} (c32, c64 or f64)")),
                    }
                }
                "--qubits" => qubits = parse(value, "qubits")?,
                "--block-qubits" => block_qubits = parse(value, "block-qubits")?,
                "--steps" => steps = parse(value, "steps")?,
                "--warmup" => warmup = parse(value, "warmup")?,
                "--top" => top = parse(value, "top")?,
                "--device" => device = parse(value, "device")?,
                other => return Err(format!("unknown option {other:?}")),
            }
            index += 2;
        }
        let backend = backend.ok_or_else(|| "--backend is required".to_string())?;
        if backend != "cuda" {
            return Err(format!(
                "unknown backend {backend:?}; this example measures the CUDA engine only"
            ));
        }
        if steps == 0 || top == 0 {
            return Err("--steps and --top must be positive".into());
        }
        if block_qubits == 0 || block_qubits >= qubits {
            return Err("--block-qubits must be in 1..--qubits".into());
        }
        // `2^Q` elements of the widest dtype must be addressable, and the two operands must be
        // allocatable: refuse an exponent no device could hold instead of failing in cuTENSOR.
        if qubits > 40 {
            return Err(format!(
                "--qubits {qubits} is beyond any device: A and D hold 2^{qubits} elements each"
            ));
        }
        let dtype = match dtype_name {
            "c32" => DType::C32,
            "c64" => DType::C64,
            _ => DType::F64,
        };
        Ok(Config {
            backend,
            dtype,
            dtype_name,
            qubits,
            block_qubits,
            steps,
            warmup,
            top,
            device,
        })
    }

    /// Bytes per element of the measured dtype.
    fn element_bytes(&self) -> u64 {
        match self.dtype {
            DType::F64 | DType::C32 => 8,
            _ => 16,
        }
    }

    /// The zero scalar the operands are allocated with.
    fn zero(&self) -> ContractionScalar {
        match self.dtype {
            DType::F64 => ContractionScalar::F64(0.0),
            DType::C32 => ContractionScalar::C32(Complex32::new(0.0, 0.0)),
            _ => ContractionScalar::C64(Complex64::new(0.0, 0.0)),
        }
    }
}

fn parse<T: std::str::FromStr>(value: &str, field: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("invalid --{field}: {value:?}"))
}

/// The `K`-qubit block: a `2K`-mode tensor, one input and one output mode per qubit. The values
/// are all ones, which keeps the operand finite; the measurement does not depend on them.
fn block_tensor(dtype: DType, block_qubits: usize) -> tenferro_tensor::Result<Tensor> {
    let shape = vec![2usize; 2 * block_qubits];
    let len = 1usize
        .checked_shl(2 * block_qubits as u32)
        .expect("the block size is bounded by --qubits");
    match dtype {
        DType::F64 => Tensor::from_vec_col_major(shape, vec![1.0f64; len]),
        DType::C32 => Tensor::from_vec_col_major(shape, vec![Complex32::new(1.0, 0.0); len]),
        _ => Tensor::from_vec_col_major(shape, vec![Complex64::new(1.0, 0.0); len]),
    }
}

/// The compact strides of a `2^n` element tensor whose modes are listed outermost first.
fn compact_strides(modes: usize) -> Vec<i64> {
    (0..modes).map(|mode| 1i64 << mode).collect()
}

/// A byte count in GiB, for the printed reading.
fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// The median of the samples, or `NaN` for none.
fn median(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return f64::NAN;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A usage error is the caller's argument, not a measurement failure: report it as one line
    // and keep `Error: "..."` (the `Box<dyn Error>` form) for the run itself.
    let config = match Config::parse() {
        Ok(config) => config,
        Err(error) => {
            eprintln!("cuda_live_bytes: {error}");
            std::process::exit(2);
        }
    };
    // Probe before `CudaEngine::open`, which reaches the driver: a host without a usable
    // device reports the condition instead of failing inside `cudarc` (#2401).
    if !gpu_available() {
        eprintln!(
            "cuda_live_bytes: no usable CUDA driver or device; probe with \
             `tenferro_gpu::cuda::gpu_available()` before measuring. Build with \
             `--features cuda` and run on a device host."
        );
        std::process::exit(1);
    }

    let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(config.device))?;
    let runtime = engine.runtime().clone();
    let device_info = runtime.device_info();
    let q = config.qubits;
    let k = config.block_qubits;
    let tensor_shape = vec![2usize; q];
    let tensor_bytes = (1u64 << q) * config.element_bytes();
    println!(
        "cuda_live_bytes: backend={} device={} ({}, {:.1} GiB) dtype={} qubits={q} \
         block_qubits={k} steps={} warmup={} top={}",
        config.backend,
        config.device,
        device_info.name(),
        device_info.total_memory_bytes() as f64 / (1u64 << 30) as f64,
        config.dtype_name,
        config.steps,
        config.warmup,
        config.top,
    );
    println!(
        "  A and D are 2^{q} elements each ({:.2} GiB each, {:.2} GiB together); the K-qubit block \
         is 2^{block_elements} elements",
        gib(tensor_bytes as usize),
        2.0 * gib(tensor_bytes as usize),
        block_elements = 2 * k,
    );
    if 2 * tensor_bytes > device_info.total_memory_bytes() {
        eprintln!(
            "  warning: A and D alone need {:.2} GiB, more than this device's {:.2} GiB; the \
             contraction is expected to fail with its out-of-memory error",
            2.0 * gib(tensor_bytes as usize),
            device_info.total_memory_bytes() as f64 / (1u64 << 30) as f64,
        );
    }

    // The two large operands are allocated and filled by the engine, so the host keeps only the
    // block: an `upload_tensor` of `2^Q` elements would need that much host memory as well.
    let zero = config.zero();
    let a = engine.fill_scalar(&tensor_shape, zero)?;
    let d = engine.fill_scalar(&tensor_shape, zero)?;
    let block = upload_tensor(&runtime, &block_tensor(config.dtype, k)?)?;

    let a_buffer = device_buffer(&a).ok_or("A did not land on the device")?;
    let block_buffer = device_buffer(&block).ok_or("the block did not land on the device")?;
    let d_buffer = device_buffer(&d).ok_or("D did not land on the device")?;

    // `A` carries modes 0..Q, the block contracts qubits 0..K and opens Q..Q+K, and `D` keeps
    // the untouched modes K..Q plus the block's new ones: the largest step of the scheme.
    let a_modes: Vec<i32> = (0..q as i32).collect();
    let b_modes: Vec<i32> = (0..k as i32).chain(q as i32..(q + k) as i32).collect();
    let d_modes: Vec<i32> = (k as i32..q as i32)
        .chain(q as i32..(q + k) as i32)
        .collect();
    let a_extents = vec![2i64; q];
    let b_extents = vec![2i64; 2 * k];
    let d_extents = vec![2i64; q];
    let a_strides = compact_strides(q);
    let b_strides = compact_strides(2 * k);
    let d_strides = compact_strides(q);

    let mut cutensor = Cutensor::new(&runtime)?;
    let mut live = LiveBytesTrace::new();
    let mut workspace = LiveBytesTrace::new();
    let mut seconds = Vec::with_capacity(config.steps);

    for step in 0..(config.warmup + config.steps) {
        let request = Contraction {
            dtype: config.dtype,
            a: Operand {
                buffer: a_buffer,
                modes: &a_modes,
                extents: &a_extents,
                strides: &a_strides,
            },
            b: Operand {
                buffer: block_buffer,
                modes: &b_modes,
                extents: &b_extents,
                strides: &b_strides,
            },
            c: None,
            d: Operand {
                buffer: d_buffer,
                modes: &d_modes,
                extents: &d_extents,
                strides: &d_strides,
            },
            alpha: (1.0, 0.0),
            beta: (0.0, 0.0),
            conj_a: false,
            conj_b: false,
        };
        runtime.synchronize()?;
        let started = Instant::now();
        cutensor.contract(&request)?;
        // Sample before the barrier: a staged copy the library freed while finishing the step
        // is still live here, so the trace does not lose it.
        let live_in_flight = runtime.stats()?.live_bytes;
        runtime.synchronize()?;
        let elapsed = started.elapsed().as_secs_f64();
        let live_settled = runtime.stats()?.live_bytes;
        // `record` keeps the highest mark per step, so both samples feed one reading.
        live.record(step as u64, live_in_flight);
        live.record(step as u64, live_settled);
        workspace.record(step as u64, cutensor.workspace_bytes() as usize);
        if step >= config.warmup {
            seconds.push(elapsed);
        }
    }

    println!("top {} steps by live bytes:", config.top);
    for (step, bytes) in live.top(config.top) {
        println!("  step {step:>4}  {bytes:>15} B  {:>7.2} GiB", gib(bytes));
    }
    println!("top {} steps by cuTENSOR workspace:", config.top);
    for (step, bytes) in workspace.top(config.top) {
        println!("  step {step:>4}  {bytes:>15} B  {:>7.2} GiB", gib(bytes));
    }

    let (peak_step, peak_bytes) = live.peak().unwrap_or((0, 0));
    let steady = median(&seconds);
    println!(
        "peak live bytes {peak_bytes} B ({:.2} GiB) at step {peak_step}; steady step {steady:.3} s \
         (median of {})",
        gib(peak_bytes),
        seconds.len(),
    );
    println!(
        "{{\"schema\":\"tenferro.cuda-live-bytes.v1\",\"backend\":\"{}\",\"device\":{},\
         \"device_name\":\"{}\",\"dtype\":\"{}\",\"qubits\":{q},\"block_qubits\":{k},\
         \"rank\":{q},\"steps\":{},\"warmup\":{},\"top\":{},\"workspace_bytes\":{},\
         \"peak_live_bytes\":{},\"peak_step\":{},\"steady_step_seconds\":{:.3},\
         \"step_seconds\":{:?}}}",
        config.backend,
        config.device,
        device_info.name(),
        config.dtype_name,
        config.steps,
        config.warmup,
        config.top,
        cutensor.workspace_bytes(),
        peak_bytes,
        peak_step,
        steady,
        seconds,
    );
    Ok(())
}
