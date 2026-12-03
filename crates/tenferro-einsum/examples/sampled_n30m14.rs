//! A/B driver for tensor4all/tenferro-rs#2862: the n30m14 sampled-einsum
//! circuit of `Fanerst/sampled-einsum@c482b79` (`data/n30m14`), complex64.
//!
//! Adapted from the benchmark repository's `benchmark_cpu_sampled_einsum`
//! runner: the plan is prepared untimed, one untimed `execute_with_stats` is
//! checked against the export's reference amplitudes (and doubles as the
//! warm-up), then `runs` executions are timed. Prints one JSON line.
//!
//! ```text
//! cargo run --release -p tenferro-einsum --example sampled_n30m14 -- \
//!     <fixture dir> <bitstrings> <threads> <runs>
//! ```

use std::hint::black_box;
use std::time::Instant;

use num_complex::{Complex32, Complex64};
use serde_json::Value;
use tenferro_einsum::{
    EinsumOptimize, EinsumOptions, EinsumSubscripts, SampleOptions, SampledEinsumPlan, Samples,
};
use tenferro_tensor::Tensor;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn peak_rss_gib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("VmHWM:"))
                .and_then(|r| r.split_whitespace().next()?.parse::<f64>().ok())
        })
        .map_or(f64::NAN, |kb| kb / (1u64 << 20) as f64)
}

/// SSA path (step `k` makes node `n_inputs + k`) to positions in the live list.
fn ssa_to_positions(path: &[[usize; 2]], n_inputs: usize) -> Vec<(usize, usize)> {
    let mut live: Vec<usize> = (0..n_inputs).collect();
    let mut out = Vec::with_capacity(path.len());
    for (step, &[a, b]) in path.iter().enumerate() {
        let left = live.iter().position(|&x| x == a).expect("live node");
        let right = live.iter().position(|&x| x == b).expect("live node");
        out.push((left, right));
        let (hi, lo) = if left > right {
            (left, right)
        } else {
            (right, left)
        };
        live.remove(hi);
        live.remove(lo);
        live.push(n_inputs + step);
    }
    out
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let fixture = args.get(1).ok_or("fixture dir")?;
    let n: usize = args.get(2).ok_or("bitstrings")?.parse()?;
    let threads: usize = args.get(3).map_or(Ok(16), |s| s.parse())?;
    let runs: usize = args.get(4).map_or(Ok(3), |s| s.parse())?;

    let export: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{fixture}/network.json"))?)?;
    let u32s = |v: &Value| -> Vec<u32> {
        v.as_array()
            .expect("array")
            .iter()
            .map(|x| x.as_u64().expect("u64") as u32)
            .collect()
    };
    let inputs: Vec<Vec<u32>> = export["inputs"]
        .as_array()
        .ok_or("inputs")?
        .iter()
        .map(u32s)
        .collect();
    let output = u32s(&export["output"]);
    let path: Vec<[usize; 2]> = export["path"]
        .as_array()
        .ok_or("path")?
        .iter()
        .map(|p| {
            [
                p[0].as_u64().expect("u64") as usize,
                p[1].as_u64().expect("u64") as usize,
            ]
        })
        .collect();
    let bitstrings: Vec<&str> = export["bitstrings"]
        .as_array()
        .ok_or("bitstrings")?
        .iter()
        .map(|b| b.as_str().expect("str"))
        .collect();
    let reference: Vec<Complex64> = export["reference"]
        .as_array()
        .ok_or("reference")?
        .iter()
        .map(|p| Complex64::new(p[0].as_f64().expect("f64"), p[1].as_f64().expect("f64")))
        .collect();

    let bytes = std::fs::read(format!("{fixture}/tensors.bin"))?;
    let mut offset = 0usize;
    let mut operands = Vec::with_capacity(inputs.len());
    for labels in &inputs {
        let len = 1usize << labels.len();
        let data: Vec<Complex32> = (0..len)
            .map(|k| {
                let at = offset + 16 * k;
                let f = |o: usize| f64::from_le_bytes(bytes[o..o + 8].try_into().expect("8"));
                Complex32::new(f(at) as f32, f(at + 8) as f32)
            })
            .collect();
        offset += 16 * len;
        operands.push(Tensor::from_vec_col_major(vec![2; labels.len()], data)?);
    }
    assert_eq!(offset, bytes.len(), "tensors.bin size");

    let n = n.min(bitstrings.len());
    let mut values = vec![0usize; n * output.len()];
    for (s, bits) in bitstrings.iter().take(n).enumerate() {
        for (j, c) in bits.chars().enumerate() {
            values[s + n * j] = usize::from(c == '1');
        }
    }
    let samples = Samples::new(output.clone(), n, values);
    let subscripts = EinsumSubscripts {
        inputs: inputs.clone(),
        output: output.clone(),
    };
    let options = SampleOptions::default().einsum(
        EinsumOptions::default()
            .optimize(EinsumOptimize::Path(ssa_to_positions(&path, inputs.len()))),
    );
    let mut engine =
        tenferro_cpu::CpuEngine::new(tenferro_cpu::Pool::builder().threads(threads).build()?);
    let refs: Vec<&Tensor> = operands.iter().collect();

    let t = Instant::now();
    let plan = SampledEinsumPlan::prepare(&refs, &subscripts, &samples, &options)?;
    let plan_seconds = t.elapsed().as_secs_f64();

    let t = Instant::now();
    let (checked, stats) = plan.execute_with_stats(&refs, &mut engine)?;
    let check_seconds = t.elapsed().as_secs_f64();
    let amps: Vec<Complex64> = checked
        .as_slice::<Complex32>()?
        .iter()
        .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
        .collect();
    let want = &reference[..n];
    let dot: Complex64 = amps.iter().zip(want).map(|(x, y)| y.conj() * x).sum();
    let na: f64 = amps.iter().map(|x| x.norm_sqr()).sum();
    let nb: f64 = want.iter().map(|x| x.norm_sqr()).sum();
    let fidelity = dot.norm_sqr() / (na * nb);
    // NaN (e.g. a zero norm) must fail too. The fidelity is scale-invariant:
    // a wrong global factor passes, which is fine for an A/B of one program.
    if !fidelity.is_finite() || fidelity <= 0.999_999 {
        return Err(format!("fidelity {fidelity}").into());
    }
    drop(checked);

    let mut seconds = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t = Instant::now();
        let y = plan.execute(&refs, &mut engine)?;
        seconds.push(t.elapsed().as_secs_f64());
        black_box(&y);
    }
    let mut sorted = seconds.clone();
    sorted.sort_by(f64::total_cmp);
    println!(
        "{{\"bitstrings\":{n},\"threads\":{threads},\"plan_s\":{plan_seconds:.3},\"check_s\":{check_seconds:.3},\"seconds\":{seconds:?},\"median_s\":{:.3},\"fidelity\":{fidelity:.12},\"gathered_rows\":{},\"chunks\":{},\"exec_peak_elements\":{},\"planned_peak_elements\":{},\"peak_rss_gib\":{:.2}}}",
        sorted[sorted.len() / 2],
        stats.gathered_rows,
        stats.chunks,
        stats.peak_elements,
        plan.report().peak_elements,
        peak_rss_gib()
    );
    Ok(())
}
