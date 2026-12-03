//! Wall-time driver for the sampled-einsum pairs step on the 30-qubit circuit
//! fixture (`Fanerst/sampled-einsum@c482b79`, `data/n30m14`), for #2862.
//!
//! Usage: cargo run --release -p tenferro-einsum --example bench_sampled_rows_grouped --
//!            DIR N_SAMPLES THREADS REPEATS [c64|c128]
//!
//! Prints one line per run (execute only, plan prepared once), the median of
//! the runs, the executor's chunk and gathered-row counts, and the largest
//! deviation from the fixture's reference amplitudes.

use std::time::Instant;

use num_complex::{Complex32, Complex64};
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_einsum::{
    EinsumOptimize, EinsumOptions, EinsumSubscripts, SampleOptions, SampledEinsumPlan, Samples,
};
use tenferro_tensor::Tensor;

/// The subset of JSON the fixture uses.
enum J {
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

struct P<'a>(&'a [u8], usize);

impl P<'_> {
    fn ws(&mut self) {
        while self.0[self.1].is_ascii_whitespace() {
            self.1 += 1;
        }
    }
    fn value(&mut self) -> J {
        self.ws();
        match self.0[self.1] {
            b'[' => {
                self.1 += 1;
                let mut v = Vec::new();
                loop {
                    self.ws();
                    if self.0[self.1] == b']' {
                        self.1 += 1;
                        return J::Arr(v);
                    }
                    v.push(self.value());
                    self.ws();
                    if self.0[self.1] == b',' {
                        self.1 += 1;
                    }
                }
            }
            b'{' => {
                self.1 += 1;
                let mut v = Vec::new();
                loop {
                    self.ws();
                    if self.0[self.1] == b'}' {
                        self.1 += 1;
                        return J::Obj(v);
                    }
                    let J::Str(k) = self.value() else { panic!("key") };
                    self.ws();
                    self.1 += 1; // ':'
                    v.push((k, self.value()));
                    self.ws();
                    if self.0[self.1] == b',' {
                        self.1 += 1;
                    }
                }
            }
            b'"' => {
                self.1 += 1;
                let s = self.1;
                while self.0[self.1] != b'"' {
                    self.1 += 1;
                }
                self.1 += 1;
                J::Str(String::from_utf8_lossy(&self.0[s..self.1 - 1]).into())
            }
            _ => {
                let s = self.1;
                while !matches!(self.0[self.1], b',' | b']' | b'}') && !self.0[self.1].is_ascii_whitespace()
                {
                    self.1 += 1;
                }
                J::Num(
                    std::str::from_utf8(&self.0[s..self.1])
                        .unwrap()
                        .parse()
                        .unwrap_or(f64::NAN),
                )
            }
        }
    }
}

fn get<'a>(o: &'a J, key: &str) -> &'a J {
    let J::Obj(v) = o else { panic!("object") };
    &v.iter().find(|(k, _)| k == key).expect("key").1
}

fn list(j: &J) -> &[J] {
    let J::Arr(v) = j else { panic!("array") };
    v
}

fn num(j: &J) -> f64 {
    let J::Num(x) = j else { panic!("number") };
    *x
}

fn labels(j: &J) -> Vec<u32> {
    list(j).iter().map(|x| num(x) as u32).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).map_or("data/n30m14", String::as_str);
    let n: usize = args.get(2).map_or(Ok(10), |s| s.parse())?;
    let threads: usize = args.get(3).map_or(Ok(1), |s| s.parse())?;
    let repeats: usize = args.get(4).map_or(Ok(3), |s| s.parse())?;
    let single = args.get(5).map_or("c64", String::as_str) == "c64";

    let text = std::fs::read(format!("{dir}/network.json"))?;
    let doc = P(&text, 0).value();
    let inputs: Vec<Vec<u32>> = list(get(&doc, "inputs")).iter().map(labels).collect();
    let output = labels(get(&doc, "output"));
    let path: Vec<(usize, usize)> = list(get(&doc, "path"))
        .iter()
        .map(|p| (num(&list(p)[0]) as usize, num(&list(p)[1]) as usize))
        .collect();
    // The fixture's path is SSA (node `n_inputs + k` is step k's result);
    // `EinsumOptimize::Path` names positions among the live operands, the
    // result of a step being appended after both operands are removed.
    let path: Vec<(usize, usize)> = {
        let mut live: Vec<usize> = (0..inputs.len()).collect();
        path.iter()
            .enumerate()
            .map(|(k, &(a, b))| {
                let pos = |live: &[usize], id: usize| {
                    live.iter().position(|&x| x == id).expect("live node")
                };
                let (pa, pb) = (pos(&live, a), pos(&live, b));
                live.retain(|&x| x != a && x != b);
                live.push(inputs.len() + k);
                (pa, pb)
            })
            .collect()
    };
    let bits: Vec<&str> = list(get(&doc, "bitstrings"))
        .iter()
        .take(n)
        .map(|b| match b {
            J::Str(s) => s.as_str(),
            _ => panic!("bitstring"),
        })
        .collect();
    let reference: Vec<Complex64> = list(get(&doc, "reference"))
        .iter()
        .take(n)
        .map(|p| Complex64::new(num(&list(p)[0]), num(&list(p)[1])))
        .collect();

    let bytes = std::fs::read(format!("{dir}/tensors.bin"))?;
    let mut offset = 0;
    let mut operands = Vec::new();
    for ls in &inputs {
        let len = 1usize << ls.len();
        let data: Vec<Complex64> = (0..len)
            .map(|k| {
                let at = offset + 16 * k;
                let re = f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
                let im = f64::from_le_bytes(bytes[at + 8..at + 16].try_into().unwrap());
                Complex64::new(re, im)
            })
            .collect();
        offset += 16 * len;
        let shape = vec![2; ls.len()];
        operands.push(if single {
            let d: Vec<Complex32> = data
                .iter()
                .map(|z| Complex32::new(z.re as f32, z.im as f32))
                .collect();
            Tensor::from_vec_col_major(shape, d)?
        } else {
            Tensor::from_vec_col_major(shape, data)?
        });
    }
    assert_eq!(offset, bytes.len());

    let mut values = vec![0usize; n * output.len()];
    for (s, b) in bits.iter().enumerate() {
        for (j, c) in b.chars().enumerate() {
            values[s + n * j] = usize::from(c == '1');
        }
    }
    let samples = Samples::new(output.clone(), n, values);
    let refs: Vec<&Tensor> = operands.iter().collect();
    let input_refs: Vec<&[u32]> = inputs.iter().map(Vec::as_slice).collect();
    let spec = EinsumSubscripts::new(&input_refs, &output);
    let options = SampleOptions::default()
        .einsum(EinsumOptions::default().optimize(EinsumOptimize::Path(path)));

    let t0 = Instant::now();
    let plan = SampledEinsumPlan::prepare(&refs[..], &spec, &samples, &options)?;
    let eb = if single { 8.0 } else { 16.0 } / (1u64 << 30) as f64;
    println!(
        "plan {:.3} s; planned peak {:.2} GiB; {} steps",
        t0.elapsed().as_secs_f64(),
        plan.report().peak_elements as f64 * eb,
        plan.report().steps.len()
    );
    if let Some(limit) = args.get(6).and_then(|s| s.parse::<f64>().ok()) {
        if plan.report().peak_elements as f64 * eb > limit {
            println!("planned peak above the {limit} GiB limit: not run");
            return Ok(());
        }
    }
    let mut engine = if threads > 1 {
        CpuEngine::new(Pool::builder().threads(threads).build()?)
    } else {
        CpuEngine::serial()
    };
    let mut times = Vec::new();
    for k in 1..=repeats {
        let t0 = Instant::now();
        let (y, stats) = plan.execute_with_stats(&refs[..], &mut engine)?;
        let secs = t0.elapsed().as_secs_f64();
        times.push(secs);
        let amps: Vec<Complex64> = if single {
            y.as_slice::<Complex32>()?
                .iter()
                .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
                .collect()
        } else {
            y.as_slice::<Complex64>()?.to_vec()
        };
        let max_ref = reference.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let diff = amps
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        println!(
            "run {k}: {secs:.3} s  chunks {} gathered_rows {} peak_elems {}  max|diff|/max|ref| {:.2e}",
            stats.chunks,
            stats.gathered_rows,
            stats.peak_elements,
            diff / max_ref
        );
    }
    times.sort_by(f64::total_cmp);
    println!(
        "samples {n} threads {threads} median {:.3} s min {:.3} s",
        times[times.len() / 2],
        times[0]
    );
    Ok(())
}
