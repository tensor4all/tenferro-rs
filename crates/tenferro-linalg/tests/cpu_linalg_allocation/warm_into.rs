//! Warm allocation accounting of `solve`, `triangular_solve`, `cholesky`, `eigh` and `svd` with
//! solver scratch and result storage told apart (#3367).
//!
//! A warm pool serves an output-sized temporary without touching the allocator, so allocation
//! counts alone cannot tell a direct write from "compute, then copy in". Each case therefore also
//! reports the *footprint*: the bytes the pool of a fresh engine retains after one call. Every
//! pooled block of a call is live at the same time and is retained at its requested size, so
//!
//! - a direct `_into` call retains its scratch and nothing else;
//! - the allocating control retains the same scratch plus its results once they are dropped;
//! - a fallback retains, on top, each input it gathered and each result it staged.
//!
//! Scratch belongs to the engine's `BufferPool`: it is leased for one provider call, returned when
//! that call ends (also when it fails), and matched by size only. No operand address, destination
//! address, shape or dtype identifies it, so a caller may change any of them. The verified scope
//! and the limitations are tabulated in `src/cpu/linalg/faer_linalg/direct.rs`.

use num_complex::{Complex32, Complex64};
use tenferro_cpu::{CpuEngine, UninitOutput};
use tenferro_linalg::{
    CholeskyOptions, Eigh, EighGauge, EighOptions, LinalgOps, MatOp, Svd, SvdGauge, SvdOptions,
    TriangularSolveOptions, Uplo,
};
use tenferro_runtime::CoreOps;
use tenferro_tensor::{
    Dest, Engine, Tensor, TensorScalar, TensorViewMut, TensorWrite, TypedTensor, TypedTensorViewMut,
};

use super::{measure, serial_test, AllocationReport};

const PATHS: [Path; 5] = [
    Path::Solve,
    Path::TriangularSolve,
    Path::Cholesky,
    Path::Eigh,
    Path::Svd,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    Solve,
    TriangularSolve,
    Cholesky,
    Eigh,
    Svd,
}

/// The scalar of a case, built from and read back as `Complex64`.
trait Scalar: TensorScalar + Copy {
    /// The scalar of its singular values and Hermitian eigenvalues.
    type Spectrum: Scalar;
    const NAME: &'static str;
    const EPS: f64;
    fn from_c64(z: Complex64) -> Self;
    fn to_c64(self) -> Complex64;
}

macro_rules! impl_scalar {
    ($t:ty, $real:ty, $name:literal, $eps:expr, |$z:ident| $from:expr, |$x:ident| $to:expr) => {
        impl Scalar for $t {
            type Spectrum = $real;
            const NAME: &'static str = $name;
            const EPS: f64 = $eps;
            fn from_c64($z: Complex64) -> Self {
                $from
            }
            fn to_c64(self) -> Complex64 {
                let $x = self;
                $to
            }
        }
    };
}
impl_scalar!(f32, f32, "f32", f32::EPSILON as f64, |z| z.re as f32, |x| {
    Complex64::new(x as f64, 0.0)
});
impl_scalar!(f64, f64, "f64", f64::EPSILON, |z| z.re, |x| {
    Complex64::new(x, 0.0)
});
impl_scalar!(
    Complex32,
    f32,
    "c32",
    f32::EPSILON as f64,
    |z| Complex32::new(z.re as f32, z.im as f32),
    |x| Complex64::new(x.re as f64, x.im as f64)
);
impl_scalar!(Complex64, f64, "c64", f64::EPSILON, |z| z, |x| x);

fn tensor<T: Scalar>(shape: &[usize], at: impl Fn(usize) -> Complex64) -> Tensor {
    let data = (0..shape.iter().product())
        .map(|index| T::from_c64(at(index)))
        .collect();
    Tensor::from_typed::<T>(TypedTensor::from_vec_col_major(shape.to_vec(), data).unwrap())
}

fn values<T: Scalar>(t: &Tensor) -> Vec<Complex64> {
    t.as_slice::<T>()
        .unwrap()
        .iter()
        .map(|x| x.to_c64())
        .collect()
}

/// Widening to `Complex64` is exact, so equal bits here are equal bits in `T`.
fn bits<T: Scalar>(t: &Tensor) -> Vec<(u64, u64)> {
    values::<T>(t)
        .iter()
        .map(|z| (z.re.to_bits(), z.im.to_bits()))
        .collect()
}

fn bytes<T>(shape: &[usize]) -> usize {
    shape.iter().product::<usize>() * std::mem::size_of::<T>()
}

/// One case: operands of order `n` for `path`, optionally repeated along a batch axis.
struct Case {
    path: Path,
    a: Tensor,
    b: Option<Tensor>,
}

impl Case {
    /// A diagonally dominant Hermitian matrix serves the four square families (its lower triangle
    /// is a well-conditioned triangular operand); `svd` takes a tall general matrix.
    fn new<T: Scalar>(path: Path, n: usize) -> Self {
        Self::batched::<T>(path, n, &[])
    }

    /// The same matrices repeated along `batch`.
    fn batched<T: Scalar>(path: Path, n: usize, batch: &[usize]) -> Self {
        let a = match path {
            Path::Svd => {
                let m = n + n / 2;
                tensor::<T>(&[&[m, n], batch].concat(), |index| {
                    let index = index % (m * n);
                    let (row, col) = ((index % m) as f64, (index / m) as f64);
                    let diagonal = if row == col { n as f64 } else { 0.0 };
                    Complex64::new(
                        diagonal + 1.0 / (1.0 + row + 2.0 * col),
                        0.25 / (2.0 + 2.0 * row + col),
                    )
                })
            }
            _ => tensor::<T>(&[&[n, n], batch].concat(), |index| {
                let index = index % (n * n);
                let (row, col) = (index % n, index / n);
                let distance = row.abs_diff(col) as f64;
                match row.cmp(&col) {
                    std::cmp::Ordering::Equal => {
                        Complex64::new(n as f64 + 1.0 + row as f64 * 0.5, 0.0)
                    }
                    std::cmp::Ordering::Less => Complex64::new(0.5, 0.25) / (1.0 + distance),
                    std::cmp::Ordering::Greater => Complex64::new(0.5, -0.25) / (1.0 + distance),
                }
            }),
        };
        let b = matches!(path, Path::Solve | Path::TriangularSolve).then(|| {
            tensor::<T>(&[&[n, n.div_ceil(2)], batch].concat(), |index| {
                Complex64::new(1.0 + (index % 7) as f64, (index % 5) as f64 - 2.0)
            })
        });
        Self { path, a, b }
    }

    fn b(&self) -> &Tensor {
        self.b.as_ref().unwrap()
    }

    /// The result shapes, in the order of the public struct, and whether each is a spectrum.
    fn outputs(&self) -> Vec<(Vec<usize>, bool)> {
        let shape = self.a.shape();
        let (m, n, batch) = (shape[0], shape[1], &shape[2..]);
        let matrix = |rows: usize| ([&[rows, n], batch].concat(), false);
        let spectrum = ([&[n], batch].concat(), true);
        match self.path {
            Path::Solve | Path::TriangularSolve => vec![(self.b().shape().to_vec(), false)],
            Path::Cholesky => vec![matrix(n)],
            Path::Eigh => vec![spectrum, matrix(n)],
            Path::Svd => vec![matrix(m), spectrum, matrix(n)],
        }
    }

    /// NaN-filled destinations: a surviving NaN is an unwritten element.
    fn destinations<T: Scalar>(&self) -> Vec<Tensor> {
        let nan = |_| Complex64::new(f64::NAN, f64::NAN);
        self.outputs()
            .iter()
            .map(|(shape, spectrum)| match spectrum {
                true => tensor::<T::Spectrum>(shape, nan),
                false => tensor::<T>(shape, nan),
            })
            .collect()
    }

    fn run_into(&self, e: &mut dyn Engine, out: &mut [Tensor]) -> tenferro_tensor::Result<()> {
        self.write_into(e, out.iter_mut().map(TensorWrite::from))
    }

    /// The `_into` entry on any destination layout. The iterator keeps the harness off the heap.
    fn write_into<'d>(
        &self,
        e: &mut dyn Engine,
        mut out: impl Iterator<Item = TensorWrite<'d>>,
    ) -> tenferro_tensor::Result<()> {
        let mut next = || Dest::overwrite(out.next().unwrap());
        match self.path {
            Path::Solve => self.a.solve_into(self.b(), e, next()),
            Path::TriangularSolve => {
                self.a
                    .triangular_solve_into(self.b(), &Default::default(), e, next())
            }
            Path::Cholesky => self.a.cholesky_into(&Default::default(), e, next()),
            Path::Eigh => {
                let (values, vectors) = (next(), next());
                self.a
                    .eigh_into(&Default::default(), e, Eigh { values, vectors })
            }
            Path::Svd => {
                let (u, s, vh) = (next(), next(), next());
                self.a.svd_into(&Default::default(), e, Svd { u, s, vh })
            }
        }
    }

    /// Bytes of the results a pool retains: a fresh one-element block is not (#2759).
    fn retained_output_bytes<T: Scalar>(&self) -> usize {
        self.outputs()
            .iter()
            .filter(|(shape, _)| shape.iter().product::<usize>() > 1)
            .map(|(shape, spectrum)| match spectrum {
                true => bytes::<T::Spectrum>(shape),
                false => bytes::<T>(shape),
            })
            .sum()
    }

    /// The footprint of a direct call and of the allocating control.
    fn footprints<T: Scalar>(&self) -> (usize, usize) {
        let direct = footprint(|e| {
            self.run_into(e, &mut self.destinations::<T>()).unwrap();
        });
        (direct, footprint(|e| self.run_control(e)))
    }

    /// The allocating control, with its results left in their natural struct so that the
    /// measurement does not count a `Vec` of this harness.
    fn run_control(&self, e: &mut dyn Engine) {
        match self.path {
            Path::Solve => drop(self.a.solve(self.b(), e).unwrap()),
            Path::TriangularSolve => drop(self.a.triangular_solve(self.b(), e).unwrap()),
            Path::Cholesky => drop(self.a.cholesky(e).unwrap()),
            Path::Eigh => drop(self.a.eigh(e).unwrap()),
            Path::Svd => drop(self.a.svd(e).unwrap()),
        }
    }

    fn control_results(&self, e: &mut dyn Engine) -> Vec<Tensor> {
        match self.path {
            Path::Solve => vec![self.a.solve(self.b(), e).unwrap()],
            Path::TriangularSolve => vec![self.a.triangular_solve(self.b(), e).unwrap()],
            Path::Cholesky => vec![self.a.cholesky(e).unwrap()],
            Path::Eigh => {
                let r = self.a.eigh(e).unwrap();
                vec![r.values, r.vectors]
            }
            Path::Svd => {
                let r = self.a.svd(e).unwrap();
                vec![r.u, r.s, r.vh]
            }
        }
    }

    fn output_bits<T: Scalar>(&self, out: &[Tensor]) -> Vec<Vec<(u64, u64)>> {
        out.iter()
            .enumerate()
            .map(|(index, t)| match (self.path, index) {
                (Path::Eigh, 0) | (Path::Svd, 1) => bits::<T::Spectrum>(t),
                _ => bits::<T>(t),
            })
            .collect()
    }

    /// Relative max-norm residual of the defining equation of `path`.
    fn residual<T: Scalar>(&self, out: &[Tensor], e: &mut dyn Engine) -> f64 {
        // The factors multiplied below, both in `T`, and the matrix their product must equal.
        let (left, right, target) = match (self.path, out) {
            (Path::Solve, [x]) => (copy::<T>(&self.a), copy::<T>(x), copy::<T>(self.b())),
            (Path::TriangularSolve, [x]) => (
                lower_triangle::<T>(&self.a),
                copy::<T>(x),
                copy::<T>(self.b()),
            ),
            (Path::Cholesky, [l]) => (copy::<T>(l), adjoint::<T>(l), copy::<T>(&self.a)),
            (Path::Eigh, [w, v]) => (
                scale_columns::<T>(v, &values::<T::Spectrum>(w)),
                adjoint::<T>(v),
                copy::<T>(&self.a),
            ),
            (Path::Svd, [u, s, vh]) => (
                scale_columns::<T>(u, &values::<T::Spectrum>(s)),
                copy::<T>(vh),
                copy::<T>(&self.a),
            ),
            _ => unreachable!(),
        };
        let product = values::<T>(&left.matmul(&right, e).unwrap());
        let target = values::<T>(&target);
        let scale = target.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let mut worst = 0.0_f64;
        for (p, t) in product.iter().zip(&target) {
            let error = (p - t).norm();
            assert!(!error.is_nan(), "{:?} left a NaN in its result", self.path);
            worst = worst.max(error);
        }
        worst / scale
    }
}

fn copy<T: Scalar>(t: &Tensor) -> Tensor {
    let data = values::<T>(t);
    tensor::<T>(t.shape(), |index| data[index])
}

fn adjoint<T: Scalar>(t: &Tensor) -> Tensor {
    let (m, n) = (t.shape()[0], t.shape()[1]);
    let data = values::<T>(t);
    tensor::<T>(&[n, m], |index| data[index / n + (index % n) * m].conj())
}

fn lower_triangle<T: Scalar>(t: &Tensor) -> Tensor {
    let n = t.shape()[0];
    let data = values::<T>(t);
    tensor::<T>(&[n, n], |index| {
        if index % n >= index / n {
            data[index]
        } else {
            Complex64::new(0.0, 0.0)
        }
    })
}

fn scale_columns<T: Scalar>(t: &Tensor, scale: &[Complex64]) -> Tensor {
    let m = t.shape()[0];
    let data = values::<T>(t);
    tensor::<T>(t.shape(), |index| data[index] * scale[index / m])
}

/// Bytes the pool of a fresh engine retains after one `call`.
fn footprint(call: impl FnOnce(&mut CpuEngine)) -> usize {
    let mut engine = CpuEngine::serial();
    // The documented default, even when the environment overrides it.
    engine.set_buffer_pool_limit_bytes(100 * 1024 * 1024);
    call(&mut engine);
    engine.buffer_pool_stats().capacity_bytes
}

fn check_direct<T: Scalar>(path: Path, n: usize) {
    let case = Case::new::<T>(path, n);
    let name = format!("{path:?}/{}/{n}", T::NAME);
    let mut engine = CpuEngine::serial();

    let expected = case.output_bits::<T>(&case.control_results(&mut engine));
    let mut control = AllocationReport::default();
    for _ in 0..3 {
        control = measure(|| case.run_control(&mut engine));
    }

    // Two independent destination sets, alternated: the scratch is not tied to an address.
    let mut engine = CpuEngine::serial();
    let mut sets = [case.destinations::<T>(), case.destinations::<T>()];
    let cold = measure(|| case.run_into(&mut engine, &mut sets[0]).unwrap());
    let retained = engine.buffer_pool_stats();
    for round in 0..6 {
        let set = &mut sets[1 - round % 2];
        let warm = measure(|| case.run_into(&mut engine, set).unwrap());
        assert_eq!(
            (warm.allocations, warm.allocated_bytes),
            (0, 0),
            "{name}: round {round} of the direct path allocated after one warm-up call"
        );
        assert_eq!(
            engine.buffer_pool_stats(),
            retained,
            "{name}: round {round} changed the retained scratch"
        );
    }
    for set in &sets {
        assert_eq!(case.output_bits::<T>(set), expected, "{name}");
    }

    let output = case.retained_output_bytes::<T>();
    let (scratch, allocating) = case.footprints::<T>();
    let residual = case.residual::<T>(&sets[0], &mut engine);
    println!(
        "{name}: into cold {}/{} B, warm 0/0 B; allocating warm {}/{} B; scratch {scratch} B, \
         allocating footprint {allocating} B, output {output} B; residual {residual:.1e}",
        cold.allocations, cold.allocated_bytes, control.allocations, control.allocated_bytes,
    );
    // The control retains space for its staged results. This comparison checks for extra
    // retained storage, not copies within provider scratch or storage shared by both routes.
    assert_eq!(
        allocating,
        scratch + output,
        "{name}: the direct path holds more than the provider scratch"
    );
    let tolerance = 64.0 * n as f64 * T::EPS;
    assert!(
        residual <= tolerance,
        "{name}: residual {residual:e} exceeds {tolerance:e}"
    );
}

#[test]
fn direct_into_paths_hold_only_provider_scratch() {
    let _serial = serial_test();
    for path in PATHS {
        for n in [1, 2, 16, 48] {
            check_direct::<f32>(path, n);
            check_direct::<f64>(path, n);
            check_direct::<Complex32>(path, n);
            check_direct::<Complex64>(path, n);
        }
    }
}

/// Fill the pool's largest idle block with NaN, so scratch that is read before it is written
/// shows up in the result. Leased as `f32`, whose alignment every block satisfies, so the helper
/// itself never adds a block.
fn poison_scratch(engine: &mut CpuEngine) {
    let retained = engine.buffer_pool_stats();
    assert!(retained.buffers <= 1, "one leased region at a time");
    engine
        .with_linalg_pool(|_, pool| {
            let len = retained.capacity_bytes / size_of::<f32>();
            for slot in UninitOutput::<f32>::new(pool, [len])?.as_uninit_slice_mut() {
                slot.write(f32::NAN);
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(engine.buffer_pool_stats(), retained);
}

/// One warm region serves every later call that needs no more bytes, whatever its precision or
/// shape, and its stale contents never reach a result.
#[test]
fn warm_scratch_is_reused_across_precision_and_shape() {
    let _serial = serial_test();

    fn reuse<T: Scalar>(engine: &mut CpuEngine, path: Path, n: usize) {
        let case = Case::new::<T>(path, n);
        let expected = case.output_bits::<T>(&case.control_results(&mut CpuEngine::serial()));
        let mut out = case.destinations::<T>();
        poison_scratch(engine);
        let retained = engine.buffer_pool_stats();
        let report = measure(|| case.run_into(engine, &mut out).unwrap());
        assert_eq!(
            report.allocations,
            0,
            "{path:?}/{}/{n} recreated its scratch ({} bytes) although a larger region was idle",
            T::NAME,
            report.allocated_bytes
        );
        assert_eq!(engine.buffer_pool_stats(), retained);
        assert_eq!(
            case.output_bits::<T>(&out),
            expected,
            "{path:?}/{}/{n} differs from a fresh engine",
            T::NAME
        );
    }

    for path in PATHS {
        // Warmed in the narrowest scalar, so every other one asks for a stricter alignment.
        let mut engine = CpuEngine::serial();
        let warm = Case::new::<f32>(path, 48);
        warm.run_into(&mut engine, &mut warm.destinations::<f32>())
            .unwrap();
        for _ in 0..2 {
            reuse::<f64>(&mut engine, path, 8);
            reuse::<Complex64>(&mut engine, path, 5);
            reuse::<f32>(&mut engine, path, 48);
            reuse::<Complex32>(&mut engine, path, 16);
            reuse::<f64>(&mut engine, path, 1);
        }
    }
}

/// A failed call returns its scratch, and the next call neither allocates nor sees its leftovers.
#[test]
fn a_failed_factorization_returns_its_scratch() {
    let _serial = serial_test();
    let n = 16;
    let singular = |batch: &[usize]| {
        let items: usize = batch.iter().product();
        // The last item of the batch is the zero matrix; the others are the identity.
        tensor::<f64>(&[&[n, n], batch].concat(), |index| {
            let (item, index) = (index / (n * n), index % (n * n));
            let one = item + 1 < items && index % n == index / n;
            Complex64::new(f64::from(u8::from(one)), 0.0)
        })
    };

    for path in [Path::Solve, Path::Cholesky] {
        let good = Case::new::<f64>(path, n);
        let expected = good.output_bits::<f64>(&good.control_results(&mut CpuEngine::serial()));
        let mut bad = Case::new::<f64>(path, n);
        bad.a = singular(&[]);

        let mut engine = CpuEngine::serial();
        let mut out = good.destinations::<f64>();
        good.run_into(&mut engine, &mut out).unwrap();
        let retained = engine.buffer_pool_stats();

        let mut untouched = good.destinations::<f64>();
        let before = good.output_bits::<f64>(&untouched);
        assert!(bad.run_into(&mut engine, &mut untouched).is_err());
        assert_eq!(
            engine.buffer_pool_stats(),
            retained,
            "{path:?} kept scratch"
        );
        if path == Path::Solve {
            assert_eq!(good.output_bits::<f64>(&untouched), before);
        }

        let mut out = good.destinations::<f64>();
        let report = measure(|| good.run_into(&mut engine, &mut out).unwrap());
        assert_eq!(report.allocations, 0, "{path:?} after a failure");
        assert_eq!(good.output_bits::<f64>(&out), expected, "{path:?}");
    }

    // The guarantee the batched solve stages its solution for: no item is written.
    let mut batched = Case::batched::<f64>(Path::Solve, n, &[3]);
    batched.a = singular(&[3]);
    let mut out = batched.destinations::<f64>();
    let before = batched.output_bits::<f64>(&out);
    assert!(batched
        .run_into(&mut CpuEngine::serial(), &mut out)
        .is_err());
    assert_eq!(batched.output_bits::<f64>(&out), before);
}

/// Batched calls: direct where the provider writes a batch in place, staged for `solve`.
#[test]
fn batched_into_paths_hold_only_scratch_except_solve() {
    let _serial = serial_test();

    fn check<T: Scalar>(path: Path, n: usize) {
        let case = Case::batched::<T>(path, n, &[3]);
        let mut engine = CpuEngine::serial();
        let expected = case.output_bits::<T>(&case.control_results(&mut engine));
        let mut sets = [case.destinations::<T>(), case.destinations::<T>()];
        let warm = alternating_warm(&mut engine, &mut |e, i| {
            case.run_into(e, &mut sets[i]).unwrap();
        });
        for out in &sets {
            assert_eq!(case.output_bits::<T>(out), expected);
        }

        let output = case.retained_output_bytes::<T>();
        let (into, allocating) = case.footprints::<T>();
        println!(
            "{path:?}/{}/{n}x3 batch: into warm {}/{} B, footprint {into} B; allocating footprint \
             {allocating} B, output {output} B",
            T::NAME,
            warm.iter().map(|r| r.allocations).max().unwrap(),
            warm.iter().map(|r| r.allocated_bytes).max().unwrap()
        );
        if path == Path::Solve {
            // Output-sized, and served by the pool: what remains is shape metadata.
            assert_eq!(into, allocating);
            assert!(warm.iter().all(|r| r.allocated_bytes < output));
        } else {
            assert!(warm.iter().all(|r| r.allocations == 0));
            assert_eq!(allocating, into + output);
        }
    }

    for path in PATHS {
        for n in [16, 48] {
            check::<f64>(path, n);
            check::<Complex64>(path, n);
        }
    }
}

/// Column-major destination storage with one padding element after every column.
struct Padded {
    shape: Vec<usize>,
    spectrum: bool,
    reals: Vec<f64>,
    complexes: Vec<Complex64>,
}

impl Padded {
    fn all(case: &Case) -> Vec<Self> {
        case.outputs()
            .into_iter()
            .map(|(shape, spectrum)| {
                let len = (shape[0] + 1) * shape.get(1).copied().unwrap_or(1);
                Self {
                    reals: vec![f64::NAN; if spectrum { len } else { 0 }],
                    complexes: vec![Complex64::new(f64::NAN, 0.0); if spectrum { 0 } else { len }],
                    shape,
                    spectrum,
                }
            })
            .collect()
    }

    fn write(&mut self) -> TensorWrite<'_> {
        let strides = [1, self.shape[0] as isize + 1];
        let strides = &strides[..self.shape.len()];
        let shape = &self.shape[..];
        TensorWrite::from_view(if self.spectrum {
            TensorViewMut::F64(
                TypedTensorViewMut::from_slice(shape, strides, 0, &mut self.reals).unwrap(),
            )
        } else {
            TensorViewMut::C64(
                TypedTensorViewMut::from_slice(shape, strides, 0, &mut self.complexes).unwrap(),
            )
        })
    }
}

/// Warm set 0 once, then measure writes alternating between independent live destinations.
fn alternating_warm(
    engine: &mut CpuEngine,
    call: &mut dyn FnMut(&mut CpuEngine, usize),
) -> [AllocationReport; 6] {
    call(engine, 0);
    let retained = engine.buffer_pool_stats();
    std::array::from_fn(|round| {
        let report = measure(|| call(engine, 1 - round % 2));
        assert_eq!(engine.buffer_pool_stats(), retained);
        report
    })
}

/// Footprint of `call`, and its warm reports on an engine of its own.
fn staged_and_warm(call: &mut dyn FnMut(&mut CpuEngine, usize)) -> (usize, [AllocationReport; 6]) {
    let staged = footprint(|e| call(e, 0));
    (staged, alternating_warm(&mut CpuEngine::serial(), call))
}

/// The options and layouts without a provider write stage their results in the pool. They are the
/// negative controls of the footprint: a direct path that fell back would look like this.
#[test]
fn fallback_into_paths_stage_their_results_in_the_pool() {
    let _serial = serial_test();
    let n = 16;

    let check = |name: &str, path: Path, call: &mut dyn FnMut(&Case, &mut CpuEngine, usize)| {
        let case = Case::new::<Complex64>(path, n);
        let output = case.retained_output_bytes::<Complex64>();
        let (scratch, _) = case.footprints::<Complex64>();
        let (staged, warm) = staged_and_warm(&mut |e, i| call(&case, e, i));
        println!(
            "{name}: warm {}/{} B, footprint {staged} B, direct scratch {scratch} B, output \
             {output} B",
            warm.iter().map(|r| r.allocations).max().unwrap(),
            warm.iter().map(|r| r.allocated_bytes).max().unwrap()
        );
        assert!(
            staged >= scratch + output,
            "{name} no longer stages its result: update the table in `direct.rs`"
        );
        assert!(
            warm.iter().all(|r| r.allocated_bytes < output),
            "{name}: the warm pool must serve the staged result"
        );
    };
    let outputs = |path| {
        let case = Case::new::<Complex64>(path, n);
        [
            case.destinations::<Complex64>(),
            case.destinations::<Complex64>(),
        ]
    };

    let mut l = outputs(Path::Cholesky);
    check("cholesky upper", Path::Cholesky, &mut |case, e, i| {
        let options = CholeskyOptions::default().uplo(Uplo::Upper);
        case.a
            .cholesky_into(&options, e, Dest::overwrite(&mut l[i][0]))
            .unwrap();
    });
    let mut x = outputs(Path::TriangularSolve);
    check(
        "triangular_solve adjoint",
        Path::TriangularSolve,
        &mut |case, e, i| {
            let options = TriangularSolveOptions::default().op(MatOp::Adjoint);
            case.a
                .triangular_solve_into(case.b(), &options, e, Dest::overwrite(&mut x[i][0]))
                .unwrap();
        },
    );
    for (name, options) in [
        (
            "eigh canonical gauge",
            EighOptions::default().gauge(EighGauge::CanonicalPivot),
        ),
        (
            "eigh upper triangle",
            EighOptions::default().uplo(Uplo::Upper),
        ),
    ] {
        let mut out = outputs(Path::Eigh);
        check(name, Path::Eigh, &mut |case, e, i| {
            let [values, vectors] = &mut out[i][..] else {
                unreachable!()
            };
            let dest = Eigh {
                values: Dest::overwrite(values),
                vectors: Dest::overwrite(vectors),
            };
            case.a.eigh_into(&options, e, dest).unwrap();
        });
    }
    let mut out = outputs(Path::Svd);
    check("svd canonical gauge", Path::Svd, &mut |case, e, i| {
        let [u, s, vh] = &mut out[i][..] else {
            unreachable!()
        };
        let dest = Svd {
            u: Dest::overwrite(u),
            s: Dest::overwrite(s),
            vh: Dest::overwrite(vh),
        };
        let options = SvdOptions::default().gauge(SvdGauge::CanonicalPivot);
        case.a.svd_into(&options, e, dest).unwrap();
    });

    for path in PATHS {
        let case = Case::new::<Complex64>(path, n);
        let mut out = [Padded::all(&case), Padded::all(&case)];
        let mut write = |case: &Case, e: &mut CpuEngine, i: usize| {
            case.write_into(e, out[i].iter_mut().map(Padded::write))
                .unwrap();
        };
        if path == Path::Solve {
            // The one path whose provider call takes a leading dimension.
            let (staged, warm) = staged_and_warm(&mut |e, i| write(&case, e, i));
            assert_eq!(staged, case.footprints::<Complex64>().0);
            assert!(warm.iter().all(|r| r.allocations == 0));
        } else {
            check(&format!("{path:?} padded"), path, &mut write);
        }
    }
}
