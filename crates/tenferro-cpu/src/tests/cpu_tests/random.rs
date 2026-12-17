//! The `Rng*` primitives on the CPU (tenferro-rs#2714 step 3).
//!
//! Every assertion is exact: bit patterns for the floating samples, integers
//! for the integer ones. The literal tables were generated once from the
//! `cbrng` reference and are frozen; `cbrng`'s own known-answer tests anchor
//! that reference to the Random123 vectors and to JAX, so a table here pins
//! this crate's wiring (the element index of each transform, the dtype of each
//! output, the word order of a key) rather than restating the algorithm.

use cbrng::CounterRng;
use num_complex::{Complex32, Complex64};
use tenferro_core_ops::RngAlgorithm;
use tenferro_tensor::{DType, Tensor, TensorRandom, TensorRead, TensorStructural};

use crate::CpuEngine;

/// The fixed key of every table: `[0x0123_4567, 0x89AB_CDEF]`.
const KEY: [i32; 2] = [0x0123_4567, 0x89AB_CDEF_u32 as i32];
/// The same key as the two `u32` words the reference crate takes.
const KEY_WORDS: [u32; 2] = [0x0123_4567, 0x89AB_CDEF];

fn key_tensor() -> Tensor {
    Tensor::from_vec_col_major(vec![2], KEY.to_vec()).expect("key")
}

fn scalar_i32(value: i32) -> Tensor {
    Tensor::from_vec_col_major(vec![], vec![value]).expect("scalar")
}

fn scalar_i64(value: i64) -> Tensor {
    Tensor::from_vec_col_major(vec![], vec![value]).expect("scalar")
}

fn f32_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn f64_bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn uniform(
    engine: &mut CpuEngine,
    algorithm: RngAlgorithm,
    dtype: DType,
    shape: &[usize],
) -> Tensor {
    let key = key_tensor();
    engine
        .rng_uniform_read(TensorRead::from_tensor(&key), algorithm, dtype, shape)
        .expect("uniform samples")
}

fn normal(
    engine: &mut CpuEngine,
    algorithm: RngAlgorithm,
    dtype: DType,
    shape: &[usize],
) -> Tensor {
    let key = key_tensor();
    engine
        .rng_normal_read(TensorRead::from_tensor(&key), algorithm, dtype, shape)
        .expect("normal samples")
}

/// A 6-element sample of every transform, in one call, against fixed bits.
#[test]
fn fixed_key_gives_the_frozen_philox_samples() {
    let mut engine = CpuEngine::serial();
    let algorithm = RngAlgorithm::Philox4x32_10;

    assert_eq!(
        f32_bits(
            uniform(&mut engine, algorithm, DType::F32, &[4])
                .as_slice::<f32>()
                .unwrap()
        ),
        [0x3E4F_5E08, 0x3F4D_FA86, 0x3E2E_DA90, 0x3EB2_BCE0],
    );
    assert_eq!(
        f64_bits(
            uniform(&mut engine, algorithm, DType::F64, &[3])
                .as_slice::<f64>()
                .unwrap()
        ),
        [
            0x3FC9_EBC1_C0E6_FD40,
            0x3FC5_DB52_A1AC_AF38,
            0x3FE5_7E2A_A2D9_2AFE,
        ],
    );
    assert_eq!(
        f32_bits(
            normal(&mut engine, algorithm, DType::F32, &[4])
                .as_slice::<f32>()
                .unwrap()
        ),
        [0x3E67_BC00, 0xBF22_2E95, 0xBEB6_B905, 0x3EFE_850E],
    );
    assert_eq!(
        f64_bits(
            normal(&mut engine, algorithm, DType::F64, &[3])
                .as_slice::<f64>()
                .unwrap()
        ),
        [
            0x3FD4_8FF7_E49F_F4B4,
            0x3FE2_E9E0_CA73_C1B3,
            0xBFE0_A6C2_DAAC_A75B,
        ],
    );

    // A complex element is one transform of two parts, in order: the second
    // complex uniform repeats the f32 table pair for pair.
    let c32 = uniform(&mut engine, algorithm, DType::C32, &[2]);
    assert_eq!(
        c32.as_slice::<Complex32>()
            .unwrap()
            .iter()
            .map(|value| (value.re.to_bits(), value.im.to_bits()))
            .collect::<Vec<_>>(),
        [(0x3E4F_5E08, 0x3F4D_FA86), (0x3E2E_DA90, 0x3EB2_BCE0)],
    );
    let c64 = normal(&mut engine, algorithm, DType::C64, &[2]);
    assert_eq!(
        c64.as_slice::<Complex64>()
            .unwrap()
            .iter()
            .map(|value| (value.re.to_bits(), value.im.to_bits()))
            .collect::<Vec<_>>(),
        [
            (0x3FCD_1460_1AB3_719C, 0x3FDA_BF73_1CFC_DF42),
            (0xBFD7_8C74_62A7_D828, 0x3FEF_A69A_0050_5AF2),
        ],
    );

    let key = key_tensor();
    let lo = scalar_i32(-5);
    let hi = scalar_i32(7);
    let integers = engine
        .rng_integer_read(
            TensorRead::from_tensor(&key),
            TensorRead::from_tensor(&lo),
            TensorRead::from_tensor(&hi),
            algorithm,
            DType::I32,
            &[4],
        )
        .expect("integers");
    assert_eq!(integers.as_slice::<i32>().unwrap(), [-3, -3, 3, -2]);

    let lo = scalar_i64(-1_099_511_627_776);
    let hi = scalar_i64(1_099_511_627_776);
    let integers = engine
        .rng_integer_read(
            TensorRead::from_tensor(&key),
            TensorRead::from_tensor(&lo),
            TensorRead::from_tensor(&hi),
            algorithm,
            DType::I64,
            &[3],
        )
        .expect("integers");
    assert_eq!(
        integers.as_slice::<i64>().unwrap(),
        [-654_193_523_813, -724_015_872_334, 377_464_958_354],
    );

    let split = engine
        .rng_split_read(TensorRead::from_tensor(&key), algorithm, &[3, 2])
        .expect("split keys");
    assert_eq!(split.shape(), &[3, 2]);
    assert_eq!(
        split.as_slice::<i32>().unwrap(),
        [
            -223_837_016,
            1_136_239_549,
            1_843_510_132,
            -1_563_556_064,
            -1_451_443_687,
            876_845_032,
        ],
    );

    let data = scalar_i32(7);
    let folded = engine
        .rng_fold_in_read(
            TensorRead::from_tensor(&key),
            TensorRead::from_tensor(&data),
            algorithm,
        )
        .expect("folded key");
    assert_eq!(
        folded.as_slice::<i32>().unwrap(),
        [1_192_402_935, -184_409_967]
    );
}

/// The same table under the other built-in algorithm: the operation is
/// replaceable, and swapping the algorithm changes the stream, not the code.
#[test]
fn fixed_key_gives_the_frozen_threefry_samples() {
    let mut engine = CpuEngine::serial();
    let algorithm = RngAlgorithm::Threefry2x32_20;

    assert_eq!(
        f32_bits(
            uniform(&mut engine, algorithm, DType::F32, &[4])
                .as_slice::<f32>()
                .unwrap()
        ),
        [0x3E9B_1090, 0x3F5C_0E52, 0x3ECE_95A4, 0x3C4A_AF00],
    );
    assert_eq!(
        f64_bits(
            normal(&mut engine, algorithm, DType::F64, &[3])
                .as_slice::<f64>()
                .unwrap()
        ),
        [
            0xBFE6_55D2_7158_6F73,
            0x3FDE_FBC6_677E_97FF,
            0xBFC8_0884_85E7_31E4,
        ],
    );
    assert_eq!(
        f64_bits(
            uniform(&mut engine, algorithm, DType::F64, &[3])
                .as_slice::<f64>()
                .unwrap()
        ),
        [
            0x3FD3_6212_4077_0394,
            0x3FD9_D2B4_DD80_CAAC,
            0x3FCD_EDB3_4935_F028,
        ],
    );

    let key = key_tensor();
    let lo = scalar_i32(-5);
    let hi = scalar_i32(7);
    let integers = engine
        .rng_integer_read(
            TensorRead::from_tensor(&key),
            TensorRead::from_tensor(&lo),
            TensorRead::from_tensor(&hi),
            algorithm,
            DType::I32,
            &[4],
        )
        .expect("integers");
    assert_eq!(integers.as_slice::<i32>().unwrap(), [-2, -1, -3, 3]);

    let split = engine
        .rng_split_read(TensorRead::from_tensor(&key), algorithm, &[3, 2])
        .expect("split keys");
    assert_eq!(
        split.as_slice::<i32>().unwrap(),
        [
            1_300_777_217,
            -603_040_873,
            1_732_957_046,
            53_132_507,
            1_004_234_386,
            1_809_863_715,
        ],
    );

    let data = scalar_i32(7);
    let folded = engine
        .rng_fold_in_read(
            TensorRead::from_tensor(&key),
            TensorRead::from_tensor(&data),
            algorithm,
        )
        .expect("folded key");
    assert_eq!(
        folded.as_slice::<i32>().unwrap(),
        [-206_690_797, 716_131_499],
    );
}

/// Assert that filling `total` samples in `parts` equal chunks gives the
/// single-call stream of the same key (the chunks are consecutive ranges of
/// the element index, exactly as a device launch would cover them).
fn assert_chunk_invariant<T: PartialEq + std::fmt::Debug + Clone>(
    total: usize,
    mut fill: impl FnMut(u64, usize) -> Vec<T>,
) {
    let whole = fill(0, total);
    for parts in [1_usize, 2, 4, 8] {
        let chunk = total / parts;
        let mut joined = Vec::new();
        let mut first = 0_usize;
        while first < total {
            let n = chunk.min(total - first);
            joined.extend(fill(first as u64, n));
            first += n;
        }
        assert_eq!(joined, whole, "{parts} chunk(s) over {total} samples");
    }
}

/// Splitting the stream into 2, 4 and 8 chunks gives one call's stream, for
/// every transform and both algorithms.
#[test]
fn the_sample_stream_does_not_depend_on_chunking() {
    const TOTAL: usize = 8;
    let key = KEY_WORDS;
    assert_chunk_invariant(TOTAL, |first, n| {
        crate::random::fill_uniform::<cbrng::Philox4x32_10, f64>(key, first, n)
    });
    assert_chunk_invariant(TOTAL, |first, n| {
        crate::random::fill_uniform::<cbrng::Threefry2x32_20, f64>(key, first, n)
    });
    assert_chunk_invariant(TOTAL, |first, n| {
        crate::random::fill_normal::<cbrng::Philox4x32_10, f32>(key, first, n)
    });
    assert_chunk_invariant(TOTAL, |first, n| {
        crate::random::fill_normal::<cbrng::Threefry2x32_20, f32>(key, first, n)
    });
    assert_chunk_invariant(TOTAL, |first, n| {
        crate::random::fill_uniform_complex::<cbrng::Philox4x32_10, f64>(key, first, n)
    });
    assert_chunk_invariant(TOTAL, |first, n| {
        crate::random::fill_normal_complex::<cbrng::Threefry2x32_20, f64>(key, first, n)
    });
    assert_chunk_invariant(TOTAL, |first, n| {
        crate::random::fill_integer::<cbrng::Philox4x32_10, i32>(key, first, n, -5, 7)
    });
    assert_chunk_invariant(TOTAL, |first, n| {
        crate::random::fill_integer::<cbrng::Threefry2x32_20, i64>(
            key,
            first,
            n,
            i64::MIN,
            i64::MAX,
        )
    });
}

/// The engine's one-call fill is that same stream, so the primitive and the
/// chunked reference cannot drift apart.
#[test]
fn the_engine_fills_the_chunked_stream() {
    let mut engine = CpuEngine::serial();
    for algorithm in [RngAlgorithm::Philox4x32_10, RngAlgorithm::Threefry2x32_20] {
        let tensor = uniform(&mut engine, algorithm, DType::F64, &[8]);
        let expected: Vec<f64> = (0..8_u64)
            .map(|index| match algorithm {
                RngAlgorithm::Threefry2x32_20 => {
                    cbrng::uniform::<cbrng::Threefry2x32_20, f64>(KEY_WORDS, index)
                }
                _ => cbrng::uniform::<cbrng::Philox4x32_10, f64>(KEY_WORDS, index),
            })
            .collect();
        assert_eq!(tensor.as_slice::<f64>().unwrap(), expected.as_slice());
    }
}

/// A key is read through its strides, so a key view that is not contiguous
/// samples identically.
#[test]
fn a_strided_key_gives_the_same_samples() {
    let mut engine = CpuEngine::serial();
    let contiguous = key_tensor();
    // A [2, 1] key transposed to [1, 2] carries the same two words through
    // other strides.
    let column = Tensor::from_vec_col_major(vec![2, 1], KEY.to_vec()).expect("key column");
    let strided = engine
        .transpose_read(TensorRead::from_tensor(&column), &[1, 0])
        .expect("transposed key");
    assert_eq!(strided.shape(), &[1, 2]);

    let reference = engine
        .rng_uniform_read(
            TensorRead::from_tensor(&contiguous),
            RngAlgorithm::Philox4x32_10,
            DType::F64,
            &[4],
        )
        .expect("uniform samples");
    let through_view = engine
        .rng_uniform_read(
            TensorRead::from_tensor(&strided),
            RngAlgorithm::Philox4x32_10,
            DType::F64,
            &[4],
        )
        .expect("uniform samples");
    assert_eq!(
        through_view.as_slice::<f64>().unwrap(),
        reference.as_slice::<f64>().unwrap(),
    );
}

#[test]
fn a_negative_fold_in_word_mixes_its_bits() {
    // The word is bits, like a key word: `-1` is `0xFFFF_FFFF`, not a refusal.
    let mut engine = CpuEngine::serial();
    let key = key_tensor();
    let minus_one = scalar_i32(-1);
    let folded = engine
        .rng_fold_in_read(
            TensorRead::from_tensor(&key),
            TensorRead::from_tensor(&minus_one),
            RngAlgorithm::Philox4x32_10,
        )
        .expect("fold_in");
    let reference = cbrng::Philox4x32_10::fold_in(KEY_WORDS, u32::MAX);
    assert_eq!(
        folded.as_slice::<i32>().expect("words"),
        &[reference[0] as i32, reference[1] as i32]
    );
}

/// The same key samples the same values, another key other values, and a key
/// is never written.
#[test]
fn keys_are_read_only_and_select_the_stream() {
    let mut engine = CpuEngine::serial();
    let key = key_tensor();
    let before = key.as_slice::<i32>().unwrap().to_vec();
    let first = engine
        .rng_normal_read(
            TensorRead::from_tensor(&key),
            RngAlgorithm::Philox4x32_10,
            DType::F64,
            &[4],
        )
        .expect("normal samples");
    let again = engine
        .rng_normal_read(
            TensorRead::from_tensor(&key),
            RngAlgorithm::Philox4x32_10,
            DType::F64,
            &[4],
        )
        .expect("normal samples");
    assert_eq!(
        again.as_slice::<f64>().unwrap(),
        first.as_slice::<f64>().unwrap(),
    );
    assert_eq!(key.as_slice::<i32>().unwrap(), before.as_slice());

    let other = Tensor::from_vec_col_major(vec![2], vec![KEY[0], KEY[1] ^ 1]).expect("key");
    let different = engine
        .rng_normal_read(
            TensorRead::from_tensor(&other),
            RngAlgorithm::Philox4x32_10,
            DType::F64,
            &[4],
        )
        .expect("normal samples");
    assert_ne!(
        different.as_slice::<f64>().unwrap(),
        first.as_slice::<f64>().unwrap(),
    );
}

/// The key contract and the bound contract are enforced, not assumed.
#[test]
fn invalid_keys_and_bounds_are_refused() {
    let mut engine = CpuEngine::serial();
    let short = Tensor::from_vec_col_major(vec![1], vec![1_i32]).expect("key");
    assert!(engine
        .rng_split_read(
            TensorRead::from_tensor(&short),
            RngAlgorithm::Philox4x32_10,
            &[2, 2]
        )
        .is_err());
    let float_key = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).expect("key");
    assert!(engine
        .rng_split_read(
            TensorRead::from_tensor(&float_key),
            RngAlgorithm::Philox4x32_10,
            &[2, 2]
        )
        .is_err());
    // A split output that is not `[n, 2]` is refused.
    for shape in [&[2usize][..], &[2usize, 3][..]] {
        assert!(engine
            .rng_split_read(
                TensorRead::from_tensor(&key_tensor()),
                RngAlgorithm::Philox4x32_10,
                shape
            )
            .is_err());
    }
    // Bounds of the wrong dtype are refused rather than reinterpreted.
    let key = key_tensor();
    let lo = scalar_i64(0);
    let hi = scalar_i64(4);
    assert!(engine
        .rng_integer_read(
            TensorRead::from_tensor(&key),
            TensorRead::from_tensor(&lo),
            TensorRead::from_tensor(&hi),
            RngAlgorithm::Philox4x32_10,
            DType::I32,
            &[4],
        )
        .is_err());
    // An empty integer range is refused, not filled with `lo` (#2714 step 3).
    let lo = scalar_i32(5);
    let hi = scalar_i32(5);
    assert!(engine
        .rng_integer_read(
            TensorRead::from_tensor(&key),
            TensorRead::from_tensor(&lo),
            TensorRead::from_tensor(&hi),
            RngAlgorithm::Philox4x32_10,
            DType::I32,
            &[4],
        )
        .is_err());
    let hi = scalar_i32(4);
    assert!(engine
        .rng_integer_read(
            TensorRead::from_tensor(&key),
            TensorRead::from_tensor(&lo),
            TensorRead::from_tensor(&hi),
            RngAlgorithm::Philox4x32_10,
            DType::I32,
            &[4],
        )
        .is_err());
}
