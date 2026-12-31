mod common;

use cbrng::CounterRng;
use common::logical;
use num_complex::{Complex32, Complex64};
use std::slice::from_mut;
use tenferro_core::{
    layout::Layout,
    op::{apply, run_into, run_into_with_modes, Dims, Error, Meta, Metas, Op, Shapes},
    target::{Coeff, TargetMode},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::{engine, serial, CpuEngineExt};
use tenferro_route_ops::{Random, RngAlgorithm};

/// The fixed key of every table: `[0x0123_4567, 0x89AB_CDEF]`.
const KEY: [i32; 2] = [0x0123_4567, 0x89AB_CDEF_u32 as i32];
const KEY_WORDS: [u32; 2] = [0x0123_4567, 0x89AB_CDEF];

fn key_tensor() -> Tensor {
    Tensor::new([2], &KEY).unwrap().into_dyn()
}

fn scalar_i32(value: i32) -> Tensor {
    Tensor::new([], &[value]).unwrap().into_dyn()
}

fn scalar_i64(value: i64) -> Tensor {
    Tensor::new([], &[value]).unwrap().into_dyn()
}

fn scalar(dtype: DType, value: i64) -> Tensor {
    match dtype {
        DType::I32 => scalar_i32(value as i32),
        DType::I64 => scalar_i64(value),
        _ => panic!("not an integer dtype"),
    }
}

fn f32_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn f64_bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Every element of a tensor as raw bits in column-major logical order.
fn raw_words(tensor: &Tensor) -> Vec<u64> {
    match tensor.dtype() {
        DType::F32 => logical::<f32>(tensor)
            .iter()
            .map(|value| u64::from(value.to_bits()))
            .collect(),
        DType::F64 => logical::<f64>(tensor)
            .iter()
            .map(|value| value.to_bits())
            .collect(),
        DType::C32 => logical::<Complex32>(tensor)
            .iter()
            .flat_map(|value| [u64::from(value.re.to_bits()), u64::from(value.im.to_bits())])
            .collect(),
        DType::C64 => logical::<Complex64>(tensor)
            .iter()
            .flat_map(|value| [value.re.to_bits(), value.im.to_bits()])
            .collect(),
        DType::I32 => logical::<i32>(tensor)
            .iter()
            .map(|&value| u64::from(value as u32))
            .collect(),
        DType::I64 => logical::<i64>(tensor)
            .iter()
            .map(|&value| value as u64)
            .collect(),
        dtype => panic!("no raw-word reader for {dtype:?}"),
    }
}

fn uniform(
    engine: &mut tenferro_core::engine::Engine,
    algorithm: RngAlgorithm,
    dtype: DType,
    shape: &[usize],
) -> Tensor {
    let key = key_tensor();
    apply(
        &Random::uniform(algorithm, dtype, shape.to_vec()),
        engine,
        [&key],
    )
    .unwrap()
}

fn normal(
    engine: &mut tenferro_core::engine::Engine,
    algorithm: RngAlgorithm,
    dtype: DType,
    shape: &[usize],
) -> Tensor {
    let key = key_tensor();
    apply(
        &Random::normal(algorithm, dtype, shape.to_vec()),
        engine,
        [&key],
    )
    .unwrap()
}

fn integers(
    engine: &mut tenferro_core::engine::Engine,
    algorithm: RngAlgorithm,
    dtype: DType,
    shape: &[usize],
    lo: Tensor,
    hi: Tensor,
) -> Tensor {
    let key = key_tensor();
    apply(
        &Random::integer(algorithm, dtype, shape.to_vec()),
        engine,
        [&key, &lo, &hi],
    )
    .unwrap()
}

fn split(
    engine: &mut tenferro_core::engine::Engine,
    algorithm: RngAlgorithm,
    shape: &[usize],
) -> Tensor {
    let key = key_tensor();
    apply(&Random::split(algorithm, shape.to_vec()), engine, [&key]).unwrap()
}

fn fold_in(
    engine: &mut tenferro_core::engine::Engine,
    algorithm: RngAlgorithm,
    data: Tensor,
) -> Tensor {
    let key = key_tensor();
    apply(&Random::fold_in(algorithm), engine, [&key, &data]).unwrap()
}

#[test]
fn fixed_key_gives_the_frozen_philox_samples() {
    let mut engine = serial();
    let algorithm = RngAlgorithm::Philox4x32_10;

    assert_eq!(
        f32_bits(&logical::<f32>(&uniform(
            &mut engine,
            algorithm,
            DType::F32,
            &[4]
        ))),
        [0x3E4F_5E08, 0x3F4D_FA86, 0x3E2E_DA90, 0x3EB2_BCE0],
    );
    assert_eq!(
        f64_bits(&logical::<f64>(&uniform(
            &mut engine,
            algorithm,
            DType::F64,
            &[3]
        ))),
        [
            0x3FC9_EBC1_C0E6_FD40,
            0x3FC5_DB52_A1AC_AF38,
            0x3FE5_7E2A_A2D9_2AFE,
        ],
    );
    assert_eq!(
        logical::<Complex32>(&uniform(&mut engine, algorithm, DType::C32, &[2]))
            .iter()
            .map(|value| (value.re.to_bits(), value.im.to_bits()))
            .collect::<Vec<_>>(),
        [(0x3E4F_5E08, 0x3F4D_FA86), (0x3E2E_DA90, 0x3EB2_BCE0)],
    );
    assert_eq!(
        logical::<Complex64>(&uniform(&mut engine, algorithm, DType::C64, &[2]))
            .iter()
            .map(|value| (value.re.to_bits(), value.im.to_bits()))
            .collect::<Vec<_>>(),
        [
            (0x3FC9_EBC1_C0E6_FD40, 0x3FC5_DB52_A1AC_AF38),
            (0x3FE5_7E2A_A2D9_2AFE, 0x3FD3_A0AE_21B0_88EC),
        ],
    );

    assert_eq!(
        f32_bits(&logical::<f32>(&normal(
            &mut engine,
            algorithm,
            DType::F32,
            &[4]
        ))),
        [0x3E67_BC00, 0xBF22_2E95, 0xBEB6_B905, 0x3EFE_850E],
    );
    assert_eq!(
        f64_bits(&logical::<f64>(&normal(
            &mut engine,
            algorithm,
            DType::F64,
            &[3]
        ))),
        [
            0x3FD4_8FF7_E49F_F4B4,
            0x3FE2_E9E0_CA73_C1B3,
            0xBFE0_A6C2_DAAC_A75B,
        ],
    );
    assert_eq!(
        logical::<Complex32>(&normal(&mut engine, algorithm, DType::C32, &[2]))
            .iter()
            .map(|value| (value.re.to_bits(), value.im.to_bits()))
            .collect::<Vec<_>>(),
        [(0x3E23_DC67, 0xBEE5_5C24), (0xBE81_3458, 0x3EB3_F8FE)],
    );
    assert_eq!(
        logical::<Complex64>(&normal(&mut engine, algorithm, DType::C64, &[2]))
            .iter()
            .map(|value| (value.re.to_bits(), value.im.to_bits()))
            .collect::<Vec<_>>(),
        [
            (0x3FCD_1460_1AB3_719C, 0x3FDA_BF73_1CFC_DF42),
            (0xBFD7_8C74_62A7_D828, 0x3FEF_A69A_0050_5AF2),
        ],
    );

    assert_eq!(
        logical::<i32>(&integers(
            &mut engine,
            algorithm,
            DType::I32,
            &[4],
            scalar_i32(-5),
            scalar_i32(7)
        )),
        [-3, -3, 3, -2],
    );
    assert_eq!(
        logical::<i64>(&integers(
            &mut engine,
            algorithm,
            DType::I64,
            &[3],
            scalar_i64(-1_099_511_627_776),
            scalar_i64(1_099_511_627_776)
        )),
        [-654_193_523_813, -724_015_872_334, 377_464_958_354],
    );

    let split = split(&mut engine, algorithm, &[3, 2]);
    assert_eq!(split.layout().dims(), &[3, 2]);
    assert_eq!(
        logical::<i32>(&split),
        [
            -223_837_016,
            1_843_510_132,
            -1_451_443_687,
            1_136_239_549,
            -1_563_556_064,
            876_845_032,
        ],
    );
    let mut expected = [[0u32; 2]; 3];
    cbrng::Philox4x32_10::split(KEY_WORDS, 3, &mut expected);
    for (j, key) in expected.iter().enumerate() {
        let row = split.slice(0, j..j + 1, 1).unwrap();
        assert_eq!(
            logical::<i32>(&row),
            [key[0] as i32, key[1] as i32],
            "row {j}",
        );
    }
    assert_eq!(
        logical::<i32>(&fold_in(&mut engine, algorithm, scalar_i32(7))),
        [1_192_402_935, -184_409_967],
    );
}

#[test]
fn fixed_key_gives_the_frozen_threefry_samples() {
    let mut engine = serial();
    let algorithm = RngAlgorithm::Threefry2x32_20;

    assert_eq!(
        f32_bits(&logical::<f32>(&uniform(
            &mut engine,
            algorithm,
            DType::F32,
            &[4]
        ))),
        [0x3E9B_1090, 0x3F5C_0E52, 0x3ECE_95A4, 0x3C4A_AF00],
    );
    assert_eq!(
        f64_bits(&logical::<f64>(&uniform(
            &mut engine,
            algorithm,
            DType::F64,
            &[3]
        ))),
        [
            0x3FD3_6212_4077_0394,
            0x3FD9_D2B4_DD80_CAAC,
            0x3FCD_EDB3_4935_F028,
        ],
    );
    assert_eq!(
        logical::<Complex32>(&uniform(&mut engine, algorithm, DType::C32, &[2]))
            .iter()
            .map(|value| (value.re.to_bits(), value.im.to_bits()))
            .collect::<Vec<_>>(),
        [(0x3E9B_1090, 0x3F5C_0E52), (0x3ECE_95A4, 0x3C4A_AF00)],
    );
    assert_eq!(
        logical::<Complex64>(&uniform(&mut engine, algorithm, DType::C64, &[2]))
            .iter()
            .map(|value| (value.re.to_bits(), value.im.to_bits()))
            .collect::<Vec<_>>(),
        [
            (0x3FD3_6212_4077_0394, 0x3FD9_D2B4_DD80_CAAC),
            (0x3FCD_EDB3_4935_F028, 0x3FE6_ACC4_BA35_07D8),
        ],
    );

    assert_eq!(
        f32_bits(&logical::<f32>(&normal(
            &mut engine,
            algorithm,
            DType::F32,
            &[4]
        ))),
        [0x3F0A_2ED3, 0xBF27_E7E0, 0x3F81_B899, 0x3DA1_A748],
    );
    assert_eq!(
        f64_bits(&logical::<f64>(&normal(
            &mut engine,
            algorithm,
            DType::F64,
            &[3]
        ))),
        [
            0xBFE6_55D2_7158_6F73,
            0x3FDE_FBC6_677E_97FF,
            0xBFC8_0884_85E7_31E4,
        ],
    );
    assert_eq!(
        logical::<Complex32>(&normal(&mut engine, algorithm, DType::C32, &[2]))
            .iter()
            .map(|value| (value.re.to_bits(), value.im.to_bits()))
            .collect::<Vec<_>>(),
        [(0x3EC3_6B8E, 0xBEED_7460), (0x3F37_740D, 0x3D64_9CCD)],
    );
    assert_eq!(
        logical::<Complex64>(&normal(&mut engine, algorithm, DType::C64, &[2]))
            .iter()
            .map(|value| (value.re.to_bits(), value.im.to_bits()))
            .collect::<Vec<_>>(),
        [
            (0xBFDF_9638_B2D9_E726, 0x3FD5_E89C_A58D_DA05),
            (0xBFC0_FE7C_A9B5_808E, 0xBFDF_EAC8_9E9A_0E89),
        ],
    );

    assert_eq!(
        logical::<i32>(&integers(
            &mut engine,
            algorithm,
            DType::I32,
            &[4],
            scalar_i32(-5),
            scalar_i32(7)
        )),
        [-2, -1, -3, 3],
    );
    assert_eq!(
        logical::<i64>(&integers(
            &mut engine,
            algorithm,
            DType::I64,
            &[3],
            scalar_i64(-1_099_511_627_776),
            scalar_i64(1_099_511_627_776)
        )),
        [-433_513_692_232, -212_237_620_218, -585_343_621_929],
    );

    let split = split(&mut engine, algorithm, &[3, 2]);
    assert_eq!(
        logical::<i32>(&split),
        [
            1_300_777_217,
            1_732_957_046,
            1_004_234_386,
            -603_040_873,
            53_132_507,
            1_809_863_715,
        ],
    );
    let mut expected = [[0u32; 2]; 3];
    cbrng::Threefry2x32_20::split(KEY_WORDS, 3, &mut expected);
    for (j, key) in expected.iter().enumerate() {
        let row = split.slice(0, j..j + 1, 1).unwrap();
        assert_eq!(
            logical::<i32>(&row),
            [key[0] as i32, key[1] as i32],
            "row {j}",
        );
    }
    assert_eq!(
        logical::<i32>(&fold_in(&mut engine, algorithm, scalar_i32(7))),
        [-206_690_797, 716_131_499],
    );
}

#[test]
fn the_stream_is_the_logical_element_index_whatever_the_shape() {
    let mut engine = serial();
    let flat = logical::<f64>(&uniform(
        &mut engine,
        RngAlgorithm::Philox4x32_10,
        DType::F64,
        &[8],
    ));
    for shape in [&[8usize][..], &[2usize, 4][..], &[4usize, 2][..]] {
        let shaped = logical::<f64>(&uniform(
            &mut engine,
            RngAlgorithm::Philox4x32_10,
            DType::F64,
            shape,
        ));
        assert_eq!(shaped, flat, "{shape:?}");
    }
    let normals = logical::<f32>(&normal(
        &mut engine,
        RngAlgorithm::Threefry2x32_20,
        DType::F32,
        &[2, 4],
    ));
    let flat_normals = logical::<f32>(&normal(
        &mut engine,
        RngAlgorithm::Threefry2x32_20,
        DType::F32,
        &[8],
    ));
    assert_eq!(normals, flat_normals);
}

#[test]
fn a_strided_key_gives_the_same_samples() {
    let mut engine = serial();
    let contiguous = key_tensor();
    let layout = Layout::new(&[2], &[2], 0).unwrap();
    let strided = Tensor::from_host_buffer(layout, vec![KEY[0], 0, KEY[1]].into())
        .ok()
        .unwrap()
        .into_dyn();
    assert!(!strided.layout().is_contiguous());
    let reference = apply(
        &Random::uniform(RngAlgorithm::Philox4x32_10, DType::F64, [4]),
        &mut engine,
        [&contiguous],
    )
    .unwrap();
    let through_view = apply(
        &Random::uniform(RngAlgorithm::Philox4x32_10, DType::F64, [4]),
        &mut engine,
        [&strided],
    )
    .unwrap();
    assert_eq!(logical::<f64>(&through_view), logical::<f64>(&reference),);
}

#[test]
fn a_negative_fold_in_word_mixes_its_bits() {
    let mut engine = serial();
    let folded = fold_in(&mut engine, RngAlgorithm::Philox4x32_10, scalar_i32(-1));
    let reference = cbrng::Philox4x32_10::fold_in(KEY_WORDS, u32::MAX);
    assert_eq!(
        logical::<i32>(&folded),
        [reference[0] as i32, reference[1] as i32],
    );
}

#[test]
fn keys_are_read_only_and_select_the_stream() {
    let mut engine = serial();
    let key = key_tensor();
    let before = logical::<i32>(&key);
    let first = apply(
        &Random::normal(RngAlgorithm::Philox4x32_10, DType::F64, [4]),
        &mut engine,
        [&key],
    )
    .unwrap();
    let again = apply(
        &Random::normal(RngAlgorithm::Philox4x32_10, DType::F64, [4]),
        &mut engine,
        [&key],
    )
    .unwrap();
    assert_eq!(logical::<f64>(&again), logical::<f64>(&first));
    assert_eq!(logical::<i32>(&key), before);

    let other = Tensor::new([2], &[KEY[0], KEY[1] ^ 1]).unwrap().into_dyn();
    let different = apply(
        &Random::normal(RngAlgorithm::Philox4x32_10, DType::F64, [4]),
        &mut engine,
        [&other],
    )
    .unwrap();
    assert_ne!(logical::<f64>(&different), logical::<f64>(&first));
}

#[test]
fn invalid_keys_and_bounds_are_refused() {
    let mut engine = serial();
    let short = Tensor::new([1], &[1_i32]).unwrap().into_dyn();
    assert!(apply(
        &Random::split(RngAlgorithm::Philox4x32_10, [2, 2]),
        &mut engine,
        [&short],
    )
    .is_err());
    let float_key = Tensor::new([2], &[1.0_f64, 2.0]).unwrap().into_dyn();
    assert!(apply(
        &Random::split(RngAlgorithm::Philox4x32_10, [2, 2]),
        &mut engine,
        [&float_key],
    )
    .is_err());
    let key = key_tensor();
    for shape in [&[2usize][..], &[2usize, 3][..]] {
        assert!(apply(
            &Random::split(RngAlgorithm::Philox4x32_10, shape.to_vec()),
            &mut engine,
            [&key],
        )
        .is_err());
    }
    assert!(apply(
        &Random::uniform(RngAlgorithm::Philox4x32_10, DType::I32, [4]),
        &mut engine,
        [&key],
    )
    .is_err());
    assert!(apply(
        &Random::integer(RngAlgorithm::Philox4x32_10, DType::F64, [4]),
        &mut engine,
        [&key, &scalar_i64(0), &scalar_i64(4)],
    )
    .is_err());

    let lo = scalar_i64(0);
    let hi = scalar_i64(4);
    assert!(apply(
        &Random::integer(RngAlgorithm::Philox4x32_10, DType::I32, [4]),
        &mut engine,
        [&key, &lo, &hi],
    )
    .is_err());
    assert!(apply(
        &Random::integer(RngAlgorithm::Philox4x32_10, DType::I32, [4]),
        &mut engine,
        [&key, &scalar_i32(5), &scalar_i32(5)],
    )
    .is_err());
    assert!(apply(
        &Random::integer(RngAlgorithm::Philox4x32_10, DType::I32, [4]),
        &mut engine,
        [&key, &scalar_i32(5), &scalar_i32(4)],
    )
    .is_err());
    let two = Tensor::new([2], &[0_i32, 4]).unwrap().into_dyn();
    assert!(apply(
        &Random::integer(RngAlgorithm::Philox4x32_10, DType::I32, [4]),
        &mut engine,
        [&key, &two, &scalar_i32(4)],
    )
    .is_err());
}

#[test]
fn staged_and_combine_destinations_match_the_compact_result() {
    let mut engine = serial();
    let key = key_tensor();
    let op = Random::uniform(RngAlgorithm::Philox4x32_10, DType::F64, [2]);
    let expected = logical::<f64>(&apply(&op, &mut engine, [&key]).unwrap());

    let padded_layout = Layout::new(&[2], &[2], 0).unwrap();
    let mut padded = Tensor::from_host_buffer(padded_layout, vec![9.0_f64; 3].into())
        .ok()
        .unwrap()
        .into_dyn();
    run_into(&op, &mut engine, [&key], from_mut(&mut padded)).unwrap();
    assert_eq!(logical::<f64>(&padded), expected);

    let mut combined = Tensor::new([2], &[10.0_f64, 20.0]).unwrap().into_dyn();
    let mode = TargetMode::Combine {
        alpha: Coeff::real(2.0),
        beta: Coeff::real(3.0),
    };
    run_into_with_modes(&op, &mut engine, [&key], from_mut(&mut combined), &[mode]).unwrap();
    let want: Vec<f64> = expected
        .iter()
        .zip([10.0_f64, 20.0])
        .map(|(&sample, old)| 2.0 * sample + 3.0 * old)
        .collect();
    assert_eq!(logical::<f64>(&combined), want);
}

#[test]
fn inference_reports_the_attribute_shape_and_checks_operands() {
    let mut shapes = Shapes::new();
    let key = Meta::new(DType::I32, Dims::new(&[2]));
    let mut y = Metas::new();
    Random::uniform(RngAlgorithm::Philox4x32_10, DType::C64, [2, 3])
        .infer(&mut shapes, std::slice::from_ref(&key), &mut y)
        .unwrap();
    assert_eq!(y[0].dtype, DType::C64);
    assert!(y[0].dims.is(&[2, 3]));

    let mut y = Metas::new();
    assert!(matches!(
        Random::split(RngAlgorithm::Philox4x32_10, [2]).infer(
            &mut shapes,
            std::slice::from_ref(&key),
            &mut y
        ),
        Err(Error::Shape)
    ));
    let bound = Meta::new(DType::I64, Dims::new(&[]));
    let mut y = Metas::new();
    assert!(matches!(
        Random::integer(RngAlgorithm::Philox4x32_10, DType::I32, [2]).infer(
            &mut shapes,
            &[key, bound.clone(), bound],
            &mut y
        ),
        Err(Error::Shape)
    ));
}

#[test]
fn refused_integer_bounds_leave_a_run_into_destination_byte_unchanged() {
    let mut engine = serial();
    let key = key_tensor();
    for algorithm in RngAlgorithm::ALL {
        let op = Random::integer(algorithm, DType::I32, [4]);
        let sentinel = [101_i32, -102, 103, -104, 105, -106, 107];
        for (lo, hi) in [(5, 5), (6, 5)] {
            let layout = Layout::new(&[4], &[2], 0).unwrap();
            let mut dest = Tensor::from_host_buffer(layout, sentinel.to_vec().into())
                .ok()
                .unwrap()
                .into_dyn();
            let before = dest.map().unwrap().host::<i32>().unwrap().data().to_vec();
            let result = run_into(
                &op,
                &mut engine,
                [&key, &scalar_i32(lo), &scalar_i32(hi)],
                from_mut(&mut dest),
            );
            assert!(
                matches!(result, Err(Error::Shape)),
                "{algorithm:?} I32 {lo}..{hi}",
            );
            assert_eq!(
                dest.map().unwrap().host::<i32>().unwrap().data(),
                before.as_slice(),
                "destination changed for {algorithm:?} I32 {lo}..{hi}",
            );
        }

        let op = Random::integer(algorithm, DType::I64, [4]);
        let sentinel = [101_i64, -102, 103, -104, 105, -106, 107];
        for (lo, hi) in [(5, 5), (6, 5)] {
            let layout = Layout::new(&[4], &[2], 0).unwrap();
            let mut dest = Tensor::from_host_buffer(layout, sentinel.to_vec().into())
                .ok()
                .unwrap()
                .into_dyn();
            let before = dest.map().unwrap().host::<i64>().unwrap().data().to_vec();
            let result = run_into(
                &op,
                &mut engine,
                [&key, &scalar_i64(lo), &scalar_i64(hi)],
                from_mut(&mut dest),
            );
            assert!(
                matches!(result, Err(Error::Shape)),
                "{algorithm:?} I64 {lo}..{hi}",
            );
            assert_eq!(
                dest.map().unwrap().host::<i64>().unwrap().data(),
                before.as_slice(),
                "destination changed for {algorithm:?} I64 {lo}..{hi}",
            );
        }
    }
}

#[test]
fn zero_size_outputs_are_empty_and_validation_still_runs() {
    let mut engine = serial();
    for algorithm in RngAlgorithm::ALL {
        for dtype in [DType::F32, DType::F64, DType::C32, DType::C64] {
            for shape in [&[0usize][..], &[2, 0][..], &[0, 2][..]] {
                for tensor in [
                    uniform(&mut engine, algorithm, dtype, shape),
                    normal(&mut engine, algorithm, dtype, shape),
                ] {
                    assert_eq!(tensor.dtype(), dtype);
                    assert_eq!(tensor.layout().dims(), shape);
                    assert!(
                        raw_words(&tensor).is_empty(),
                        "{algorithm:?} {dtype:?} {shape:?}",
                    );
                }
            }
        }
        for dtype in [DType::I32, DType::I64] {
            for shape in [&[0usize][..], &[2, 0][..], &[0, 2][..]] {
                let tensor = integers(
                    &mut engine,
                    algorithm,
                    dtype,
                    shape,
                    scalar(dtype, -3),
                    scalar(dtype, 5),
                );
                assert_eq!(tensor.dtype(), dtype);
                assert_eq!(tensor.layout().dims(), shape);
                assert!(
                    raw_words(&tensor).is_empty(),
                    "{algorithm:?} {dtype:?} {shape:?}",
                );
            }
        }
        let tensor = split(&mut engine, algorithm, &[0, 2]);
        assert_eq!(tensor.dtype(), DType::I32);
        assert_eq!(tensor.layout().dims(), &[0, 2]);
        assert!(raw_words(&tensor).is_empty(), "{algorithm:?}");
    }
    let key = key_tensor();
    for algorithm in RngAlgorithm::ALL {
        for dtype in [DType::I32, DType::I64] {
            for (lo, hi) in [(-2, -2), (3, 2)] {
                let result = apply(
                    &Random::integer(algorithm, dtype, [0]),
                    &mut engine,
                    [&key, &scalar(dtype, lo), &scalar(dtype, hi)],
                );
                assert!(
                    matches!(result, Err(Error::Shape)),
                    "{algorithm:?} {dtype:?} {lo}..{hi}",
                );
            }
        }
    }
}

#[test]
fn rank_zero_outputs_match_the_first_element_of_the_one_dimensional_stream() {
    let mut engine = serial();
    for algorithm in RngAlgorithm::ALL {
        for dtype in [DType::F32, DType::F64, DType::C32, DType::C64] {
            for (scalar_output, stream_output) in [
                (
                    uniform(&mut engine, algorithm, dtype, &[]),
                    uniform(&mut engine, algorithm, dtype, &[1]),
                ),
                (
                    normal(&mut engine, algorithm, dtype, &[]),
                    normal(&mut engine, algorithm, dtype, &[1]),
                ),
            ] {
                assert_eq!(scalar_output.dtype(), dtype);
                assert!(scalar_output.layout().dims().is_empty());
                assert_eq!(
                    raw_words(&scalar_output),
                    raw_words(&stream_output),
                    "{algorithm:?} {dtype:?}",
                );
            }
        }
        for dtype in [DType::I32, DType::I64] {
            let scalar_output = integers(
                &mut engine,
                algorithm,
                dtype,
                &[],
                scalar(dtype, -5),
                scalar(dtype, 7),
            );
            let stream_output = integers(
                &mut engine,
                algorithm,
                dtype,
                &[1],
                scalar(dtype, -5),
                scalar(dtype, 7),
            );
            assert_eq!(scalar_output.dtype(), dtype);
            assert!(scalar_output.layout().dims().is_empty());
            assert_eq!(
                raw_words(&scalar_output),
                raw_words(&stream_output),
                "{algorithm:?} {dtype:?}",
            );
        }
    }
}

#[test]
fn pooled_engine_results_are_bit_identical_to_serial() {
    if cfg!(miri) {
        return;
    }
    let pool = tenferro_cpu::threadteam::Pool::builder()
        .threads(2)
        .build()
        .unwrap();
    let mut pooled = engine(pool);
    assert_eq!(pooled.threads(), 2);
    let mut serial_engine = serial();
    for algorithm in RngAlgorithm::ALL {
        for dtype in [DType::F32, DType::F64, DType::C32, DType::C64] {
            for shape in [&[2usize, 3][..], &[7][..]] {
                assert_eq!(
                    raw_words(&uniform(&mut pooled, algorithm, dtype, shape)),
                    raw_words(&uniform(&mut serial_engine, algorithm, dtype, shape)),
                    "uniform {algorithm:?} {dtype:?} {shape:?}",
                );
                assert_eq!(
                    raw_words(&normal(&mut pooled, algorithm, dtype, shape)),
                    raw_words(&normal(&mut serial_engine, algorithm, dtype, shape)),
                    "normal {algorithm:?} {dtype:?} {shape:?}",
                );
            }
        }
        for dtype in [DType::I32, DType::I64] {
            let shape = &[2usize, 3][..];
            let pooled_values = integers(
                &mut pooled,
                algorithm,
                dtype,
                shape,
                scalar(dtype, -7),
                scalar(dtype, 9),
            );
            let serial_values = integers(
                &mut serial_engine,
                algorithm,
                dtype,
                shape,
                scalar(dtype, -7),
                scalar(dtype, 9),
            );
            assert_eq!(
                raw_words(&pooled_values),
                raw_words(&serial_values),
                "integer {algorithm:?} {dtype:?}",
            );
        }
        assert_eq!(
            raw_words(&split(&mut pooled, algorithm, &[3, 2])),
            raw_words(&split(&mut serial_engine, algorithm, &[3, 2])),
            "split {algorithm:?}",
        );
        assert_eq!(
            raw_words(&fold_in(&mut pooled, algorithm, scalar_i32(7))),
            raw_words(&fold_in(&mut serial_engine, algorithm, scalar_i32(7))),
            "fold_in {algorithm:?}",
        );
    }
}

#[test]
fn uniform_samples_stay_in_the_unit_interval() {
    let mut engine = serial();
    const N: usize = 1024;
    for algorithm in RngAlgorithm::ALL {
        for dtype in [DType::F32, DType::F64, DType::C32, DType::C64] {
            match dtype {
                DType::F32 => {
                    let values = logical::<f32>(&uniform(&mut engine, algorithm, dtype, &[N]));
                    assert!(
                        values.iter().all(|&x| (0.0..1.0).contains(&x)),
                        "{algorithm:?} {dtype:?}",
                    );
                }
                DType::F64 => {
                    let values = logical::<f64>(&uniform(&mut engine, algorithm, dtype, &[N]));
                    assert!(
                        values.iter().all(|&x| (0.0..1.0).contains(&x)),
                        "{algorithm:?} {dtype:?}",
                    );
                }
                DType::C32 => {
                    let values =
                        logical::<Complex32>(&uniform(&mut engine, algorithm, dtype, &[N]));
                    assert!(
                        values
                            .iter()
                            .all(|z| (0.0..1.0).contains(&z.re) && (0.0..1.0).contains(&z.im)),
                        "{algorithm:?} {dtype:?}",
                    );
                }
                DType::C64 => {
                    let values =
                        logical::<Complex64>(&uniform(&mut engine, algorithm, dtype, &[N]));
                    assert!(
                        values
                            .iter()
                            .all(|z| (0.0..1.0).contains(&z.re) && (0.0..1.0).contains(&z.im)),
                        "{algorithm:?} {dtype:?}",
                    );
                }
                _ => unreachable!(),
            }
        }
    }
}

#[test]
fn normal_samples_are_finite_with_reasonable_moments() {
    let mut engine = serial();
    const N: usize = 4096;
    for algorithm in RngAlgorithm::ALL {
        for dtype in [DType::F32, DType::F64, DType::C32, DType::C64] {
            match dtype {
                DType::F32 => {
                    let values = logical::<f32>(&normal(&mut engine, algorithm, dtype, &[N]));
                    assert!(values.iter().all(|x| x.is_finite()));
                    let values: Vec<f64> = values.into_iter().map(f64::from).collect();
                    let mean = values.iter().sum::<f64>() / N as f64;
                    let variance =
                        values.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / N as f64;
                    assert!(mean.abs() < 0.1, "mean {mean} for {algorithm:?} {dtype:?}");
                    assert!(
                        (0.8..1.2).contains(&variance),
                        "variance {variance} for {algorithm:?} {dtype:?}",
                    );
                }
                DType::F64 => {
                    let values = logical::<f64>(&normal(&mut engine, algorithm, dtype, &[N]));
                    assert!(values.iter().all(|x| x.is_finite()));
                    let mean = values.iter().sum::<f64>() / N as f64;
                    let variance =
                        values.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / N as f64;
                    assert!(mean.abs() < 0.1, "mean {mean} for {algorithm:?} {dtype:?}");
                    assert!(
                        (0.8..1.2).contains(&variance),
                        "variance {variance} for {algorithm:?} {dtype:?}",
                    );
                }
                DType::C32 => {
                    let values = logical::<Complex32>(&normal(&mut engine, algorithm, dtype, &[N]));
                    assert!(
                        values.iter().all(|z| z.re.is_finite() && z.im.is_finite()),
                        "{algorithm:?} {dtype:?}",
                    );
                }
                DType::C64 => {
                    let values = logical::<Complex64>(&normal(&mut engine, algorithm, dtype, &[N]));
                    assert!(
                        values.iter().all(|z| z.re.is_finite() && z.im.is_finite()),
                        "{algorithm:?} {dtype:?}",
                    );
                }
                _ => unreachable!(),
            }
        }
    }
}

#[test]
fn integer_samples_stay_in_their_half_open_range() {
    let mut engine = serial();
    const N: usize = 1024;
    for algorithm in RngAlgorithm::ALL {
        for dtype in [DType::I32, DType::I64] {
            match dtype {
                DType::I32 => {
                    let values = logical::<i32>(&integers(
                        &mut engine,
                        algorithm,
                        dtype,
                        &[N],
                        scalar_i32(-5),
                        scalar_i32(7),
                    ));
                    assert!(
                        values.iter().all(|&v| (-5..7).contains(&v)),
                        "{algorithm:?} {dtype:?}",
                    );
                    let values = logical::<i32>(&integers(
                        &mut engine,
                        algorithm,
                        dtype,
                        &[N],
                        scalar_i32(-5),
                        scalar_i32(-4),
                    ));
                    assert!(values.iter().all(|&v| v == -5), "{algorithm:?} {dtype:?}",);
                    let values = logical::<i32>(&integers(
                        &mut engine,
                        algorithm,
                        dtype,
                        &[N],
                        scalar_i32(i32::MIN),
                        scalar_i32(i32::MAX),
                    ));
                    assert!(
                        values.iter().all(|&v| v < i32::MAX),
                        "{algorithm:?} {dtype:?}",
                    );
                }
                DType::I64 => {
                    let values = logical::<i64>(&integers(
                        &mut engine,
                        algorithm,
                        dtype,
                        &[N],
                        scalar_i64(-5),
                        scalar_i64(7),
                    ));
                    assert!(
                        values.iter().all(|&v| (-5..7).contains(&v)),
                        "{algorithm:?} {dtype:?}",
                    );
                    let values = logical::<i64>(&integers(
                        &mut engine,
                        algorithm,
                        dtype,
                        &[N],
                        scalar_i64(-5),
                        scalar_i64(-4),
                    ));
                    assert!(values.iter().all(|&v| v == -5), "{algorithm:?} {dtype:?}",);
                    let values = logical::<i64>(&integers(
                        &mut engine,
                        algorithm,
                        dtype,
                        &[N],
                        scalar_i64(i64::MIN),
                        scalar_i64(i64::MAX),
                    ));
                    assert!(
                        values.iter().all(|&v| v < i64::MAX),
                        "{algorithm:?} {dtype:?}",
                    );
                }
                _ => unreachable!(),
            }
        }
    }
}
