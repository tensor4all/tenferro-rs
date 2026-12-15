//! Deterministic host tests for the specialized `index_select` (#3109) and
//! by-value `axpby` (#3108) planners/kernels, plus guarded CUDA device tests.

use num_complex::{Complex32, Complex64};
use t4a_cuda_kernels::DType as KernelDType;
use tenferro_tensor::{
    ContractionScalar, DType, Engine as _, GatherConfig, Tensor, TensorIndexing as _, TensorRead,
    TensorView, TensorViewMut, TensorWrite,
};

use super::{
    compose_fast_kernels_source, plan_axpby_route, plan_index_select_launch,
    select_index_select_geometry, validate_flat_span, AxpbyRoute, AxpbyScalars,
    IndexSelectGeometry, IndexSelectVariant, ENTRY_AXPBY_FLAT, ENTRY_AXPBY_STRIDED,
    ENTRY_INDEX_SELECT_AXIS0, ENTRY_INDEX_SELECT_INNER,
};
use crate::cuda::structural::{coalesce_gather_view, coalesce_strided_pair};
use crate::cuda::{download_tensor, gpu_available, upload_tensor, CudaDeviceId, CudaEngine};

fn clamp_i64_index(raw: i64, dim_extent: i64) -> i64 {
    let max_start = if dim_extent > 1 { dim_extent - 1 } else { 0 };
    if raw <= 0 {
        0
    } else if raw < max_start {
        raw
    } else {
        max_start
    }
}

/// Host reference executing the exact addressing formula of `t4a_tenferro_index_select_*`.
fn simulate_index_select<T: Copy + Default>(
    operand: &[T],
    geometry: IndexSelectGeometry,
    indices: &[i64],
    indices_offset: i64,
) -> Vec<T> {
    let total = (geometry.inner * geometry.index_count * geometry.outer) as usize;
    let mut out = vec![T::default(); total];
    for o in 0..geometry.outer {
        for k in 0..geometry.index_count {
            let raw = indices[(indices_offset + k) as usize];
            let clamped = clamp_i64_index(raw, geometry.dim_extent);
            for i in 0..geometry.inner {
                let src = geometry.operand_offset
                    + i * geometry.inner_stride
                    + clamped * geometry.dim_stride
                    + o * geometry.outer_stride;
                let dst = i + geometry.inner * (k + geometry.index_count * o);
                out[dst as usize] = operand[src as usize];
            }
        }
    }
    out
}

/// Host reference executing the exact formula of `t4a_tenferro_axpby_flat` / `_strided`.
fn simulate_axpby<T>(x: &[T], y: &mut [T], alpha: T, beta: T, route: &AxpbyRoute)
where
    T: Copy + std::ops::Add<Output = T> + std::ops::Mul<Output = T>,
{
    match route {
        AxpbyRoute::Flat {
            y_offset,
            x_offset,
            len,
            ..
        } => {
            for i in 0..*len {
                let xi = (*x_offset + i) as usize;
                let yi = (*y_offset + i) as usize;
                y[yi] = alpha * x[xi] + beta * y[yi];
            }
        }
        AxpbyRoute::Strided(strided) => {
            for flat in 0..strided.len {
                let mut rest = flat;
                let mut yi = strided.y_layout.offset();
                let mut xi = strided.x_layout.offset();
                for axis in 0..strided.y_layout.rank() as usize {
                    let extent = strided.y_layout.extents()[axis];
                    let coord = rest % extent;
                    rest /= extent;
                    yi += coord * strided.y_layout.strides()[axis];
                    xi += coord * strided.x_layout.strides()[axis];
                }
                y[yi as usize] = alpha * x[xi as usize] + beta * y[yi as usize];
            }
        }
    }
}

#[test]
fn index_select_geometry_selects_rank2_axis0_and_axis1_and_rank3_middle() {
    // Rank-2 [1024, 1024] gather on axis 0 (the #3109 benchmark shape).
    let axis0_cfg = GatherConfig {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1, 1024],
    };
    let geom0 = select_index_select_geometry(&[1024, 1024], &[1, 1024], 0, &axis0_cfg, &[1024, 1])
        .expect("rank-2 axis0 gather must select index_select geometry");
    assert_eq!(
        geom0,
        IndexSelectGeometry {
            operand_offset: 0,
            inner: 1,
            inner_stride: 0,
            dim_extent: 1024,
            dim_stride: 1,
            outer: 1024,
            outer_stride: 1024,
            index_count: 1024,
        }
    );
    let launch0 = plan_index_select_launch(geom0).expect("axis0 launch config");
    assert_eq!(launch0.variant, IndexSelectVariant::Axis0);
    assert_eq!(launch0.config.block, (256, 1, 1));
    assert_eq!(launch0.config.grid, (4, 256, 1));

    // Rank-2 [6, 4] gather on axis 1 selects the Inner variant.
    let axis1_cfg = GatherConfig {
        offset_dims: vec![0],
        collapsed_slice_dims: vec![1],
        start_index_map: vec![1],
        index_vector_dim: 1,
        slice_sizes: vec![6, 1],
    };
    let geom1 = select_index_select_geometry(&[6, 4], &[1, 6], 0, &axis1_cfg, &[3])
        .expect("rank-2 axis1 gather must select index_select geometry");
    assert_eq!(geom1.inner, 6);
    assert_eq!(geom1.inner_stride, 1);
    assert_eq!(geom1.dim_extent, 4);
    assert_eq!(geom1.dim_stride, 6);
    assert_eq!(geom1.outer, 1);
    assert_eq!(geom1.index_count, 3);
    let launch1 = plan_index_select_launch(geom1).expect("axis1 launch config");
    assert_eq!(launch1.variant, IndexSelectVariant::Inner);
    assert_eq!(launch1.config.block, (8, 32, 1));
    assert_eq!(launch1.config.grid, (1, 1, 1));

    // Rank-5 compact select on axis 2 coalesces to rank-3 [inner=6, D=5, outer=12].
    let raw_extents = [2i64, 3, 5, 4, 3];
    let raw_strides = [1i64, 2, 6, 30, 120];
    let raw_cfg = GatherConfig {
        offset_dims: vec![0, 1, 3, 4],
        collapsed_slice_dims: vec![2],
        start_index_map: vec![2],
        index_vector_dim: 1,
        slice_sizes: vec![2, 3, 1, 4, 3],
    };
    let (m_ext, m_str, m_cfg) = coalesce_gather_view(&raw_extents, &raw_strides, &raw_cfg)
        .expect("rank-5 middle select coalesces to rank 3");
    let geom_mid = select_index_select_geometry(&m_ext, &m_str, 7, &m_cfg, &[4, 1])
        .expect("coalesced rank-3 middle select must choose index_select");
    assert_eq!(
        geom_mid,
        IndexSelectGeometry {
            operand_offset: 7,
            inner: 6,
            inner_stride: 1,
            dim_extent: 5,
            dim_stride: 6,
            outer: 12,
            outer_stride: 30,
            index_count: 4,
        }
    );
    let launch_mid = plan_index_select_launch(geom_mid).expect("middle launch config");
    assert_eq!(launch_mid.variant, IndexSelectVariant::Inner);
    assert_eq!(launch_mid.config.grid, (1, 1, 12));

    // Rank-1 gather selects Axis0 with outer == 1 and multi-dim batch indices flatten cleanly.
    let rank1_cfg = GatherConfig {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 0,
        slice_sizes: vec![1],
    };
    let geom_r1 = select_index_select_geometry(&[8], &[-1], 7, &rank1_cfg, &[1, 2, 3])
        .expect("rank-1 negative-stride gather with 2D batch indices");
    assert_eq!(geom_r1.inner, 1);
    assert_eq!(geom_r1.outer, 1);
    assert_eq!(geom_r1.dim_stride, -1);
    assert_eq!(geom_r1.operand_offset, 7);
    assert_eq!(geom_r1.index_count, 6);
}

#[test]
fn index_select_geometry_falls_back_to_general_gather_for_unsupported_configs() {
    // Multi-axis start_index_map must fall back.
    let multi_map = GatherConfig {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0, 1],
        start_index_map: vec![0, 1],
        index_vector_dim: 1,
        slice_sizes: vec![1, 1],
    };
    assert!(select_index_select_geometry(&[4, 4], &[1, 4], 0, &multi_map, &[2, 2]).is_none());

    // Uncollapsed indexed axis (sliding window slice_size > 1) must fall back.
    let window_gather = GatherConfig {
        offset_dims: vec![0, 1],
        collapsed_slice_dims: vec![],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![2, 3],
    };
    assert!(select_index_select_geometry(&[4, 3], &[1, 4], 0, &window_gather, &[2, 1]).is_none());

    // Non-unit index vector axis must fall back.
    let wide_vec = GatherConfig {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1, 4],
    };
    assert!(select_index_select_geometry(&[4, 4], &[1, 4], 0, &wide_vec, &[2, 2]).is_none());

    // Window axis strictly between two batch axes (batch_rank = 2, offset_dims = [1]) must fall back.
    let interleaved = GatherConfig {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 2,
        slice_sizes: vec![1, 4],
    };
    assert!(select_index_select_geometry(&[4, 4], &[1, 4], 0, &interleaved, &[2, 3]).is_none());

    // Two window axes placed adjacent before batch (unmerged because strides are non-contiguous).
    let two_before_batch = GatherConfig {
        offset_dims: vec![0, 1],
        collapsed_slice_dims: vec![2],
        start_index_map: vec![2],
        index_vector_dim: 1,
        slice_sizes: vec![2, 2, 1],
    };
    assert!(
        select_index_select_geometry(&[2, 2, 4], &[1, 5, 20], 0, &two_before_batch, &[3, 1])
            .is_none()
    );

    // Empty index batch must fall back (zero output).
    let axis0 = GatherConfig {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1, 3],
    };
    assert!(select_index_select_geometry(&[4, 3], &[1, 4], 0, &axis0, &[0, 1]).is_none());
}

#[test]
fn index_select_host_simulation_matches_exact_expected_values() {
    // Column-major [4, 3] matrix: entry (row, col) = 10 * col + row.
    let operand: Vec<f64> = vec![
        0.0, 1.0, 2.0, 3.0, // col 0
        10.0, 11.0, 12.0, 13.0, // col 1
        20.0, 21.0, 22.0, 23.0, // col 2
    ];

    // 1. Axis-0 gather with negative & oversized clamped indices and compact index offset 1.
    let indices_buf = [999i64, 2, -5, 10, 0];
    let axis0_cfg = GatherConfig {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1, 3],
    };
    let geom0 = select_index_select_geometry(&[4, 3], &[1, 4], 0, &axis0_cfg, &[4, 1])
        .expect("small axis0 gather geometry");
    let got0 = simulate_index_select(&operand, geom0, &indices_buf, 1);
    // Selected rows after clamping [2, -5, 10, 0] -> [2, 0, 3, 0] across cols 0, 1, 2.
    let expected0 = vec![
        2.0, 0.0, 3.0, 0.0, // col 0
        12.0, 10.0, 13.0, 10.0, // col 1
        22.0, 20.0, 23.0, 20.0, // col 2
    ];
    assert_eq!(got0, expected0);

    // 2. Axis-1 gather on [4, 3] with indices [2, 0] -> output [4, 2].
    let axis1_cfg = GatherConfig {
        offset_dims: vec![0],
        collapsed_slice_dims: vec![1],
        start_index_map: vec![1],
        index_vector_dim: 1,
        slice_sizes: vec![4, 1],
    };
    let geom1 = select_index_select_geometry(&[4, 3], &[1, 4], 0, &axis1_cfg, &[2, 1])
        .expect("small axis1 gather geometry");
    let got1 = simulate_index_select(&operand, geom1, &[2, 0], 0);
    let expected1 = vec![
        20.0, 21.0, 22.0, 23.0, // col 2
        0.0, 1.0, 2.0, 3.0, // col 0
    ];
    assert_eq!(got1, expected1);

    // 3. Rank-3 [2, 3, 2] middle-axis gather with indices [2, 0] -> output [2, 2, 2].
    let rank3_operand: Vec<i32> = (0..12).collect();
    let mid_cfg = GatherConfig {
        offset_dims: vec![0, 2],
        collapsed_slice_dims: vec![1],
        start_index_map: vec![1],
        index_vector_dim: 1,
        slice_sizes: vec![2, 1, 2],
    };
    let geom_mid = select_index_select_geometry(&[2, 3, 2], &[1, 2, 6], 0, &mid_cfg, &[2])
        .expect("small rank-3 middle gather geometry");
    let got_mid = simulate_index_select(&rank3_operand, geom_mid, &[2, 0], 0);
    // o=0: k=0 (slice 2 -> [4, 5]), k=1 (slice 0 -> [0, 1])
    // o=1: k=0 (slice 2 -> [10, 11]), k=1 (slice 0 -> [6, 7])
    assert_eq!(got_mid, vec![4, 5, 0, 1, 10, 11, 6, 7]);

    // 4. Negative stride on indexed axis (reversed rows of [4, 3], offset 3, stride -1).
    let geom_rev = select_index_select_geometry(&[4, 3], &[-1, 4], 3, &axis0_cfg, &[2, 1])
        .expect("reversed axis0 gather geometry");
    let got_rev = simulate_index_select(&operand, geom_rev, &[0, 3], 0);
    // Logical row 0 is physical row 3; logical row 3 is physical row 0.
    assert_eq!(got_rev, vec![3.0, 0.0, 13.0, 10.0, 23.0, 20.0]);
}

#[test]
fn axpby_route_selects_flat_for_contiguous_and_strided_for_noncontiguous() {
    // 1. Contiguous [1024, 1024] F64 (#3108 benchmark shape) coalesces to Flat with Vec2F64 grid.
    let (ext, xs, ys) = coalesce_strided_pair(&[1024, 1024], &[1, 1024], &[1, 1024]);
    let route_f64 = plan_axpby_route(
        &ext,
        &xs,
        0,
        1_048_576,
        &ys,
        0,
        1_048_576,
        KernelDType::F64,
        1_048_576,
        "test_axpby_f64",
    )
    .expect("contiguous F64 axpby route");
    match route_f64 {
        AxpbyRoute::Flat {
            y_offset,
            x_offset,
            len,
            launch,
        } => {
            assert_eq!((y_offset, x_offset, len), (0, 0, 1_048_576));
            assert_eq!(launch.grid, (2048, 1, 1));
            assert_eq!(launch.block, (256, 1, 1));
        }
        AxpbyRoute::Strided { .. } => panic!("contiguous F64 must pick Flat route"),
    }

    // 2. Contiguous F32 uses 4-wide Vec4F32 grid (1024 blocks for 1M elements).
    let route_f32 = plan_axpby_route(
        &ext,
        &xs,
        0,
        1_048_576,
        &ys,
        0,
        1_048_576,
        KernelDType::F32,
        1_048_576,
        "test_axpby_f32",
    )
    .expect("contiguous F32 axpby route");
    match route_f32 {
        AxpbyRoute::Flat { launch, .. } => assert_eq!(launch.grid, (1024, 1, 1)),
        AxpbyRoute::Strided { .. } => panic!("contiguous F32 must pick Flat route"),
    }

    // 3. Offset compact view (Krylov basis slice) and singleton [1, 1] with arbitrary strides pick Flat.
    let route_off = plan_axpby_route(
        &[2],
        &[1],
        1,
        4,
        &[1],
        1,
        4,
        KernelDType::C64,
        2,
        "test_axpby_off",
    )
    .expect("offset compact view route");
    assert!(matches!(
        route_off,
        AxpbyRoute::Flat {
            y_offset: 1,
            x_offset: 1,
            len: 2,
            ..
        }
    ));

    let route_single = plan_axpby_route(
        &[1, 1],
        &[9, 17],
        3,
        4,
        &[5, 11],
        2,
        4,
        KernelDType::F64,
        1,
        "test_axpby_single",
    )
    .expect("singleton arbitrary-stride route");
    assert!(matches!(
        route_single,
        AxpbyRoute::Flat {
            y_offset: 2,
            x_offset: 3,
            len: 1,
            ..
        }
    ));

    // 4. Strided [2, 2] destination inside [4, 3] buffer picks Strided route.
    let (s_ext, s_xs, s_ys) = coalesce_strided_pair(&[2, 2], &[1, 2], &[1, 4]);
    let route_strided = plan_axpby_route(
        &s_ext,
        &s_xs,
        0,
        4,
        &s_ys,
        5,
        12,
        KernelDType::C64,
        4,
        "test_axpby_strided",
    )
    .expect("strided destination route");
    assert!(matches!(
        route_strided,
        AxpbyRoute::Strided(ref strided) if strided.len == 4
    ));

    // 5. Broadcast source (stride 0) and reversed source (negative stride) pick Strided route.
    let route_bcast = plan_axpby_route(
        &[4],
        &[0],
        0,
        1,
        &[1],
        0,
        4,
        KernelDType::F64,
        4,
        "test_axpby_bcast",
    )
    .expect("broadcast source route");
    assert!(matches!(
        route_bcast,
        AxpbyRoute::Strided(ref strided) if strided.len == 4
    ));

    let route_rev = plan_axpby_route(
        &[4],
        &[-1],
        3,
        4,
        &[1],
        0,
        4,
        KernelDType::F64,
        4,
        "test_axpby_rev",
    )
    .expect("negative-stride source route");
    assert!(matches!(
        route_rev,
        AxpbyRoute::Strided(ref strided) if strided.len == 4
    ));

    // 6. Out-of-bounds flat span is rejected cleanly.
    assert!(validate_flat_span(3, 2, 4, "test_span_oob").is_err());
    assert!(validate_flat_span(-1, 2, 4, "test_span_neg").is_err());
}

#[test]
fn axpby_scalars_and_host_simulation_match_exact_expected_values() {
    // Verify bit-exact packing for all 4 BLAS-1 dtypes and refusal of unsupported dtypes.
    let s_f32 = AxpbyScalars::from_scalars(
        ContractionScalar::F32(-0.0_f32),
        ContractionScalar::F32(1.5_f32),
        DType::F32,
        "test_pack_f32",
    )
    .expect("pack F32 scalars");
    assert_eq!(s_f32.alpha_re_f32.to_bits(), (-0.0_f32).to_bits());
    assert_eq!(s_f32.beta_re_f32, 1.5_f32);

    let s_c64 = AxpbyScalars::from_scalars(
        ContractionScalar::C64(Complex64::new(0.75, -1.25)),
        ContractionScalar::C64(Complex64::new(-0.5, 2.0)),
        DType::C64,
        "test_pack_c64",
    )
    .expect("pack C64 scalars");
    assert_eq!(
        (
            s_c64.alpha_re_f64,
            s_c64.alpha_im_f64,
            s_c64.beta_re_f64,
            s_c64.beta_im_f64
        ),
        (0.75, -1.25, -0.5, 2.0)
    );

    assert!(AxpbyScalars::from_scalars(
        ContractionScalar::F64(1.0),
        ContractionScalar::F64(1.0),
        DType::I32,
        "test_pack_i32",
    )
    .is_err());

    // Flat F64 with odd length 5 (covers Vec2F64 + scalar tail).
    let x_f64 = [1.0_f64, -2.0, 3.0, -4.0, 5.0];
    let mut y_f64 = [10.0_f64, 20.0, 30.0, 40.0, 50.0];
    let flat_f64 = plan_axpby_route(
        &[5],
        &[1],
        0,
        5,
        &[1],
        0,
        5,
        KernelDType::F64,
        5,
        "test_sim_f64",
    )
    .expect("flat F64 len=5 route");
    simulate_axpby(&x_f64, &mut y_f64, 2.0, 0.5, &flat_f64);
    assert_eq!(y_f64, [7.0, 6.0, 21.0, 12.0, 35.0]);

    // Flat F32 with unaligned offset 1 and length 5 (covers non-16B-aligned span).
    let x_f32 = [99.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0, 98.0];
    let mut y_f32 = [77.0_f32, 2.0, 4.0, 6.0, 8.0, 10.0, 76.0];
    let flat_f32 = plan_axpby_route(
        &[5],
        &[1],
        1,
        7,
        &[1],
        1,
        7,
        KernelDType::F32,
        5,
        "test_sim_f32",
    )
    .expect("flat F32 offset=1 route");
    simulate_axpby(&x_f32, &mut y_f32, -1.0_f32, 0.25_f32, &flat_f32);
    assert_eq!(y_f32, [77.0, -0.5, -1.0, -1.5, -2.0, -2.5, 76.0]);

    // Strided C32 [2, 2] region at offset 5 with strides [1, 4] inside a [4, 3] buffer.
    let x_c32 = [
        Complex32::new(1.0, 0.0),
        Complex32::new(0.0, 1.0),
        Complex32::new(2.0, -1.0),
        Complex32::new(-1.0, 2.0),
    ];
    let sentinel = Complex32::new(100.0, -100.0);
    let mut y_c32 = [sentinel; 12];
    for &idx in &[5usize, 6, 9, 10] {
        y_c32[idx] = Complex32::new(4.0, 2.0);
    }
    let strided_c32 = plan_axpby_route(
        &[2, 2],
        &[1, 2],
        0,
        4,
        &[1, 4],
        5,
        12,
        KernelDType::C32,
        4,
        "test_sim_c32_strided",
    )
    .expect("strided C32 route");
    let alpha = Complex32::new(2.0, 0.0);
    let beta = Complex32::new(0.5, 0.0);
    simulate_axpby(&x_c32, &mut y_c32, alpha, beta, &strided_c32);
    assert_eq!(y_c32[5], Complex32::new(4.0, 1.0));
    assert_eq!(y_c32[6], Complex32::new(2.0, 3.0));
    assert_eq!(y_c32[9], Complex32::new(6.0, -1.0));
    assert_eq!(y_c32[10], Complex32::new(0.0, 5.0));
    for idx in [0usize, 1, 2, 3, 4, 7, 8, 11] {
        assert_eq!(
            y_c32[idx], sentinel,
            "surrounding element {idx} must stay untouched"
        );
    }
}

#[test]
fn fast_kernels_source_exposes_expected_symbols_and_no_std_headers() {
    let source = compose_fast_kernels_source();
    for symbol in [
        ENTRY_INDEX_SELECT_AXIS0,
        ENTRY_INDEX_SELECT_INNER,
        ENTRY_AXPBY_FLAT,
        ENTRY_AXPBY_STRIDED,
    ] {
        assert!(
            source.contains(&format!("extern \"C\" __global__ void {symbol}(")),
            "fast kernels source must export {symbol}"
        );
    }
    assert!(
        !source.contains("#include <"),
        "NVRTC fast kernels source must not depend on standard C/C++ headers"
    );
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_index_select_axis0_and_inner_match_exact_values_without_zero_fill() {
    if !gpu_available() {
        return;
    }
    let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))
        .expect("open CUDA engine for index_select test");

    // Fixed small [4, 3] F64 tensor.
    let host_operand = Tensor::from_vec_col_major(
        vec![4, 3],
        vec![
            0.0_f64, 1.0, 2.0, 3.0, // col 0
            10.0, 11.0, 12.0, 13.0, // col 1
            20.0, 21.0, 22.0, 23.0, // col 2
        ],
    )
    .expect("build small F64 operand for index_select");
    let host_indices = Tensor::from_vec_col_major(vec![4, 1], vec![2i64, -3, 9, 0])
        .expect("build clamped axis0 indices");
    let operand = upload_tensor(engine.runtime(), &host_operand)
        .expect("upload F64 operand for index_select");
    let indices =
        upload_tensor(engine.runtime(), &host_indices).expect("upload clamped axis0 indices");

    let axis0_cfg = GatherConfig {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1, 3],
    };

    // Warm compile first, then measure exact counter and zero-fill behavior.
    let warm = engine
        .gather_read(
            TensorRead::from_tensor(&operand),
            TensorRead::from_tensor(&indices),
            &axis0_cfg,
        )
        .expect("warm axis0 gather");
    let expected_axis0 = vec![
        2.0_f64, 0.0, 3.0, 0.0, // col 0
        12.0, 10.0, 13.0, 10.0, // col 1
        22.0, 20.0, 23.0, 20.0, // col 2
    ];
    assert_eq!(
        download_tensor(engine.runtime(), &warm)
            .expect("download warm axis0 gather")
            .as_slice::<f64>()
            .expect("f64 warm axis0 slice"),
        expected_axis0.as_slice()
    );

    let fast_before = engine.fast_index_selects();
    let zero_fills_before = engine
        .runtime()
        .stats()
        .expect("runtime stats before axis0 gather")
        .retirement
        .zero_fills;
    let out0 = engine
        .gather_read(
            TensorRead::from_tensor(&operand),
            TensorRead::from_tensor(&indices),
            &axis0_cfg,
        )
        .expect("second axis0 gather");
    assert_eq!(engine.fast_index_selects(), fast_before + 1);
    assert_eq!(
        engine
            .runtime()
            .stats()
            .expect("runtime stats after axis0 gather")
            .retirement
            .zero_fills,
        zero_fills_before,
        "specialized index_select must overwrite uninitialized storage without zero-fill"
    );
    assert_eq!(
        download_tensor(engine.runtime(), &out0)
            .expect("download second axis0 gather")
            .as_slice::<f64>()
            .expect("f64 second axis0 slice"),
        expected_axis0.as_slice()
    );

    // Axis-1 gather exercises the Inner variant.
    let host_idx1 =
        Tensor::from_vec_col_major(vec![2, 1], vec![2i32, 0]).expect("build axis1 i32 indices");
    let idx1 = upload_tensor(engine.runtime(), &host_idx1).expect("upload axis1 i32 indices");
    let axis1_cfg = GatherConfig {
        offset_dims: vec![0],
        collapsed_slice_dims: vec![1],
        start_index_map: vec![1],
        index_vector_dim: 1,
        slice_sizes: vec![4, 1],
    };
    let fast_before_inner = engine.fast_index_selects();
    let out1 = engine
        .gather_read(
            TensorRead::from_tensor(&operand),
            TensorRead::from_tensor(&idx1),
            &axis1_cfg,
        )
        .expect("axis1 gather");
    assert_eq!(engine.fast_index_selects(), fast_before_inner + 1);
    assert_eq!(
        download_tensor(engine.runtime(), &out1)
            .expect("download axis1 gather")
            .as_slice::<f64>()
            .expect("f64 axis1 slice"),
        &[20.0_f64, 21.0, 22.0, 23.0, 0.0, 1.0, 2.0, 3.0]
    );

    // Multi-axis start_index_map must fall back to the general gather without bumping fast_index_selects.
    let host_idx2d = Tensor::from_vec_col_major(vec![2, 2], vec![1i64, 3, 2, 0])
        .expect("build 2D general gather indices");
    let idx2d = upload_tensor(engine.runtime(), &host_idx2d).expect("upload 2D gather indices");
    let general_cfg = GatherConfig {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0, 1],
        start_index_map: vec![0, 1],
        index_vector_dim: 1,
        slice_sizes: vec![1, 1],
    };
    let fast_before_general = engine.fast_index_selects();
    let out_gen = engine
        .gather_read(
            TensorRead::from_tensor(&operand),
            TensorRead::from_tensor(&idx2d),
            &general_cfg,
        )
        .expect("general 2D gather fallback");
    assert_eq!(engine.fast_index_selects(), fast_before_general);
    assert_eq!(
        download_tensor(engine.runtime(), &out_gen)
            .expect("download general 2D gather")
            .as_slice::<f64>()
            .expect("f64 general 2D gather slice"),
        &[21.0_f64, 3.0]
    );
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_axpby_flat_and_strided_match_exact_values_with_zero_host_uploads() {
    if !gpu_available() {
        return;
    }
    let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))
        .expect("open CUDA engine for by-value axpby test");

    // 1. Contiguous odd-length F64 tensor (exercises Vec2F64 + scalar tail) with varying scalars.
    let host_x = Tensor::from_vec_col_major(vec![5], vec![1.0_f64, -2.0, 3.0, -4.0, 5.0])
        .expect("build odd F64 x for axpby");
    let host_y = Tensor::from_vec_col_major(vec![5], vec![10.0_f64, 20.0, 30.0, 40.0, 50.0])
        .expect("build odd F64 y for axpby");
    let x = upload_tensor(engine.runtime(), &host_x).expect("upload odd F64 x");
    let mut y = upload_tensor(engine.runtime(), &host_y).expect("upload odd F64 y");

    let uploads_before = engine.runtime().host_uploads();
    let flat_before = engine.fast_axpby_flat();
    engine
        .axpby_read_into_accum(
            ContractionScalar::F64(2.0),
            TensorRead::from_tensor(&x),
            ContractionScalar::F64(0.5),
            TensorWrite::from_tensor(&mut y),
        )
        .expect("first flat F64 axpby");
    // Second call with brand-new scalars still performs zero host uploads.
    engine
        .axpby_read_into_accum(
            ContractionScalar::F64(-1.0),
            TensorRead::from_tensor(&x),
            ContractionScalar::F64(1.0),
            TensorWrite::from_tensor(&mut y),
        )
        .expect("second flat F64 axpby with distinct scalars");
    assert_eq!(engine.fast_axpby_flat(), flat_before + 2);
    assert_eq!(
        engine.runtime().host_uploads(),
        uploads_before,
        "by-value flat axpby must issue zero host-to-device uploads"
    );
    assert_eq!(
        download_tensor(engine.runtime(), &y)
            .expect("download odd F64 axpby result")
            .as_slice::<f64>()
            .expect("f64 odd axpby slice"),
        &[6.0_f64, 8.0, 18.0, 16.0, 30.0]
    );

    // 2. Strided [2, 2] destination inside a [4, 3] F32 buffer with zero host uploads.
    let host_sx = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f32, 2.0, 3.0, 4.0])
        .expect("build strided F32 x");
    let host_sy = Tensor::from_vec_col_major(vec![4, 3], vec![10.0_f32; 12])
        .expect("build strided F32 destination");
    let sx = upload_tensor(engine.runtime(), &host_sx).expect("upload strided F32 x");
    let mut sy = upload_tensor(engine.runtime(), &host_sy).expect("upload strided F32 destination");

    let uploads_before_strided = engine.runtime().host_uploads();
    let strided_before = engine.fast_axpby_strided();
    {
        let sy_typed = sy
            .as_typed_mut::<f32>()
            .expect("strided F32 destination typed view");
        let sy_region = sy_typed
            .backend_region_view_mut(vec![2, 2], vec![1, 4], 5)
            .expect("strided F32 [2, 2] mutable region");
        engine
            .axpby_read_into_accum(
                ContractionScalar::F32(2.0),
                TensorRead::from_tensor(&sx),
                ContractionScalar::F32(0.5),
                TensorWrite::from_view(TensorViewMut::F32(sy_region)),
            )
            .expect("strided F32 axpby");
    }
    assert_eq!(engine.fast_axpby_strided(), strided_before + 1);
    assert_eq!(
        engine.runtime().host_uploads(),
        uploads_before_strided,
        "by-value strided axpby must issue zero host-to-device uploads"
    );
    let mut expected_sy = vec![10.0_f32; 12];
    expected_sy[5] = 7.0;
    expected_sy[6] = 9.0;
    expected_sy[9] = 11.0;
    expected_sy[10] = 13.0;
    assert_eq!(
        download_tensor(engine.runtime(), &sy)
            .expect("download strided F32 result")
            .as_slice::<f32>()
            .expect("f32 strided result slice"),
        expected_sy.as_slice()
    );

    // 3. Offset compact C64 view exercises unaligned flat path with zero host uploads.
    let host_cx = Tensor::from_vec_col_major(
        vec![4],
        vec![
            Complex64::new(99.0, 0.0),
            Complex64::new(1.0, 2.0),
            Complex64::new(-3.0, 4.0),
            Complex64::new(98.0, 0.0),
        ],
    )
    .expect("build offset C64 x");
    let host_cy = Tensor::from_vec_col_major(
        vec![4],
        vec![
            Complex64::new(97.0, 0.0),
            Complex64::new(5.0, -1.0),
            Complex64::new(2.0, 3.0),
            Complex64::new(96.0, 0.0),
        ],
    )
    .expect("build offset C64 y");
    let cx = upload_tensor(engine.runtime(), &host_cx).expect("upload offset C64 x");
    let mut cy = upload_tensor(engine.runtime(), &host_cy).expect("upload offset C64 y");
    let uploads_before_c64 = engine.runtime().host_uploads();
    let flat_before_c64 = engine.fast_axpby_flat();
    {
        let cx_view = cx
            .as_typed::<Complex64>()
            .expect("offset C64 x typed")
            .backend_region_view(vec![2], vec![1], 1)
            .expect("offset C64 x compact view");
        let cy_view = cy
            .as_typed_mut::<Complex64>()
            .expect("offset C64 y typed mut")
            .backend_region_view_mut(vec![2], vec![1], 1)
            .expect("offset C64 y compact view mut");
        engine
            .axpby_read_into_accum(
                ContractionScalar::C64(Complex64::new(2.0, 0.0)),
                TensorRead::from_view(TensorView::C64(cx_view)),
                ContractionScalar::C64(Complex64::new(0.5, 0.0)),
                TensorWrite::from_view(TensorViewMut::C64(cy_view)),
            )
            .expect("offset compact C64 axpby");
    }
    assert_eq!(engine.fast_axpby_flat(), flat_before_c64 + 1);
    assert_eq!(engine.runtime().host_uploads(), uploads_before_c64);
    assert_eq!(
        download_tensor(engine.runtime(), &cy)
            .expect("download offset C64 result")
            .as_slice::<Complex64>()
            .expect("c64 offset result slice"),
        &[
            Complex64::new(97.0, 0.0),
            Complex64::new(4.5, 3.5),
            Complex64::new(-5.0, 9.5),
            Complex64::new(96.0, 0.0),
        ]
    );
}
