//! Specialized CUDA kernels for single-axis `gather` (`index_select`, #3109) and
//! by-value scalar `axpby` (#3108).
//!
//! Both families compile into one small NVRTC module composed on top of
//! [`t4a_cuda_kernels::source::ABI_HEADER`] with `--fmad=false` and live on
//! [`CudaEngine`](super::CudaEngine) for its lifetime (one artifact, four bound
//! entry points; fixed capacity, dropped with the engine, matching
//! [`PreparedDispatchers`](crate::cuda::dispatch::PreparedDispatchers) and
//! [`FusedActivationKernels`](super::activation::FusedActivationKernels)).
//!
//! - **Single-axis `index_select` (#3109)**: after [`super::coalesce_gather_view`]
//!   merges contiguous free window axes, a single-axis collapsed gather has
//!   logical output `[inner, K, outer]` and operand `[inner, D, outer]`. Two
//!   specialized entries eliminate the general gather's 64-bit per-axis integer
//!   divisions, runtime rank loops, and repeated index loads:
//!   - `t4a_tenferro_index_select_axis0` (`inner == 1`): 2D `(k, o)` launch;
//!     each thread loads `indices[k]` once and streams coalesced writes along `k`.
//!   - `t4a_tenferro_index_select_inner` (`inner > 1`): 3D `(i, k, o)` launch;
//!     adjacent threads along `x` copy contiguous inner runs with coalesced reads
//!     and writes.
//!   - Every other gather configuration falls back to `t4a_cuda_gather`.
//! - **By-value `axpby` (#3108)**: passes `alpha` and `beta` by value in a
//!   48-byte `#[repr(C)]` kernel argument struct, eliminating the per-call
//!   host-to-device coefficient upload and staging retirement on every call:
//!   - `t4a_tenferro_axpby_flat`: contiguous spans (including offset compact
//!     views and coalesced multi-dimensional tensors) use a flat vectorized path
//!     (`Vec2F64` / `Vec4F32` 128-bit loads/stores when 16-byte aligned, with
//!     scalar tail and unaligned fallback).
//!   - `t4a_tenferro_axpby_strided`: non-contiguous layouts (after
//!     [`super::coalesce_strided_pair`]) decode coordinates with narrow 32-bit
//!     quotients when `len <= i32::MAX` and still pass `alpha`/`beta` by value.

use std::sync::Arc;

use t4a_cuda_kernels::{
    plan_combined_strided, CLayout, DType as KernelDType, Layout, StridedOp, FLAT_BLOCK,
    MAX_GRID_X, MAX_GRID_YZ,
};
use t4a_cuda_runtime::{
    Arg, Artifact, BoundFunction, Buffer, CompileRequest, LaunchConfig, OutputKind, UninitBuffer,
};
use tenferro_tensor::{ContractionScalar, DType, GatherConfig};

use crate::cuda::dispatch::pod_arg;
use crate::cuda::launch::layout_arg;
use crate::cuda::runtime::CudaRuntime;

const MODULE_NAME: &str = "tenferro_fast_kernels";
const ENTRY_INDEX_SELECT_AXIS0: &str = "t4a_tenferro_index_select_axis0";
const ENTRY_INDEX_SELECT_INNER: &str = "t4a_tenferro_index_select_inner";
const ENTRY_AXPBY_FLAT: &str = "t4a_tenferro_axpby_flat";
const ENTRY_AXPBY_STRIDED: &str = "t4a_tenferro_axpby_strided";

/// NVRTC options for the specialized module: disable FMA contraction so the
/// by-value `axpby` entries preserve host IEEE-754 rounding order.
const COMPILE_OPTIONS: &[&str] = &["--fmad=false"];

/// Target column count per thread on `index_select_axis0` when the grid is wide
/// enough to saturate the device while amortizing the index load.
const AXIS0_COLS_PER_THREAD: u64 = 4;
const AXIS0_SATURATION_BLOCKS: u64 = 4096;

/// By-value `alpha` and `beta` coefficients passed directly in the kernel
/// parameter bank (no device buffer upload).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct AxpbyScalars {
    pub(super) alpha_re_f64: f64,
    pub(super) alpha_im_f64: f64,
    pub(super) beta_re_f64: f64,
    pub(super) beta_im_f64: f64,
    pub(super) alpha_re_f32: f32,
    pub(super) alpha_im_f32: f32,
    pub(super) beta_re_f32: f32,
    pub(super) beta_im_f32: f32,
}

const _: () =
    assert!(std::mem::size_of::<AxpbyScalars>() == 48 && std::mem::align_of::<AxpbyScalars>() == 8);

impl AxpbyScalars {
    /// Pack validated `(alpha, beta)` scalars for `dtype` without precision loss.
    pub(super) fn from_scalars(
        alpha: ContractionScalar,
        beta: ContractionScalar,
        dtype: DType,
        op: &'static str,
    ) -> crate::Result<Self> {
        let mut packed = Self {
            alpha_re_f64: 0.0,
            alpha_im_f64: 0.0,
            beta_re_f64: 0.0,
            beta_im_f64: 0.0,
            alpha_re_f32: 0.0,
            alpha_im_f32: 0.0,
            beta_re_f32: 0.0,
            beta_im_f32: 0.0,
        };
        match (dtype, alpha, beta) {
            (DType::F32, ContractionScalar::F32(a), ContractionScalar::F32(b)) => {
                packed.alpha_re_f32 = a;
                packed.beta_re_f32 = b;
            }
            (DType::F64, ContractionScalar::F64(a), ContractionScalar::F64(b)) => {
                packed.alpha_re_f64 = a;
                packed.beta_re_f64 = b;
            }
            (DType::C32, ContractionScalar::C32(a), ContractionScalar::C32(b)) => {
                packed.alpha_re_f32 = a.re;
                packed.alpha_im_f32 = a.im;
                packed.beta_re_f32 = b.re;
                packed.beta_im_f32 = b.im;
            }
            (DType::C64, ContractionScalar::C64(a), ContractionScalar::C64(b)) => {
                packed.alpha_re_f64 = a.re;
                packed.alpha_im_f64 = a.im;
                packed.beta_re_f64 = b.re;
                packed.beta_im_f64 = b.im;
            }
            (other, _, _) => {
                return Err(crate::Error::unsupported(
                    op,
                    format!("no fused update for {other:?}"),
                ));
            }
        }
        Ok(packed)
    }
}

/// Logical geometry of a single-axis collapsed `gather` (`index_select`) whose
/// output is compact `[inner, index_count, outer]` in column-major order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IndexSelectGeometry {
    pub(super) operand_offset: i64,
    pub(super) inner: i64,
    pub(super) inner_stride: i64,
    pub(super) dim_extent: i64,
    pub(super) dim_stride: i64,
    pub(super) outer: i64,
    pub(super) outer_stride: i64,
    pub(super) index_count: i64,
}

/// Specialized entry chosen for an [`IndexSelectGeometry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IndexSelectVariant {
    /// `inner == 1`: 2D `(k, o)` launch; writes coalesced along `k`.
    Axis0,
    /// `inner > 1`: 3D `(i, k, o)` launch; reads and writes coalesced along `i`.
    Inner,
}

/// Planned launch for the specialized `index_select` fast path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IndexSelectLaunch {
    pub(super) variant: IndexSelectVariant,
    pub(super) config: LaunchConfig,
}

/// Payload for the strided `axpby` route (boxed inside [`AxpbyRoute`] to keep the enum small).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct StridedAxpbyRoute {
    pub(super) y_layout: Layout,
    pub(super) x_layout: Layout,
    pub(super) len: i64,
    pub(super) launch: LaunchConfig,
}

/// Route selected for `axpby_read_into_accum` after coalescing shared contiguous axes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum AxpbyRoute {
    /// Both `x` and `y` are contiguous spans of `len` elements at nonnegative offsets.
    Flat {
        y_offset: i64,
        x_offset: i64,
        len: i64,
        launch: LaunchConfig,
    },
    /// At least one operand is strided; uses coalesced by-value `CLayout`s and by-value scalars.
    Strided(Box<StridedAxpbyRoute>),
}

/// Recognize a single-axis collapsed `gather` (`index_select`) over a
/// post-coalescing operand view, or return `None` to keep the general gather.
///
/// The recognized layout has:
/// - exactly one collapsed axis, which is also the sole `start_index_map` axis
///   with `slice_sizes[axis] == 1`;
/// - `start_indices` contributing one index scalar per batch coordinate
///   (`index_vector_dim == indices_shape.len()` or `indices_shape[index_vector_dim] == 1`),
///   so compact batch indices flatten linearly to `0..index_count`;
/// - 0, 1, or 2 remaining window axes sitting strictly before (`offset_dims[0] == 0`)
///   and/or strictly after (`offset_dims[..] == batch_rank [+ 1]`) the batch block,
///   with positive slice extents within the operand extents;
/// - a positive output element count matching `inner * index_count * outer`.
pub(super) fn select_index_select_geometry(
    extents: &[i64],
    strides: &[i64],
    operand_offset: i64,
    config: &GatherConfig,
    indices_shape: &[usize],
) -> Option<IndexSelectGeometry> {
    let rank = extents.len();
    if rank == 0 || strides.len() != rank || config.slice_sizes.len() != rank {
        return None;
    }
    if config.collapsed_slice_dims.len() != 1 || config.start_index_map.len() != 1 {
        return None;
    }
    let axis = config.collapsed_slice_dims[0];
    if axis >= rank || config.start_index_map[0] != axis || config.slice_sizes[axis] != 1 {
        return None;
    }
    let dim_extent = extents[axis];
    if dim_extent <= 0 {
        return None;
    }
    let dim_stride = strides[axis];

    // Verify `start_indices` has a single scalar per batch position so compact
    // column-major storage aligns 1:1 with the flat batch coordinate `k`.
    let indices_rank = indices_shape.len();
    let batch_rank = if config.index_vector_dim == indices_rank {
        indices_rank
    } else if config.index_vector_dim < indices_rank && indices_shape[config.index_vector_dim] == 1
    {
        indices_rank - 1
    } else {
        return None;
    };

    let mut index_count = 1i64;
    for (idx_axis, &extent) in indices_shape.iter().enumerate() {
        if idx_axis == config.index_vector_dim {
            continue;
        }
        let extent = i64::try_from(extent).ok()?;
        if extent <= 0 {
            return None;
        }
        index_count = index_count.checked_mul(extent)?;
    }

    let window_axes: Vec<usize> = (0..rank).filter(|&a| a != axis).collect();
    if window_axes.len() != config.offset_dims.len() || window_axes.len() > 2 {
        return None;
    }
    for &w in &window_axes {
        let slice = i64::try_from(config.slice_sizes[w]).ok()?;
        if slice <= 0 || slice > extents[w] {
            return None;
        }
    }

    let (inner, inner_stride, outer, outer_stride) = match window_axes.as_slice() {
        [] => (1, 0, 1, 0),
        [w0] => {
            let out0 = config.offset_dims[0];
            let slice0 = i64::try_from(config.slice_sizes[*w0]).ok()?;
            if out0 == 0 {
                (slice0, strides[*w0], 1, 0)
            } else if out0 == batch_rank {
                (1, 0, slice0, strides[*w0])
            } else {
                return None;
            }
        }
        [w0, w1] => {
            if config.offset_dims[0] != 0 || config.offset_dims[1] != batch_rank.checked_add(1)? {
                return None;
            }
            let slice0 = i64::try_from(config.slice_sizes[*w0]).ok()?;
            let slice1 = i64::try_from(config.slice_sizes[*w1]).ok()?;
            (slice0, strides[*w0], slice1, strides[*w1])
        }
        _ => return None,
    };

    // Guard total output count against overflow before planning launch grids.
    let _out_count = inner.checked_mul(index_count)?.checked_mul(outer)?;

    Some(IndexSelectGeometry {
        operand_offset,
        inner,
        inner_stride,
        dim_extent,
        dim_stride,
        outer,
        outer_stride,
        index_count,
    })
}

/// Choose a power-of-two `block.x` in `1..=256` sized to `extent`, paired with
/// `block.y = 256 / block.x` so every block runs 256 threads without wasting
/// lanes when `extent` is small.
fn adaptive_block_2d(extent: u64) -> (u32, u32) {
    let bx = if extent <= 1 {
        1
    } else if extent <= 2 {
        2
    } else if extent <= 4 {
        4
    } else if extent <= 8 {
        8
    } else if extent <= 16 {
        16
    } else if extent <= 32 {
        32
    } else if extent <= 64 {
        64
    } else if extent <= 128 {
        128
    } else {
        FLAT_BLOCK
    };
    (bx, FLAT_BLOCK / bx)
}

fn ceil_div_u64(n: u64, d: u64) -> u64 {
    debug_assert!(d > 0);
    n.saturating_add(d - 1) / d
}

/// Compute the specialized `LaunchConfig` for `geometry`, or `None` if `grid.x`
/// would exceed `MAX_GRID_X` (caller falls back to the general gather).
pub(super) fn plan_index_select_launch(geometry: IndexSelectGeometry) -> Option<IndexSelectLaunch> {
    if geometry.inner <= 0 || geometry.index_count <= 0 || geometry.outer <= 0 {
        return None;
    }
    let inner = u64::try_from(geometry.inner).ok()?;
    let index_count = u64::try_from(geometry.index_count).ok()?;
    let outer = u64::try_from(geometry.outer).ok()?;

    if inner == 1 {
        let (bx, by) = adaptive_block_2d(index_count);
        let grid_x = ceil_div_u64(index_count, u64::from(bx));
        if grid_x == 0 || grid_x > u64::from(MAX_GRID_X) {
            return None;
        }
        let max_y = ceil_div_u64(outer, u64::from(by)).min(u64::from(MAX_GRID_YZ));
        // Amortize the per-thread `indices[k]` load across `AXIS0_COLS_PER_THREAD`
        // columns whenever the grid still has ample blocks to saturate the GPU.
        let grid_y = if grid_x.saturating_mul(max_y) >= AXIS0_SATURATION_BLOCKS
            && max_y >= AXIS0_COLS_PER_THREAD
        {
            ceil_div_u64(max_y, AXIS0_COLS_PER_THREAD).max(1)
        } else {
            max_y.max(1)
        };
        return Some(IndexSelectLaunch {
            variant: IndexSelectVariant::Axis0,
            config: LaunchConfig {
                grid: (grid_x as u32, grid_y as u32, 1),
                block: (bx, by, 1),
                shared_bytes: 0,
            },
        });
    }

    let (bx, by) = adaptive_block_2d(inner);
    let grid_x = ceil_div_u64(inner, u64::from(bx));
    if grid_x == 0 || grid_x > u64::from(MAX_GRID_X) {
        return None;
    }
    let grid_y = ceil_div_u64(index_count, u64::from(by))
        .min(u64::from(MAX_GRID_YZ))
        .max(1);
    let grid_z = outer.min(u64::from(MAX_GRID_YZ)).max(1);
    Some(IndexSelectLaunch {
        variant: IndexSelectVariant::Inner,
        config: LaunchConfig {
            grid: (grid_x as u32, grid_y as u32, grid_z as u32),
            block: (bx, by, 1),
            shared_bytes: 0,
        },
    })
}

/// Validate a contiguous span `[offset, offset + len)` against `alloc_len`.
pub(super) fn validate_flat_span(
    offset: i64,
    len: i64,
    alloc_len: i64,
    op: &'static str,
) -> crate::Result<()> {
    if offset < 0 || len < 0 || alloc_len < 0 {
        return Err(crate::Error::runtime_state(
            op,
            "operand offset or length is negative",
        ));
    }
    let Some(end) = offset.checked_add(len) else {
        return Err(crate::Error::runtime_state(
            op,
            "operand offset plus length overflows i64",
        ));
    };
    if end > alloc_len {
        return Err(crate::Error::runtime_state(
            op,
            format!("operand span {offset}..{end} exceeds allocation length {alloc_len}"),
        ));
    }
    Ok(())
}

/// Launch configuration for a flat `axpby` over `len >= 1` elements.
///
/// `F64` uses 2-wide (`Vec2F64`) and `F32` uses 4-wide (`Vec4F32`) 128-bit
/// vectorized passes when both pointers are 16-byte aligned; grid sizing uses
/// `ceil_div(len, vec_width)` capped at `MAX_GRID_X` so every element is covered
/// by the grid-stride loop whether aligned or not.
pub(super) fn plan_axpby_flat_launch(dtype: KernelDType, len: i64) -> Option<LaunchConfig> {
    if len <= 0 {
        return None;
    }
    let len_u64 = u64::try_from(len).ok()?;
    let vec_width: u64 = match dtype {
        KernelDType::F32 => 4,
        KernelDType::F64 => 2,
        KernelDType::C32 | KernelDType::C64 => 1,
        _ => return None,
    };
    let work = ceil_div_u64(len_u64, vec_width);
    let grid_x = ceil_div_u64(work, u64::from(FLAT_BLOCK))
        .min(u64::from(MAX_GRID_X))
        .max(1);
    Some(LaunchConfig::new(grid_x as u32, FLAT_BLOCK))
}

/// Plan the `axpby_read_into_accum` execution route from coalesced extents and
/// strides of `(x, y)` (for non-empty `len > 0`).
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_axpby_route(
    merged_extents: &[i64],
    merged_x_strides: &[i64],
    x_offset: i64,
    x_alloc_len: i64,
    merged_y_strides: &[i64],
    y_offset: i64,
    y_alloc_len: i64,
    dtype: KernelDType,
    len: i64,
    op: &'static str,
) -> crate::Result<AxpbyRoute> {
    let is_flat = len == 1
        || (merged_extents.len() == 1
            && merged_x_strides.len() == 1
            && merged_y_strides.len() == 1
            && merged_extents[0] == len
            && merged_x_strides[0] == 1
            && merged_y_strides[0] == 1);

    if is_flat && x_offset >= 0 && y_offset >= 0 {
        validate_flat_span(x_offset, len, x_alloc_len, op)?;
        validate_flat_span(y_offset, len, y_alloc_len, op)?;
        let launch = plan_axpby_flat_launch(dtype, len).ok_or_else(|| {
            crate::Error::unsupported(op, format!("no flat axpby launch for {dtype:?}"))
        })?;
        return Ok(AxpbyRoute::Flat {
            y_offset,
            x_offset,
            len,
            launch,
        });
    }

    let x_layout = Layout::new(merged_extents, merged_x_strides, x_offset)
        .map_err(|error| crate::Error::runtime_state_source(op, error))?;
    let y_layout = Layout::new(merged_extents, merged_y_strides, y_offset)
        .map_err(|error| crate::Error::runtime_state_source(op, error))?;
    // Reuse the catalogue's planner to prove rank, extents, dtype, and full
    // reachable-span bounds for both allocations before launching.
    let _plan = plan_combined_strided(
        StridedOp::Axpby,
        dtype,
        &y_layout,
        y_alloc_len,
        &x_layout,
        x_alloc_len,
        &y_layout,
        y_alloc_len,
    )
    .map_err(|error| crate::Error::runtime_state_source(op, error))?;
    let len_u64 = u64::try_from(len)
        .map_err(|_| crate::Error::runtime_state(op, "element count must be nonnegative"))?;
    let grid_x = ceil_div_u64(len_u64, u64::from(FLAT_BLOCK))
        .min(u64::from(MAX_GRID_X))
        .max(1);
    Ok(AxpbyRoute::Strided(Box::new(StridedAxpbyRoute {
        y_layout,
        x_layout,
        len,
        launch: LaunchConfig::new(grid_x as u32, FLAT_BLOCK),
    })))
}

/// Complete NVRTC translation unit for the specialized `index_select` and
/// by-value `axpby` entries, built on [`t4a_cuda_kernels::source::ABI_HEADER`].
pub(super) fn compose_fast_kernels_source() -> String {
    let header = t4a_cuda_kernels::source::ABI_HEADER;
    let mut source = String::with_capacity(header.len() + FAST_KERNELS_BODY.len() + 2);
    source.push_str(header);
    source.push('\n');
    source.push_str(FAST_KERNELS_BODY);
    source
}

const FAST_KERNELS_BODY: &str = r#"
// Specialized single-axis index_select (#3109) and by-value axpby (#3108).

typedef struct {
  double alpha_re_f64;
  double alpha_im_f64;
  double beta_re_f64;
  double beta_im_f64;
  float alpha_re_f32;
  float alpha_im_f32;
  float beta_re_f32;
  float beta_im_f32;
} t4a_tenferro_axpby_scalars;

static_assert(sizeof(t4a_tenferro_axpby_scalars) == 48,
              "t4a_tenferro_axpby_scalars size");
static_assert(alignof(t4a_tenferro_axpby_scalars) == 8,
              "t4a_tenferro_axpby_scalars alignment");

struct alignas(16) t4a_tenferro_vec2_f64 {
  double x;
  double y;
};
static_assert(sizeof(t4a_tenferro_vec2_f64) == 16 &&
                  alignof(t4a_tenferro_vec2_f64) == 16,
              "t4a_tenferro_vec2_f64 layout");

struct alignas(16) t4a_tenferro_vec4_f32 {
  float x;
  float y;
  float z;
  float w;
};
static_assert(sizeof(t4a_tenferro_vec4_f32) == 16 &&
                  alignof(t4a_tenferro_vec4_f32) == 16,
              "t4a_tenferro_vec4_f32 layout");

namespace {

template <typename I>
__device__ __forceinline__ long long clamp_select_index(I start, long long dim_extent) {
  const long long max_start = dim_extent > 1 ? dim_extent - 1 : 0;
  if (!(start > static_cast<I>(0))) {
    return 0;
  }
  const unsigned long long raw = t4a_cuda_index_to_u64<I>(start);
  return raw < static_cast<unsigned long long>(max_start) ? static_cast<long long>(raw)
                                                          : max_start;
}

__device__ __forceinline__ long long load_clamped_index(const void* indices_ptr,
                                                        int index_dtype,
                                                        long long index_offset,
                                                        long long dim_extent) {
  switch (index_dtype) {
    case T4A_CUDA_I32:
      return clamp_select_index<int>(static_cast<const int*>(indices_ptr)[index_offset],
                                     dim_extent);
    case T4A_CUDA_I64:
      return clamp_select_index<long long>(
          static_cast<const long long*>(indices_ptr)[index_offset], dim_extent);
    case T4A_CUDA_F32:
      return clamp_select_index<float>(static_cast<const float*>(indices_ptr)[index_offset],
                                       dim_extent);
    case T4A_CUDA_F64:
      return clamp_select_index<double>(static_cast<const double*>(indices_ptr)[index_offset],
                                        dim_extent);
    default:
      return 0;
  }
}

template <typename T>
__device__ __forceinline__ void index_select_axis0_copy(void* out_ptr,
                                                        const void* operand_ptr,
                                                        long long k,
                                                        long long src_base,
                                                        long long outer,
                                                        long long outer_stride,
                                                        long long index_count,
                                                        long long o_start,
                                                        long long o_step) {
  const T* operand = static_cast<const T*>(operand_ptr);
  T* out = static_cast<T*>(out_ptr);
  for (long long o = o_start; o < outer; o += o_step) {
    out[k + o * index_count] = operand[src_base + o * outer_stride];
  }
}

template <typename T>
__device__ __forceinline__ void index_select_inner_copy(void* out_ptr,
                                                        const void* operand_ptr,
                                                        const void* indices_ptr,
                                                        int index_dtype,
                                                        long long i,
                                                        long long src_inner_off,
                                                        long long indices_offset,
                                                        long long inner,
                                                        long long dim_extent,
                                                        long long dim_stride,
                                                        long long outer,
                                                        long long outer_stride,
                                                        long long index_count,
                                                        long long k_start,
                                                        long long k_step,
                                                        long long o_start,
                                                        long long o_step) {
  const T* operand = static_cast<const T*>(operand_ptr);
  T* out = static_cast<T*>(out_ptr);
  const long long out_outer_stride = inner * index_count;
  for (long long k = k_start; k < index_count; k += k_step) {
    const long long clamped =
        load_clamped_index(indices_ptr, index_dtype, indices_offset + k, dim_extent);
    const long long src_ik = src_inner_off + clamped * dim_stride;
    const long long dst_ik = i + k * inner;
    for (long long o = o_start; o < outer; o += o_step) {
      out[dst_ik + o * out_outer_stride] = operand[src_ik + o * outer_stride];
    }
  }
}

template <typename T>
__device__ __forceinline__ T axpby_eval(T alpha, T x_val, T beta, T y_val) {
  return t4a_cuda_add<T>(t4a_cuda_mul<T>(alpha, x_val), t4a_cuda_mul<T>(beta, y_val));
}

template <typename T>
__device__ __forceinline__ void axpby_strided_body(void* y_ptr,
                                                   const void* x_ptr,
                                                   const t4a_cuda_layout& y_layout,
                                                   const t4a_cuda_layout& x_layout,
                                                   T alpha,
                                                   T beta,
                                                   long long len) {
  const bool narrow = len >= 0 && len <= 0x7fffffffLL;
  const long long start = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long step = static_cast<long long>(gridDim.x) * blockDim.x;
  T* y = static_cast<T*>(y_ptr);
  const T* x = static_cast<const T*>(x_ptr);
  for (long long flat = start; flat < len; flat += step) {
    long long y_index = y_layout.offset;
    long long x_index = x_layout.offset;
    if (narrow) {
      unsigned int rest = static_cast<unsigned int>(flat);
      for (int axis = 0; axis < y_layout.rank; ++axis) {
        const unsigned int extent = static_cast<unsigned int>(y_layout.extents[axis]);
        const unsigned int coordinate = rest % extent;
        rest /= extent;
        y_index += static_cast<long long>(coordinate) * y_layout.strides[axis];
        x_index += static_cast<long long>(coordinate) * x_layout.strides[axis];
      }
    } else {
      long long rest = flat;
      for (int axis = 0; axis < y_layout.rank; ++axis) {
        const long long extent = y_layout.extents[axis];
        const long long coordinate = rest % extent;
        rest /= extent;
        y_index += coordinate * y_layout.strides[axis];
        x_index += coordinate * x_layout.strides[axis];
      }
    }
    y[y_index] = axpby_eval<T>(alpha, x[x_index], beta, y[y_index]);
  }
}

}  // namespace

extern "C" __global__ void t4a_tenferro_index_select_axis0(
    void* out_ptr,
    const void* operand_ptr,
    const void* indices_ptr,
    int dtype,
    int index_dtype,
    long long operand_offset,
    long long indices_offset,
    long long dim_extent,
    long long dim_stride,
    long long outer,
    long long outer_stride,
    long long index_count) {
  const long long k = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= index_count) {
    return;
  }
  const long long clamped =
      load_clamped_index(indices_ptr, index_dtype, indices_offset + k, dim_extent);
  const long long src_base = operand_offset + clamped * dim_stride;
  const long long o_start = static_cast<long long>(blockIdx.y) * blockDim.y + threadIdx.y;
  const long long o_step = static_cast<long long>(gridDim.y) * blockDim.y;
  switch (dtype) {
    case T4A_CUDA_BOOL:
      index_select_axis0_copy<unsigned char>(out_ptr, operand_ptr, k, src_base, outer,
                                             outer_stride, index_count, o_start, o_step);
      break;
    case T4A_CUDA_F32:
    case T4A_CUDA_I32:
      index_select_axis0_copy<unsigned int>(out_ptr, operand_ptr, k, src_base, outer,
                                            outer_stride, index_count, o_start, o_step);
      break;
    case T4A_CUDA_F64:
    case T4A_CUDA_I64:
      index_select_axis0_copy<unsigned long long>(out_ptr, operand_ptr, k, src_base, outer,
                                                  outer_stride, index_count, o_start, o_step);
      break;
    case T4A_CUDA_C32:
      index_select_axis0_copy<t4a_cuda_c32>(out_ptr, operand_ptr, k, src_base, outer,
                                            outer_stride, index_count, o_start, o_step);
      break;
    case T4A_CUDA_C64:
      index_select_axis0_copy<t4a_cuda_c64>(out_ptr, operand_ptr, k, src_base, outer,
                                            outer_stride, index_count, o_start, o_step);
      break;
    default:
      break;
  }
}

extern "C" __global__ void t4a_tenferro_index_select_inner(
    void* out_ptr,
    const void* operand_ptr,
    const void* indices_ptr,
    int dtype,
    int index_dtype,
    long long operand_offset,
    long long indices_offset,
    long long inner,
    long long inner_stride,
    long long dim_extent,
    long long dim_stride,
    long long outer,
    long long outer_stride,
    long long index_count) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= inner) {
    return;
  }
  const long long src_inner_off = operand_offset + i * inner_stride;
  const long long k_start = static_cast<long long>(blockIdx.y) * blockDim.y + threadIdx.y;
  const long long k_step = static_cast<long long>(gridDim.y) * blockDim.y;
  const long long o_start = static_cast<long long>(blockIdx.z);
  const long long o_step = static_cast<long long>(gridDim.z);
  switch (dtype) {
    case T4A_CUDA_BOOL:
      index_select_inner_copy<unsigned char>(out_ptr, operand_ptr, indices_ptr, index_dtype, i,
                                             src_inner_off, indices_offset, inner, dim_extent,
                                             dim_stride, outer, outer_stride, index_count,
                                             k_start, k_step, o_start, o_step);
      break;
    case T4A_CUDA_F32:
    case T4A_CUDA_I32:
      index_select_inner_copy<unsigned int>(out_ptr, operand_ptr, indices_ptr, index_dtype, i,
                                            src_inner_off, indices_offset, inner, dim_extent,
                                            dim_stride, outer, outer_stride, index_count,
                                            k_start, k_step, o_start, o_step);
      break;
    case T4A_CUDA_F64:
    case T4A_CUDA_I64:
      index_select_inner_copy<unsigned long long>(out_ptr, operand_ptr, indices_ptr, index_dtype,
                                                  i, src_inner_off, indices_offset, inner,
                                                  dim_extent, dim_stride, outer, outer_stride,
                                                  index_count, k_start, k_step, o_start, o_step);
      break;
    case T4A_CUDA_C32:
      index_select_inner_copy<t4a_cuda_c32>(out_ptr, operand_ptr, indices_ptr, index_dtype, i,
                                            src_inner_off, indices_offset, inner, dim_extent,
                                            dim_stride, outer, outer_stride, index_count,
                                            k_start, k_step, o_start, o_step);
      break;
    case T4A_CUDA_C64:
      index_select_inner_copy<t4a_cuda_c64>(out_ptr, operand_ptr, indices_ptr, index_dtype, i,
                                            src_inner_off, indices_offset, inner, dim_extent,
                                            dim_stride, outer, outer_stride, index_count,
                                            k_start, k_step, o_start, o_step);
      break;
    default:
      break;
  }
}

extern "C" __global__ void t4a_tenferro_axpby_flat(
    void* y_ptr,
    const void* x_ptr,
    long long y_offset,
    long long x_offset,
    t4a_tenferro_axpby_scalars scalars,
    int dtype,
    long long len) {
  const long long tid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  switch (dtype) {
    case T4A_CUDA_F64: {
      double* y = static_cast<double*>(y_ptr) + y_offset;
      const double* x = static_cast<const double*>(x_ptr) + x_offset;
      const double alpha = scalars.alpha_re_f64;
      const double beta = scalars.beta_re_f64;
      const bool aligned16 =
          ((reinterpret_cast<unsigned long long>(y) | reinterpret_cast<unsigned long long>(x)) &
           15ull) == 0ull;
      if (aligned16) {
        const long long vec_len = len >> 1;
        t4a_tenferro_vec2_f64* yv = reinterpret_cast<t4a_tenferro_vec2_f64*>(y);
        const t4a_tenferro_vec2_f64* xv = reinterpret_cast<const t4a_tenferro_vec2_f64*>(x);
        for (long long i = tid; i < vec_len; i += stride) {
          const t4a_tenferro_vec2_f64 a = xv[i];
          const t4a_tenferro_vec2_f64 b = yv[i];
          t4a_tenferro_vec2_f64 out;
          out.x = axpby_eval<double>(alpha, a.x, beta, b.x);
          out.y = axpby_eval<double>(alpha, a.y, beta, b.y);
          yv[i] = out;
        }
        if (tid == 0 && (len & 1LL) != 0) {
          const long long last = len - 1;
          y[last] = axpby_eval<double>(alpha, x[last], beta, y[last]);
        }
      } else {
        for (long long i = tid; i < len; i += stride) {
          y[i] = axpby_eval<double>(alpha, x[i], beta, y[i]);
        }
      }
      break;
    }
    case T4A_CUDA_F32: {
      float* y = static_cast<float*>(y_ptr) + y_offset;
      const float* x = static_cast<const float*>(x_ptr) + x_offset;
      const float alpha = scalars.alpha_re_f32;
      const float beta = scalars.beta_re_f32;
      const bool aligned16 =
          ((reinterpret_cast<unsigned long long>(y) | reinterpret_cast<unsigned long long>(x)) &
           15ull) == 0ull;
      if (aligned16) {
        const long long vec_len = len >> 2;
        t4a_tenferro_vec4_f32* yv = reinterpret_cast<t4a_tenferro_vec4_f32*>(y);
        const t4a_tenferro_vec4_f32* xv = reinterpret_cast<const t4a_tenferro_vec4_f32*>(x);
        for (long long i = tid; i < vec_len; i += stride) {
          const t4a_tenferro_vec4_f32 a = xv[i];
          const t4a_tenferro_vec4_f32 b = yv[i];
          t4a_tenferro_vec4_f32 out;
          out.x = axpby_eval<float>(alpha, a.x, beta, b.x);
          out.y = axpby_eval<float>(alpha, a.y, beta, b.y);
          out.z = axpby_eval<float>(alpha, a.z, beta, b.z);
          out.w = axpby_eval<float>(alpha, a.w, beta, b.w);
          yv[i] = out;
        }
        const long long tail = len & 3LL;
        if (tid < tail) {
          const long long idx = (vec_len << 2) + tid;
          y[idx] = axpby_eval<float>(alpha, x[idx], beta, y[idx]);
        }
      } else {
        for (long long i = tid; i < len; i += stride) {
          y[i] = axpby_eval<float>(alpha, x[i], beta, y[i]);
        }
      }
      break;
    }
    case T4A_CUDA_C32: {
      t4a_cuda_c32* y = static_cast<t4a_cuda_c32*>(y_ptr) + y_offset;
      const t4a_cuda_c32* x = static_cast<const t4a_cuda_c32*>(x_ptr) + x_offset;
      const t4a_cuda_c32 alpha = {scalars.alpha_re_f32, scalars.alpha_im_f32};
      const t4a_cuda_c32 beta = {scalars.beta_re_f32, scalars.beta_im_f32};
      for (long long i = tid; i < len; i += stride) {
        y[i] = axpby_eval<t4a_cuda_c32>(alpha, x[i], beta, y[i]);
      }
      break;
    }
    case T4A_CUDA_C64: {
      t4a_cuda_c64* y = static_cast<t4a_cuda_c64*>(y_ptr) + y_offset;
      const t4a_cuda_c64* x = static_cast<const t4a_cuda_c64*>(x_ptr) + x_offset;
      const t4a_cuda_c64 alpha = {scalars.alpha_re_f64, scalars.alpha_im_f64};
      const t4a_cuda_c64 beta = {scalars.beta_re_f64, scalars.beta_im_f64};
      for (long long i = tid; i < len; i += stride) {
        y[i] = axpby_eval<t4a_cuda_c64>(alpha, x[i], beta, y[i]);
      }
      break;
    }
    default:
      break;
  }
}

extern "C" __global__ void t4a_tenferro_axpby_strided(
    void* y_ptr,
    const void* x_ptr,
    t4a_cuda_layout y_layout,
    t4a_cuda_layout x_layout,
    t4a_tenferro_axpby_scalars scalars,
    int dtype,
    long long len) {
  switch (dtype) {
    case T4A_CUDA_F32:
      axpby_strided_body<float>(y_ptr, x_ptr, y_layout, x_layout, scalars.alpha_re_f32,
                                scalars.beta_re_f32, len);
      break;
    case T4A_CUDA_F64:
      axpby_strided_body<double>(y_ptr, x_ptr, y_layout, x_layout, scalars.alpha_re_f64,
                                 scalars.beta_re_f64, len);
      break;
    case T4A_CUDA_C32: {
      const t4a_cuda_c32 alpha = {scalars.alpha_re_f32, scalars.alpha_im_f32};
      const t4a_cuda_c32 beta = {scalars.beta_re_f32, scalars.beta_im_f32};
      axpby_strided_body<t4a_cuda_c32>(y_ptr, x_ptr, y_layout, x_layout, alpha, beta, len);
      break;
    }
    case T4A_CUDA_C64: {
      const t4a_cuda_c64 alpha = {scalars.alpha_re_f64, scalars.alpha_im_f64};
      const t4a_cuda_c64 beta = {scalars.beta_re_f64, scalars.beta_im_f64};
      axpby_strided_body<t4a_cuda_c64>(y_ptr, x_ptr, y_layout, x_layout, alpha, beta, len);
      break;
    }
    default:
      break;
  }
}
"#;

/// Compiled and bound specialized fast kernels owned by one [`CudaEngine`](super::CudaEngine).
///
/// Capacity is fixed at one module artifact and four entry points, compiled
/// lazily on first use and dropped with the engine (the runtime's persistent
/// artifact cache serves repeats across engines).
#[derive(Default)]
pub(crate) struct FastKernels {
    artifact: Option<Arc<Artifact>>,
    index_select_axis0: Option<BoundFunction>,
    index_select_inner: Option<BoundFunction>,
    axpby_flat: Option<BoundFunction>,
    axpby_strided: Option<BoundFunction>,
}

impl FastKernels {
    fn ensure_artifact(&mut self, runtime: &CudaRuntime) -> crate::Result<Arc<Artifact>> {
        if let Some(artifact) = &self.artifact {
            return Ok(Arc::clone(artifact));
        }
        let capability = runtime.device_info().compute_capability();
        let arch = format!("sm_{}{}", capability.major, capability.minor);
        let mut request = CompileRequest::new(MODULE_NAME, compose_fast_kernels_source());
        request.output = OutputKind::Cubin;
        request.arch = Some(arch);
        request.options = COMPILE_OPTIONS
            .iter()
            .map(|option| (*option).to_owned())
            .collect();
        let artifact = {
            let mut guard = runtime.submit();
            guard
                .compile(&request)
                .map_err(|error| crate::Error::runtime_state_source("cuda fast prepare", error))?
        };
        self.artifact = Some(Arc::clone(&artifact));
        Ok(artifact)
    }

    fn bind_slot<'a>(
        slot: &'a mut Option<BoundFunction>,
        artifact: &Arc<Artifact>,
        runtime: &CudaRuntime,
        symbol: &'static str,
    ) -> crate::Result<&'a BoundFunction> {
        if slot.is_none() {
            let function = {
                let mut guard = runtime.submit();
                guard
                    .bind(artifact, symbol)
                    .map_err(|error| crate::Error::runtime_state_source("cuda fast bind", error))?
            };
            *slot = Some(function);
        }
        slot.as_ref()
            .ok_or_else(|| crate::Error::runtime_state("cuda fast bind", "bound slot is empty"))
    }

    /// Enqueue the specialized single-axis `index_select` launch over an
    /// uninitialised destination that the kernel overwrites completely.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_index_select(
        &mut self,
        runtime: &CudaRuntime,
        dtype: KernelDType,
        index_dtype: KernelDType,
        geometry: IndexSelectGeometry,
        launch: IndexSelectLaunch,
        output: &UninitBuffer,
        operand: &Buffer,
        indices: &Buffer,
        indices_offset: i64,
        op: &'static str,
    ) -> crate::Result<()> {
        let artifact = self.ensure_artifact(runtime)?;
        match launch.variant {
            IndexSelectVariant::Axis0 => {
                let function = Self::bind_slot(
                    &mut self.index_select_axis0,
                    &artifact,
                    runtime,
                    ENTRY_INDEX_SELECT_AXIS0,
                )?;
                let args = [
                    Arg::DevicePtrUninit(output),
                    Arg::DevicePtr(operand),
                    Arg::DevicePtr(indices),
                    Arg::I32(dtype.tag()),
                    Arg::I32(index_dtype.tag()),
                    Arg::U64(geometry.operand_offset as u64),
                    Arg::U64(indices_offset as u64),
                    Arg::U64(geometry.dim_extent as u64),
                    Arg::U64(geometry.dim_stride as u64),
                    Arg::U64(geometry.outer as u64),
                    Arg::U64(geometry.outer_stride as u64),
                    Arg::U64(geometry.index_count as u64),
                ];
                let mut guard = runtime.submit();
                // SAFETY: `plan_gather` validated all operand/index/output bounds,
                // and `args` matches `t4a_tenferro_index_select_axis0`'s C ABI.
                unsafe {
                    guard
                        .launch(function, launch.config, &args)
                        .map_err(|error| crate::Error::runtime_state_source(op, error))
                }
            }
            IndexSelectVariant::Inner => {
                let function = Self::bind_slot(
                    &mut self.index_select_inner,
                    &artifact,
                    runtime,
                    ENTRY_INDEX_SELECT_INNER,
                )?;
                let args = [
                    Arg::DevicePtrUninit(output),
                    Arg::DevicePtr(operand),
                    Arg::DevicePtr(indices),
                    Arg::I32(dtype.tag()),
                    Arg::I32(index_dtype.tag()),
                    Arg::U64(geometry.operand_offset as u64),
                    Arg::U64(indices_offset as u64),
                    Arg::U64(geometry.inner as u64),
                    Arg::U64(geometry.inner_stride as u64),
                    Arg::U64(geometry.dim_extent as u64),
                    Arg::U64(geometry.dim_stride as u64),
                    Arg::U64(geometry.outer as u64),
                    Arg::U64(geometry.outer_stride as u64),
                    Arg::U64(geometry.index_count as u64),
                ];
                let mut guard = runtime.submit();
                // SAFETY: `plan_gather` validated all operand/index/output bounds,
                // and `args` matches `t4a_tenferro_index_select_inner`'s C ABI.
                unsafe {
                    guard
                        .launch(function, launch.config, &args)
                        .map_err(|error| crate::Error::runtime_state_source(op, error))
                }
            }
        }
    }

    /// Enqueue the specialized by-value `axpby` launch (flat or strided).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_axpby(
        &mut self,
        runtime: &CudaRuntime,
        dtype: KernelDType,
        scalars: &AxpbyScalars,
        route: &AxpbyRoute,
        y: &Buffer,
        x: &Buffer,
        op: &'static str,
    ) -> crate::Result<()> {
        let artifact = self.ensure_artifact(runtime)?;
        match route {
            AxpbyRoute::Flat {
                y_offset,
                x_offset,
                len,
                launch,
            } => {
                let function =
                    Self::bind_slot(&mut self.axpby_flat, &artifact, runtime, ENTRY_AXPBY_FLAT)?;
                let args = [
                    Arg::DevicePtr(y),
                    Arg::DevicePtr(x),
                    Arg::U64(*y_offset as u64),
                    Arg::U64(*x_offset as u64),
                    pod_arg(scalars),
                    Arg::I32(dtype.tag()),
                    Arg::U64(*len as u64),
                ];
                let mut guard = runtime.submit();
                // SAFETY: `validate_flat_span` proved `[offset, offset + len)` lies
                // within both allocations, and `args` matches `t4a_tenferro_axpby_flat`'s C ABI.
                unsafe {
                    guard
                        .launch(function, *launch, &args)
                        .map_err(|error| crate::Error::runtime_state_source(op, error))
                }
            }
            AxpbyRoute::Strided(strided) => {
                let function = Self::bind_slot(
                    &mut self.axpby_strided,
                    &artifact,
                    runtime,
                    ENTRY_AXPBY_STRIDED,
                )?;
                let y_cl = CLayout::new(&strided.y_layout);
                let x_cl = CLayout::new(&strided.x_layout);
                let args = [
                    Arg::DevicePtr(y),
                    Arg::DevicePtr(x),
                    layout_arg(&y_cl),
                    layout_arg(&x_cl),
                    pod_arg(scalars),
                    Arg::I32(dtype.tag()),
                    Arg::U64(strided.len as u64),
                ];
                let mut guard = runtime.submit();
                // SAFETY: `plan_combined_strided` proved both layouts stay within
                // their allocations, and `args` matches `t4a_tenferro_axpby_strided`'s C ABI.
                unsafe {
                    guard
                        .launch(function, strided.launch, &args)
                        .map_err(|error| crate::Error::runtime_state_source(op, error))
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "fast_kernels/tests.rs"]
mod tests;
