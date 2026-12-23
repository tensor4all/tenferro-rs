use tenferro_core_ops::PrimitiveOpKind;
use tenferro_tensor::{
    BackendId, CapabilityAxis, CapabilityQuery, DType, OperationCapability, SupportLevel,
    TensorBackendCapability,
};

use crate::CpuEngine;

const U: SupportLevel = SupportLevel::Unsupported;
const F: SupportLevel = SupportLevel::FallbackCopy;
const N: SupportLevel = SupportLevel::Native;

const DTYPE_COUNT: usize = 7;
const CAPABILITY_SLOTS: usize = PrimitiveOpKind::COUNT * DTYPE_COUNT;
const MISSING_SLOT: u16 = u16::MAX;

const CPU_CAPABILITY_INDEX: [u16; CAPABILITY_SLOTS] = {
    assert!(CPU_CAPABILITIES.len() < MISSING_SLOT as usize);
    let mut index = [MISSING_SLOT; CAPABILITY_SLOTS];
    let mut i = 0;
    while i < CPU_CAPABILITIES.len() {
        let entry = CPU_CAPABILITIES[i];
        if matches!(entry.backend, BackendId::Cpu) {
            let d = match entry.dtype {
                DType::F32 => 0,
                DType::F64 => 1,
                DType::I32 => 2,
                DType::I64 => 3,
                DType::Bool => 4,
                DType::C32 => 5,
                DType::C64 => 6,
                DType::External(_) => DTYPE_COUNT,
            };
            if d < DTYPE_COUNT {
                let slot = entry.op.as_index() * DTYPE_COUNT + d;
                if index[slot] == MISSING_SLOT {
                    index[slot] = i as u16;
                }
            }
        }
        i += 1;
    }
    index
};

/// O(1) compile-time-indexed lookup into [`CPU_CAPABILITIES`], matching
/// [`tenferro_tensor::capability_entry`] with `BackendId::Cpu`
/// (`tenferro-rs#3146`).
#[inline]
#[must_use]
pub(crate) fn cpu_capability_entry(
    op: PrimitiveOpKind,
    dtype: DType,
    axis: Option<CapabilityAxis>,
) -> Option<OperationCapability> {
    let d = match dtype {
        DType::F32 => 0,
        DType::F64 => 1,
        DType::I32 => 2,
        DType::I64 => 3,
        DType::Bool => 4,
        DType::C32 => 5,
        DType::C64 => 6,
        DType::External(_) => return None,
    };
    let slot = CPU_CAPABILITY_INDEX[op.as_index() * DTYPE_COUNT + d];
    if slot == MISSING_SLOT {
        return None;
    }
    let entry = CPU_CAPABILITIES[slot as usize];
    match axis {
        None => Some(entry),
        Some(axis) if entry.axis(axis).is_supported() => Some(entry),
        Some(_) => None,
    }
}

/// Return the CPU backend operation capability descriptor table.
///
/// # Examples
///
/// ```rust
/// use tenferro_core_ops::PrimitiveOpKind;
/// use tenferro_cpu::cpu_capabilities;
/// use tenferro_tensor::{DType, SupportLevel};
///
/// let add = cpu_capabilities()
///     .iter()
///     .find(|entry| entry.op == PrimitiveOpKind::Add && entry.dtype == DType::F64)
///     .unwrap();
/// assert_eq!(add.result, SupportLevel::Native);
/// ```
#[must_use]
pub const fn cpu_capabilities() -> &'static [OperationCapability] {
    CPU_CAPABILITIES
}

impl TensorBackendCapability for CpuEngine {
    fn backend_id(&self) -> BackendId {
        BackendId::Cpu
    }

    fn capabilities(&self) -> &'static [OperationCapability] {
        CPU_CAPABILITIES
    }

    fn capability(&self, query: CapabilityQuery) -> Option<OperationCapability> {
        cpu_capability_entry(query.op, query.dtype, None)
    }
}

const fn owned_read(
    op: PrimitiveOpKind,
    dtype: DType,
    output_dtype: DType,
    level: SupportLevel,
) -> OperationCapability {
    OperationCapability {
        backend: BackendId::Cpu,
        op,
        dtype,
        output_dtype,
        result: level,
        read_inputs: level,
        write_output: U,
        strided_output: U,
        accumulation: U,
    }
}

const fn same_dtype(op: PrimitiveOpKind, dtype: DType, level: SupportLevel) -> OperationCapability {
    owned_read(op, dtype, dtype, level)
}

const fn owned_read_write(
    op: PrimitiveOpKind,
    dtype: DType,
    output_dtype: DType,
    level: SupportLevel,
    write_output: SupportLevel,
) -> OperationCapability {
    OperationCapability {
        backend: BackendId::Cpu,
        op,
        dtype,
        output_dtype,
        result: level,
        read_inputs: level,
        write_output,
        strided_output: U,
        accumulation: U,
    }
}

const fn same_dtype_write(
    op: PrimitiveOpKind,
    dtype: DType,
    level: SupportLevel,
    write_output: SupportLevel,
) -> OperationCapability {
    owned_read_write(op, dtype, dtype, level, write_output)
}

const fn dot_native(dtype: DType) -> OperationCapability {
    OperationCapability {
        backend: BackendId::Cpu,
        op: PrimitiveOpKind::DotGeneral,
        dtype,
        output_dtype: dtype,
        result: N,
        read_inputs: N,
        write_output: N,
        strided_output: N,
        accumulation: N,
    }
}

const CPU_CAPABILITIES: &[OperationCapability] = &[
    #[cfg(feature = "dtype-f32")]
    same_dtype_write(PrimitiveOpKind::Add, DType::F32, N, F),
    #[cfg(feature = "dtype-f64")]
    same_dtype_write(PrimitiveOpKind::Add, DType::F64, N, F),
    #[cfg(feature = "dtype-i32")]
    same_dtype_write(PrimitiveOpKind::Add, DType::I32, N, F),
    #[cfg(feature = "dtype-i64")]
    same_dtype_write(PrimitiveOpKind::Add, DType::I64, N, F),
    #[cfg(feature = "dtype-c32")]
    same_dtype_write(PrimitiveOpKind::Add, DType::C32, N, F),
    #[cfg(feature = "dtype-c64")]
    same_dtype_write(PrimitiveOpKind::Add, DType::C64, N, F),
    #[cfg(feature = "dtype-f32")]
    same_dtype_write(PrimitiveOpKind::Sub, DType::F32, N, F),
    #[cfg(feature = "dtype-f64")]
    same_dtype_write(PrimitiveOpKind::Sub, DType::F64, N, F),
    #[cfg(feature = "dtype-i32")]
    same_dtype_write(PrimitiveOpKind::Sub, DType::I32, N, F),
    #[cfg(feature = "dtype-i64")]
    same_dtype_write(PrimitiveOpKind::Sub, DType::I64, N, F),
    #[cfg(feature = "dtype-c32")]
    same_dtype_write(PrimitiveOpKind::Sub, DType::C32, N, F),
    #[cfg(feature = "dtype-c64")]
    same_dtype_write(PrimitiveOpKind::Sub, DType::C64, N, F),
    #[cfg(feature = "dtype-f32")]
    same_dtype_write(PrimitiveOpKind::Mul, DType::F32, N, F),
    #[cfg(feature = "dtype-f64")]
    same_dtype_write(PrimitiveOpKind::Mul, DType::F64, N, F),
    #[cfg(feature = "dtype-i32")]
    same_dtype_write(PrimitiveOpKind::Mul, DType::I32, N, F),
    #[cfg(feature = "dtype-i64")]
    same_dtype_write(PrimitiveOpKind::Mul, DType::I64, N, F),
    #[cfg(feature = "dtype-c32")]
    same_dtype_write(PrimitiveOpKind::Mul, DType::C32, N, F),
    #[cfg(feature = "dtype-c64")]
    same_dtype_write(PrimitiveOpKind::Mul, DType::C64, N, F),
    #[cfg(feature = "dtype-f32")]
    same_dtype_write(PrimitiveOpKind::Neg, DType::F32, N, F),
    #[cfg(feature = "dtype-f64")]
    same_dtype_write(PrimitiveOpKind::Neg, DType::F64, N, F),
    #[cfg(feature = "dtype-i32")]
    same_dtype_write(PrimitiveOpKind::Neg, DType::I32, N, F),
    #[cfg(feature = "dtype-i64")]
    same_dtype_write(PrimitiveOpKind::Neg, DType::I64, N, F),
    #[cfg(feature = "dtype-c32")]
    same_dtype_write(PrimitiveOpKind::Neg, DType::C32, N, F),
    #[cfg(feature = "dtype-c64")]
    same_dtype_write(PrimitiveOpKind::Neg, DType::C64, N, F),
    #[cfg(feature = "dtype-f32")]
    same_dtype_write(PrimitiveOpKind::Conj, DType::F32, N, F),
    #[cfg(feature = "dtype-f64")]
    same_dtype_write(PrimitiveOpKind::Conj, DType::F64, N, F),
    #[cfg(feature = "dtype-c32")]
    same_dtype_write(PrimitiveOpKind::Conj, DType::C32, N, F),
    #[cfg(feature = "dtype-c64")]
    same_dtype_write(PrimitiveOpKind::Conj, DType::C64, N, F),
    #[cfg(feature = "dtype-f32")]
    same_dtype_write(PrimitiveOpKind::Div, DType::F32, N, F),
    #[cfg(feature = "dtype-f64")]
    same_dtype_write(PrimitiveOpKind::Div, DType::F64, N, F),
    #[cfg(feature = "dtype-i32")]
    same_dtype_write(PrimitiveOpKind::Div, DType::I32, N, F),
    #[cfg(feature = "dtype-i64")]
    same_dtype_write(PrimitiveOpKind::Div, DType::I64, N, F),
    #[cfg(feature = "dtype-c32")]
    same_dtype_write(PrimitiveOpKind::Div, DType::C32, N, F),
    #[cfg(feature = "dtype-c64")]
    same_dtype_write(PrimitiveOpKind::Div, DType::C64, N, F),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Rem, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Rem, DType::F64, N),
    #[cfg(feature = "dtype-i32")]
    same_dtype(PrimitiveOpKind::Rem, DType::I32, N),
    #[cfg(feature = "dtype-i64")]
    same_dtype(PrimitiveOpKind::Rem, DType::I64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Abs, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Abs, DType::F64, N),
    #[cfg(feature = "dtype-i32")]
    same_dtype(PrimitiveOpKind::Abs, DType::I32, N),
    #[cfg(feature = "dtype-i64")]
    same_dtype(PrimitiveOpKind::Abs, DType::I64, N),
    #[cfg(all(feature = "dtype-c32", feature = "dtype-f32"))]
    owned_read(PrimitiveOpKind::Abs, DType::C32, DType::F32, N),
    #[cfg(all(feature = "dtype-c64", feature = "dtype-f64"))]
    owned_read(PrimitiveOpKind::Abs, DType::C64, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Sign, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Sign, DType::F64, N),
    #[cfg(feature = "dtype-i32")]
    same_dtype(PrimitiveOpKind::Sign, DType::I32, N),
    #[cfg(feature = "dtype-i64")]
    same_dtype(PrimitiveOpKind::Sign, DType::I64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::Sign, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::Sign, DType::C64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Maximum, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Maximum, DType::F64, N),
    #[cfg(feature = "dtype-i32")]
    same_dtype(PrimitiveOpKind::Maximum, DType::I32, N),
    #[cfg(feature = "dtype-i64")]
    same_dtype(PrimitiveOpKind::Maximum, DType::I64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Minimum, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Minimum, DType::F64, N),
    #[cfg(feature = "dtype-i32")]
    same_dtype(PrimitiveOpKind::Minimum, DType::I32, N),
    #[cfg(feature = "dtype-i64")]
    same_dtype(PrimitiveOpKind::Minimum, DType::I64, N),
    #[cfg(all(feature = "dtype-bool", feature = "dtype-f32"))]
    owned_read(PrimitiveOpKind::Compare, DType::F32, DType::Bool, N),
    #[cfg(all(feature = "dtype-bool", feature = "dtype-f64"))]
    owned_read(PrimitiveOpKind::Compare, DType::F64, DType::Bool, N),
    #[cfg(all(feature = "dtype-bool", feature = "dtype-i32"))]
    owned_read(PrimitiveOpKind::Compare, DType::I32, DType::Bool, N),
    #[cfg(all(feature = "dtype-bool", feature = "dtype-i64"))]
    owned_read(PrimitiveOpKind::Compare, DType::I64, DType::Bool, N),
    #[cfg(feature = "dtype-bool")]
    owned_read(PrimitiveOpKind::Compare, DType::Bool, DType::Bool, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Select, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Select, DType::F64, N),
    #[cfg(feature = "dtype-i32")]
    same_dtype(PrimitiveOpKind::Select, DType::I32, N),
    #[cfg(feature = "dtype-i64")]
    same_dtype(PrimitiveOpKind::Select, DType::I64, N),
    #[cfg(feature = "dtype-bool")]
    same_dtype(PrimitiveOpKind::Select, DType::Bool, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::Select, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::Select, DType::C64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Clamp, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Clamp, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Exp, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Exp, DType::F64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::Exp, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::Exp, DType::C64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Log, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Log, DType::F64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::Log, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::Log, DType::C64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Sin, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Sin, DType::F64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::Sin, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::Sin, DType::C64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Cos, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Cos, DType::F64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::Cos, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::Cos, DType::C64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Tanh, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Tanh, DType::F64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::Tanh, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::Tanh, DType::C64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Sqrt, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Sqrt, DType::F64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::Sqrt, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::Sqrt, DType::C64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Rsqrt, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Rsqrt, DType::F64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::Rsqrt, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::Rsqrt, DType::C64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Pow, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Pow, DType::F64, N),
    #[cfg(feature = "dtype-i32")]
    same_dtype(PrimitiveOpKind::Pow, DType::I32, N),
    #[cfg(feature = "dtype-i64")]
    same_dtype(PrimitiveOpKind::Pow, DType::I64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::Pow, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::Pow, DType::C64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Expm1, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Expm1, DType::F64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::Expm1, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::Expm1, DType::C64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Log1p, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Log1p, DType::F64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::Log1p, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::Log1p, DType::C64, N),
    // Counter-based random number generation (#2714). The dtype of a sample
    // entry is the sample dtype, which the catalog admits as an attribute.
    #[cfg(feature = "dtype-i32")]
    same_dtype(PrimitiveOpKind::RngSplit, DType::I32, N),
    #[cfg(feature = "dtype-i32")]
    same_dtype(PrimitiveOpKind::RngFoldIn, DType::I32, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::RngUniform, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::RngUniform, DType::F64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::RngUniform, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::RngUniform, DType::C64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::RngNormal, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::RngNormal, DType::F64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::RngNormal, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::RngNormal, DType::C64, N),
    #[cfg(feature = "dtype-i32")]
    same_dtype(PrimitiveOpKind::RngInteger, DType::I32, N),
    #[cfg(feature = "dtype-i64")]
    same_dtype(PrimitiveOpKind::RngInteger, DType::I64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Erf, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Erf, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Erfc, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Erfc, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Xlogy, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Xlogy, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Sigmoid, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Sigmoid, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Silu, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Silu, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Softplus, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Softplus, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Gelu, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Gelu, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::GeluTanh, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::GeluTanh, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::ReduceSum, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::ReduceSum, DType::F64, N),
    #[cfg(feature = "dtype-i32")]
    same_dtype(PrimitiveOpKind::ReduceSum, DType::I32, N),
    #[cfg(feature = "dtype-i64")]
    same_dtype(PrimitiveOpKind::ReduceSum, DType::I64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::ReduceSum, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::ReduceSum, DType::C64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::ReduceSumSquares, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::ReduceSumSquares, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::ReduceProd, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::ReduceProd, DType::F64, N),
    #[cfg(feature = "dtype-i32")]
    same_dtype(PrimitiveOpKind::ReduceProd, DType::I32, N),
    #[cfg(feature = "dtype-i64")]
    same_dtype(PrimitiveOpKind::ReduceProd, DType::I64, N),
    #[cfg(feature = "dtype-c32")]
    same_dtype(PrimitiveOpKind::ReduceProd, DType::C32, N),
    #[cfg(feature = "dtype-c64")]
    same_dtype(PrimitiveOpKind::ReduceProd, DType::C64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::ReduceMax, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::ReduceMax, DType::F64, N),
    #[cfg(feature = "dtype-i32")]
    same_dtype(PrimitiveOpKind::ReduceMax, DType::I32, N),
    #[cfg(feature = "dtype-i64")]
    same_dtype(PrimitiveOpKind::ReduceMax, DType::I64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::Softmax, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::Softmax, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::SoftmaxVjp, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::SoftmaxVjp, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::NormRow, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::NormRow, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::NormRowVjpInput, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::NormRowVjpInput, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::NormRowVjpParams, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::NormRowVjpParams, DType::F64, N),
    #[cfg(feature = "dtype-f32")]
    same_dtype(PrimitiveOpKind::ReduceMin, DType::F32, N),
    #[cfg(feature = "dtype-f64")]
    same_dtype(PrimitiveOpKind::ReduceMin, DType::F64, N),
    #[cfg(feature = "dtype-i32")]
    same_dtype(PrimitiveOpKind::ReduceMin, DType::I32, N),
    #[cfg(feature = "dtype-i64")]
    same_dtype(PrimitiveOpKind::ReduceMin, DType::I64, N),
    #[cfg(feature = "dtype-f32")]
    dot_native(DType::F32),
    #[cfg(feature = "dtype-f64")]
    dot_native(DType::F64),
    #[cfg(feature = "dtype-c32")]
    dot_native(DType::C32),
    #[cfg(feature = "dtype-c64")]
    dot_native(DType::C64),
];

#[cfg(test)]
mod tests;
