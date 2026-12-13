mod hermitian;

pub(crate) mod descriptor;
pub(crate) mod error;
pub(crate) mod ffi;
pub(crate) mod plan;

#[cfg(test)]
mod tests;

use tenferro_gpu::cuda::CudaEngine;
use tenferro_tensor::{
    AllocationDomainId, DType, SliceConfig, Tensor, TensorIndexing, TensorRead, TensorStructural,
    TensorWrite,
};

use crate::provider::FftExecutionCache;
use crate::{
    expected_dtype_description, fft_op_name, output_shape_c2c, output_shape_c2r, output_shape_r2c,
    FftBackend, FftNorm, FftOperation, FftPlanSpec,
};
use descriptor::{CufftDirection, CufftPlanDescriptor, CufftPlanKey, CufftTransformKind};
use error::{into_tensor_error, CudaFftError};
use plan::{extension_plan_key_for_runtime, with_cufft_plan_for_batch, CufftPlanEntry};

const OP: &str = "cuda_fft";

#[derive(Debug, thiserror::Error)]
#[error(
    "CUDA FFT expected GPU tensor owned by this runtime; host tensors must use {}, and foreign-runtime tensors must use their owning runtime: {source}",
    concat!("upload", "_tensor()")
)]
struct CudaFftPlacementError {
    #[source]
    source: tenferro_tensor::Error,
}

/// Metadata for the compact final-axis representation consumed by cuFFT.
struct CanonicalCudaFft {
    permutation: Vec<usize>,
    inverse_permutation: Vec<usize>,
    canonical_input_shape: Vec<usize>,
    output_shape: Vec<usize>,
    n: usize,
    batch: usize,
    transform: CufftTransformKind,
    direction: CufftDirection,
}

impl FftBackend for CudaEngine {
    fn execute_fft_read(
        &mut self,
        input: TensorRead<'_>,
        spec: &FftPlanSpec,
        cache: FftExecutionCache<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        match input {
            TensorRead::Tensor(input) => self.execute_fft(input, spec, cache),
            input => {
                let domain = self.runtime().allocation_domain_id();
                validate_cuda_read_domain(&input, domain)?;
                validate_cuda_spec_metadata(input.dtype(), input.shape(), spec)?;
                crate::validate_operation_dtype(
                    fft_op_name(spec.operation()),
                    spec.operation(),
                    input.dtype(),
                )?;
                if spec.operation().is_r2r_or_dht() {
                    return Err(tenferro_tensor::Error::unsupported(
                        fft_op_name(spec.operation()),
                        "CUDA cuFFT does not natively support R2R (DCT/DST) or DHT transforms",
                    ));
                }
                let owned = self.to_contiguous_read(input)?;
                self.execute_fft(&owned, spec, cache)
            }
        }
    }

    fn execute_fft(
        &mut self,
        input: &Tensor,
        spec: &FftPlanSpec,
        mut cache: FftExecutionCache<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        validate_cuda_input(self, input, spec)?;
        crate::validate_operation_dtype(
            fft_op_name(spec.operation()),
            spec.operation(),
            input.dtype(),
        )?;
        if spec.operation().is_r2r_or_dht() {
            return Err(tenferro_tensor::Error::unsupported(
                fft_op_name(spec.operation()),
                "CUDA cuFFT does not natively support R2R (DCT/DST) or DHT transforms",
            ));
        }

        let (transform, direction, output_dtype) =
            transform_mapping(spec.operation(), input.dtype())?;
        let output_shape = output_shape_for(input, spec)?;
        checked_shape_product(OP, "output shape", &output_shape)?;
        let canonical = canonical_metadata(input, spec, output_shape, transform, direction)?;

        // The gate is intentionally the single owner of the complete
        // non-empty library/cache/plan closure. For batch == 0 it returns
        // `None` without invoking this closure, so the empty output is
        // allocated below without loading cuFFT or constructing a cache key.
        let executed = with_cufft_plan_for_batch(canonical.batch, || {
            let canonical_input_owner = canonicalize_input(self, input, spec, &canonical)
                .map_err(|source| CudaFftError::interop("cuda_fft_canonicalize", source))?;
            let canonical_input = canonical_input_owner.as_ref().unwrap_or(input);
            let canonical_output_shape = canonical_output_shape(&canonical, spec.operation())
                .map_err(|source| CudaFftError::interop("cuda_fft_output_shape", source))?;
            let mut canonical_output =
                allocate_cuda_output(self, output_dtype, &canonical_output_shape)
                    .map_err(|source| CudaFftError::interop("cuda_fft_output_allocate", source))?;

            let descriptor = CufftPlanDescriptor::new(
                canonical.transform,
                canonical.direction,
                canonical.n,
                canonical.batch,
            )?;
            let device_ordinal =
                usize::try_from(self.runtime().device_id().ordinal()).map_err(|_| {
                    CudaFftError::InvalidConfiguration {
                        field: "device_ordinal",
                    }
                })?;
            let key = CufftPlanKey {
                runtime_identity: self.runtime_identity(),
                device_ordinal,
                kind: canonical.transform,
                direction: canonical.direction,
                n: canonical.n,
                batch: canonical.batch,
                istride: descriptor.istride,
                idist: descriptor.idist,
                ostride: descriptor.ostride,
                odist: descriptor.odist,
            };
            let cache_key = extension_plan_key_for_runtime(&key);
            // A cuFFT plan is device-bound: it lives only in a store owned by
            // this engine, and an engine owns exactly one logical stream, so
            // that store keys the plan per engine and stream. A caller-owned
            // `FftPlanCache` may outlive the engine and be shared by several
            // engines, so device-bound plans never go there: with a
            // caller-owned cache the plan goes into the engine's own extension
            // caches instead, and those are released with the engine (#2206).
            let mut own_store = (!cache.is_engine_owned())
                .then(|| tenferro_runtime::ExecutionEngine::take_extension_caches(self));
            let result = (|| {
                let store = match own_store.as_mut() {
                    Some(store) => store,
                    None => cache.store_mut(),
                };
                if let Some(entry) = store.get_mut::<CufftPlanEntry>(&cache_key) {
                    if entry.matches_key(&key) {
                        return entry.execute(self, canonical_input, &mut canonical_output);
                    }
                }
                let mut entry = CufftPlanEntry::create(self, key, descriptor)?;
                entry.execute(self, canonical_input, &mut canonical_output)?;
                let retained_bytes = entry.retained_bytes();
                store.put(cache_key, entry, retained_bytes);
                Ok(())
            })();
            if let Some(store) = own_store {
                tenferro_runtime::ExecutionEngine::restore_extension_caches(self, store);
            }
            result?;

            let inverse = matches!(
                spec.operation(),
                FftOperation::C2cInverse | FftOperation::C2r
            );
            let factor = fft_scale(spec.norm(), inverse, canonical.n);
            if factor != 1.0 {
                self.scale_tensor_write(
                    TensorWrite::from_tensor(&mut canonical_output),
                    factor,
                    OP,
                )
                .map_err(|source| CudaFftError::interop("cuda_fft_scale", source))?;
            }

            if spec.operation() == FftOperation::R2cFull {
                canonical_output = hermitian::complete(self, canonical_output, canonical.n)
                    .map_err(|source| CudaFftError::interop("cuda_fft_hermitian", source))?;
            }
            if !is_identity_permutation(&canonical.inverse_permutation) {
                canonical_output = self
                    .transpose_read(
                        TensorRead::from_tensor(&canonical_output),
                        &canonical.inverse_permutation,
                    )
                    .map_err(|source| {
                        CudaFftError::interop("cuda_fft_inverse_transpose", source)
                    })?;
            }

            if canonical_output.shape() != canonical.output_shape
                || canonical_output.dtype() != output_dtype
            {
                return Err(CudaFftError::internal(
                    "CUDA FFT returned unexpected final shape or dtype",
                ));
            }
            Ok(canonical_output)
        })
        .map_err(|source| into_tensor_error(fft_op_name(spec.operation()), source))?;

        match executed {
            Some(output) => Ok(output),
            None => allocate_cuda_output(self, output_dtype, &canonical.output_shape),
        }
    }

    fn execute_fft_read_into(
        &mut self,
        input: TensorRead<'_>,
        spec: &FftPlanSpec,
        cache: FftExecutionCache<'_>,
        dest: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        // Validate both runtime domains before canonicalization, allocation,
        // zero-batch shortcuts, or vendor/cache work.
        let domain = self.runtime().allocation_domain_id();
        validate_cuda_read_domain(&input, domain)?;
        validate_cuda_read_domain(&dest.as_read(), domain)?;
        validate_cuda_spec_metadata(input.dtype(), input.shape(), spec)?;
        crate::validate_operation_dtype(
            fft_op_name(spec.operation()),
            spec.operation(),
            input.dtype(),
        )?;
        let dtype = if spec.operation().is_r2r_or_dht() {
            input.dtype()
        } else {
            transform_mapping(spec.operation(), input.dtype())?.2
        };
        if dest.dtype() != dtype {
            return Err(tenferro_tensor::Error::dtype_mismatch(
                OP,
                dtype,
                dest.dtype(),
            ));
        }
        let shape = output_shape_for_metadata(input.shape(), spec)?;
        checked_shape_product(OP, "output shape", &shape)?;
        if dest.shape() != shape {
            return Err(tenferro_tensor::Error::invalid_argument(
                OP,
                "destination shape",
                "does not match the FFT output shape",
            ));
        }
        if !dest.is_col_major_contiguous()? {
            return Err(tenferro_tensor::Error::unsupported(
                OP,
                "CUDA FFT destination must be compact column-major",
            ));
        }
        if spec.operation().is_r2r_or_dht() {
            return Err(tenferro_tensor::Error::unsupported(
                fft_op_name(spec.operation()),
                "CUDA cuFFT does not natively support R2R (DCT/DST) or DHT transforms",
            ));
        }
        // shortcut: cuFFT's canonical-axis and Hermitian paths use a device
        // staging result; write it back on-device until direct strided vendor
        // destinations cover every FFT variant. No host payload is accessed.
        let output = self.execute_fft_read(input, spec, cache)?;
        self.copy_read_into(TensorRead::from_tensor(&output), dest)
    }
}

fn validate_cuda_input(
    session: &CudaEngine,
    input: &Tensor,
    spec: &FftPlanSpec,
) -> tenferro_tensor::Result<()> {
    validate_cuda_spec_metadata(input.dtype(), input.shape(), spec)?;

    // Placement is checked before layout, dtype dispatch, zero-batch returns,
    // allocation, or any vendor-library/cache work. This rejects host,
    // foreign-backend, and foreign-runtime/device tensors without an implicit
    // transfer, using the exact session runtime as the residency witness.
    ensure_cuda_tensor_resident(session, input)?;
    if !input.is_col_major_contiguous()? {
        return Err(tenferro_tensor::Error::unsupported(
            fft_op_name(spec.operation()),
            "CUDA FFT requires compact column-major input",
        ));
    }
    Ok(())
}

fn validate_cuda_spec_metadata(
    dtype: DType,
    shape: &[usize],
    spec: &FftPlanSpec,
) -> tenferro_tensor::Result<()> {
    let op = fft_op_name(spec.operation());
    if dtype != spec.input_dtype() {
        return Err(tenferro_tensor::Error::dtype_mismatch(
            op,
            spec.input_dtype(),
            dtype,
        ));
    }
    if shape != spec.input_shape() {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            "input shape",
            format!(
                "validated FFT spec shape {:?} does not match execution input shape {:?}",
                spec.input_shape(),
                shape
            ),
        ));
    }
    if !spec.requires_compact_column_major() {
        return Err(tenferro_tensor::Error::unsupported(
            op,
            "CUDA FFT requires compact column-major input",
        ));
    }

    Ok(())
}

fn validate_cuda_read_domain(
    input: &TensorRead<'_>,
    domain: AllocationDomainId,
) -> tenferro_tensor::Result<()> {
    if input.backend_family() == Some("cuda")
        && input.allocation_domain() == Some(domain)
        && !input.is_host_memory()
    {
        return Ok(());
    }
    Err(tenferro_tensor::Error::runtime_state_source(
        OP,
        CudaFftPlacementError {
            source: tenferro_tensor::Error::runtime_state(
                OP,
                "expected a CUDA allocation belonging to the executing runtime",
            ),
        },
    ))
}

fn ensure_cuda_tensor_resident(
    session: &CudaEngine,
    input: &Tensor,
) -> tenferro_tensor::Result<()> {
    session.ensure_gpu_resident(input, OP).map_err(|source| {
        tenferro_tensor::Error::runtime_state_source(OP, CudaFftPlacementError { source })
    })
}

fn transform_mapping(
    operation: FftOperation,
    dtype: DType,
) -> tenferro_tensor::Result<(CufftTransformKind, CufftDirection, DType)> {
    let mapping = match (operation, dtype) {
        (FftOperation::C2cForward, DType::C32) => (
            CufftTransformKind::C2c32,
            CufftDirection::Forward,
            DType::C32,
        ),
        (FftOperation::C2cInverse, DType::C32) => (
            CufftTransformKind::C2c32,
            CufftDirection::Inverse,
            DType::C32,
        ),
        (FftOperation::C2cForward, DType::C64) => (
            CufftTransformKind::C2c64,
            CufftDirection::Forward,
            DType::C64,
        ),
        (FftOperation::C2cInverse, DType::C64) => (
            CufftTransformKind::C2c64,
            CufftDirection::Inverse,
            DType::C64,
        ),
        (FftOperation::R2cFull | FftOperation::R2cOnesided, DType::F32) => (
            CufftTransformKind::R2c32,
            CufftDirection::Forward,
            DType::C32,
        ),
        (FftOperation::R2cFull | FftOperation::R2cOnesided, DType::F64) => (
            CufftTransformKind::R2c64,
            CufftDirection::Forward,
            DType::C64,
        ),
        (FftOperation::C2r, DType::C32) => (
            CufftTransformKind::C2r32,
            CufftDirection::Inverse,
            DType::F32,
        ),
        (FftOperation::C2r, DType::C64) => (
            CufftTransformKind::C2r64,
            CufftDirection::Inverse,
            DType::F64,
        ),
        _ => {
            return Err(crate::tensor_unsupported_dtype(
                fft_op_name(operation),
                dtype,
                expected_dtype_description(operation),
            ));
        }
    };
    Ok(mapping)
}

fn output_shape_for(input: &Tensor, spec: &FftPlanSpec) -> tenferro_tensor::Result<Vec<usize>> {
    output_shape_for_metadata(input.shape(), spec)
}

fn output_shape_for_metadata(
    input_shape: &[usize],
    spec: &FftPlanSpec,
) -> tenferro_tensor::Result<Vec<usize>> {
    let axis = spec.normalized_axis();
    if axis >= input_shape.len() {
        return Err(tenferro_tensor::Error::axis_out_of_bounds(
            fft_op_name(spec.operation()),
            axis,
            input_shape.len(),
        ));
    }
    match spec.operation() {
        FftOperation::C2cForward | FftOperation::C2cInverse => {
            output_shape_c2c(input_shape, axis, spec.requested_len())
        }
        FftOperation::R2cFull => output_shape_r2c(input_shape, axis, spec.requested_len(), false),
        FftOperation::R2cOnesided => {
            output_shape_r2c(input_shape, axis, spec.requested_len(), true)
        }
        FftOperation::C2r => output_shape_c2r(input_shape, axis, spec.requested_len()),
        FftOperation::R2r(_) | FftOperation::Dht => crate::output_shape_r2r_or_dht(
            input_shape,
            axis,
            spec.requested_len(),
            spec.operation(),
        ),
    }
}

fn canonical_metadata(
    input: &Tensor,
    spec: &FftPlanSpec,
    output_shape: Vec<usize>,
    transform: CufftTransformKind,
    direction: CufftDirection,
) -> tenferro_tensor::Result<CanonicalCudaFft> {
    let rank = input.shape().len();
    let axis = spec.normalized_axis();
    if rank == 0 {
        return Err(tenferro_tensor::Error::invalid_argument(
            fft_op_name(spec.operation()),
            "rank",
            "FFT requires rank >= 1",
        ));
    }
    if axis >= rank {
        return Err(tenferro_tensor::Error::axis_out_of_bounds(
            fft_op_name(spec.operation()),
            axis,
            rank,
        ));
    }
    let last = rank.checked_sub(1).ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument(OP, "rank", "FFT requires rank >= 1")
    })?;

    let mut permutation = Vec::with_capacity(rank);
    for original_axis in 0..rank {
        if original_axis != axis {
            permutation.push(original_axis);
        }
    }
    permutation.push(axis);

    let mut inverse_permutation = vec![usize::MAX; rank];
    for (canonical_axis, &original_axis) in permutation.iter().enumerate() {
        let slot = inverse_permutation.get_mut(original_axis).ok_or_else(|| {
            tenferro_tensor::Error::Internal("FFT permutation axis is out of bounds".into())
        })?;
        if *slot != usize::MAX {
            return Err(tenferro_tensor::Error::Internal(
                "FFT permutation contains a duplicate axis".into(),
            ));
        }
        *slot = canonical_axis;
    }
    if inverse_permutation.contains(&usize::MAX) {
        return Err(tenferro_tensor::Error::Internal(
            "FFT inverse permutation is incomplete".into(),
        ));
    }

    let mut canonical_input_shape = Vec::with_capacity(rank);
    for &original_axis in &permutation {
        let extent = input.shape().get(original_axis).copied().ok_or_else(|| {
            tenferro_tensor::Error::Internal("FFT input shape metadata is inconsistent".into())
        })?;
        canonical_input_shape.push(extent);
    }
    let n = match spec.operation() {
        FftOperation::C2r => output_shape.get(axis).copied().ok_or_else(|| {
            tenferro_tensor::Error::Internal("FFT output shape metadata is inconsistent".into())
        })?,
        FftOperation::C2cForward
        | FftOperation::C2cInverse
        | FftOperation::R2cFull
        | FftOperation::R2cOnesided
        | FftOperation::R2r(_)
        | FftOperation::Dht => crate::transform_len(input.shape(), axis, spec.requested_len())?,
    };
    if n == 0 {
        return Err(tenferro_tensor::Error::invalid_argument(
            fft_op_name(spec.operation()),
            "transform length",
            "must be positive",
        ));
    }
    if spec.operation() != FftOperation::C2r {
        canonical_input_shape[last] = n;
    }
    let batch = checked_shape_product(OP, "batch", &canonical_input_shape[..last])?;
    checked_shape_product(OP, "canonical input shape", &canonical_input_shape)?;

    Ok(CanonicalCudaFft {
        permutation,
        inverse_permutation,
        canonical_input_shape,
        output_shape,
        n,
        batch,
        transform,
        direction,
    })
}

fn canonicalize_input(
    session: &mut CudaEngine,
    input: &Tensor,
    spec: &FftPlanSpec,
    canonical: &CanonicalCudaFft,
) -> tenferro_tensor::Result<Option<Tensor>> {
    let mut owner = if is_identity_permutation(&canonical.permutation) {
        None
    } else {
        Some(session.transpose_read(TensorRead::from_tensor(input), &canonical.permutation)?)
    };

    if spec.operation() != FftOperation::C2r {
        let last = canonical
            .canonical_input_shape
            .len()
            .checked_sub(1)
            .ok_or_else(|| {
                tenferro_tensor::Error::invalid_argument(OP, "rank", "FFT requires rank >= 1")
            })?;
        let current_shape = owner
            .as_ref()
            .map_or_else(|| input.shape().to_vec(), |tensor| tensor.shape().to_vec());
        let current_len = current_shape.get(last).copied().ok_or_else(|| {
            tenferro_tensor::Error::Internal("FFT canonical input shape is inconsistent".into())
        })?;
        if current_len != canonical.n {
            let transformed = if current_len > canonical.n {
                let mut limits = current_shape.clone();
                limits[last] = canonical.n;
                let current = owner.as_ref().map_or(input, |tensor| tensor);
                session.slice_read(
                    tenferro_tensor::TensorRead::from_tensor(current),
                    &SliceConfig {
                        starts: vec![0; current_shape.len()],
                        limits,
                        strides: vec![1; current_shape.len()],
                    },
                )?
            } else {
                let current = owner.as_ref().map_or(input, |tensor| tensor);
                let mut tail_shape = current_shape.clone();
                tail_shape[last] = canonical.n - current_len;
                // Padding is semantic zero, not an arithmetic reduction. The
                // input may contain NaN or infinity, and `current - current`
                // would turn those values into NaN instead of producing zero.
                let zero_tail = allocate_cuda_zero_output(session, current.dtype(), &tail_shape)?;
                session.concatenate_read(
                    &[
                        tenferro_tensor::TensorRead::from_tensor(current),
                        tenferro_tensor::TensorRead::from_tensor(&zero_tail),
                    ],
                    last,
                )?
            };
            owner = Some(transformed);
        }
    }

    let actual = owner.as_ref().map_or(input, |tensor| tensor);
    if actual.shape() != canonical.canonical_input_shape {
        return Err(tenferro_tensor::Error::Internal(
            "CUDA FFT canonicalization returned an unexpected shape".into(),
        ));
    }
    Ok(owner)
}

fn canonical_output_shape(
    canonical: &CanonicalCudaFft,
    operation: FftOperation,
) -> tenferro_tensor::Result<Vec<usize>> {
    let rank = canonical.canonical_input_shape.len();
    let last = rank.checked_sub(1).ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument(OP, "rank", "FFT requires rank >= 1")
    })?;
    let mut shape = canonical.canonical_input_shape.clone();
    shape[last] = if matches!(operation, FftOperation::R2cFull | FftOperation::R2cOnesided) {
        canonical
            .n
            .checked_div(2)
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| {
                tenferro_tensor::Error::invalid_argument(
                    OP,
                    "half spectrum length",
                    "overflows usize",
                )
            })?
    } else {
        canonical.n
    };
    checked_shape_product(OP, "canonical output shape", &shape)?;
    Ok(shape)
}

fn allocate_cuda_output(
    session: &mut CudaEngine,
    dtype: DType,
    shape: &[usize],
) -> tenferro_tensor::Result<Tensor> {
    session.alloc_output(dtype, shape).map_err(|source| {
        tenferro_tensor::Error::runtime_state_source(OP, CudaFftPlacementError { source })
    })
}

fn allocate_cuda_zero_output(
    session: &mut CudaEngine,
    dtype: DType,
    shape: &[usize],
) -> tenferro_tensor::Result<Tensor> {
    // The allocation is zero-filled for every dtype it serves, complex included, so the
    // former real-then-cast workaround is gone.
    session.alloc_output(dtype, shape).map_err(|source| {
        tenferro_tensor::Error::runtime_state_source(OP, CudaFftPlacementError { source })
    })
}

fn checked_shape_product(
    op: &'static str,
    role: &'static str,
    shape: &[usize],
) -> tenferro_tensor::Result<usize> {
    shape.iter().try_fold(1usize, |product, &extent| {
        product.checked_mul(extent).ok_or_else(|| {
            tenferro_tensor::Error::invalid_argument(
                op,
                role,
                format!("{role} product overflows usize for shape {shape:?}"),
            )
        })
    })
}

fn is_identity_permutation(permutation: &[usize]) -> bool {
    permutation
        .iter()
        .enumerate()
        .all(|(axis, &mapped)| axis == mapped)
}

fn fft_scale(norm: FftNorm, inverse: bool, n: usize) -> f64 {
    match (norm, inverse) {
        (FftNorm::Backward, false) | (FftNorm::Forward, true) => 1.0,
        (FftNorm::Backward, true) | (FftNorm::Forward, false) => 1.0 / n as f64,
        (FftNorm::Ortho, _) => 1.0 / (n as f64).sqrt(),
    }
}
