#![cfg(feature = "cuda")]

#[path = "cuda_fft/cache.rs"]
mod cache;
#[path = "cuda_fft/common.rs"]
mod common;
#[path = "cuda_fft/concrete.rs"]
mod concrete;
#[cfg(feature = "autodiff")]
#[path = "../../tenferro-gpu/tests/support/dlpack_producer.rs"]
mod dlpack_producer;
#[path = "cuda_fft/eager.rs"]
mod eager;
#[path = "cuda_fft/in_place.rs"]
mod in_place;
#[path = "cuda_fft/traced.rs"]
mod traced;
#[path = "cuda_fft/validation.rs"]
mod validation;
#[path = "cuda_fft/zero_batch.rs"]
mod zero_batch;

#[path = "cuda_fft/support.rs"]
mod support;
