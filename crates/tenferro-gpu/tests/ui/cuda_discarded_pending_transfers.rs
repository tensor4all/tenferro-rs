#![deny(unused_must_use)]

use tenferro_gpu::cuda::{
    download_pending, upload_pending, CudaRuntime, PinnedHostBuffer, PublicationError,
    SourcePublication, TransferSubmitError,
};
use tenferro_tensor::Tensor;

fn upload_discarded(
    runtime: &CudaRuntime,
    source: PinnedHostBuffer,
    destination: Tensor,
) -> Result<(), TransferSubmitError> {
    upload_pending(runtime, source, destination)?;
    Ok(())
}

fn download_discarded(
    runtime: &CudaRuntime,
    value: Tensor,
    buffer: PinnedHostBuffer,
) -> Result<(), TransferSubmitError> {
    download_pending(runtime, value, buffer)?;
    Ok(())
}

fn publication_discarded(
    publication: &SourcePublication,
    buffer: PinnedHostBuffer,
) -> Result<(), PublicationError> {
    publication.download_into(buffer)?;
    Ok(())
}

fn main() {
    let _ = (upload_discarded, download_discarded, publication_discarded);
}
