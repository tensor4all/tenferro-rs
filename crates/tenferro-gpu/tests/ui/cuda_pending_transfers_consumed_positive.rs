#![deny(unused_must_use)]

use tenferro_gpu::cuda::{
    download_pending, upload_pending, CudaRuntime, PinnedHostBuffer, SourcePublication,
};
use tenferro_tensor::Tensor;

fn upload_waited(runtime: &CudaRuntime, source: PinnedHostBuffer, destination: Tensor) {
    if let Ok(handle) = upload_pending(runtime, source, destination) {
        let _ = handle.wait();
    }
}

fn download_waited(runtime: &CudaRuntime, value: Tensor, buffer: PinnedHostBuffer) {
    if let Ok(handle) = download_pending(runtime, value, buffer) {
        let _ = handle.wait();
    }
}

fn publication_waited(publication: &SourcePublication, buffer: PinnedHostBuffer) {
    if let Ok(handle) = publication.download_into(buffer) {
        let _ = handle.wait();
    }
}

fn upload_dropped(runtime: &CudaRuntime, source: PinnedHostBuffer, destination: Tensor) {
    let handle = upload_pending(runtime, source, destination).expect("submitted");
    drop(handle);
}

fn download_dropped(runtime: &CudaRuntime, value: Tensor, buffer: PinnedHostBuffer) {
    let handle = download_pending(runtime, value, buffer).expect("submitted");
    drop(handle);
}

fn publication_dropped(publication: &SourcePublication, buffer: PinnedHostBuffer) {
    let handle = publication.download_into(buffer).expect("submitted");
    drop(handle);
}

fn main() {
    let _ = (
        upload_waited,
        download_waited,
        publication_waited,
        upload_dropped,
        download_dropped,
        publication_dropped,
    );
}
