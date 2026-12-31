# tenferro-hdf5

Thin HDF5 payload adapter for tenferro tensors: write a host-resident tensor to an
HDF5 dataset and read it back, with the dtype and shape recorded in the file.

The crate has `default = []`. The adapter is enabled by the `hdf5` feature, which
pulls in the published [`hdf5-rt`](https://crates.io/crates/hdf5-rt) binding.
`hdf5-rt` loads `libhdf5` at run time, so building needs no HDF5 headers or library;
only running the adapter does.

```toml
[dependencies]
tenferro-hdf5 = { version = "0.19.1", features = ["hdf5"] }
```

Tensors whose payload lives in a backend buffer are rejected rather than silently
transferred. The on-disk schema, supported dtypes and error cases are described in the
[crate documentation](https://docs.rs/tenferro-hdf5).

Licensed under MIT OR Apache-2.0.
