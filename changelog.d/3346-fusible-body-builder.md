### Breaking changes

- **`ExtensionOp::fusible_elementwise_body` returns `Option<FusibleBody>`** (#3346): it returned the backend plan type `ElementwiseFusionPlan`, which was `#[doc(hidden)]`. Build the body with `FusibleBody::builder`, which with `FusibleBodyBuilder`, `FusibleValue` and `FusibleOp` is public in `tenferro_tensor::fusible` and re-exported from `tenferro_runtime::extension`. Code that keeps the default `None` is not affected. Bodies cannot carry scalar constants yet; constants follow later.
