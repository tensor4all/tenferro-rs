use std::sync::Arc;

use tenferro_ad::error::{Error, Result};
use tenferro_ad::extension::{
    apply_eager_with_targeted_extension_in_session, EagerExtensionBackendKind, EagerExtensionTarget,
};
use tenferro_ad::{EagerSession, EagerTensor};
use tenferro_cpu::CpuEngine;
#[cfg(feature = "cuda")]
use tenferro_gpu::cuda::CudaEngine;
use tenferro_runtime::{ErrorPhase, ExtensionModule};

use super::{extension_module, LinalgExtensionOp, LinalgOp};

pub(crate) fn apply_linalg_eager_in_session(
    session: &mut EagerSession<'_>,
    op: LinalgOp,
    inputs: &[&EagerTensor],
) -> Result<Vec<EagerTensor>> {
    let op = Arc::new(LinalgExtensionOp::new(op));
    apply_eager_with_targeted_extension_in_session(session, op, inputs, eager_extension_module)
}

fn eager_extension_module(target: EagerExtensionTarget) -> Result<Arc<dyn ExtensionModule>> {
    match target.backend_kind() {
        EagerExtensionBackendKind::Cpu => extension_module::<CpuEngine>(target.into_engine_id())
            .map_err(eager_runtime_config_error),
        #[cfg(feature = "cuda")]
        EagerExtensionBackendKind::Cuda => extension_module::<CudaEngine>(target.into_engine_id())
            .map_err(eager_runtime_config_error),
        kind => Err(tenferro_runtime::Error::unsupported(
            "tenferro_linalg::eager_extension_module",
            ErrorPhase::Execution,
            format!("no eager extension module for backend kind {kind:?}"),
        )),
    }
}

fn eager_runtime_config_error(source: tenferro_runtime::RuntimeConfigError) -> Error {
    Error::runtime_state_source(
        "tenferro_linalg::eager_extension_module",
        ErrorPhase::Execution,
        source,
    )
}
