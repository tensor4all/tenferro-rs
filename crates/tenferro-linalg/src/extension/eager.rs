use std::sync::Arc;

use tenferro_ad::error::Result;
use tenferro_ad::extension::{
    apply_eager_with_targeted_extension_in_session, EagerExtensionBackendKind, EagerExtensionTarget,
};
use tenferro_ad::{EagerSession, EagerTensor};
use tenferro_cpu::CpuEngine;
#[cfg(feature = "cuda")]
use tenferro_gpu::cuda::CudaEngine;
use tenferro_runtime::ExtensionModule;

use super::{eager_runtime_config_error, extension_module, LinalgExtensionOp, LinalgOp};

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
        EagerExtensionBackendKind::Cuda => {
            #[cfg(feature = "cuda")]
            {
                extension_module::<CudaEngine>(target.into_engine_id())
                    .map_err(eager_runtime_config_error)
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err(tenferro_runtime::Error::unsupported(
                    "tenferro_linalg::eager_extension_module",
                    tenferro_runtime::ErrorPhase::Execution,
                    format!(
                        "tenferro-linalg was built without its cuda feature; cannot serve engine {}",
                        target.engine_id().as_str()
                    ),
                ))
            }
        }
    }
}
