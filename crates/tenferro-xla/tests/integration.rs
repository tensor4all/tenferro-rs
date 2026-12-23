#[cfg(feature = "pjrt")]
use std::sync::{Mutex, MutexGuard, OnceLock};

#[cfg(feature = "pjrt")]
fn pjrt_env_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(())).lock().unwrap()
}

#[path = "integration/extension_ad_lowering.rs"]
mod extension_ad_lowering;
#[path = "integration/extension_lowering.rs"]
mod extension_lowering;
#[path = "integration/kernel_count_report.rs"]
mod kernel_count_report;
#[path = "integration/pjrt_env.rs"]
mod pjrt_env;
#[path = "integration/pjrt_execution.rs"]
mod pjrt_execution;
#[path = "integration/pjrt_feature_gate.rs"]
mod pjrt_feature_gate;
#[path = "integration/public_api.rs"]
mod public_api;
#[path = "integration/source_contract.rs"]
mod source_contract;
#[path = "integration/stablehlo_lowering.rs"]
mod stablehlo_lowering;
#[path = "integration/unsupported.rs"]
mod unsupported;
#[path = "integration/xla_tool_execution.rs"]
mod xla_tool_execution;
