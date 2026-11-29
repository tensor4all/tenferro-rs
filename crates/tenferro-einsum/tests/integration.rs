#[path = "integration/broadcast_vjp.rs"]
mod broadcast_vjp;
#[path = "integration/cuda_eager_tensor.rs"]
mod cuda_eager_tensor;
#[path = "integration/cuda_sampled_einsum.rs"]
mod cuda_sampled_einsum;
#[path = "integration/deterministic_path.rs"]
mod deterministic_path;
#[path = "integration/eager_tensor.rs"]
mod eager_tensor;
#[path = "integration/error_public.rs"]
mod error_public;
#[path = "integration/many_operand_vjp.rs"]
mod many_operand_vjp;
#[path = "integration/prepared_plan_replay.rs"]
mod prepared_plan_replay;
#[path = "integration/public_surface_contract.rs"]
mod public_surface_contract;
#[path = "integration/runtime_buffer_pool.rs"]
mod runtime_buffer_pool;
#[path = "integration/sampled_einsum.rs"]
mod sampled_einsum;
#[path = "integration/sampled_einsum_ad.rs"]
mod sampled_einsum_ad;
#[path = "integration/session_plan.rs"]
mod session_plan;
#[path = "integration/shape_constraints.rs"]
mod shape_constraints;
#[path = "integration/sliced_einsum.rs"]
mod sliced_einsum;
#[path = "integration/small_contraction.rs"]
mod small_contraction;
#[path = "integration/support.rs"]
mod support;
#[path = "integration/trace_context_einsum.rs"]
mod trace_context_einsum;
#[path = "integration/traced_correctness.rs"]
mod traced_correctness;
#[path = "integration/traced_graph_cache.rs"]
mod traced_graph_cache;
