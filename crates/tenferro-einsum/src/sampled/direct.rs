//! A pair step on the host that reads its operand rows in place (#2858).
//!
//! The gathered route copies, per chunk, the rows `left_rows[p]` /
//! `right_rows[p]` of both operand slots into temporaries and contracts the
//! temporaries. When the slots already hold each row as a compact GEMM block
//! (`PairStep::gemm`), a row is the contiguous range `[r * block, (r + 1) *
//! block)` of the slot's own storage, so one `cpueinsum::GroupedGemmJob` per
//! `(pair, batch)` carries `lhs_offset` / `rhs_offset` into that storage and
//! nothing is copied. The jobs cover the step result exactly once.

use cpueinsum::{GroupedGemmJob, GroupedPlan};
use tenferro_tensor::{Complex32, Complex64, DType, Engine, Tensor, TensorRead};

use super::plan::{PairGemm, PairStep};
use crate::{Error, Result};

/// One job per `(pair, batch)` with offsets into the slot storage.
pub(super) fn pair_jobs(step: &PairStep, gemm: PairGemm) -> Vec<GroupedGemmJob> {
    let PairGemm { m, k, n, batch } = gemm;
    let mut jobs = Vec::with_capacity(step.rows() * batch);
    for (p, (&lr, &rr)) in step.left_rows.iter().zip(&step.right_rows).enumerate() {
        let (lhs, rhs, out) = (
            lr * gemm.left_block(),
            rr * gemm.right_block(),
            p * gemm.out_block(),
        );
        jobs.extend((0..batch).map(|b| {
            GroupedGemmJob::new(lhs + b * m * k, rhs + b * k * n, out + b * m * n, m, k, n)
        }));
    }
    jobs
}

/// The step result read in place, or `None` when the gathered route must run:
/// a non-host engine or operand, or a dtype outside the four BLAS scalars.
pub(super) fn pairs_in_place(
    step: &PairStep,
    gemm: PairGemm,
    left: &TensorRead<'_>,
    right: &TensorRead<'_>,
    exec: &mut dyn Engine,
) -> Result<Option<Tensor>> {
    let dtype = left.dtype();
    if right.dtype() != dtype {
        return Ok(None);
    }
    macro_rules! run {
        ($ty:ty, $one:expr) => {{
            let (Ok(lhs), Ok(rhs)) = (left.as_slice::<$ty>(), right.as_slice::<$ty>()) else {
                return Ok(None);
            };
            let plan = GroupedPlan::<$ty>::new(&pair_jobs(step, gemm), &Default::default())
                .map_err(|e| Error::planning(format!("grouped pair plan: {e}")))?;
            let mut out = vec![<$ty>::default(); step.rows() * gemm.out_block()];
            let ran = tenferro_cpu::with_cpu_engine(exec, |cpu| {
                cpu.with_contraction_exec(|cpu_exec, _, _| {
                    plan.execute_into(cpu_exec, $one, lhs, rhs, &mut out)
                        .map_err(|e| {
                            tenferro_tensor::Error::runtime_state(
                                super::OP,
                                format!("grouped pair step: {e}"),
                            )
                        })
                })
            });
            match ran {
                None => return Ok(None),
                Some(done) => {
                    done?;
                }
            }
            Ok(Some(Tensor::from_vec_col_major(
                step.out_shape.clone(),
                out,
            )?))
        }};
    }
    match dtype {
        DType::F32 => run!(f32, 1.0),
        DType::F64 => run!(f64, 1.0),
        DType::C32 => run!(Complex32, Complex32::new(1.0, 0.0)),
        DType::C64 => run!(Complex64, Complex64::new(1.0, 0.0)),
        _ => Ok(None),
    }
}
