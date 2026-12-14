//! The order in which an allocating dot-general reserves its cuTENSOR workspace and its output
//! (#2998, #3030, PR #3096).
//!
//! The entry is the one an eager two-operand einsum on CUDA reaches (`artensor`'s `Instr::Einsum`
//! -> `tenferro-einsum` `einsum_read_subscripts` / `einsum_subscripts` -> the binary shortcut or
//! the tree's `binary_contract` -> [`tenferro_tensor::TensorDot::dot_general_read`]). Its chain is
//! `CudaEngine::dot_general_read` -> `dot_general_allocating` -> `submit_dot_allocating` ->
//! `Cutensor::contract_allocating` -> `workspace::run_with_workspace_and_output` ->
//! `run_with_workspace`, and `run_with_workspace_and_output` allocates whichever of workspace or
//! output is larger first (workspace first when `workspace_bytes > output_bytes`, output first
//! otherwise).
//!
//! A host cannot open a CUDA engine, so the test reads the chain where it is written: each link
//! must call the next one, and no link outside `run_with_workspace_and_output` may allocate the
//! destination before the helper chooses the largest-first order. Reverting any link fails it: a
//! pre-allocated output handed to `submit_dot`, an `alloc_tensor` before `contract_allocating`,
//! `alloc_output` before `run_with_workspace_and_output`, or missing the largest-first branch.
//! The helper's run-time order is asserted separately by `cuda::cutensor::workspace::tests::
//! workspace_is_borrowed_before_output_allocation_and_released_on_every_exit_path` and
//! `small_workspace_reserves_large_output_first_avoiding_gap_offset`.

const STRUCTURAL: &str = include_str!("../../structural.rs");
const CUTENSOR: &str = include_str!("../../cutensor.rs");
const WORKSPACE: &str = include_str!("../../cutensor/workspace.rs");

/// The body of the first item whose text starts with `signature`, from its opening brace to the
/// matching closing one, with `//` comments removed so prose cannot satisfy or break a check.
fn body_of(source: &str, signature: &str) -> String {
    let start = source
        .find(signature)
        .unwrap_or_else(|| panic!("`{signature}` is not in the source"));
    let code: String = source[start..]
        .lines()
        .map(|line| line.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    let open = code
        .find('{')
        .unwrap_or_else(|| panic!("`{signature}` has no body"));
    let mut depth = 0usize;
    for (offset, ch) in code[open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return code[open..=open + offset].to_owned();
                }
            }
            _ => {}
        }
    }
    panic!("`{signature}` has an unbalanced body");
}

fn position(body: &str, needle: &str, link: &str) -> usize {
    body.find(needle)
        .unwrap_or_else(|| panic!("{link} no longer contains `{needle}`"))
}

/// Allocation calls that would create the destination (or any device block) on the entry.
const ALLOCATIONS: [&str; 5] = [
    "alloc_tensor(",
    "alloc_zeroed_buffer(",
    "alloc_zeroed(",
    "alloc_uninit",
    "submit_dot(",
];

#[test]
fn dot_general_read_borrows_the_cutensor_workspace_before_allocating_its_output() {
    // 1. The trait entry the einsum route calls goes to the allocating path, not to a
    //    pre-allocated `submit_dot`.
    let read = body_of(STRUCTURAL, "    fn dot_general_read(\n");
    position(&read, "self.dot_general_allocating(", "`dot_general_read`");
    for allocation in ALLOCATIONS {
        assert!(
            !read.contains(allocation),
            "`dot_general_read` allocates (`{allocation}`) before `contract_allocating`"
        );
    }

    // 2. `dot_general_allocating` stages the operands and hands over without allocating.
    let allocating = body_of(STRUCTURAL, "    fn dot_general_allocating(\n");
    position(
        &allocating,
        "self.submit_dot_allocating(",
        "`dot_general_allocating`",
    );
    for allocation in ALLOCATIONS {
        assert!(
            !allocating.contains(allocation),
            "`dot_general_allocating` allocates (`{allocation}`) before `contract_allocating`"
        );
    }

    // 3. `submit_dot_allocating` allocates the destination only through the closure it hands to
    //    `contract_allocating`. The one allocation before that call is the empty-contraction
    //    answer, which returns without a plan or workspace.
    let submit = body_of(STRUCTURAL, "    fn submit_dot_allocating(\n");
    let contract = position(
        &submit,
        "cutensor.contract_allocating(",
        "`submit_dot_allocating`",
    );
    let (before, call) = submit.split_at(contract);
    for allocation in ALLOCATIONS {
        for (at, _) in before.match_indices(allocation) {
            let line_start = before[..at].rfind('\n').map_or(0, |newline| newline + 1);
            assert!(
                before[line_start..at].trim_start().starts_with("return "),
                "`submit_dot_allocating` allocates (`{allocation}`) before \
                 `contract_allocating` orders workspace and output"
            );
        }
    }
    let call = &call[..position(call, ")?;", "the `contract_allocating` call")];
    position(
        call,
        "|runtime| alloc_zeroed_buffer(runtime, out_bytes)",
        "the `contract_allocating` call",
    );

    // 4. `contract_allocating` calls its `alloc_output` only from inside
    //    `run_with_workspace_and_output`.
    let cutensor = body_of(CUTENSOR, "    pub(crate) fn contract_allocating<E>(\n");
    let scope = position(
        &cutensor,
        "workspace::run_with_workspace_and_output(",
        "`Cutensor::contract_allocating`",
    );
    let calls: Vec<usize> = cutensor
        .match_indices("alloc_output(")
        .map(|(at, _)| at)
        .collect();
    assert_eq!(
        calls.len(),
        1,
        "`contract_allocating` calls `alloc_output` outside the largest-first helper"
    );
    assert!(
        calls[0] > scope,
        "`contract_allocating` allocates the output before calling `run_with_workspace_and_output`"
    );

    // 5. The helper chooses largest-first: `if workspace_bytes > output_bytes` borrows the
    //    workspace before `alloc_output()`, while the `else` branch allocates the output before
    //    borrowing the smaller workspace.
    let helper = body_of(WORKSPACE, "pub(crate) fn run_with_workspace_and_output<");
    let branch = position(
        &helper,
        "if workspace_bytes > output_bytes",
        "`run_with_workspace_and_output`",
    );
    let else_pos = position(&helper, "} else {", "`run_with_workspace_and_output`");
    assert!(
        branch < else_pos,
        "`run_with_workspace_and_output` must branch on `workspace_bytes > output_bytes`"
    );
    let ws_first = &helper[branch..else_pos];
    let borrow = position(
        ws_first,
        "run_with_workspace(pool, workspace_bytes,",
        "workspace-first branch",
    );
    let output = position(ws_first, "alloc_output()", "workspace-first branch");
    assert!(
        borrow < output,
        "workspace-first branch allocates the output before borrowing the workspace"
    );
    let out_first = &helper[else_pos..];
    let out_alloc = position(out_first, "alloc_output()", "output-first branch");
    let out_borrow = position(
        out_first,
        "run_with_workspace(pool, workspace_bytes,",
        "output-first branch",
    );
    assert!(
        out_alloc < out_borrow,
        "output-first branch borrows the workspace before allocating the output"
    );
    let with_workspace = body_of(WORKSPACE, "pub(crate) fn run_with_workspace<");
    let take = position(&with_workspace, "pool.take(bytes)?", "`run_with_workspace`");
    let launch = position(
        &with_workspace,
        "launch(Some(&buffer))",
        "`run_with_workspace`",
    );
    assert!(
        take < launch,
        "`run_with_workspace` runs its scope before taking the workspace"
    );
}
