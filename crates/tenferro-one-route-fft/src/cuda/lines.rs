//! Which lines each launch of a batched plan transforms.
//!
//! The batching of a middle axis is that of `tenferro-fft`
//! (tensor4all/tenferro-sci-rs `87032c7`,
//! `crates/tenferro-fft/src/cuda/in_place.rs`, MIT OR Apache-2.0).

/// The lines along one axis of a compact, non-empty tensor, in elements.
///
/// A cuFFT batch has one distance, but the lines of a middle axis need two. So
/// one block of lines is a batch, and the blocks are launched one by one. The
/// number of blocks is not part of the plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Lines {
    pub(super) len: usize,
    /// Distance between neighbours within a line.
    pub(super) stride: usize,
    /// Lines in one block, and the distance between them.
    pub(super) batch: usize,
    pub(super) dist: usize,
    blocks: usize,
    block_dist: usize,
}

impl Lines {
    /// The larger of the extents before and after `axis` becomes the batch.
    pub(super) fn new(dims: &[usize], axis: usize) -> Self {
        // No product exceeds the number of elements, which the layout checked.
        let len = dims[axis];
        let inner: usize = dims[..axis].iter().product();
        let outer: usize = dims[axis + 1..].iter().product();
        let (batch, dist, blocks, block_dist) = if outer > inner {
            (outer, inner * len, inner, 1)
        } else {
            (inner, 1, outer, inner * len)
        };
        Self {
            len,
            stride: inner,
            batch,
            dist,
            blocks,
            block_dist,
        }
    }

    /// Whether there is a single line, which no smaller batch can split.
    pub(super) fn is_single(&self) -> bool {
        self.batch == 1 && self.blocks == 1
    }

    /// Splits the batch into runs of equal launches. `plan` returns a plan for
    /// at most the given number of lines and how many it takes, at least one.
    pub(super) fn split<P, E>(
        &self,
        mut plan: impl FnMut(usize) -> Result<(P, usize), E>,
    ) -> Result<Vec<Run<P>>, E> {
        let mut runs = Vec::new();
        let mut first = 0;
        while first < self.batch {
            let rest = self.batch - first;
            let (plan, lines) = plan(rest)?;
            let launches = rest / lines;
            runs.push(Run {
                plan,
                first,
                lines,
                launches,
            });
            first += launches * lines;
        }
        Ok(runs)
    }

    /// The first element of every launch, with its plan.
    pub(super) fn launches<'a, P>(
        &'a self,
        runs: &'a [Run<P>],
    ) -> impl Iterator<Item = (&'a P, usize)> {
        (0..self.blocks).flat_map(move |block| {
            runs.iter().flat_map(move |run| {
                (0..run.launches).map(move |launch| {
                    let line = run.first + launch * run.lines;
                    (&run.plan, block * self.block_dist + line * self.dist)
                })
            })
        })
    }
}

/// Launches of one plan that follow each other within every block.
#[derive(Debug)]
pub(super) struct Run<P> {
    pub(super) plan: P,
    first: usize,
    lines: usize,
    launches: usize,
}

#[cfg(test)]
mod tests;
