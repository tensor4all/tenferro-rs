use std::{
    alloc::{GlobalAlloc, Layout as AllocLayout, System},
    cell::Cell,
};

use tenferro_core::op::{Dim, Dims, Error, Meta, Metas, Op, Shapes};
use tenferro_core::tensor::DType;

struct CountingAlloc;
// Per thread: the test harness allocates on its own threads.
thread_local! { static ALLOCS: Cell<usize> = const { Cell::new(0) }; }

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        ALLOCS.with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: AllocLayout) -> *mut u8 {
        ALLOCS.with(|n| n.set(n.get() + 1));
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        ALLOCS.with(|n| n.set(n.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[derive(Debug)]
struct Rank8;

impl Op for Rank8 {
    fn infer(&self, cx: &mut Shapes, inputs: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
        let [x] = inputs else {
            return Err(Error::Shape);
        };
        let mut dims = [Dim::new(1); 8];
        for (slot, &dim) in dims.iter_mut().zip(x.dims.iter()) {
            *slot = cx.mul(dim, Dim::new(1))?;
        }
        outputs.push(Meta::new(DType::F64, Dims::from(&dims[..])));
        Ok(())
    }

    fn run(&self, _: tenferro_core::op::Call<'_>) -> Result<(), Error> {
        Ok(())
    }
}

#[test]
fn concrete_inference_at_rank_eight_does_not_allocate() {
    let input = Meta::new(DType::F64, Dims::new(&[2, 3, 2, 3, 2, 3, 2, 3]));
    let mut shapes = Shapes::new();
    let mut metas = Metas::new();
    ALLOCS.with(|n| n.set(0));
    Rank8
        .infer(&mut shapes, std::slice::from_ref(&input), &mut metas)
        .unwrap();
    let allocations = ALLOCS.with(Cell::get);
    assert_eq!(allocations, 0);
    assert_eq!(metas.len(), 1);
    assert_eq!(metas[0].dims, input.dims);
}
