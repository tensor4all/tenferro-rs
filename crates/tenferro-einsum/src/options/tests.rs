use super::*;
use crate::EinsumOptimize;

#[test]
fn contraction_path_and_conjugation_mask_coexist() {
    let path = vec![(1, 2), (0, 1)];
    let options = EinsumOptions::default()
        .optimize(EinsumOptimize::Path(path.clone()))
        .conj(ConjMask::new([Conj::Yes, Conj::No]));
    assert!(matches!(&options.optimize, EinsumOptimize::Path(actual) if actual == &path));
    assert_eq!(options.conj.get(0), Conj::Yes);
    assert_eq!(options.conj.get(1), Conj::No);
}
