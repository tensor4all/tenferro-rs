use super::{elements, part};

#[test]
fn a_part_of_the_scratch_is_whole_lines_or_an_error() {
    assert_eq!(part::<f64>(0).unwrap(), 0);
    assert_eq!(part::<f64>(1).unwrap(), 64);
    assert_eq!(part::<f64>(9).unwrap(), 128);
    assert!(part::<f64>(usize::MAX / 8).is_err());
    assert!(part::<f64>(usize::MAX).is_err());
}

#[test]
fn elements_beyond_a_part_are_an_error() {
    let mut bytes = [std::mem::MaybeUninit::<u8>::uninit(); 64];
    assert!(elements::<u8>(&mut bytes, 64).is_ok());
    assert!(elements::<u8>(&mut bytes, 65).is_err());
}
