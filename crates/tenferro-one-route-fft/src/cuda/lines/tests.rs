use std::convert::Infallible;

use super::*;

/// How often each line is transformed, by its first element, if a plan takes at
/// most `limit` lines; and the batches that were asked for.
fn covered(dims: &[usize], axis: usize, limit: usize) -> (Vec<usize>, Vec<usize>) {
    let lines = Lines::new(dims, axis);
    let mut asked = Vec::new();
    let runs = lines
        .split(|rest| {
            asked.push(rest);
            let taken = rest.min(limit);
            Ok::<_, Infallible>((taken, taken))
        })
        .unwrap();
    let elements: usize = dims.iter().product();
    let mut seen = vec![0; elements];
    for (&batch, start) in lines.launches(&runs) {
        for line in 0..batch {
            for index in 0..lines.len {
                // cuFFT addresses element `index` of line `line` like this.
                seen[start + line * lines.dist + index * lines.stride] += 1;
            }
        }
    }
    (seen, asked)
}

#[test]
fn every_element_is_transformed_once() {
    let shapes: [&[usize]; 9] = [
        &[7],
        &[4, 3],
        &[3, 4],
        &[3, 5, 1],
        &[3, 5, 2],
        &[3, 5, 4],
        &[1, 5, 1],
        &[2, 3, 4, 5],
        &[2, 1, 3, 1, 2, 2, 1, 3],
    ];
    for dims in shapes {
        for axis in 0..dims.len() {
            for limit in [1, 2, 3, usize::MAX] {
                let (seen, _) = covered(dims, axis, limit);
                assert!(seen.iter().all(|&n| n == 1), "{dims:?} {axis} {limit}");
            }
        }
    }
}

#[test]
fn a_line_follows_its_axis() {
    let lines = Lines::new(&[3, 5, 4], 1);
    // Elements of a line differ in the second index only.
    assert_eq!((lines.len, lines.stride), (5, 3));
    // The other branch: the lines of one block differ in the last index.
    assert_eq!((lines.batch, lines.dist), (4, 15));
    assert_eq!((lines.blocks, lines.block_dist), (3, 1));
}

#[test]
fn the_number_of_blocks_does_not_change_the_plan() {
    let plan = |dims: &[usize]| {
        let lines = Lines::new(dims, 1);
        (lines.len, lines.stride, lines.batch, lines.dist)
    };
    assert_eq!(plan(&[3, 5, 1]), plan(&[3, 5, 2]));
    assert_ne!(plan(&[3, 5, 1]), plan(&[3, 5, 4]));
    let launches = |dims: &[usize]| {
        let lines = Lines::new(dims, 1);
        let runs = lines.split(|rest| Ok::<_, Infallible>(((), rest))).unwrap();
        let starts: Vec<usize> = lines.launches(&runs).map(|(_, start)| start).collect();
        starts
    };
    assert_eq!(launches(&[3, 5, 1]), [0]);
    assert_eq!(launches(&[3, 5, 2]), [0, 15]);
    assert_eq!(launches(&[3, 5, 4]), [0, 1, 2]);
}

#[test]
fn only_what_is_left_gets_a_plan_of_its_own() {
    assert_eq!(covered(&[7, 2], 1, 3).1, [7, 1]);
    assert_eq!(covered(&[6, 2], 1, 3).1, [6]);
    assert_eq!(covered(&[6, 2], 1, 100).1, [6]);
}

#[test]
fn a_failed_plan_ends_the_split() {
    let lines = Lines::new(&[7, 2], 1);
    let failed = lines.split(|rest| if rest == 7 { Ok(((), 4)) } else { Err(rest) });
    assert_eq!(failed.unwrap_err(), 3);
}

#[test]
fn a_single_line_cannot_be_split() {
    assert!(Lines::new(&[1, 9, 1], 1).is_single());
    assert!(!Lines::new(&[2, 9, 1], 1).is_single());
    assert!(!Lines::new(&[1, 9, 2], 1).is_single());
}
