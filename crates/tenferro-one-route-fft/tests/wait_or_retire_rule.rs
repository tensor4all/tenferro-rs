//! The decision rule and the host checks of the example `cuda_wait_or_retire`,
//! on fixed samples and without a device.

#[path = "../examples/cuda_wait_or_retire/decision.rs"]
mod decision;
#[allow(dead_code)]
#[path = "../examples/cuda_wait_or_retire/host.rs"]
mod host;

use decision::{decide, Case, Decision, Outcome, Samples, PAIRS};
use host::{load, others, State};

fn case(speedup: f64, band: f64) -> Case {
    Case { speedup, band }
}

/// Pairs whose control differs by `noise` in the last `noisy` of them.
fn samples(retire: f64, noise: f64, noisy: usize) -> Samples {
    let mut second = vec![2.0; PAIRS];
    second[PAIRS - noisy..].fill(2.0 * (1.0 + noise));
    Samples {
        wait: vec![4.0; PAIRS],
        retire: vec![4.0 * retire; PAIRS],
        first: vec![2.0; PAIRS],
        second,
    }
}

#[test]
fn the_speedup_is_the_median_of_the_pairs() {
    let mut fixed = samples(0.75, 0.0, 0);
    assert_eq!(fixed.evaluate(), Ok(case(0.25, 0.0)));
    // The ratios count, and not the ratio of the medians.
    for (index, (wait, retire)) in fixed.wait.iter_mut().zip(&mut fixed.retire).enumerate() {
        *wait = 2.0_f64.powi(index as i32);
        *retire = *wait * if index < PAIRS / 2 { 0.5 } else { 1.0 };
    }
    // The middle values are 0.5 and 1.
    assert_eq!(fixed.evaluate(), Ok(case(0.25, 0.0)));
}

#[test]
fn the_band_is_the_95th_percentile_of_the_control() {
    // Of 30 values the 29th is the first that 95 % do not exceed.
    assert_eq!(samples(1.0, 0.5, 1).evaluate(), Ok(case(0.0, 0.0)));
    assert_eq!(samples(1.0, 0.5, 2).evaluate(), Ok(case(0.0, 0.5)));
    // A control that gets faster is noise too.
    assert_eq!(samples(1.0, -0.5, 2).evaluate(), Ok(case(0.0, 0.5)));
}

#[test]
fn missing_pairs_and_impossible_times_are_refused() {
    let mut few = samples(1.0, 0.0, 0);
    few.wait.pop();
    assert!(few.evaluate().is_err());
    few.retire.pop();
    assert!(few.evaluate().is_err());
    for time in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut wrong = samples(1.0, 0.0, 0);
        wrong.second[3] = time;
        assert!(wrong.evaluate().is_err(), "{time}");
    }
}

#[test]
fn an_outcome_compares_with_the_gain_and_the_own_band() {
    for (speedup, band, outcome) in [
        (0.10, 0.02, Outcome::Gains),
        (0.0999, 0.02, Outcome::Within),
        (-0.02, 0.02, Outcome::Within),
        (-0.0201, 0.02, Outcome::Regresses),
        (0.5, 0.10, Outcome::Unstable),
        (-0.5, 0.0999, Outcome::Regresses),
    ] {
        assert_eq!(case(speedup, band).outcome(), outcome, "{speedup} {band}");
    }
}

#[test]
fn retirement_needs_one_gain_and_no_regression() {
    let (gains, within) = (case(0.3, 0.02), case(0.05, 0.02));
    let (regresses, unstable) = (case(-0.03, 0.02), case(0.3, 0.2));
    for (cases, decision) in [
        ([within, gains, within], Decision::Retire),
        ([within; 3], Decision::Wait),
        ([gains, gains, regresses], Decision::Wait),
        ([gains, gains, unstable], Decision::Repeat),
        ([regresses, within, unstable], Decision::Repeat),
    ] {
        assert_eq!(decide(&cases, 3), decision, "{cases:?}");
    }
    assert_eq!(
        decide(&[gains; 2], 3),
        Decision::Repeat,
        "a case is missing"
    );
    assert_eq!(decide(&[], 0), Decision::Wait);
}

#[test]
fn a_host_qualifies_if_it_is_quiet_and_the_process_is_pinned() {
    assert_eq!(others("12\n 7 \n\n", 7), Ok(vec![12]));
    assert_eq!(others("", 7), Ok(vec![]));
    assert!(others("[N/A]", 7).is_err());
    assert_eq!(load("1.98 2.40 3.00 1/999 1234\n"), Ok(1.98));
    assert!(load("").is_err());

    let quiet = State {
        load: 2.0,
        ..State::default()
    };
    assert_eq!((quiet.violation(), quiet.refusal("3")), (None, None));
    assert!(quiet.refusal("0-7").is_some());
    assert!(quiet.refusal("3,5").is_some());
    let busy = State {
        load: 2.01,
        ..quiet.clone()
    };
    assert!(busy.refusal("3").is_some());
    assert_eq!(busy.violation(), None, "the load counts at the start only");
    let shared = State {
        others: vec![12],
        ..quiet
    };
    assert!(shared.violation().is_some() && shared.refusal("3").is_some());
}
