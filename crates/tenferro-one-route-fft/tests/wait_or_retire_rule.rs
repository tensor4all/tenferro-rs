//! The decision rule and the host checks of the example `cuda_wait_or_retire`,
//! on fixed samples and without a device.

#[path = "../examples/cuda_wait_or_retire/decision.rs"]
mod decision;
#[allow(dead_code)]
#[path = "../examples/cuda_wait_or_retire/host.rs"]
mod host;

use decision::{decide, Case, Decision, Outcome, Samples, PAIRS};
use host::{is_pinned, jobs_of_others, load, others, Job, State};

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

fn job(id: &str, waits_for: Option<&str>) -> Job {
    Job {
        id: id.into(),
        user: "somebody".into(),
        waits_for: waits_for.map(str::to_owned),
    }
}

#[test]
fn the_state_of_a_host_is_read_from_what_its_tools_print() {
    assert_eq!(others("12\n 7 \n\n", 7), Ok(vec![12]));
    assert_eq!(others("", 7), Ok(vec![]));
    assert!(others("[N/A]", 7).is_err());
    assert_eq!(load("1.98 2.40 3.00 1/999 1234\n"), Ok(1.98));
    assert!(load("").is_err());
    assert!(is_pinned("3"));
    for cores in ["", "0-7", "3,5"] {
        assert!(!is_pinned(cores), "{cores}");
    }

    let list = "1|me|RUNNING|None\n2|somebody|RUNNING|None\n\n\
                3|me|PENDING|Priority\n4|somebody|PENDING|Resources\n\
                4|somebody|PENDING|Resources\n";
    let expected = vec![job("2", None), job("4", Some("Resources"))];
    assert_eq!(jobs_of_others(list, "me"), Ok(expected));
    assert_eq!(jobs_of_others("\n", "me"), Ok(vec![]));
    assert!(jobs_of_others("error", "me").is_err());
}

#[test]
fn a_block_needs_a_quiet_machine() {
    // The limit itself is quiet.
    let quiet = State {
        load: 2.0,
        ..State::default()
    };
    assert_eq!((quiet.violation(), quiet.needed_by()), (None, None));
    let busy = State {
        load: 2.01,
        ..quiet.clone()
    };
    assert!(busy.violation().is_some());
    let shared = State {
        others: vec![12],
        ..quiet.clone()
    };
    assert!(shared.violation().is_some());
    let with = |job| State {
        jobs: vec![job],
        ..quiet.clone()
    };
    // Others that work here are waited for. This job ends for those that wait
    // for it, but not for those that wait for something else.
    let running = with(job("1", None));
    assert!(running.violation().is_some() && running.needed_by().is_none());
    for (reason, ends) in [
        ("Resources", true),
        ("Priority", true),
        ("Dependency", false),
        ("BeginTime", false),
    ] {
        let waiting = with(job("2", Some(reason)));
        assert_eq!(waiting.violation(), None);
        assert_eq!(waiting.needed_by().is_some(), ends, "{reason}");
    }
}
