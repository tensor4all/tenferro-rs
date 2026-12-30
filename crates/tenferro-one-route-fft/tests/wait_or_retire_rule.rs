//! The decision rule and the host checks of the example `cuda_wait_or_retire`,
//! on fixed samples and without a device.

#[path = "../examples/cuda_wait_or_retire/decision.rs"]
mod decision;
#[allow(dead_code)]
#[path = "../examples/cuda_wait_or_retire/host.rs"]
mod host;

use decision::{decide, Case, Decision, Outcome, Samples, PAIRS};
use host::{is_pinned, load, memory, other_jobs, others, questions, Block, Gpu, Job, Stage, State};
use std::time::Duration;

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

fn job(id: &str, stage: Stage, start: &str) -> Job {
    Job {
        id: id.into(),
        own: false,
        stage,
        start: start.into(),
    }
}

fn waits(reason: &str) -> Stage {
    Stage::Waits(reason.into())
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

    let list = "1|me|RUNNING|T1|None\n2|somebody|RUNNING|T2|None\n\n\
                3|me|PENDING|N/A|Priority\n4|somebody|PENDING|N/A|Resources\n\
                4|somebody|PENDING|N/A|Resources\n5|somebody|COMPLETED|T5|None\n\
                6|somebody|COMPLETING|T6|None\n7|somebody|TIMEOUT|T7|TimeLimit\n";
    let own = Job {
        own: true,
        ..job("3", waits("Priority"), "N/A")
    };
    let expected = vec![
        job("2", Stage::Runs, "T2"),
        own,
        job("4", waits("Resources"), "N/A"),
        job("5", Stage::Ended, "T5"),
        job("6", Stage::Runs, "T6"),
        job("7", Stage::Ended, "T7"),
    ];
    assert_eq!(other_jobs(list, "1", "me"), Ok(expected));
    assert_eq!(other_jobs("\n", "1", "me"), Ok(vec![]));
    assert!(other_jobs("error", "1", "me").is_err());
}

#[test]
fn jobs_of_every_partition_are_asked_for_and_count() {
    let [here, waiting] = questions("node1", "gpu");
    for question in [&here, &waiting] {
        assert!(question.contains(&"--all"), "{question:?}");
        // The fields that `other_jobs` reads, in its order.
        assert!(question.contains(&"--format=%A|%u|%T|%S|%r"));
    }
    // The node is not narrowed to a partition.
    assert!(here.ends_with(&["--states=all", "--nodelist", "node1"]));
    assert!(waiting.ends_with(&["--states=PENDING", "--partition", "gpu"]));

    // This job, one of a hidden partition on the same node, and one that another
    // cluster took. The last two are in the output only with `--all`.
    let shown = "1|me|RUNNING|T1|None\n";
    let hidden = "2|somebody|RUNNING|T2|None\n3|somebody|REVOKED|N/A|None\n";
    let state = |list: &str| State {
        jobs: other_jobs(list, "1", "me").unwrap(),
        ..State::default()
    };
    assert_eq!(state(shown).violation(), None);
    let all = state(&format!("{shown}{hidden}"));
    let expected = [job("2", Stage::Runs, "T2"), job("3", Stage::Ended, "N/A")];
    assert_eq!(all.jobs, expected);
    assert!(all.violation().is_some());
    assert_eq!(state("3|somebody|REVOKED|N/A|None").violation(), None);
}

#[test]
fn slurm_must_show_all_jobs_and_remember_them() {
    let config = |private: &str, age: &str| {
        format!("Configuration data\nPrivateData             = {private}\nMinJobAge               = {age}\n")
    };
    let seconds = Duration::from_secs;
    assert_eq!(memory(&config("none", "300 sec")), Ok(seconds(300)));
    assert_eq!(memory(&config("usage,users", "2 sec")), Ok(seconds(2)));
    assert_eq!(memory(&config("none", "0 sec")), Ok(Duration::MAX));
    assert!(memory(&config("accounts,jobs", "300 sec")).is_err());
    assert!(memory(&config("none", "long")).is_err());
    assert!(memory("PrivateData = none").is_err());
    assert!(memory("MinJobAge = 300 sec").is_err());
}

fn gpu(reasons: u64, cap: f64) -> Gpu {
    Gpu {
        reasons,
        cap,
        rest: String::new(),
    }
}

#[test]
fn the_mask_and_the_cap_are_read_and_not_the_draw() {
    let line = "0x0000000000000005, 300.00 W, 1410 MHz, 1593 MHz, P0, 61.20 W, 34, 0 %";
    let expected = Gpu {
        rest: "1410 MHz, 1593 MHz, P0, 61.20 W, 34, 0 %".into(),
        ..gpu(5, 300.0)
    };
    assert_eq!(Gpu::parse(line), Ok(expected));
    for wrong in [
        "",
        "0x1, 300.00 W",
        "[N/A], 300.00 W, P0",
        "1, 300.00 W, P0",
        "0x1, [N/A], P0",
    ] {
        assert!(Gpu::parse(wrong).is_err(), "{wrong}");
    }
}

#[test]
fn only_slowdowns_and_the_power_brake_are_throttling() {
    // Idle, application clocks, power cap, sync boost, display clocks.
    for bit in [0, 0x1, 0x2, 0x4, 0x10, 0x100, 0x117] {
        assert_eq!(gpu(bit, 300.0).throttled(), None, "{bit:#x}");
    }
    for bit in [0x08, 0x20, 0x40, 0x80] {
        assert!(gpu(bit, 300.0).throttled().is_some(), "{bit:#x}");
        assert!(gpu(bit | 0x117, 300.0).throttled().is_some(), "{bit:#x}");
    }
}

/// A block that counts: five readings of the GPU, and jobs before and after.
fn block(before: Vec<Job>, after: Vec<Job>) -> Block {
    let state = |jobs| State {
        jobs,
        gpu: gpu(1, 300.0),
        ..State::default()
    };
    Block {
        before: state(before),
        gpus: vec![gpu(1, 300.0); 5],
        after: state(after),
        lasted: Duration::from_secs(9),
    }
}

const MEMORY: Duration = Duration::from_secs(10);

#[test]
fn a_reading_within_a_block_can_reject_it() {
    assert_eq!(block(vec![], vec![]).rejection(MEMORY), None);
    for place in 0..5 {
        for bit in [0x08, 0x20, 0x40, 0x80] {
            let mut throttled = block(vec![], vec![]);
            throttled.gpus[place].reasons |= bit;
            assert!(throttled.rejection(MEMORY).is_some(), "{place} {bit:#x}");
        }
        let mut capped = block(vec![], vec![]);
        capped.gpus[place].cap = 250.0;
        assert!(capped.rejection(MEMORY).is_some(), "{place}");
        let mut idle = block(vec![], vec![]);
        idle.gpus[place].reasons = 0x7;
        assert_eq!(idle.rejection(MEMORY), None, "{place}");
    }
    let mut loaded = block(vec![], vec![]);
    loaded.after.load = 2.01;
    assert!(loaded.rejection(MEMORY).is_some());
}

#[test]
fn a_job_that_started_during_a_block_rejects_it_even_if_it_ended() {
    use Stage::{Ended, Runs};
    let old = job("1", Ended, "T1");
    let rejects = |before: &[&Job], after: &[&Job]| {
        let all = |jobs: &[&Job]| jobs.iter().map(|job| (*job).clone()).collect();
        block(all(before), all(after)).rejection(MEMORY).is_some()
    };
    assert!(!rejects(&[&old], &[&old]), "it ended before");
    assert!(!rejects(&[&old], &[]), "it was forgotten");
    assert!(rejects(&[&old], &[&old, &job("2", Ended, "T2")]));
    assert!(rejects(&[], &[&job("2", Runs, "T2")]));
    // It waited before, with the start that Slurm expected.
    let waited = job("2", waits("Dependency"), "T2");
    assert!(!rejects(&[&waited], &[&waited]));
    assert!(rejects(&[&waited], &[&job("2", Ended, "T2")]));
    assert!(
        rejects(&[&old], &[&job("1", Ended, "T2")]),
        "a second start"
    );

    // One of the same user counts if it starts, but not if it was there.
    let own = Job {
        own: true,
        ..job("3", Runs, "T3")
    };
    assert!(rejects(&[], &[&own]));
    assert!(!rejects(&[&own], &[&own]));

    // Slurm might have forgotten a job of a block that lasted this long.
    let long = block(vec![], vec![]);
    assert!(long.rejection(long.lasted).is_some());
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
    let throttled = State {
        gpu: gpu(0x20, 300.0),
        ..quiet.clone()
    };
    assert!(throttled.violation().is_some());
    let with = |job| State {
        jobs: vec![job],
        ..quiet.clone()
    };
    // Others that work here are waited for. This job ends for those that wait
    // for it, but not for those that wait for something else.
    let running = with(job("1", Stage::Runs, "T1"));
    assert!(running.violation().is_some() && running.needed_by().is_none());
    for (reason, ends) in [
        ("Resources", true),
        ("Priority", true),
        ("Dependency", false),
        ("BeginTime", false),
    ] {
        let waiting = with(job("2", waits(reason), "N/A"));
        assert_eq!(waiting.violation(), None);
        assert_eq!(waiting.needed_by().is_some(), ends, "{reason}");
    }
}
