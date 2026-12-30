//! What needs no device.

use super::*;

#[test]
fn only_the_transform_passes_the_check() {
    let case = Setup::new([8, 3]).unwrap();
    let mut y = tensor(case.dims, &case.x).unwrap();
    assert!(case.check(&case.x).is_err(), "nothing was done");
    for call in 1..=CALLS {
        y = apply(&FFT, &mut serial(), [Input::from(y)]).unwrap();
        let map = y.map().unwrap();
        let passes = case.check(map.host::<Complex64>().unwrap().data()).is_ok();
        assert_eq!(passes, call % 4 == 1, "after {call} calls");
    }
    assert_eq!(CALLS % 4, 1);
    let nan = vec![Complex64::new(f64::NAN, 0.0); case.x.len()];
    assert!(case.check(&nan).is_err());
    assert!(case.check(&case.expected[1..]).is_err());
}

#[test]
fn every_arm_has_every_place_equally_often() {
    for arm in [Arm::Wait, Arm::Retire, Arm::Reference] {
        for place in 0..3 {
            let there = ORDERS.iter().filter(|order| order[place] == arm);
            assert_eq!(there.count(), 2);
        }
    }
    for (index, order) in ORDERS.iter().enumerate() {
        assert!(!ORDERS[..index].contains(order));
    }
    assert_eq!(BLOCKS % ORDERS.len(), 0);
}

#[test]
fn a_call_is_timed_before_and_after_the_wait() {
    let events = Mutex::new(String::new());
    let [submitted, synchronised] = time(
        || {
            events.lock().unwrap().push('c');
            Ok(())
        },
        || {
            events.lock().unwrap().push('i');
            thread::sleep(Duration::from_micros(200));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(*events.lock().unwrap(), format!("i{}", "ci".repeat(CALLS)));
    assert!(synchronised >= submitted + 200e-6);
}

#[test]
fn the_summary_compares_within_a_block() {
    let sample = |submitted: f64| Sample {
        submitted: submitted * 1e-6,
        synchronised: submitted * 2e-6,
    };
    let block = |reference: f64, change: f64| {
        let arms = [2.0 * reference, 0.5 * reference, reference].map(sample);
        (arms, [sample(1.0), sample(1.0 + change)])
    };
    let lines = summary([4, 1], &[block(1.0, 0.25), block(3.0, -0.5)]);
    assert_eq!(
        lines[0],
        "SUMMARY case=[4, 1] time=submitted us wait=4.000 retire=1.000 reference=2.000 \
         of_reference wait=2.0000 retire=0.5000 largest_change_of_control=0.5000"
    );
    assert!(lines[1].contains("time=synchronised us wait=8.000"));
}
