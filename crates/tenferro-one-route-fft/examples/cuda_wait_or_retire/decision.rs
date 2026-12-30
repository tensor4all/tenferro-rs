//! The rule that decides whether the FFT waits or retires its plans (#3454),
//! declared before any sample was taken. It needs no device.

/// Fewest pairs of each kind in a case.
pub const PAIRS: usize = 30;
/// The gain that at least one case needs.
pub const GAIN: f64 = 0.10;
/// A case whose noise band reaches this is repeated.
pub const NOISE: f64 = 0.10;

/// Wall times of one case. Equal indices belong to one pair.
#[derive(Debug, Default)]
pub struct Samples {
    pub wait: Vec<f64>,
    pub retire: Vec<f64>,
    /// The control: the form that waits, twice, in the order of time.
    pub first: Vec<f64>,
    pub second: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Case {
    /// `1 - median(retire / wait)`.
    pub speedup: f64,
    /// 95th percentile of `abs(second / first - 1)`.
    pub band: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Gains,
    Within,
    Regresses,
    /// Too noisy to say.
    Unstable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Retire,
    Wait,
    /// Some case is unstable or missing, so nothing is decided.
    Repeat,
}

impl Samples {
    /// The speedup and the noise band of this case.
    ///
    /// # Errors
    ///
    /// Returns a message if the input is missing pairs: `wait` and `retire`, or
    /// `first` and `second`, differ in length or have fewer than [`PAIRS`]
    /// samples. Also returns one if a wall time is zero, negative or not finite.
    pub fn evaluate(&self) -> Result<Case, String> {
        let change = ratios(&self.wait, &self.retire)?;
        let noise = ratios(&self.first, &self.second)?;
        let noise = noise.iter().map(|ratio| (ratio - 1.0).abs()).collect();
        Ok(Case {
            speedup: 1.0 - median(change),
            band: percentile_95(noise),
        })
    }
}

impl Case {
    pub fn outcome(&self) -> Outcome {
        if self.band >= NOISE {
            Outcome::Unstable
        } else if self.speedup >= GAIN {
            Outcome::Gains
        } else if self.speedup < -self.band {
            Outcome::Regresses
        } else {
            Outcome::Within
        }
    }
}

/// Decides from all `expected` cases.
pub fn decide(cases: &[Case], expected: usize) -> Decision {
    let any = |outcome| cases.iter().any(|case| case.outcome() == outcome);
    if cases.len() != expected || any(Outcome::Unstable) {
        Decision::Repeat
    } else if any(Outcome::Gains) && !any(Outcome::Regresses) {
        Decision::Retire
    } else {
        Decision::Wait
    }
}

fn ratios(before: &[f64], after: &[f64]) -> Result<Vec<f64>, String> {
    if before.len() != after.len() || before.len() < PAIRS {
        let (before, after) = (before.len(), after.len());
        return Err(format!(
            "{before} and {after} samples are not {PAIRS} pairs"
        ));
    }
    let positive = |time: &f64| time.is_finite() && *time > 0.0;
    if !before.iter().chain(after).all(positive) {
        return Err("a wall time is not positive".into());
    }
    Ok(before.iter().zip(after).map(|(b, a)| a / b).collect())
}

/// The mean of the two middle values if their number is even.
pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        values[middle]
    } else {
        (values[middle - 1] + values[middle]) / 2.0
    }
}

/// The smallest value that at least 95 % of the values do not exceed.
fn percentile_95(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[(values.len() * 95).div_ceil(100) - 1]
}
