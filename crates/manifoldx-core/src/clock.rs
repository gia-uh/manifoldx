//! Fixed simulation time, wall-clock pacing, and periodic system deadlines.
use std::time::{Duration, Instant};

/// Only the native calling thread advances the frame and simulation clock.
pub struct FrameClock {
    tick: u64,
    step: Duration,
    simulation_dt: f64,
    elapsed: Option<Duration>,
    next_frame: Instant,
}

impl FrameClock {
    pub fn new(step: Duration) -> Self {
        Self {
            tick: 0,
            step,
            simulation_dt: step.as_secs_f64(),
            elapsed: None,
            next_frame: Instant::now(),
        }
    }

    /// Keep a fixed simulation interval at the caller's precision. Wall-clock
    /// deadlines still use the nearest representable Duration.
    pub fn fixed(seconds: f64) -> Self {
        Self {
            simulation_dt: seconds,
            ..Self::new(Duration::from_secs_f64(seconds))
        }
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn time(&self) -> f64 {
        self.elapsed
            .map_or_else(|| self.tick as f64 * self.dt(), |time| time.as_secs_f64())
    }

    pub fn dt(&self) -> f64 {
        self.simulation_dt
    }

    /// Adopt the measured step without resetting time already advanced.
    pub fn set_step(&mut self, step: Duration) {
        if self.elapsed.is_none() {
            self.elapsed = Some(Duration::from_secs_f64(self.time()));
        }
        self.step = step;
        self.simulation_dt = step.as_secs_f64();
    }

    pub fn advance(&mut self) -> Instant {
        self.tick += 1;
        if let Some(elapsed) = self.elapsed.as_mut() {
            *elapsed += self.step;
        }
        self.next_frame += self.step;
        self.next_frame
    }
}

/// A periodic registration drops all elapsed starts when it cannot run.
pub struct Cadence {
    period: f64,
    next: f64,
}

impl Cadence {
    pub fn new(hz: f64) -> Self {
        Self {
            period: 1.0 / hz,
            next: 0.0,
        }
    }

    pub fn due(&mut self, time: f64) -> bool {
        if time < self.next {
            return false;
        }
        self.next += ((time - self.next) / self.period)
            .floor()
            .mul_add(self.period, self.period);
        true
    }
}

/// A column conflict exists when either participant writes what the other uses.
pub fn conflicts(
    a_reads: &[usize],
    a_writes: &[usize],
    b_reads: &[usize],
    b_writes: &[usize],
) -> bool {
    a_writes
        .iter()
        .any(|c| b_reads.contains(c) || b_writes.contains(c))
        || b_writes.iter().any(|c| a_reads.contains(c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_rates_end_at_the_same_simulation_time() {
        for hz in [30, 120] {
            let dt = 1.0 / hz as f64;
            let mut clock = FrameClock::fixed(dt);
            assert_eq!(clock.dt(), dt);
            for _ in 0..4 * hz {
                clock.advance();
            }
            assert_eq!(clock.time(), 4.0);
            clock.set_step(Duration::from_millis(10));
            clock.advance();
            assert_eq!(clock.time(), 4.01);
        }
    }
}
