use crate::{
    jit::{Batch, Code, Input},
    plan::Plan,
};
use anyhow::{Result, bail, ensure};
use crossbeam_channel::{Receiver, Sender, unbounded};
use std::{collections::VecDeque, sync::Arc, thread};

pub type Event = (usize, Vec<u64>);

pub struct Ports {
    pub pending: Receiver<Event>,
    pub deferred: Sender<Event>,
}

struct Job {
    id: usize,
    state: Arc<Vec<u64>>,
    input: Arc<Input>,
}

struct Clock {
    ticks: u64,
    busy: bool,
    pressed: Vec<u64>,
}

struct Invocation {
    id: usize,
    input: Arc<Input>,
    started: bool,
    result: Option<Result<Batch>>,
}

// Ready invocations scheduled together share a commit point. A busy clock
// retains its backlog and cannot reserve a place in a future group.
struct Group(VecDeque<Invocation>);

pub struct Scheduler<'a> {
    plan: &'a Plan,
    reactions: &'a [Code],
    ports: Ports,
    jobs: Sender<Job>,
    done: Receiver<(usize, Result<Batch>)>,
    clocks: Vec<Clock>,
    groups: Vec<Group>,
    held: Vec<u64>,
    pub state: Arc<Vec<u64>>,
}

pub fn with_workers<T>(
    plan: &Plan,
    systems: &[Code],
    reactions: &[Code],
    state: Vec<u64>,
    ports: Ports,
    run: impl FnOnce(&mut Scheduler) -> Result<T>,
) -> Result<T> {
    thread::scope(|scope| {
        let (jobs, work) = unbounded::<Job>();
        let (results, done) = unbounded();
        let count = systems.len().min(thread::available_parallelism()?.get());
        for _ in 0..count {
            let work = work.clone();
            let results = results.clone();
            thread::Builder::new()
                .name("system-worker".into())
                .spawn_scoped(scope, move || {
                    for job in work {
                        let batch = systems[job.id].invoke(&job.state, &job.input, &[]);
                        if results.send((job.id, batch)).is_err() {
                            break;
                        }
                    }
                })?;
        }
        drop((work, results));
        let held = vec![0; plan.keys.len()];
        let clocks = systems
            .iter()
            .map(|_| Clock {
                ticks: 0,
                busy: false,
                pressed: held.clone(),
            })
            .collect();
        run(&mut Scheduler {
            plan,
            reactions,
            ports,
            jobs,
            done,
            clocks,
            groups: vec![],
            held,
            state: Arc::new(state),
        })
    })
}

impl Scheduler<'_> {
    fn apply(&mut self, batch: Batch, events: &mut VecDeque<Event>) {
        if !batch.writes.is_empty() {
            let state = Arc::make_mut(&mut self.state);
            for (slot, value) in batch.writes {
                state[slot] = value;
            }
        }
        events.extend(batch.events);
    }

    fn react(&mut self, mut events: VecDeque<Event>, input: &Input) -> Result<()> {
        // A cyclic reaction chain must not permanently trap the simulation.
        let mut count = 0;
        while let Some((id, payload)) = events.pop_front() {
            count += 1;
            ensure!(count <= 65536, "event chain limit exceeded");
            for (decl, code) in self.plan.reactions.iter().zip(self.reactions) {
                if decl.event == id {
                    let batch = code.invoke(&self.state, input, &payload)?;
                    self.apply(batch, &mut events);
                }
            }
            self.ports.deferred.send((id, payload))?;
        }
        Ok(())
    }

    pub fn key_count(&self) -> usize {
        self.held.len()
    }

    pub fn clear_input(&mut self) {
        self.held.fill(0);
        for clock in &mut self.clocks {
            clock.pressed.fill(0);
        }
    }

    pub fn input(&mut self, held: Vec<u64>, edges: &[u64]) {
        for clock in &mut self.clocks {
            for (i, p) in clock.pressed.iter_mut().enumerate() {
                *p |= edges[i] | (held[i] & !self.held[i]);
            }
        }
        self.held = held;
    }

    fn deadline(&self, id: usize) -> f64 {
        (self.clocks[id].ticks + 1) as f64 / self.plan.systems[id].frequency
    }

    fn next(&self) -> f64 {
        (0..self.clocks.len())
            .filter(|&i| !self.clocks[i].busy)
            .map(|i| self.deadline(i))
            .fold(f64::INFINITY, f64::min)
    }

    fn schedule(&mut self, deadline: f64) -> Result<()> {
        let mut group = VecDeque::new();
        for (id, system) in self.plan.systems.iter().enumerate() {
            if self.clocks[id].busy || self.deadline(id) != deadline {
                continue;
            }
            let clock = &mut self.clocks[id];
            clock.ticks += 1;
            clock.busy = true;
            let input = Arc::new(Input {
                dt: 1. / system.frequency,
                held: self.held.clone(),
                pressed: std::mem::replace(&mut clock.pressed, vec![0; self.held.len()]),
            });
            group.push_back(Invocation {
                id,
                input,
                started: false,
                result: None,
            });
        }
        let pending = self
            .ports
            .pending
            .try_iter()
            .take(self.ports.pending.len())
            .collect::<VecDeque<_>>();
        if let Some(first) = group.front() {
            self.react(pending, &first.input)?;
            self.groups.push(Group(group));
            self.dispatch()?;
        } else {
            self.react(
                pending,
                &Input {
                    dt: 0.,
                    held: self.held.clone(),
                    pressed: vec![0; self.held.len()],
                },
            )?;
        }
        Ok(())
    }

    fn dispatch(&mut self) -> Result<()> {
        for group in &mut self.groups {
            for inv in &mut group.0 {
                if inv.started {
                    continue;
                }
                if self.plan.systems[inv.id]
                    .after
                    .iter()
                    .any(|&d| self.clocks[d].busy)
                {
                    continue;
                }
                self.jobs.send(Job {
                    id: inv.id,
                    state: self.state.clone(),
                    input: inv.input.clone(),
                })?;
                inv.started = true;
            }
        }
        Ok(())
    }

    fn complete(&mut self, (id, batch): (usize, Result<Batch>)) -> Result<()> {
        let Some(index) = self
            .groups
            .iter()
            .position(|g| g.0.iter().any(|inv| inv.id == id))
        else {
            bail!("unknown worker completion")
        };
        let queue = &mut self.groups[index].0;
        queue.iter_mut().find(|inv| inv.id == id).unwrap().result = Some(batch);
        // Keep completed batches private until every earlier invocation at
        // this deadline has committed. Dependents read the committed prefix.
        while self.groups[index]
            .0
            .front()
            .is_some_and(|inv| inv.result.is_some())
        {
            let inv = self.groups[index].0.pop_front().unwrap();
            let mut events = VecDeque::new();
            self.apply(inv.result.unwrap()?, &mut events);
            self.react(events, &inv.input)?;
            self.clocks[inv.id].busy = false;
            self.dispatch()?;
        }
        if self.groups[index].0.is_empty() {
            self.groups.remove(index);
        }
        Ok(())
    }

    // One deterministic replay step covers exactly one distinct deadline.
    pub fn step(&mut self, held: &[String]) -> Result<()> {
        let keys = self
            .plan
            .keys
            .iter()
            .map(|k| held.contains(k) as u64)
            .collect();
        self.input(keys, &vec![0; self.held.len()]);
        self.schedule(self.next())?;
        while !self.groups.is_empty() {
            self.complete(self.done.recv()?)?;
        }
        Ok(())
    }

    // Nonblocking live mode. Call with elapsed monotonic seconds from the
    // simulation thread. Busy clocks retain their backlog, never skip dt.
    pub fn advance(&mut self, elapsed: f64) -> Result<()> {
        while let Ok(result) = self.done.try_recv() {
            self.complete(result)?;
        }
        while self.next() <= elapsed {
            self.schedule(self.next())?;
        }
        if self.clocks.is_empty() {
            self.schedule(f64::INFINITY)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::Duration;

    fn exercise(rates: [u32; 2], run: impl FnOnce(&mut Scheduler) -> Result<()>) -> Result<()> {
        let systems: Vec<_> = rates
            .iter()
            .enumerate()
            .map(|(i, f)| {
                json!({
                    "frequency":f,"after":[],"body":[{"op":"store","slot":0,
                        "value":{"type":"int","op":"const","value":i+1}}]
                })
            })
            .collect();
        let plan: Plan = serde_json::from_value(json!({
            "version":1,"keys":[],"events":[],"reactions":[],"systems":systems,
            "entities":[{"components":[{"fields":[{"type":"int","value":0}]}]}]
        }))?;
        let (schema, state) = plan.validate()?;
        let (_, pending) = unbounded();
        let (deferred, _) = unbounded();
        crate::jit::execute(&plan, &schema, state, Ports { pending, deferred }, run)
    }

    #[test]
    fn reverse_delivery_preserves_registration_order() -> Result<()> {
        exercise([10, 10], |s| {
            s.advance(0.1)?;
            // Both native invocations finish without requiring either commit.
            let mut first = s.done.recv_timeout(Duration::from_secs(2))?;
            let mut second = s.done.recv_timeout(Duration::from_secs(2))?;
            if first.0 != 0 {
                std::mem::swap(&mut first, &mut second);
            }
            s.complete(second)?;
            assert_eq!(s.state[0], 0);
            s.complete(first)?;
            assert_eq!(s.state[0], 2);
            Ok(())
        })
    }

    #[test]
    fn fast_clock_crosses_busy_deadline() -> Result<()> {
        exercise([2, 1], |s| {
            s.step(&[])?;
            s.advance(1.)?;
            let mut fast = s.done.recv_timeout(Duration::from_secs(2))?;
            let mut slow = s.done.recv_timeout(Duration::from_secs(2))?;
            if fast.0 != 0 {
                std::mem::swap(&mut fast, &mut slow);
            }
            s.complete(fast)?;
            for deadline in [1.5, 2., 2.5] {
                s.advance(deadline)?;
                assert!(s.clocks[0].busy);
                s.complete(s.done.recv_timeout(Duration::from_secs(2))?)?;
            }
            assert_eq!(s.clocks[0].ticks, 5);
            assert_eq!(s.clocks[1].ticks, 1);
            s.complete(slow)?;
            assert_eq!(s.next(), 2.);
            Ok(())
        })
    }

    #[test]
    fn unrelated_deadline_does_not_wait_for_pending_commit() -> Result<()> {
        exercise([2, 3], |s| {
            s.advance(1. / 3.)?;
            s.complete(s.done.recv_timeout(Duration::from_secs(2))?)?;
            s.advance(0.5)?;
            let held = s.done.recv_timeout(Duration::from_secs(2))?;
            assert_eq!(held.0, 0);
            s.advance(2. / 3.)?;
            s.complete(s.done.recv_timeout(Duration::from_secs(2))?)?;
            assert!(!s.clocks[1].busy);
            assert_eq!(s.clocks[1].ticks, 2);
            assert!(s.clocks[0].busy);
            s.complete(held)?;
            assert_eq!(s.state[0], 1);
            Ok(())
        })
    }
}
