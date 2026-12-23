use crate::{
    contact,
    jit::{Batch, Code, Input, Tone},
    plan::{Frame, Plan, Schema},
    ui,
};
use anyhow::{Context, Result, bail, ensure};
use crossbeam_channel::{Receiver, Sender, unbounded};
use std::{collections::VecDeque, sync::Arc, thread};

pub type Event = (usize, Vec<u64>);

pub struct Ports {
    pub tones: Sender<Tone>,
    pub pending: Receiver<Event>,
    pub deferred: Sender<Event>,
}

struct Job {
    id: usize,
    state: Arc<Frame>,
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
    schema: &'a Schema,
    reactions: &'a [Code],
    ports: Ports,
    jobs: Sender<Job>,
    done: Receiver<(usize, Result<Batch>)>,
    clocks: Vec<Clock>,
    groups: Vec<Group>,
    held: Vec<u64>,
    raw: Vec<u64>,
    edges: Vec<u64>,
    captured: Vec<bool>,
    interface: Option<Code>,
    interaction: ui::Interaction,
    pub state: Arc<Frame>,
}

pub fn with_workers<T>(
    plan: &Plan,
    schema: &Schema,
    systems: &[Code],
    reactions: &[Code],
    state: Frame,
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
            schema,
            reactions,
            ports,
            jobs,
            done,
            clocks,
            groups: vec![],
            raw: held.clone(),
            edges: held.clone(),
            captured: vec![false; held.len()],
            interface: None,
            interaction: ui::Interaction::default(),
            held,
            state: Arc::new(state),
        })
    })
}

impl Scheduler<'_> {
    fn apply(&mut self, batch: Batch, events: &mut VecDeque<Event>) -> Result<()> {
        // Validate the entire batch before touching the committed frame.
        let mut next = self.state.next_id;
        let mut added = Vec::with_capacity(batch.spawns.len());
        for (kind, position) in batch.spawns {
            let mut body = self
                .schema
                .templates
                .get(&kind)
                .context("invalid template")?
                .clone();
            body.id = next;
            next = next.checked_add(1).context("entity id exhausted")?;
            let start = body.position.context("missing transform")?;
            body.values.as_mut().context("missing defaults")?[start..start + 3]
                .copy_from_slice(&position);
            added.push(body);
        }
        ensure!(
            batch.destroyed.iter().all(|&id| id < self.state.next_id),
            "invalid entity id"
        );
        for &(slot, _) in &batch.writes {
            let owner = self
                .schema
                .state
                .owners
                .get(slot)
                .context("invalid write")?;
            ensure!(
                self.state
                    .live
                    .binary_search_by_key(owner, |b| b.id)
                    .is_ok(),
                "destroyed write target"
            );
        }
        if !batch.writes.is_empty() || !batch.destroyed.is_empty() || !added.is_empty() {
            let state = Arc::make_mut(&mut self.state);
            for (slot, value) in batch.writes {
                state.lanes[slot] = value;
            }
            // Duplicate or already retired IDs cannot alias a newer spawn.
            if !batch.destroyed.is_empty() || !added.is_empty() {
                let live = Arc::make_mut(&mut state.live);
                live.retain(|b| !batch.destroyed.contains(&b.id));
                live.extend(added);
                state.next_id = next;
            }
        }
        // The device can disconnect without stopping the simulation.
        for tone in batch.tones {
            let _ = self.ports.tones.send(tone);
        }
        events.extend(batch.events);
        Ok(())
    }

    pub fn replace_audio(&mut self, tx: Sender<Tone>) -> Sender<Tone> {
        std::mem::replace(&mut self.ports.tones, tx)
    }

    fn contacts(
        &mut self,
        before: &Frame,
        input: &Input,
        events: &mut VecDeque<Event>,
    ) -> Result<()> {
        // Use the same movement for every selector, but run each reaction
        // against the committed prefix. A prior reaction may retire either ID.
        let after = self.state.clone();
        let mut bounces = Vec::new();
        for (decl, code) in self.plan.reactions.iter().zip(self.reactions) {
            let Some([first, other]) = decl.contact else {
                continue;
            };
            for a in before.live.iter().filter(|b| b.kind == Some(first)) {
                for b in before
                    .live
                    .iter()
                    .filter(|b| b.kind == Some(other) && b.id != a.id)
                {
                    let Some(hit) = contact::entry(before, &after, a, b) else {
                        continue;
                    };
                    if self.state.find(a.id).is_none() || self.state.find(b.id).is_none() {
                        continue;
                    }
                    let mut batch = code.invoke(&self.state, input, &hit.payload())?;
                    if batch.bounced {
                        let velocity = a.velocity.context("bounce requires a velocity")?;
                        for (axis, normal) in hit.normal.into_iter().enumerate() {
                            if normal != 0. {
                                bounces.push((velocity + axis, normal));
                            }
                        }
                    }
                    // A simultaneous contact can redirect motion into a face
                    // already resolved this tick. Reflect only the incoming
                    // component, without invoking either reaction twice.
                    for (slot, value) in &mut batch.writes {
                        for &(lane, normal) in &bounces {
                            if *slot == lane && f64::from_bits(*value) * normal < 0. {
                                *value = (-f64::from_bits(*value)).to_bits();
                            }
                        }
                    }
                    self.apply(batch, events)?;
                }
            }
        }
        Ok(())
    }

    fn react(&mut self, mut events: VecDeque<Event>, input: &Input) -> Result<()> {
        // A cyclic reaction chain must not permanently trap the simulation.
        let mut count = 0;
        while let Some((id, payload)) = events.pop_front() {
            count += 1;
            ensure!(count <= 65536, "event chain limit exceeded");
            for (decl, code) in self.plan.reactions.iter().zip(self.reactions) {
                if decl.event == Some(id) {
                    let batch = code.invoke(&self.state, input, &payload)?;
                    self.apply(batch, &mut events)?;
                }
            }
            self.ports.deferred.send((id, payload))?;
        }
        Ok(())
    }

    pub fn key_count(&self) -> usize {
        self.held.len()
    }

    pub fn install_ui(&mut self, interface: Option<Code>) -> Result<()> {
        self.interface = interface;
        self.redraw()
    }

    fn redraw(&mut self) -> Result<()> {
        if let (Some(code), Some(spec)) = (&self.interface, &self.plan.ui) {
            // The paint pass has no action or key edges. Discard all commands.
            let input = Input {
                dt: 0.,
                held: self.raw.clone(),
                pressed: vec![0; self.raw.len()],
            };
            let batch = code.invoke(&self.state, &input, &[0])?;
            let layer = self.interaction.layout(spec.resolution, &batch.widgets);
            if layer.modal().is_some() {
                for i in 0..self.raw.len() {
                    self.consume(i);
                }
            }
            if self.state.ui != layer {
                Arc::make_mut(&mut self.state).ui = layer;
            }
        }
        Ok(())
    }

    pub fn pointer(&mut self, event: ui::Pointer) {
        self.interaction.pointer(&self.state.ui, event);
    }

    pub fn clear_input(&mut self) -> Result<()> {
        self.raw.fill(0);
        self.held.fill(0);
        self.edges.fill(0);
        self.captured.fill(false);
        self.interaction.reset();
        for clock in &mut self.clocks {
            clock.pressed.fill(0);
        }
        self.redraw()
    }

    pub fn input(&mut self, held: Vec<u64>) {
        for (i, &down) in held.iter().enumerate() {
            if down == 0 {
                self.captured[i] = false;
            } else if self.raw[i] == 0 {
                if self.interface.is_some()
                    && self.interaction.key(&self.state.ui, &self.plan.keys[i])
                {
                    self.consume(i);
                    self.captured[i] = true;
                } else {
                    self.edges[i] = 1;
                }
            }
        }
        self.raw = held;
    }

    fn consume(&mut self, i: usize) {
        self.captured[i] = self.raw[i] != 0;
        self.held[i] = 0;
        self.edges[i] = 0;
        for clock in &mut self.clocks {
            clock.pressed[i] = 0;
        }
    }

    fn route_input(&mut self) -> Result<Batch> {
        self.held.clone_from(&self.raw);
        let mut batch = Batch::default();
        if let Some(code) = &self.interface {
            let action = self.interaction.action.take();
            let input = Input {
                dt: 0.,
                held: self.raw.clone(),
                pressed: self.edges.clone(),
            };
            batch = code.invoke(&self.state, &input, &[action.unwrap_or(0) as u64])?;
            batch
                .writes
                .extend(batch.widgets.iter().filter_map(|item| item.edit(action)));
            for &key in &batch.consumed {
                self.consume(key);
            }
        }
        let modal = self.state.ui.modal().is_some();
        for i in 0..self.raw.len() {
            if modal || self.captured[i] {
                self.consume(i);
            }
        }
        for clock in &mut self.clocks {
            for (p, edge) in clock.pressed.iter_mut().zip(&self.edges) {
                *p |= edge;
            }
        }
        self.edges.fill(0);
        Ok(batch)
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
        let batch = self.route_input()?;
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
        let mut pending = self
            .ports
            .pending
            .try_iter()
            .take(self.ports.pending.len())
            .collect::<VecDeque<_>>();
        self.apply(batch, &mut pending)?;
        if let Some(first) = group.front() {
            self.react(pending, &first.input)?;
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
        self.redraw()?;
        if !group.is_empty() {
            // A reaction can open a modal at this very deadline.
            if self.state.ui.modal().is_some() {
                for inv in &mut group {
                    let input = Arc::get_mut(&mut inv.input).unwrap();
                    input.held.fill(0);
                    input.pressed.fill(0);
                }
            }
            self.groups.push(Group(group));
            self.dispatch()?;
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
            let before = self.state.clone();
            self.apply(inv.result.unwrap()?, &mut events)?;
            if !Arc::ptr_eq(&before, &self.state) {
                self.contacts(&before, &inv.input, &mut events)?;
            }
            self.react(events, &inv.input)?;
            self.clocks[inv.id].busy = false;
            self.dispatch()?;
        }
        if self.groups[index].0.is_empty() {
            self.groups.remove(index);
        }
        self.redraw()
    }

    // One deterministic replay step covers exactly one distinct deadline.
    pub fn step(&mut self, held: &[String]) -> Result<()> {
        let keys = self
            .plan
            .keys
            .iter()
            .map(|k| held.contains(k) as u64)
            .collect();
        self.input(keys);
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
                        "value":{"type":"int","op":"const","value":i+1}},
                        {"op":"spawn","kind":0,"position":{"op":"load","type":"vec3","slot":1}},
                        {"op":"destroy","kind":0}]
                })
            })
            .collect();
        let plan: Plan = serde_json::from_value(json!({
            "version":1,"keys":[],"events":[],"reactions":[],"systems":systems,
            "type_count":1,
            "templates":[{"entity":{"kind":0,"position":0,
                "components":[{"fields":[{"type":"vec3","value":[0,0,0]}]}]}}],
            "entities":[{"components":[{"fields":[{"type":"int","value":0},
                {"type":"vec3","value":[1,2,3]}]}]}, {"kind":0,"components":[]}]
        }))?;
        let (schema, state) = plan.validate()?;
        let (_, pending) = unbounded();
        let (deferred, _) = unbounded();
        crate::jit::execute(
            &plan,
            &schema,
            state,
            Ports {
                pending,
                deferred,
                tones: unbounded().0,
            },
            run,
        )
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
            let initial = s.state.clone();
            s.complete(second)?;
            assert!(Arc::ptr_eq(&initial, &s.state));
            s.complete(first)?;
            assert_eq!(s.state.lanes[0], 2);
            assert_eq!(initial.live.len(), 2);
            assert_eq!(
                s.state.live.iter().map(|b| b.id).collect::<Vec<_>>(),
                [0, 2, 3]
            );
            assert_eq!(s.state.live[2].location(&s.state), Some([1., 2., 3.]));
            Ok(())
        })
    }

    #[test]
    fn audio_port_delivers_committed_commands_once() -> Result<()> {
        exercise([1, 1], |s| {
            let (tx, rx) = unbounded();
            let consumer = thread::spawn(move || rx.into_iter().collect::<Vec<_>>());
            let replay = s.replace_audio(tx);
            let mut events = VecDeque::new();
            for hz in [220., 360., 220.] {
                s.apply(
                    Batch {
                        tones: vec![Tone { hz, seconds: 0.1 }],
                        ..Batch::default()
                    },
                    &mut events,
                )?;
            }
            s.replace_audio(replay);
            let notes = consumer.join().unwrap();
            assert_eq!(
                notes.iter().map(|t| t.hz).collect::<Vec<_>>(),
                [220., 360., 220.]
            );
            Ok(())
        })
    }

    #[test]
    fn invalid_handle_rejects_all_commands() -> Result<()> {
        exercise([1, 1], |s| {
            let initial = s.state.clone();
            let batch = Batch {
                tones: vec![],
                writes: vec![(0, 7)],
                destroyed: [1, initial.next_id].into(),
                spawns: vec![(0, [0; 3])],
                events: vec![(0, vec![])],
                ..Default::default()
            };
            let mut events = VecDeque::new();
            assert!(s.apply(batch, &mut events).is_err());
            assert!(Arc::ptr_eq(&initial, &s.state));
            assert!(events.is_empty());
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
            assert_eq!(s.state.lanes[0], 1);
            Ok(())
        })
    }
}

#[cfg(test)]
mod ui_tests {
    use super::*;
    use crate::ui::Pointer::*;
    use serde_json::json;

    #[test]
    fn click_capture_resize_reset_and_short_tap() -> Result<()> {
        let control = json!({"op":"widget","type":"bool","id":1,"value":{
            "kind":"Button","parts":["Tap"],"group":0,"anchor":"center",
            "gap":0,"padding":0,"modal":false,"autofocus":true
        }});
        let plan: Plan = serde_json::from_value(json!({
            "version":1,"systems":[],"keys":["Enter"],"entities":[],"reactions":[],
            "events":[{"fields":[]}],
            "ui":{"resolution":[400,300],"body":[{"op":"if","test":control,
                "then":[{"op":"emit","event":0,"args":[]}],"otherwise":[]}]}
        }))?;
        let (schema, state) = plan.validate()?;
        let (deferred, events) = unbounded();
        crate::jit::execute(
            &plan,
            &schema,
            state,
            Ports {
                pending: unbounded().1,
                deferred,
                tones: unbounded().0,
            },
            |s| {
                let center = Some([500., 300.]);
                s.pointer(Resize([1000, 600]));
                s.pointer(Move(center));
                s.pointer(Button(true));
                s.step(&[])?;
                assert!(s.state.ui.draws[0].pressed);
                s.step(&[])?;
                assert!(events.is_empty());
                s.pointer(Button(false));
                s.step(&[])?;
                s.step(&[])?;
                assert_eq!(events.try_iter().count(), 1);

                // The right edge is exclusive. Release elsewhere and focus loss cancel capture.
                for x in [612., 0.] {
                    s.pointer(Move(center));
                    s.pointer(Button(true));
                    s.pointer(Move(Some([x, 300.])));
                    s.pointer(Button(false));
                    s.step(&[])?;
                }
                s.pointer(Move(center));
                s.pointer(Button(true));
                s.clear_input()?;
                s.pointer(Move(center));
                s.pointer(Button(false));
                s.step(&[])?;
                assert!(events.is_empty());
                s.input(vec![1]);
                s.input(vec![0]);
                s.step(&[])?;
                assert_eq!(events.try_iter().count(), 1);
                s.input(vec![1]);
                s.clear_input()?;
                s.step(&[])?;
                assert!(events.is_empty());
                Ok(())
            },
        )
    }
}
