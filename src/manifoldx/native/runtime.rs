use crate::{
    display, jit,
    jit::Tone,
    plan::{Frame, Kind, Plan, Schema},
    scheduler::{Event, Ports, Scheduler},
};
use anyhow::Result;
use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, Sender, bounded, unbounded};
use pyo3::{
    IntoPyObjectExt,
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use std::{sync::Arc, thread};

type Command = Box<dyn FnOnce(&mut Scheduler) -> Result<()> + Send>;
type Values = Vec<Py<PyAny>>;

#[pyclass(frozen, module = "manifoldx._native")]
pub struct Runtime {
    schema: Arc<Schema>,
    commands: Option<Sender<(Command, Sender<Result<()>>)>>,
    owner: Option<thread::JoinHandle<()>>,
    pending: Sender<Event>,
    tones: Receiver<Tone>,
    deferred: Receiver<Event>,
    state: Arc<ArcSwap<Frame>>,
    scene: display::Scene,
}

fn decode(py: Python<'_>, kinds: &[Kind], lanes: &[u64]) -> PyResult<Values> {
    kinds
        .iter()
        .zip(lanes)
        .map(|(kind, &v)| match kind {
            Kind::Bool => (v != 0).into_py_any(py),
            Kind::Int => (v as i64).into_py_any(py),
            Kind::Float => f64::from_bits(v).into_py_any(py),
            Kind::Vec3 => unreachable!(),
        })
        .collect()
}

fn invalid(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}
fn stopped(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // Disconnect the owner before joining. No worker calls Python.
        drop(self.commands.take());
        if let Some(owner) = self.owner.take() {
            let _ = owner.join();
        }
    }
}

impl Runtime {
    fn start(plan: Plan) -> Result<Self> {
        let (schema, state) = plan.validate()?;
        let schema = Arc::new(schema);
        let (commands, requests) = unbounded::<(Command, Sender<Result<()>>)>();
        let (tones, replay) = unbounded();
        let (incoming, pending) = unbounded();
        let (deferred, outgoing) = unbounded();
        let (started, ready) = bounded(1);
        let layout = schema.clone();
        let scene = display::Scene::new(&plan);
        let snapshot = Arc::new(ArcSwap::from_pointee(state.clone()));
        let latest = snapshot.clone();
        let owner = thread::Builder::new()
            .name("simulation".into())
            .spawn(move || {
                let result = jit::execute(
                    &plan,
                    &layout,
                    state,
                    Ports {
                        pending,
                        deferred,
                        tones,
                    },
                    |scheduler| {
                        latest.store(scheduler.state.clone());
                        started.send(Ok(()))?;
                        for (command, reply) in requests {
                            let outcome = command(scheduler);
                            latest.store(scheduler.state.clone());
                            // A failed command may leave a partially drained group.
                            // Disconnect queued and future callers instead of reusing it.
                            let failed = outcome.is_err();
                            reply.send(outcome)?;
                            if failed {
                                break;
                            }
                        }
                        Ok(())
                    },
                );
                if let Err(e) = result {
                    let _ = started.try_send(Err(e));
                }
            })?;
        ready.recv()??;
        Ok(Self {
            commands: Some(commands),
            owner: Some(owner),
            pending: incoming,
            tones: replay,
            deferred: outgoing,
            schema,
            state: snapshot,
            scene,
        })
    }

    fn submit(&self, command: Command) -> PyResult<Receiver<Result<()>>> {
        let (reply, rx) = bounded(1);
        self.commands
            .as_ref()
            .unwrap()
            .send((command, reply))
            .map_err(stopped)?;
        Ok(rx)
    }
}

#[pymethods]
impl Runtime {
    #[new]
    fn new(py: Python<'_>, plan_json: &str) -> PyResult<Self> {
        py.detach(|| {
            let plan = serde_json::from_str(plan_json).map_err(invalid)?;
            Self::start(plan).map_err(invalid)
        })
    }

    fn run(&self, py: Python<'_>, title: String, width: u32, height: u32) -> PyResult<()> {
        py.detach(|| {
            let (tx, rx) = unbounded();
            let state = self.state.clone();
            let (audio, notes) = unbounded();
            let (shutdown, stop) = bounded(0);
            // The desktop sink owns this receiver until the simulation
            // restores the replay port. In silent mode, drain without playback.
            let consumer = thread::Builder::new()
                .name("audio".into())
                .spawn(move || crate::audio::play(notes, stop))
                .map_err(stopped)?;
            let reply = self.submit(Box::new(move |s| {
                let replay = s.replace_audio(audio);
                let result = display::simulate(s, rx, state);
                s.replace_audio(replay);
                result
            }))?;
            // Returning from the window loop drops the sole input sender, even on error.
            let result = self
                .scene
                .run(title, width, height, tx, &reply, &self.state);
            let stopped_result = reply.recv().map_err(stopped)?;
            drop(shutdown);
            consumer
                .join()
                .map_err(|_| stopped("audio consumer failed"))?;
            result.and(stopped_result).map_err(stopped)
        })
    }

    fn step(&self, py: Python<'_>, held: Vec<String>) -> PyResult<()> {
        py.detach(|| {
            self.submit(Box::new(move |s| s.step(&held)))?
                .recv()
                .map_err(stopped)?
                .map_err(stopped)
        })
    }

    fn ui_snapshot(&self) -> PyResult<String> {
        serde_json::to_string(&self.state.load().ui).map_err(invalid)
    }

    fn drain_tones(&self) -> Vec<(f64, f64)> {
        self.tones
            .try_iter()
            .take(self.tones.len())
            .map(|tone| (tone.hz, tone.seconds))
            .collect()
    }

    fn snapshot(&self, py: Python<'_>) -> PyResult<Values> {
        let state = self.state.load_full();
        decode(py, &self.schema.state.lanes, &state.lanes)
    }

    fn instances(&self) -> Vec<(usize, Option<usize>, Option<[f64; 3]>)> {
        let frame = self.state.load_full();
        frame
            .live
            .iter()
            .map(|b| (b.id, b.kind, b.location(&frame)))
            .collect()
    }

    fn emit(&self, py: Python<'_>, event_id: usize, values: Values) -> PyResult<()> {
        let layout = self
            .schema
            .events
            .get(event_id)
            .ok_or_else(|| invalid("invalid event"))?;
        if values.len() != layout.lanes.len() {
            return Err(invalid("wrong payload size"));
        }
        let mut lanes = Vec::new();
        for (v, t) in values.iter().zip(&layout.lanes) {
            lanes.push(match t {
                Kind::Bool => v.extract::<bool>(py)? as u64,
                Kind::Int => v.extract::<i64>(py)? as u64,
                Kind::Float => v.extract::<f64>(py)?.to_bits(),
                Kind::Vec3 => unreachable!(),
            });
        }
        self.pending.send((event_id, lanes)).map_err(stopped)
    }

    fn drain(&self, py: Python<'_>) -> PyResult<Vec<(usize, Values)>> {
        self.deferred
            .try_iter()
            .take(self.deferred.len())
            .map(|(id, lanes)| Ok((id, decode(py, &self.schema.events[id].lanes, &lanes)?)))
            .collect()
    }
}
