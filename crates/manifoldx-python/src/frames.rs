//! Fused frame ownership. The GIL is acquired only by explicit participants.
use super::*;
use manifoldx_core::clock::{conflicts, Cadence, FrameClock};
use manifoldx_core::contact::{ContactFeed, ContactSnapshot};
use manifoldx_core::ecs::{Compare, ComponentReadout, ComponentSchema, Scalar, Selection};
use manifoldx_core::frame_probe::{self, Site};
use manifoldx_core::kernel::Program;
use manifoldx_core::runtime::{
    apply, Admission, Command, Control, Runtime, Staged, VehicleController, MAX_COMMAND_BYTES,
};
use manifoldx_render::{
    desktop::{
        self, DesktopApplication, DesktopInfo, DesktopOptions, FrameCaptures, PresentedFrame,
    },
    gui::Pointer,
    gui_paint::{self, Quad, Source},
    resident::{PositionSpec, ResidentKernel},
    wgpu,
    winit::{
        dpi::PhysicalSize,
        event::{MouseButton, MouseScrollDelta, WindowEvent},
        keyboard::{Key, ModifiersState, NamedKey},
        window::Window,
    },
    FrameTarget, NativeRenderer, RenderError, RenderStats, RendererOptions,
};
use manifoldx_sdk::{
    ContactSample, FrameInput, FrameInputV8, FrameOutput, FrameOutputV8, FramePolicyFn,
    FramePolicyV8Fn, FRAME_POLICY_NAME, FRAME_POLICY_V8_NAME, MAX_FRAME_QUADS,
};
use pyo3::types::{PyBytes, PyCapsule, PyTracebackMethods, PyTuple};
use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::OnceLock;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_SYSTEMS: usize = 32;
const MAX_QUEUE: usize = 64;
const MAX_PREDICATES: usize = 16;
const STRUCTURAL: usize = usize::MAX;
thread_local! {
    static DESKTOP_PYTHON_ENTRIES: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Count synchronous Python attachments on the desktop owner thread.
pub(crate) fn count_desktop_python_entry() {
    DESKTOP_PYTHON_ENTRIES.with(|entries| {
        if let Some(count) = entries.get() {
            entries.set(Some(count + 1));
        }
    });
}

const MAX_SNAPSHOT_BYTES: usize = 16 * 1024 * 1024;
const MAX_FRAMES: u64 = 1_000_000;
// Leave a short tail for the clock instead of letting a timed wait overshoot
// the frame deadline. The stop request can still wake the blocking portion.
const DEADLINE_GUARD: Duration = Duration::from_micros(1200);

type Predicate = (usize, usize, String, (Option<f32>, Option<u32>));
type Registration = (String, Option<f64>, Vec<usize>, Vec<usize>, Py<PyAny>);
type Prepared = (String, Option<f64>, Vec<usize>, Vec<usize>, Participant);

enum CpuProgram {
    Rigid(Box<manifoldx_core::rigid::scene::RigidScene>),
    Entity(usize, Arc<Program>),
    Selection(Arc<manifoldx_core::selection::Program>),
}

impl CpuProgram {
    fn dispatch(&mut self, world: &mut World, clock: &FrameClock) -> Result<usize, String> {
        let dt = clock.dt() as f32;
        let time = (clock.time() + clock.dt()) as f32;
        match self {
            Self::Rigid(scene) => scene.dispatch(world, clock.dt()),
            Self::Entity(column, program) => program
                .dispatch_at(world, *column, dt, time)
                .map_err(|error| error.to_string()),
            Self::Selection(program) => program.dispatch(world, dt, time),
        }
    }
}

enum Participant {
    Callback(Py<PyAny>),
    SceneCallback(Py<PyAny>),
    Kernel(CpuProgram),
}

fn prepare(py: Python<'_>, registration: Registration) -> PyResult<Prepared> {
    let (name, hz, reads, writes, callback) = registration;
    let participant = if let Ok(spec) = callback.bind(py).cast::<PyTuple>() {
        let (column, program): (usize, PyRef<'_, kernel::KernelProgram>) = spec.extract()?;
        if hz.is_some() {
            return Err(PyValueError::new_err("kernel must run on the frame lane"));
        }
        Participant::Kernel(CpuProgram::Entity(column, Arc::clone(&program.0)))
    } else if let Ok(program) = callback
        .bind(py)
        .extract::<PyRef<'_, kernel::RigidProgram>>()
    {
        if hz.is_some() {
            return Err(PyValueError::new_err(
                "rigid physics requires the native frame lane",
            ));
        }
        let scene = manifoldx_core::rigid::scene::RigidScene::new(
            program.columns,
            program.gravity,
            program.dt,
        )
        .map_err(PyValueError::new_err)?;
        Participant::Kernel(CpuProgram::Rigid(Box::new(scene)))
    } else if let Ok(program) = callback
        .bind(py)
        .extract::<PyRef<'_, kernel::SelectionProgram>>()
    {
        if hz.is_some() {
            return Err(PyValueError::new_err(
                "selection system must run on the frame lane",
            ));
        }
        Participant::Kernel(CpuProgram::Selection(Arc::clone(&program.0)))
    } else {
        Participant::Callback(callback)
    };
    Ok((name, hz, reads, writes, participant))
}

fn scalar(value: (Option<f32>, Option<u32>)) -> PyResult<Scalar> {
    match value {
        (Some(value), None) if value.is_finite() => Ok(Scalar::F32(value)),
        (None, Some(value)) => Ok(Scalar::U32(value)),
        _ => Err(PyValueError::new_err("expected a finite f32 or a u32")),
    }
}

pub(crate) fn selection(component: usize, predicates: Vec<Predicate>) -> PyResult<Selection> {
    if predicates.len() > MAX_PREDICATES {
        return Err(PyValueError::new_err("too many predicates"));
    }
    Ok(Selection {
        component,
        predicates: predicates
            .into_iter()
            .map(|(index, field, op, value)| {
                let op = match op.as_str() {
                    "eq" => Compare::Eq,
                    "ne" => Compare::Ne,
                    "lt" => Compare::Lt,
                    "le" => Compare::Le,
                    "gt" => Compare::Gt,
                    "ge" => Compare::Ge,
                    _ => return Err(PyValueError::new_err("unknown comparison")),
                };
                Ok((index, field, op, scalar(value)?))
            })
            .collect::<PyResult<_>>()?,
    })
}

fn set_command(
    root: usize,
    predicates: Vec<Predicate>,
    component: usize,
    field: usize,
    value: (Option<f32>, Option<u32>),
) -> PyResult<Command> {
    Ok(Command::Set {
        selection: selection(root, predicates)?,
        component,
        field,
        value: scalar(value)?,
    })
}

#[derive(Default)]
struct ReadCounts {
    rows: u64,
    bytes: u64,
    calls: u64,
}

struct Snapshot {
    clock: (u64, f64, f64),
    overruns: Vec<(String, u64)>,
    columns: Vec<(usize, Arc<ComponentReadout>)>,
}

#[pyclass(frozen)]
struct FrameSnapshot {
    live: Mutex<Option<Snapshot>>,
    counts: Arc<Mutex<ReadCounts>>,
}

#[pymethods]
impl FrameSnapshot {
    #[getter]
    fn clock(&self) -> PyResult<(u64, f64, f64)> {
        self.live
            .lock()
            .unwrap()
            .as_ref()
            .map(|s| s.clock)
            .ok_or_else(|| PyRuntimeError::new_err("snapshot lease expired"))
    }

    #[getter]
    fn overruns(&self) -> PyResult<Vec<(String, u64)>> {
        let overruns = self
            .live
            .lock()
            .unwrap()
            .as_ref()
            .map(|s| s.overruns.clone());
        overruns.ok_or_else(|| PyRuntimeError::new_err("snapshot lease expired"))
    }

    fn read<'py>(&self, py: Python<'py>, column: usize) -> PyResult<Bound<'py, PyDict>> {
        let readout = {
            let snapshot = self.live.lock().unwrap();
            snapshot.as_ref().map(|s| {
                s.columns
                    .iter()
                    .find(|(id, _)| *id == column)
                    .map(|(_, data)| Arc::clone(data))
            })
        };
        let readout = readout
            .ok_or_else(|| PyRuntimeError::new_err("snapshot lease expired"))?
            .ok_or_else(|| PyValueError::new_err("column was not declared for reading"))?;
        let result = readout_dict(py, &readout)?;
        count_read(&self.counts, &readout);
        Ok(result)
    }
}

fn readout_dict<'py>(py: Python<'py>, readout: &ComponentReadout) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let membership: Vec<_> = readout.membership.iter().copied().map(u8::from).collect();
    dict.set_item("kind", readout.schema.element.as_str())?;
    dict.set_item("width", readout.schema.width)?;
    dict.set_item("version", readout.version)?;
    dict.set_item("count", readout.ids.len())?;
    dict.set_item("handles", PyBytes::new(py, &handles_bytes(&readout.ids)))?;
    dict.set_item("membership", PyBytes::new(py, &membership))?;
    dict.set_item("data", PyBytes::new(py, &column_bytes(&readout.data)))?;
    Ok(dict)
}

fn readout_bytes(readout: &ComponentReadout) -> u64 {
    (readout.ids.len() * 17 + readout.data.byte_len()) as u64
}

fn count_read(counts: &Mutex<ReadCounts>, readout: &ComponentReadout) {
    let mut counts = counts.lock().unwrap();
    counts.rows += readout.ids.len() as u64;
    counts.bytes += readout_bytes(readout);
    counts.calls += 1;
}

#[derive(Default)]
struct Batch {
    commands: Vec<Staged>,
    events: Vec<(String, String)>,
    bytes: usize,
}

#[pyclass(frozen)]
struct FrameCommands {
    live: Mutex<Option<Batch>>,
    writes: Arc<[usize]>,
    reads: Arc<[usize]>,
    state: CallState,
}

#[pymethods]
impl FrameCommands {
    fn set(
        &self,
        root: usize,
        predicates: Vec<Predicate>,
        component: usize,
        field: usize,
        value: (Option<f32>, Option<u32>),
    ) -> PyResult<u64> {
        if !self.writes.contains(&component) {
            return Err(PyValueError::new_err("column was not declared for writing"));
        }
        if predicates
            .iter()
            .any(|(column, ..)| !self.reads.contains(column))
        {
            return Err(PyValueError::new_err(
                "predicate column was not declared for reading",
            ));
        }
        self.stage(set_command(root, predicates, component, field, value)?)
    }

    fn replace(
        &self,
        py: Python<'_>,
        component: usize,
        handles: &Bound<'_, PyAny>,
        rows: &Bound<'_, PyAny>,
    ) -> PyResult<u64> {
        if self.live.lock().unwrap().is_none() {
            return Err(PyRuntimeError::new_err("command lease expired"));
        }
        if !self.writes.contains(&component) {
            return Err(PyValueError::new_err("column was not declared for writing"));
        }
        let schema = self
            .state
            .schemas
            .get(component)
            .ok_or_else(|| PyValueError::new_err("unknown replacement component"))?;
        let credit = self.state.control.reserve().map_err(admission_error)?;
        let width = schema.width as usize;
        let handles = handles.call0()?;
        let ids =
            decode_handles_limited(py, &handles, Some((self.state.max_rows, 16 + width * 4)))?;
        let data = match schema.element {
            ElementType::F32 => ColumnData::F32(read_matrix::<f32>(
                py,
                rows,
                ids.len(),
                width,
                schema.element,
                "replacement rows",
            )?),
            ElementType::U32 => ColumnData::U32(read_matrix::<u32>(
                py,
                rows,
                ids.len(),
                width,
                schema.element,
                "replacement rows",
            )?),
        };
        self.stage_with(|| {
            credit.stage(Command::Update {
                component,
                ids,
                data,
            })
        })
    }

    fn spawn(&self, py: Python<'_>, count: u32, payload: &Bound<'_, PyAny>) -> PyResult<u64> {
        self.check_structural()?;
        let credit = self.state.control.reserve().map_err(admission_error)?;
        let payload = payload.call0()?;
        let command = spawn_command(
            py,
            &self.state.schemas,
            self.state.max_rows,
            count,
            payload.cast::<PyDict>()?,
        )?;
        self.stage_with(|| credit.stage(command))
    }

    fn destroy(&self, py: Python<'_>, handles: &Bound<'_, PyAny>) -> PyResult<u64> {
        self.check_structural()?;
        let credit = self.state.control.reserve().map_err(admission_error)?;
        let handles = handles.call0()?;
        let ids = decode_handles_limited(py, &handles, Some((self.state.max_rows, 16)))?;
        self.stage_with(|| credit.stage(Command::Destroy(ids)))
    }

    fn emit(&self, name: String, value: String) -> PyResult<()> {
        self.push(name.len() + value.len(), |batch| {
            batch.events.push((name, value))
        })
    }
}

impl FrameCommands {
    fn check_structural(&self) -> PyResult<()> {
        let active = self.live.lock().unwrap().is_some();
        if !active {
            return Err(PyRuntimeError::new_err("command lease expired"));
        }
        if self.writes.contains(&STRUCTURAL) {
            Ok(())
        } else {
            Err(PyValueError::new_err("structural access was not declared"))
        }
    }

    fn stage(&self, command: Command) -> PyResult<u64> {
        self.stage_with(|| self.state.control.stage(command))
    }

    fn stage_with(&self, stage: impl FnOnce() -> Result<Staged, Admission>) -> PyResult<u64> {
        let mut guard = self.live.lock().unwrap();
        let Some(batch) = guard.as_mut() else {
            drop(guard);
            return Err(PyRuntimeError::new_err("command lease expired"));
        };
        let result = stage().map(|staged| {
            let id = staged.id();
            batch.commands.push(staged);
            id
        });
        drop(guard);
        result.map_err(admission_error)
    }

    fn push(&self, bytes: usize, push: impl FnOnce(&mut Batch)) -> PyResult<()> {
        let mut guard = self.live.lock().unwrap();
        let Some(batch) = guard.as_mut() else {
            drop(guard);
            return Err(PyRuntimeError::new_err("command lease expired"));
        };
        if batch.commands.len() + batch.events.len() >= MAX_QUEUE
            || bytes > MAX_COMMAND_BYTES - batch.bytes
        {
            drop(guard);
            return Err(PyRuntimeError::new_err("system command queue is full"));
        }
        push(batch);
        batch.bytes += bytes;
        Ok(())
    }
}

struct Job {
    snapshot: Snapshot,
}

struct Completed {
    batch: Result<Batch, String>,
    ns: u64,
}

fn nanos(duration: Duration) -> u64 {
    duration.as_nanos().min(u64::MAX as u128) as u64
}

fn call(callback: &Py<PyAny>, snapshot: Snapshot, access: &Access, state: &CallState) -> Completed {
    let start = Instant::now();
    let _entry = frame_probe::span(Site::Scheduler);
    let batch = crate::attach_python(|py| {
        let snapshot = Bound::new(
            py,
            FrameSnapshot {
                live: Mutex::new(Some(snapshot)),
                counts: Arc::clone(&state.counts),
            },
        )?;
        let commands = Bound::new(
            py,
            FrameCommands {
                live: Mutex::new(Some(Batch::default())),
                writes: Arc::clone(&access.writes),
                reads: Arc::clone(&access.reads),
                state: state.clone(),
            },
        )?;
        let result = callback.call1(py, (&snapshot, &commands));
        snapshot.get().live.lock().unwrap().take();
        let batch = commands.get().live.lock().unwrap().take().unwrap();
        result.map(|_| batch)
    });
    let batch = batch.map_err(|error| crate::attach_python(|_| error.to_string()));
    Completed {
        batch,
        ns: nanos(start.elapsed()),
    }
}

#[derive(Clone)]
struct Access {
    reads: Arc<[usize]>,
    writes: Arc<[usize]>,
}

// Compare declared inputs and write targets at the same barrier that will
// publish the batch. A writer that ran while Python was detached wins over a
// result computed from that older version. Structural work conflicts globally.
enum Revision {
    World(u64),
    Columns {
        entities: Option<u64>,
        versions: Vec<(usize, u64)>,
    },
}

impl Revision {
    fn capture(world: &World, access: &Access) -> Result<Self, String> {
        if access.writes.contains(&STRUCTURAL) {
            return Ok(Self::World(world.version()));
        }
        let versions: Vec<_> = access
            .reads
            .iter()
            .chain(
                access
                    .writes
                    .iter()
                    .filter(|column| !access.reads.contains(column)),
            )
            .map(|&column| {
                world
                    .column_version(column)
                    .map(|version| (column, version))
            })
            .collect::<Result<_, _>>()?;
        let entities = (!versions.is_empty()).then(|| world.entity_version());
        Ok(Self::Columns { entities, versions })
    }

    fn matches(&self, world: &World) -> bool {
        match self {
            Self::World(version) => *version == world.version(),
            Self::Columns { entities, versions } => {
                entities.is_none_or(|version| version == world.entity_version())
                    && versions
                        .iter()
                        .all(|&(column, version)| world.column_version(column) == Ok(version))
            }
        }
    }
}

#[derive(Clone)]
struct CallState {
    control: Control,
    counts: Arc<Mutex<ReadCounts>>,
    schemas: Arc<[ComponentSchema]>,
    max_rows: usize,
}

struct Worker {
    sender: Option<SyncSender<Job>>,
    receiver: Receiver<Completed>,
    thread: Option<JoinHandle<Option<u64>>>,
    pending: Option<Revision>,
}

impl Worker {
    fn new(callback: Py<PyAny>, access: Access, state: CallState) -> std::io::Result<Self> {
        let (sender, jobs) = mpsc::sync_channel::<Job>(1);
        let (results, receiver) = mpsc::sync_channel(1);
        let probe = frame_probe::active();
        let thread = thread::Builder::new().spawn(move || {
            while let Ok(job) = jobs.recv() {
                let result = call(&callback, job.snapshot, &access, &state);
                if results.send(result).is_err() {
                    break;
                }
            }
            // Drop Python references while attached on this worker, never on the frame lane.
            let start = probe.then(Instant::now);
            crate::attach_python(|py| callback.drop_ref(py));
            start.map(|start| nanos(start.elapsed()))
        })?;
        Ok(Self {
            sender: Some(sender),
            receiver,
            thread: Some(thread),
            pending: None,
        })
    }

    fn take(&mut self) -> Result<Option<(Revision, Completed)>, String> {
        if self.pending.is_none() {
            return Ok(None);
        }
        match self.receiver.try_recv() {
            Ok(completed) => Ok(Some((self.pending.take().unwrap(), completed))),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err("async worker exited".into()),
        }
    }

    fn launch(&mut self, snapshot: Snapshot, revision: Revision) -> Result<(), String> {
        self.sender
            .as_ref()
            .unwrap()
            .try_send(Job { snapshot })
            .map_err(|_| "async worker unavailable".to_string())?;
        self.pending = Some(revision);
        Ok(())
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(thread) = self.thread.take() {
            if let Ok(Some(ns)) = frame_probe::join(thread) {
                frame_probe::record(Site::WorkerCallbackRelease, ns);
            }
        }
    }
}

struct System {
    name: String,
    access: Access,
    work: Work,
    ns: u64,
    calls: u64,
    over_budget: u64,
    last_ns: u64,
    skipped: u64,
    last_start: Option<u64>,
    ran: bool,
}

/// One presented frame's live samples for `manifoldx run --debug`.
///
/// These are the same measurements the desktop loop takes to draw and present
/// every frame, collected only when the dev channel asks for them. GPU timing
/// is absent because the timestamp queries stay reserved for bounded
/// diagnostic runs; no counter here is estimated.
#[derive(Clone, Default)]
struct FrameMetrics {
    interval_ns: u64,
    acquire_ns: u64,
    submit_ns: u64,
    present_ns: u64,
    update_ns: u64,
    render_ns: u64,
    systems: Vec<(String, u64)>,
    over_budget: Vec<(String, u64)>,
}

enum Work {
    Kernel(CpuProgram),
    Sync(Py<PyAny>),
    Scene(Py<PyAny>),
    Async(Cadence, Worker),
}

impl System {
    fn finish(
        &mut self,
        world: &mut World,
        completed: Completed,
        report: &mut Report,
        tick: u64,
        current: bool,
        apply: &mut impl FnMut(&mut World, Command) -> Result<Option<ComponentReadout>, String>,
    ) -> Result<(), String> {
        self.ns = self.ns.max(completed.ns);
        self.last_ns = completed.ns;
        self.calls += 1;
        self.over_budget += u64::from(completed.ns > 1_000_000);
        let batch = completed
            .batch
            .map_err(|error| format!("{}: {error}", self.name))?;
        if !current {
            report.stale_system_results += 1;
            for command in batch.commands {
                command.reject(tick, "stale async result: declared World versions changed");
            }
            return Ok(());
        }
        for command in batch.commands {
            report.system_commands +=
                u64::from(command.commit_with(tick, |command| apply(world, command)));
        }
        for (event, value) in batch.events {
            if report.events.len() == MAX_QUEUE {
                return Err("event queue is full".into());
            }
            report.events.push((tick, event, value));
        }
        Ok(())
    }
}

// Start lateness, command barrier, kernel work, active frame work, return
// from the pacing wait relative to the deadline, and the slowest kernel.
type FrameTiming = (u64, u64, u64, u64, Option<i64>, Option<(usize, u64)>);

#[derive(Default)]
struct Report {
    frame_timing_ns: Vec<FrameTiming>,
    frame_intervals_ns: Vec<u64>,
    events: Vec<(u64, String, String)>,
    system_commands: u64,
    stale_system_results: u64,
    snapshot_copies: u64,
    kernel_dispatches: u64,
    kernel_rows: u64,
    snapshot_bytes: u64,
    bridge_calls: u64,
    bridge_rows: u64,
    bridge_bytes: u64,
    bridge_ns: u64,
}

type Cache = HashMap<usize, ((u64, u64), Arc<ComponentReadout>)>;

fn capture(
    world: &World,
    clock: &FrameClock,
    reads: &[usize],
    cache: &mut Cache,
    report: &mut Report,
) -> Result<Snapshot, String> {
    let mut columns = Vec::with_capacity(reads.len());
    for &column in reads {
        // Include the entity table version because readouts carry live identities.
        let version = (world.entity_version(), world.column_version(column)?);
        let entry = cache.entry(column);
        if let std::collections::hash_map::Entry::Occupied(entry) = &entry {
            let (current, readout) = entry.get();
            if *current == version {
                columns.push((column, Arc::clone(readout)));
                continue;
            }
        }
        let readout = Arc::new(
            world
                .read_component(column, None)
                .map_err(|e| e.to_string())?,
        );
        report.snapshot_copies += 1;
        report.snapshot_bytes += readout_bytes(&readout);
        cache.insert(column, (version, Arc::clone(&readout)));
        columns.push((column, readout));
    }
    Ok(Snapshot {
        clock: (clock.tick(), clock.time(), clock.dt()),
        overruns: Vec::new(),
        columns,
    })
}

struct Bridge {
    reads: Vec<usize>,
    callback: Py<PyAny>,
}

impl Bridge {
    fn present(
        &self,
        world: &World,
        clock: &FrameClock,
        cache: &mut Cache,
        report: &mut Report,
        counts: &Arc<Mutex<ReadCounts>>,
        systems: &[System],
    ) -> Result<(), String> {
        let mut snapshot = capture(world, clock, &self.reads, cache, report)?;
        snapshot.overruns = systems
            .iter()
            .filter(|s| matches!(s.work, Work::Sync(_)) && s.last_ns > 1_000_000)
            .map(|s| (s.name.clone(), s.last_ns))
            .collect();
        let rows: usize = snapshot
            .columns
            .iter()
            .map(|(_, readout)| readout.ids.len())
            .sum();
        let bytes: u64 = snapshot
            .columns
            .iter()
            .map(|(_, readout)| readout_bytes(readout))
            .sum();
        let start = Instant::now();
        let _entry = frame_probe::span(Site::Bridge);
        crate::attach_python(|py| {
            let result = (|| -> PyResult<_> {
                let snapshot = Bound::new(
                    py,
                    FrameSnapshot {
                        live: Mutex::new(Some(snapshot)),
                        counts: Arc::clone(counts),
                    },
                )?;
                let result = self.callback.call1(py, (&snapshot,));
                snapshot.get().live.lock().unwrap().take();
                result
            })();
            result.map(|_| ()).map_err(|error| error.to_string())
        })?;
        report.bridge_calls += 1;
        report.bridge_rows += rows as u64;
        report.bridge_bytes += bytes;
        report.bridge_ns += nanos(start.elapsed());
        Ok(())
    }
}

struct Loop {
    systems: Vec<System>,
    bridge: Option<Bridge>,
    profile: bool,
    state: CallState,
    owner: Arc<Mutex<Option<World>>>,
}

impl Loop {
    fn new(
        registrations: Vec<Prepared>,
        bridge: Option<Bridge>,
        state: CallState,
        owner: Arc<Mutex<Option<World>>>,
        profile: bool,
    ) -> std::io::Result<Self> {
        let mut systems = Vec::with_capacity(registrations.len());
        for (name, hz, reads, writes, participant) in registrations {
            let access = Access {
                reads: reads.into(),
                writes: writes.into(),
            };
            let work = match (hz, participant) {
                (_, Participant::Kernel(program)) => Work::Kernel(program),
                (Some(hz), Participant::Callback(callback)) => Work::Async(
                    Cadence::new(hz),
                    Worker::new(callback, access.clone(), state.clone())?,
                ),
                (None, Participant::Callback(callback)) => Work::Sync(callback),
                (_, Participant::SceneCallback(callback)) => Work::Scene(callback),
            };
            systems.push(System {
                name,
                access,
                work,
                ns: 0,
                calls: 0,
                over_budget: 0,
                last_ns: 0,
                skipped: 0,
                last_start: None,
                ran: false,
            });
        }
        Ok(Self {
            systems,
            bridge,
            state,
            owner,
            profile,
        })
    }

    fn execute(
        &mut self,
        world: &mut Option<World>,
        control: &Control,
        frames: u64,
        step_seconds: f64,
        paced: bool,
        batches_per_frame: usize,
    ) -> Result<Report, String> {
        let profile = self.profile;
        let mut report = Report::default();
        report.frame_intervals_ns.reserve(frames as usize);
        if profile {
            report.frame_timing_ns.reserve(frames as usize);
        }
        let mut previous = None;
        let mut scheduled = None;
        let mut clock = FrameClock::fixed(step_seconds);
        let step = Duration::from_secs_f64(step_seconds);
        let mut cache = Cache::new();
        let mut due = Vec::with_capacity(self.systems.len());
        for _ in 0..frames {
            let start = Instant::now();
            if !control.frame_boundary(world.as_mut().unwrap(), clock.tick(), batches_per_frame) {
                break;
            }
            let barrier = if profile { nanos(start.elapsed()) } else { 0 };
            if let Some(previous) = previous.replace(start) {
                report
                    .frame_intervals_ns
                    .push(nanos(start.duration_since(previous)));
            }
            let (kernels, slowest) = self.systems_at_barrier(
                world,
                &clock,
                &mut cache,
                &mut due,
                &mut report,
                &mut apply,
            )?;
            control.record_frame();
            let deadline = clock.advance();
            let active = if profile { nanos(start.elapsed()) } else { 0 };
            let mut wake_offset = None;
            if paced {
                control.wait_until(deadline - DEADLINE_GUARD.min(step / 10));
                if profile {
                    let wake = Instant::now();
                    wake_offset = Some(if wake >= deadline {
                        nanos(wake.duration_since(deadline)) as i64
                    } else {
                        -(nanos(deadline.duration_since(wake)) as i64)
                    });
                }
                while Instant::now() < deadline {
                    std::hint::spin_loop();
                }
            }
            if profile {
                let late = scheduled.map_or(0, |deadline| {
                    nanos(start.saturating_duration_since(deadline))
                });
                report
                    .frame_timing_ns
                    .push((late, barrier, kernels, active, wake_offset, slowest));
                scheduled = paced.then_some(deadline);
            }
        }
        Ok(report)
    }

    fn systems_at_barrier(
        &mut self,
        world: &mut Option<World>,
        clock: &FrameClock,
        cache: &mut Cache,
        due: &mut Vec<(Option<u64>, usize)>,
        report: &mut Report,
        apply: &mut impl FnMut(&mut World, Command) -> Result<Option<ComponentReadout>, String>,
    ) -> Result<(u64, Option<(usize, u64)>), String> {
        let profile = self.profile;
        let mut kernels = 0;
        let mut slowest = None;
        for system in &mut self.systems {
            system.ran = false;
        }
        // Settle ready work in registration order. A sync callback sees
        // the commits from all preceding registrations at this barrier.
        for (index, system) in self.systems.iter_mut().enumerate() {
            if let Work::Scene(callback) = &system.work {
                let start = Instant::now();
                // The application owns the World for this callback. Return it
                // before any other system, even when Python raises.
                *self.owner.lock().unwrap() = world.take();
                let entry = frame_probe::span(Site::Scheduler);
                let result = crate::attach_python(|py| {
                    let clock = (clock.tick(), clock.time(), clock.dt());
                    callback
                        .call1(py, (clock, py.None()))
                        .map(|_| ())
                        .map_err(|error| {
                            let traceback = error
                                .traceback(py)
                                .and_then(|traceback| traceback.format().ok())
                                .unwrap_or_default();
                            format!("{traceback}{error}")
                        })
                });
                drop(entry);
                *world = self.owner.lock().unwrap().take();
                result.map_err(|error| format!("{}: {error}", system.name))?;
                system.ran = true;
                system.calls += 1;
                system.last_ns = nanos(start.elapsed());
                system.ns = system.ns.max(system.last_ns);
                system.over_budget += u64::from(system.last_ns > 1_000_000);
                continue;
            }
            let world = world.as_mut().unwrap();
            let (ready, current) = match &mut system.work {
                Work::Kernel(program) => {
                    let start = Instant::now();
                    let rows = program
                        .dispatch(world, clock)
                        .map_err(|err| format!("Rust CPU kernel {}: {err}", system.name))?;
                    report.kernel_dispatches += 1;
                    report.kernel_rows += rows as u64;
                    system.calls += 1;
                    system.last_ns = nanos(start.elapsed());
                    system.ns = system.ns.max(system.last_ns);
                    system.ran = true;
                    if profile {
                        kernels += system.last_ns;
                        if slowest.is_none_or(|(_, ns)| system.last_ns > ns) {
                            slowest = Some((index, system.last_ns));
                        }
                    }
                    continue;
                }
                Work::Async(_, worker) => {
                    let Some((revision, completed)) = worker.take()? else {
                        continue;
                    };
                    system.ran = true;
                    (completed, revision.matches(world))
                }
                Work::Sync(callback) => {
                    let snap = capture(world, clock, &system.access.reads, cache, report)?;
                    system.ran = true;
                    (call(callback, snap, &system.access, &self.state), true)
                }
                Work::Scene(_) => unreachable!(),
            };
            system.finish(world, ready, report, clock.tick(), current, apply)?;
        }
        let world = world.as_mut().unwrap();
        // Prefer the least recently dispatched registration when starts
        // conflict. Ties use registration order. No missed start is queued.
        due.clear();
        for (index, system) in self.systems.iter_mut().enumerate() {
            if let Work::Async(cadence, _) = &mut system.work {
                if cadence.due(clock.time()) {
                    due.push((system.last_start, index));
                }
            }
        }
        due.sort_unstable();
        for &(_, index) in due.iter() {
            let (before, current) = self.systems.split_at_mut(index);
            let (system, after) = current.split_first_mut().unwrap();
            let Work::Async(_, worker) = &mut system.work else {
                unreachable!()
            };
            let blocked = before.iter().chain(after.iter()).any(|other| {
                matches!(&other.work, Work::Async(_, worker) if worker.pending.is_some())
                    && (system.access.writes.contains(&STRUCTURAL)
                        || other.access.writes.contains(&STRUCTURAL)
                        || conflicts(
                            &system.access.reads,
                            &system.access.writes,
                            &other.access.reads,
                            &other.access.writes,
                        ))
            });
            if blocked || worker.pending.is_some() {
                system.skipped += 1;
            } else {
                let snapshot = capture(world, clock, &system.access.reads, cache, report)?;
                let revision = Revision::capture(world, &system.access)?;
                worker.launch(snapshot, revision)?;
                system.last_start = Some(clock.tick());
            }
        }
        if let Some(bridge) = &self.bridge {
            bridge.present(
                world,
                clock,
                cache,
                report,
                &self.state.counts,
                &self.systems,
            )?;
        }
        Ok((kernels, slowest))
    }

    fn join(&mut self) {
        // Close admission before joining. Uncommitted worker results are discarded.
        for system in &mut self.systems {
            if let Work::Async(_, worker) = &mut system.work {
                worker.sender.take();
            }
        }
        for system in &mut self.systems {
            if let Work::Async(_, worker) = &mut system.work {
                if let Some(thread) = worker.thread.take() {
                    if let Ok(Some(ns)) = frame_probe::join(thread) {
                        frame_probe::record(Site::WorkerCallbackRelease, ns);
                    }
                }
                drop(worker.receiver.try_recv());
            }
        }
    }
}

#[pyclass(frozen)]
struct FrameLoop {
    owner: Arc<Mutex<Option<World>>>,
    schemas: OnceLock<Arc<[ComponentSchema]>>,
    control: Control,
    rows: Arc<Mutex<ReadCounts>>,
    metrics: Arc<Mutex<Option<FrameMetrics>>>,
    batches_per_frame: usize,
    max_rows: usize,
    owner_thread: thread::ThreadId,
}

#[pymethods]
impl FrameLoop {
    #[new]
    fn new(
        world: &PyNativeWorld,
        capacity: usize,
        batches_per_frame: usize,
        max_rows: usize,
    ) -> PyResult<Self> {
        if !(1..=MAX_QUEUE).contains(&capacity)
            || !(1..=capacity).contains(&batches_per_frame)
            || max_rows == 0
        {
            return Err(PyValueError::new_err("invalid frame queue limits"));
        }
        let control = {
            let world = world.lock()?;
            Control::new(&world, capacity, max_rows)
        };
        Ok(Self {
            owner: Arc::clone(&world.inner),
            schemas: OnceLock::new(),
            control,
            batches_per_frame,
            max_rows,
            rows: Arc::new(Mutex::new(ReadCounts::default())),
            metrics: Arc::new(Mutex::new(None)),
            owner_thread: thread::current().id(),
        })
    }

    /// The last presented frame's measured samples, or None before one has
    /// completed. Only `run_desktop(debug=true)` fills it.
    fn last_metrics<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let guard = self.metrics.lock().unwrap();
        let Some(metrics) = guard.as_ref() else {
            return Ok(None);
        };
        let out = PyDict::new(py);
        out.set_item("interval_ns", metrics.interval_ns)?;
        out.set_item("acquire_ns", metrics.acquire_ns)?;
        out.set_item("submit_ns", metrics.submit_ns)?;
        out.set_item("present_ns", metrics.present_ns)?;
        out.set_item("update_ns", metrics.update_ns)?;
        out.set_item("render_ns", metrics.render_ns)?;
        out.set_item("systems", metrics.systems.clone())?;
        out.set_item("over_budget", metrics.over_budget.clone())?;
        Ok(Some(out))
    }

    fn dispatch_kernel(
        &self,
        py: Python<'_>,
        column: usize,
        program: &kernel::KernelProgram,
        args: (u32, f32),
    ) -> PyResult<usize> {
        if thread::current().id() != self.owner_thread {
            return Err(PyRuntimeError::new_err(
                "dispatch on the World owner thread",
            ));
        }
        let (version, dt) = args;
        if version != manifoldx_core::kernel::VERSION {
            return Err(PyValueError::new_err("unsupported kernel argument version"));
        }
        py.detach(|| {
            let mut guard = self.owner.lock().unwrap();
            let world = guard.as_mut().ok_or("World already running")?;
            program.0.dispatch(world, column, dt)
        })
        .map_err(|error| PyValueError::new_err(format!("Rust CPU kernel: {error}")))
    }

    fn set(
        &self,
        root: usize,
        predicates: Vec<Predicate>,
        component: usize,
        field: usize,
        value: (Option<f32>, Option<u32>),
    ) -> PyResult<u64> {
        self.admit(set_command(root, predicates, component, field, value)?)
    }

    fn destroy(&self, py: Python<'_>, handles: &Bound<'_, PyAny>) -> PyResult<u64> {
        let credit = self.control.reserve().map_err(admission_error)?;
        let handles = handles.call0()?;
        let ids = decode_handles_limited(py, &handles, Some((self.max_rows, 16)))?;
        credit
            .submit(Command::Destroy(ids))
            .map_err(admission_error)
    }

    fn spawn(&self, py: Python<'_>, count: u32, payload: &Bound<'_, PyAny>) -> PyResult<u64> {
        let credit = self.control.reserve().map_err(admission_error)?;
        let schemas = {
            let guard = self.owner.lock().unwrap();
            self.schemas.get().cloned().or_else(|| {
                guard
                    .as_ref()
                    .map(|world| world.schemas().cloned().collect())
            })
        };
        let schemas = schemas.ok_or_else(|| PyRuntimeError::new_err("World is unavailable"))?;
        let payload = payload.call0()?;
        let command = spawn_command(
            py,
            &schemas,
            self.max_rows,
            count,
            payload.cast::<PyDict>()?,
        )?;
        credit.submit(command).map_err(admission_error)
    }

    fn stop(&self) {
        self.control.stop();
    }

    fn outcome(&self) -> Option<(u64, u64, Option<String>)> {
        let outcome = self.control.take()?;
        Some((outcome.sequence, outcome.frame, outcome.result.err()))
    }

    #[getter]
    fn stopped(&self) -> bool {
        self.control.phase() == manifoldx_core::runtime::Phase::Stopped
    }

    #[getter]
    fn full(&self) -> u64 {
        self.control.stats().full
    }

    #[getter]
    fn reads(&self) -> (u64, u64, u64) {
        let counts = self.rows.lock().unwrap();
        (counts.rows, counts.bytes, counts.calls)
    }

    fn read<'py>(
        &self,
        py: Python<'py>,
        root: usize,
        predicates: Vec<Predicate>,
        column: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let selection = selection(root, predicates)?;
        let result = {
            let guard = self.owner.lock().unwrap();
            guard.as_ref().map(|world| {
                let ids = world.select(&selection)?;
                world
                    .read_component(column, Some(&ids))
                    .map_err(|e| e.to_string())
            })
        };
        let readout = result
            .ok_or_else(|| {
                PyRuntimeError::new_err("readback requires an idle World or a snapshot lease")
            })?
            .map_err(PyValueError::new_err)?;
        let result = readout_dict(py, &readout)?;
        count_read(&self.rows, &readout);
        Ok(result)
    }

    fn read_scene<'py>(
        &self,
        py: Python<'py>,
        columns: Vec<usize>,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<Bound<'py, PyBytes>>)> {
        let (ids, readouts) = {
            let guard = self.owner.lock().unwrap();
            let world = guard
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err("scene query requires the World owner"))?;
            let ids = world.select_members(&columns).map_err(map_world_error)?;
            let readouts = columns
                .into_iter()
                .map(|column| world.read_component(column, Some(&ids)))
                .collect::<Result<Vec<_>, _>>()
                .map_err(map_world_error)?;
            (ids, readouts)
        };
        let handles = handles_bytes(&ids);
        let mut bytes = handles.len();
        let rows = readouts
            .iter()
            .map(|readout| {
                bytes += readout.data.byte_len();
                PyBytes::new(py, &column_bytes(&readout.data))
            })
            .collect();
        let mut counts = self.rows.lock().unwrap();
        counts.rows += (ids.len() * readouts.len()) as u64;
        counts.bytes += bytes as u64;
        counts.calls += 1;
        Ok((PyBytes::new(py, &handles), rows))
    }

    #[pyo3(signature = (graphics, options, registrations, startup, keyboard, position, diagnostics, application=None, debug=false, pipelined=false, realtime=false, vehicle=None, vehicle_contact=None, native_only=false, frame_policy=None, vehicle_parts=None, feedback=None, gui_feed=None, cut_feed=None, recenter=None, vehicle_feed=None))]
    #[allow(clippy::too_many_arguments)]
    fn run_desktop<'py>(
        &self,
        py: Python<'py>,
        graphics: &graphics::NativeGraphics,
        options: DesktopInput,
        registrations: Vec<Registration>,
        startup: Option<Py<PyAny>>,
        keyboard: Option<Py<PyAny>>,
        position: Option<PositionInput>,
        diagnostics: DesktopDiagnostics,
        application: Option<ApplicationInput>,
        debug: bool,
        pipelined: bool,
        realtime: bool,
        vehicle: Option<DesktopVehicleInput>,
        vehicle_contact: Option<(Py<crate::contact::PyContactFeed>, f64, f64)>,
        native_only: bool,
        frame_policy: Option<(Bound<'py, PyCapsule>, Vec<String>)>,
        vehicle_parts: Option<Vec<DesktopPartInput>>,
        feedback: Option<Py<DesktopFeedback>>,
        gui_feed: Option<Py<crate::gui::DesktopGuiFeed>>,
        cut_feed: Option<Py<crate::cut::DesktopCutFeed>>,
        recenter: Option<f64>,
        vehicle_feed: Option<Py<DesktopVehicleFeed>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if thread::current().id() != self.owner_thread {
            return Err(PyRuntimeError::new_err("run on the World owner thread"));
        }
        let (title, width, height, fullscreen, monitor, mode, hz, frame_limit, gpu_timings) =
            options;
        if width == 0
            || height == 0
            || !hz.is_finite()
            || !(1.0..=1000.0).contains(&hz)
            || frame_limit.is_some_and(|n| !(1..=100_000).contains(&n))
            || registrations.len() > MAX_SYSTEMS
        {
            return Err(PyValueError::new_err(
                "invalid desktop dimensions, frame limits or systems",
            ));
        }
        let (skip_dispatch, suppress_present, diagnostic_readback, resize_after_three) =
            diagnostics;
        if (skip_dispatch
            || suppress_present
            || diagnostic_readback
            || resize_after_three.is_some())
            && frame_limit.is_none()
        {
            return Err(PyValueError::new_err(
                "desktop diagnostics require a frame limit",
            ));
        }
        if recenter.is_some_and(|radius| {
            !radius.is_finite() || radius <= 0.0 || !native_only || position.is_some()
        }) {
            return Err(PyValueError::new_err(
                "recentering requires a native-only desktop without a resident position binding",
            ));
        }
        let position =
            position.map(
                |(column, width, offset, kernel_version, writes, wgsl)| PositionSpec {
                    column,
                    width,
                    offset,
                    kernel_version,
                    writes,
                    wgsl,
                },
            );
        if (skip_dispatch || diagnostic_readback) && position.is_none() {
            return Err(PyValueError::new_err(
                "resident diagnostics require a position binding",
            ));
        }
        let present_mode = match mode.as_str() {
            "fifo" => wgpu::PresentMode::Fifo,
            "mailbox" => wgpu::PresentMode::Mailbox,
            "immediate" => wgpu::PresentMode::Immediate,
            _ => {
                return Err(PyValueError::new_err(
                    "present must be fifo, mailbox or immediate",
                ));
            }
        };
        let registrations = registrations
            .into_iter()
            .map(|item| prepare(py, item))
            .collect::<PyResult<Vec<_>>>()?;
        *self.metrics.lock().unwrap() = None;
        if native_only
            && (application.is_some()
                || keyboard.is_some()
                || registrations.iter().any(|(_, rate, _, _, participant)| {
                    rate.is_none() && !matches!(participant, Participant::Kernel(..))
                }))
        {
            return Err(PyValueError::new_err(
                "native-only desktop cannot use synchronous Python hooks",
            ));
        }
        if vehicle_feed.is_some() && (!native_only || vehicle.is_some() || frame_policy.is_none()) {
            return Err(PyValueError::new_err(
                "vehicle rig updates require a native policy and no static binding",
            ));
        }
        if vehicle.is_none() && (vehicle_contact.is_some() || vehicle_parts.is_some()) {
            return Err(PyValueError::new_err(
                "vehicle contact and parts require a vehicle binding",
            ));
        }
        let contact = vehicle_contact
            .map(|(feed, radius, grip)| {
                if !(radius.is_finite() && radius > 0.0 && grip.is_finite() && grip >= 0.0) {
                    return Err(PyValueError::new_err(
                        "invalid vehicle contact radius or grip",
                    ));
                }
                Ok(DesktopVehicleContact {
                    feed: Arc::clone(&feed.get().0),
                    loaded: None,
                    radius,
                    grip,
                })
            })
            .transpose()?;
        let frame_policy = frame_policy
            .map(|(capsule, keys)| NativeFramePolicy::new(capsule, keys))
            .transpose()?;
        let captures = if frame_policy
            .as_ref()
            .is_some_and(|policy| policy.overlay.is_some())
        {
            let feedback = feedback.as_ref().ok_or_else(|| {
                PyValueError::new_err("native frame policy v8 requires a desktop feedback channel")
            })?;
            Some(Arc::clone(&feedback.get().captures))
        } else {
            None
        };
        let vehicle = vehicle
            .map(|(owner, handles, keymap, scale, limit)| {
                let handles = handles.bind(py);
                let ids = decode_handles_limited(py, handles, Some((1, 16)))?;
                if ids.len() != 1
                    || scale
                        .iter()
                        .any(|value| !value.is_finite() || *value <= 0.0)
                {
                    return Err(PyValueError::new_err(
                        "vehicle display requires one entity and positive scale",
                    ));
                }
                let max_steps = NonZeroU32::new(limit)
                    .filter(|steps| steps.get() <= 120)
                    .ok_or_else(|| {
                        PyValueError::new_err("vehicle substep budget must be in 1..=120")
                    })?;
                let inputs = vehicle_parts.unwrap_or_default();
                if inputs.len() > 128 {
                    return Err(PyValueError::new_err(
                        "vehicle has more than 128 desktop parts",
                    ));
                }
                let mut targets = HashSet::from([ids[0]]);
                let mut parts = Vec::with_capacity(inputs.len());
                for (id, offset, wheel, scale) in inputs {
                    let ids = decode_handles_limited(py, id.bind(py), Some((1, 16)))?;
                    if ids.len() != 1
                        || !targets.insert(ids[0])
                        || offset.iter().any(|value| !value.is_finite())
                        || scale
                            .iter()
                            .any(|value| !value.is_finite() || *value <= 0.0)
                        || wheel
                            .as_ref()
                            .is_some_and(|(_, pivot)| pivot.iter().any(|value| !value.is_finite()))
                    {
                        return Err(PyValueError::new_err(
                            "invalid or duplicate desktop vehicle part",
                        ));
                    }
                    parts.push(DesktopVehiclePart {
                        target: ids[0],
                        offset,
                        wheel,
                        scale,
                    });
                }
                let runtime = owner.get().take_for_desktop()?;
                Ok(DesktopVehicle {
                    owner,
                    runtime: Some(runtime),
                    controller: VehicleController::new(max_steps),
                    target: ids[0],
                    parts,
                    transform: None,
                    scale,
                    keymap,
                    pressed: HashSet::new(),
                    contact,
                    relocation_complete: 0,
                    pending_relocation: None,
                })
            })
            .transpose()?;
        let mut frames = WindowFrames {
            owner: self,
            native_only,
            frame_policy,
            feedback: feedback.map(|feed| Arc::clone(&feed.get().state)),
            gui_feed: gui_feed.map(|feed| Arc::clone(&feed.get().latest)),
            cut_feed: cut_feed.map(|feed| Arc::clone(&feed.get().mailbox)),
            line_feed: graphics.hosted_lines.get().cloned(),
            recenter,
            vehicle,
            vehicle_feed: vehicle_feed.map(|feed| Arc::clone(&feed.get().state)),
            vehicle_cell: None,
            retired_vehicle: None,
            registrations: Some(registrations),
            startup,
            keyboard,
            application,
            events: Vec::new(),
            cursor: None,
            modifiers: ModifiersState::empty(),
            application_systems: 0,
            position,
            resident: None,
            skip_dispatch,
            world: None,
            runner: None,
            scene: Arc::clone(&graphics.scene),
            clock: FrameClock::fixed(1.0 / hz),
            report: Report::default(),
            report_python_entries: 0,
            cache: Cache::new(),
            due: Vec::new(),
            display: None,
            frames: Vec::new(),
            frame_limit,
            debug,
            metrics: Arc::clone(&self.metrics),
            pending_metrics: None,
            pipelined,
            pending_update: None,
            realtime,
            last_update: None,
        };
        let options = DesktopOptions {
            title,
            physical_px: PhysicalSize::new(width, height),
            fullscreen,
            monitor,
            present_mode,
            renderer: RendererOptions {
                allow_software: frame_limit.is_some()
                    && std::env::var("MANIFOLDX_ALLOW_SOFTWARE").as_deref() == Ok("1"),
                ..RendererOptions::default()
            },
            sample_limit: frame_limit,
            gpu_timings,
            suppress_present,
            resize_after_three: resize_after_three
                .map(|(width, height)| PhysicalSize::new(width, height)),
            presented: Some(graphics.presented()),
            captures,
        };
        let probe_limit = if std::env::var_os("MANIFOLDX_FRAME_PROBE").is_some() {
            Some(
                frame_limit
                    .ok_or_else(|| PyValueError::new_err("frame probe requires a frame limit"))?,
            )
        } else {
            None
        };
        let session = probe_limit.map(|limit| frame_probe::Session::start(limit as usize));
        let (presented, gpu_ns, gpu_state, diagnostic) = py.detach(|| {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                desktop::run_desktop(options, &mut frames)
            }));
            let entries = DESKTOP_PYTHON_ENTRIES.with(|counter| counter.replace(None));
            frames.report_python_entries = entries.unwrap_or(0);
            {
                let _teardown = frame_probe::span(Site::Teardown);
                frames.finish();
            }
            let (presented, gpu_ns, gpu_state) = result
                .map_err(|_| PyRuntimeError::new_err("native desktop frame loop panicked"))?
                .map_err(graphics::render_error)?;
            let diagnostic = if diagnostic_readback {
                frames
                    .resident
                    .as_ref()
                    .map(ResidentKernel::diagnostic_readback)
                    .transpose()
                    .map_err(graphics::render_error)?
            } else {
                None
            };
            Ok::<_, PyErr>((presented, gpu_ns, gpu_state, diagnostic))
        })?;
        let result = PyDict::new(py);
        result.set_item("presented", presented)?;
        result.set_item("scheduler_frames", self.control.stats().frames)?;
        result.set_item("elapsed", frames.clock.time())?;
        result.set_item("bridge_calls", frames.report.bridge_calls)?;
        result.set_item("python_frame_entries", frames.report_python_entries)?;
        result.set_item("system_commands", frames.report.system_commands)?;
        result.set_item("snapshot_bytes", frames.report.snapshot_bytes)?;
        if let Some((info, adapter)) = &frames.display {
            let monitors: Vec<_> = info
                .monitors
                .iter()
                .map(|m| {
                    (
                        &m.name,
                        m.physical_px.width,
                        m.physical_px.height,
                        m.scale_factor,
                        m.refresh_millihertz,
                        m.primary,
                    )
                })
                .collect();
            result.set_item("monitors", monitors)?;
            result.set_item("monitor", info.selected_monitor)?;
            result.set_item(
                "initial_px",
                (info.physical_px.width, info.physical_px.height),
            )?;
            result.set_item("scale", info.scale_factor)?;
            result.set_item("present_mode", format!("{:?}", info.present_mode))?;
            result.set_item("format", format!("{:?}", info.format))?;
            result.set_item("adapter", adapter)?;
        }
        // Why the bounded diagnostic did or did not measure, so a null
        // `gpu_render_ns` is never mistaken for a measured zero.
        let gpu = PyDict::new(py);
        gpu.set_item("state", gpu_state.as_str())?;
        gpu.set_item("pass", "main")?;
        gpu.set_item("unit", "ns")?;
        gpu.set_item("frames", gpu_ns.len())?;
        result.set_item("gpu_timings", gpu)?;
        let samples: Vec<_> = frames
            .frames
            .iter()
            .map(|frame| {
                let sample = graphics::stats_dict(py, &frame.render)?;
                sample.set_item("sequence", frame.sequence)?;
                sample.set_item(
                    "physical_px",
                    (frame.physical_px.width, frame.physical_px.height),
                )?;
                sample.set_item("scale", frame.scale_factor)?;
                sample.set_item("wall_interval_ns", frame.wall_interval.map(nanos))?;
                sample.set_item("acquire_ns", nanos(frame.acquire))?;
                sample.set_item("submit_ns", nanos(frame.submit))?;
                sample.set_item("present_ns", nanos(frame.present))?;
                sample.set_item("gpu_render_ns", gpu_ns.get(frame.sequence as usize - 1))?;
                Ok::<_, PyErr>(sample)
            })
            .collect::<PyResult<_>>()?;
        result.set_item("samples", samples)?;
        result.set_item(
            "display_timing",
            (
                "unavailable",
                "wgpu surface API exposes no display timestamp",
            ),
        )?;

        if let Some(resident) = &frames.resident {
            let stats = &resident.stats;
            let gpu = PyDict::new(py);
            gpu.set_item("dispatches", stats.dispatches)?;
            gpu.set_item("version", stats.version)?;
            gpu.set_item("cpu_version", stats.cpu_version)?;
            gpu.set_item("row_uploads", stats.row_uploads)?;
            gpu.set_item("row_upload_bytes", stats.row_upload_bytes)?;
            gpu.set_item("field_uploads", stats.field_uploads)?;
            gpu.set_item("field_upload_bytes", stats.field_upload_bytes)?;
            gpu.set_item("mask_uploads", stats.mask_uploads)?;
            gpu.set_item("mask_upload_bytes", stats.mask_upload_bytes)?;
            gpu.set_item("uniform_uploads", stats.uniform_uploads)?;
            gpu.set_item("uniform_upload_bytes", stats.uniform_uploads * 16)?;
            gpu.set_item("generations_seeded", stats.generations_seeded)?;
            gpu.set_item("generations_retired", stats.generations_retired)?;
            if let Some((bytes, rows)) = diagnostic {
                gpu.set_item("diagnostic_readbacks", u64::from(bytes != 0))?;
                gpu.set_item("diagnostic_bytes", bytes)?;
                gpu.set_item("diagnostic_rows", rows)?;
            } else {
                gpu.set_item("diagnostic_readbacks", 0)?;
                gpu.set_item("diagnostic_bytes", 0)?;
            }
            result.set_item("resident", gpu)?;
        }
        {
            let _release = frame_probe::span(Site::CallbackRelease);
            drop(frames);
        }
        if let Some(session) = session {
            let probe = session.finish();
            let summary = PyDict::new(py);
            let sites: Vec<_> = Site::ALL.iter().map(|site| format!("{site:?}")).collect();
            let counts = |rows: frame_probe::Counts| rows.map(|row| (row.calls, row.wall_ns));
            summary.set_item("sites", sites)?;
            summary.set_item("startup", counts(probe.startup))?;
            summary.set_item("tail", counts(probe.tail))?;
            let rows: Vec<_> = probe
                .frames
                .into_iter()
                .map(|(sequence, row)| (sequence, counts(row)))
                .collect();
            summary.set_item("frames", rows)?;
            result.set_item("frame_probe", summary)?;
        }
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (frames, hz, paced, registrations, bridge, profile=false, freeze_clock=false, *, scene_registrations=Vec::new()))]
    fn run<'py>(
        &self,
        py: Python<'py>,
        frames: u64,
        hz: f64,
        paced: bool,
        registrations: Vec<Registration>,
        bridge: Option<(Vec<usize>, Py<PyAny>)>,
        profile: bool,
        freeze_clock: bool,
        scene_registrations: Vec<Registration>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if thread::current().id() != self.owner_thread {
            return Err(PyRuntimeError::new_err("run on the World owner thread"));
        }
        if !(1..=MAX_FRAMES).contains(&frames) || !hz.is_finite() || !(1.0..=1000.0).contains(&hz) {
            return Err(PyValueError::new_err("invalid frame count or rate"));
        }
        if registrations.len() + scene_registrations.len() > MAX_SYSTEMS {
            return Err(PyValueError::new_err("too many systems"));
        }
        if freeze_clock && (paced || frames != 1) {
            return Err(PyValueError::new_err(
                "a frozen clock requires one unpaced frame",
            ));
        }
        let registrations =
            registrations
                .into_iter()
                .map(|registration| prepare(py, registration))
                .chain(scene_registrations.into_iter().map(
                    |(name, hz, reads, writes, callback)| {
                        if hz.is_some() || !callback.bind(py).is_callable() {
                            return Err(PyValueError::new_err(
                                "application systems must be synchronous callbacks",
                            ));
                        }
                        Ok((
                            name,
                            hz,
                            reads,
                            writes,
                            Participant::SceneCallback(callback),
                        ))
                    },
                ))
                .collect::<PyResult<Vec<_>>>()?;
        let (world, state) = self
            .begin(
                &registrations,
                bridge.as_ref().map(|(reads, _)| reads.as_slice()),
            )
            .map_err(PyValueError::new_err)?;
        let mut world = Some(world);
        let step = if freeze_clock { 0.0 } else { 1.0 / hz };
        let bridge = bridge.map(|(reads, callback)| Bridge { reads, callback });
        let execution = py.detach(|| {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut run = Loop::new(
                    registrations,
                    bridge,
                    state,
                    Arc::clone(&self.owner),
                    profile,
                )
                .map_err(|e| e.to_string())?;
                let report = run.execute(
                    &mut world,
                    &self.control,
                    frames,
                    step,
                    paced,
                    self.batches_per_frame,
                );
                self.control.complete();
                run.join();
                Ok::<_, String>((report?, run))
            }));
            self.control.complete();
            result.map_err(|_| "native frame loop panicked".to_string())?
        });
        if world.is_some() {
            *self.owner.lock().unwrap() = world;
        }
        let (report, run) = execution.map_err(PyRuntimeError::new_err)?;
        let result = PyDict::new(py);
        result.set_item("frames", self.control.stats().frames)?;
        result.set_item("frame_intervals_ns", report.frame_intervals_ns)?;
        if profile {
            result.set_item("frame_timing_ns", report.frame_timing_ns)?;
        }
        result.set_item("events", report.events)?;
        result.set_item("system_commands", report.system_commands)?;
        result.set_item("stale_system_results", report.stale_system_results)?;
        result.set_item("snapshot_copies", report.snapshot_copies)?;
        result.set_item("kernel_backend", "rust-cpu")?;
        result.set_item("kernel_dispatches", report.kernel_dispatches)?;
        result.set_item("kernel_rows", report.kernel_rows)?;
        result.set_item("snapshot_bytes", report.snapshot_bytes)?;
        result.set_item(
            "bridge",
            (
                report.bridge_calls,
                report.bridge_rows,
                report.bridge_bytes,
                report.bridge_ns,
            ),
        )?;
        let mut systems = Vec::new();
        for system in run.systems {
            systems.push((
                system.name,
                matches!(system.work, Work::Async(..)),
                system.calls,
                system.skipped,
                system.ns,
                system.over_budget,
            ));
        }
        result.set_item("systems", systems)?;
        Ok(result)
    }
}

impl FrameLoop {
    fn begin(
        &self,
        registrations: &[Prepared],
        bridge_reads: Option<&[usize]>,
    ) -> Result<(World, CallState), String> {
        let mut guard = self.owner.lock().unwrap();
        let world = guard.as_ref();
        let world = world.ok_or("World already running")?;
        for (_, hz, reads, writes, participant) in registrations {
            match participant {
                Participant::Kernel(CpuProgram::Entity(column, program)) => {
                    program.validate_column(world, *column)?
                }
                Participant::Kernel(CpuProgram::Selection(program)) => program.validate(world)?,
                _ => {}
            }
            if hz.is_some_and(|hz| !hz.is_finite() || !(1.0..=30.0).contains(&hz)) {
                return Err("async rate must be between 1 and 30 Hz".into());
            }
            validate_columns(world, reads, writes)?;
        }
        if let Some(reads) = bridge_reads {
            validate_columns(world, reads, &[])?;
        }
        self.control.start()?;
        // Publish the startup schemas before moving the World out of the owner slot.
        let schemas = self
            .schemas
            .get_or_init(|| guard.as_ref().unwrap().schemas().cloned().collect())
            .clone();
        let world = guard.take().unwrap();
        drop(guard);

        let state = CallState {
            control: self.control.clone(),
            counts: Arc::clone(&self.rows),
            schemas,
            max_rows: self.max_rows,
        };
        Ok((world, state))
    }

    fn admit(&self, command: Command) -> PyResult<u64> {
        match self.control.submit(command) {
            Admission::Admitted(id) => Ok(id),
            other => Err(admission_error(other)),
        }
    }
}

type DesktopInput = (
    String,
    u32,
    u32,
    bool,
    Option<String>,
    String,
    f64,
    Option<u64>,
    bool,
);

type PositionInput = (usize, u32, u32, u32, Vec<(u32, u32)>, String);
type DesktopDiagnostics = (bool, bool, bool, Option<(u32, u32)>);
type ApplicationInput = (Py<PyAny>, Py<PyAny>);
type WindowInput = (&'static str, String, [f64; 4], u16, Vec<&'static str>);

type DesktopVehicleInput = (
    Py<crate::vehicles::PyVehicleRuntime>,
    Py<PyAny>,
    [Vec<String>; 5],
    [f32; 3],
    u32,
);

struct NativeFramePolicy {
    _capsule: Py<PyCapsule>,
    function: PolicyFunction,
    overlay: Option<NativeFrameOverlay>,
    context: usize,
    buttons: HashMap<String, u64>,
    input: FrameInput,
}

enum PolicyFunction {
    V7(FramePolicyFn),
    V8(FramePolicyV8Fn),
}

struct NativeFrameOverlay {
    frame: gui_paint::Frame,
    rotations: Vec<f32>,
    capture_id: u64,
    tick: u64,
    capture_ack: u64,
    capture_supported: bool,
}

impl NativeFrameOverlay {
    fn new() -> Self {
        Self {
            frame: gui_paint::Frame {
                quads: Vec::with_capacity(MAX_FRAME_QUADS),
                atlas: None,
            },
            rotations: Vec::with_capacity(MAX_FRAME_QUADS),
            capture_id: 0,
            tick: 0,
            capture_ack: 0,
            capture_supported: false,
        }
    }

    fn set(&mut self, input: &FrameInput, output: &FrameOutputV8) -> Result<(), RenderError> {
        let invalid = || RenderError::Window("invalid native screen-space quad command".into());
        let quads = output
            .quads
            .get(..output.quad_count as usize)
            .ok_or_else(invalid)?;
        self.frame.quads.clear();
        self.rotations.clear();
        let clip = [0.0, 0.0, 1.0e6, 1.0e6];
        for quad in quads {
            if !quad
                .center
                .iter()
                .all(|value| value.is_finite() && value.abs() <= 1.0e6)
                || !quad
                    .size
                    .iter()
                    .all(|value| *value > 0.0 && *value <= 1.0e6)
                || !quad.rotation.is_finite()
                || !quad.color.iter().all(|value| (0.0..=1.0).contains(value))
            {
                return Err(invalid());
            }
            let [width, height] = quad.size;
            let [r, g, b, alpha] = quad.color;
            let mut fill = manifoldx_render::renderer::srgb_to_linear([r, g, b]);
            fill[3] = alpha;
            self.frame.quads.push(Quad {
                rect: [
                    quad.center[0] - width * 0.5,
                    quad.center[1] - height * 0.5,
                    width,
                    height,
                ],
                clip,
                fill,
                border_color: [0.0; 4],
                uv: [0.0, 0.0, 1.0, 1.0],
                radius: 0.0,
                border: 0.0,
                exact: true,
                source: Source::Solid,
            });
            self.rotations.push(quad.rotation);
        }
        self.capture_id = output.capture_id;
        self.tick = input.tick;
        Ok(())
    }
}

unsafe extern "C" fn native_frame_contact(
    context: usize,
    x: f64,
    z: f64,
    near: f64,
    above: f64,
    output: *mut ContactSample,
) {
    // The desktop owner pins the snapshot until the application policy returns.
    let (Some(contact), Some(output)) = (
        unsafe { (context as *const ContactSnapshot).as_ref() },
        unsafe { output.as_mut() },
    ) else {
        return;
    };
    *output = ContactSample::default();
    if let Ok(height) = contact.height(x, z, Some(near)) {
        if height.is_finite() {
            output.flags |= 1;
            output.height = height;
        }
    }
    if let Ok(Some(roof)) = contact.roof(x, z, above) {
        output.flags |= 2;
        output.roof = roof;
    }
}

impl NativeFramePolicy {
    fn new(capsule: Bound<'_, PyCapsule>, keys: Vec<String>) -> PyResult<Self> {
        if keys.len() > u64::BITS as usize || keys.iter().any(String::is_empty) {
            return Err(PyValueError::new_err(
                "native frame policy needs at most 64 named buttons",
            ));
        }
        let count = keys.len();
        let buttons: HashMap<_, _> = keys
            .into_iter()
            .enumerate()
            .map(|(index, key)| (key, 1 << index))
            .collect();
        if buttons.len() != count {
            return Err(PyValueError::new_err(
                "duplicate native frame policy button",
            ));
        }
        let (function, overlay) = if let Ok(pointer) =
            capsule.pointer_checked(Some(FRAME_POLICY_NAME))
        {
            (
                PolicyFunction::V7(unsafe {
                    std::mem::transmute::<*mut std::ffi::c_void, FramePolicyFn>(pointer.as_ptr())
                }),
                None,
            )
        } else if let Ok(pointer) = capsule.pointer_checked(Some(FRAME_POLICY_V8_NAME)) {
            (
                PolicyFunction::V8(unsafe {
                    std::mem::transmute::<*mut std::ffi::c_void, FramePolicyV8Fn>(pointer.as_ptr())
                }),
                Some(NativeFrameOverlay::new()),
            )
        } else {
            return Err(PyValueError::new_err(
                "expected capsule manifoldx.frame_policy.v7 or manifoldx.frame_policy.v8",
            ));
        };
        let context = capsule.context()? as usize;
        Ok(Self {
            function,
            overlay,
            _capsule: capsule.unbind(),
            context,
            buttons,
            input: FrameInput::default(),
        })
    }

    fn event(&mut self, kind: &str, key: &str, data: [f64; 4], button: u16) {
        if kind == "focus_lost" {
            self.input.held = 0;
            self.input.pressed = 0;
        }
        let button = match kind {
            "key_down" | "key_up" => self.buttons.get(key).copied(),
            "pointer_down" | "pointer_up" => self.buttons.get(&format!("Mouse{button}")).copied(),
            _ => None,
        };
        if let Some(bit) = button {
            if matches!(kind, "key_down" | "pointer_down") {
                self.input.pressed |= bit & !self.input.held;
                self.input.held |= bit;
            } else {
                self.input.held &= !bit;
            }
        }
        if kind == "pointer_move" {
            self.input.pointer = [data[0], data[1]];
            self.input.pointer_delta[0] += data[2];
            self.input.pointer_delta[1] += data[3];
        } else if kind == "wheel" {
            self.input.pointer = [data[0], data[1]];
            self.input.wheel[0] += data[2];
            self.input.wheel[1] += data[3];
        }
    }

    fn step(
        &mut self,
        clock: &FrameClock,
        size: [u32; 2],
        dpi: f64,
        origin: [f64; 2],
        vehicle: Option<&DesktopVehicle>,
        action_ack: u64,
    ) -> Result<FrameOutput, RenderError> {
        self.input.tick = clock.tick();
        self.input.dt = clock.dt();
        self.input.size = size;
        self.input.dpi = dpi;
        self.input.scene_origin = origin;
        self.input.action_ack = action_ack;
        self.input.vehicle_present = 0;
        self.input.relocation_complete = vehicle.map_or(0, |vehicle| vehicle.relocation_complete);
        if let Some((position, rotation, velocity, _, _, ground)) = vehicle
            .and_then(|vehicle| vehicle.runtime.as_ref())
            .and_then(Runtime::vehicle_motion)
        {
            self.input.vehicle_present = 1;
            self.input.vehicle_position = position;
            self.input.vehicle_rotation = rotation;
            self.input.vehicle_velocity = velocity;
            self.input.vehicle_ground_height = ground;
        }
        if let Some((_, snapshot)) = vehicle
            .and_then(|vehicle| vehicle.contact.as_ref())
            .and_then(|contact| contact.loaded.as_ref())
        {
            self.input.contact_context = Arc::as_ptr(snapshot) as usize;
            self.input.contact_query = Some(native_frame_contact);
        }
        let context = self.context as *mut std::ffi::c_void;
        // Registration checked each function's capsule name and pins it.
        let (status, output) = match self.function {
            PolicyFunction::V7(function) => {
                let mut output = FrameOutput::default();
                let status = unsafe { function(context, &self.input, &mut output) };
                (status, output)
            }
            PolicyFunction::V8(function) => {
                let overlay = self.overlay.as_mut().expect("v8 policy owns an overlay");
                let input = FrameInputV8 {
                    base: self.input,
                    capture_ack: overlay.capture_ack,
                    capture_supported: u32::from(overlay.capture_supported),
                };
                let mut output = FrameOutputV8::default();
                let status = unsafe { function(context, &input, &mut output) };
                if status == 0 {
                    overlay.set(&self.input, &output)?;
                }
                (status, output.base)
            }
        };
        self.input.contact_context = 0;
        self.input.contact_query = None;
        self.input.pressed = 0;
        self.input.gui_click_present = 0;
        self.input.pointer_delta = [0.0; 2];
        self.input.wheel = [0.0; 2];
        if status != 0
            || output.drive > 1
            || output.set_camera > 1
            || output.set_gui_page > 1
            || output.set_terrain_focus > 1
            || (output.action_id != 0 && !output.action_data.iter().all(|arg| arg.is_finite()))
            || (output.view_tag != 0 && !output.view_data.iter().all(|arg| arg.is_finite()))
        {
            return Err(RenderError::Window(format!(
                "invalid native frame policy output (status {status})"
            )));
        }
        Ok(output)
    }
}

struct DesktopVehicleContact {
    feed: Arc<ContactFeed>,
    loaded: Option<(u64, Arc<ContactSnapshot>)>,
    radius: f64,
    grip: f64,
}

impl DesktopVehicleContact {
    fn ready(
        &mut self,
        runtime: &mut Runtime,
        controller: &mut VehicleController,
    ) -> Result<bool, String> {
        let ([x, _, z], _) = runtime.vehicle_pose().unwrap();
        self.prepare(runtime, controller, x, z)
    }

    fn prepare(
        &mut self,
        runtime: &mut Runtime,
        controller: &mut VehicleController,
        x: f64,
        z: f64,
    ) -> Result<bool, String> {
        if let Some((version, snapshot)) = self
            .feed
            .newer_than(self.loaded.as_ref().map(|(version, _)| *version))
        {
            if snapshot.covers(x, z, self.radius) {
                let ground = manifoldx_core::vehicles::Ground::contact_snapshot(
                    Arc::clone(&snapshot),
                    self.grip,
                )?;
                controller.replace_ground(runtime, ground)?;
                self.loaded = Some((version, snapshot));
            }
        }
        Ok(self
            .loaded
            .as_ref()
            .is_some_and(|(_, snapshot)| snapshot.covers(x, z, self.radius)))
    }
}

type DesktopPartInput = (Py<PyAny>, [f64; 3], Option<(usize, [f64; 3])>, [f32; 3]);

struct DesktopVehiclePart {
    target: EntityId,
    offset: [f64; 3],
    wheel: Option<(usize, [f64; 3])>,
    scale: [f32; 3],
}

struct DesktopVehicle {
    owner: Py<crate::vehicles::PyVehicleRuntime>,
    runtime: Option<Runtime>,
    controller: VehicleController,
    target: EntityId,
    parts: Vec<DesktopVehiclePart>,
    transform: Option<usize>,
    scale: [f32; 3],
    // Left, right, throttle, brake, handbrake. The application supplies the bindings.
    keymap: [Vec<String>; 5],
    pressed: HashSet<String>,
    contact: Option<DesktopVehicleContact>,
    relocation_complete: u64,
    pending_relocation: Option<(u64, [f64; 2])>,
}

impl DesktopVehicle {
    fn start(&mut self, world: &World) -> Result<(), RenderError> {
        let column = world
            .component_index("Transform")
            .filter(|&index| {
                world.schema(index).is_some_and(|schema| {
                    schema.width == 10 && schema.element == manifoldx_core::ecs::ElementType::F32
                })
            })
            .filter(|&index| matches!(world.is_member(index, self.target), Ok(true)))
            .ok_or_else(|| {
                RenderError::Window("vehicle display entity needs a Transform".into())
            })?;
        let runtime = self.runtime.as_ref().unwrap();
        if self.parts.iter().any(|part| {
            !matches!(world.is_member(column, part.target), Ok(true))
                || runtime
                    .vehicle_model_part_pose(part.offset, part.wheel)
                    .is_none()
        }) {
            return Err(RenderError::Window(
                "desktop vehicle part needs a valid wheel and Transform".into(),
            ));
        }
        self.transform = Some(column);
        Ok(())
    }

    fn relocate(&mut self, policy: Option<&FrameOutput>) -> Result<bool, String> {
        self.pending_relocation = None;
        let Some(policy) = policy.filter(|policy| policy.relocate > self.relocation_complete)
        else {
            return Ok(false);
        };
        let [x, z, near, yaw] = policy.relocation;
        if !x.is_finite() || !z.is_finite() || near.is_infinite() || !yaw.is_finite() {
            return Err("invalid native vehicle relocation".into());
        }
        let runtime = self.runtime.as_mut().unwrap();
        let height = if let Some(contact) = &mut self.contact {
            if contact.prepare(runtime, &mut self.controller, x, z)? {
                contact
                    .loaded
                    .as_ref()
                    .and_then(|(_, snapshot)| snapshot.height(x, z, Some(near)).ok())
            } else {
                None
            }
        } else {
            runtime.vehicle_ground_height(x, z, near)
        };
        if let Some(height) = height {
            self.controller.relocate(runtime, [x, height, z], yaw)?;
            self.relocation_complete = policy.relocate;
        } else {
            self.pending_relocation = Some((policy.relocate, [x, z]));
        }
        Ok(true)
    }

    fn update(
        &mut self,
        world: &mut World,
        dt: Duration,
        [ox, oz]: [f64; 2],
        policy: Option<&FrameOutput>,
    ) -> Result<(), RenderError> {
        let controls = if let Some(policy) = policy {
            let [steer, throttle, brake, handbrake] = policy.controls;
            manifoldx_core::vehicles::Controls::new(steer, throttle, brake, handbrake)
                .map_err(RenderError::Window)?
        } else {
            let [left, right, throttle, brake, handbrake] = self
                .keymap
                .each_ref()
                .map(|keys| f64::from(u8::from(keys.iter().any(|key| self.pressed.contains(key)))));
            manifoldx_core::vehicles::Controls {
                steer: right - left,
                throttle,
                brake,
                handbrake,
            }
        };
        let relocating = self.relocate(policy).map_err(RenderError::Window)?;
        let runtime = self.runtime.as_mut().unwrap();
        let ready = match self.contact.as_mut() {
            Some(contact) => contact
                .ready(runtime, &mut self.controller)
                .map_err(RenderError::Window)?,
            None => true,
        };
        if ready && !relocating && policy.is_none_or(|policy| policy.drive != 0) {
            self.controller
                .update(runtime, controls, dt)
                .map_err(RenderError::Window)?;
        } else {
            self.controller.pause();
        }
        let (position, rotation) = runtime.vehicle_pose().unwrap();
        let mut targets = Vec::with_capacity(self.parts.len() + 1);
        let mut rows = Vec::with_capacity((self.parts.len() + 1) * 10);
        let mut append = |target, [x, y, z]: [f64; 3], rotation, scale| {
            targets.push(target);
            rows.extend(
                [x - ox, y, z - oz]
                    .into_iter()
                    .chain(rotation)
                    .map(|value| value as f32),
            );
            rows.extend(scale);
        };
        append(self.target, position, rotation, self.scale);
        for part in &self.parts {
            let (position, rotation) = runtime
                .vehicle_model_part_pose(part.offset, part.wheel)
                .expect("desktop vehicle part validated at startup");
            append(part.target, position, rotation, part.scale);
        }
        world
            .update_rows(self.transform.unwrap(), &targets, ColumnData::F32(rows))
            .map(|_| ())
            .map_err(|error| RenderError::Window(error.to_string()))
    }
}

impl Drop for DesktopVehicle {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            self.owner.get().return_from_desktop(runtime);
        }
    }
}

type StreamedRig = (crate::stream_cells::CellKey, u64);
type RigPart = ([f64; 3], Option<(usize, [f64; 3])>, [f32; 3]);

struct PendingRig {
    sequence: u64,
    cell: StreamedRig,
    owner: Option<Py<crate::vehicles::PyVehicleRuntime>>,
    runtime: Option<Runtime>,
    parts: Vec<RigPart>,
    limit: NonZeroU32,
    contact: Option<DesktopVehicleContact>,
}

impl Drop for PendingRig {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            self.owner
                .as_ref()
                .unwrap()
                .get()
                .return_from_desktop(runtime);
        }
    }
}

#[derive(Default)]
struct VehicleFeedState {
    pending: Mutex<Option<PendingRig>>,
    installed: AtomicU64,
}

#[pyclass(
    name = "_DesktopVehicleFeed",
    module = "manifoldx._core_native",
    frozen
)]
struct DesktopVehicleFeed {
    state: Arc<VehicleFeedState>,
}

#[pymethods]
impl DesktopVehicleFeed {
    #[new]
    fn new() -> Self {
        Self {
            state: Arc::new(VehicleFeedState::default()),
        }
    }

    /// Admit a Runtime with a prepared scene cell. The cell contains one entity per
    /// declared part followed by an invisible Transform for the chassis centre.
    #[pyo3(signature = (sequence, owner, cell, parts, limit, contact=None))]
    fn publish(
        &self,
        sequence: u64,
        owner: Py<crate::vehicles::PyVehicleRuntime>,
        cell: StreamedRig,
        parts: Vec<RigPart>,
        limit: u32,
        contact: Option<(Py<crate::contact::PyContactFeed>, f64, f64)>,
    ) -> PyResult<bool> {
        let limit = NonZeroU32::new(limit)
            .filter(|limit| limit.get() <= 120)
            .ok_or_else(|| PyValueError::new_err("vehicle substep budget must be in 1..=120"))?;
        if parts.len() > 128
            || parts.iter().any(|(offset, wheel, scale)| {
                !offset.iter().all(|value| value.is_finite())
                    || wheel
                        .as_ref()
                        .is_some_and(|(_, pivot)| !pivot.iter().all(|value| value.is_finite()))
                    || !scale.iter().all(|value| value.is_finite() && *value > 0.0)
            })
        {
            return Err(PyValueError::new_err("invalid streamed vehicle parts"));
        }
        let contact = contact
            .map(|(feed, radius, grip)| {
                if !(radius.is_finite() && radius > 0.0 && grip.is_finite() && grip >= 0.0) {
                    return Err(PyValueError::new_err(
                        "invalid vehicle contact radius or grip",
                    ));
                }
                Ok(DesktopVehicleContact {
                    feed: Arc::clone(&feed.get().0),
                    loaded: None,
                    radius,
                    grip,
                })
            })
            .transpose()?;
        let mut pending = self.state.pending.lock().unwrap();
        if pending.is_some() || sequence <= self.state.installed.load(Ordering::Acquire) {
            return Ok(false);
        }
        let runtime = owner.get().take_for_desktop()?;
        *pending = Some(PendingRig {
            sequence,
            cell,
            owner: Some(owner),
            runtime: Some(runtime),
            parts,
            limit,
            contact,
        });
        Ok(true)
    }

    fn installed(&self) -> u64 {
        self.state.installed.load(Ordering::Acquire)
    }
}

type VehicleMotion = ([f64; 3], [f64; 4], [f64; 3], i32, f64, f64);
type FrameObservation = (
    u64,
    [f64; 3],
    [f64; 3],
    [u32; 2],
    Option<VehicleMotion>,
    Option<(u64, [f64; 2])>,
);

type ApplicationAction = (u64, u32, [f64; 4]);
type ViewObservation = (
    u64,
    [f64; 3],
    [f64; 3],
    [u32; 2],
    [f64; 2],
    Option<[f64; 5]>,
    Option<(u32, [f64; 5])>,
);

type VehicleObservation = (
    u64,
    f64,
    [f64; 2],
    [u32; 2],
    u32,
    u64,
    VehicleMotion,
    [bool; 4],
);

struct FeedbackSample {
    frame: FrameObservation,
    view: ViewObservation,
    vehicle: Option<VehicleObservation>,
}

#[derive(Default)]
struct FeedbackState {
    sample: Mutex<Option<FeedbackSample>>,
    action: Mutex<Option<ApplicationAction>>,
    acknowledgement: AtomicU64,
}

impl FeedbackState {
    fn publish_action(&self, output: &FrameOutput) {
        let id = output.action_id;
        let Ok(mut action) = self.action.try_lock() else {
            return;
        };
        if action.is_none() && id > self.acknowledgement.load(Ordering::Acquire) {
            *action = Some((id, output.action_kind, output.action_data));
        }
    }
}

type CapturePixels<'py> = (u32, u32, bool, Bound<'py, PyBytes>);
type DesktopCapture<'py> = (u64, u64, u64, Option<CapturePixels<'py>>, Option<String>);

#[pyclass(name = "_DesktopFeedback", module = "manifoldx._core_native", frozen)]
struct DesktopFeedback {
    state: Arc<FeedbackState>,
    captures: Arc<FrameCaptures>,
}

#[pymethods]
impl DesktopFeedback {
    #[new]
    fn new() -> Self {
        Self {
            state: Arc::new(FeedbackState::default()),
            captures: Arc::new(FrameCaptures::default()),
        }
    }

    /// Transfer one completed capture to an asynchronous consumer. The result
    /// contains (ID, policy tick, render sequence, image, error). The image is
    /// (width, height, BGRA flag, bytes), tightly packed with top row first.
    fn take_capture<'py>(&self, py: Python<'py>) -> Option<DesktopCapture<'py>> {
        let result = py.detach(|| self.captures.take())?;
        let (image, error) = match result.image {
            Ok(image) => (
                Some((
                    image.width,
                    image.height,
                    image.bgra,
                    PyBytes::new(py, &image.pixels),
                )),
                None,
            ),
            Err(error) => (None, Some(error)),
        };
        Some((result.id, result.tick, result.sequence, image, error))
    }

    /// Latest complete tick, camera eye and target in world coordinates,
    /// viewport size, and optional vehicle position, rotation, velocity,
    /// gearbox, RPM and wheel ground height, followed by any pending relocation.
    /// Called by asynchronous readers.
    fn latest(&self, py: Python<'_>, after: Option<u64>) -> Option<FrameObservation> {
        py.detach(|| {
            self.state
                .sample
                .lock()
                .ok()
                .and_then(|sample| sample.as_ref().map(|sample| sample.frame))
                .filter(|sample| after.is_none_or(|tick| sample.0 > tick))
        })
    }

    /// Frame, world eye and target, viewport, origin, terrain focus and application view.
    fn latest_view(&self, py: Python<'_>, after: Option<u64>) -> Option<ViewObservation> {
        py.detach(|| {
            self.state
                .sample
                .lock()
                .ok()
                .and_then(|sample| sample.as_ref().map(|sample| sample.view))
                .filter(|sample| after.is_none_or(|tick| sample.0 > tick))
        })
    }

    /// Frame, time, world origin, viewport, view tag, completed relocation, motion and assist lamps.
    fn latest_vehicle(&self, py: Python<'_>, after: Option<u64>) -> Option<VehicleObservation> {
        py.detach(|| {
            self.state
                .sample
                .lock()
                .ok()
                .and_then(|sample| sample.as_ref().and_then(|sample| sample.vehicle))
                .filter(|sample| after.is_none_or(|tick| sample.0 > tick))
        })
    }

    /// The action persists until an asynchronous consumer acknowledges it.
    fn pending_action(&self) -> Option<ApplicationAction> {
        self.state.action.lock().ok().and_then(|action| *action)
    }

    fn acknowledge_action(&self, id: u64) -> bool {
        let Ok(mut action) = self.state.action.lock() else {
            return false;
        };
        if !action.is_some_and(|(current, _, _)| current == id) {
            return false;
        }
        self.state.acknowledgement.store(id, Ordering::Release);
        *action = None;
        true
    }
}

struct WindowFrames<'a> {
    owner: &'a FrameLoop,
    native_only: bool,
    frame_policy: Option<NativeFramePolicy>,
    feedback: Option<Arc<FeedbackState>>,
    gui_feed: Option<Arc<crate::gui::GuiMailbox>>,
    cut_feed: Option<Arc<crate::cut::CutMailbox>>,
    line_feed: Option<Arc<graphics::LineMailbox>>,
    recenter: Option<f64>,
    vehicle: Option<DesktopVehicle>,
    vehicle_feed: Option<Arc<VehicleFeedState>>,
    vehicle_cell: Option<StreamedRig>,
    retired_vehicle: Option<DesktopVehicle>,
    registrations: Option<Vec<Prepared>>,
    startup: Option<Py<PyAny>>,
    keyboard: Option<Py<PyAny>>,
    application: Option<ApplicationInput>,
    events: Vec<WindowInput>,
    cursor: Option<[f64; 2]>,
    modifiers: ModifiersState,
    application_systems: usize,
    position: Option<PositionSpec>,
    resident: Option<ResidentKernel>,
    skip_dispatch: bool,
    world: Option<World>,
    runner: Option<Loop>,
    scene: Arc<Mutex<graphics::Scene>>,
    clock: FrameClock,
    report: Report,
    report_python_entries: u64,
    cache: Cache,
    due: Vec<(Option<u64>, usize)>,
    display: Option<(DesktopInfo, String)>,
    frames: Vec<PresentedFrame>,
    frame_limit: Option<u64>,
    debug: bool,
    metrics: Arc<Mutex<Option<FrameMetrics>>>,
    pending_metrics: Option<FrameMetrics>,
    pipelined: bool,
    pending_update: Option<([u32; 2], f64)>,
    realtime: bool,
    last_update: Option<Instant>,
}

impl WindowFrames<'_> {
    fn application_frame(&mut self, size: [u32; 2], dpi: f64) -> Result<(), RenderError> {
        let Some((begin, _)) = &self.application else {
            return Ok(());
        };
        // Lifecycle callbacks run between barriers, while the owner has exclusive
        // access to the World. Systems run after it returns to the Rust scheduler.
        let owner_slot = self.resident.is_none();
        if owner_slot {
            *self.owner.owner.lock().unwrap() = self.world.take();
        }
        let events = std::mem::take(&mut self.events);
        let entry = frame_probe::span(Site::Begin);
        let attach = frame_probe::span(Site::BeginAttach);
        let mut detach = None;
        let updates = crate::attach_python(|py| {
            drop(attach);
            let elapsed = self.clock.time();
            let result = {
                let _callback = frame_probe::span(Site::BeginCallback);
                if self.realtime {
                    begin.call1(
                        py,
                        (size, dpi, elapsed, events, owner_slot, self.clock.dt()),
                    )
                } else {
                    begin.call1(py, (size, dpi, elapsed, events, owner_slot))
                }
            };
            let updates = {
                let _registration = frame_probe::span(Site::BeginRegistration);
                result.and_then(|rows| {
                    rows.extract::<Option<Vec<Registration>>>(py)
                        .and_then(|rows| {
                            rows.map(|rows| rows.into_iter().map(|row| prepare(py, row)).collect())
                                .transpose()
                        })
                })
            };
            detach = Some(frame_probe::span(Site::BeginDetach));
            updates
        });
        drop(detach);
        drop(entry);
        if owner_slot {
            self.world = self.owner.owner.lock().unwrap().take();
        }
        let updates: Option<Vec<Prepared>> =
            updates.map_err(|error| RenderError::Window(error.to_string()))?;
        if let Some(mut updates) = updates {
            let world = self
                .world
                .as_ref()
                .expect("desktop owns the World after callbacks");
            let runner = self
                .runner
                .as_mut()
                .expect("desktop application has a scheduler");
            let original = runner.systems.len() - self.application_systems;
            if original + updates.len() > MAX_SYSTEMS {
                return Err(RenderError::Window("too many desktop systems".into()));
            }
            for (_, hz, reads, writes, participant) in &mut updates {
                validate_columns(world, reads, writes)
                    .map_err(|error| RenderError::Window(error.into()))?;
                if hz.is_some() || !matches!(participant, Participant::Callback(_)) {
                    return Err(RenderError::Window(
                        "application systems must be synchronous callbacks".into(),
                    ));
                }
                if let Some(resident) = &self.resident {
                    if reads.contains(&resident.column()) {
                        return Err(RenderError::Window(
                            "resident column cannot use CPU reads".into(),
                        ));
                    }
                }
            }
            if owner_slot {
                updates = updates
                    .into_iter()
                    .map(|(name, hz, reads, writes, participant)| match participant {
                        Participant::Callback(callback) => (
                            name,
                            hz,
                            reads,
                            writes,
                            Participant::SceneCallback(callback),
                        ),
                        _ => unreachable!("validated application callback"),
                    })
                    .collect();
            }
            self.application_systems = updates.len();
            let extra = Loop::new(
                updates,
                None,
                runner.state.clone(),
                Arc::clone(&self.owner.owner),
                runner.profile,
            )
            .map_err(|error| RenderError::Window(error.to_string()))?;
            {
                let _release = frame_probe::span(Site::CallbackRelease);
                runner.systems.truncate(original);
            }
            runner.systems.extend(extra.systems);
        }
        Ok(())
    }

    fn finish(&mut self) {
        if let Some(world) = self.world.take() {
            self.owner.control.complete();
            if let Some(runner) = self.runner.as_mut() {
                runner.join();
            }
            *self.owner.owner.lock().unwrap() = Some(world);
        }
    }

    fn observe(&self, size: [u32; 2], policy: Option<&FrameOutput>) {
        let Some(feedback) = &self.feedback else {
            return;
        };
        let Ok(scene) = self.scene.try_lock() else {
            return;
        };
        let [ox, oz] = scene.origin;
        let global = |[x, y, z]: [f32; 3]| [f64::from(x) + ox, f64::from(y), f64::from(z) + oz];
        let (eye, target) = (global(scene.camera.position), global(scene.camera.target));
        drop(scene);
        let runtime = self
            .vehicle
            .as_ref()
            .and_then(|vehicle| vehicle.runtime.as_ref());
        let motion = runtime.and_then(Runtime::vehicle_motion);
        if let Ok(mut sample) = feedback.sample.try_lock() {
            let relocation = self
                .vehicle
                .as_ref()
                .and_then(|vehicle| vehicle.pending_relocation);
            let sequence = self.clock.tick();
            let focus = policy
                .filter(|output| output.set_terrain_focus != 0)
                .map(|output| output.terrain_focus);
            let view = policy
                .filter(|output| output.view_tag != 0)
                .map(|output| (output.view_tag, output.view_data));
            *sample = Some(FeedbackSample {
                frame: (sequence, eye, target, size, motion, relocation),
                view: (sequence, eye, target, size, [ox, oz], focus, view),
                vehicle: motion
                    .zip(runtime.and_then(Runtime::vehicle_assist_lamps))
                    .map(|(motion, lamps)| {
                        let tag = policy.map_or(0, |output| output.view_tag);
                        let placed = self
                            .vehicle
                            .as_ref()
                            .map_or(0, |vehicle| vehicle.relocation_complete);
                        (
                            sequence,
                            self.clock.time(),
                            [ox, oz],
                            size,
                            tag,
                            placed,
                            motion,
                            lamps,
                        )
                    }),
            });
        }
    }

    fn install_vehicle(&mut self) -> Result<(), RenderError> {
        let Some(feed) = &self.vehicle_feed else {
            return Ok(());
        };
        if let Some(retired) = self.retired_vehicle.as_mut() {
            if !retired
                .owner
                .get()
                .try_return_from_desktop(&mut retired.runtime)
            {
                return Ok(());
            }
            self.retired_vehicle = None;
        }
        let Ok(mut slot) = feed.pending.try_lock() else {
            return Ok(());
        };
        let Some(pending) = slot.as_ref() else {
            return Ok(());
        };
        let Ok(mut scene) = self.scene.try_lock() else {
            return Ok(());
        };
        let Some(ids) = scene.streamed_entities(pending.cell.0, pending.cell.1) else {
            return Ok(());
        };
        let Some((&target, pieces)) = ids.split_last() else {
            return Err(RenderError::Window(
                "streamed vehicle needs a chassis Transform".into(),
            ));
        };
        if pieces.len() != pending.parts.len() {
            return Err(RenderError::Window(
                "streamed vehicle entity count does not match the declared parts".into(),
            ));
        }
        let parts = pieces
            .iter()
            .zip(&pending.parts)
            .map(|(&target, &(offset, wheel, scale))| DesktopVehiclePart {
                target,
                offset,
                wheel,
                scale,
            })
            .collect();
        let mut pending = slot.take().unwrap();
        let _install = frame_probe::span(Site::NativeVehicleRig);
        let mut vehicle = DesktopVehicle {
            owner: pending.owner.take().unwrap(),
            runtime: pending.runtime.take(),
            controller: VehicleController::new(pending.limit),
            target,
            parts,
            transform: None,
            scale: [1.0; 3],
            keymap: std::array::from_fn(|_| Vec::new()),
            pressed: HashSet::new(),
            contact: pending.contact.take(),
            relocation_complete: self
                .vehicle
                .as_ref()
                .map_or(0, |previous| previous.relocation_complete),
            pending_relocation: None,
        };
        let world = self.world.as_mut().expect("desktop start owns the World");
        vehicle.start(world)?;
        if let Some((key, version)) = self.vehicle_cell.replace(pending.cell) {
            scene.hide_streamed(world, key, version)?;
        }
        self.retired_vehicle = self.vehicle.replace(vehicle);
        feed.installed.store(pending.sequence, Ordering::Release);
        Ok(())
    }

    fn update(&mut self, size: [u32; 2], dpi: f64) -> Result<bool, RenderError> {
        let _update = frame_probe::span(Site::Update);
        let started = Instant::now();
        if self.realtime {
            if let Some(previous) = self.last_update.replace(started) {
                self.clock.set_step(started.duration_since(previous));
            }
        }
        self.application_frame(size, dpi)?;
        let world = self.world.as_mut().expect("desktop start owns the World");
        let control = &self.owner.control;
        let resident = &mut self.resident;
        let mut commit = |world: &mut World, command| match resident {
            Some(resident) => resident.apply(world, command),
            None => apply(world, command),
        };
        if !control.frame_boundary_with(
            self.clock.tick(),
            self.owner.batches_per_frame,
            |command| commit(world, command),
        ) {
            return Ok(false);
        }
        self.runner
            .as_mut()
            .expect("desktop start owns the scheduler")
            .systems_at_barrier(
                &mut self.world,
                &self.clock,
                &mut self.cache,
                &mut self.due,
                &mut self.report,
                &mut commit,
            )
            .map_err(RenderError::Window)?;
        // The desktop Engine owns this queue and has no external receipt consumer.
        // Return credit after each barrier and surface any rejected scene edit.
        while let Some(outcome) = control.take() {
            if let Err(error) = outcome.result {
                return Err(RenderError::Window(format!(
                    "scene command {} at frame {}: {error}",
                    outcome.sequence, outcome.frame
                )));
            }
        }
        self.install_vehicle()?;
        let origin = if self.frame_policy.is_some() || self.vehicle.is_some() {
            frame_probe::lock(&self.scene, Site::SceneLock)
                .unwrap()
                .origin
        } else {
            [0.0; 2]
        };
        let action_ack = self.feedback.as_ref().map_or(0, |feedback| {
            feedback.acknowledgement.load(Ordering::Acquire)
        });
        let policy = self
            .frame_policy
            .as_mut()
            .map(|policy| {
                policy.step(
                    &self.clock,
                    size,
                    dpi,
                    origin,
                    self.vehicle.as_ref(),
                    action_ack,
                )
            })
            .transpose()?;
        if let Some(vehicle) = &mut self.vehicle {
            let world = self.world.as_mut().expect("desktop start owns the World");
            vehicle.update(
                world,
                Duration::from_secs_f64(self.clock.dt()),
                origin,
                policy.as_ref(),
            )?;
        }
        if let Some(policy) = policy.as_ref().filter(|policy| policy.set_camera != 0) {
            let camera = graphics::camera_from_input((
                policy.eye,
                policy.target,
                policy.up,
                policy.fov,
                policy.near,
                policy.far,
                policy.vertical_scale,
            ))
            .map_err(|error| RenderError::Window(error.into()))?;
            frame_probe::lock(&self.scene, Site::SceneLock)
                .unwrap()
                .camera = camera;
        }
        if let Some((_, after)) = &self.application {
            let _entry = frame_probe::span(Site::Prepare);
            crate::attach_python(|py| after.call0(py))
                .map_err(|error| RenderError::Window(error.to_string()))?;
        }
        if policy.is_some() || self.gui_feed.is_some() {
            let mut scene = frame_probe::lock(&self.scene, Site::SceneLock).unwrap();
            let page = policy
                .as_ref()
                .and_then(|policy| (policy.set_gui_page != 0).then_some(policy.gui_page))
                .or(scene.hosted_gui_page);
            let updated = match &self.gui_feed {
                Some(feed) => scene
                    .gui
                    .accept_page_update(feed)
                    .map_err(|error| RenderError::Window(error.into()))?,
                None => false,
            };
            let shown = if policy.is_some() || page.is_some() {
                scene.gui.show_page(page, size, dpi)
            } else {
                Ok(())
            };
            if updated {
                frame_probe::record(Site::NativeGuiPage, 0);
                self.gui_feed.as_ref().unwrap().complete();
            }
            shown.map_err(|error| RenderError::Window(error.into()))?;
        }
        if let Some(feed) = &self.cut_feed {
            let focus = policy
                .as_ref()
                .filter(|output| output.set_terrain_focus != 0);
            let focus = focus.map(|output| (output.terrain_focus, size[1]));
            if let Some(([x, z, height, fov, far], _)) = focus {
                if ![x, z, height, fov, far]
                    .iter()
                    .all(|value| value.is_finite())
                    || !(0.0 < fov && fov < 180.0)
                    || far <= 0.0
                {
                    return Err(RenderError::Window("invalid native terrain focus".into()));
                }
            }
            feed.advance(focus);
        }
        if let Some(lines) = self.line_feed.as_ref().and_then(|feed| feed.take()) {
            let _publication = frame_probe::span(Site::NativeLines);
            frame_probe::lock(&self.scene, Site::SceneLock)
                .unwrap()
                .accept_lines(lines);
        }
        if self.native_only {
            let mut scene = frame_probe::lock(&self.scene, Site::SceneLock).unwrap();
            scene.animate(self.clock.time());
            if let Some(radius) = self.recenter {
                scene.recenter(
                    self.world.as_mut().expect("desktop start owns the World"),
                    radius,
                )?;
            }
        }
        if let Some(output) = policy.as_ref().filter(|output| output.action_id != 0) {
            let feedback = self.feedback.as_ref().ok_or_else(|| {
                RenderError::Window(
                    "native frame action requires a desktop feedback channel".into(),
                )
            })?;
            feedback.publish_action(output);
        }
        self.observe(size, policy.as_ref());
        self.report.events.clear();
        let update_ns = nanos(started.elapsed());
        let (systems, over_budget) = if self.debug {
            let runner = self
                .runner
                .as_ref()
                .expect("desktop start owns the scheduler");
            let systems = runner
                .systems
                .iter()
                .filter(|system| system.ran)
                .map(|system| (system.name.clone(), system.last_ns))
                .collect();
            // A synchronous Python callback over the frame budget is the
            // documented HUD/bench signal, so only that lane is marked here.
            let over_budget = runner
                .systems
                .iter()
                .filter(|system| {
                    system.ran
                        && matches!(system.work, Work::Sync(_) | Work::Scene(_))
                        && system.last_ns > 1_000_000
                })
                .map(|system| (system.name.clone(), system.last_ns))
                .collect();
            (systems, over_budget)
        } else {
            (Vec::new(), Vec::new())
        };
        if self.debug {
            let metrics = self
                .pending_metrics
                .get_or_insert_with(FrameMetrics::default);
            metrics.update_ns = update_ns;
            metrics.systems = systems;
            metrics.over_budget = over_budget;
        }
        Ok(true)
    }
}

impl DesktopApplication for WindowFrames<'_> {
    fn start(
        &mut self,
        _window: &Window,
        renderer: &mut NativeRenderer,
        info: &DesktopInfo,
        _: &wgpu::Adapter,
    ) -> Result<bool, RenderError> {
        if self
            .frame_policy
            .as_ref()
            .is_some_and(|policy| policy.overlay.is_some())
        {
            renderer.prepare_overlay(MAX_FRAME_QUADS);
        }
        self.display = Some((info.clone(), renderer.adapter().to_json()));
        let entry = frame_probe::span(Site::Startup);
        if let Some(startup) = &self.startup {
            let active = crate::attach_python(|py| startup.call0(py)?.extract::<bool>(py))
                .map_err(|error| RenderError::Window(error.to_string()))?;
            if !active {
                return Ok(false);
            }
        }
        drop(entry);
        frame_probe::started();
        let registrations = self
            .registrations
            .take()
            .ok_or_else(|| RenderError::Window("cannot restart the desktop scheduler".into()))?;
        let (world, state) = self
            .owner
            .begin(&registrations, None)
            .map_err(RenderError::Window)?;
        self.world = Some(world);
        if let Some(vehicle) = &mut self.vehicle {
            vehicle.start(self.world.as_ref().unwrap())?;
        }
        if let Some(position) = self.position.take() {
            renderer.prepare_resident_positions()?;
            if registrations.iter().any(|(_, hz, reads, writes, participant)| {
                reads.contains(&position.column)
                    || (hz.is_some() || matches!(participant, Participant::Kernel(CpuProgram::Selection(_)))) && writes.contains(&position.column)
                    || matches!(participant, Participant::Kernel(CpuProgram::Entity(column, _)) if *column == position.column)
            }) {
                return Err(RenderError::Window("resident column cannot use CPU reads, async writes or a CPU kernel".into()));
            }
            self.resident = Some(ResidentKernel::new(
                renderer,
                self.world.as_ref().unwrap(),
                position,
            )?);
        }
        self.runner = Some(
            Loop::new(
                registrations,
                None,
                state,
                Arc::clone(&self.owner.owner),
                self.frame_limit.is_some(),
            )
            .map_err(|error| RenderError::Window(error.to_string()))?,
        );
        DESKTOP_PYTHON_ENTRIES.with(|counter| counter.set(Some(0)));
        Ok(true)
    }

    fn draw(
        &mut self,
        window: &Window,
        renderer: &mut NativeRenderer,
        encoder: &mut wgpu::CommandEncoder,
        target: FrameTarget<'_>,
    ) -> Result<Option<RenderStats>, RenderError> {
        if self
            .frame_limit
            .is_some_and(|limit| self.clock.tick() >= limit)
        {
            return Ok(None);
        }
        let size = [target.width, target.height];
        let dpi = window.scale_factor();
        // Bootstrap the scene before its first draw. Subsequent frames can run
        // their systems while the GPU executes the submitted, previous state.
        if self.pipelined && self.clock.tick() != 0 {
            self.pending_update = Some((size, dpi));
        } else if !self.update(size, dpi)? {
            return Ok(None);
        }
        let world = self.world.as_mut().expect("desktop start owns the World");
        let _render = frame_probe::span(Site::Render);
        let render_start = Instant::now();
        let dispatch = graphics::compute_overrides(&self.scene, !self.native_only)?;
        let camera = {
            let mut scene = frame_probe::lock(&self.scene, Site::SceneLock).unwrap();
            scene.run_compute(renderer, world, self.clock.dt() as f32, &dispatch)?;
            scene.apply(renderer, world)?
        };
        renderer.set_frame_time(self.clock.time() + self.clock.dt());
        if let Some(resident) = &mut self.resident {
            resident.dispatch(world, encoder, self.clock.dt() as f32, self.skip_dispatch)?;
        }
        let target = FrameTarget {
            positions: self.resident.as_ref().map(ResidentKernel::positions),
            clear: renderer.background(),
            ..target
        };
        let output = target.color;
        let draw = renderer.encode_world_to_target(
            encoder,
            target,
            world,
            graphics::source(world)?,
            &camera,
        )?;
        if let Some(overlay) = self
            .frame_policy
            .as_ref()
            .and_then(|policy| policy.overlay.as_ref())
        {
            renderer.draw_overlay(encoder, output, size, &overlay.frame, &overlay.rotations)?;
        }
        if self.debug {
            self.pending_metrics
                .get_or_insert_with(FrameMetrics::default)
                .render_ns = nanos(render_start.elapsed());
        }
        Ok(Some(draw))
    }

    fn capture_supported(&mut self, supported: bool) {
        if let Some(overlay) = self
            .frame_policy
            .as_mut()
            .and_then(|policy| policy.overlay.as_mut())
        {
            overlay.capture_supported = supported;
        }
    }

    fn capture_request(&self) -> Option<(u64, u64)> {
        let overlay = self.frame_policy.as_ref()?.overlay.as_ref()?;
        (overlay.capture_id != 0).then_some((overlay.capture_id, overlay.tick))
    }

    fn capture_admitted(&mut self, id: u64) {
        if let Some(overlay) = self
            .frame_policy
            .as_mut()
            .and_then(|policy| policy.overlay.as_mut())
        {
            overlay.capture_ack = id;
        }
    }

    fn submitted(&mut self) -> Result<bool, RenderError> {
        if let Some((size, dpi)) = self.pending_update.take() {
            if !self.update(size, dpi)? {
                return Ok(false);
            }
        }
        self.owner.control.record_frame();
        self.clock.advance();
        Ok(true)
    }

    fn event(&mut self, _: &Window, event: &WindowEvent) -> Result<(), RenderError> {
        let mut data = [0.0; 4];
        let mut key = String::new();
        let mut button = 0;
        let name = match event {
            WindowEvent::Focused(false) | WindowEvent::CloseRequested | WindowEvent::Destroyed => {
                self.cursor = None;
                self.modifiers = ModifiersState::empty();
                "focus_lost"
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
                return Ok(());
            }
            WindowEvent::KeyboardInput { event, .. } => {
                key = match &event.logical_key {
                    Key::Character(name) => name.to_lowercase(),
                    Key::Named(NamedKey::Space) => "Space".into(),
                    Key::Named(name) => format!("{name:?}"),
                    _ => return Ok(()),
                };
                if event.state.is_pressed() {
                    "key_down"
                } else {
                    "key_up"
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let current = [position.x, position.y];
                let previous = self.cursor.replace(current).unwrap_or(current);
                data = [
                    current[0],
                    current[1],
                    current[0] - previous[0],
                    current[1] - previous[1],
                ];
                "pointer_move"
            }
            WindowEvent::MouseInput {
                state,
                button: mouse,
                ..
            } => {
                let [x, y] = self.cursor.unwrap_or_default();
                data = [x, y, 0.0, 0.0];
                button = match mouse {
                    MouseButton::Left => 1,
                    MouseButton::Right => 2,
                    MouseButton::Middle => 3,
                    MouseButton::Back => 4,
                    MouseButton::Forward => 5,
                    MouseButton::Other(value) => *value,
                };
                if state.is_pressed() {
                    "pointer_down"
                } else {
                    "pointer_up"
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let [x, y] = self.cursor.unwrap_or_default();
                let (dx, dy) = match delta {
                    MouseScrollDelta::LineDelta(dx, dy) => {
                        (-f64::from(*dx) * 100.0, -f64::from(*dy) * 100.0)
                    }
                    MouseScrollDelta::PixelDelta(point) => (-point.x, -point.y),
                };
                data = [x, y, dx, dy];
                "wheel"
            }
            _ => return Ok(()),
        };
        if let Some(policy) = &mut self.frame_policy {
            let phase = match name {
                "pointer_down" if button == 1 => Some(Pointer::Down),
                "pointer_up" if button == 1 => Some(Pointer::Up),
                "pointer_move" => Some(Pointer::Move),
                "wheel" => Some(Pointer::Wheel),
                _ => None,
            };
            let (consumed, click) = if let Some(phase) = phase {
                frame_probe::lock(&self.scene, Site::SceneLock)
                    .unwrap()
                    .gui
                    .route_native(phase, [data[0], data[1]])
            } else {
                (false, None)
            };
            if let Some(id) = click {
                frame_probe::record(Site::NativeGuiClick, 0);
                policy.input.gui_click_present = 1;
                policy.input.gui_click = id;
            }
            if name == "focus_lost" {
                frame_probe::lock(&self.scene, Site::SceneLock)
                    .unwrap()
                    .gui
                    .reset();
            }
            // Always release the application's own button state even if the pointer has crossed onto GUI.
            if !consumed || name == "pointer_up" {
                policy.event(name, &key, data, button);
            }
        }
        if let Some(vehicle) = &mut self.vehicle {
            match name {
                "focus_lost" => vehicle.pressed.clear(),
                "key_down"
                    if vehicle
                        .keymap
                        .iter()
                        .flatten()
                        .any(|binding| binding == &key) =>
                {
                    vehicle.pressed.insert(key.clone());
                }
                "key_up" => {
                    vehicle.pressed.remove(&key);
                }
                _ => {}
            }
        }
        if self.application.is_some() {
            let modifiers = [
                (ModifiersState::SHIFT, "Shift"),
                (ModifiersState::CONTROL, "Control"),
                (ModifiersState::ALT, "Alt"),
                (ModifiersState::SUPER, "Meta"),
            ]
            .into_iter()
            .filter_map(|(flag, name)| self.modifiers.contains(flag).then_some(name))
            .collect();
            self.events.push((name, key, data, button, modifiers));
        } else if matches!(name, "focus_lost" | "key_down" | "key_up") {
            let key = (name != "focus_lost").then_some(key);
            let _entry = frame_probe::span(Site::Input);
            if let Some(keyboard) = &self.keyboard {
                crate::attach_python(|py| keyboard.call1(py, (key, name == "key_down")))
                    .map_err(|error| RenderError::Window(error.to_string()))?;
            }
        }
        Ok(())
    }

    fn presented(&mut self, frame: PresentedFrame) -> Result<(), RenderError> {
        if self.debug {
            if let Some(mut metrics) = self.pending_metrics.take() {
                metrics.interval_ns = frame.wall_interval.map(nanos).unwrap_or(0);
                metrics.acquire_ns = nanos(frame.acquire);
                metrics.submit_ns = nanos(frame.submit);
                metrics.present_ns = nanos(frame.present);
                *self.metrics.lock().unwrap() = Some(metrics);
            }
        }
        if self.frame_limit.is_some() {
            frame_probe::presented(frame.sequence);
            self.frames.push(frame);
        }
        Ok(())
    }
}

fn admission_error(admission: Admission) -> PyErr {
    match admission {
        Admission::Full => PyRuntimeError::new_err("frame command queue is full"),
        Admission::Stopped => PyRuntimeError::new_err("frame command queue is stopped"),
        Admission::Error(error) => PyValueError::new_err(error),
        Admission::Admitted(_) => unreachable!(),
    }
}

fn validate_columns(world: &World, reads: &[usize], writes: &[usize]) -> Result<(), &'static str> {
    let mut bytes = 0;
    for &index in reads {
        let schema = world.schema(index).ok_or("unknown read column")?;
        bytes += world.capacity() as usize * (17 + schema.width as usize * 4);
        if bytes > MAX_SNAPSHOT_BYTES {
            return Err("declared snapshot exceeds byte limit");
        }
    }
    for &index in writes {
        if index != STRUCTURAL {
            world.schema(index).ok_or("unknown write column")?;
        }
    }
    Ok(())
}

fn spawn_command(
    py: Python<'_>,
    schemas: &[ComponentSchema],
    max_rows: usize,
    count: u32,
    args: &Bound<'_, PyDict>,
) -> PyResult<Command> {
    if count as usize > max_rows || args.len() > schemas.len() {
        return Err(PyValueError::new_err(
            "spawn command exceeds row or column limit",
        ));
    }
    let mut bytes = u64::from(count) * 16;
    if bytes > MAX_COMMAND_BYTES as u64 {
        return Err(PyValueError::new_err("spawn command exceeds byte limit"));
    }
    let mut payload = Vec::with_capacity(args.len());
    for (component, value) in args {
        let component = component.extract::<usize>()?;
        let schema = schemas
            .get(component)
            .ok_or_else(|| PyValueError::new_err("unknown spawn component"))?;
        let width = schema.width as usize;
        bytes += 8 + u64::from(count) * u64::from(schema.width) * 4;
        if bytes > MAX_COMMAND_BYTES as u64 {
            return Err(PyValueError::new_err("spawn command exceeds byte limit"));
        }
        let rows = count as usize;
        let data = match schema.element {
            ElementType::F32 if width == 0 && value.is_none() => ColumnData::F32(Vec::new()),
            ElementType::U32 if width == 0 && value.is_none() => ColumnData::U32(Vec::new()),
            ElementType::F32 => ColumnData::F32(read_matrix::<f32>(
                py,
                &value,
                rows,
                width,
                schema.element,
                "spawn rows",
            )?),
            ElementType::U32 => ColumnData::U32(read_matrix::<u32>(
                py,
                &value,
                rows,
                width,
                schema.element,
                "spawn rows",
            )?),
        };
        payload.push(ComponentPayload { component, data });
    }
    Ok(Command::Spawn { count, payload })
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("_STRUCTURAL_ACCESS", STRUCTURAL)?;
    module.add_class::<FrameLoop>()?;
    module.add_class::<FrameSnapshot>()?;
    module.add_class::<FrameCommands>()?;
    module.add_class::<DesktopFeedback>()?;
    module.add_class::<DesktopVehicleFeed>()?;
    module.add_class::<crate::gui::DesktopGuiFeed>()?;
    Ok(())
}
