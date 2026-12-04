//! Thread-local desktop diagnostics. Samples are drained after the window loop.

use std::{
    cell::RefCell,
    sync::{LockResult, Mutex, MutexGuard, TryLockError},
    time::Instant,
};

#[derive(Clone, Copy, Debug)]
pub enum Site {
    Startup,
    Input,
    Update,
    Begin,
    Scheduler,
    Bridge,
    Prepare,
    Compute,
    Render,
    Publish,
    Retire,
    ControlLock,
    SceneLock,
    WorkerJoin,
    Teardown,
    CallbackRelease,
    WorkerCallbackRelease,
    PythonAttach,
    NativeGuiClick,
    NativeCut,
    NativeLines,
    NativeOrigin,
    NativeGuiPage,
    NativeVehicleRig,
    PublishRejected,
    Hide,
    BeginAttach,
    BeginCallback,
    BeginRegistration,
    BeginDetach,
}

impl Site {
    pub const ALL: [Self; 30] = [
        Self::Startup,
        Self::Input,
        Self::Update,
        Self::Begin,
        Self::Scheduler,
        Self::Bridge,
        Self::Prepare,
        Self::Compute,
        Self::Render,
        Self::Publish,
        Self::Retire,
        Self::ControlLock,
        Self::SceneLock,
        Self::WorkerJoin,
        Self::Teardown,
        Self::CallbackRelease,
        Self::WorkerCallbackRelease,
        Self::PythonAttach,
        Self::NativeGuiClick,
        Self::NativeCut,
        Self::NativeLines,
        Self::NativeOrigin,
        Self::NativeGuiPage,
        Self::NativeVehicleRig,
        Self::PublishRejected,
        Self::Hide,
        Self::BeginAttach,
        Self::BeginCallback,
        Self::BeginRegistration,
        Self::BeginDetach,
    ];
}

#[derive(Clone, Copy, Default)]
pub struct Sample {
    pub calls: u64,
    pub wall_ns: u64,
}

pub type Counts = [Sample; Site::ALL.len()];

pub struct Capture {
    limit: usize,
    pub startup: Counts,
    pub frames: Vec<(u64, Counts)>,
    pub tail: Counts,
}

thread_local! {
    static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

pub struct Session;

impl Session {
    pub fn start(limit: usize) -> Self {
        CAPTURE.with_borrow_mut(|slot| {
            assert!(slot.is_none(), "nested frame probe");
            *slot = Some(Capture {
                limit,
                startup: Counts::default(),
                frames: Vec::with_capacity(limit),
                tail: Counts::default(),
            });
        });
        Self
    }

    pub fn finish(self) -> Capture {
        CAPTURE.with_borrow_mut(|slot| slot.take().expect("active frame probe"))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        CAPTURE.with_borrow_mut(|slot| *slot = None);
    }
}

pub fn started() {
    CAPTURE.with_borrow_mut(|slot| {
        if let Some(capture) = slot {
            capture.startup = std::mem::take(&mut capture.tail);
        }
    });
}

pub fn presented(sequence: u64) {
    CAPTURE.with_borrow_mut(|slot| {
        if let Some(capture) = slot {
            if capture.frames.len() < capture.limit {
                capture
                    .frames
                    .push((sequence, std::mem::take(&mut capture.tail)));
            }
        }
    });
}

pub struct Span(Option<(Site, Instant)>);

impl Drop for Span {
    fn drop(&mut self) {
        if let Some((site, start)) = self.0 {
            let ns = start.elapsed().as_nanos() as u64;
            record(site, ns);
        }
    }
}

pub fn record(site: Site, ns: u64) {
    CAPTURE.with_borrow_mut(|slot| {
        if let Some(capture) = slot {
            let sample = &mut capture.tail[site as usize];
            sample.calls += 1;
            sample.wall_ns += ns;
        }
    });
}

pub fn active() -> bool {
    CAPTURE.with_borrow(Option::is_some)
}

pub fn span(site: Site) -> Span {
    Span(CAPTURE.with_borrow(|slot| slot.as_ref().map(|_| (site, Instant::now()))))
}

pub fn lock<T>(mutex: &Mutex<T>, site: Site) -> LockResult<MutexGuard<'_, T>> {
    if active() {
        match mutex.try_lock() {
            Ok(guard) => return Ok(guard),
            Err(TryLockError::Poisoned(err)) => return Err(err),
            Err(TryLockError::WouldBlock) => {
                let _wait = span(site);
                return mutex.lock();
            }
        }
    }
    mutex.lock()
}

/// Count joins that found a worker unfinished at the probe.
pub fn join<T>(thread: std::thread::JoinHandle<T>) -> std::thread::Result<T> {
    let _wait = (active() && !thread.is_finished()).then(|| span(Site::WorkerJoin));
    thread.join()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, time::Duration};

    #[test]
    fn separates_frames_and_detects_unfinished_worker() {
        let session = Session::start(1);
        {
            let _span = span(Site::Startup);
        }
        started();
        let (send, receive) = mpsc::channel();
        join(std::thread::spawn(move || {
            send.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(5));
        }))
        .unwrap();
        receive.recv().unwrap();
        presented(1);
        let done = std::thread::spawn(|| {});
        while !done.is_finished() {
            std::thread::yield_now();
        }
        join(done).unwrap();
        let capture = session.finish();
        assert_eq!(capture.startup[Site::Startup as usize].calls, 1);
        assert_eq!(capture.frames[0].0, 1);
        assert_eq!(capture.frames[0].1[Site::WorkerJoin as usize].calls, 1);
        assert_eq!(capture.tail[Site::WorkerJoin as usize].calls, 0);
    }
}
