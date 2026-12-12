//! The C boundary between manifoldx and a game's native crate.
//!
//! Both wheels compile against these `#[repr(C)]` types and the versioned
//! capsule name. No Rust type with a Rust layout crosses: the engine owns the
//! output buffers and the game only calls the sinks it is handed.

use std::ffi::{c_void, CStr};

/// The capsule a game exports for a cell builder. The engine checks this name
/// before it calls the pointer; a mismatch fails at registration, not in a frame.
pub const BUILDER_NAME: &CStr = c"manifoldx.builder.v1";

/// What the engine asks for. `x` and `y` are the cell's world origin, `size` its
/// side in metres, `lod` a level of detail and `seed` the world seed.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CellRequest {
    pub x: f64,
    pub y: f64,
    pub size: f32,
    pub lod: u32,
    pub seed: u64,
}

/// The sinks the engine hands a builder. The builder never returns memory of its
/// own: it pushes into these and the engine copies into its store or the GPU.
#[repr(C)]
pub struct BuildOutput {
    pub ctx: *mut c_void,
    /// positions: `vertices` triples of f32; normals: the same count of triples;
    /// indices: `index_count` u32. Returns a mesh id.
    pub push_mesh: unsafe extern "C" fn(
        ctx: *mut c_void,
        positions: *const f32,
        vertices: usize,
        normals: *const f32,
        indices: *const u32,
        index_count: usize,
        material: u32,
    ) -> u32,
    /// `rows` is `row_count` rows of `row_bytes` bytes for the given archetype.
    pub spawn: unsafe extern "C" fn(
        ctx: *mut c_void,
        archetype: u32,
        rows: *const u8,
        row_count: usize,
        row_bytes: usize,
    ),
    /// A human-readable error, copied by the engine before the builder returns.
    pub error: unsafe extern "C" fn(ctx: *mut c_void, message: *const u8, len: usize),
}

/// The function a capsule points at. `0` is success; anything else is a failure
/// whose message went through `error`.
pub type BuilderFn = unsafe extern "C" fn(*const CellRequest, *mut BuildOutput) -> i32;

/// A safe wrapper over the engine's sinks, for the game side.
pub struct Output {
    ptr: *mut BuildOutput,
}

impl Output {
    /// # Safety
    /// `ptr` must point at a live `BuildOutput` for the duration of the call.
    pub unsafe fn new(ptr: *mut BuildOutput) -> Self {
        Self { ptr }
    }

    pub fn mesh(
        &mut self,
        positions: &[f32],
        normals: &[f32],
        indices: &[u32],
        material: u32,
    ) -> u32 {
        if positions.len() != normals.len() || !positions.len().is_multiple_of(3) {
            self.error("positions and normals must contain equal numbers of triples");
            return u32::MAX;
        }
        unsafe {
            ((*self.ptr).push_mesh)(
                (*self.ptr).ctx,
                positions.as_ptr(),
                positions.len() / 3,
                normals.as_ptr(),
                indices.as_ptr(),
                indices.len(),
                material,
            )
        }
    }

    pub fn spawn(&mut self, archetype: u32, rows: &[u8], row_bytes: usize) {
        if row_bytes == 0 || !rows.len().is_multiple_of(row_bytes) {
            self.error("row bytes must be a whole number of nonzero-width rows");
            return;
        }
        unsafe {
            ((*self.ptr).spawn)(
                (*self.ptr).ctx,
                archetype,
                rows.as_ptr(),
                rows.len() / row_bytes,
                row_bytes,
            )
        }
    }

    pub fn error(&mut self, message: &str) {
        unsafe { ((*self.ptr).error)((*self.ptr).ctx, message.as_ptr(), message.len()) }
    }
}

/// A convenience for the wrapper a game exports: run `body`, catch a panic, and
/// turn both failures into the error sink and a non-zero code.
pub fn guarded<F>(out: &mut Output, body: F) -> i32
where
    F: FnOnce(&mut Output) -> Result<(), String> + std::panic::UnwindSafe,
{
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(out))) {
        Ok(Ok(())) => 0,
        Ok(Err(message)) => {
            out.error(&message);
            1
        }
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "native builder panicked".to_string());
            out.error(&format!("panic: {message}"));
            2
        }
    }
}

/// A desktop application exports a policy for the owner thread under this name.
pub const FRAME_POLICY_NAME: &CStr = c"manifoldx.frame_policy.v7";

/// Optional surface and roof under one camera sample. Bit 0 marks a known
/// ground height, bit 1 a known roof. The caller supplies both vertical hints.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ContactSample {
    pub flags: u32,
    pub height: f64,
    pub roof: f64,
}

/// Live only during the policy invocation, with its input's contact context.
pub type FrameContactFn = unsafe extern "C" fn(usize, f64, f64, f64, f64, *mut ContactSample);

/// Inputs sampled at one frame boundary. Bit positions match the application's
/// registered list of keys. Pointer values are in physical pixels.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FrameInput {
    pub tick: u64,
    pub dt: f64,
    pub size: [u32; 2],
    pub dpi: f64,
    pub held: u64,
    pub pressed: u64,
    pub pointer: [f64; 2],
    pub pointer_delta: [f64; 2],
    pub wheel: [f64; 2],
    pub gui_click_present: u32,
    pub gui_click: u64,
    pub relocation_complete: u64,
    pub vehicle_present: u32,
    pub vehicle_position: [f64; 3],
    pub vehicle_rotation: [f64; 4],
    pub vehicle_velocity: [f64; 3],
    pub vehicle_ground_height: f64,
    pub scene_origin: [f64; 2],
    pub contact_context: usize,
    pub contact_query: Option<FrameContactFn>,
    /// Highest application action acknowledged by the external consumer.
    pub action_ack: u64,
}

/// Commands for this frame. Flags are 0 or 1. Camera coordinates are relative
/// to the current scene origin. Invalid commands fail the desktop session.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FrameOutput {
    pub drive: u32,
    /// Steer, throttle, brake, handbrake, using the native solver's ranges.
    pub controls: [f64; 4],
    pub set_camera: u32,
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub fov: f32,
    pub near: f32,
    pub far: f32,
    pub vertical_scale: f32,
    pub set_gui_page: u32,
    pub gui_page: u32,
    /// A positive, increasing request ID. Hold the request until acknowledged.
    pub relocate: u64,
    /// World X, world Z, height hint (NaN selects the top surface), and yaw.
    pub relocation: [f64; 4],
    pub set_terrain_focus: u32,
    /// World X, world Z, height, vertical FOV in degrees, and far plane.
    pub terrain_focus: [f64; 5],
    /// A positive, increasing serial. Repeat until `action_ack` reaches it.
    pub action_id: u64,
    /// An application-defined action and finite numeric arguments.
    pub action_kind: u32,
    pub action_data: [f64; 4],
    /// Optional application-defined view tag and finite view values for producers.
    pub view_tag: u32,
    pub view_data: [f64; 5],
}

/// Uses the opaque context of the capsule. The context and executable must
/// remain alive for the capsule's lifetime. A policy owns only its context,
/// runs without Python, and returns zero on success. Pointers to the input
/// and output expire when the call returns. Unwinding across the ABI is invalid.
pub type FramePolicyFn =
    unsafe extern "C" fn(*mut c_void, *const FrameInput, *mut FrameOutput) -> i32;

/// Private desktop extension. The v7 capsule and its layouts remain valid.
pub const FRAME_POLICY_V8_NAME: &CStr = c"manifoldx.frame_policy.v8";
pub const MAX_FRAME_QUADS: usize = 256;

/// One solid quad in physical pixels, with a top-left screen origin.
/// Positive rotation (radians) is clockwise about the center. Straight-alpha
/// sRGB channels are in [0, 1]. Later quads paint over earlier ones.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FrameQuad {
    pub center: [f32; 2],
    pub size: [f32; 2],
    pub rotation: f32,
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FrameInputV8 {
    pub base: FrameInput,
    /// Highest capture ID admitted. Repeat a pending ID until admitted.
    pub capture_ack: u64,
    /// 1 if the acquired target supports frame capture, otherwise 0.
    pub capture_supported: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FrameOutputV8 {
    pub base: FrameOutput,
    /// Zero disables capture. A fresh, increasing ID requests the frame
    /// drawn with this output. When full, the engine leaves the ID unacknowledged.
    pub capture_id: u64,
    pub quad_count: u32,
    pub quads: [FrameQuad; MAX_FRAME_QUADS],
}

impl Default for FrameOutputV8 {
    fn default() -> Self {
        Self {
            base: FrameOutput::default(),
            capture_id: 0,
            quad_count: 0,
            quads: [FrameQuad::default(); MAX_FRAME_QUADS],
        }
    }
}

pub type FramePolicyV8Fn =
    unsafe extern "C" fn(*mut c_void, *const FrameInputV8, *mut FrameOutputV8) -> i32;
