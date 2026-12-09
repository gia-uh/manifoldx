#![allow(dead_code)]
#[path = "../../../crates/manifoldx-sdk/src/lib.rs"]
mod sdk;

use sdk::{FrameInput, FrameInputV8, FrameOutput, FrameOutputV8, FrameQuad};
use std::ffi::c_void;

fn camera(input: &FrameInput, output: &mut FrameOutput) {
    output.set_camera = 1;
    output.eye = [2.4 * (input.tick as f32 * 0.045).sin(), 2.8, 7.0];
    output.target = [0.0, 0.6, 0.0];
    output.up = [0.0, 1.0, 0.0];
    output.fov = 52.0;
    output.near = 0.1;
    output.far = 100.0;
    output.vertical_scale = 1.0;
}

#[no_mangle]
pub unsafe extern "C" fn fixture_v7(
    _: *mut c_void,
    input: *const FrameInput,
    output: *mut FrameOutput,
) -> i32 {
    camera(unsafe { &*input }, unsafe { &mut *output });
    0
}

#[no_mangle]
pub unsafe extern "C" fn fixture_v8(
    _: *mut c_void,
    input: *const FrameInputV8,
    output: *mut FrameOutputV8,
) -> i32 {
    let (input, output) = unsafe { (&*input, &mut *output) };
    camera(&input.base, &mut output.base);

    let tick = input.base.tick;
    if tick > 0 {
        let x = 170.0 + (tick % 120) as f32 * 3.0;
        output.quad_count = 4;
        output.quads[0] = FrameQuad {
            center: [x, 135.0],
            size: [124.0, 14.0],
            rotation: tick as f32 * 0.07,
            color: [0.0, 1.0, 1.0, 1.0],
        };
        output.quads[1] = FrameQuad {
            center: [94.0, 78.0],
            size: [44.0, 38.0],
            rotation: 0.0,
            color: [1.0, 0.0, 0.0, 1.0],
        };
        output.quads[2] = FrameQuad {
            center: [100.0, 75.0],
            size: [24.0, 20.0],
            rotation: 0.0,
            color: [0.12, 0.8, 0.23, 1.0],
        };
    }

    if tick > 0 {
        output.quads[3] = FrameQuad {
            center: [360.0 - (tick % 120) as f32 * 2.0, 205.0],
            size: [80.0, 9.0],
            rotation: -(tick as f32) * 0.1,
            color: [1.0, 1.0, 0.0, 1.0],
        };
    }

    // Encode the policy tick for an independent pixel-to-metadata oracle.
    for bit in 0..10 {
        let color = if tick & (1 << bit) == 0 {
            [0.0, 0.0, 1.0, 1.0]
        } else {
            [1.0, 0.0, 1.0, 1.0]
        };
        output.quads[output.quad_count as usize] = FrameQuad {
            center: [20.0 + bit as f32 * 12.0, 260.0],
            size: [10.0, 10.0],
            rotation: 0.0,
            color,
        };
        output.quad_count += 1;
    }

    if input.capture_supported == 1 && input.capture_ack < 12 {
        output.capture_id = input.capture_ack + 1;
    }
    0
}
