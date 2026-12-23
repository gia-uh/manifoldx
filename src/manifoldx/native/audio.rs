//! One FIFO per live run. Rendering never touches the device or the queue.
use crate::jit::Tone;
use crossbeam_channel::Receiver;
use miniaudio::{Device, DeviceConfig, DeviceType, Format};
use std::f64::consts::TAU;

const RATE: u32 = 48000;

struct Voice {
    step: f64,
    length: u64,
    at: u64,
}

impl Voice {
    fn new(tone: Tone) -> Self {
        Self {
            step: TAU * tone.hz / RATE as f64,
            length: (tone.seconds * RATE as f64).round() as u64,
            at: 0,
        }
    }

    fn fill(&mut self, notes: &Receiver<Tone>, mut output: &mut [f32]) {
        while !output.is_empty() {
            if self.at == self.length {
                let Ok(next) = notes.try_recv() else {
                    output.fill(0.);
                    return;
                };
                *self = Self::new(next);
                continue;
            }
            let n = (self.length - self.at).min(output.len() as u64) as usize;
            for sample in &mut output[..n] {
                // Three millisecond ramps avoid clicks at both boundaries.
                let ramp = self.at.min(self.length - 1 - self.at).min(144);
                *sample = (self.step * self.at as f64).sin() as f32 * 0.18 * ramp as f32 / 144.;
                self.at += 1;
            }
            output = &mut output[n..];
        }
    }
}

fn open(
    first: Tone,
    notes: Receiver<Tone>,
    lost: crossbeam_channel::Sender<()>,
) -> Result<Device, miniaudio::Error> {
    let mut config = DeviceConfig::new(DeviceType::Playback);
    config.playback_mut().set_format(Format::F32);
    config.playback_mut().set_channels(1);
    config.set_sample_rate(RATE);
    config.set_period_size_in_milliseconds(10);
    #[cfg(target_os = "linux")]
    let context = Some(miniaudio::Context::new(
        &[miniaudio::Backend::PulseAudio, miniaudio::Backend::Alsa],
        None,
    )?);
    #[cfg(not(target_os = "linux"))]
    let context = None;
    let mut device = Device::new(context, &config)?;
    let mut voice = Voice::new(first);
    device.set_data_callback(move |_, output, _| {
        voice.fill(&notes, output.as_samples_mut::<f32>());
    });
    device.set_stop_callback(move |_| {
        let _ = lost.try_send(());
    });
    device.start()?;
    Ok(device)
}

pub fn play(notes: Receiver<Tone>, stop: Receiver<()>) {
    // Leave the sound system alone for silent scenes.
    let Ok(first) = notes.recv() else { return };
    let (lost, disconnected) = crossbeam_channel::bounded(1);
    if let Ok(device) = open(first, notes.clone(), lost) {
        crossbeam_channel::select! {
            recv(stop) -> _ => return,
            recv(disconnected) -> _ => (),
        }
        drop(device);
    }
    // No output device. Drain until the simulation restores its replay port.
    for _ in notes {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fifo_survives_partial_buffers_then_falls_silent() {
        let (tx, rx) = crossbeam_channel::unbounded();
        let mut voice = Voice::new(Tone {
            hz: 250.,
            seconds: 0.02,
        });
        tx.send(Tone {
            hz: 500.,
            seconds: 0.01,
        })
        .unwrap();
        let mut samples = [1.; 1600];
        for chunk in samples.chunks_mut(127) {
            voice.fill(&rx, chunk);
        }
        assert!((samples[240] - 0.18).abs() < 1e-5);
        assert!((samples[960 + 216] - 0.18).abs() < 1e-5);
        assert!(samples[1440..].iter().all(|&x| x == 0.));
    }
}
