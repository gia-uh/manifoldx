use crate::{
    plan::{Camera, Frame, Plan},
    renderer::Renderer,
    scheduler::Scheduler,
    ui::Pointer,
};
use anyhow::{Context, Result, ensure};
use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowAttributes, WindowId},
};

pub struct Scene {
    pub camera: Camera,
    keys: Vec<String>,
}

pub enum Input {
    Start,
    Key(usize, bool),
    Reset,
    Pointer(Pointer),
}

// Only the simulation owner touches scheduler clocks. A tap can begin and
// end between two deadlines, so individual transitions must reach input().
pub fn simulate(s: &mut Scheduler, rx: Receiver<Input>, latest: Arc<ArcSwap<Frame>>) -> Result<()> {
    if rx.recv().is_err() {
        return Ok(());
    }
    s.clear_input()?;
    let epoch = Instant::now();
    let mut previous = s.state.clone();
    latest.store(previous.clone());
    let mut held = vec![0; s.key_count()];

    loop {
        match rx.recv_timeout(Duration::from_micros(500)) {
            Ok(Input::Key(i, down)) => {
                held[i] = down as u64;
                s.input(held.clone());
            }
            Ok(Input::Pointer(event)) => s.pointer(event),
            Ok(Input::Reset) => {
                held.fill(0);
                s.clear_input()?;
            }
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
            _ => {}
        }
        s.advance(epoch.elapsed().as_secs_f64())?;
        if !Arc::ptr_eq(&previous, &s.state) {
            previous = s.state.clone();
            latest.store(previous.clone());
        }
    }
}

fn physical(name: &str) -> Result<KeyCode> {
    let code = match name {
        "Left" | "Right" | "Up" | "Down" => format!("Arrow{name}"),
        _ if name.len() == 1 && name.as_bytes()[0].is_ascii_alphabetic() => {
            format!("Key{}", name.to_ascii_uppercase())
        }
        _ if name.len() == 1 && name.as_bytes()[0].is_ascii_digit() => format!("Digit{name}"),
        _ => name.to_owned(),
    };
    serde_json::from_value(code.into()).with_context(|| format!("unknown physical key {name:?}"))
}

impl Scene {
    pub fn new(plan: &Plan) -> Self {
        Self {
            camera: plan.camera.clone().unwrap_or(Camera {
                position: [0., 0., 10.],
                target: [0.; 3],
            }),
            keys: plan.keys.clone(),
        }
    }

    pub fn run(
        &self,
        title: String,
        width: u32,
        height: u32,
        tx: Sender<Input>,
        reply: &Receiver<Result<()>>,
        latest: &ArcSwap<Frame>,
    ) -> Result<()> {
        ensure!(
            width > 0 && height > 0,
            "window dimensions must be positive"
        );
        let mut app = Desktop {
            attributes: Window::default_attributes()
                .with_title(title)
                .with_inner_size(PhysicalSize::new(width, height)),
            keys: self
                .keys
                .iter()
                .map(|name| physical(name))
                .collect::<Result<_>>()?,
            scene: self,
            latest,
            tx,
            reply,
            renderer: None,
            error: None,
        };
        EventLoop::new()?.run_app(&mut app)?;
        if let Some(e) = app.error {
            return Err(e);
        }
        Ok(())
    }
}

struct Desktop<'a> {
    attributes: WindowAttributes,
    keys: Vec<KeyCode>,
    scene: &'a Scene,
    latest: &'a ArcSwap<Frame>,
    tx: Sender<Input>,
    reply: &'a Receiver<Result<()>>,
    renderer: Option<Renderer>,
    error: Option<anyhow::Error>,
}

impl ApplicationHandler for Desktop<'_> {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.renderer.is_some() {
            return;
        }
        let open = || -> Result<Renderer> {
            let window = Arc::new(events.create_window(self.attributes.clone())?);
            pollster::block_on(Renderer::new(window))
        };
        match open() {
            Ok(renderer) => {
                let size = renderer.window.inner_size();
                self.renderer = Some(renderer);
                let _ = self.tx.send(Input::Start);
                let _ = self
                    .tx
                    .send(Input::Pointer(Pointer::Resize([size.width, size.height])));
            }
            Err(e) => {
                self.error = Some(e);
                events.exit();
            }
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(renderer) = &mut self.renderer else {
            return;
        };
        match event {
            WindowEvent::CloseRequested | WindowEvent::Destroyed => events.exit(),
            WindowEvent::Focused(false) => {
                let _ = self.tx.send(Input::Reset);
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } if !event.repeat => {
                for (i, code) in self.keys.iter().enumerate() {
                    if event.physical_key == PhysicalKey::Code(*code) {
                        let _ = self.tx.send(Input::Key(i, event.state.is_pressed()));
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let _ = self.tx.send(Input::Pointer(Pointer::Move(Some([
                    position.x as f32,
                    position.y as f32,
                ]))));
            }
            WindowEvent::CursorLeft { .. } => {
                let _ = self.tx.send(Input::Pointer(Pointer::Move(None)));
            }
            WindowEvent::MouseInput {
                state,
                button: winit::event::MouseButton::Left,
                ..
            } => {
                let _ = self
                    .tx
                    .send(Input::Pointer(Pointer::Button(state.is_pressed())));
            }
            WindowEvent::Resized(size) => {
                let _ = self
                    .tx
                    .send(Input::Pointer(Pointer::Resize([size.width, size.height])));
                renderer.resize(size);
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = renderer.draw(self.scene, &self.latest.load_full()) {
                    self.error = Some(e);
                    events.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        if !self.reply.is_empty() {
            events.exit();
        } else if let Some(renderer) = &self.renderer {
            renderer.request_frame();
            // Still notice simulation failure when redraws are suppressed.
            events.set_control_flow(ControlFlow::WaitUntil(
                Instant::now() + Duration::from_millis(100),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn physical_key_names() {
        assert_eq!(physical("Left").unwrap(), KeyCode::ArrowLeft);
        assert_eq!(physical("Space").unwrap(), KeyCode::Space);
        assert_eq!(physical("a").unwrap(), KeyCode::KeyA);
        assert!(physical("Unmapped").is_err());
    }
}
