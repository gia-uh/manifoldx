//! Native desktop inspection of a procedural road and terrain shell.

#[path = "road-engineering/fixture.rs"]
mod fixture;

use std::collections::BTreeMap;
use std::path::Path;
use std::process::ExitCode;

use manifoldx_core::ecs::{ElementType, World};
use manifoldx_core::road_terrain::{Face, Point};
use manifoldx_render::camera::Camera;
use manifoldx_render::desktop::{run_desktop, DesktopApplication, DesktopInfo, DesktopOptions};
use manifoldx_render::renderer::{
    srgb_to_linear, write_ppm, DirectionalLight, FrameTarget, NativeRenderer, PointLight,
    RenderError, RenderStats, RendererOptions,
};
use manifoldx_render::scene::{resolve_source, spawn_instances, InstanceSource, MeshData};
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::Window;

use fixture::{
    City, BUILDING, CONCRETE, GROUND, HIGHWAY, HILL, LINER, MARKING, MEDIAN, RAMP, ROOF, STREET,
    VIEWS,
};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 800;

fn main() -> ExitCode {
    if let Err(error) = run() {
        eprintln!("road-engineering: {error}");
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}

fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if matches!(args.as_slice(), [flag] if flag == "--help" || flag == "-h") {
        println!("road-engineering [--check | --capture DIR | --desktop-check | --remove-face | --seal-portal]");
        println!("Desktop controls: 1–5 views, WASD move, Q/E lower/raise, arrows look, Shift moves faster, Esc exits.");
        return Ok(());
    }

    let sealed = matches!(args.as_slice(), [flag] if flag == "--seal-portal");
    let city = City::new(sealed)?;
    let mut faces = city.stitched(17, 29)?;
    match args.as_slice() {
        [flag] if flag == "--remove-face" => {
            faces.remove(0);
            return city.check(&faces);
        }
        [flag] if flag == "--check" => {
            city.check(&faces)?;
            let mixed = city.mixed_lod()?;
            println!(
                "Mixed terrain LOD removes {} triangles",
                faces.len() - mixed.len()
            );
            return city.check(&mixed);
        }
        [flag] if flag == "--seal-portal" => return city.check(&faces),
        [] | [_, _] | [_] => {}
        _ => return Err("unsupported arguments; see --help".into()),
    }

    let faces = city.mixed_lod()?;
    let mut app = Inspector::new(&city, &faces).map_err(|e| e.to_string())?;
    match args.as_slice() {
        [flag, out] if flag == "--capture" => {
            city.check(&faces)?;
            app.capture(Path::new(out)).map_err(|e| e.to_string())
        }
        [] => app.desktop(None).map_err(|e| e.to_string()),
        [flag] if flag == "--desktop-check" => app.desktop(Some(3)).map_err(|e| e.to_string()),
        _ => Err("unsupported arguments; see --help".into()),
    }
}

struct Inspector {
    meshes: BTreeMap<u16, MeshData>,
    world: World,
    source: InstanceSource,
    camera: Camera,
    fast: bool,
    exit: bool,
}

impl Inspector {
    fn new(city: &City, faces: &[Face]) -> Result<Self, RenderError> {
        let mut meshes = BTreeMap::<u16, MeshData>::new();
        for face in faces {
            let points = face.vertices.map(|i| city.lattice.positions()[i]);
            let normal = normalized(cross(sub(points[1], points[0]), sub(points[2], points[0])));
            let mesh = meshes.entry(face.surface).or_insert_with(|| MeshData {
                positions: Vec::new(),
                normals: Vec::new(),
                indices: Vec::new(),
            });
            let first = mesh.positions.len() as u32;
            mesh.positions.extend(points);
            mesh.normals.extend([normal; 3]);
            mesh.indices.extend(first..first + 3);
        }

        let mut world = World::new(32).map_err(resource)?;
        world
            .register("Transform", ElementType::F32, 10)
            .map_err(resource)?;
        world
            .register("Mesh", ElementType::U32, 1)
            .map_err(resource)?;
        world
            .register("Material", ElementType::U32, 1)
            .map_err(resource)?;
        let ids: Vec<_> = meshes.keys().map(|&id| u32::from(id) + 1).collect();
        let transforms = vec![[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]; ids.len()];
        spawn_instances(&mut world, &transforms, &ids, &ids).map_err(resource)?;
        let source =
            resolve_source(&world, "Transform", "Mesh", Some("Material"), 32).map_err(resource)?;
        Ok(Self {
            meshes,
            world,
            source,
            camera: camera(0),
            fast: false,
            exit: false,
        })
    }

    fn upload(&self, renderer: &mut NativeRenderer) -> Result<(), RenderError> {
        for (&surface, mesh) in &self.meshes {
            let id = u32::from(surface) + 1;
            let color = match surface {
                GROUND => [0.48, 0.59, 0.40],
                STREET => [0.29, 0.34, 0.37],
                HIGHWAY => [0.20, 0.25, 0.31],
                RAMP => [0.37, 0.27, 0.25],
                CONCRETE => [0.78, 0.66, 0.52],
                LINER => [0.75, 0.70, 0.60],
                HILL => [0.43, 0.49, 0.29],
                BUILDING => [0.73, 0.78, 0.73],
                ROOF => [0.56, 0.66, 0.64],
                MEDIAN => [0.68, 0.59, 0.39],
                MARKING => [0.92, 0.86, 0.72],
                _ => return Err(resource(format!("unknown fixture surface {surface}"))),
            };
            renderer.upload_mesh(id, mesh, color)?;
            renderer.register_material(id, color);
        }
        let [r, g, b, _] = srgb_to_linear([0.68, 0.79, 0.86]);
        renderer.set_background([r, g, b]);
        renderer.set_direct_lights(
            Some(DirectionalLight {
                direction: [-0.48, -0.78, 0.39],
                color: [1.0, 0.94, 0.83],
                intensity: 1.8,
            }),
            None,
        );
        let lights: Vec<_> = [60.0, 72.0, 84.0, 94.0]
            .into_iter()
            .map(|x| PointLight {
                position: [x, 4.1, -60.0],
                color: [1.0, 0.79, 0.54],
                intensity: 35.0,
            })
            .collect();
        renderer.set_point_lights(&lights);
        Ok(())
    }

    fn capture(&self, out: &Path) -> Result<(), RenderError> {
        std::fs::create_dir_all(out).map_err(resource)?;
        let mut renderer = NativeRenderer::new(RendererOptions::default())?;
        println!("{}", renderer.adapter().to_json());
        self.upload(&mut renderer)?;
        for (index, (name, _, _)) in VIEWS.iter().enumerate() {
            let camera = camera(index);
            let render = |renderer: &mut NativeRenderer| {
                renderer.render(&self.world, self.source, &camera, WIDTH, HEIGHT, false)
            };
            let image = render(&mut renderer)?;
            let again = render(&mut renderer)?;
            if image.rgba != again.rgba {
                return Err(resource(format!(
                    "{name}: consecutive framebuffer readbacks differ"
                )));
            }
            let mut colors = std::collections::BTreeSet::new();
            for pixel in image.rgba.chunks_exact(4) {
                colors.insert([pixel[0], pixel[1], pixel[2]]);
            }
            // Interior views can be dominated by a few materials. Require
            // spatial variation, and let the independent rays test clearance.
            if colors.len() < 4 {
                return Err(resource(format!(
                    "{name}: only {} framebuffer colors",
                    colors.len()
                )));
            }
            write_ppm(&out.join(format!("{name}.ppm")), WIDTH, HEIGHT, &image.rgba)?;
            println!(
                "{name}: {} colors, deterministic {}x{} readbacks",
                colors.len(),
                WIDTH,
                HEIGHT
            );
        }
        Ok(())
    }

    fn desktop(&mut self, sample_limit: Option<u64>) -> Result<(), RenderError> {
        let (frames, _, _) = run_desktop(
            DesktopOptions {
                title: "Road engineering · 1 Overhead · 2 Bridge · 3 Ramp · 4 Portal · 5 Tunnel"
                    .into(),
                physical_px: PhysicalSize::new(WIDTH, HEIGHT),
                fullscreen: false,
                monitor: None,
                present_mode: wgpu::PresentMode::Fifo,
                renderer: RendererOptions::default(),
                sample_limit,
                gpu_timings: false,
                suppress_present: false,
                resize_after_three: None,
                presented: None,
            },
            self,
        )?;
        println!("{frames} desktop frames presented");
        Ok(())
    }
}

impl DesktopApplication for Inspector {
    fn start(
        &mut self,
        _window: &Window,
        renderer: &mut NativeRenderer,
        _info: &DesktopInfo,
        _adapter: &wgpu::Adapter,
    ) -> Result<bool, RenderError> {
        self.upload(renderer)?;
        Ok(true)
    }

    fn draw(
        &mut self,
        _window: &Window,
        renderer: &mut NativeRenderer,
        encoder: &mut wgpu::CommandEncoder,
        target: FrameTarget<'_>,
    ) -> Result<Option<RenderStats>, RenderError> {
        if self.exit {
            return Ok(None);
        }
        renderer
            .encode_world_to_target(encoder, target, &self.world, self.source, &self.camera)
            .map(Some)
    }

    fn event(&mut self, window: &Window, event: &WindowEvent) -> Result<(), RenderError> {
        if let WindowEvent::ModifiersChanged(modifiers) = event {
            self.fast = modifiers.state().shift_key();
        }
        let WindowEvent::KeyboardInput { event, .. } = event else {
            return Ok(());
        };
        if event.state != ElementState::Pressed {
            return Ok(());
        }
        let PhysicalKey::Code(key) = event.physical_key else {
            return Ok(());
        };
        let direction = normalized(sub(self.camera.target, self.camera.position));
        let right = normalized(cross(direction, [0.0, 1.0, 0.0]));
        let speed = if self.fast { 6.0 } else { 0.75 };
        let move_by = match key {
            KeyCode::KeyW => direction,
            KeyCode::KeyS => scale(direction, -1.0),
            KeyCode::KeyD => right,
            KeyCode::KeyA => scale(right, -1.0),
            KeyCode::KeyQ => [0.0, -1.0, 0.0],
            KeyCode::KeyE => [0.0, 1.0, 0.0],
            KeyCode::Digit1
            | KeyCode::Digit2
            | KeyCode::Digit3
            | KeyCode::Digit4
            | KeyCode::Digit5 => {
                let index = match key {
                    KeyCode::Digit1 => 0,
                    KeyCode::Digit2 => 1,
                    KeyCode::Digit3 => 2,
                    KeyCode::Digit4 => 3,
                    _ => 4,
                };
                self.camera = camera(index);
                window.request_redraw();
                return Ok(());
            }
            KeyCode::ArrowLeft | KeyCode::ArrowRight | KeyCode::ArrowUp | KeyCode::ArrowDown => {
                let yaw = direction[2].atan2(direction[0])
                    + match key {
                        KeyCode::ArrowLeft => -0.055,
                        KeyCode::ArrowRight => 0.055,
                        _ => 0.0,
                    };
                let pitch = (direction[1].asin()
                    + match key {
                        KeyCode::ArrowDown => -0.055,
                        KeyCode::ArrowUp => 0.055,
                        _ => 0.0,
                    })
                .clamp(-1.54, 1.54);
                self.camera.target = add(
                    self.camera.position,
                    [
                        yaw.cos() * pitch.cos(),
                        pitch.sin(),
                        yaw.sin() * pitch.cos(),
                    ],
                );
                window.request_redraw();
                return Ok(());
            }
            KeyCode::Escape => {
                self.exit = true;
                window.request_redraw();
                return Ok(());
            }
            _ => return Ok(()),
        };
        let offset = scale(move_by, speed);
        self.camera.position = add(self.camera.position, offset);
        self.camera.target = add(self.camera.target, offset);
        window.request_redraw();
        Ok(())
    }
}

fn camera(index: usize) -> Camera {
    let (_, position, target) = VIEWS[index];
    Camera {
        far: 650.0,
        ..Camera::new(position, target)
    }
}

fn resource(error: impl std::fmt::Display) -> RenderError {
    RenderError::Resource(error.to_string())
}

fn add(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] + b[i])
}

fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}

fn scale(a: Point, s: f32) -> Point {
    a.map(|x| x * s)
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalized(a: Point) -> Point {
    scale(a, a.into_iter().map(|v| v * v).sum::<f32>().sqrt().recip())
}
