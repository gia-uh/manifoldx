use crate::{
    display::Scene,
    plan::{Camera, Frame, Shape},
};
use anyhow::{Context, Result, bail, ensure};
use glam::{Mat4, Vec3};
use std::{
    f32::consts::{PI, TAU},
    sync::Arc,
};
use wgpu::{
    self as gpu,
    util::{BufferInitDescriptor, DeviceExt},
};
use winit::{dpi::PhysicalSize, window::Window};

const DEPTH: gpu::TextureFormat = gpu::TextureFormat::Depth32Float;

fn projection(camera: &Camera, aspect: f32) -> Mat4 {
    let eye = Vec3::from(camera.position);
    let target = Vec3::from(camera.target);
    let direction = (target - eye).normalize();
    let up = if direction.y.abs() > 0.999 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    Mat4::perspective_rh(45_f32.to_radians(), aspect, 0.01, 10000.)
        * Mat4::look_at_rh(eye, target, up)
}

// Each shape has one immutable vertex/index range. Box faces have
// separate normals, sphere vertices use their radial unit vectors.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    point: [f32; 3],
    normal: [f32; 3],
}

fn geometry() -> (Vec<Vertex>, Vec<u32>, u32) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        for n in [axis, -axis] {
            let i = vertices.len() as u32;
            let u = Vec3::new(n.z, n.x, n.y);
            let v = n.cross(u);
            for corner in [-u - v, u - v, u + v, -u + v] {
                vertices.push(Vertex {
                    point: ((n + corner) * 0.5).into(),
                    normal: n.into(),
                });
            }
            indices.extend([i, i + 1, i + 2, i, i + 2, i + 3]);
        }
    }
    let split = indices.len() as u32;
    const ROWS: u32 = 24;
    const COLS: u32 = ROWS * 2;
    for row in 0..=ROWS {
        let (r, y) = (PI * row as f32 / ROWS as f32).sin_cos();
        let base = vertices.len() as u32;
        for col in 0..COLS {
            let (x, z) = (TAU * col as f32 / COLS as f32).sin_cos();
            let point = [r * x, y, r * z];
            vertices.push(Vertex {
                point,
                normal: point,
            });
            if row < ROWS {
                let i = base + col;
                let j = base + (col + 1) % COLS;
                if row > 0 {
                    indices.extend([i, i + COLS, j]);
                }
                if row + 1 < ROWS {
                    indices.extend([j, i + COLS, j + COLS]);
                }
            }
        }
    }
    (vertices, indices, split)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    scale: [f32; 3],
    position: [f32; 3],
    color: [f32; 3],
}

pub struct Renderer {
    pub(super) window: Arc<Window>,
    gpu: gpu::Instance,
    device: gpu::Device,
    queue: gpu::Queue,
    surface: gpu::Surface<'static>,
    config: gpu::SurfaceConfiguration,
    depth: Option<gpu::TextureView>,
    pipeline: gpu::RenderPipeline,
    camera: gpu::Buffer,
    group: gpu::BindGroup,
    vertices: gpu::Buffer,
    indices: gpu::Buffer,
    split: u32,
    count: u32,
    instances: gpu::Buffer,
    data: Vec<Instance>,
    overlay: crate::overlay::Overlay,
}

fn instance_buffer(device: &gpu::Device, len: usize) -> Result<gpu::Buffer> {
    let bytes = (len * size_of::<Instance>()) as u64;
    ensure!(
        bytes <= device.limits().max_buffer_size,
        "too many instances"
    );
    let instances = device.create_buffer(&gpu::BufferDescriptor {
        label: None,
        size: bytes,
        mapped_at_creation: false,
        usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
    });
    Ok(instances)
}

impl Renderer {
    pub async fn new(window: Arc<Window>) -> Result<Self> {
        let gpu =
            gpu::Instance::new(gpu::InstanceDescriptor::new_without_display_handle_from_env());
        let surface = gpu.create_surface(window.clone())?;
        let adapter = gpu
            .request_adapter(&gpu::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                power_preference: gpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .context("no compatible graphics adapter")?;
        if std::env::var_os("MANIFOLDX_LOG_ADAPTER").is_some() {
            eprintln!("ManifoldX adapter: {:?}", adapter.get_info());
        }
        let (device, queue) = adapter.request_device(&Default::default()).await?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .context("no compatible presentation format")?;
        config.present_mode = gpu::PresentMode::AutoVsync;
        let shader = device.create_shader_module(gpu::include_wgsl!("scene.wgsl"));
        let pipeline = device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: None, layout: None,
            vertex: gpu::VertexState {
                module: &shader, entry_point: None, compilation_options: Default::default(),
                buffers: &[
                    gpu::VertexBufferLayout {
                        array_stride: size_of::<Vertex>() as u64,
                        step_mode: gpu::VertexStepMode::Vertex,
                        attributes: &gpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3],
                    },
                    gpu::VertexBufferLayout {
                        array_stride: size_of::<Instance>() as u64,
                        step_mode: gpu::VertexStepMode::Instance,
                        attributes: &gpu::vertex_attr_array![2 => Float32x3, 3 => Float32x3, 4 => Float32x3],
                    },
                ],
            },
            fragment: Some(gpu::FragmentState {
                module: &shader, entry_point: None,
                compilation_options: gpu::PipelineCompilationOptions {
                    constants: &[("srgb_surface", config.format.is_srgb() as u8 as f64)],
                    ..Default::default()
                },
                targets: &[Some(config.format.into())],
            }),
            depth_stencil: Some(gpu::DepthStencilState {
                format: DEPTH, depth_write_enabled: Some(true),
                depth_compare: Some(gpu::CompareFunction::Less),
                stencil: Default::default(), bias: Default::default(),
            }),
            primitive: Default::default(), multisample: Default::default(),
            multiview_mask: None, cache: None,
        });
        let (points, elements, split) = geometry();
        let vertices = device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&points),
            usage: gpu::BufferUsages::VERTEX,
        });
        let indices = device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&elements),
            usage: gpu::BufferUsages::INDEX,
        });
        let camera = device.create_buffer(&gpu::BufferDescriptor {
            label: None,
            size: 64,
            mapped_at_creation: false,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
        });
        let group = device.create_bind_group(&gpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            }],
        });
        let data = Vec::new();
        let instances = instance_buffer(&device, 1)?;
        let mut renderer = Self {
            overlay: crate::overlay::Overlay::new(&device, config.format),
            window,
            gpu,
            device,
            queue,
            surface,
            config,
            depth: None,
            pipeline,
            camera,
            group,
            vertices,
            indices,
            split,
            count: elements.len() as u32,
            instances,
            data,
        };
        renderer.resize(size);
        Ok(renderer)
    }

    pub fn request_frame(&self) {
        if self.depth.is_some() {
            self.window.request_redraw();
        }
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            self.depth = None;
            return;
        }
        let max = self.device.limits().max_texture_dimension_2d;
        self.config.width = size.width.min(max);
        self.config.height = size.height.min(max);
        self.surface.configure(&self.device, &self.config);
        self.depth = Some(
            self.device
                .create_texture(&gpu::TextureDescriptor {
                    label: None,
                    size: gpu::Extent3d {
                        width: self.config.width,
                        height: self.config.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: gpu::TextureDimension::D2,
                    format: DEPTH,
                    usage: gpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default()),
        );
    }

    pub fn draw(&mut self, scene: &Scene, state: &Frame) -> Result<()> {
        let Some(depth) = self.depth.as_ref() else {
            return Ok(());
        };
        use gpu::CurrentSurfaceTexture::*;
        let (frame, reconfigure) = match self.surface.get_current_texture() {
            Success(f) => (f, false),
            Suboptimal(f) => (f, true),
            Timeout | Occluded => return Ok(()),
            Lost => {
                self.surface = self.gpu.create_surface(self.window.clone())?;
                self.resize(self.window.inner_size());
                return Ok(());
            }
            Outdated => {
                self.resize(self.window.inner_size());
                return Ok(());
            }
            Validation => bail!("invalid presentation surface"),
        };
        let aspect = self.config.width as f32 / self.config.height as f32;
        let size = [self.config.width, self.config.height];
        let mut matrix = projection(&scene.camera, aspect);
        // Keep the same world framing as the logical canvas, even in portrait.
        let [w, h] = state.ui.resolution;
        if w > 0 && h > 0 {
            let (scale, _) = state.ui.viewport(size);
            // Reserve a 5% border on each side for edge controls. Keep it
            // across modal transitions so opening a panel never moves the world.
            let fit = 0.9 * scale * h as f32 / size[1] as f32;
            matrix = Mat4::from_scale(Vec3::new(fit, fit, 1.)) * matrix;
        }
        let matrix = matrix.to_cols_array();
        self.queue
            .write_buffer(&self.camera, 0, bytemuck::cast_slice(&matrix));
        self.data.clear();
        let drawable = || {
            state
                .live
                .iter()
                .filter_map(|body| Some((body, body.mesh.as_ref()?)))
        };
        for (body, mesh) in drawable() {
            self.data.push(Instance {
                scale: match mesh.shape {
                    Shape::Box => [mesh.size[0], mesh.size[1], mesh.size[2]],
                    Shape::Sphere => [mesh.size[0]; 3],
                },
                position: body
                    .location(state)
                    .context("missing transform")?
                    .map(|v| v as f32),
                color: mesh.color,
            });
        }
        let bytes = bytemuck::cast_slice(&self.data);
        if bytes.len() as u64 > self.instances.size() {
            self.instances = instance_buffer(&self.device, self.data.len())?;
        }
        if !bytes.is_empty() {
            self.queue.write_buffer(&self.instances, 0, bytes);
        }
        let view = frame.texture.create_view(&Default::default());
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                color_attachments: &[Some(gpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Clear(gpu::Color {
                            r: 0.008,
                            g: 0.013,
                            b: 0.025,
                            a: 1.,
                        }),
                        store: gpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    stencil_ops: None,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.),
                        store: gpu::StoreOp::Discard,
                    }),
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.set_vertex_buffer(0, self.vertices.slice(..));
            pass.set_vertex_buffer(1, self.instances.slice(..));
            pass.set_index_buffer(self.indices.slice(..), gpu::IndexFormat::Uint32);
            for (i, (_, mesh)) in drawable().enumerate() {
                let range = match mesh.shape {
                    Shape::Box => 0..self.split,
                    Shape::Sphere => self.split..self.count,
                };
                pass.draw_indexed(range, 0, i as u32..i as u32 + 1);
            }
        }
        self.overlay.draw(
            &self.device,
            &self.queue,
            &mut encoder,
            &view,
            size,
            &state.ui,
        );
        self.queue.submit([encoder.finish()]);
        self.window.pre_present_notify();
        frame.present();
        if reconfigure {
            self.resize(self.window.inner_size());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertical_camera_centers_the_target_and_tracks_aspect() {
        let camera = Camera {
            position: [1., 10., 2.],
            target: [1., 0., 2.],
        };
        let center = Vec3::from(camera.target);
        let square = projection(&camera, 1.);
        let clip = square.project_point3(center);
        assert!(clip.x.abs() < 1e-6 && clip.y.abs() < 1e-6);
        assert!((0.0..1.0).contains(&clip.z));
        let offset = center + Vec3::X;
        assert_eq!(
            projection(&camera, 2.).project_point3(offset).x,
            square.project_point3(offset).x / 2.
        );
    }

    #[test]
    fn indexed_faces_have_outward_normals() {
        let (vertices, indices, split) = geometry();
        assert_eq!(split, 36);
        assert!(indices.len() > split as usize);
        for triangle in indices.chunks_exact(3) {
            let [a, b, c] =
                std::array::from_fn(|i| Vec3::from(vertices[triangle[i] as usize].point));
            let normal = Vec3::from(vertices[triangle[0] as usize].normal);
            assert!((b - a).cross(c - a).dot(normal) > 0.);
        }
    }
}
