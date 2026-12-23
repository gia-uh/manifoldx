//! Paint only. The scheduler owns layout, focus, bindings and hit testing.
use crate::ui::{Layer, Role};
use egui::{Color32 as Color, FontId, Painter, Rect, Stroke, StrokeKind, pos2, vec2};
use egui_wgpu::{Renderer, ScreenDescriptor};

pub struct Overlay {
    context: egui::Context,
    renderer: Renderer,
}

impl Overlay {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let context = egui::Context::default();
        let mut fonts = egui::FontDefinitions::empty();
        fonts.font_data.insert(
            "Ubuntu".into(),
            egui::FontData::from_static(epaint_default_fonts::UBUNTU_LIGHT).into(),
        );
        for names in fonts.families.values_mut() {
            names.push("Ubuntu".into());
        }
        context.set_fonts(fonts);
        Self {
            context,
            renderer: Renderer::new(device, format, Default::default()),
        }
    }

    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        size: [u32; 2],
        layer: &Layer,
    ) {
        if layer.draws.is_empty() {
            return;
        }
        let (scale, offset) = layer.viewport(size);
        let mut input = egui::RawInput::default();
        input
            .viewports
            .get_mut(&egui::ViewportId::ROOT)
            .unwrap()
            .native_pixels_per_point = Some(scale);
        let bounds = Rect::from_min_size(
            egui::Pos2::ZERO,
            vec2(size[0] as f32, size[1] as f32) / scale,
        );
        input.screen_rect = Some(bounds);
        let output = self.context.run_ui(input, |ui| {
            paint(
                ui.painter(),
                layer,
                bounds,
                egui::Vec2::from(offset) / scale,
            );
        });
        let screen = ScreenDescriptor {
            size_in_pixels: size,
            pixels_per_point: output.pixels_per_point,
        };
        let jobs = self
            .context
            .tessellate(output.shapes, screen.pixels_per_point);
        for (id, delta) in &output.textures_delta.set {
            self.renderer.update_texture(device, queue, *id, delta);
        }
        // Only ordinary meshes, no custom paint callbacks.
        self.renderer
            .update_buffers(device, queue, encoder, &jobs, &screen);
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        self.renderer
            .render(&mut pass.forget_lifetime(), &jobs, &screen);
        for id in output.textures_delta.free {
            self.renderer.free_texture(&id);
        }
    }
}

fn paint(p: &Painter, layer: &Layer, screen: Rect, offset: egui::Vec2) {
    let ink = Color::from_rgb(15, 25, 43);
    let white = Color::from_rgb(242, 247, 255);
    let accent = Color::from_rgb(103, 232, 220);
    let edge = Color::from_rgb(77, 100, 130);
    let mut dimmed = false;
    let mut heading = false;
    for draw in &layer.draws {
        let [x, y, w, h] = draw.rect;
        let rect = Rect::from_min_size(pos2(x, y) + offset, vec2(w, h));
        if draw.kind == Role::Panel {
            if draw.modal && !dimmed {
                p.rect_filled(screen, 0, Color::from_black_alpha(148));
                dimmed = true;
            }
            p.rect(rect, 18, ink, Stroke::new(1., edge), StrokeKind::Inside);
            heading = true;
            continue;
        }
        let mut color = white;
        let mut size = if heading { 29. } else { 21. };
        heading = false;
        let checkbox = draw.kind == Role::Checkbox;
        if draw.kind != Role::Text {
            let fill = if draw.pressed {
                Color::from_rgb(45, 99, 117)
            } else if draw.hovered {
                Color::from_rgb(51, 78, 109)
            } else {
                Color::from_rgb(33, 50, 76)
            };
            p.rect(
                rect,
                9,
                fill,
                Stroke::new(1., if draw.hovered { white } else { edge }),
                StrokeKind::Inside,
            );
            if draw.focused {
                p.rect_stroke(
                    rect.expand(3.),
                    11,
                    Stroke::new(2., accent),
                    StrokeKind::Inside,
                );
            }
        } else if size > 21. {
            color = accent;
        }
        let reserve = if checkbox { 34. } else { 0. };
        let available = (w - reserve).max(1.);
        let layout = |size| p.layout_no_wrap(draw.label.clone(), FontId::proportional(size), color);
        let mut text = layout(size);
        if text.size().x > available {
            size *= available / text.size().x;
            text = layout(size);
        }
        let start = rect.center().x - (text.size().x + reserve) * 0.5;
        if checkbox {
            let mark = Rect::from_center_size(pos2(start + 11., rect.center().y), vec2(22., 22.));
            p.rect(mark, 5, ink, Stroke::new(2., accent), StrokeKind::Inside);
            if draw.checked {
                let c = mark.center();
                p.line(
                    vec![c + vec2(-6., 0.), c + vec2(-1., 5.), c + vec2(7., -5.)],
                    Stroke::new(3., accent),
                );
            }
        }
        p.galley(
            pos2(start + reserve, rect.center().y - text.size().y * 0.5),
            text,
            color,
        );
    }
}
