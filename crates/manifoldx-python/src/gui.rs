use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use manifoldx_render::gui::{Box2, Gui, Node, Pointer};
use manifoldx_render::gui_paint::{Frame, Painter, Style, Text, Widget};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Layout = (
    [i8; 2],
    [f32; 2],
    bool,
    Box2,
    f32,
    [Option<f32>; 2],
    Option<f32>,
);
type Appearance = (Box2, Box2, Box2, f32, f32);
type Label = (String, String, f32);
type Image = (u32, [f32; 2], bool, Box2);
type Content = (u8, Option<Label>, f32, [f32; 2], Option<Image>);
pub(crate) type Declaration = (u64, Option<usize>, Layout, Appearance, Content);
pub(crate) type Hit = Option<(u64, Box2)>;

struct Page {
    rows: Vec<Declaration>,
    design_height: Option<f32>,
    scale: f32,
}

impl Page {
    fn new(
        rows: Vec<Declaration>,
        design_height: Option<f32>,
        scale: f32,
    ) -> Result<Self, &'static str> {
        if rows.len() > 4096
            || !(scale.is_finite() && scale > 0.0)
            || design_height.is_some_and(|height| !height.is_finite() || height <= 0.0)
        {
            return Err("invalid GUI page");
        }
        Ok(Self {
            rows,
            design_height,
            scale,
        })
    }
}

/// One latest prepared GUI update. The renderer never waits on the producer.
#[pyclass(name = "_DesktopGuiFeed", module = "manifoldx._core_native", frozen)]
pub(crate) struct DesktopGuiFeed {
    pub(crate) latest: Arc<GuiMailbox>,
}

#[derive(Default)]
pub(crate) struct GuiMailbox {
    ready: AtomicBool,
    slot: Mutex<Option<(u32, Page)>>,
}

impl GuiMailbox {
    pub(crate) fn complete(&self) {
        self.ready.store(false, Ordering::Release);
    }
}

#[pymethods]
impl DesktopGuiFeed {
    #[new]
    fn new() -> Self {
        Self {
            latest: Arc::new(GuiMailbox::default()),
        }
    }

    fn publish(
        &self,
        py: Python<'_>,
        id: u32,
        rows: Vec<Declaration>,
        design_height: Option<f32>,
        scale: f32,
    ) -> PyResult<bool> {
        let page = Page::new(rows, design_height, scale).map_err(PyValueError::new_err)?;
        py.detach(|| {
            if self.latest.ready.swap(true, Ordering::AcqRel) {
                return Ok(false);
            }
            let Ok(mut slot) = self.latest.slot.lock() else {
                self.latest.complete();
                return Err("GUI feed lock poisoned");
            };
            *slot = Some((id, page));
            Ok(true)
        })
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }
}

#[derive(Default)]
pub(crate) struct GuiState {
    layout: Gui,
    painter: Painter,
    pub(crate) frame: Arc<Frame>,
    pub(crate) before_post: bool,
    pages: HashMap<u32, Page>,
    selected: Option<(u32, [u32; 2], f64)>,
    dirty: bool,
    scale: f32,
    down: Option<u64>,
}

impl GuiState {
    pub(crate) fn font(&mut self, key: String, data: &[u8]) -> PyResult<()> {
        self.painter.font(key, data).map_err(PyValueError::new_err)
    }

    pub(crate) fn update(
        &mut self,
        rows: &[Declaration],
        viewport: [f32; 2],
        scale: f32,
        exact: bool,
    ) -> Result<(), &'static str> {
        if !scale.is_finite() || scale <= 0.0 || rows.len() > 4096 {
            return Err("invalid GUI scale or widget count");
        }
        let mut nodes = Vec::with_capacity(rows.len());
        let mut widgets = Vec::with_capacity(rows.len());
        for (id, parent, layout, appearance, content) in rows.iter().cloned() {
            let (anchor, offset, horizontal, padding, gap, size, flex) = layout;
            let (bg, fg, border_color, border, radius) = appearance;
            let (kind, label, value, stick, image) = content;
            let invalid = || "invalid native GUI widget";
            let label = label.map(|(value, font, size)| Text { value, font, size });
            let widget = match kind {
                0 | 7 => Widget::Panel,
                1 => Widget::Text(label.ok_or_else(invalid)?, value),
                2 => Widget::Button(label.ok_or_else(invalid)?),
                3 => Widget::Slider(value),
                4 => Widget::Toggle(label.ok_or_else(invalid)?, value != 0.0),
                5 => Widget::Joystick(stick),
                6 => {
                    let (texture, size, flex, uv) = image.ok_or_else(invalid)?;
                    Widget::Image(texture, size, flex, uv)
                }
                _ => return Err(invalid()),
            };
            if let Widget::Text(text, _) | Widget::Button(text) | Widget::Toggle(text, _) = &widget
            {
                if !self.painter.has_font(&text.font) || !(1.0..=512.0).contains(&text.size) {
                    return Err("invalid native GUI font or size");
                }
            }
            nodes.push(Node {
                id,
                parent,
                anchor,
                offset,
                horizontal,
                padding,
                gap,
                size,
                flex,
                intrinsic: self.painter.intrinsic(&widget),
                interactive: matches!(kind, 2..=5 | 7),
                captures: matches!(kind, 3 | 5),
            });
            widgets.push((
                widget,
                Style {
                    bg,
                    fg,
                    border_color,
                    border,
                    radius,
                },
            ));
        }
        self.layout.set_tree(nodes, viewport.map(|v| v / scale))?;
        self.scale = scale;
        self.frame = Arc::new(
            self.painter
                .paint(&widgets, self.layout.placements(), scale, exact),
        );
        Ok(())
    }

    pub(crate) fn declare_page(
        &mut self,
        id: u32,
        rows: Vec<Declaration>,
        design_height: Option<f32>,
        scale: f32,
    ) -> Result<(), &'static str> {
        let page = Page::new(rows, design_height, scale)?;
        if self.pages.contains_key(&id) {
            return Err("duplicate GUI page");
        }
        self.pages.insert(id, page);
        Ok(())
    }

    pub(crate) fn accept_page_update(
        &mut self,
        mailbox: &GuiMailbox,
    ) -> Result<bool, &'static str> {
        let Some((id, page)) = mailbox
            .slot
            .try_lock()
            .ok()
            .and_then(|mut slot| slot.take())
        else {
            return Ok(false);
        };
        let current = self
            .pages
            .get_mut(&id)
            .ok_or("GUI feed updated an undeclared page")?;
        *current = page;
        self.dirty = true;
        Ok(true)
    }

    pub(crate) fn use_legacy_tree(&mut self) {
        self.selected = None;
    }

    pub(crate) fn show_page(
        &mut self,
        requested: Option<u32>,
        size: [u32; 2],
        dpi: f64,
    ) -> Result<(), &'static str> {
        let Some(id) = requested.or(self.selected.map(|(id, _, _)| id)) else {
            return Ok(());
        };
        let selection = (id, size, dpi);
        if self.selected == Some(selection) && !self.dirty {
            return Ok(());
        }
        let page = self.pages.remove(&id).ok_or("unknown native GUI page")?;
        let viewport = size.map(|value| value as f32);
        let scale = page
            .design_height
            .map_or(page.scale * dpi as f32, |height| viewport[1] / height);
        let result = self.update(&page.rows, viewport, scale, false);
        self.pages.insert(id, page);
        result?;
        if self.selected.is_none_or(|(previous, _, _)| previous != id) {
            self.reset();
        }
        self.selected = Some(selection);
        self.dirty = false;
        Ok(())
    }

    pub(crate) fn route_native(&mut self, phase: Pointer, point: [f64; 2]) -> (bool, Option<u64>) {
        if self.selected.is_none() {
            return (false, None);
        }
        let point = point.map(|point| point as f32 / self.scale);
        let route = self.layout.route(0, phase, point);
        let target = route.target.map(|(id, _)| id);
        let click = match phase {
            Pointer::Down => {
                self.down = target;
                None
            }
            Pointer::Up => target.filter(|id| self.down.take() == Some(*id)),
            _ => None,
        };
        if phase == Pointer::Up {
            self.down = None;
        }
        (route.consumed, click)
    }

    pub(crate) fn pointer(
        &mut self,
        id: u64,
        phase: &str,
        point: [f32; 2],
    ) -> PyResult<(bool, Hit)> {
        let phase = match phase {
            "down" => Pointer::Down,
            "move" => Pointer::Move,
            "up" => Pointer::Up,
            "wheel" => Pointer::Wheel,
            _ => return Err(PyValueError::new_err("unknown GUI pointer phase")),
        };
        let route = self.layout.route(id, phase, point);
        Ok((route.consumed, route.target))
    }

    pub(crate) fn fixture_omit_capture(&mut self, enabled: bool) {
        self.layout.fixture_omit_capture(enabled);
    }

    pub(crate) fn focus(&self) -> Option<u64> {
        self.layout.focus()
    }

    pub(crate) fn reset(&mut self) {
        self.layout.reset_input();
        self.down = None;
    }

    pub(crate) fn boxes(&self) -> Vec<(Box2, Box2)> {
        self.layout
            .placements()
            .iter()
            .map(|place| (place.rect, place.clip))
            .collect()
    }
}
