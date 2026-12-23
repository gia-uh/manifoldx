//! JIT widget effects describe one frame. Only interaction state survives it.
use crate::plan::{Expr, Frame, Kind, Schema};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Debug, Deserialize, serde::Serialize)]
pub enum Role {
    Panel,
    Text,
    Button,
    Checkbox,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
enum Anchor {
    Center,
    TopLeft,
    TopRight,
}

#[derive(Deserialize)]
pub struct Widget {
    #[serde(skip)]
    id: usize,
    kind: Role,
    group: usize,
    anchor: Anchor,
    padding: u32,
    gap: u32,
    panel: Option<usize>,
    modal: bool,
    autofocus: bool,
    pub binding: Option<usize>,
    parts: Vec<String>,
}

pub struct Item {
    spec: Arc<Widget>,
    label: String,
    checked: bool,
}

impl Item {
    pub fn edit(&self, action: Option<usize>) -> Option<(usize, u64)> {
        if action != Some(self.spec.id) {
            return None;
        }
        Some((self.spec.binding?, u64::from(!self.checked)))
    }
}

impl Widget {
    pub fn new(id: usize, e: &Expr, schema: &Schema) -> Result<Self> {
        let mut spec: Self = serde_json::from_value(e.value.clone())?;
        spec.id = id;
        ensure!(spec.parts.len() == e.args.len() + 1, "wrong label arity");
        ensure!(
            (spec.kind == Role::Checkbox) == spec.binding.is_some(),
            "invalid checkbox binding"
        );
        if let Some(slot) = spec.binding {
            schema.state.check(slot, Kind::Bool)?;
        }
        Ok(spec)
    }

    pub fn item(self: &Arc<Self>, kinds: &[Kind], values: &[u64], state: &Frame) -> Item {
        let mut label = self.parts[0].clone();
        for ((kind, &value), suffix) in kinds.iter().zip(values).zip(&self.parts[1..]) {
            label.push_str(&match kind {
                Kind::Bool => if value == 0 { "False" } else { "True" }.into(),
                Kind::Int => (value as i64).to_string(),
                Kind::Float => format!("{:?}", f64::from_bits(value)),
                Kind::Vec3 => unreachable!(),
            });
            label.push_str(suffix);
        }
        Item {
            spec: self.clone(),
            label,
            checked: self.binding.is_some_and(|s| state.lanes[s] != 0),
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Draw {
    pub id: usize,
    pub kind: Role,
    pub label: String,
    /// Logical x, y, width, height from the top left.
    pub rect: [f32; 4],
    pub modal: bool,
    pub checked: bool,
    pub focused: bool,
    pub hovered: bool,
    pub pressed: bool,
    autofocus: bool,
}

#[derive(Default, Clone, Debug, PartialEq, serde::Serialize)]
pub struct Layer {
    pub resolution: [u32; 2],
    pub draws: Vec<Draw>,
}

impl Layer {
    pub fn viewport(&self, size: [u32; 2]) -> (f32, [f32; 2]) {
        let [w, h] = size.map(|n| n as f32);
        let [x, y] = self.resolution.map(|n| n as f32);
        let scale = (w / x).min(h / y);
        (scale, [(w - scale * x) * 0.5, (h - scale * y) * 0.5])
    }

    fn group(&mut self, items: &[Item]) {
        let spec = &items[0].spec;
        let [w, h] = self.resolution.map(|n| n as f32);
        let inset = if spec.panel.is_some() { 28. } else { 0. };
        let gap = spec.gap as f32;
        let padding = spec.padding as f32;
        let heights = items.iter().map(|item| {
            if item.spec.kind == Role::Text {
                30.
            } else {
                44.
            }
        });
        let height = heights.clone().sum::<f32>() + gap * (items.len() - 1) as f32 + 2. * inset;
        let width = items
            .iter()
            .map(|item| {
                let text = item.label.chars().count() as f32 * 12.;
                match item.spec.kind {
                    Role::Text => text,
                    Role::Checkbox => text + 52.,
                    _ => (text + 40.).max(112.),
                }
            })
            .fold(0., f32::max)
            + 2. * inset;
        let (x, mut y) = match spec.anchor {
            Anchor::Center => ((w - width) * 0.5, (h - height) * 0.5),
            Anchor::TopLeft => (padding, padding),
            Anchor::TopRight => (w - padding - width, padding),
        };
        if let Some(id) = spec.panel {
            self.draws.push(Draw {
                id,
                kind: Role::Panel,
                label: String::new(),
                rect: [x, y, width, height],
                modal: spec.modal,
                checked: false,
                focused: false,
                hovered: false,
                pressed: false,
                autofocus: false,
            });
            y += inset;
        }
        for (item, row) in items.iter().zip(heights) {
            self.draws.push(Draw {
                id: item.spec.id,
                kind: item.spec.kind,
                label: item.label.clone(),
                rect: [x + inset, y, width - 2. * inset, row],
                modal: spec.modal,
                checked: item.checked,
                focused: false,
                hovered: false,
                pressed: false,
                autofocus: item.spec.autofocus,
            });
            y += row + gap;
        }
    }

    pub fn modal(&self) -> Option<usize> {
        self.draws
            .iter()
            .rev()
            .find(|d| d.modal && d.kind == Role::Panel)
            .map(|d| d.id)
    }

    fn controls(&self) -> impl Iterator<Item = &Draw> {
        let start = self
            .draws
            .iter()
            .rposition(|d| d.modal && d.kind == Role::Panel)
            .unwrap_or(0);
        self.draws[start..]
            .iter()
            .filter(|d| matches!(d.kind, Role::Button | Role::Checkbox))
    }
}

#[derive(Default)]
pub struct Interaction {
    focus: Option<usize>,
    capture: Option<usize>,
    pointer: Option<[f32; 2]>,
    size: Option<[u32; 2]>,
    down: bool,
    pub action: Option<usize>,
}

pub enum Pointer {
    Resize([u32; 2]),
    Move(Option<[f32; 2]>),
    Button(bool),
}

impl Interaction {
    fn hit(&self, layer: &Layer) -> Option<usize> {
        let [px, py] = self.pointer?;
        let (scale, [dx, dy]) = layer.viewport(self.size.unwrap_or(layer.resolution));
        let (x, y) = ((px - dx) / scale, (py - dy) / scale);
        for d in layer.draws.iter().rev() {
            let [l, t, w, h] = d.rect;
            if x >= l && x < l + w && y >= t && y < t + h {
                return matches!(d.kind, Role::Button | Role::Checkbox).then_some(d.id);
            }
            if d.modal && d.kind == Role::Panel {
                break;
            }
        }
        None
    }

    pub fn pointer(&mut self, layer: &Layer, event: Pointer) {
        match event {
            Pointer::Resize(size) => self.size = Some(size),
            Pointer::Move(p) => self.pointer = p,
            Pointer::Button(down) if self.down != down => {
                self.down = down;
                let hit = self.hit(layer);
                if down {
                    self.capture = hit;
                    if hit.is_some() {
                        self.focus = hit;
                    }
                } else if self.capture.take() == hit {
                    self.action = self.action.or(hit);
                }
            }
            _ => {}
        }
    }

    pub fn reset(&mut self) {
        *self = Self {
            size: self.size,
            ..Default::default()
        };
    }

    pub fn key(&mut self, layer: &Layer, name: &str) -> bool {
        match name {
            "Tab" => {
                let mut controls = layer.controls();
                let first = controls.next().map(|d| d.id);
                if first.is_none() {
                    return false;
                }
                let mut cycle = layer.controls();
                cycle.find(|d| Some(d.id) == self.focus);
                self.focus = cycle.next().map(|d| d.id).or(first);
            }
            "Space" | "Enter" if self.focus.is_some() => self.action = self.action.or(self.focus),
            "Escape" if layer.modal().is_some() => self.action = self.action.or(layer.modal()),
            _ => return false,
        }
        true
    }

    pub fn layout(&mut self, resolution: [u32; 2], items: &[Item]) -> Layer {
        let mut layer = Layer {
            resolution,
            draws: vec![],
        };
        for group in items.chunk_by(|a, b| a.spec.group == b.spec.group) {
            layer.group(group);
        }
        layer.draws.sort_by_key(|d| d.modal);
        let present = |id| layer.controls().any(|d| Some(d.id) == id);
        if !present(self.focus) {
            self.focus = layer.controls().find(|d| d.autofocus).map(|d| d.id);
        }
        if !present(self.capture) {
            self.capture = None;
        }
        let hover = self.hit(&layer);
        for d in &mut layer.draws {
            d.focused = Some(d.id) == self.focus;
            d.hovered = Some(d.id) == hover;
            d.pressed = d.hovered && Some(d.id) == self.capture;
        }
        layer
    }
}
