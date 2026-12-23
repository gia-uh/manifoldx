use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{collections::HashMap, sync::Arc};

#[derive(Clone, Copy, PartialEq, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Bool,
    Int,
    Float,
    Vec3,
}

impl Kind {
    pub fn width(self) -> usize {
        if self == Self::Vec3 { 3 } else { 1 }
    }
    pub fn lane(self) -> Self {
        if self == Self::Vec3 {
            Self::Float
        } else {
            self
        }
    }
    pub fn bits(self, v: &Value) -> Result<u64> {
        Ok(match self {
            Self::Bool => v.as_bool().context("expected bool")? as u64,
            Self::Int => v.as_i64().context("expected i64")? as u64,
            Self::Float => v.as_f64().context("expected float")?.to_bits(),
            Self::Vec3 => bail!("expected scalar lane"),
        })
    }
}

#[derive(Clone, Deserialize)]
pub struct Camera {
    pub position: [f32; 3],
    pub target: [f32; 3],
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Shape {
    Box,
    Sphere,
}

#[derive(Clone, Deserialize)]
pub struct Mesh {
    entity: usize,
    pub position: usize,
    pub shape: Shape,
    pub size: Vec<f32>,
    pub color: [f32; 3],
}

#[derive(Deserialize)]
pub struct Interface {
    pub resolution: [u32; 2],
    pub body: Vec<Statement>,
}

#[derive(Deserialize)]
pub struct Plan {
    pub ui: Option<Interface>,
    pub camera: Option<Camera>,
    #[serde(default)]
    pub meshes: Vec<Mesh>,
    version: u32,
    entities: Vec<Entity>,
    #[serde(default)]
    type_count: usize,
    #[serde(default)]
    templates: Vec<Template>,
    pub keys: Vec<String>,
    events: Vec<Record>,
    pub systems: Vec<System>,
    pub reactions: Vec<Reaction>,
}
#[derive(Deserialize)]
struct Template {
    entity: Entity,
    mesh: Option<Mesh>,
}
#[derive(Deserialize)]
struct Entity {
    kind: Option<usize>,
    position: Option<usize>,
    velocity: Option<usize>,
    collider: Option<[f64; 3]>,
    components: Vec<Record>,
}
#[derive(Deserialize)]
struct Record {
    fields: Vec<Field>,
}
#[derive(Deserialize)]
struct Field {
    r#type: Kind,
    #[serde(default)]
    value: Value,
}

#[derive(Deserialize)]
pub struct System {
    pub frequency: f64,
    pub after: Vec<usize>,
    pub body: Vec<Statement>,
}
#[derive(Deserialize)]
pub struct Reaction {
    pub event: Option<usize>,
    pub contact: Option<[usize; 2]>,
    pub body: Vec<Statement>,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "lowercase")]
pub enum Statement {
    Widget {
        value: Expr,
    },
    Let {
        id: usize,
        value: Expr,
    },
    Store {
        slot: usize,
        value: Expr,
    },
    Spawn {
        kind: usize,
        position: Expr,
    },
    Destroy {
        kind: usize,
    },
    Bounce,
    DestroyOther,
    Tone {
        hz: Expr,
        seconds: Expr,
    },
    Emit {
        event: usize,
        args: Vec<Expr>,
    },
    If {
        test: Expr,
        then: Vec<Statement>,
        otherwise: Vec<Statement>,
    },
    Return,
}
#[derive(Deserialize)]
pub struct Expr {
    pub r#type: Kind,
    pub op: String,
    #[serde(default)]
    pub value: Value,
    pub slot: Option<usize>,
    pub id: Option<usize>,
    pub field: Option<usize>,
    pub key: Option<usize>,
    pub index: Option<usize>,
    pub arg: Option<Box<Expr>>,
    pub left: Option<Box<Expr>>,
    pub right: Option<Box<Expr>>,
    #[serde(default)]
    pub args: Vec<Expr>,
}

#[derive(Default)]
pub struct Layout {
    pub owners: Vec<usize>,
    pub fields: Vec<(usize, Kind)>,
    pub lanes: Vec<Kind>,
}
impl Layout {
    fn append(&mut self, kind: Kind) {
        self.fields.push((self.lanes.len(), kind));
        self.lanes
            .extend(std::iter::repeat_n(kind.lane(), kind.width()));
    }
    pub fn check(&self, slot: usize, t: Kind) -> Result<()> {
        ensure!(
            self.lanes.get(slot) == Some(&t.lane()),
            "invalid slot or lane type"
        );
        if t == Kind::Vec3 {
            ensure!(self.fields.contains(&(slot, t)), "expected vector base");
        }
        Ok(())
    }
}
pub struct Schema {
    pub type_count: usize,
    pub initial: Arc<Vec<Body>>,
    pub templates: HashMap<usize, Body>,
    pub state: Layout,
    pub events: Vec<Layout>,
    pub keys: usize,
}
impl Plan {
    pub fn validate(&self) -> Result<(Schema, Frame)> {
        ensure!(self.version == 1, "unsupported plan version");
        for (i, s) in self.systems.iter().enumerate() {
            ensure!(
                s.frequency > 0. && s.frequency.is_finite() && (1. / s.frequency).is_finite(),
                "invalid frequency"
            );
            // Only already registered systems may be dependencies. This also excludes cycles.
            for (j, &dep) in s.after.iter().enumerate() {
                ensure!(
                    dep < i && !s.after[..j].contains(&dep),
                    "invalid dependency"
                );
            }
        }
        let mut state = Layout::default();
        let mut frame = Frame::default();
        let live = Arc::make_mut(&mut frame.live);
        for (index, entity) in self.entities.iter().enumerate() {
            let body = entity.append(index, self.type_count, &mut state, &mut frame.lanes)?;
            live.push(body);
        }
        frame.next_id = live.len();
        for mesh in &self.meshes {
            let body = live.get_mut(mesh.entity).context("invalid mesh entity")?;
            body.attach(mesh, &state)?;
        }
        let mut templates = HashMap::new();
        for template in &self.templates {
            let mut local = Layout::default();
            let mut values = vec![];
            let mut body = template
                .entity
                .append(0, self.type_count, &mut local, &mut values)?;
            let kind = body.kind.context("missing template type")?;
            body.position.context("template needs a transform")?;
            if let Some(mesh) = &template.mesh {
                body.attach(mesh, &local)?;
            }
            body.values = Some(values);
            ensure!(templates.insert(kind, body).is_none(), "duplicate template");
        }
        if let Some(camera) = &self.camera {
            let direction = glam::Vec3::from(camera.target) - glam::Vec3::from(camera.position);
            ensure!(
                direction.try_normalize().is_some(),
                "invalid camera direction"
            );
        }
        let events = self
            .events
            .iter()
            .map(|record| {
                let mut layout = Layout::default();
                for f in &record.fields {
                    layout.append(f.r#type);
                }
                layout
            })
            .collect();
        for r in &self.reactions {
            match (r.event, r.contact) {
                (Some(e), None) => ensure!(e < self.events.len(), "invalid reaction event"),
                (None, Some(pair)) => ensure!(
                    pair.iter().all(|&k| k < self.type_count),
                    "invalid contact types"
                ),
                _ => bail!("expected one reaction selector"),
            }
        }
        Ok((
            Schema {
                type_count: self.type_count,
                initial: frame.live.clone(),
                templates,
                state,
                events,
                keys: self.keys.len(),
            },
            frame,
        ))
    }
}

impl Mesh {
    fn validate(&self) -> Result<()> {
        let dimensions = match self.shape {
            Shape::Box => 3,
            Shape::Sphere => 1,
        };
        ensure!(
            self.size.len() == dimensions && self.size.iter().all(|v| v.is_finite() && *v > 0.),
            "invalid mesh size"
        );
        ensure!(
            self.color.iter().all(|v| (0.0..=1.0).contains(v)),
            "invalid mesh color"
        );

        Ok(())
    }
}

/// Captures keep fixed slots in lanes. Spawned bodies own their relative
/// slots so removing one never invalidates another body's addresses.
#[derive(Clone, Default)]
pub struct Frame {
    pub ui: crate::ui::Layer,
    pub lanes: Vec<u64>,
    pub live: Arc<Vec<Body>>,
    pub next_id: usize,
}

#[derive(Clone)]
pub struct Body {
    pub id: usize,
    pub kind: Option<usize>,
    pub position: Option<usize>,
    pub velocity: Option<usize>,
    pub collider: Option<[f64; 3]>,
    pub mesh: Option<Mesh>,
    pub values: Option<Vec<u64>>,
}

impl Body {
    fn attach(&mut self, mesh: &Mesh, layout: &Layout) -> Result<()> {
        mesh.validate()?;
        layout.check(mesh.position, Kind::Vec3)?;
        ensure!(
            mesh.entity == self.id && layout.owners[mesh.position] == self.id,
            "mesh position belongs to another entity"
        );
        ensure!(self.mesh.is_none(), "duplicate mesh");
        if let Some(slot) = self.position {
            ensure!(mesh.position == slot, "mesh transform mismatch");
        }
        self.position = Some(mesh.position);
        self.mesh = Some(mesh.clone());
        Ok(())
    }

    pub fn location(&self, frame: &Frame) -> Option<[f64; 3]> {
        let start = self.position?;
        let lanes = self.values.as_ref().unwrap_or(&frame.lanes);
        Some(std::array::from_fn(|i| f64::from_bits(lanes[start + i])))
    }
}

impl Entity {
    fn append(
        &self,
        id: usize,
        types: usize,
        layout: &mut Layout,
        values: &mut Vec<u64>,
    ) -> Result<Body> {
        ensure!(self.kind.is_none_or(|k| k < types), "invalid entity type");
        let start = values.len();
        for f in self.components.iter().flat_map(|c| &c.fields) {
            let t = f.r#type;
            layout.append(t);
            if t == Kind::Vec3 {
                let lanes = f.value.as_array().context("expected vector")?;
                ensure!(lanes.len() == 3, "invalid vector width");
                for v in lanes {
                    values.push(Kind::Float.bits(v)?);
                }
            } else {
                values.push(t.bits(&f.value)?);
            }
        }
        layout.owners.resize(values.len(), id);
        for slot in [self.position, self.velocity].into_iter().flatten() {
            ensure!(slot >= start, "component belongs to another entity");
            layout.check(slot, Kind::Vec3)?;
        }
        if let Some(size) = self.collider {
            ensure!(
                self.position.is_some() && size.iter().all(|v| v.is_finite() && *v > 0.),
                "invalid box collider"
            );
        }
        let body = Body {
            collider: self.collider,
            id,
            kind: self.kind,
            position: self.position,
            velocity: self.velocity,
            mesh: None,
            values: None,
        };
        ensure!(
            body.velocity.is_none() || body.velocity != body.position,
            "aliased transform and velocity"
        );
        Ok(body)
    }
}
