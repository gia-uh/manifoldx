use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;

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
pub struct Plan {
    pub camera: Option<Camera>,
    #[serde(default)]
    pub meshes: Vec<Mesh>,
    version: u32,
    entities: Vec<Entity>,
    pub keys: Vec<String>,
    events: Vec<Record>,
    pub systems: Vec<System>,
    pub reactions: Vec<Reaction>,
}
#[derive(Deserialize)]
struct Entity {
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
    pub event: usize,
    pub body: Vec<Statement>,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "lowercase")]
pub enum Statement {
    Let {
        id: usize,
        value: Expr,
    },
    Store {
        slot: usize,
        value: Expr,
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
    pub state: Layout,
    pub events: Vec<Layout>,
    pub keys: usize,
}
impl Plan {
    pub fn validate(&self) -> Result<(Schema, Vec<u64>)> {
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
        let mut values = vec![];
        let mut ranges = Vec::new();
        for entity in &self.entities {
            let start = values.len();
            for f in entity.components.iter().flat_map(|c| &c.fields) {
                let t = f.r#type;
                state.append(t);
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
            ranges.push(start..values.len());
        }
        for mesh in &self.meshes {
            state.check(mesh.position, Kind::Vec3)?;
            ensure!(
                ranges
                    .get(mesh.entity)
                    .is_some_and(|r| r.contains(&mesh.position)),
                "mesh position belongs to another entity"
            );
            let dimensions = match mesh.shape {
                Shape::Box => 3,
                Shape::Sphere => 1,
            };
            ensure!(
                mesh.size.len() == dimensions && mesh.size.iter().all(|v| v.is_finite() && *v > 0.),
                "invalid mesh size"
            );
            ensure!(
                mesh.color.iter().all(|v| (0.0..=1.0).contains(v)),
                "invalid mesh color"
            );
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
            ensure!(r.event < self.events.len(), "invalid reaction event");
        }
        Ok((
            Schema {
                state,
                events,
                keys: self.keys.len(),
            },
            values,
        ))
    }
}
