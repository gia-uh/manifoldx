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

#[derive(Deserialize)]
pub struct Plan {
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
        for f in self
            .entities
            .iter()
            .flat_map(|e| &e.components)
            .flat_map(|c| &c.fields)
        {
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
