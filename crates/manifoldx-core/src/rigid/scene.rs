//! Bridge between the scene's component columns and the fixed-step simulation.
use super::{Body, Collider, PhysicsWorld, Shape};
use crate::ecs::{ColumnData, EntityId, World};
use glam::{DQuat, DVec3};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, PartialEq)]
struct Pose {
    p: DVec3,
    q: DQuat,
}

struct Tracked {
    previous: Pose,
    current: Pose,
    published: [f32; 7],
    scale: [f32; 3],
    body: [f32; 8],
    collider: [f32; 6],
}

pub struct RigidScene {
    columns: [usize; 3],
    simulation: PhysicsWorld,
    records: HashMap<EntityId, Tracked>,
    versions: Option<[u64; 3]>,
    debt: f64,
}

fn pose_row(pose: Pose) -> [f32; 7] {
    let [x, y, z] = pose.p.as_vec3().to_array();
    let [qx, qy, qz, qw] = pose.q.as_quat().to_array();
    [x, y, z, qx, qy, qz, qw]
}

fn vector(row: &[f32]) -> DVec3 {
    DVec3::new(row[0] as f64, row[1] as f64, row[2] as f64)
}

impl RigidScene {
    pub fn new(columns: [usize; 3], gravity: [f64; 3], dt: f64) -> Result<Self, &'static str> {
        Ok(Self {
            columns,
            simulation: PhysicsWorld::new(DVec3::from_array(gravity), dt)?,
            records: HashMap::new(),
            versions: None,
            debt: 0.0,
        })
    }

    fn versions(&self, world: &World) -> Result<[u64; 3], String> {
        let [t, b, c] = self.columns;
        Ok([
            world.column_version(t)?,
            world.column_version(b)?,
            world.column_version(c)?,
        ])
    }

    fn refresh(&mut self, world: &World) -> Result<(), String> {
        let versions = self.versions(world)?;
        if self.versions == Some(versions) {
            return Ok(());
        }
        let ids = world
            .select_members(&self.columns)
            .map_err(|e| e.to_string())?;
        let live: HashSet<_> = ids.iter().copied().collect();
        self.records.retain(|id, _| {
            if live.contains(id) {
                true
            } else {
                self.simulation.remove(*id);
                false
            }
        });
        let read = |col, width| -> Result<Vec<f32>, String> {
            let values = world
                .read_component(col, Some(&ids))
                .map_err(|e| e.to_string())?;
            match values.data {
                ColumnData::F32(data) if values.schema.width == width => Ok(data),
                _ => Err("invalid rigid scene component layout".into()),
            }
        };
        let transforms = read(self.columns[0], 10)?;
        let bodies = read(self.columns[1], 8)?;
        let colliders = read(self.columns[2], 6)?;
        for (i, &id) in ids.iter().enumerate() {
            let row = &transforms[i * 10..i * 10 + 10];
            let public: [f32; 7] = row[..7].try_into().unwrap();
            let scale = row[7..10].try_into().unwrap();
            let spec: [f32; 8] = bodies[i * 8..i * 8 + 8].try_into().unwrap();
            let shape: [f32; 6] = colliders[i * 6..i * 6 + 6].try_into().unwrap();
            if let Some(record) = self.records.get_mut(&id) {
                record.scale = scale;
                if record.published == public && record.body == spec && record.collider == shape {
                    continue;
                }
            }
            let dims = vector(&shape[1..4]);
            let collider = Collider {
                shape: match shape[0] {
                    0.0 => Shape::Box { half: dims * 0.5 },
                    1.0 => Shape::Sphere { radius: dims.x },
                    2.0 => Shape::Cylinder {
                        radius: dims.x,
                        half_height: dims.y * 0.5,
                    },
                    _ => return Err("unknown rigid collider shape".into()),
                },
                friction: shape[4] as f64,
                restitution: shape[5] as f64,
            };
            let pose = Pose {
                p: vector(row),
                q: DQuat::from_xyzw(row[3] as f64, row[4] as f64, row[5] as f64, row[6] as f64),
            };
            let mass = (spec[0] != 0.).then_some(spec[0] as f64);
            let mut body = Body::new(
                collider,
                mass,
                pose.p,
                pose.q,
                vector(&spec[1..4]),
                vector(&spec[4..7]),
            )?;
            if self.records.contains_key(&id) {
                self.simulation.remove(id);
            } else if spec[7] != 0.0 {
                body = body.asleep();
            }
            self.simulation.insert(id, body)?;
            self.records.insert(
                id,
                Tracked {
                    previous: pose,
                    current: pose,
                    published: public,
                    scale,
                    body: spec,
                    collider: shape,
                },
            );
        }
        self.versions = Some(versions);
        Ok(())
    }

    pub fn dispatch(&mut self, world: &mut World, elapsed: f64) -> Result<usize, String> {
        self.refresh(world)?;
        self.debt += elapsed;
        let dt = self.simulation.dt;
        for _ in 0..8 {
            if self.debt + dt * 1e-10 < dt {
                break;
            }
            self.simulation.step();
            self.debt -= dt;
            if self.debt.abs() <= dt * 1e-10 {
                self.debt = 0.0;
            }
            for (id, b) in self.simulation.bodies() {
                let r = self.records.get_mut(&id).unwrap();
                r.previous = r.current;
                r.current = Pose {
                    p: b.position,
                    q: b.orientation,
                };
            }
        }
        let alpha = (self.debt / dt).min(1.0);
        let mut ids = Vec::new();
        let mut rows = Vec::new();
        for (id, _) in self.simulation.bodies() {
            let r = self.records.get_mut(&id).unwrap();
            let view = if r.previous == r.current {
                r.current
            } else {
                Pose {
                    p: r.previous.p.lerp(r.current.p, alpha),
                    q: r.previous.q.slerp(r.current.q, alpha),
                }
            };
            let row = pose_row(view);
            if r.published != row {
                ids.push(id);
                rows.extend_from_slice(&row);
                rows.extend_from_slice(&r.scale);
                r.published = row;
            }
        }
        if !ids.is_empty() {
            world
                .update_rows(self.columns[0], &ids, ColumnData::F32(rows))
                .map_err(|e| e.to_string())?;
            self.versions = Some(self.versions(world)?);
        }
        Ok(ids.len())
    }
}
