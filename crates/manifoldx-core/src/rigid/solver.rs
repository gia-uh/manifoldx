use super::{contact, Body};
use crate::ecs::EntityId;
use glam::{DQuat, DVec3};

struct Entry {
    entity: EntityId,
    body: Body,
}

struct Bounds {
    index: usize,
    lo: DVec3,
    hi: DVec3,
}

struct Constraint {
    a: usize,
    b: usize,
    ra: DVec3,
    rb: DVec3,
    normal: DVec3,
    target: f64,
    gap: f64,
    friction: f64,
    normal_impulse: f64,
    tangent_impulse: DVec3,
}

fn denominator(a: &Body, b: &Body, ra: DVec3, rb: DVec3, n: DVec3) -> f64 {
    let a_cross = ra.cross(n);
    let b_cross = rb.cross(n);
    a.inv_mass
        + b.inv_mass
        + a_cross.dot(a.inverse_inertia(a_cross))
        + b_cross.dot(b.inverse_inertia(b_cross))
}

impl Constraint {
    fn solve(&mut self, a: &mut Body, b: &mut Body) {
        let n = self.normal;
        let relative = b.velocity_at(self.rb) - a.velocity_at(self.ra);
        let k = denominator(a, b, self.ra, self.rb, n);
        let total = (self.normal_impulse + (self.target - relative.dot(n)) / k).max(0.0);
        let delta = (total - self.normal_impulse) * n;
        a.apply_impulse(self.ra, -delta);
        b.apply_impulse(self.rb, delta);
        self.normal_impulse = total;

        let relative = b.velocity_at(self.rb) - a.velocity_at(self.ra);
        let tangent = relative - n * relative.dot(n);
        let speed = tangent.length();
        if speed > 1e-12 {
            let t = tangent / speed;
            let kt = denominator(a, b, self.ra, self.rb, t);
            let total = (self.tangent_impulse - t * (speed / kt))
                .clamp_length_max(self.friction * self.normal_impulse);
            let delta = total - self.tangent_impulse;
            a.apply_impulse(self.ra, -delta);
            b.apply_impulse(self.rb, delta);
            self.tangent_impulse = total;
        }
    }
}

pub struct PhysicsWorld {
    gravity: DVec3,
    dt: f64,
    entries: Vec<Entry>,
    bounds: Vec<Bounds>,
    constraints: Vec<Constraint>,
}

impl PhysicsWorld {
    pub fn new(gravity: DVec3, dt: f64) -> Result<Self, &'static str> {
        if !gravity.is_finite() || !dt.is_finite() || dt <= 0.0 {
            return Err("invalid gravity or physics timestep");
        }
        Ok(Self {
            gravity,
            dt,
            entries: Vec::new(),
            bounds: Vec::new(),
            constraints: Vec::new(),
        })
    }

    pub fn insert(&mut self, entity: EntityId, body: Body) -> Result<(), &'static str> {
        if self
            .entries
            .iter()
            .any(|e| e.entity.slot() == entity.slot())
        {
            return Err("slot already contains a rigid body");
        }
        self.entries.push(Entry { entity, body });
        Ok(())
    }

    pub fn remove(&mut self, entity: EntityId) -> bool {
        if let Some(i) = self.entries.iter().position(|e| e.entity == entity) {
            self.entries.remove(i);
            return true;
        }
        false
    }

    pub fn bodies(&self) -> impl Iterator<Item = (EntityId, &Body)> {
        self.entries.iter().map(|e| (e.entity, &e.body))
    }

    fn collect_constraints(&mut self) {
        let dt = self.dt;
        self.bounds.clear();
        for (index, entry) in self.entries.iter().enumerate() {
            let b = &entry.body;
            let ext = b.extent();
            let rot = (b.angular_velocity().length() * dt).min(2.) * ext.length();
            let margin = DVec3::splat(rot + 0.001);
            let end = b.position + b.velocity * dt;
            self.bounds.push(Bounds {
                index,
                lo: b.position.min(end) - ext - margin,
                hi: b.position.max(end) + ext + margin,
            });
        }
        self.bounds
            .sort_by(|a, b| a.lo.x.total_cmp(&b.lo.x).then(a.index.cmp(&b.index)));
        self.constraints.clear();
        let mut points = Vec::with_capacity(4);
        for (i, p) in self.bounds.iter().enumerate() {
            for q in &self.bounds[i + 1..] {
                if q.lo.x > p.hi.x {
                    break;
                }
                if p.hi.y < q.lo.y || q.hi.y < p.lo.y || p.hi.z < q.lo.z || q.hi.z < p.lo.z {
                    continue;
                }
                let (ia, ib) = (p.index.min(q.index), p.index.max(q.index));
                let a = &self.entries[ia].body;
                let b = &self.entries[ib].body;
                if a.inv_mass + b.inv_mass == 0.0 {
                    continue;
                }
                points.clear();
                let margin = (a.velocity - b.velocity).length() * dt + 0.001;
                contact::contacts(a, b, margin, &mut points);
                for c in &points {
                    let ra = c.point - a.position;
                    let rb = c.point - b.position;
                    let vn = (b.velocity_at(rb) - a.velocity_at(ra)).dot(c.normal);
                    if c.gap > 0.001 && c.gap + vn * dt > 0.0 {
                        continue;
                    }
                    let e = a.collider.restitution.max(b.collider.restitution);
                    let target = if vn < -1.0 && e > 0.0 {
                        -e * vn
                    } else {
                        -c.gap.max(0.0) / dt
                    };
                    self.constraints.push(Constraint {
                        a: ia,
                        b: ib,
                        ra,
                        rb,
                        normal: c.normal,
                        target,
                        gap: c.gap,
                        friction: (a.collider.friction * b.collider.friction).sqrt(),
                        normal_impulse: 0.0,
                        tangent_impulse: DVec3::ZERO,
                    });
                }
            }
        }
    }

    pub fn step(&mut self) {
        for entry in &mut self.entries {
            if entry.body.inv_mass != 0.0 {
                entry.body.velocity += self.gravity * self.dt;
            }
        }
        self.collect_constraints();
        for _ in 0..8 {
            for c in &mut self.constraints {
                let (left, right) = self.entries.split_at_mut(c.b);
                c.solve(&mut left[c.a].body, &mut right[0].body);
            }
        }
        for e in &mut self.entries {
            let b = &mut e.body;
            if b.inv_mass == 0.0 {
                continue;
            }
            b.position += b.velocity * self.dt;
            b.orientation = (DQuat::from_scaled_axis(b.angular_velocity() * self.dt)
                * b.orientation)
                .normalize();
        }
        for c in &self.constraints {
            let depth = (-c.gap - 0.0005).max(0.0);
            let (left, right) = self.entries.split_at_mut(c.b);
            let (a, b) = (&mut left[c.a].body, &mut right[0].body);
            let adjust = c.normal * (0.15 * depth.min(0.05) / (a.inv_mass + b.inv_mass));
            a.position -= a.inv_mass * adjust;
            b.position += b.inv_mass * adjust;
        }
    }
}
