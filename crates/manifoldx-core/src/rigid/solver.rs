use super::{contact, Body, Shape};
use crate::ecs::EntityId;
use glam::{DQuat, DVec3};
use std::collections::HashMap;

/// Measurements for one complete fixed tick, including all swept-impact substeps.
#[derive(Default)]
pub struct StepProfile {
    pub broad_ns: u128,
    pub contacts_ns: u128,
    pub solve_ns: u128,
    pub candidates: usize,
    pub contacts: usize,
}

struct Entry {
    entity: EntityId,
    body: Body,
}

struct Bounds {
    index: usize,
    lo: DVec3,
    hi: DVec3,
}

struct CachedPoint {
    local_a: DVec3,
    local_b: DVec3,
    normal: DVec3,
    impulse: f64,
    tangent: DVec3,
}

struct Constraint {
    local_a: DVec3,
    local_b: DVec3,
    a: usize,
    b: usize,
    ra: DVec3,
    rb: DVec3,
    normal: DVec3,
    target: f64,
    gap: f64,
    correction: f64,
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

fn fast_sphere(b: &Body, dt: f64) -> bool {
    matches!(b.collider.shape,Shape::Sphere{radius} if b.awake_dynamic() && dt*b.velocity.length()>radius)
}
fn fixed_box(b: &Body) -> bool {
    b.inv_mass == 0.0 && matches!(b.collider.shape, Shape::Box { .. })
}

struct SleepingIsland {
    members: Vec<EntityId>,
    supports: Vec<EntityId>,
}

pub struct PhysicsWorld {
    auto_sleep: bool,
    sleeping_islands: Vec<SleepingIsland>,
    gravity: DVec3,
    pub(super) dt: f64,
    entries: Vec<Entry>,
    bounds: Vec<Bounds>,
    constraints: Vec<Constraint>,
    cache: HashMap<(EntityId, EntityId), Vec<CachedPoint>>,
}

impl PhysicsWorld {
    pub fn new(gravity: DVec3, dt: f64) -> Result<Self, &'static str> {
        if !gravity.is_finite() || !dt.is_finite() || dt <= 0.0 {
            return Err("invalid gravity or physics timestep");
        }
        Ok(Self {
            gravity,
            dt,
            auto_sleep: true,
            sleeping_islands: Vec::new(),
            entries: Vec::new(),
            bounds: Vec::new(),
            constraints: Vec::new(),
            cache: HashMap::new(),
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
            self.sleeping_islands.retain(|group| {
                if !group.members.contains(&entity) && !group.supports.contains(&entity) {
                    return true;
                }
                for entry in &mut self.entries {
                    if group.members.contains(&entry.entity) {
                        entry.body.sleeping = false;
                        entry.body.rest_time = 0.0;
                    }
                }
                false
            });
            self.entries.remove(i);
            self.cache.retain(|(a, b), _| *a != entity && *b != entity);
            return true;
        }
        false
    }

    pub fn bodies(&self) -> impl Iterator<Item = (EntityId, &Body)> {
        self.entries.iter().map(|e| (e.entity, &e.body))
    }

    fn collect_constraints<const MEASURE: bool>(
        &mut self,
        dt: f64,
        frame_dt: f64,
        profile: &mut StepProfile,
    ) {
        let start = MEASURE.then(std::time::Instant::now);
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
        let mut pairs = Vec::new();
        for (i, p) in self.bounds.iter().enumerate() {
            for q in &self.bounds[i + 1..] {
                if q.lo.x > p.hi.x {
                    break;
                }
                if p.hi.y < q.lo.y || q.hi.y < p.lo.y || p.hi.z < q.lo.z || q.hi.z < p.lo.z {
                    continue;
                }
                let (ia, ib) = (p.index.min(q.index), p.index.max(q.index));
                pairs.push((ia, ib));
            }
        }
        if let Some(t) = start {
            profile.broad_ns += t.elapsed().as_nanos();
            profile.candidates += pairs.len();
        }
        let start = MEASURE.then(std::time::Instant::now);
        self.wake_touching(&pairs, dt);
        self.constraints.clear();
        let mut points = Vec::with_capacity(4);
        for (ia, ib) in pairs {
            let a = &self.entries[ia].body;
            let b = &self.entries[ib].body;
            if a.sleeping || b.sleeping || a.inv_mass + b.inv_mass == 0.0 {
                continue;
            }
            points.clear();
            let margin = (a.velocity - b.velocity).length() * dt + 0.001;
            contact::contacts(a, b, margin, &mut points);
            let swept = (fast_sphere(a, frame_dt) && fixed_box(b))
                || (fast_sphere(b, frame_dt) && fixed_box(a));
            for c in &points {
                if swept && c.gap > 1e-7 {
                    continue;
                }
                let ra = c.point - a.position;
                let rb = c.point - b.position;
                let vn = (b.velocity_at(rb) - a.velocity_at(ra)).dot(c.normal);
                if c.gap > 0.001 && c.gap + vn * dt > 0.0 {
                    continue;
                }
                let local_a = a.orientation.conjugate() * ra;
                let local_b = b.orientation.conjugate() * rb;
                let key = (self.entries[ia].entity, self.entries[ib].entity);
                let cached = self.cache.get_mut(&key).and_then(|points| {
                    let nearby = points
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| p.normal.dot(c.normal) > 0.98)
                        .map(|(i, p)| {
                            (
                                i,
                                p.local_a.distance_squared(local_a)
                                    + p.local_b.distance_squared(local_b),
                            )
                        })
                        .filter(|(_, d)| *d < 0.0002)
                        .min_by(|a, b| a.1.total_cmp(&b.1));
                    nearby.map(|(i, _)| points.swap_remove(i))
                });
                let e = a.collider.restitution.max(b.collider.restitution);
                let target = if vn < -1.0 && e > 0.0 && cached.is_none() {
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
                    correction: 0.0,
                    friction: (a.collider.friction * b.collider.friction).sqrt(),
                    local_a,
                    local_b,
                    normal_impulse: cached.as_ref().map_or(0.0, |p| p.impulse),
                    tangent_impulse: cached.map_or(DVec3::ZERO, |p| {
                        p.tangent - c.normal * c.normal.dot(p.tangent)
                    }),
                });
            }
        }
        if let Some(t) = start {
            profile.contacts_ns += t.elapsed().as_nanos();
            profile.contacts += self.constraints.len();
        }
    }

    fn wake_touching(&mut self, pairs: &[(usize, usize)], dt: f64) {
        if !self.entries.iter().any(|e| e.body.sleeping) {
            return;
        }
        let mut neighbors = vec![Vec::new(); self.entries.len()];
        for &(i, j) in pairs {
            let a = &self.entries[i].body;
            let b = &self.entries[j].body;
            if a.inv_mass == 0.0 || b.inv_mass == 0.0 || !(a.sleeping || b.sleeping) {
                continue;
            }
            neighbors[i].push(j);
            neighbors[j].push(i);
        }
        let mut frontier: Vec<_> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(i, e)| e.body.awake_dynamic() && !neighbors[*i].is_empty())
            .map(|(i, _)| i)
            .collect();
        let mut points = Vec::with_capacity(4);
        let mut awakened = Vec::new();
        while let Some(i) = frontier.pop() {
            for &j in &neighbors[i] {
                if !self.entries[j].body.sleeping {
                    continue;
                }
                points.clear();
                contact::contacts(
                    &self.entries[i].body,
                    &self.entries[j].body,
                    1e-8,
                    &mut points,
                );
                if points.is_empty() {
                    continue;
                }
                let body = &mut self.entries[j].body;
                body.sleeping = false;
                body.rest_time = 0.0;
                body.velocity += self.gravity * dt;
                frontier.push(j);
                awakened.push(self.entries[j].entity);
            }
        }
        if !awakened.is_empty() {
            self.sleeping_islands
                .retain(|g| !awakened.iter().any(|id| g.members.contains(id)));
        }
    }

    pub fn set_auto_sleep(&mut self, enable: bool) {
        self.auto_sleep = enable;
        if !enable {
            for group in self.sleeping_islands.drain(..) {
                for e in &mut self.entries {
                    if group.members.contains(&e.entity) {
                        e.body.sleeping = false;
                        e.body.rest_time = 0.0;
                    }
                }
            }
        }
    }

    fn rest_islands(&mut self, dt: f64) {
        if !self.auto_sleep {
            return;
        }
        let count = self.entries.len();
        let mut parent: Vec<_> = (0..count).collect();
        fn root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        let mut supported = vec![false; count];
        for c in &self.constraints {
            if c.gap > 0.001 {
                continue;
            }
            supported[c.a] = true;
            supported[c.b] = true;
            if self.entries[c.a].body.inv_mass != 0.0 && self.entries[c.b].body.inv_mass != 0.0 {
                let x = root(&mut parent, c.a);
                let y = root(&mut parent, c.b);
                parent[y] = x;
            }
        }
        let mut ready = vec![true; count];
        for (i, e) in self.entries.iter_mut().enumerate() {
            let b = &mut e.body;
            if !b.awake_dynamic() {
                continue;
            }
            let motion = b.velocity.length() + b.angular_velocity().length() * b.extent().length();
            if motion < 0.035 && (supported[i] || self.gravity == DVec3::ZERO) {
                b.rest_time += dt;
            } else {
                b.rest_time = 0.;
            }
            ready[root(&mut parent, i)] &= b.rest_time >= 0.5;
        }
        let mut groups = HashMap::<usize, SleepingIsland>::new();
        for (i, e) in self.entries.iter_mut().enumerate() {
            let group = root(&mut parent, i);
            if e.body.awake_dynamic() && ready[group] {
                e.body.sleeping = true;
                e.body.momentum = DVec3::ZERO;
                e.body.velocity = DVec3::ZERO;
                groups
                    .entry(group)
                    .or_insert_with(|| SleepingIsland {
                        members: vec![],
                        supports: vec![],
                    })
                    .members
                    .push(e.entity);
            }
        }
        for c in &self.constraints {
            for (fixed, body) in [(c.a, c.b), (c.b, c.a)] {
                if self.entries[fixed].body.inv_mass != 0.0 {
                    continue;
                }
                if let Some(group) = groups.get_mut(&root(&mut parent, body)) {
                    let id = self.entries[fixed].entity;
                    if !group.supports.contains(&id) {
                        group.supports.push(id);
                    }
                }
            }
        }
        self.sleeping_islands.extend(groups.into_values());
    }

    fn first_impact(&self, dt: f64) -> Option<f64> {
        let mut earliest = None;
        for sphere in self
            .entries
            .iter()
            .map(|e| &e.body)
            .filter(|b| fast_sphere(b, dt))
        {
            let Shape::Sphere { radius } = sphere.collider.shape else {
                unreachable!()
            };
            for other in self
                .entries
                .iter()
                .map(|e| &e.body)
                .filter(|b| fixed_box(b))
            {
                let Shape::Box { half } = other.collider.shape else {
                    unreachable!()
                };
                let limit = earliest.unwrap_or(dt);
                if let Some(t) = contact::sphere_box_toi(
                    sphere.position,
                    sphere.velocity + self.gravity * dt,
                    radius,
                    other,
                    half,
                    limit,
                ) {
                    earliest = Some(t);
                }
            }
        }
        earliest
    }

    pub fn step(&mut self) {
        self.advance::<false>(&mut StepProfile::default());
    }
    pub fn step_profiled(&mut self) -> StepProfile {
        let mut profile = StepProfile::default();
        self.advance::<true>(&mut profile);
        profile
    }
    fn advance<const MEASURE: bool>(&mut self, profile: &mut StepProfile) {
        let mut remaining = self.dt;
        for _ in 0..8 {
            let Some(toi) = self.first_impact(remaining) else {
                break;
            };
            self.substep::<MEASURE>(toi, profile);
            remaining -= toi;
            if remaining <= self.dt * 1e-9 {
                return;
            }
        }
        self.substep::<MEASURE>(remaining, profile);
    }

    fn substep<const MEASURE: bool>(&mut self, dt: f64, profile: &mut StepProfile) {
        if !self.entries.iter().any(|e| e.body.awake_dynamic()) {
            return;
        }
        for entry in &mut self.entries {
            if entry.body.awake_dynamic() {
                entry.body.velocity += self.gravity * dt;
            }
        }
        self.collect_constraints::<MEASURE>(dt, self.dt, profile);
        let solve_start = MEASURE.then(std::time::Instant::now);
        self.constraints.sort_by_key(|c| (c.a, c.b));
        self.cache.clear();
        let mut correction = vec![(DVec3::ZERO, DVec3::ZERO); self.entries.len()];
        for c in &self.constraints {
            let (left, right) = self.entries.split_at_mut(c.b);
            let j = c.normal * c.normal_impulse + c.tangent_impulse;
            left[c.a].body.apply_impulse(c.ra, -j);
            right[0].body.apply_impulse(c.rb, j);
        }
        for _ in 0..8 {
            for c in &mut self.constraints {
                let (left, right) = self.entries.split_at_mut(c.b);
                let (a, b) = (&mut left[c.a].body, &mut right[0].body);
                c.solve(a, b);
                let n = c.normal;
                let target = ((-c.gap - 0.0005).max(0.0) * 0.20 / dt).min(1.0);
                if target > 0.0 || c.correction > 0.0 {
                    let (va, wa) = correction[c.a];
                    let (vb, wb) = correction[c.b];
                    let relative = (vb + wb.cross(c.rb) - va - wa.cross(c.ra)).dot(n);
                    let k = denominator(a, b, c.ra, c.rb, n);
                    let total = (c.correction + (target - relative) / k).max(0.0);
                    let j = (total - c.correction) * n;
                    c.correction = total;
                    correction[c.a].0 -= j * a.inv_mass;
                    correction[c.a].1 -= a.inverse_inertia(c.ra.cross(j));
                    correction[c.b].0 += j * b.inv_mass;
                    correction[c.b].1 += b.inverse_inertia(c.rb.cross(j));
                }
            }
        }
        if let Some(t) = solve_start {
            profile.solve_ns += t.elapsed().as_nanos();
        }
        for (e, (linear, angular)) in self.entries.iter_mut().zip(correction) {
            let b = &mut e.body;
            if !b.awake_dynamic() {
                continue;
            }
            b.position += (b.velocity + linear) * dt;
            b.orientation = (DQuat::from_scaled_axis((b.angular_velocity() + angular) * dt)
                * b.orientation)
                .normalize();
        }
        for c in &self.constraints {
            let key = (self.entries[c.a].entity, self.entries[c.b].entity);
            self.cache.entry(key).or_default().push(CachedPoint {
                local_a: c.local_a,
                local_b: c.local_b,
                normal: c.normal,
                impulse: c.normal_impulse,
                tangent: c.tangent_impulse,
            });
        }
        self.rest_islands(dt);
    }
}
