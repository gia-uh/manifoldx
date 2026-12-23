//! Discrete contacts for axis-aligned boxes. Both endpoints come from
//! committed frames. New bodies have no movement history on their first batch.
use crate::plan::{Body, Frame};

pub struct Hit {
    pub first: usize,
    pub other: usize,
    pub normal: [f64; 3],
    pub face: f64,
}

impl Hit {
    pub fn payload(&self) -> [u64; 6] {
        let [x, y, z] = self.normal.map(f64::to_bits);
        [
            x,
            y,
            z,
            self.face.to_bits(),
            self.first as u64,
            self.other as u64,
        ]
    }
}

impl Frame {
    pub fn find(&self, id: usize) -> Option<&Body> {
        self.live
            .binary_search_by_key(&id, |b| b.id)
            .ok()
            .map(|i| &self.live[i])
    }
}

/// The last slab entered determines the face. Keep X, Y, Z order on ties.
/// Requiring overlap at the endpoint also excludes teleports past a box.
pub fn entry(before: &Frame, after: &Frame, a: &Body, b: &Body) -> Option<Hit> {
    let (sa, sb) = (a.collider?, b.collider?);
    let pa = after.find(a.id)?.location(after)?;
    let pb = after.find(b.id)?.location(after)?;
    let qa = a.location(before)?;
    let qb = b.location(before)?;
    let mut latest = -1.;
    let mut hit = None;
    const EPS: f64 = 1e-10;
    for i in 0..3 {
        let radius = (sa[i] + sb[i]) * 0.5;
        let old = qa[i] - qb[i];
        let new = pa[i] - pb[i];
        if new.abs() > radius + EPS {
            return None;
        }
        if old.abs() <= radius + EPS {
            continue;
        }
        let time = (old.abs() - radius) / (old - new).abs();
        if time > latest + EPS {
            latest = time;
            let mut normal = [0.; 3];
            normal[i] = old.signum();
            hit = Some(Hit {
                first: a.id,
                other: b.id,
                normal,
                face: pb[i] + radius * normal[i],
            });
        }
    }
    hit
}
