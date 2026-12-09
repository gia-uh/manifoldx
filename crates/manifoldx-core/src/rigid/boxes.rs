//! SAT for two oriented boxes. A face overlap is clipped to its actual supporting patch.
use super::{contact::Contact, Body};
use glam::DVec3;

struct Obb {
    center: DVec3,
    axes: [DVec3; 3],
    half: DVec3,
}
impl Obb {
    fn new(b: &Body, half: DVec3) -> Self {
        Self {
            center: b.position,
            axes: [DVec3::X, DVec3::Y, DVec3::Z].map(|v| b.orientation * v),
            half,
        }
    }
    fn radius(&self, n: DVec3) -> f64 {
        (0..3)
            .map(|i| self.half[i] * n.dot(self.axes[i]).abs())
            .sum()
    }
    fn edge(&self, along: usize, toward: DVec3) -> (DVec3, DVec3) {
        let mut center = self.center;
        for i in 0..3 {
            if i != along {
                center += self.axes[i] * self.half[i] * sign(self.axes[i].dot(toward));
            }
        }
        let offset = self.axes[along] * self.half[along];
        (center - offset, center + offset)
    }
}
fn sign(x: f64) -> f64 {
    if x >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

fn clip(poly: &[DVec3], center: DVec3, n: DVec3, radius: f64) -> Vec<DVec3> {
    let mut result = Vec::with_capacity(poly.len() + 1);
    let Some(&start) = poly.last() else {
        return result;
    };
    let mut a = start;
    let mut da = (a - center).dot(n) - radius;
    for &b in poly {
        let db = (b - center).dot(n) - radius;
        if (da > 0.) != (db > 0.) {
            result.push(a + (b - a) * (da / (da - db)));
        }
        if db <= 0. {
            result.push(b);
        }
        a = b;
        da = db;
    }
    result
}

fn face(
    reference: &Obb,
    incident: &Obb,
    k: usize,
    n: DVec3,
    margin: f64,
    reverse: bool,
    out: &mut Vec<Contact>,
) {
    let center = reference.center + n * reference.half[k];
    let i = (0..3)
        .max_by(|&a, &b| {
            incident.axes[a]
                .dot(n)
                .abs()
                .total_cmp(&incident.axes[b].dot(n).abs())
        })
        .unwrap();
    let ic = incident.center - incident.axes[i] * incident.half[i] * sign(incident.axes[i].dot(n));
    let u = incident.axes[(i + 1) % 3] * incident.half[(i + 1) % 3];
    let v = incident.axes[(i + 2) % 3] * incident.half[(i + 2) % 3];
    let mut poly = vec![ic - u - v, ic + u - v, ic + u + v, ic - u + v];
    for j in [(k + 1) % 3, (k + 2) % 3] {
        for side in [-1., 1.] {
            poly = clip(&poly, center, reference.axes[j] * side, reference.half[j]);
        }
    }
    let mut patch = Vec::new();
    for p in poly {
        let gap = (p - center).dot(n);
        if gap <= margin
            && !patch
                .iter()
                .any(|q: &Contact| q.point.distance_squared(p - n * gap * 0.5) < 1e-16)
        {
            patch.push(Contact {
                point: p - n * gap * 0.5,
                normal: if reverse { -n } else { n },
                gap,
            });
        }
    }
    // Preserve the deepest point and the area of the patch when clipping produces an octagon.
    if patch.len() > 4 {
        let deepest = (0..patch.len())
            .min_by(|&a, &b| patch[a].gap.total_cmp(&patch[b].gap))
            .unwrap();
        let protected = patch[deepest].point;
        while patch.len() > 4 {
            let area = |i: usize| {
                let p = patch[i].point;
                (p - patch[(i + patch.len() - 1) % patch.len()].point)
                    .cross(patch[(i + 1) % patch.len()].point - p)
                    .length_squared()
            };
            let removed = (0..patch.len())
                .filter(|&i| patch[i].point != protected)
                .min_by(|&a, &b| area(a).total_cmp(&area(b)))
                .unwrap_or_else(|| {
                    (0..patch.len())
                        .min_by(|&a, &b| area(a).total_cmp(&area(b)))
                        .unwrap()
                });
            patch.remove(removed);
        }
    }
    out.extend(patch);
}

fn closest_segments(a: DVec3, b: DVec3, c: DVec3, d: DVec3) -> DVec3 {
    let u = b - a;
    let v = d - c;
    let w = a - c;
    let (uu, vv, uv) = (u.length_squared(), v.length_squared(), u.dot(v));
    let det = uu * vv - uv * uv;
    let s = if det > 1e-14 * uu * vv {
        ((uv * v.dot(w) - vv * u.dot(w)) / det).clamp(0., 1.)
    } else {
        0.
    };
    let t = ((uv * s + v.dot(w)) / vv).clamp(0., 1.);
    let s = ((uv * t - u.dot(w)) / uu).clamp(0., 1.);
    (a + s * u + c + t * v) * 0.5
}

pub(super) fn contacts(
    a: &Body,
    b: &Body,
    ha: DVec3,
    hb: DVec3,
    margin: f64,
    out: &mut Vec<Contact>,
) {
    let (a, b) = (Obb::new(a, ha), Obb::new(b, hb));
    let d = b.center - a.center;
    let mut best = f64::NEG_INFINITY;
    let mut n = DVec3::X;
    let mut feature = 0;
    for i in 0..15 {
        let axis = match i {
            0..=2 => a.axes[i],
            3..=5 => b.axes[i - 3],
            _ => a.axes[(i - 6) / 3].cross(b.axes[(i - 6) % 3]),
        };
        let len = axis.length();
        if len < 1e-8 {
            continue;
        }
        let axis = axis / len;
        let delta = d.dot(axis);
        let sep = delta.abs() - a.radius(axis) - b.radius(axis);
        if sep > margin {
            return;
        }
        if sep > best + if i >= 6 { 0.001 } else { 1e-7 } {
            best = sep;
            feature = i;
            n = axis * sign(delta);
        }
    }
    match feature {
        0..=2 => face(&a, &b, feature, n, margin, false, out),
        3..=5 => face(&b, &a, feature - 3, -n, margin, true, out),
        _ => {
            let (a0, a1) = a.edge((feature - 6) / 3, n);
            let (b0, b1) = b.edge((feature - 6) % 3, -n);
            out.push(Contact {
                point: closest_segments(a0, a1, b0, b1),
                normal: n,
                gap: best,
            });
        }
    }
}
