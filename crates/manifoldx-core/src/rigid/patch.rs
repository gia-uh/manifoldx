//! Clip the supporting features in the tangent plane of a convex contact.
use super::{contact::Contact, Body, Shape};
use glam::{DVec2, DVec3};

fn feature(b: &Body, d: DVec3) -> Vec<DVec3> {
    let n = b.orientation.conjugate() * d;
    let local = match b.collider.shape {
        Shape::Box { half } => {
            let mut corners = vec![DVec3::ZERO];
            for i in 0..3 {
                let mut e = DVec3::ZERO;
                e[i] = half[i];
                if n[i].abs() < 0.003 {
                    let old = corners.len();
                    for j in 0..old {
                        let p = corners[j];
                        corners[j] = p + e;
                        corners.push(p - e);
                    }
                } else {
                    for p in &mut corners {
                        *p += n[i].signum() * e;
                    }
                }
            }
            corners
        }
        Shape::Cylinder {
            radius,
            half_height,
        } => {
            let radial = DVec3::new(n.x, 0., n.z);
            let cap = DVec3::Y * half_height * n.y.signum();
            if radial.length() < 0.003 {
                (0..24)
                    .map(|i| {
                        let t = std::f64::consts::TAU * i as f64 / 24.;
                        cap + DVec3::new(t.cos(), 0., t.sin()) * radius
                    })
                    .collect()
            } else {
                let p = radial.normalize() * radius;
                if n.y.abs() < 0.003 {
                    vec![p - DVec3::Y * half_height, p + DVec3::Y * half_height]
                } else {
                    vec![p + cap]
                }
            }
        }
        _ => Vec::new(),
    };
    local
        .into_iter()
        .map(|p| b.position + b.orientation * p)
        .collect()
}

fn contains(poly: &[DVec2], p: DVec2, eps: f64) -> bool {
    match poly {
        [a] => p.distance(*a) <= eps,
        [a, b] => {
            let ab = *b - *a;
            let t = ((p - *a).dot(ab) / ab.length_squared().max(1e-30)).clamp(0., 1.);
            p.distance(*a + ab * t) <= eps
        }
        pnts => (0..pnts.len()).all(|i| {
            let a = pnts[i];
            let b = pnts[(i + 1) % pnts.len()];
            (b - a).perp_dot(p - a) >= -eps * (b - a).length()
        }),
    }
}

pub(super) fn expand(a: &Body, b: &Body, c: Contact, out: &mut Vec<Contact>) {
    let u = c.normal.any_orthonormal_vector();
    let v = c.normal.cross(u);
    let uv = |p: DVec3| {
        let d = p - c.point;
        DVec2::new(d.dot(u), d.dot(v))
    };
    let project = |pts: Vec<DVec3>| {
        let mut pts: Vec<_> = pts.into_iter().map(uv).collect();
        let mid = pts.iter().sum::<DVec2>() / pts.len() as f64;
        pts.sort_by(|a, b| {
            (a.y - mid.y)
                .atan2(a.x - mid.x)
                .total_cmp(&(b.y - mid.y).atan2(b.x - mid.x))
        });
        pts
    };
    let p = project(feature(a, c.normal));
    let q = project(feature(b, -c.normal));
    if p.len() < 2 || q.len() < 2 {
        out.push(c);
        return;
    }
    let eps = 1e-7;
    let mut pts: Vec<_> = p
        .iter()
        .copied()
        .filter(|x| contains(&q, *x, eps))
        .collect();
    pts.extend(q.iter().copied().filter(|x| contains(&p, *x, eps)));
    for i in 0..p.len() {
        let s = p[i];
        let d = p[(i + 1) % p.len()] - s;
        for j in 0..q.len() {
            let t = q[j];
            let e = q[(j + 1) % q.len()] - t;
            let det = d.perp_dot(e);
            if det.abs() < 1e-12 {
                continue;
            }
            let delta = t - s;
            let (f, g) = (delta.perp_dot(e) / det, delta.perp_dot(d) / det);
            if (0.0..=1.0).contains(&f) && (0.0..=1.0).contains(&g) {
                pts.push(s + f * d);
            }
        }
    }
    if pts.is_empty() {
        out.push(c);
        return;
    }
    let mid = pts.iter().sum::<DVec2>() / pts.len() as f64;
    let mut chosen: Vec<DVec2> = Vec::new();
    while !pts.is_empty() && chosen.len() < 4 {
        let spread = |p: DVec2| {
            if chosen.is_empty() {
                p.distance_squared(mid)
            } else {
                chosen
                    .iter()
                    .map(|q| q.distance_squared(p))
                    .fold(f64::INFINITY, f64::min)
            }
        };
        let i = (0..pts.len())
            .max_by(|&i, &j| spread(pts[i]).total_cmp(&spread(pts[j])))
            .unwrap();
        let p = pts.swap_remove(i);
        if chosen.iter().any(|q| p.distance_squared(*q) < eps * eps) {
            break;
        }
        chosen.push(p);
    }
    out.extend(chosen.into_iter().map(|p| Contact {
        point: c.point + p.x * u + p.y * v,
        ..c
    }));
}
