//! Analytic support mappings and GJK/EPA witnesses for cylinder contacts.
use super::{contact::Contact, Body, Shape};
use glam::DVec3;

#[derive(Clone, Copy)]
struct Vertex {
    v: DVec3,
    a: DVec3,
    b: DVec3,
}

fn support(b: &Body, direction: DVec3) -> DVec3 {
    let n = b.orientation.conjugate() * direction;
    let p = match b.collider.shape {
        Shape::Box { half } => n.signum() * half,
        Shape::Sphere { radius } => n.normalize() * radius,
        Shape::Cylinder {
            radius,
            half_height,
        } => {
            DVec3::new(n.x, 0., n.z).normalize_or_zero() * radius
                + DVec3::Y * (n.y.signum() * half_height)
        }
    };
    b.position + b.orientation * p
}

fn vertex(a: &Body, b: &Body, d: DVec3, margin: f64) -> Vertex {
    let n = d.normalize();
    let pa = support(a, n);
    let pb = support(b, -n);
    Vertex {
        v: pa - pb + margin * n,
        a: pa,
        b: pb,
    }
}

fn edge(simplex: &mut Vec<Vertex>, a: Vertex, b: Vertex) -> DVec3 {
    simplex.clear();
    let ab = b.v - a.v;
    if ab.dot(-a.v) <= 0. {
        simplex.push(a);
        return -a.v;
    }
    simplex.extend([b, a]);
    let perp = ab.cross(-a.v).cross(ab);
    if perp.length_squared() < 1e-24 {
        ab.normalize().any_orthonormal_vector()
    } else {
        perp
    }
}

fn triangle(simplex: &mut Vec<Vertex>, a: Vertex, b: Vertex, c: Vertex) -> DVec3 {
    let (ab, ac) = (b.v - a.v, c.v - a.v);
    let n = ab.cross(ac);
    if n.cross(ac).dot(-a.v) > 0. {
        if ac.dot(-a.v) > 0. {
            return edge(simplex, a, c);
        }
        return edge(simplex, a, b);
    }
    if ab.cross(n).dot(-a.v) > 0. {
        return edge(simplex, a, b);
    }
    simplex.clear();
    if n.dot(-a.v) >= 0. {
        simplex.extend([c, b, a]);
        n
    } else {
        simplex.extend([b, c, a]);
        -n
    }
}

fn tetrahedron(simplex: &mut Vec<Vertex>) -> Option<DVec3> {
    let (a, b, c, d) = (simplex[3], simplex[2], simplex[1], simplex[0]);
    for (p, q, opposite) in [(b, c, d), (c, d, b), (d, b, c)] {
        let n = (p.v - a.v).cross(q.v - a.v);
        let outward = if n.dot(opposite.v - a.v) > 0. { -n } else { n };
        if outward.dot(-a.v) > 1e-14 {
            return Some(triangle(simplex, a, p, q));
        }
    }
    None
}

#[derive(Clone, Copy)]
struct Face {
    ids: [usize; 3],
    n: DVec3,
    dist: f64,
}

fn face(vertices: &[Vertex], mut ids: [usize; 3]) -> Option<Face> {
    let [a, b, c] = ids.map(|i| vertices[i].v);
    let mut n = (b - a).cross(c - a).try_normalize()?;
    if n.dot(a) < 0.0 {
        n = -n;
        ids.swap(1, 2);
    }
    Some(Face {
        ids,
        n,
        dist: n.dot(a),
    })
}

fn witness(f: Face, vertices: &[Vertex], margin: f64) -> Contact {
    let [a, b, c] = f.ids.map(|i| vertices[i]);
    let u = b.v - a.v;
    let v = c.v - a.v;
    let w = f.n * f.dist - a.v;
    let uv = u.dot(v);
    let det = u.length_squared() * v.length_squared() - uv * uv;
    let beta = ((w.dot(u) * v.length_squared() - w.dot(v) * uv) / det).clamp(0., 1.);
    let gamma = ((w.dot(v) * u.length_squared() - w.dot(u) * uv) / det).clamp(0., 1. - beta);
    let point = (a.a + a.b) * (1. - beta - gamma) + (b.a + b.b) * beta + (c.a + c.b) * gamma;
    Contact {
        normal: f.n,
        point: 0.5 * point,
        gap: margin - f.dist,
    }
}

fn epa(a: &Body, b: &Body, mut verts: Vec<Vertex>, margin: f64, tol: f64) -> Option<Contact> {
    let mut faces: Vec<_> = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]
        .into_iter()
        .filter_map(|ids| face(&verts, ids))
        .collect();
    for _ in 0..64 {
        let best = *faces.iter().min_by(|a, b| a.dist.total_cmp(&b.dist))?;
        let p = vertex(a, b, best.n, margin);
        if p.v.dot(best.n) - best.dist <= tol
            || verts
                .iter()
                .any(|old| old.v.distance_squared(p.v) < tol * tol)
        {
            return Some(witness(best, &verts, margin));
        }
        let mut rim = Vec::new();
        faces.retain(|f| {
            if f.n.dot(p.v - verts[f.ids[0]].v) <= 1e-12 {
                return true;
            }
            let [i, j, k] = f.ids;
            for (s, t) in [(i, j), (j, k), (k, i)] {
                if let Some(idx) = rim.iter().position(|&e| e == (t, s)) {
                    rim.swap_remove(idx);
                } else {
                    rim.push((s, t));
                }
            }
            false
        });
        let index = verts.len();
        verts.push(p);
        faces.extend(
            rim.into_iter()
                .filter_map(|(i, j)| face(&verts, [i, j, index])),
        );
    }
    // Return the closest enclosing face only if its support-plane error is bounded.
    let best = *faces.iter().min_by(|a, b| a.dist.total_cmp(&b.dist))?;
    let error = vertex(a, b, best.n, margin).v.dot(best.n) - best.dist;
    (error < tol * 32.).then(|| witness(best, &verts, margin))
}

pub(super) fn query(a: &Body, b: &Body, margin: f64) -> Option<Contact> {
    let scale = a.extent().length().min(b.extent().length()).max(0.001);
    let tol = scale * 1e-6;
    let margin = margin.max(tol * 2.);
    let delta = b.position - a.position;
    let first = vertex(a, b, delta.try_normalize().unwrap_or(DVec3::X), margin);
    let mut simplex = vec![first];
    let mut d = -first.v;
    for _ in 0..40 {
        if d.length_squared() < 1e-28 {
            d = DVec3::Y;
        }
        let p = vertex(a, b, d, margin);
        if p.v.dot(d) < 0. {
            return None;
        }
        simplex.push(p);
        d = match simplex.len() {
            2 => {
                let b = simplex[0];
                edge(&mut simplex, p, b)
            }
            3 => {
                let (b, c) = (simplex[1], simplex[0]);
                triangle(&mut simplex, p, b, c)
            }
            _ => match tetrahedron(&mut simplex) {
                Some(d) => d,
                None => return epa(a, b, simplex, margin, tol),
            },
        }
    }
    None
}
