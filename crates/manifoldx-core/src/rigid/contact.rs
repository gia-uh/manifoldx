use super::{Body, Shape};
use glam::DVec3;

/// Normal points from body A to B. The gap is negative for overlap.
#[derive(Clone, Copy, Debug)]
pub(super) struct Contact {
    pub point: DVec3,
    pub normal: DVec3,
    pub gap: f64,
}

impl Contact {
    fn reverse(self) -> Self {
        Self {
            normal: -self.normal,
            ..self
        }
    }
}

fn sphere_box(sphere: DVec3, radius: f64, other: &Body, half: DVec3) -> Contact {
    let local = other.orientation.conjugate() * (sphere - other.position);
    let clamped = local.clamp(-half, half);
    let delta = clamped - local;
    let dist = delta.length();
    let (n, gap) = if dist > 1e-12 {
        (delta / dist, dist - radius)
    } else {
        let face = half - local.abs();
        let k = if face.x <= face.y && face.x <= face.z {
            0
        } else if face.y <= face.z {
            1
        } else {
            2
        };
        let mut inward = DVec3::ZERO;
        inward[k] = if local[k] >= 0.0 { -1.0 } else { 1.0 };
        (inward, -face[k] - radius)
    };
    let normal = other.orientation * n;
    Contact {
        point: sphere + normal * (radius + 0.5 * gap),
        normal,
        gap,
    }
}

pub(super) fn contacts(a: &Body, b: &Body, margin: f64, out: &mut Vec<Contact>) {
    let point = match (a.collider.shape, b.collider.shape) {
        (Shape::Sphere { radius: ra }, Shape::Sphere { radius: rb }) => {
            let d = b.position - a.position;
            let dist = d.length();
            let normal = if dist > 1e-12 { d / dist } else { DVec3::X };
            let gap = dist - ra - rb;
            Contact {
                normal,
                gap,
                point: a.position + normal * (ra + 0.5 * gap),
            }
        }
        (Shape::Sphere { radius }, Shape::Box { half }) => sphere_box(a.position, radius, b, half),
        (Shape::Box { half }, Shape::Sphere { radius }) => {
            sphere_box(b.position, radius, a, half).reverse()
        }
        _ => return,
    };
    if point.gap <= margin {
        out.push(point);
    }
}
