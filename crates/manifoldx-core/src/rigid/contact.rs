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

fn sphere_cylinder(
    center: DVec3,
    radius: f64,
    other: &Body,
    cylinder_radius: f64,
    half_height: f64,
) -> Contact {
    let local = other.orientation.conjugate() * (center - other.position);
    let radial = DVec3::new(local.x, 0.0, local.z);
    let length = radial.length();
    let side = if length > 1e-12 {
        radial / length
    } else {
        DVec3::X
    };
    let top = if local.y >= 0.0 {
        DVec3::Y
    } else {
        DVec3::NEG_Y
    };
    let dr = length - cylinder_radius;
    let dy = local.y.abs() - half_height;
    let (outward, separation) = if dr > 0.0 && dy > 0.0 {
        let dist = dr.hypot(dy);
        ((side * dr + top * dy) / dist, dist)
    } else if dr > dy {
        (side, dr)
    } else {
        (top, dy)
    };
    let normal = other.orientation * -outward;
    let gap = separation - radius;
    Contact {
        point: center + normal * (radius + 0.5 * gap),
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
        (Shape::Box { half: ha }, Shape::Box { half: hb }) => {
            return super::boxes::contacts(a, b, ha, hb, margin, out)
        }
        (
            Shape::Sphere { radius },
            Shape::Cylinder {
                radius: r,
                half_height: h,
            },
        ) => sphere_cylinder(a.position, radius, b, r, h),
        (
            Shape::Cylinder {
                radius: r,
                half_height: h,
            },
            Shape::Sphere { radius },
        ) => sphere_cylinder(b.position, radius, a, r, h).reverse(),
        _ => return,
    };
    if point.gap <= margin {
        out.push(point);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rigid::Collider;
    use glam::DQuat;

    #[test]
    fn sphere_hits_finite_cylinder_wall_cap_and_rim() {
        let body = Body::new(
            Collider {
                shape: Shape::Cylinder {
                    radius: 1.0,
                    half_height: 0.5,
                },
                friction: 0.,
                restitution: 0.,
            },
            None,
            DVec3::new(1., 2., 3.),
            DQuat::from_rotation_z(0.7),
            DVec3::ZERO,
            DVec3::ZERO,
        )
        .unwrap();
        for (center, expected, gap) in [
            (DVec3::new(1.2, 0., 0.), DVec3::NEG_X, -0.05),
            (DVec3::new(0., 0.75, 0.), DVec3::NEG_Y, 0.),
            (DVec3::new(1.3, 0.9, 0.), DVec3::new(-0.6, -0.8, 0.), 0.25),
            (DVec3::ZERO, DVec3::NEG_Y, -0.75),
        ] {
            let c = sphere_cylinder(
                body.position + body.orientation * center,
                0.25,
                &body,
                1.,
                0.5,
            );
            assert!((c.gap - gap).abs() < 1e-10);
            assert!(c.normal.distance(body.orientation * expected) < 1e-10);
        }
    }
}
