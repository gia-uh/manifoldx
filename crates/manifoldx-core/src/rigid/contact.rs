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

/// Conservative advancement against a rounded oriented box. The support plane at
/// the closest point bounds the earliest impact, including on edges and corners.
pub(super) fn sphere_box_toi(
    start: DVec3,
    velocity: DVec3,
    radius: f64,
    other: &Body,
    half: DVec3,
    dt: f64,
) -> Option<f64> {
    let mut time = 0.0;
    for _ in 0..24 {
        let c = sphere_box(start + velocity * time, radius, other, half);
        if c.gap <= 1e-8 {
            return (time > dt * 1e-8).then_some(time);
        }
        let closing = c.normal.dot(velocity);
        if closing <= 0.0 {
            return None;
        }
        time += c.gap / closing;
        if time > dt {
            return None;
        }
    }
    None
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
        _ => match super::convex::query(a, b, margin) {
            Some(c) => return super::patch::expand(a, b, c, out),
            None => return,
        },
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

#[cfg(test)]
mod shape_pair_tests {
    use super::*;
    use crate::rigid::Collider;
    use glam::DQuat;
    fn body(shape: Shape, pos: DVec3, rotation: DQuat) -> Body {
        Body::new(
            Collider {
                shape,
                friction: 0.6,
                restitution: 0.,
            },
            Some(1.),
            pos,
            rotation,
            DVec3::ZERO,
            DVec3::ZERO,
        )
        .unwrap()
    }
    #[test]
    fn all_shape_pairs_report_separation_touch_and_penetration_in_both_orders() {
        let shapes = [
            Shape::Sphere { radius: 0.5 },
            Shape::Box {
                half: DVec3::splat(0.5),
            },
            Shape::Cylinder {
                radius: 0.5,
                half_height: 0.5,
            },
        ];
        for a in shapes {
            for b in shapes {
                for gap in [0.1, 0., -0.03] {
                    let x = body(a, DVec3::ZERO, DQuat::IDENTITY);
                    let y = body(b, DVec3::Y * (1. + gap), DQuat::IDENTITY);
                    let mut pts = vec![];
                    contacts(&x, &y, 0.001, &mut pts);
                    if gap > 0.001 {
                        assert!(pts.is_empty());
                        continue;
                    }
                    assert!(!pts.is_empty(), "missing {a:?} {b:?} gap {gap}");
                    for p in &pts {
                        assert!(p.normal.dot(DVec3::Y) > 0.995, "normal {a:?} {b:?} {p:?}");
                        assert!((p.gap - gap).abs() < 0.002, "gap {p:?}");
                    }
                    if !matches!(a, Shape::Sphere { .. }) && !matches!(b, Shape::Sphere { .. }) {
                        assert!(pts.len() >= 3, "patch {a:?} {b:?} = {pts:?}");
                    }
                }
            }
        }
    }
    #[test]
    fn a_horizontal_cylinder_rests_along_its_length() {
        let floor = body(
            Shape::Box {
                half: DVec3::new(4., 0.25, 4.),
            },
            DVec3::NEG_Y * 0.25,
            DQuat::IDENTITY,
        );
        let drum = body(
            Shape::Cylinder {
                radius: 0.25,
                half_height: 0.4,
            },
            DVec3::Y * 0.249,
            DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
        );
        let mut pts = vec![];
        contacts(&floor, &drum, 0.002, &mut pts);
        let low = pts.iter().map(|p| p.point.x).fold(f64::INFINITY, f64::min);
        let high = pts
            .iter()
            .map(|p| p.point.x)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(high - low > 0.78, "lateral support {pts:?}");
    }
}
