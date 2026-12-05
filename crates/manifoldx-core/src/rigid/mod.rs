//! Three-dimensional rigid bodies. World coordinates are metres; rotations use XYZW quaternions.
mod boxes;
mod contact;
mod convex;
mod patch;
pub mod scene;
mod solver;

use glam::{DQuat, DVec3};
pub use solver::{PhysicsWorld, StepProfile};

#[derive(Clone, Copy, Debug)]
pub enum Shape {
    Sphere { radius: f64 },
    Box { half: DVec3 },
    Cylinder { radius: f64, half_height: f64 },
}

impl Shape {
    fn valid(self) -> bool {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        match self {
            Self::Sphere { radius } => positive(radius),
            Self::Box { half } => half.is_finite() && half.min_element() > 0.0,
            Self::Cylinder {
                radius,
                half_height,
            } => positive(radius) && positive(half_height),
        }
    }

    fn inertia(self, mass: f64) -> DVec3 {
        match self {
            Self::Sphere { radius } => DVec3::splat(0.4 * mass * radius * radius),
            Self::Box { half } => {
                let s = half * half;
                mass / 3.0 * DVec3::new(s.y + s.z, s.x + s.z, s.x + s.y)
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let r2 = radius * radius;
                let side = mass * (3.0 * r2 + 4.0 * half_height * half_height) / 12.0;
                DVec3::new(side, 0.5 * mass * r2, side)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Collider {
    pub shape: Shape,
    pub friction: f64,
    pub restitution: f64,
}

#[derive(Clone, Debug)]
pub struct Body {
    pub position: DVec3,
    pub orientation: DQuat,
    pub velocity: DVec3,
    pub collider: Collider,
    inv_mass: f64,
    inv_inertia: DVec3,
    momentum: DVec3,
    sleeping: bool,
    rest_time: f64,
}

impl Body {
    /// A fixed body has no mass parameter. A dynamic body's mass includes its collider.
    pub fn new(
        collider: Collider,
        mass: Option<f64>,
        position: DVec3,
        rotation: DQuat,
        velocity: DVec3,
        angular_velocity: DVec3,
    ) -> Result<Self, &'static str> {
        if !collider.shape.valid()
            || !collider.friction.is_finite()
            || collider.friction < 0.0
            || !(0.0..=1.0).contains(&collider.restitution)
        {
            return Err("invalid collider dimensions or material");
        }
        if !position.is_finite()
            || !rotation.is_normalized()
            || !velocity.is_finite()
            || !angular_velocity.is_finite()
        {
            return Err("invalid rigid-body pose or velocity");
        }
        let (inv_mass, inv_inertia, momentum) = if let Some(m) = mass {
            if !m.is_finite() || m <= 0.0 {
                return Err("dynamic mass must be positive and finite");
            }
            let inertia = collider.shape.inertia(m);
            let inverse = inertia.recip();
            if !inverse.is_finite() || !m.recip().is_finite() {
                return Err("unrepresentable mass or inertia");
            }
            (
                m.recip(),
                inverse,
                rotation * (inertia * (rotation.conjugate() * angular_velocity)),
            )
        } else {
            if velocity != DVec3::ZERO || angular_velocity != DVec3::ZERO {
                return Err("fixed body has a velocity");
            }
            (0., DVec3::ZERO, DVec3::ZERO)
        };
        Ok(Self {
            position,
            orientation: rotation,
            velocity,
            collider,
            inv_mass,
            inv_inertia,
            momentum,
            sleeping: false,
            rest_time: 0.0,
        })
    }

    pub fn asleep(mut self) -> Self {
        self.sleeping = self.inv_mass > 0.0;
        self
    }

    pub fn is_sleeping(&self) -> bool {
        self.sleeping
    }

    fn awake_dynamic(&self) -> bool {
        self.inv_mass > 0.0 && !self.sleeping
    }

    fn inverse_inertia(&self, v: DVec3) -> DVec3 {
        self.orientation * (self.inv_inertia * (self.orientation.conjugate() * v))
    }

    pub fn angular_velocity(&self) -> DVec3 {
        self.inverse_inertia(self.momentum)
    }

    fn velocity_at(&self, arm: DVec3) -> DVec3 {
        self.velocity + self.angular_velocity().cross(arm)
    }

    fn apply_impulse(&mut self, arm: DVec3, j: DVec3) {
        if self.inv_mass != 0.0 {
            self.velocity += j * self.inv_mass;
            self.momentum += arm.cross(j);
        }
    }

    fn extent(&self) -> DVec3 {
        let axis = self.orientation;
        match self.collider.shape {
            Shape::Sphere { radius } => DVec3::splat(radius),
            Shape::Box { half } => {
                (axis * DVec3::X).abs() * half.x
                    + (axis * DVec3::Y).abs() * half.y
                    + (axis * DVec3::Z).abs() * half.z
            }
            Shape::Cylinder {
                radius,
                half_height,
            } => {
                let y = axis * DVec3::Y;
                let side = (DVec3::ONE - y * y).max(DVec3::ZERO);
                let r = DVec3::new(side.x.sqrt(), side.y.sqrt(), side.z.sqrt());
                half_height * y.abs() + radius * r
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::EntityId;

    fn body(
        shape: Shape,
        position: DVec3,
        mass: Option<f64>,
        velocity: DVec3,
        bounce: f64,
    ) -> Body {
        Body::new(
            Collider {
                shape,
                friction: 0.5,
                restitution: bounce,
            },
            mass,
            position,
            DQuat::IDENTITY,
            velocity,
            DVec3::ZERO,
        )
        .unwrap()
    }

    fn drop_ball(mass: f64, bounce: f64) -> (usize, f64, f64) {
        let mut world = PhysicsWorld::new(DVec3::NEG_Y * 9.81, 1.0 / 120.0).unwrap();
        world
            .insert(
                EntityId::new(0, 1),
                body(
                    Shape::Box {
                        half: DVec3::new(10., 0.25, 10.),
                    },
                    DVec3::NEG_Y * 0.25,
                    None,
                    DVec3::ZERO,
                    0.,
                ),
            )
            .unwrap();
        world
            .insert(
                EntityId::new(1, 1),
                body(
                    Shape::Sphere { radius: 0.25 },
                    DVec3::Y * 2.25,
                    Some(mass),
                    DVec3::ZERO,
                    bounce,
                ),
            )
            .unwrap();
        let mut previous = 0.0;
        let mut first = None;
        let mut height = 0.0_f64;
        for tick in 1..=600 {
            world.step();
            let b = world.bodies().nth(1).unwrap().1;
            if first.is_none() && b.velocity.y > previous {
                first = Some(tick);
            }
            if first.is_some() {
                height = height.max(b.position.y - 0.25);
            }
            previous = b.velocity.y;
        }
        let resting = world.bodies().nth(1).unwrap().1.position.y;
        (
            first.expect("the sphere must hit the floor"),
            height / 2.0,
            resting,
        )
    }

    #[test]
    fn falling_spheres_hit_on_time_and_recover_the_expected_height() {
        for mass in [0.4, 40.0] {
            let (tick, ratio, _) = drop_ball(mass, 0.85);
            let analytic = (4.0_f64 / 9.81).sqrt() * 120.0;
            assert!((tick as f64 - analytic).abs() <= 1.0, "tick {tick}");
            assert!(
                (ratio - 0.85_f64.powi(2)).abs() <= 0.05,
                "height ratio {ratio}"
            );
            let (_, _, height) = drop_ball(mass, 0.0);
            assert!((height - 0.25).abs() < 0.002, "height {height}");
        }
    }

    #[test]
    fn fast_sphere_bounces_at_the_surface_and_misses_the_rounded_corner() {
        for (x, z, hit) in [(0.0, 0.0, true), (0.59, 0.59, false)] {
            let mut world = PhysicsWorld::new(DVec3::ZERO, 1.0 / 120.0).unwrap();
            world
                .insert(
                    EntityId::new(0, 1),
                    body(
                        Shape::Box {
                            half: DVec3::new(0.5, 0.01, 0.5),
                        },
                        DVec3::ZERO,
                        None,
                        DVec3::ZERO,
                        1.,
                    ),
                )
                .unwrap();
            world
                .insert(
                    EntityId::new(1, 1),
                    body(
                        Shape::Sphere { radius: 0.1 },
                        DVec3::new(x, 1., z),
                        Some(1.),
                        DVec3::NEG_Y * 240.,
                        1.,
                    ),
                )
                .unwrap();
            world.step();
            let ball = world.bodies().nth(1).unwrap().1;
            let (y, vy) = if hit { (1.22, 240.) } else { (-1., -240.) };
            assert!((ball.position.y - y).abs() < 0.001, "y={}", ball.position.y);
            assert!(
                (ball.velocity.y - vy).abs() < 0.001,
                "vy={}",
                ball.velocity.y
            );
        }
    }

    #[test]
    fn unequal_mass_elastic_impact_transfers_momentum() {
        let mut world = PhysicsWorld::new(DVec3::ZERO, 1.0 / 120.0).unwrap();
        for (i, (x, v, mass)) in [(-0.5, 3.0, 2.0), (0.5, 0.0, 1.0)].into_iter().enumerate() {
            world
                .insert(
                    EntityId::new(i as u32, 1),
                    body(
                        Shape::Sphere { radius: 0.5 },
                        DVec3::X * x,
                        Some(mass),
                        DVec3::X * v,
                        1.0,
                    ),
                )
                .unwrap();
        }
        world.step();
        let result: Vec<_> = world.bodies().map(|(_, b)| b.velocity.x).collect();
        assert!((result[0] - 1.).abs() < 1e-10 && (result[1] - 4.).abs() < 1e-10);
    }

    #[test]
    fn only_a_touching_awake_dynamic_wakes_a_connected_group() {
        let mut world = PhysicsWorld::new(DVec3::ZERO, 1.0 / 120.0).unwrap();
        let sphere = Shape::Sphere { radius: 1.0 };
        let spawn = |x, z, v| body(sphere, DVec3::new(x, 1., z), Some(1.), DVec3::X * v, 0.);
        let ids = [1, 2, 3, 4, 5].map(|i| EntityId::new(i, 1));
        world.insert(ids[0], spawn(0., 0., 0.).asleep()).unwrap();
        world.insert(ids[1], spawn(2., 0., 0.).asleep()).unwrap();
        world.insert(ids[2], spawn(8., 0., 0.).asleep()).unwrap();
        world
            .insert(
                ids[3],
                body(
                    Shape::Box {
                        half: DVec3::new(12., 0.25, 12.),
                    },
                    DVec3::NEG_Y * 0.25,
                    None,
                    DVec3::ZERO,
                    0.,
                ),
            )
            .unwrap();
        world.insert(ids[4], spawn(-1.6, 1.6, 0.)).unwrap();
        world.step();
        assert_eq!(world.bodies().filter(|(_, b)| b.is_sleeping()).count(), 3);
        world.remove(ids[4]);
        world
            .insert(EntityId::new(5, 2), spawn(-2., 0., 3.))
            .unwrap();
        world.step();
        let dormant: Vec<_> = world
            .bodies()
            .filter(|(_, b)| b.is_sleeping())
            .map(|(id, _)| id)
            .collect();
        assert_eq!(dormant, vec![ids[2]]);
        assert!(
            world
                .bodies()
                .find(|(id, _)| *id == ids[1])
                .unwrap()
                .1
                .velocity
                .x
                > 0.
        );
    }

    #[test]
    fn removing_a_fixed_support_wakes_automatically_resting_bodies() {
        let mut world = PhysicsWorld::new(DVec3::NEG_Y * 9.81, 1.0 / 120.0).unwrap();
        let floor = EntityId::new(0, 1);
        world
            .insert(
                floor,
                body(
                    Shape::Box {
                        half: DVec3::new(12., 0.25, 12.),
                    },
                    DVec3::NEG_Y * 0.25,
                    None,
                    DVec3::ZERO,
                    0.,
                ),
            )
            .unwrap();
        for (i, x) in [0., 4.].into_iter().enumerate() {
            world
                .insert(
                    EntityId::new(i as u32 + 1, 1),
                    body(
                        Shape::Sphere { radius: 0.5 },
                        DVec3::new(x, 0.5, 0.),
                        Some(1.),
                        DVec3::ZERO,
                        0.,
                    ),
                )
                .unwrap();
        }
        for _ in 0..180 {
            world.step();
        }
        assert_eq!(world.bodies().filter(|(_, b)| b.is_sleeping()).count(), 2);
        world.remove(floor);
        world.step();
        for (_, b) in world.bodies() {
            assert!(!b.is_sleeping());
            assert!(b.position.y < 0.5);
        }
    }

    #[test]
    fn a_reused_slot_rejects_an_old_identity() {
        let mut w = PhysicsWorld::new(DVec3::ZERO, 1. / 60.).unwrap();
        let first = EntityId::new(2, 1);
        let next = EntityId::new(2, 2);
        let b = body(
            Shape::Sphere { radius: 0.5 },
            DVec3::ZERO,
            Some(1.0),
            DVec3::ZERO,
            0.,
        );
        w.insert(first, b.clone()).unwrap();
        assert!(w.insert(next, b.clone()).is_err());
        assert!(w.remove(first));
        w.insert(next, b).unwrap();
        assert!(!w.remove(first));
        assert_eq!(w.bodies().count(), 1);
    }
}

#[cfg(test)]
mod wall_tests {
    use super::*;
    use crate::ecs::EntityId;

    #[test]
    fn eight_course_dry_wall_stands_then_moves_after_impact() {
        check_wall(0.5, true);
    }

    #[test]
    fn supported_end_brick_stands_then_moves_after_impact() {
        check_wall(0.45, false);
    }

    fn check_wall(stagger: f64, dormant: bool) {
        let mut world = PhysicsWorld::new(DVec3::NEG_Y * 9.81, 1. / 120.).unwrap();
        world.set_auto_sleep(dormant);
        let fixed = |half| Collider {
            shape: Shape::Box { half },
            friction: 0.7,
            restitution: 0.,
        };
        let spawn =
            |shape, mass, p, v| Body::new(shape, mass, p, DQuat::IDENTITY, v, DVec3::ZERO).unwrap();
        world
            .insert(
                EntityId::new(0, 1),
                spawn(
                    fixed(DVec3::new(18., 0.25, 16.)),
                    None,
                    DVec3::NEG_Y * 0.25,
                    DVec3::ZERO,
                ),
            )
            .unwrap();
        let mut starts = Vec::new();
        for row in 0..8 {
            for col in 0..16 {
                let x = (col as f64 - 7.5 + stagger * (row % 2) as f64) * 0.8;
                let p = DVec3::new(x, (row as f64 + 0.5) * 0.36, 0.);
                starts.push(p);
                let brick = spawn(fixed(DVec3::new(0.4, 0.18, 0.25)), Some(2.), p, DVec3::ZERO);
                world
                    .insert(
                        EntityId::new(starts.len() as u32, 1),
                        if dormant { brick.asleep() } else { brick },
                    )
                    .unwrap();
            }
        }
        for _ in 0..1200 {
            world.step();
        }
        let mut worst = 0.0_f64;
        for ((_, b), p) in world.bodies().skip(1).zip(&starts) {
            if dormant {
                assert!(b.is_sleeping());
                assert_eq!(b.position, *p);
            }
            let d = b.position - *p;
            worst = worst.max(d.x.hypot(d.z));
            assert!(d.y.abs() < 0.03, "wall height drift {}", d.y);
        }
        assert!(worst < 0.02, "horizontal drift {worst}");
        let projectile = Collider {
            shape: Shape::Sphere { radius: 0.5 },
            friction: 0.5,
            restitution: 0.,
        };
        world
            .insert(
                EntityId::new(129, 1),
                spawn(
                    projectile,
                    Some(40.),
                    DVec3::new(0.3, 2.2, 5.),
                    DVec3::NEG_Z * 10.,
                ),
            )
            .unwrap();
        for _ in 0..240 {
            world.step();
        }
        let moved = world
            .bodies()
            .skip(1)
            .zip(starts)
            .filter(|((_, b), p)| b.position.distance(*p) > 0.4)
            .count();
        eprintln!("128 bricks, maximum horizontal drift {worst:.6} m, {moved} displaced by impact");
        assert!(moved >= 3);
    }
}
