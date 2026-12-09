//! Run the brick-wall workload headlessly. Write raw tick durations to stdout.
use glam::{DQuat, DVec3};
use manifoldx_core::{
    ecs::EntityId,
    rigid::{Body, Collider, PhysicsWorld, Shape},
};
use std::{env, time::Instant};

fn main() {
    let count: usize = env::args()
        .nth(1)
        .map(|a| a.parse().expect("dynamic body count"))
        .unwrap_or(193);
    assert!(count >= 193);
    let mut world = PhysicsWorld::new(DVec3::NEG_Y * 9.81, 1. / 120.).unwrap();
    let mut id = 0;
    let mut insert = |shape, friction, restitution, mass, pos, velocity, angular, asleep| {
        let b = Body::new(
            Collider {
                shape,
                friction,
                restitution,
            },
            mass,
            pos,
            DQuat::IDENTITY,
            velocity,
            angular,
        )
        .unwrap();
        world
            .insert(EntityId::new(id, 1), if asleep { b.asleep() } else { b })
            .unwrap();
        id += 1;
    };
    let width = if count == 193 {
        8
    } else {
        ((count - 129) as f64).sqrt().ceil() as usize
    };
    let ground = if count == 193 {
        DVec3::new(18., 0.25, 16.)
    } else {
        DVec3::new(width as f64, 0.25, width as f64 + 5.)
    };
    insert(
        Shape::Box { half: ground },
        0.8,
        0.,
        None,
        DVec3::NEG_Y * 0.25,
        DVec3::ZERO,
        DVec3::ZERO,
        false,
    );
    for row in 0..8 {
        for col in 0..16 {
            let p = DVec3::new(
                (col as f64 - 7.5 + 0.5 * (row % 2) as f64) * 0.8,
                (row as f64 + 0.5) * 0.36,
                0.,
            );
            insert(
                Shape::Box {
                    half: DVec3::new(0.4, 0.18, 0.25),
                },
                0.7,
                0.,
                Some(2.),
                p,
                DVec3::ZERO,
                DVec3::ZERO,
                true,
            );
        }
    }
    for i in 0..count - 129 {
        let p = DVec3::new(
            ((i % width) as f64 - (width - 1) as f64 / 2.) * 0.85,
            3.5 + 0.3 * (i % 3) as f64,
            -2. - (i / width) as f64 * 0.85,
        );
        if i % 2 == 0 {
            insert(
                Shape::Sphere { radius: 0.26 },
                0.5,
                0.85,
                Some(0.4),
                p,
                DVec3::ZERO,
                DVec3::ZERO,
                false,
            );
        } else {
            insert(
                Shape::Cylinder {
                    radius: 0.24,
                    half_height: 0.28,
                },
                0.6,
                0.,
                Some(3.),
                p,
                DVec3::ZERO,
                DVec3::new(4., 0., 1.),
                false,
            );
        }
    }
    insert(
        Shape::Sphere { radius: 0.5 },
        0.5,
        0.,
        Some(40.),
        DVec3::new(0.3, 2.2, 5.),
        DVec3::NEG_Z * 10.,
        DVec3::ZERO,
        false,
    );
    println!("tick,total_ns,broad_ns,contacts_ns,solve_ns,candidates,contacts,dormant");
    for tick in 1..=480 {
        let start = Instant::now();
        let p = world.step_profiled();
        let ns = start.elapsed().as_nanos();
        let dormant = world
            .bodies()
            .filter(|(_, body)| body.is_sleeping())
            .count();
        println!(
            "{tick},{ns},{},{},{},{},{},{dormant}",
            p.broad_ns, p.contacts_ns, p.solve_ns, p.candidates, p.contacts
        );
    }
}
