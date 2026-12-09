//! Immutable heightfield, road and roof contact for a streamed world.

use crate::vehicles::terrain::Obstacle;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub type TileKey = (i64, i64);

/// Precomputed triangle in the horizontal plane, with vertical interpolation.
#[derive(Debug)]
pub struct HeightTriangle {
    pub origin: [f64; 2],
    pub u: [f64; 2],
    pub v: [f64; 2],
    pub area: f64,
    pub base: f64,
    pub rise: [f64; 2],
}

impl HeightTriangle {
    fn height(&self, x: f64, z: f64, epsilon: f64) -> Option<f64> {
        let dx = x - self.origin[0];
        let dz = z - self.origin[1];
        let u = (dx * self.v[1] - dz * self.v[0]) / self.area;
        let v = (self.u[0] * dz - self.u[1] * dx) / self.area;
        (u >= -epsilon && v >= -epsilon && u + v <= 1.0 + epsilon)
            .then(|| self.base + u * self.rise[0] + v * self.rise[1])
    }
}

/// A copied rectangular window of heightfield samples in row-major order.
#[derive(Debug)]
pub struct GroundWindow {
    offset: [usize; 2],
    shape: [usize; 2],
    samples: Vec<f32>,
}

impl GroundWindow {
    pub fn new(offset: [usize; 2], shape: [usize; 2], samples: Vec<f32>) -> Option<Self> {
        (shape[0] > 0 && shape[1] > 0 && shape[0].checked_mul(shape[1]) == Some(samples.len()))
            .then_some(Self {
                offset,
                shape,
                samples,
            })
    }

    fn height(&self, grid: &GroundGrid, x: f64, z: f64) -> f64 {
        let u = (x - grid.origin[0]) / grid.step;
        let v = (z - grid.origin[1]) / grid.step;
        if u < 0.0 || v < 0.0 || u > (grid.shape[1] - 1) as f64 || v > (grid.shape[0] - 1) as f64 {
            return 0.0;
        }
        let [rows, cols] = self.shape;
        let row = (v as usize).saturating_sub(self.offset[0]).min(rows - 1);
        let col = (u as usize).saturating_sub(self.offset[1]).min(cols - 1);
        let next_row = (row + 1).min(rows - 1);
        let next_col = (col + 1).min(cols - 1);
        let s = |r, c| f64::from(self.samples[r * cols + c]);
        let tj = u - u.floor();
        let ti = v - v.floor();
        let top = s(row, col) * (1.0 - tj) + s(row, next_col) * tj;
        let bottom = s(next_row, col) * (1.0 - tj) + s(next_row, next_col) * tj;
        top * (1.0 - ti) + bottom * ti
    }
}

#[derive(Debug)]
pub struct ContactTile {
    pub ground: GroundWindow,
    pub roads: Vec<HeightTriangle>,
    pub roofs: Vec<HeightTriangle>,
    pub obstacles: Vec<Obstacle>,
}

#[derive(Debug)]
pub struct GroundGrid {
    pub origin: [f64; 2],
    pub step: f64,
    pub shape: [usize; 2],
}

#[derive(Debug)]
pub struct ContactRules {
    pub tile_size: f64,
    pub edge_epsilon: f64,
    pub bank_clearance: f64,
    pub roof_range: f64,
}

/// Pin a snapshot for a whole step. Its tile data survives producer eviction.
#[derive(Debug)]
pub struct ContactSnapshot {
    grid: GroundGrid,
    rules: ContactRules,
    tiles: HashMap<TileKey, Arc<ContactTile>>,
}

/// A single latest snapshot from a producer. The frame reader never waits for
/// an in-progress publication and can keep using its already pinned snapshot.
#[derive(Default)]
pub struct ContactFeed {
    current: Mutex<Option<(u64, Arc<ContactSnapshot>)>>,
}

impl ContactFeed {
    pub fn publish(&self, version: u64, snapshot: Arc<ContactSnapshot>) -> bool {
        let mut current = self.current.lock().unwrap();
        if current
            .as_ref()
            .is_some_and(|(previous, _)| version <= *previous)
        {
            return false;
        }
        let retired = current.replace((version, snapshot));
        drop(current);
        drop(retired);
        true
    }

    pub fn newer_than(&self, previous: Option<u64>) -> Option<(u64, Arc<ContactSnapshot>)> {
        let current = self.current.try_lock().ok()?;
        let (version, snapshot) = current.as_ref()?;
        if previous.is_some_and(|previous| *version <= previous) {
            return None;
        }
        Some((*version, Arc::clone(snapshot)))
    }
}

/// The requested point or its required seam neighbors are outside coverage.
#[derive(Debug, PartialEq, Eq)]
pub struct Uncovered;

impl ContactSnapshot {
    pub fn new(
        grid: GroundGrid,
        rules: ContactRules,
        tiles: HashMap<TileKey, Arc<ContactTile>>,
    ) -> Self {
        assert!(grid.shape.iter().all(|&n| n > 0) && grid.step.is_finite() && grid.step > 0.0);
        assert!(rules.tile_size.is_finite() && rules.tile_size > 0.0);
        Self { grid, rules, tiles }
    }

    fn tile(&self, key: TileKey) -> Result<&ContactTile, Uncovered> {
        self.tiles.get(&key).map(Arc::as_ref).ok_or(Uncovered)
    }

    fn key(&self, x: f64, z: f64) -> TileKey {
        let side = self.rules.tile_size;
        ((x / side).floor() as i64, (z / side).floor() as i64)
    }

    pub fn covers(&self, x: f64, z: f64, radius: f64) -> bool {
        if !x.is_finite() || !z.is_finite() || !radius.is_finite() || radius < 0.0 {
            return false;
        }
        let side = self.rules.tile_size;
        let (a, b) = self.key(x + radius, z + radius);
        let first = |p: f64| (((p - radius) / side).ceil() as i64).saturating_sub(1);
        (first(x)..=a).all(|u| (first(z)..=b).all(|v| self.tiles.contains_key(&(u, v))))
    }

    /// Read solid lateral contacts from the same resident tiles as wheel contact.
    pub(crate) fn obstacles(&self, low: [f64; 2], high: [f64; 2]) -> Vec<Obstacle> {
        let side = self.rules.tile_size;
        let (a, b) = self.key(high[0], high[1]);
        let first = |p: f64| (((p / side).ceil()) as i64).saturating_sub(1);
        let mut contacts = Vec::new();
        for u in first(low[0])..=a {
            for v in first(low[1])..=b {
                let Ok(tile) = self.tile((u, v)) else {
                    continue;
                };
                for wall in &tile.obstacles {
                    let [p, q] = wall.ends;
                    if (0..2).all(|i| p[i].max(q[i]) >= low[i] && p[i].min(q[i]) <= high[i])
                        && !contacts.contains(wall)
                    {
                        contacts.push(*wall);
                    }
                }
            }
        }
        contacts
    }

    /// Resolve wheel contact, preferring the deck nearest a finite height hint.
    pub fn height(&self, x: f64, z: f64, hint: Option<f64>) -> Result<f64, Uncovered> {
        self.support(x, z, hint, f64::INFINITY)
            .map(|height| height.expect("unbounded contact always falls back to terrain"))
    }

    /// Find a support surface reachable from below the given upper limit.
    pub(crate) fn support(
        &self,
        x: f64,
        z: f64,
        hint: Option<f64>,
        ceiling: f64,
    ) -> Result<Option<f64>, Uncovered> {
        if !x.is_finite() || !z.is_finite() {
            return Ok(Some(f64::NAN));
        }
        let hint = hint.filter(|h| h.is_finite());
        let rank = |y: f64| hint.map_or(-y, |h| (y - h).abs());
        let key @ (a, b) = self.key(x, z);
        let tile = self.tile(key)?;
        let mut best = None;
        let mut consider = |tile: &ContactTile| {
            for y in tile
                .roads
                .iter()
                .filter_map(|t| t.height(x, z, self.rules.edge_epsilon))
                .filter(|&y| y <= ceiling)
            {
                if best.is_none_or(|old| rank(y) < rank(old)) {
                    best = Some(y);
                }
            }
            best
        };
        let mut road = consider(tile);
        if road.is_none() {
            let side = self.rules.tile_size;
            let west = i64::from(x == a as f64 * side && a > i64::MIN);
            let south = i64::from(z == b as f64 * side && b > i64::MIN);
            for u in (a - west..=a).rev() {
                for v in (b - south..=b).rev() {
                    if (u, v) != key {
                        road = consider(self.tile((u, v))?);
                    }
                }
            }
        }
        let ground = || tile.ground.height(&self.grid, x, z);
        let Some(y) = road else {
            let bank = ground();
            return Ok((ceiling == f64::INFINITY || bank <= ceiling).then_some(bank));
        };
        if let Some(h) = hint.filter(|h| h - y > 0.5) {
            let bank = ground();
            if bank <= ceiling && bank - y > 1.0 && h >= bank - self.rules.bank_clearance {
                return Ok(Some(bank));
            }
        }
        Ok(Some(y))
    }

    /// Find the lowest roof within range above the given height.
    pub fn roof(&self, x: f64, z: f64, above: f64) -> Result<Option<f64>, Uncovered> {
        if !x.is_finite() || !z.is_finite() {
            return Ok(None);
        }
        let tile = self.tile(self.key(x, z))?;
        Ok(tile
            .roofs
            .iter()
            .filter_map(|t| t.height(x, z, self.rules.edge_epsilon))
            .filter(|y| y - above > 0.0 && y - above <= self.rules.roof_range)
            .reduce(f64::min))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle(base: f64) -> HeightTriangle {
        HeightTriangle {
            origin: [0.0, 0.0],
            u: [10.0, 0.0],
            v: [0.0, 10.0],
            area: 100.0,
            base,
            rise: [0.0, 0.0],
        }
    }

    fn snapshot(tiles: HashMap<TileKey, Arc<ContactTile>>) -> ContactSnapshot {
        ContactSnapshot::new(
            GroundGrid {
                origin: [0.0, 0.0],
                step: 10.0,
                shape: [2, 2],
            },
            ContactRules {
                tile_size: 10.0,
                edge_epsilon: 1e-8,
                bank_clearance: 0.1,
                roof_range: 5.5,
            },
            tiles,
        )
    }

    #[test]
    fn a_contact_reader_never_waits_on_the_producer() {
        let feed = ContactFeed::default();
        assert!(feed.publish(3, Arc::new(snapshot(HashMap::new()))));
        assert!(!feed.publish(2, Arc::new(snapshot(HashMap::new()))));
        let (version, pinned) = feed.newer_than(None).unwrap();
        assert_eq!(version, 3);
        let producer = feed.current.lock().unwrap();
        assert!(feed.newer_than(None).is_none());
        drop(producer);
        assert!(feed.newer_than(Some(version)).is_none());
        assert!(feed.publish(4, Arc::new(snapshot(HashMap::new()))));
        assert_eq!(feed.newer_than(Some(version)).unwrap().0, 4);
        assert_eq!(Arc::strong_count(&pinned), 1);
    }

    #[test]
    fn vehicle_load_and_motion_follow_the_selected_deck() {
        use crate::vehicles::{sim::test_car, Controls, Ground, Sim};

        let tile = Arc::new(ContactTile {
            ground: GroundWindow::new([0, 0], [2, 2], vec![0.0; 4]).unwrap(),
            roads: vec![triangle(0.0), triangle(6.0)],
            roofs: vec![],
            obstacles: vec![],
        });
        let contact = Arc::new(snapshot(HashMap::from([((0, 0), tile)])));
        let mut specification = test_car();
        specification.mass *= 1.15;
        let mut sim = Sim::new(specification).unwrap();
        sim.set_ground(Ground::contact_snapshot(contact, 0.85).unwrap());
        sim.place(3.0, 6.0, 3.0, 0.0).unwrap();
        let start = sim.pose().0;
        sim.set_controls(Controls {
            throttle: 1.0,
            ..Controls::default()
        })
        .unwrap();
        for _ in 0..48 {
            sim.step();
        }
        let state = sim.snapshot();
        let position = sim.pose().0;
        assert!((position[0] - start[0]).hypot(position[2] - start[2]) > 0.05);
        assert!(state
            .ground_y
            .iter()
            .all(|height| (*height - 6.0).abs() < 1e-6));
        assert!(state.load.iter().sum::<f64>() > 0.0);
        assert!(sim.place(40.0, 6.0, 40.0, 0.0).is_err());
        assert_eq!(sim.pose().0, position);
    }

    #[test]
    fn a_vehicle_below_a_surface_does_not_snap_through_it() {
        use crate::vehicles::{sim::test_car, Controls, Ground, Sim};

        let tile = Arc::new(ContactTile {
            ground: GroundWindow::new([0, 0], [2, 2], vec![8.0; 4]).unwrap(),
            roads: vec![triangle(0.0)],
            roofs: vec![],
            obstacles: vec![],
        });
        let contact = Arc::new(snapshot(HashMap::from([((0, 0), tile)])));
        let mut sim = Sim::new(test_car()).unwrap();
        sim.set_ground(Ground::contact_snapshot(contact, 1.0).unwrap());
        sim.place(4.5, 0.0, 3.0, 0.0).unwrap();
        sim.set_controls(Controls {
            throttle: 0.6,
            ..Controls::default()
        })
        .unwrap();

        for tick in 1..=180 {
            sim.step();
            let state = sim.snapshot();
            assert!(
                state.position[1] < 2.0 && state.velocity[1].abs() < 5.0,
                "step {tick}: position {:?}, velocity {:?}, supports {:?}",
                state.position,
                state.velocity,
                state.ground_y,
            );
        }
        assert!(sim.pose().0[0] > 6.0);
    }

    #[test]
    fn resident_facade_stops_a_car_at_a_seam() {
        use crate::vehicles::{sim::test_car, Controls, Ground, Sim};

        let wall = Obstacle {
            ends: [[10., 1.], [10., 19.]],
            y: [-0.1, 8.],
            strength: 1.,
        };
        let make_contact = |obstacles: Vec<Obstacle>| {
            let tile = Arc::new(ContactTile {
                ground: GroundWindow::new([0, 0], [2, 2], vec![0.0; 4]).unwrap(),
                roads: vec![],
                roofs: vec![],
                obstacles,
            });
            Arc::new(snapshot(HashMap::from([
                ((0, 0), tile.clone()),
                ((1, 0), tile.clone()),
                ((0, 1), tile.clone()),
                ((1, 1), tile),
            ])))
        };

        let contact = make_contact(vec![wall]);
        assert_eq!(contact.obstacles([9., 9.], [11., 11.]), vec![wall]);
        let drive = |contact| {
            let mut sim = Sim::new(test_car()).unwrap();
            sim.set_ground(Ground::contact_snapshot(contact, 1.0).unwrap());
            sim.place(4.0, 0.0, 7.5, -0.22).unwrap();
            sim.set_controls(Controls {
                throttle: 1.0,
                ..Controls::default()
            })
            .unwrap();
            let mut impact = 0.0_f64;
            for _ in 0..270 {
                sim.step();
                impact = impact.max(sim.snapshot().impulse);
            }
            (sim.pose().0, impact)
        };
        let (stopped, impact) = drive(contact);
        let (crossed, _) = drive(make_contact(vec![]));
        assert!(stopped[0] < 9.5 && stopped[2] > 8.0, "{stopped:?}");
        assert!(crossed[0] > 11.0, "{crossed:?}");
        assert!(impact > 1.0, "{impact}");
    }

    #[test]
    fn wheel_and_roof_queries_survive_publication_and_eviction() {
        let ground = || GroundWindow::new([0, 0], [2, 2], vec![20., 22., 24., 26.]).unwrap();
        let tile = Arc::new(ContactTile {
            ground: ground(),
            roads: vec![
                triangle(11.6),
                HeightTriangle {
                    u: [4.0, 0.0],
                    area: 40.0,
                    ..triangle(25.0)
                },
            ],
            roofs: vec![triangle(17.1), triangle(16.0)],
            obstacles: vec![],
        });
        let adjacent = Arc::new(ContactTile {
            ground: ground(),
            roads: vec![],
            roofs: vec![],
            obstacles: vec![],
        });
        let mut producer = HashMap::from([
            ((0, 0), tile),
            ((1, 0), adjacent.clone()),
            ((0, -1), adjacent.clone()),
            ((1, -1), adjacent),
        ]);
        let pinned = snapshot(producer.clone());
        producer.clear();
        let empty = snapshot(producer);
        assert_eq!(empty.height(2.0, 3.0, None), Err(Uncovered));
        assert_eq!(empty.roof(2.0, 3.0, 12.0), Err(Uncovered));

        // This thread has only Rust values. The crate has no interpreter dependency.
        std::thread::spawn(move || {
            assert!(pinned.covers(2.0, 3.0, 1.0));
            assert!(pinned.covers(10.0, 2.0, 0.0));
            assert!(!pinned.covers(0.0, 3.0, 0.0));
            assert_eq!(pinned.height(2.0, 3.0, Some(12.0)), Ok(11.6));
            assert_eq!(pinned.height(2.0, 3.0, None), Ok(25.0));
            assert_eq!(pinned.height(2.0, 3.0, Some(f64::INFINITY)), Ok(25.0));
            // Outside the triangle, inside the bilinear terrain window.
            assert_eq!(pinned.height(7.5, 7.5, None), Ok(24.5));
            assert_eq!(pinned.height(10.1, 2.0, None), Ok(0.0));
            // The preceding tile owns the triangle on the seam.
            assert_eq!(pinned.height(10.0, 0.0, None), Ok(11.6));
            assert_eq!(pinned.height(7.5, 0.0, Some(21.5)), Ok(21.5));
            assert_eq!(pinned.height(7.5, 0.0, Some(16.0)), Ok(11.6));
            assert_eq!(pinned.roof(2.0, 3.0, 12.0), Ok(Some(16.0)));
            assert_eq!(pinned.roof(2.0, 3.0, 10.0), Ok(None));
        })
        .join()
        .unwrap();
    }
}
