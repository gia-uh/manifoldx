use manifoldx_core::road_terrain::{
    Cell, Face, Lattice, Point, RoadGraph, RoadStation, ShellAudit,
};

pub const GROUND: u16 = 0;
pub const STREET: u16 = 1;
pub const HIGHWAY: u16 = 2;
pub const RAMP: u16 = 3;
pub const CONCRETE: u16 = 4;
pub const LINER: u16 = 5;
pub const HILL: u16 = 6;
pub const BUILDING: u16 = 7;
pub const ROOF: u16 = 8;
pub const MEDIAN: u16 = 9;
pub const MARKING: u16 = 10;
const BOUND: i32 = 120;
const LEVELS: usize = 7;
const GRID: [i32; 6] = [-100, -60, -20, 20, 60, 100];

pub struct City {
    pub lattice: Lattice,
    cells: Vec<Cell>,
}

impl City {
    pub fn new(seal_portal: bool) -> Result<Self, String> {
        let grid: Vec<f32> = (-BOUND..=BOUND).step_by(2).map(|v| v as f32).collect();
        let mut cross_grid = grid.clone();
        cross_grid.extend([-5.2_f32, -4.8, 4.8, 5.2]);
        cross_grid.sort_by(f32::total_cmp);
        let streets = streets()?;
        let (ramps, trunk_edges) = ramps()?;
        let (bridge, profile) = bridge()?;
        let mut heights = Vec::new();
        for &z in &cross_grid {
            for &x in &grid {
                let ground = grade(x, z);
                let deck = profile
                    .windows(2)
                    .enumerate()
                    .find_map(|(edge, pair)| {
                        let [from, to] = [pair[0], pair[1]];
                        bridge
                            .section(edge, (x - from) / (to - from))
                            .map(|s| s.center[1])
                    })
                    .unwrap_or(0.25);
                // The deck cross sections extend outside its footprint so
                // the side, retaining fill and abutment share the same ring.
                let blend = ((20.0 - z.abs()) / 10.0).clamp(0.0, 1.0);
                let mut upper = 7.5 * (1.0 - blend) + deck * blend;
                if (44.0..96.0).contains(&x.abs()) && z.abs() <= 38.0 {
                    let rise = ((x.abs() - 46.0).min(94.0 - x.abs()) / 10.0).clamp(0.0, 1.0)
                        * ((z.abs() - 10.0) / 10.0).clamp(0.0, 1.0);
                    upper = 0.25 + 7.75 * rise;
                }
                let hill =
                    (1.0 - ((x - 76.0) / 28.0).powi(2) - ((z + 60.0) / 38.0).powi(2)).max(0.0);
                heights.extend([
                    -12.0,
                    ground,
                    ground + upper * 0.76,
                    ground + upper,
                    ground + 11.0 + hill * 10.0,
                    ground + 24.0 + 1.5 * (x * 0.12).sin(),
                    ground + 33.0 + 1.2 * (z * 0.09).cos(),
                ]);
            }
        }
        let lattice = Lattice::new(grid.clone(), cross_grid.clone(), LEVELS, heights)?;
        let mut cells = Vec::new();
        for z in cross_grid.windows(2).map(|p| (p[0] + p[1]) * 0.5) {
            for x in grid.windows(2).map(|p| (p[0] + p[1]) * 0.5) {
                let at_street = streets.sections_at(x, z).next().is_some();
                let at_ramp = ramps.sections_at(x, z).any(|(i, _)| i >= trunk_edges);
                let highway = z.abs() < 10.0;
                let span = highway && x.abs() < 12.0;
                let approach = highway && (12.0..36.0).contains(&x.abs());
                let mountain = (56.0..96.0).contains(&x) && (-80.0..-40.0).contains(&z);
                let bore = z > -64.0 && z < -56.0 && !(seal_portal && x < 58.0);
                let highway_surface = if z.abs() < 2.0 {
                    MEDIAN
                } else if z.abs() > 4.8 && z.abs() < 5.2 && (x + 120.0).rem_euclid(10.0) < 4.0 {
                    MARKING
                } else {
                    HIGHWAY
                };
                let floor = if mountain && bore {
                    STREET
                } else if at_ramp && highway {
                    RAMP
                } else if highway && !span {
                    highway_surface
                } else if at_street || (x.abs() < 4.0 && z.abs() < 46.0) {
                    STREET
                } else {
                    GROUND
                };

                let mut column = [None; LEVELS - 1];
                column[0] = Some([GROUND, GROUND, GROUND, floor, GROUND, GROUND]);
                if mountain {
                    // Same solid column on both sides of the portal. The
                    // missing middle band exposes the continuous inner faces.
                    if !bore {
                        column[1] = Some([LINER, LINER, HILL, HILL, LINER, LINER]);
                    }
                    column[2] = Some([HILL, HILL, LINER, HILL, HILL, HILL]);
                    column[3] = Some([HILL; 6]);
                } else if span || approach {
                    if approach {
                        column[1] = Some([CONCRETE; 6]);
                    }
                    column[2] = Some([
                        CONCRETE,
                        CONCRETE,
                        CONCRETE,
                        highway_surface,
                        CONCRETE,
                        CONCRETE,
                    ]);
                } else if at_ramp && !highway {
                    if !(56.0..64.0).contains(&x.abs()) {
                        column[1] = Some([CONCRETE; 6]);
                    }
                    column[2] = Some([CONCRETE, CONCRETE, CONCRETE, RAMP, CONCRETE, CONCRETE]);
                } else if building(x, z) {
                    column[1] = Some([BUILDING; 6]);
                    column[2] = Some([BUILDING; 6]);
                    column[3] = Some([BUILDING, BUILDING, BUILDING, ROOF, BUILDING, BUILDING]);
                    if ((x + 100.0) / 40.0).floor() as i32 % 2 == 0 {
                        column[4] = Some([BUILDING, BUILDING, BUILDING, ROOF, BUILDING, BUILDING]);
                    }
                }
                cells.extend(column);
            }
        }
        Ok(Self { lattice, cells })
    }

    pub fn stitched(&self, x_step: usize, z_step: usize) -> Result<Vec<Face>, String> {
        let [nx, _, nz] = self.lattice.dimensions();
        let mut faces = Vec::new();
        for z in (0..nz).step_by(z_step) {
            for x in (0..nx).step_by(x_step) {
                faces.extend(self.lattice.shell(
                    &self.cells,
                    x..(x + x_step).min(nx),
                    z..(z + z_step).min(nz),
                )?);
            }
        }
        Ok(faces)
    }

    pub fn mixed_lod(&self) -> Result<Vec<Face>, String> {
        const STEP: usize = 17;
        let [nx, _, nz] = self.lattice.dimensions();
        let mut faces = Vec::new();
        for (row, z) in (0..nz).step_by(STEP).enumerate() {
            for (col, x) in (0..nx).step_by(STEP).enumerate() {
                let columns = x..(x + STEP).min(nx);
                let rows = z..(z + STEP).min(nz);
                let tile = if (row + col) % 2 == 0 {
                    self.lattice
                        .shell_coarse_terrain(&self.cells, columns, rows, GROUND)?
                } else {
                    self.lattice.shell(&self.cells, columns, rows)?
                };
                faces.extend(tile);
            }
        }
        Ok(faces)
    }

    pub fn check(&self, faces: &[Face]) -> Result<(), String> {
        let audit = self.lattice.audit(faces);
        if faces.is_empty() || audit != ShellAudit::default() {
            return Err(format!("shell audit failed: {audit:?}"));
        }
        println!("Capped shell: {} triangles, {audit:?}", faces.len());
        self.clearance(faces)
    }

    pub fn clearance(&self, faces: &[Face]) -> Result<(), String> {
        let mut count = 0;
        for (name, along_x, begin, end, center) in [
            ("tunnel", true, 51.0, 101.0, -60.0),
            ("underpass", false, -15.0, 15.0, 0.0),
            ("under-ramp", false, -38.5, -27.0, 60.0),
        ] {
            let at = |s, y, w| if along_x { [s, y, w] } else { [w, y, s] };
            for offset in [-2.5, 0.0, 2.5] {
                for y in [1.8, 3.8] {
                    let a = at(begin, y, center + offset);
                    let b = at(end, y, center + offset);
                    for (from, to) in [(a, b), (b, a)] {
                        if let Some(t) = self.lattice.first_hit(faces, from, to) {
                            return Err(format!(
                                "{name} clearance blocked at {t:.4} from {from:?} to {to:?}"
                            ));
                        }
                        count += 1;
                    }
                }
            }
            // Section constraints independently see a floor and a ceiling
            // inside the passage, including just beyond the transition rings.
            let stations: &[f32] = match name {
                "tunnel" => &[56.25, 76.3, 95.75],
                "under-ramp" => &[-34.3],
                _ => &[-9.75, 0.3, 9.75],
            };
            for &s in stations {
                let start = at(s, 2.5, center + 0.3);
                for (y, minimum) in [(-3.0, 0.22), (9.0, 0.23)] {
                    let hit = self.lattice.first_hit(faces, start, at(s, y, center + 0.3));
                    if !hit.is_some_and(|t| t > minimum && t < 0.85) {
                        return Err(format!(
                            "{name} section at {s}: clearance/shell hit {hit:?} toward y={y}"
                        ));
                    }
                    count += 1;
                }
            }
        }
        println!("{count} directional and section probes passed");
        Ok(())
    }
}

fn grade(x: f32, z: f32) -> f32 {
    0.65 * (x * 0.036 + z * 0.025).sin() + 0.48 * (z * 0.069).cos()
}

fn building(x: f32, z: f32) -> bool {
    if x.abs() > 100.0
        || z.abs() > 100.0
        || z.abs() < 37.0
        || x.abs() < 9.0
        || ((46.0..106.0).contains(&x) && (-86.0..-34.0).contains(&z))
    {
        return false;
    }
    let [u, v] = [x, z].map(|p| (p + 100.0).rem_euclid(40.0));
    (8.0..18.0).contains(&u) && (8.0..26.0).contains(&v)
        || (24.0..34.0).contains(&u) && (12.0..32.0).contains(&v)
}

fn add_path(
    stations: &mut Vec<RoadStation>,
    edges: &mut Vec<[usize; 2]>,
    points: &[Point],
    width: f32,
) {
    let first = stations.len();
    stations.extend(points.iter().map(|&center| RoadStation {
        center,
        half_width: width,
    }));
    edges.extend((first..stations.len() - 1).map(|i| [i, i + 1]));
}

fn streets() -> Result<RoadGraph, String> {
    let axes = [
        -BOUND, GRID[0], GRID[1], GRID[2], GRID[3], GRID[4], GRID[5], BOUND,
    ];
    let span = axes.len();
    let mut stations = Vec::new();
    let mut edges = Vec::new();
    for (row, z) in axes.into_iter().enumerate() {
        for (col, x) in axes.into_iter().enumerate() {
            let node = row * span + col;
            stations.push(RoadStation {
                center: [x as f32, grade(x as f32, z as f32), z as f32],
                half_width: 4.1,
            });
            if (1..span - 1).contains(&row) && col > 0 {
                edges.push([node - 1, node]);
            }
            if (1..span - 1).contains(&col) && row > 0 {
                edges.push([node - span, node]);
            }
        }
    }
    RoadGraph::new(stations, edges)
}

fn ramps() -> Result<(RoadGraph, usize), String> {
    let mut stations = Vec::new();
    let mut edges = Vec::new();
    for side in [-1.0, 1.0] {
        let start = stations.len();
        let points = [-120.0, -94.0, -46.0, 120.0].map(|x| [side * x, 0.0, side * 6.0]);
        add_path(&mut stations, &mut edges, &points, 4.0);
        let mut last = start + 1;
        // A pair of lobes exits and rejoins the through lanes. Shared graph
        // nodes are the merge and diverge, not coincident dead-end paths.
        for [x, z] in [
            [-87.0, 12.0],
            [-81.0, 24.0],
            [-72.0, 33.0],
            [-61.0, 34.0],
            [-52.0, 28.0],
            [-48.0, 20.0],
            [-47.0, 12.0],
        ] {
            let next = stations.len();
            stations.push(RoadStation {
                center: [side * x, 0.0, side * z],
                half_width: 2.7,
            });
            edges.push([last, next]);
            last = next;
        }
        edges.push([last, start + 2]);
    }
    // Rearrange by role so a footprint query can distinguish branch paint.
    let mut ordered = Vec::new();
    ordered.extend_from_slice(&edges[0..3]);
    ordered.extend_from_slice(&edges[11..14]);
    ordered.extend_from_slice(&edges[3..11]);
    ordered.extend_from_slice(&edges[14..]);
    Ok((RoadGraph::new(stations, ordered)?, 6))
}

fn bridge() -> Result<(RoadGraph, [f32; 8]), String> {
    let x = [-36.0, -28.0, -20.0, -12.0, 12.0, 20.0, 28.0, 36.0];
    let y = [0.25, 2.0, 4.75, 8.0, 8.0, 4.75, 2.0, 0.25];
    let points = std::array::from_fn::<_, 8, _>(|i| [x[i], y[i], 0.0]);
    let (mut stations, mut edges) = (Vec::new(), Vec::new());
    add_path(&mut stations, &mut edges, &points, 10.0);
    Ok((RoadGraph::new(stations, edges)?, x))
}

pub const VIEWS: [(&str, Point, Point); 5] = [
    ("overhead", [155.0, 190.0, 175.0], [0.0, 0.0, 0.0]),
    ("under-bridge", [1.3, 2.9, 15.5], [0.4, 3.9, -9.0]),
    ("ramp", [87.0, 12.0, -21.0], [65.0, 0.0, -23.0]),
    ("portal", [44.0, 5.0, -64.5], [56.0, 2.8, -60.0]),
    ("tunnel", [63.0, 2.8, -61.5], [97.0, 2.1, -60.2]),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_inputs_report_the_station_or_extent() {
        let error = Lattice::new(vec![0.0, 0.0], vec![0.0, 1.0], 2, vec![0.0; 8])
            .err()
            .unwrap();
        assert!(error.starts_with("x stations"));
        let error = Lattice::new(vec![0.0, 1.0], vec![0.0, 1.0], 2, vec![0.0; 8])
            .err()
            .unwrap();
        assert!(error.starts_with("column 0 elevations"));
        let station = RoadStation {
            center: [0.0; 3],
            half_width: 2.0,
        };
        let error = RoadGraph::new(vec![station; 2], vec![[0, 1]])
            .err()
            .unwrap();
        assert_eq!(error, "edge 0 needs a finite nonzero horizontal run");
        let lattice =
            Lattice::new(vec![0.0, 1.0], vec![0.0, 1.0], 2, [0.0, 1.0].repeat(4)).unwrap();
        assert_eq!(
            lattice.shell(&[], 0..1, 0..1).unwrap_err(),
            "expected 1 cells, got 0"
        );
    }

    #[test]
    fn detects_a_flipped_face_and_a_vertex_only_contact() {
        let lattice = Lattice::new(
            vec![0.0, 1.0, 2.0],
            vec![0.0, 1.0, 2.0],
            3,
            [0.0, 1.0, 2.0].repeat(9),
        )
        .unwrap();
        let mut cells = vec![None; 8];
        cells[0] = Some([0; 6]);
        let mut faces = lattice.shell(&cells, 0..2, 0..2).unwrap();
        faces[0].vertices.swap(1, 2);
        assert_eq!(lattice.audit(&faces).unoriented_edges, 3);

        cells[7] = Some([0; 6]);
        let faces = lattice.shell(&cells, 0..2, 0..2).unwrap();
        let audit = lattice.audit(&faces);
        assert_eq!(audit.nonmanifold_edges, 0);
        assert_eq!(audit.nonmanifold_vertices, 1);
    }

    #[test]
    fn stitched_fixture_equals_monolithic_shell() {
        let city = City::new(false).unwrap();
        let [nx, _, nz] = city.lattice.dimensions();
        let mut monolithic = city.stitched(nx, nz).unwrap();
        let mut tiled = city.stitched(17, 29).unwrap();
        monolithic.sort_unstable_by_key(|face| face.vertices);
        tiled.sort_unstable_by_key(|face| face.vertices);
        assert_eq!(tiled, monolithic);
        city.check(&tiled).unwrap();
    }

    #[test]
    fn mixed_lod_tiles_preserve_the_combined_shell_and_clearance() {
        let city = City::new(false).unwrap();
        let mixed = city.mixed_lod().unwrap();
        let fine = city.stitched(17, 29).unwrap();
        assert!(mixed.len() < fine.len());
        city.check(&mixed).unwrap();
    }

    #[test]
    fn removed_face_breaks_shell_and_watertight_plug_breaks_clearance() {
        let city = City::new(false).unwrap();
        let mut faces = city.stitched(17, 29).unwrap();
        faces.remove(0);
        assert_eq!(city.lattice.audit(&faces).open_edges, 3);
        let sealed = City::new(true).unwrap();
        let faces = sealed.stitched(17, 29).unwrap();
        assert_eq!(sealed.lattice.audit(&faces), ShellAudit::default());
        assert!(sealed
            .clearance(&faces)
            .unwrap_err()
            .contains("tunnel clearance blocked"));
    }
}
