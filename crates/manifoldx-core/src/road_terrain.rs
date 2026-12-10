//! Indexed road and terrain boundaries on a conforming station lattice.
//!
//! Adjacent cells share a cross section. Empty cells can represent air under a
//! deck or inside a tunnel. Only solid-to-air faces become part of the shell.

use std::ops::Range;

pub type Point = [f32; 3];

/// Positions are ordered by z station, x station, then elevation, with y up.
/// Each column is strictly increasing in y and shares its x and z stations with
/// neighboring columns. Triangle diagonals are fixed across chunk boundaries.
pub struct Lattice {
    x: Vec<f32>,
    z: Vec<f32>,
    levels: usize,
    positions: Vec<Point>,
}

/// Face order is -x, +x, -y, +y, -z, +z. The caller chooses surface IDs.
pub type Cell = Option<[u16; 6]>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Face {
    pub vertices: [usize; 3],
    pub surface: u16,
}

pub type SolidMesh = (Vec<[f64; 3]>, Vec<[usize; 3]>, Vec<u16>);

/// Each vertex is [x, z, lower y, upper y]. Adjacent columns may have
/// different gradients and share only part of an edge.
pub type TriangleColumn = [[f32; 4]; 3];

/// Take the solid union without interpolating another column's top plane.
pub fn union_triangle_columns(
    columns: Vec<TriangleColumn>,
    surfaces: [u16; 3],
) -> Result<SolidMesh, String> {
    let mut shells = Vec::with_capacity(columns.len());
    for column in columns {
        let plan = column.map(|[x, z, _, _]| [x, z]);
        let heights = column.map(|[_, _, low, high]| [low, high]);
        let prism = ContourPrisms::new(
            plan.to_vec(),
            vec![[0, 1, 2]],
            2,
            heights.into_iter().flatten().collect(),
        )?;
        let faces = prism.shell(&[Some(surfaces)], 0..1)?;
        if !faces.is_empty() {
            let vertices = prism.positions().iter().map(|p| p.map(f64::from)).collect();
            let (indices, materials) = faces.into_iter().map(|f| (f.vertices, f.surface)).unzip();
            shells.push((vertices, indices, materials));
        }
    }
    if shells.is_empty() {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    union_solid_shells(shells)
}

/// Union closed, oriented shells and preserve the surface ID of each exposed face.
pub fn union_solid_shells(solids: Vec<SolidMesh>) -> Result<SolidMesh, String> {
    use manifold_rust::manifold::Manifold;
    use manifold_rust::types::{Error, MeshGL64, OpType};

    let mut shells = Vec::with_capacity(solids.len());
    let mut surfaces = Vec::new();
    for (vertices, faces, materials) in solids {
        if faces.len() != materials.len()
            || faces.iter().flatten().any(|&v| v >= vertices.len())
            || vertices.iter().flatten().any(|v| !v.is_finite())
        {
            return Err("invalid closed solid mesh".into());
        }
        let tri_verts: Vec<_> = faces.into_iter().flatten().map(|v| v as u64).collect();
        let start = surfaces.len();
        surfaces.extend(materials);
        let input = MeshGL64 {
            num_prop: 3,
            vert_properties: vertices.into_iter().flatten().collect(),
            run_index: vec![0, tri_verts.len() as u64],
            run_original_id: vec![Manifold::reserve_ids(1)],
            tri_verts,
            face_id: (start as u64..surfaces.len() as u64).collect(),
            ..Default::default()
        };
        let shell = Manifold::from_mesh_gl64(&input);
        if shell.status() != Error::NoError {
            return Err(format!("invalid closed solid shell: {:?}", shell.status()));
        }
        shells.push(shell);
    }
    let union = Manifold::batch_boolean(&shells, OpType::Add);
    if union.status() != Error::NoError {
        return Err(format!("solid union failed: {:?}", union.status()));
    }
    let mesh = union.get_mesh_gl64(-1);
    if mesh.face_id.len() != mesh.num_tri() {
        return Err("lost solid face provenance".into());
    }
    let mut index: Vec<_> = (0..mesh.num_vert()).collect();
    for (&from, &to) in mesh.merge_from_vert.iter().zip(&mesh.merge_to_vert) {
        index[from as usize] = to as usize;
    }
    let faces = mesh
        .tri_verts
        .as_chunks::<3>()
        .0
        .iter()
        .map(|face| {
            [
                index[face[0] as usize],
                index[face[1] as usize],
                index[face[2] as usize],
            ]
        })
        .collect();
    let vertices = (0..mesh.num_vert()).map(|v| mesh.get_vert_pos(v)).collect();
    let materials = mesh
        .face_id
        .iter()
        .map(|&id| {
            surfaces
                .get(id as usize)
                .copied()
                .ok_or("lost solid face provenance")
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((vertices, faces, materials))
}

impl Lattice {
    pub fn new(x: Vec<f32>, z: Vec<f32>, levels: usize, heights: Vec<f32>) -> Result<Self, String> {
        for (axis, stations) in [("x", &x), ("z", &z)] {
            if stations.len() < 2
                || stations.iter().any(|v| !v.is_finite())
                || stations.windows(2).any(|p| p[0] >= p[1])
            {
                return Err(format!(
                    "{axis} stations must be finite and strictly increasing (at least two)"
                ));
            }
        }
        let count = x
            .len()
            .checked_mul(z.len())
            .and_then(|n| n.checked_mul(levels));
        if levels < 2 || count != Some(heights.len()) {
            return Err(
                "supply at least two elevations per x/z station, ordered by z, x, elevation".into(),
            );
        }
        let mut positions = Vec::with_capacity(heights.len());
        for (column, ys) in heights.chunks_exact(levels).enumerate() {
            if ys.iter().any(|v| !v.is_finite()) || ys.windows(2).any(|p| p[0] >= p[1]) {
                return Err(format!(
                    "column {column} elevations must be finite and strictly increasing"
                ));
            }
            positions.extend(
                ys.iter()
                    .map(|&y| [x[column % x.len()], y, z[column / x.len()]]),
            );
        }
        Ok(Self {
            x,
            z,
            levels,
            positions,
        })
    }

    pub fn positions(&self) -> &[Point] {
        &self.positions
    }

    /// Dimensions in x, elevation, z. Cells are packed by z, x, elevation.
    pub fn dimensions(&self) -> [usize; 3] {
        [self.x.len() - 1, self.levels - 1, self.z.len() - 1]
    }

    /// Extract a chunk, consulting the full cell array for neighbors even
    /// outside the chunk. Concatenating a partition needs no additional faces
    /// or positional rounding, because every chunk uses the same vertex IDs.
    pub fn shell(
        &self,
        cells: &[Cell],
        columns: Range<usize>,
        rows: Range<usize>,
    ) -> Result<Vec<Face>, String> {
        self.extract(cells, columns, rows, None)
    }

    /// Coarsen fully exposed, matching 2×2 patches on the top of the base
    /// band. Each patch keeps all eight perimeter vertices. Other bands and
    /// all chunk boundary segments retain the full station resolution.
    pub fn shell_coarse_terrain(
        &self,
        cells: &[Cell],
        columns: Range<usize>,
        rows: Range<usize>,
        terrain_surface: u16,
    ) -> Result<Vec<Face>, String> {
        self.extract(cells, columns, rows, Some(terrain_surface))
    }

    fn extract(
        &self,
        cells: &[Cell],
        columns: Range<usize>,
        rows: Range<usize>,
        coarse_terrain: Option<u16>,
    ) -> Result<Vec<Face>, String> {
        let [nx, ny, nz] = self.dimensions();
        if cells.len() != nx * ny * nz {
            return Err(format!(
                "expected {} cells, got {}",
                nx * ny * nz,
                cells.len()
            ));
        }
        if columns.start >= columns.end
            || columns.end > nx
            || rows.start >= rows.end
            || rows.end > nz
        {
            return Err("chunk ranges must be nonempty and inside the x/z cell extent".into());
        }

        let cell = |x, y, z| cells[(z * nx + x) * ny + y];
        let vertex = |x, y, z| (z * self.x.len() + x) * self.levels + y;
        let mut faces = Vec::new();
        let tile_width = columns.len();
        let tile_start = (columns.start, rows.start);
        let mut coarse = vec![false; tile_width * rows.len()];
        let tile_index = |x, z| (z - tile_start.1) * tile_width + x - tile_start.0;
        if let Some(surface) = coarse_terrain {
            for z in (rows.start..rows.end - 1).step_by(2) {
                for x in (columns.start..columns.end - 1).step_by(2) {
                    let patch = [(x, z), (x + 1, z), (x, z + 1), (x + 1, z + 1)];
                    if !patch.iter().all(|&(i, j)| {
                        cell(i, 0, j).is_some_and(|s| s[3] == surface)
                            && (1..ny).all(|y| cell(i, y, j).is_none())
                    }) {
                        continue;
                    }
                    for (i, j) in patch {
                        coarse[tile_index(i, j)] = true;
                    }
                    let ring = [
                        (x, z),
                        (x, z + 1),
                        (x, z + 2),
                        (x + 1, z + 2),
                        (x + 2, z + 2),
                        (x + 2, z + 1),
                        (x + 2, z),
                        (x + 1, z),
                    ]
                    .map(|(i, j)| vertex(i, 1, j));
                    for tri in [
                        [7, 0, 1],
                        [1, 2, 3],
                        [3, 4, 5],
                        [5, 6, 7],
                        [1, 3, 5],
                        [1, 5, 7],
                    ] {
                        faces.push(Face {
                            vertices: tri.map(|i| ring[i]),
                            surface,
                        });
                    }
                }
            }
        }
        for z in rows {
            for x in columns.clone() {
                for y in 0..ny {
                    let Some(surfaces) = cell(x, y, z) else {
                        continue;
                    };
                    let exposed = [
                        x == 0 || cell(x - 1, y, z).is_none(),
                        x + 1 == nx || cell(x + 1, y, z).is_none(),
                        y == 0 || cell(x, y - 1, z).is_none(),
                        y + 1 == ny || cell(x, y + 1, z).is_none(),
                        z == 0 || cell(x, y, z - 1).is_none(),
                        z + 1 == nz || cell(x, y, z + 1).is_none(),
                    ];
                    let [a, b, c, d, e, f, g, h] = [
                        vertex(x, y, z),
                        vertex(x + 1, y, z),
                        vertex(x, y + 1, z),
                        vertex(x + 1, y + 1, z),
                        vertex(x, y, z + 1),
                        vertex(x + 1, y, z + 1),
                        vertex(x, y + 1, z + 1),
                        vertex(x + 1, y + 1, z + 1),
                    ];
                    for (side, [p, q, r, s]) in [
                        [a, e, g, c],
                        [b, d, h, f],
                        [a, b, f, e],
                        [c, g, h, d],
                        [a, c, d, b],
                        [e, f, h, g],
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        if exposed[side] && !(side == 3 && y == 0 && coarse[tile_index(x, z)]) {
                            for vertices in [[p, q, r], [p, r, s]] {
                                faces.push(Face {
                                    vertices,
                                    surface: surfaces[side],
                                });
                            }
                        }
                    }
                }
            }
        }
        Ok(faces)
    }
}

/// Width and grade at a graph node. Edges interpolate these cross sections.
#[derive(Clone, Copy, Debug)]
pub struct RoadStation {
    pub center: Point,
    pub half_width: f32,
}

pub struct RoadGraph {
    stations: Vec<RoadStation>,
    edges: Vec<[usize; 2]>,
}

impl RoadGraph {
    pub fn new(stations: Vec<RoadStation>, edges: Vec<[usize; 2]>) -> Result<Self, String> {
        for (i, station) in stations.iter().enumerate() {
            if !station.center.iter().all(|v| v.is_finite())
                || !station.half_width.is_finite()
                || station.half_width <= 0.0
            {
                return Err(format!(
                    "station {i} needs a finite center and positive finite half-width"
                ));
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        for (i, &[a, b]) in edges.iter().enumerate() {
            let (Some(a_node), Some(b_node)) = (stations.get(a), stations.get(b)) else {
                return Err(format!("edge {i} references a missing station"));
            };
            let [x, _, z] = sub(b_node.center, a_node.center);
            if !(x.hypot(z).is_finite() && x.hypot(z) > 0.0) {
                return Err(format!("edge {i} needs a finite nonzero horizontal run"));
            }
            if !seen.insert([a.min(b), a.max(b)]) {
                return Err(format!("edge {i} duplicates a station pair"));
            }
        }
        Ok(Self { stations, edges })
    }

    /// Interpolate the longitudinal elevation and cross section of an edge.
    pub fn section(&self, edge: usize, t: f32) -> Option<RoadStation> {
        let &[a, b] = self.edges.get(edge)?;
        if !(0.0..=1.0).contains(&t) {
            return None;
        }
        let [a, b] = [self.stations[a], self.stations[b]];
        Some(RoadStation {
            center: std::array::from_fn(|i| a.center[i] * (1.0 - t) + b.center[i] * t),
            half_width: a.half_width * (1.0 - t) + b.half_width * t,
        })
    }

    /// Return the edges and sections whose horizontal footprint covers a point.
    /// Multiple hits are intentional at junctions and grade-separated crossings.
    pub fn sections_at(&self, x: f32, z: f32) -> impl Iterator<Item = (usize, RoadStation)> + '_ {
        self.edges
            .iter()
            .enumerate()
            .filter_map(move |(edge, &[a, b])| {
                let a = self.stations[a].center;
                let [dx, _, dz] = sub(self.stations[b].center, a);
                let length = dx.hypot(dz);
                let t = (((x - a[0]) * (dx / length) + (z - a[2]) * (dz / length)) / length)
                    .clamp(0.0, 1.0);
                let section = self.section(edge, t)?;
                ((x - section.center[0]).hypot(z - section.center[2]) <= section.half_width)
                    .then_some((edge, section))
            })
    }
}

/// Vertical bands over a caller-supplied conforming planar triangulation.
/// The plan uses shared vertex IDs, including on holes and chunk boundaries.
/// Heights are packed by vertex, with the same number of levels per vertex.
/// Equal heights in a column share one vertex, so a band can taper to zero.
pub struct ContourPrisms {
    points: Vec<Point>,
    canonical: Vec<usize>,
    triangles: Vec<[usize; 3]>,
    neighbors: Vec<[Option<usize>; 3]>,
    levels: usize,
}

impl ContourPrisms {
    pub fn new(
        plan: Vec<[f32; 2]>,
        mut triangles: Vec<[usize; 3]>,
        levels: usize,
        heights: Vec<f32>,
    ) -> Result<Self, String> {
        use std::collections::BTreeMap;

        if levels < 2 || plan.len().checked_mul(levels) != Some(heights.len()) {
            return Err("supply at least two elevations per contour vertex".into());
        }
        let mut points = Vec::with_capacity(heights.len());
        let mut canonical = Vec::with_capacity(heights.len());
        for ([x, z], ys) in plan.into_iter().zip(heights.chunks_exact(levels)) {
            if !x.is_finite()
                || !z.is_finite()
                || ys.iter().any(|v| !v.is_finite())
                || ys.windows(2).any(|p| p[0] > p[1])
            {
                return Err("contour columns must be finite with nondecreasing elevations".into());
            }
            for (i, &y) in ys.iter().enumerate() {
                let id = points.len();
                canonical.push(if i > 0 && ys[i - 1] == y {
                    canonical[id - 1]
                } else {
                    id
                });
                points.push([x, y, z]);
            }
        }
        let mut neighbors = vec![[None; 3]; triangles.len()];
        let mut edges = BTreeMap::new();
        for (i, face) in triangles.iter_mut().enumerate() {
            if face.iter().any(|&v| v >= points.len() / levels) {
                return Err(format!("invalid contour vertex in triangle {i}"));
            }
            let [a, b, c] = face.map(|v| points[v * levels]);
            let area = cross(sub(b, a), sub(c, a))[1];
            if !area.is_finite() || area == 0.0 {
                return Err(format!("degenerate contour triangle {i}"));
            }
            if area < 0.0 {
                face.swap(1, 2);
            }
            for side in 0..3 {
                let (a, b) = (face[side], face[(side + 1) % 3]);
                let entry = edges.entry([a.min(b), a.max(b)]).or_insert((i, side, a));
                let (other, back, start) = *entry;
                if other != i {
                    if neighbors[other][back].is_some() || a == start {
                        return Err("overlapping or nonmanifold contour triangles".into());
                    }
                    neighbors[other][back] = Some(i);
                    neighbors[i][side] = Some(other);
                }
            }
        }
        Ok(Self {
            points,
            canonical,
            triangles,
            neighbors,
            levels,
        })
    }

    pub fn positions(&self) -> &[Point] {
        &self.points
    }

    /// The three material IDs of each occupied prism are bottom, top and
    /// walls. Use None for air. Cells are ordered by triangle then band.
    /// Extraction consults neighbors outside the requested triangle range.
    pub fn shell(
        &self,
        cells: &[Option<[u16; 3]>],
        triangles: Range<usize>,
    ) -> Result<Vec<Face>, String> {
        let bands = self.levels - 1;
        if self.triangles.len().checked_mul(bands) != Some(cells.len())
            || triangles.start > triangles.end
            || triangles.end > self.triangles.len()
        {
            return Err("invalid contour prism occupancy or triangle range".into());
        }
        let mut faces = Vec::new();
        for i in triangles {
            let columns = self.triangles[i].map(|v| v * self.levels);
            let band_vertices = |band: usize| columns.map(|v| self.canonical[v + band]);
            let mut below = None;
            let mut above = (0..bands)
                .filter(|&band| band_vertices(band) != band_vertices(band + 1))
                .peekable();
            while let Some(band) = above.next() {
                let j = i * bands + band;
                let lower = below;
                below = cells[j];
                let Some(ids) = cells[j] else { continue };
                let low = band_vertices(band);
                let high = band_vertices(band + 1);
                let mut emit = |[a, b, c]: [usize; 3], surface| {
                    if a != b && b != c && c != a {
                        faces.push(Face {
                            vertices: [a, b, c],
                            surface,
                        });
                    }
                };
                if lower.is_none() {
                    emit([low[0], low[2], low[1]], ids[0]);
                }
                if !above
                    .peek()
                    .is_some_and(|&band| cells[i * bands + band].is_some())
                {
                    emit(high, ids[1]);
                }
                for side in 0..3 {
                    if self.neighbors[i][side].is_some_and(|n| cells[n * bands + band].is_some()) {
                        continue;
                    }
                    let b = (side + 1) % 3;
                    emit([high[b], high[side], low[side]], ids[2]);
                    emit([high[b], low[side], low[b]], ids[2]);
                }
            }
        }
        Ok(faces)
    }

    pub fn audit(&self, faces: &[Face]) -> ShellAudit {
        audit_shell(&self.points, faces)
    }

    /// Probe the emitted boundary along a segment, independently of topology.
    pub fn first_hit(&self, faces: &[Face], from: Point, to: Point) -> Option<f32> {
        first_hit(&self.points, faces, from, to)
    }
}

/// Defects in the assembled, capped boundary. Lattice positions have canonical
/// IDs by construction, including where extraction chunks meet.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ShellAudit {
    pub degenerate_faces: usize,
    pub duplicate_faces: usize,
    pub open_edges: usize,
    pub nonmanifold_edges: usize,
    pub unoriented_edges: usize,
    pub nonmanifold_vertices: usize,
}

impl Lattice {
    pub fn audit(&self, faces: &[Face]) -> ShellAudit {
        audit_shell(&self.positions, faces)
    }
}

fn audit_shell(positions: &[Point], faces: &[Face]) -> ShellAudit {
    use std::collections::{BTreeMap, BTreeSet};

    let mut audit = ShellAudit::default();
    let mut triangles = BTreeSet::new();
    let mut edges = BTreeMap::<_, (usize, i32)>::new();
    let mut links = BTreeMap::<usize, BTreeMap<usize, Vec<usize>>>::new();
    for &Face {
        vertices: [a, b, c],
        ..
    } in faces
    {
        let (Some(&p), Some(&q), Some(&r)) = (positions.get(a), positions.get(b), positions.get(c))
        else {
            audit.degenerate_faces += 1;
            continue;
        };
        let area = cross(sub(q, p), sub(r, p));
        if !area.iter().all(|v| v.is_finite()) || area == [0.0; 3] {
            audit.degenerate_faces += 1;
            continue;
        }
        let mut key = [a, b, c];
        key.sort_unstable();
        if !triangles.insert(key) {
            audit.duplicate_faces += 1;
        }
        for (v, p, q) in [(a, b, c), (b, c, a), (c, a, b)] {
            let edge = edges.entry([v.min(p), v.max(p)]).or_default();
            edge.0 += 1;
            edge.1 += if v < p { 1 } else { -1 };
            let link = links.entry(v).or_default();
            link.entry(p).or_default().push(q);
            link.entry(q).or_default().push(p);
        }
    }
    for (count, orientation) in edges.into_values() {
        audit.open_edges += usize::from(count == 1);
        audit.nonmanifold_edges += usize::from(count > 2);
        audit.unoriented_edges += usize::from(count == 2 && orientation != 0);
    }
    for link in links.into_values() {
        let start = *link
            .keys()
            .next()
            .expect("a triangle contributes two neighbors");
        let mut visited = BTreeSet::new();
        let mut pending = vec![start];
        while let Some(node) = pending.pop() {
            if visited.insert(node) {
                pending.extend(link[&node].iter().copied());
            }
        }
        audit.nonmanifold_vertices += usize::from(
            visited.len() != link.len() || link.values().any(|neighbors| neighbors.len() != 2),
        );
    }
    audit
}

impl Lattice {
    /// First intersection distance along a finite, two-sided segment, as a
    /// fraction in 0..=1. A probe consumes the extracted triangles directly.
    pub fn first_hit(&self, faces: &[Face], from: Point, to: Point) -> Option<f32> {
        first_hit(&self.positions, faces, from, to)
    }
}

fn first_hit(points: &[Point], faces: &[Face], from: Point, to: Point) -> Option<f32> {
    let direction = sub(to, from);
    faces
        .iter()
        .filter_map(|face| {
            let [a, b, c] = face.vertices.map(|i| points[i]);
            let (ab, ac) = (sub(b, a), sub(c, a));
            let h = cross(direction, ac);
            let det = dot(ab, h);
            if det.abs() < 1e-7 {
                return None;
            }
            let s = sub(from, a);
            let u = dot(s, h) / det;
            let q = cross(s, ab);
            let v = dot(direction, q) / det;
            let t = dot(ac, q) / det;
            (u >= -1e-6 && v >= -1e-6 && u + v <= 1.0 + 1e-6 && (0.0..=1.0).contains(&t))
                .then_some(t)
        })
        .min_by(f32::total_cmp)
}

fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}

fn dot(a: Point, b: Point) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod contour_tests {
    use super::*;

    #[test]
    fn adjoining_columns_preserve_a_crease_and_remove_the_shared_wall() {
        let a = [[0., 0., -1., 1.], [1., 0., -1., 2.], [0., 1., -1., 2.]];
        let b = [a[1], a[2], [1., 1., -1., 1.]];
        let (p, faces, surfaces) = union_triangle_columns(vec![a, b], [0, 2, 1]).unwrap();
        assert!(!faces.is_empty());
        let mut top_area = 0.0;
        for (f, material) in faces.iter().zip(surfaces) {
            let tri = f.map(|i| p[i]);
            if material == 1 {
                assert!(!tri.iter().all(|v| (v[0] + v[2] - 1.0).abs() < 1e-8));
            }
            if material == 2 {
                let [a, b, c] = tri;
                let x = (a[0] + b[0] + c[0]) / 3.0;
                let z = (a[2] + b[2] + c[2]) / 3.0;
                let y = (a[1] + b[1] + c[1]) / 3.0;
                assert!((y - (2.0 - (x + z - 1.0).abs())).abs() < 1e-8);
                top_area +=
                    ((b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2])).abs() / 2.0;
            }
        }
        assert!((top_area - 1.0).abs() < 1e-8);
    }

    #[test]
    fn union_removes_internal_faces_and_keeps_source_surfaces() {
        let slab = |x: f32, surface| {
            let geometry = ContourPrisms::new(
                vec![[x, 0.], [x, 1.], [x + 1., 0.], [x + 1., 1.]],
                vec![[0, 1, 2], [1, 3, 2]],
                2,
                [0., 1.].repeat(4),
            )
            .unwrap();
            let shell = geometry.shell(&[Some([surface; 3]); 2], 0..2).unwrap();
            (
                geometry
                    .positions()
                    .iter()
                    .map(|p| p.map(f64::from))
                    .collect(),
                shell.iter().map(|f| f.vertices).collect(),
                shell.iter().map(|f| f.surface).collect(),
            )
        };
        let (points, faces, materials) =
            union_solid_shells(vec![slab(0., 7), slab(0.5, 9)]).unwrap();
        let points: Vec<_> = points.iter().map(|p| p.map(|x| x as f32)).collect();
        let faces: Vec<_> = faces
            .into_iter()
            .zip(materials)
            .map(|(vertices, surface)| Face { vertices, surface })
            .collect();
        assert_eq!(audit_shell(&points, &faces), ShellAudit::default());
        assert!(faces.iter().any(|f| f.surface == 7));
        assert!(faces.iter().any(|f| f.surface == 9));
        assert_eq!(
            first_hit(&points, &faces, [0.25, 0.5, 0.5], [1.25, 0.5, 0.5]),
            None
        );
        assert!(first_hit(&points, &faces, [-1., 0.5, 0.5], [0.25, 0.5, 0.5]).is_some());
    }

    #[test]
    fn curved_bore_is_closed_and_open_to_travel_across_chunks() {
        let plan = vec![[0., -1.], [0., 1.], [2., 0.], [2., 3.], [4., 1.], [4., 3.]];
        let heights = plan
            .iter()
            .flat_map(|[x, _]| [-1., 0., 3., 4.].map(|y| y + x / 8.))
            .collect();
        let geometry = ContourPrisms::new(
            plan,
            vec![[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]],
            4,
            heights,
        )
        .unwrap();
        let solid = Some([1, 2, 3]);
        let mut cells = [solid, None, solid].repeat(4);
        let faces = geometry.shell(&cells, 0..4).unwrap();
        let mut chunks = geometry.shell(&cells, 0..2).unwrap();
        assert!(geometry.audit(&chunks).open_edges > 0);
        chunks.extend(geometry.shell(&cells, 2..4).unwrap());
        assert_eq!(faces, chunks);
        assert_eq!(geometry.audit(&faces), ShellAudit::default());
        let points = [[-0.1, 1., 0.], [2., 1.25, 1.5], [4.1, 1.5, 2.]];
        for pair in points.windows(2) {
            assert_eq!(geometry.first_hit(&faces, pair[0], pair[1]), None);
            assert_eq!(geometry.first_hit(&faces, pair[1], pair[0]), None);
        }
        cells[1] = solid;
        let blocked = geometry.shell(&cells, 0..4).unwrap();
        assert!(geometry.first_hit(&blocked, points[0], points[1]).is_some());
        // A single plug contacting both floor and roof at a boundary is
        // still a valid solid and does not imply a navigable passage.
        assert_eq!(geometry.audit(&blocked), ShellAudit::default());
    }

    #[test]
    fn taper_shares_vertices_where_the_two_surfaces_meet() {
        let geometry = ContourPrisms::new(
            vec![[0., 0.], [0., 1.], [1., 0.], [1., 1.]],
            vec![[0, 1, 2], [1, 3, 2]],
            2,
            vec![0., 0., 0., 0., 0., 1., 0., 1.],
        )
        .unwrap();
        let cells = [Some([1, 2, 3]); 2];
        let first = geometry.shell(&cells, 0..1).unwrap();
        let second = geometry.shell(&cells, 1..2).unwrap();
        let faces = [first, second].concat();
        assert_eq!(geometry.audit(&faces), ShellAudit::default());
        assert_eq!(faces.len(), 8);
        assert!(faces.iter().all(|face| {
            face.vertices
                .iter()
                .any(|&v| geometry.positions()[v][0] != 0.)
        }));
        assert!(geometry
            .first_hit(&faces, [0.5, 2., 0.5], [0.5, 0.25, 0.5])
            .is_some());
    }

    #[test]
    fn collapsed_air_band_does_not_add_internal_caps() {
        let geometry = ContourPrisms::new(
            vec![[0., 0.], [0., 1.], [1., 0.]],
            vec![[0, 1, 2]],
            4,
            [0., 1., 1., 2.].repeat(3),
        )
        .unwrap();
        let faces = geometry
            .shell(&[Some([1, 4, 3]), None, Some([4, 2, 3])], 0..1)
            .unwrap();
        assert_eq!(geometry.audit(&faces), ShellAudit::default());
        assert!(faces.iter().all(|f| f.surface != 4));
    }

    #[test]
    fn duplicate_plan_triangles_are_rejected() {
        assert!(ContourPrisms::new(
            vec![[0., 0.], [0., 1.], [1., 0.]],
            vec![[0, 1, 2], [2, 1, 0]],
            2,
            vec![0., 1., 0., 1., 0., 1.]
        )
        .is_err());
    }
}
