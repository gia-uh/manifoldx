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
                        if exposed[side] {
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
