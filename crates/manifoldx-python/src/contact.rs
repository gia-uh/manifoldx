use std::collections::HashMap;
use std::sync::Arc;

use manifoldx_core::contact::{
    ContactFeed, ContactRules, ContactSnapshot, ContactTile, GroundGrid, GroundWindow,
    HeightTriangle, TileKey, Uncovered,
};
use manifoldx_core::vehicles::terrain::Obstacle;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;

#[pyclass(name = "_ContactTile", module = "manifoldx._core_native", frozen)]
pub struct PyContactTile(Arc<ContactTile>);

type ObstacleInput = ([[f64; 2]; 2], [f64; 2], f64);

#[pymethods]
impl PyContactTile {
    #[new]
    #[pyo3(signature = (offset, shape, samples, roads, roofs, obstacles=None))]
    fn new(
        offset: [usize; 2],
        shape: [usize; 2],
        samples: Vec<f32>,
        roads: Vec<[f64; 10]>,
        roofs: Vec<[f64; 10]>,
        obstacles: Option<Vec<ObstacleInput>>,
    ) -> PyResult<Self> {
        let ground = GroundWindow::new(offset, shape, samples)
            .ok_or_else(|| PyValueError::new_err("invalid contact ground window"))?;
        let triangles = |rows: Vec<[f64; 10]>| {
            rows.into_iter()
                .map(
                    |[x, z, ux, uz, vx, vz, area, base, uy, vy]| HeightTriangle {
                        origin: [x, z],
                        u: [ux, uz],
                        v: [vx, vz],
                        area,
                        base,
                        rise: [uy, vy],
                    },
                )
                .collect()
        };
        let obstacles = obstacles
            .unwrap_or_default()
            .into_iter()
            .map(|(ends, y, strength)| {
                if ends
                    .iter()
                    .flatten()
                    .chain(&y)
                    .any(|value| !value.is_finite())
                    || ends[0] == ends[1]
                    || y[0] >= y[1]
                    || !strength.is_finite()
                    || !(0.0..=1.0).contains(&strength)
                {
                    return Err(PyValueError::new_err("invalid contact obstacle"));
                }
                Ok(Obstacle { ends, y, strength })
            })
            .collect::<PyResult<_>>()?;
        Ok(Self(Arc::new(ContactTile {
            ground,
            roads: triangles(roads),
            roofs: triangles(roofs),
            obstacles,
        })))
    }
}

#[pyclass(name = "_ContactSnapshot", module = "manifoldx._core_native", frozen)]
pub struct PyContactSnapshot(pub(crate) Arc<ContactSnapshot>);

fn uncovered(_: Uncovered) -> PyErr {
    PyKeyError::new_err("outside resident contact coverage")
}

#[pymethods]
impl PyContactSnapshot {
    #[new]
    fn new(
        grid: ([f64; 2], f64, [usize; 2]),
        rules: (f64, f64, f64, f64),
        tiles: HashMap<TileKey, Py<PyContactTile>>,
    ) -> PyResult<Self> {
        let (origin, step, shape) = grid;
        let (tile_size, edge_epsilon, bank_clearance, roof_range) = rules;
        if !step.is_finite()
            || step <= 0.0
            || shape.contains(&0)
            || !tile_size.is_finite()
            || tile_size <= 0.0
        {
            return Err(PyValueError::new_err("invalid contact grid"));
        }
        let tiles = tiles
            .into_iter()
            .map(|(key, tile)| (key, tile.get().0.clone()))
            .collect();
        Ok(Self(Arc::new(ContactSnapshot::new(
            GroundGrid {
                origin,
                step,
                shape,
            },
            ContactRules {
                tile_size,
                edge_epsilon,
                bank_clearance,
                roof_range,
            },
            tiles,
        ))))
    }

    fn covers(&self, x: f64, z: f64, radius: f64) -> bool {
        self.0.covers(x, z, radius)
    }

    #[pyo3(signature = (x, z, near=None))]
    fn height(&self, py: Python<'_>, x: f64, z: f64, near: Option<f64>) -> PyResult<f64> {
        py.detach(|| self.0.height(x, z, near)).map_err(uncovered)
    }

    fn heights(&self, py: Python<'_>, points: Vec<(f64, f64, Option<f64>)>) -> PyResult<Vec<f64>> {
        py.detach(|| {
            points
                .into_iter()
                .map(|(x, z, near)| self.0.height(x, z, near))
                .collect::<Result<_, _>>()
        })
        .map_err(uncovered)
    }

    fn roof(&self, py: Python<'_>, x: f64, z: f64, above: f64) -> PyResult<Option<f64>> {
        py.detach(|| self.0.roof(x, z, above)).map_err(uncovered)
    }
}

#[pyclass(name = "_ContactFeed", module = "manifoldx._core_native", frozen)]
pub struct PyContactFeed(pub(crate) Arc<ContactFeed>);

#[pymethods]
impl PyContactFeed {
    #[new]
    fn new() -> Self {
        Self(Arc::new(ContactFeed::default()))
    }

    fn publish(&self, py: Python<'_>, version: u64, snapshot: &PyContactSnapshot) -> bool {
        py.detach(|| self.0.publish(version, Arc::clone(&snapshot.0)))
    }
}
