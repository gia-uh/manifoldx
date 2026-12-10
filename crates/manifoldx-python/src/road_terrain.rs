use manifoldx_core::road_terrain::{
    union_solid_shells, union_triangle_columns, ContourPrisms, Point, SolidMesh, TriangleColumn,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Shell = (Vec<Point>, Vec<[usize; 3]>, Vec<u16>);

#[pyfunction]
fn contour_prism_shell(
    py: Python<'_>,
    plan: Vec<[f32; 2]>,
    triangles: Vec<[usize; 3]>,
    levels: usize,
    heights: Vec<f32>,
    occupancy: Vec<Option<[u16; 3]>>,
) -> PyResult<Shell> {
    let count = triangles.len();
    py.detach(move || {
        let mesh = ContourPrisms::new(plan, triangles, levels, heights)?;
        let faces = mesh.shell(&occupancy, 0..count)?;
        let (indices, materials) = faces.into_iter().map(|f| (f.vertices, f.surface)).unzip();
        Ok((mesh.positions().to_vec(), indices, materials))
    })
    .map_err(PyValueError::new_err::<String>)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(contour_prism_shell, m)?)?;
    m.add_function(wrap_pyfunction!(contour_solid_union, m)?)?;
    m.add_function(wrap_pyfunction!(contour_column_union, m)?)?;
    Ok(())
}

#[pyfunction]
fn contour_solid_union(py: Python<'_>, solids: Vec<SolidMesh>) -> PyResult<SolidMesh> {
    py.detach(move || union_solid_shells(solids))
        .map_err(PyValueError::new_err::<String>)
}

#[pyfunction]
fn contour_column_union(
    py: Python<'_>,
    columns: Vec<TriangleColumn>,
    surfaces: [u16; 3],
) -> PyResult<SolidMesh> {
    py.detach(move || union_triangle_columns(columns, surfaces))
        .map_err(PyValueError::new_err::<String>)
}
