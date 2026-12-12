//! Private binding for validated kernel IR and the v1 dispatch arguments.
use super::*;
use manifoldx_core::kernel::{Program, Word, MAX_CODE};
use pyo3::types::PyList;

#[pyclass(frozen, name = "_KernelProgram")]
pub(crate) struct KernelProgram(pub Arc<Program>);

#[pymethods]
impl KernelProgram {
    #[new]
    #[pyo3(signature = (version, name, component, width, words, entity=None))]
    fn new(
        version: u32,
        name: String,
        component: String,
        width: usize,
        words: &Bound<'_, PyList>,
        entity: Option<(u32, u64)>,
    ) -> PyResult<Self> {
        if words.len() > MAX_CODE {
            return Err(PyValueError::new_err("kernel code exceeds limits"));
        }
        let words = words.extract::<Vec<Word>>()?;
        let entity =
            entity.map(|(slot, generation)| manifoldx_core::ecs::EntityId::new(slot, generation));
        Program::decode_bound(version, name, component, width, words, entity)
            .map(|program| Self(Arc::new(program)))
            .map_err(PyValueError::new_err)
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<KernelProgram>()?;
    module.add_class::<RigidProgram>()?;
    module.add_class::<SelectionProgram>()
}

#[pyclass(frozen, name = "_SelectionProgram")]
pub(crate) struct SelectionProgram(pub Arc<manifoldx_core::selection::Program>);

type Query = (
    usize,
    Vec<(usize, usize, String, (Option<f32>, Option<u32>))>,
);

#[pymethods]
impl SelectionProgram {
    #[new]
    fn new(
        queries: Vec<Query>,
        code: Vec<manifoldx_core::selection::Word>,
        requirements: Vec<(usize, usize, String)>,
    ) -> PyResult<Self> {
        let queries = queries
            .into_iter()
            .map(|(column, predicates)| super::frames::selection(column, predicates))
            .collect::<PyResult<_>>()?;
        let program = manifoldx_core::selection::Program::decode(queries, code, requirements)
            .map_err(PyValueError::new_err)?;
        Ok(Self(Arc::new(program)))
    }
}

#[pyclass(frozen, name = "_RigidProgram")]
pub(crate) struct RigidProgram {
    pub columns: [usize; 3],
    pub gravity: [f64; 3],
    pub dt: f64,
}

#[pymethods]
impl RigidProgram {
    #[new]
    fn new(
        transform: usize,
        body: usize,
        collider: usize,
        gravity: [f64; 3],
        dt: f64,
    ) -> PyResult<Self> {
        let columns = [transform, body, collider];
        manifoldx_core::rigid::scene::RigidScene::new(columns, gravity, dt)
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            columns,
            gravity,
            dt,
        })
    }
}
