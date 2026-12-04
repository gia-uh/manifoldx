//! Private binding for validated kernel IR and the v1 dispatch arguments.
use super::*;
use manifoldx_core::kernel::{MAX_CODE, Program, Word};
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
    module.add_class::<KernelProgram>()
}
