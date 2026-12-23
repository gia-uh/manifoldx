mod audio;
mod contact;
mod display;
mod jit;
mod overlay;
mod plan;
mod renderer;
mod runtime;
mod scheduler;
mod ui;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Limit a scalar to the inclusive interval [lower, upper].
#[pyfunction]
fn clamp(value: f64, lower: f64, upper: f64) -> PyResult<f64> {
    if lower.is_nan() || upper.is_nan() || lower > upper {
        return Err(PyValueError::new_err("expected lower <= upper"));
    }
    Ok(value.clamp(lower, upper))
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<runtime::Runtime>()?;
    module.add_function(wrap_pyfunction!(clamp, module)?)
}
