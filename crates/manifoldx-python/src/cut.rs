//! Private binding for the native quadtree cut selection.
//!
//! A caller supplies the immutable tree once, then selects cuts and plans
//! coverage using the frame's selected, drawable and previously drawn nodes.

use std::collections::BTreeSet;
use std::slice;
use std::sync::Mutex;

use manifoldx_core::streaming::coverage;
use manifoldx_core::streaming::cut::{Camera, Node, Rules, Selector, Tree};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

type NodeKey = (u32, u32, u32);
type CoverageKeys = (Vec<NodeKey>, Vec<NodeKey>, Vec<NodeKey>);

fn keys(arg: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    if let Ok(buffer) = arg.extract::<PyBuffer<u64>>() {
        return buffer.to_vec(arg.py());
    }
    arg.extract::<Vec<u64>>()
}

fn packed(cut: &BTreeSet<Node>) -> Vec<u32> {
    let mut values = Vec::with_capacity(cut.len() * 3);
    for node in cut {
        values.extend_from_slice(&[node.level, node.a, node.b]);
    }
    values
}

fn bytes(py: Python<'_>, values: &[u32]) -> Py<PyBytes> {
    // SAFETY: every `u32` is valid bytes, and the slice lives through the copy
    // `PyBytes` makes on construction.
    let raw = unsafe { slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4) };
    PyBytes::new(py, raw).unbind()
}

/// A native cut selector over an immutable tree.
#[pyclass(name = "_CutSelector", module = "manifoldx._core_native")]
pub(crate) struct PyCutSelector {
    inner: Mutex<Selector>,
}

fn finite(name: &str, value: f64) -> PyResult<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!("{name} must be finite")))
    }
}

#[pymethods]
impl PyCutSelector {
    fn plan_coverage(
        &self,
        selected: Vec<NodeKey>,
        drawable: Vec<NodeKey>,
        drawn: Vec<NodeKey>,
        x: f64,
        z: f64,
        root_fallback: bool,
    ) -> CoverageKeys {
        let nodes = |keys: Vec<NodeKey>| {
            keys.into_iter()
                .map(|(level, a, b)| Node::new(level, a, b))
                .collect::<Vec<_>>()
        };
        let selector = self.inner.lock().unwrap();
        let coverage = coverage::plan(
            selector.tree(),
            &nodes(selected),
            &nodes(drawable),
            &nodes(drawn),
            x,
            z,
            root_fallback,
        );
        let keys = |nodes: Vec<Node>| nodes.into_iter().map(Node::tuple).collect();
        (
            keys(coverage.show),
            keys(coverage.wanted),
            keys(coverage.parked),
        )
    }

    /// Build a selector from the tree's geometry and its existing nodes.
    ///
    /// `exists_keys` is a flat `uint64` array of `(a << 32) | b` keys, grouped
    /// by level in `exists_offsets` (`levels + 2` offsets, the last equal to the
    /// array's length). `error` holds one non-negative finite error per level.
    #[new]
    #[pyo3(signature = (levels, cell, origin_x, origin_z, exists_keys, exists_offsets, error, move_distance))]
    fn new(
        levels: u32,
        cell: f64,
        origin_x: i64,
        origin_z: i64,
        exists_keys: &Bound<'_, PyAny>,
        exists_offsets: Vec<usize>,
        error: Vec<f64>,
        move_distance: f64,
    ) -> PyResult<Self> {
        if !move_distance.is_finite() || move_distance < 0.0 {
            return Err(PyValueError::new_err(
                "move_distance must be finite and non-negative",
            ));
        }
        let expected = levels as usize + 2;
        if exists_offsets.len() != expected {
            return Err(PyValueError::new_err(format!(
                "expected {expected} existence offsets, got {}",
                exists_offsets.len()
            )));
        }
        if exists_offsets.first() != Some(&0) {
            return Err(PyValueError::new_err(
                "the first existence offset must be 0",
            ));
        }
        if exists_offsets.windows(2).any(|pair| pair[0] > pair[1]) {
            return Err(PyValueError::new_err(
                "existence offsets must be non-decreasing",
            ));
        }
        let all_keys = keys(exists_keys)?;
        if exists_offsets.last().copied() != Some(all_keys.len()) {
            return Err(PyValueError::new_err(
                "the last existence offset must equal the key count",
            ));
        }
        let levels_of_keys = exists_offsets
            .windows(2)
            .map(|pair| all_keys[pair[0]..pair[1]].to_vec())
            .collect();
        let tree = Tree::new(levels, cell, [origin_x, origin_z], levels_of_keys, error)
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: Mutex::new(Selector::new(tree, move_distance)),
        })
    }

    /// Refine the cut for one camera. Returns the cut as packed `u32` triples.
    ///
    /// `budget_ms` spreads one pass over frames: a call checks at least 16
    /// nodes and then stops once the budget is spent, carrying the rest of the
    /// queue to the next call. The first call is always unbudgeted, and `None`
    /// refines every pass to a fixed point, as the Python streamer does.
    #[pyo3(signature = (x, z, height, fov, far, viewport, tau, merge, budget_ms=None))]
    fn select(
        &self,
        py: Python<'_>,
        x: f64,
        z: f64,
        height: f64,
        fov: f64,
        far: f64,
        viewport: f64,
        tau: f64,
        merge: f64,
        budget_ms: Option<f64>,
    ) -> PyResult<Py<PyBytes>> {
        for (name, value) in [
            ("x", x),
            ("z", z),
            ("height", height),
            ("fov", fov),
            ("far", far),
            ("viewport", viewport),
            ("tau", tau),
            ("merge", merge),
        ] {
            finite(name, value)?;
        }
        if !(0.0 < fov && fov < 180.0) || viewport <= 0.0 || tau <= 0.0 || merge < 1.0 {
            return Err(PyValueError::new_err(
                "fov must be in (0, 180), viewport and tau positive, and merge at least 1",
            ));
        }
        let budget_ns = match budget_ms {
            Some(value) => {
                if !value.is_finite() || value < 0.0 {
                    return Err(PyValueError::new_err(
                        "budget_ms must be finite and non-negative",
                    ));
                }
                Some((value * 1e6).round().min(u64::MAX as f64) as u64)
            }
            None => None,
        };
        let camera = Camera {
            x,
            z,
            height,
            fov,
            far,
            viewport,
        };
        let rules = Rules { tau, merge };
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("cut selector lock was poisoned"))?;
        let cut = inner.select_budgeted(camera, rules, budget_ns);
        Ok(bytes(py, &packed(cut)))
    }

    /// The current cut without moving the camera.
    fn nodes(&self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("cut selector lock was poisoned"))?;
        Ok(bytes(py, &packed(inner.cut())))
    }

    /// Nanoseconds the last `select` spent in the refinement loop.
    #[getter]
    fn last_nanos(&self) -> PyResult<u64> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("cut selector lock was poisoned"))?;
        Ok(inner.last_nanos())
    }

    /// Whether the last call left a pass unfinished.
    #[getter]
    fn pass_started(&self) -> PyResult<bool> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("cut selector lock was poisoned"))?;
        Ok(inner.pass_started())
    }

    /// Nodes the last `select` checked.
    #[getter]
    fn last_checked(&self) -> PyResult<usize> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("cut selector lock was poisoned"))?;
        Ok(inner.last_checked())
    }

    /// Whether the last `select` stopped because its budget ran out.
    #[getter]
    fn budget_exhausted(&self) -> PyResult<bool> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("cut selector lock was poisoned"))?;
        Ok(inner.budget_exhausted())
    }

    /// The tree's deepest level.
    #[getter]
    fn levels(&self) -> PyResult<u32> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("cut selector lock was poisoned"))?;
        Ok(inner.tree().levels())
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCutSelector>()?;
    Ok(())
}
