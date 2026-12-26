#[pyo3::pymodule]
mod pyrs_template {
    use pyo3::prelude::*;

    #[pyfunction]
    fn _pyrs_healthcheck(py: Python<'_>) -> PyResult<bool> {
        py.detach(|| Ok(true))
    }
}
