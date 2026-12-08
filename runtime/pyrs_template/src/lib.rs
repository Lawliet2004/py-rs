#[pyo3::pymodule]
mod pyrs_template {
    use pyo3::prelude::*;

    #[pyfunction]
    fn _pyrs_healthcheck() -> PyResult<bool> {
        Ok(true)
    }
}
