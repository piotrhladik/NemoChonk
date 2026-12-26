use thiserror::Error;

#[derive(Debug, Error)]
pub enum HarnessError {
    #[error("HIP error ({code}): {message}")]
    Hip { code: i32, message: String },
    #[error("CPU feature missing: {0}")]
    MissingCpuFeature(&'static str),
    #[error("Numerical verification failed for {name}: max_abs_err={err:.6e} >= tol={tol:.6e}")]
    NumericalMismatch {
        name: &'static str,
        err: f32,
        tol: f32,
    },
    #[error("Invalid input: {0}")]
    InvalidInput(String),
}
