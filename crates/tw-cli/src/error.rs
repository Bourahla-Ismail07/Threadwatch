use std::fmt;

/// Exit codes: 0 success, 1 a step failed, 2 usage error or missing flags, 130 cancelled.
#[derive(Debug)]
pub enum TwError {
    Failed(String),
    Usage(String),
    Cancelled,
}

impl TwError {
    pub fn code(&self) -> i32 {
        match self {
            TwError::Failed(_) => 1,
            TwError::Usage(_) => 2,
            TwError::Cancelled => 130,
        }
    }
}

impl fmt::Display for TwError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TwError::Failed(m) | TwError::Usage(m) => write!(f, "{m}"),
            TwError::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for TwError {}

impl From<std::io::Error> for TwError {
    fn from(e: std::io::Error) -> Self {
        if e.kind() == std::io::ErrorKind::Interrupted {
            TwError::Cancelled
        } else {
            TwError::Failed(e.to_string())
        }
    }
}

impl From<anyhow::Error> for TwError {
    fn from(e: anyhow::Error) -> Self {
        TwError::Failed(format!("{e:#}"))
    }
}

pub type TwResult<T> = Result<T, TwError>;
