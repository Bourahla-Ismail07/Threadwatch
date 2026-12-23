//! Interactive menus (cliclack). They run only in a terminal, only for parameters not given as flags and only
//! BEFORE a run starts. The pure rules (choices, validation) are separate functions so tests can reach them.
pub mod datasets;
pub mod last;
pub mod params;

use crate::error::TwError;

/// Esc / Ctrl-C in a menu comes back as an Interrupted io error: exit 130, nothing started.
pub fn cancelled<T>(r: std::io::Result<T>) -> Result<T, TwError> {
    r.map_err(TwError::from)
}
