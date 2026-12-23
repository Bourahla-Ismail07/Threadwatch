//! Choices and validation rules for the menus.
use crate::modes::Kind;

#[derive(Debug, Clone, PartialEq)]
pub enum Check {
    Ok,
    Confirm(String),
    Error(String),
}

pub const DETECTORS: [(&str, &str, &str); 4] = [
    ("zscore", "Rolling z-score", "C, OpenMP"),
    ("mad", "Rolling MAD", "C, OpenMP"),
    ("kmeans", "K-Means distance", "C, OpenMP"),
    ("iforest", "Isolation Forest", "C features + scikit-learn"),
];

pub const MODES: [(&str, &str, &str); 5] = [
    ("py-seq", "PY-SEQ", "Python baseline"),
    ("c1", "C-1", "C, 1 thread (reference T1)"),
    ("omp", "OMP-p", "OpenMP threads"),
    ("mpi", "MPI-q", "MPI processes"),
    ("hyb", "HYB-q×p", "MPI + OpenMP"),
];

/// 1, 2, 4, 8 ... up to the logical count, plus the physical and logical counts themselves.
pub fn thread_choices(physical: u32, logical: u32) -> Vec<u32> {
    let mut v: Vec<u32> = std::iter::successors(Some(1u32), |x| x.checked_mul(2)).take_while(|x| *x <= logical).collect();
    v.push(physical.min(logical));
    v.push(logical);
    v.sort_unstable();
    v.dedup();
    v
}

pub fn rank_choices(logical: u32) -> Vec<u32> {
    let mut v: Vec<u32> = std::iter::successors(Some(2u32), |x| x.checked_mul(2)).take_while(|x| *x <= logical).collect();
    if v.is_empty() {
        v.push(2);
    }
    v
}

pub fn check_threads(p: u32, logical: u32) -> Check {
    if p < 1 {
        Check::Error("threads must be at least 1".into())
    } else if p > logical {
        Check::Confirm(format!("{p} threads is more than the {logical} logical cores (oversubscription). Continue?"))
    } else {
        Check::Ok
    }
}

pub fn check_ranks(q: u32, p: u32, logical: u32) -> Check {
    if q < 1 {
        Check::Error("ranks must be at least 1".into())
    } else if q * p > logical {
        Check::Confirm(format!("ranks x threads = {} is more than the {logical} logical cores (oversubscription). Continue?", q * p))
    } else {
        Check::Ok
    }
}

pub fn check_window(w: u32, s: u32, n: u64) -> Result<(), String> {
    if w < 2 {
        Err("window must be at least 2".into())
    } else if s < 1 {
        Err("stride must be at least 1".into())
    } else if u64::from(w) > n {
        Err(format!("window {w} is longer than the series ({n} samples)"))
    } else {
        Ok(())
    }
}

/// PY-SEQ and Isolation Forest above the cap (default 2M samples) ask for confirmation.
pub fn check_slow(detector: &str, kind: Kind, n: u64, cap: u64) -> Check {
    if n <= cap {
        return Check::Ok;
    }
    if kind == Kind::PySeq {
        Check::Confirm(format!("PY-SEQ on {n} samples can take very long (cap {cap}). Continue?"))
    } else if detector == "iforest" {
        Check::Confirm(format!("Isolation Forest on {n} samples is slow (cap {cap}). Continue?"))
    } else {
        Check::Ok
    }
}

/// Detector/mode pairs the runner refuses; asking early beats a failed start.
pub fn check_combo(detector: &str, kind: Kind) -> Result<(), String> {
    match (detector, kind) {
        ("iforest", Kind::PySeq | Kind::Mpi | Kind::Hyb) => Err("Isolation Forest runs as C-1 or OMP-p (scikit-learn is not distributed over MPI ranks)".into()),
        ("kmeans", Kind::PySeq) => Err("K-Means has no PY-SEQ run in the live tools (use zscore or mad)".into()),
        _ => Ok(()),
    }
}
