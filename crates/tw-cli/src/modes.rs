//! Execution modes: tokens (`omp4`, `hyb2x2`), labels (`OMP-4`, `HYB-2×2`), markers and the lane blocks.
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    PySeq,
    C1,
    Omp,
    Mpi,
    Hyb,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mode {
    pub kind: Kind,
    pub ranks: u32,
    pub threads: u32,
}

impl Mode {
    pub fn py_seq() -> Mode { Mode { kind: Kind::PySeq, ranks: 1, threads: 1 } }
    pub fn c1() -> Mode { Mode { kind: Kind::C1, ranks: 1, threads: 1 } }
    pub fn omp(p: u32) -> Mode { Mode { kind: Kind::Omp, ranks: 1, threads: p } }
    pub fn mpi(q: u32) -> Mode { Mode { kind: Kind::Mpi, ranks: q, threads: 1 } }
    pub fn hyb(q: u32, p: u32) -> Mode { Mode { kind: Kind::Hyb, ranks: q, threads: p } }

    /// Accepts `py-seq`, `c1`, `c-1`, `omp`, `omp4`, `OMP-4`, `mpi4`, `hyb2x2`, `HYB-2×2`.
    pub fn parse(token: &str, default_threads: u32, default_ranks: u32) -> Result<Mode, String> {
        let t = token.trim().to_lowercase().replace('×', "x").replace(['-', '_'], "");
        let num = |s: &str| -> Result<Option<u32>, String> {
            if s.is_empty() { Ok(None) } else { s.parse::<u32>().map(Some).map_err(|_| format!("bad number in mode '{token}'")) }
        };
        let m = if t == "pyseq" || t == "py" {
            Mode::py_seq()
        } else if t == "c1" {
            Mode::c1()
        } else if let Some(r) = t.strip_prefix("omp") {
            Mode::omp(num(r)?.unwrap_or(default_threads))
        } else if let Some(r) = t.strip_prefix("mpi") {
            Mode::mpi(num(r)?.unwrap_or(default_ranks.max(2)))
        } else if let Some(r) = t.strip_prefix("hyb") {
            match r.split_once('x') {
                Some((q, p)) => Mode::hyb(num(q)?.ok_or("hyb needs qxp")?, num(p)?.ok_or("hyb needs qxp")?),
                None => Mode::hyb(default_ranks.max(2), default_threads.max(2)),
            }
        } else {
            return Err(format!("unknown mode '{token}' (use py-seq, c1, omp4, mpi4, hyb2x2)"));
        };
        if m.threads == 0 || m.ranks == 0 {
            return Err(format!("mode '{token}': threads and ranks must be at least 1"));
        }
        Ok(m)
    }

    pub fn label(&self) -> String {
        self.to_string()
    }

    /// `--mode` value of `threadwatch.runner`.
    pub fn runner_mode(&self) -> &'static str {
        match self.kind {
            Kind::PySeq => "py-seq",
            Kind::C1 => "c1",
            Kind::Omp => "omp",
            Kind::Mpi => "mpi",
            Kind::Hyb => "hyb",
        }
    }

    pub fn cores(&self) -> u32 {
        self.ranks * self.threads
    }

    pub fn needs_mpi(&self) -> bool {
        matches!(self.kind, Kind::Mpi | Kind::Hyb)
    }

    /// (r, g, b) brand colour: baseline, OpenMP, MPI, hybrid.
    pub fn colour(&self) -> (u8, u8, u8) {
        match self.kind {
            Kind::PySeq | Kind::C1 => (0x9A, 0xA6, 0xB2),
            Kind::Omp => (0x2D, 0xD4, 0xBF),
            Kind::Mpi => (0x60, 0xA5, 0xFA),
            Kind::Hyb => (0xA7, 0x8B, 0xFA),
        }
    }

    /// ■ PY-SEQ  ● C-1  ▲ OMP  ◆ MPI  ⬢ HYB (ASCII fallbacks: `[]`, `o`, `^`, `<>`, `#`).
    pub fn marker(&self, utf8: bool) -> &'static str {
        match (self.kind, utf8) {
            (Kind::PySeq, true) => "■",
            (Kind::C1, true) => "●",
            (Kind::Omp, true) => "▲",
            (Kind::Mpi, true) => "◆",
            (Kind::Hyb, true) => "⬢",
            (Kind::PySeq, false) => "[]",
            (Kind::C1, false) => "o",
            (Kind::Omp, false) => "^",
            (Kind::Mpi, false) => "<>",
            (Kind::Hyb, false) => "#",
        }
    }
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            Kind::PySeq => write!(f, "PY-SEQ"),
            Kind::C1 => write!(f, "C-1"),
            Kind::Omp => write!(f, "OMP-{}", self.threads),
            Kind::Mpi => write!(f, "MPI-{}", self.ranks),
            Kind::Hyb => write!(f, "HYB-{}×{}", self.ranks, self.threads),
        }
    }
}

/// Split `n` items over `parts`: the first `n % parts` parts get one more (MPI partition and OpenMP static).
pub fn split(n: u64, parts: u64) -> Vec<u64> {
    let (b, r) = (n / parts, n % parts);
    (0..parts).map(|i| b + u64::from(i < r)).collect()
}

/// Expected windows per counter slot: ranks first, then each rank's threads. When `slots` is not
/// ranks × threads (Isolation Forest and PY-SEQ use one counter) there is one block.
pub fn slot_blocks(windows: u64, ranks: u64, threads: u64, slots: u64) -> Vec<u64> {
    if slots != ranks * threads || slots == 0 {
        return vec![windows];
    }
    split(windows, ranks).into_iter().flat_map(|w| split(w, threads)).collect()
}

/// Parse `c1,omp4,mpi4,hyb2x2`.
pub fn parse_list(list: &str) -> Result<Vec<Mode>, String> {
    list.split(',').filter(|s| !s.trim().is_empty()).map(|t| Mode::parse(t, 2, 2)).collect()
}
