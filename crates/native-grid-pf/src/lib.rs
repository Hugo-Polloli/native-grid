//! Positive-sequence AC power flow and small-signal impedances.
//! Values are per unit, angles are radians and bus indices start at zero.
#![cfg(feature = "native-lu")]

mod impedance;
mod network;
mod newton;
mod woodbury;

pub use impedance::{AllBusFaults, Fault, Impedance, Source};
pub use native_lu::C64 as Complex;
pub use network::{Branch, Network};
pub use newton::{Bus, BusType, Options, PowerFlow, Solution, SolutionRef};

use native_lu::{BtfMode, LuOptions, OrderingStrategy};
use std::fmt;

#[derive(Debug)]
pub enum Error {
    Invalid(&'static str),
    Island(usize),
    Linear(native_lu::LuError),
    NoConvergence { iterations: usize, mismatch: f64 },
    ReactiveLimits { iterations: usize },
    NonFinite,
}

impl From<native_lu::LuError> for Error {
    fn from(e: native_lu::LuError) -> Self {
        Self::Linear(e)
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(s) => f.write_str(s),
            Self::Island(k) => write!(f, "opening branch {k} islands the grid"),
            Self::Linear(e) => e.fmt(f),
            Self::NoConvergence {
                iterations,
                mismatch,
            } => write!(
                f,
                "power flow stopped after {iterations} steps with mismatch {mismatch:e}"
            ),
            Self::ReactiveLimits { iterations } => write!(
                f,
                "reactive controls did not settle after {iterations} steps"
            ),
            Self::NonFinite => f.write_str("nonfinite network calculation"),
        }
    }
}
impl std::error::Error for Error {}

// Parallelism runs across contingencies. Each factor owns a serial workspace.
fn options() -> LuOptions {
    LuOptions {
        num_threads: 1,
        ordering: OrderingStrategy::AmdAat,
        btf: BtfMode::Off,
        ir_max_iters: 1,
        ..LuOptions::default()
    }
}
