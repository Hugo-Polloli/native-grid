//! Selected inverse entries in the original coordinates of a symmetric system.
use native_hsl::{NativeHslSolver, OrderingStrategy, SolverError, SolverOptions, SymCscMatrix};

/// An entry outside the pattern is unknown. Structural zeros in the input
/// request entries even if they make no contribution to the linear system.
pub struct SelectedInverse {
    entries: SymCscMatrix,
}

impl SelectedInverse {
    /// Factor the exact supplied matrix in double precision. Numerical
    /// regularization would give the derivative of a different system.
    pub fn factor(a: &SymCscMatrix, ordering: OrderingStrategy) -> Result<Self, SolverError> {
        Self::from_factor(&mut Self::factorize(a, ordering)?)
    }

    /// Keep a numeric factor available for rank and compatibility checks.
    pub fn factorize(
        a: &SymCscMatrix,
        ordering: OrderingStrategy,
    ) -> Result<NativeHslSolver, SolverError> {
        let mut solver = NativeHslSolver::new(SolverOptions {
            ordering,
            static_reg: 0.,
            num_threads: 1,
            nemin: 4,
            max_ir_steps: 0,
            ..SolverOptions::default()
        });
        solver.factor(a)?;
        Ok(solver)
    }

    pub fn from_factor(solver: &mut NativeHslSolver) -> Result<Self, SolverError> {
        Ok(Self {
            entries: solver.selected_inv()?,
        })
    }

    /// Check the full diagonal of A Z against the identity. Each dot
    /// product uses only entries in A's original lower triangle. A large
    /// error can reveal unresolved rank loss even with finite pivots.
    pub fn diagonal_error(&self, a: &SymCscMatrix) -> Option<f64> {
        let z = &self.entries;
        if a.n != z.n {
            return None;
        }
        a.validate().ok()?;
        let mut diag = vec![0.; a.n];
        for j in 0..a.n {
            let mut k = z.col_ptr[j];
            let end = z.col_ptr[j + 1];
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = a.row_idx[p];
                if a.values[p] == 0. {
                    continue;
                }
                while k < end && z.row_idx[k] < i {
                    k += 1;
                }
                if k == end || z.row_idx[k] != i {
                    return None;
                }
                let value = z.values[k] * a.values[p];
                diag[j] += value;
                if i != j {
                    diag[i] += value;
                }
            }
        }
        diag.into_iter().try_fold(0_f64, |error, v| {
            v.is_finite().then_some(error.max((v - 1.).abs()))
        })
    }

    pub fn entry(&self, i: usize, j: usize) -> Option<f64> {
        let (r, c) = (i.max(j), i.min(j));
        let z = &self.entries;
        if r >= z.n {
            return None;
        }
        let start = z.col_ptr[c];
        let k = z.row_idx[start..z.col_ptr[c + 1]].binary_search(&r).ok()?;
        Some(z.values[start + k])
    }
}
