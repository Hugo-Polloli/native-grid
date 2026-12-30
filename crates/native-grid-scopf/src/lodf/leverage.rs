//! Diagonal branch transfers in the grounded DC model.
use super::{ContingencyStatus, DcLodfScreener};

/// One entry per original branch. The transfer reactance is in per unit.
/// The leverage is b_k x_kk. The denominator retains 1 - b_k x_kk
/// even inside the numerical islanding tolerance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BranchLeverage {
    pub x_kk: f64,
    pub leverage: f64,
    pub denominator: f64,
    pub status: ContingencyStatus,
}

impl DcLodfScreener {
    /// Compute every diagonal transfer without building an E by E LODF table.
    /// The native-hsl feature uses selected inversion on the unshifted
    /// grounded matrix. Otherwise use the existing triangular factors.
    pub fn all_branch_leverage(&self) -> Result<Vec<BranchLeverage>, &'static str> {
        #[cfg(feature = "native-hsl")]
        {
            self.selected_leverage()
        }
        #[cfg(not(feature = "native-hsl"))]
        {
            self.leverage_by_solve()
        }
    }

    fn leverage_from(
        &self,
        mut transfer: impl FnMut(usize, usize, f64) -> Result<Option<f64>, &'static str>,
    ) -> Result<Vec<BranchLeverage>, &'static str> {
        let (mut v, mut residual) = (Vec::new(), Vec::new());
        let mut out = Vec::with_capacity(self.n_branches);
        for k in 0..self.n_branches {
            let b = self.branch_b[k];
            let entry = if !self.branch_active[k] {
                BranchLeverage {
                    x_kk: 0.,
                    leverage: 0.,
                    denominator: 1.,
                    status: ContingencyStatus::Offline,
                }
            } else if self.is_bridge[k] {
                BranchLeverage {
                    x_kk: b.recip(),
                    leverage: 1.,
                    denominator: 0.,
                    status: ContingencyStatus::Islanding,
                }
            } else {
                let (p, q) = self.branch_pair_ranked(k);
                let x_kk = match transfer(p, q, b)? {
                    Some(x) if !self.needs_refinement(p, q, x) => x,
                    _ => {
                        v.resize(self.n_buses, 0.);
                        inject(&mut v, p, q);
                        self.solve_dense_rhs_in_place(&mut v);
                        let x = difference(&v, p, q);
                        if self.needs_refinement(p, q, x) {
                            self.refine_transfer(p, q, &mut v, &mut residual)
                        } else {
                            x
                        }
                    }
                };
                let leverage = b * x_kk;
                let denominator = 1. - leverage;
                let status = if denominator.abs() <= self.island_tol {
                    ContingencyStatus::Islanding
                } else {
                    ContingencyStatus::Active
                };
                BranchLeverage {
                    x_kk,
                    leverage,
                    denominator,
                    status,
                }
            };
            if !entry.x_kk.is_finite() || !entry.leverage.is_finite() {
                return Err("nonfinite transfer reactance");
            }
            out.push(entry);
        }
        Ok(out)
    }

    /// Reference path using a separate triangular solve per active
    /// non-bridge branch, with reusable workspace.
    pub fn leverage_by_solve(&self) -> Result<Vec<BranchLeverage>, &'static str> {
        self.leverage_from(|_, _, _| Ok(None))
    }

    // A very stiff neighbor can hide a weaker line in a diagonal sum.
    // Measure the possible loss in units of the transfer.
    pub(super) fn needs_refinement(&self, p: usize, q: usize, x: f64) -> bool {
        let peak = |i| self.incident_peak.get(i).copied().unwrap_or(0.);
        peak(p).max(peak(q)) * x.abs() > super::MAX_AMPLIFICATION
    }

    pub(super) fn refine_transfer(
        &self,
        p: usize,
        q: usize,
        v: &mut [f64],
        residual: &mut Vec<f64>,
    ) -> f64 {
        // Form residuals from the individual lines, before aggregation
        // into the bus matrix. References stay at zero in every solve.
        residual.resize(self.n_buses, 0.);
        for _ in 0..3 {
            inject(residual, p, q);
            for (k, &b) in self.branch_b.iter().enumerate() {
                let (i, j) = (self.branch_rf[k], self.branch_rt[k]);
                let flow = b * (v[i] - v[j]);
                residual[i] -= flow;
                residual[j] += flow;
            }
            for (i, &bus) in self.order.iter().enumerate() {
                if self.is_slack[bus] {
                    residual[i] = 0.;
                }
            }
            self.solve_dense_rhs_in_place(residual);
            for (vi, &dv) in v.iter_mut().zip(residual.iter()) {
                *vi += dv;
            }
        }
        // For B u = a the error in 2 a^T v - v^T B v is -(v-u)^T B (v-u).
        let mut energy = 0.;
        let mut carry = 0.;
        for (k, &b) in self.branch_b.iter().enumerate() {
            let dv = v[self.branch_rf[k]] - v[self.branch_rt[k]];
            let term = (b * dv) * dv - carry;
            let sum = energy + term;
            carry = (sum - energy) - term;
            energy = sum;
        }
        2. * difference(v, p, q) - energy
    }

    #[cfg(feature = "native-hsl")]
    fn selected_leverage(&self) -> Result<Vec<BranchLeverage>, &'static str> {
        use native_grid_core::selected::SelectedInverse;
        use native_hsl::{OrderingStrategy, SymCscMatrix};
        let n = self.n_buses;
        let mut row: Vec<_> = (0..n).collect();
        let mut col = row.clone();
        let mut val: Vec<_> = self
            .order
            .iter()
            .map(|&i| if self.is_slack[i] { 1. } else { 0. })
            .collect();
        for (k, &b) in self.branch_b.iter().enumerate() {
            if !self.branch_active[k] {
                continue;
            }
            let (p, q) = self.branch_pair_ranked(k);
            if p != usize::MAX {
                val[p] += b;
            }
            if q != usize::MAX {
                val[q] += b;
            }
            if p != usize::MAX && q != usize::MAX {
                row.push(p);
                col.push(q);
                val.push(-b);
            }
        }
        let matrix = SymCscMatrix::from_triplets(n, &row, &col, &val)
            .map_err(|_| "invalid grounded susceptance matrix")?;
        let z = match SelectedInverse::factor(&matrix, OrderingStrategy::Natural) {
            Ok(z) => z,
            // An extreme weight ratio can trip the relative pivot threshold
            // even when the existing grounded factors are nonsingular.
            Err(native_hsl::SolverError::SingularMatrix { .. }) => return self.leverage_by_solve(),
            Err(_) => return Err("grounded selected inversion failed"),
        };
        let at = |p, q| {
            if p == usize::MAX || q == usize::MAX {
                Ok(0.)
            } else {
                z.entry(p, q).ok_or("missing selected transfer entry")
            }
        };
        let mut path = Vec::new();
        let mut y = vec![0.; n];
        self.leverage_from(|p, q, b| {
            let (pp, pq, qq) = (at(p, p)?, at(p, q)?, at(q, q)?);
            let x = (pp - pq) + (qq - pq);
            // Nearly equal diagonal and mutual impedances can cancel
            // before a large branch weight amplifies the error. Recover
            // the quadratic form on just the two forward paths. Also do
            // this for a signed network with leverage outside [0,1], where
            // opposite-sign contributions can nearly cancel.
            let roundoff = f64::EPSILON * b.abs() * (pp.abs() + qq.abs() + 2. * pq.abs());
            if (0.0..=1.0).contains(&(b * x))
                && roundoff < 1e-13
                && ((1. - b * x).abs() - self.island_tol).abs() > 8. * roundoff
            {
                return Ok(Some(x));
            }
            self.forward_pair(p, q, &mut path, &mut y);
            let mut value = 0.;
            let mut sum_abs = 0.;
            for &j in &path {
                let v = std::mem::take(&mut y[j]);
                let term = (v * self.d_inv[j]) * v;
                value += term;
                sum_abs += term.abs();
            }
            // A small diagonal in an indefinite matrix can make the
            // unpivoted quadratic form less reliable than the pivoted one.
            if sum_abs > 128. * (pp.abs() + qq.abs() + 2. * pq.abs()) || !value.is_finite() {
                Ok(Some(x))
            } else {
                Ok(Some(value))
            }
        })
    }
}

fn inject(x: &mut [f64], p: usize, q: usize) {
    x.fill(0.);
    if p != usize::MAX {
        x[p] = 1.;
    }
    if q != usize::MAX {
        x[q] = -1.;
    }
}

fn difference(x: &[f64], p: usize, q: usize) -> f64 {
    x.get(p).copied().unwrap_or(0.) - x.get(q).copied().unwrap_or(0.)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn near_island_preserves_the_signed_margin() {
        for b in [4999500., 5100000., -5_000_000_000.5] {
            let grid =
                DcLodfScreener::new(3, &[[0, 1], [0, 2], [1, 2]], &[1., 1., b], None, Some(0))
                    .unwrap();
            let row = grid.all_branch_leverage().unwrap()[2];
            let exact = 0.5 / (b + 0.5);
            assert!((row.denominator - exact).abs() < 1e-14);
            assert_eq!(
                row.status == ContingencyStatus::Islanding,
                exact.abs() <= 1e-7
            );
        }
    }

    #[cfg(feature = "native-hsl")]
    #[test]
    fn signed_network_keeps_the_pivoted_answer_for_a_tiny_diagonal() {
        let eps = 1e-10;
        let grid = DcLodfScreener::new(
            4,
            &[[0, 1], [1, 2], [2, 3], [0, 2], [0, 3]],
            &[1. + eps, -1., 2., 3., 5.],
            None,
            Some(0),
        )
        .unwrap();
        let rows = grid.all_branch_leverage().unwrap();
        // Eliminating bus 3 leaves [[eps, 1], [1, 24/7]].
        let exact = 24. / (24. * eps - 7.);
        assert!((rows[0].x_kk - exact).abs() < 1e-13);
    }

    #[test]
    fn cancelled_diagonal_can_be_eliminated_after_its_neighbors() {
        let ends = [[0, 1], [1, 2], [2, 3], [0, 2], [0, 3]];
        for slack in 0..4 {
            let grid =
                DcLodfScreener::new(4, &ends, &[1., -1., 2., 3., 5.], None, Some(slack)).unwrap();
            let rows = grid.all_branch_leverage().unwrap();
            assert!((rows[0].x_kk + 24. / 7.).abs() < 1e-13);
            assert!(rows[3].x_kk.abs() < 1e-13);
        }
    }

    #[test]
    fn remote_stiff_line_does_not_depend_on_the_reference() {
        let mut ends: Vec<_> = (0..10).map(|k| [k, k + 1]).collect();
        ends.extend([[10, 11], [10, 12], [11, 12]]);
        let mut b = vec![1e-6; 10];
        b.extend([1., 1., 1e8]);
        for slack in [0, 10, 11] {
            let grid = DcLodfScreener::new(13, &ends, &b, None, Some(slack)).unwrap();
            let rows = grid.all_branch_leverage().unwrap();
            let row = rows[12];
            assert_eq!(row.status, ContingencyStatus::Islanding);
            assert!((row.denominator - 0.5 / (1e8 + 0.5)).abs() < 1e-14);
            let exact = (1e8 + 1.) / (2e8 + 1.);
            let columns = grid
                .compute_lodf_columns_parallel(&[10, 11, 12], 1)
                .unwrap();
            for k in 10..12 {
                assert!((rows[k].x_kk - exact).abs() < 1e-12);
                assert!((columns[k - 10].x_kk - exact).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn leverage_tracks_parallel_lines_grounded_terminals_and_islands() {
        let ends = [
            [1, 0],
            [0, 1],
            [1, 2],
            [2, 0],
            [0, 3],
            [3, 4],
            [4, 2],
            [5, 6],
            [6, 7],
            [7, 5],
            [2, 2],
        ];
        let b = [10., 5., 4., 8., 2., 3., 1., -0.1, 7., 8., 2.];
        let mut active = [true; 11];
        active[6] = false;
        for slack in [None, Some(0), Some(1), Some(6)] {
            let grid = DcLodfScreener::new(9, &ends, &b, Some(&active), slack).unwrap();
            let entries = grid.all_branch_leverage().unwrap();
            let solved = grid.leverage_by_solve().unwrap();
            let mut trace = 0.;
            for (k, x) in entries.iter().enumerate() {
                let column = grid.compute_lodf_column(k).unwrap();
                assert_eq!(x.status, column.status);
                assert!((x.x_kk - column.x_kk).abs() < 1e-12);
                assert!((x.leverage - b[k] * solved[k].x_kk).abs() < 1e-12);
                assert!((x.denominator - column.denom).abs() < 1e-12);
                trace += x.leverage;
            }
            assert!((trace - 6.).abs() < 1e-12);
            assert_eq!(entries[0].x_kk, entries[1].x_kk);
            assert_eq!(entries[4].status, ContingencyStatus::Islanding);
            assert_eq!(entries[6].status, ContingencyStatus::Offline);
            assert_eq!(entries[10].status, ContingencyStatus::Offline);
        }
    }
}
