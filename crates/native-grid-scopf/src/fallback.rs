//! Lower triangle of the assembled 4 by 4 bus system in scalar coordinates.
use native_grid_core::{SymbolicPlan, M, V};
use native_hsl::{NativeHslSolver, OrderingStrategy, SolverOptions, SymCscMatrix};

#[derive(Default)]
pub(crate) struct Assembly {
    row: Vec<usize>,
    col: Vec<usize>,
    val: Vec<f64>,
}

impl Assembly {
    pub fn add(&mut self, r: usize, c: usize, value: f64) {
        if value != 0. {
            self.row.push(r);
            self.col.push(c);
            self.val.push(value);
        }
    }

    pub fn spatial(&mut self, base: usize, sym: &SymbolicPlan, diag: &[M], off: &[M]) {
        for (k, d) in diag.iter().enumerate() {
            let start = base + 4 * k;
            for (r, row) in d.iter().enumerate() {
                for (c, &v) in row[..=r].iter().enumerate() {
                    self.add(start + r, start + c, v);
                }
            }
        }
        for (k, d) in off.iter().enumerate() {
            let u = base + 4 * sym.orig_u[k] as usize;
            let v = base + 4 * sym.orig_v[k] as usize;
            for (r, row) in d.iter().enumerate() {
                for (c, &value) in row.iter().enumerate() {
                    self.add(v + r, u + c, value);
                }
            }
        }
    }

    pub fn matrix(self, n: usize) -> Option<SymCscMatrix> {
        SymCscMatrix::from_triplets(n, &self.row, &self.col, &self.val).ok()
    }
}

pub(crate) fn solver(ordering: OrderingStrategy) -> NativeHslSolver {
    NativeHslSolver::new(SolverOptions {
        ordering,
        num_threads: 1,
        static_reg: 0.,
        max_ir_steps: 2,
        nemin: 8,
        ..SolverOptions::default()
    })
}

/// One symbolic analysis of the ranked bus pattern for the recovery pass.
/// The values include the grid solver's damping. No further shift is allowed.
pub(crate) struct PivotedBus {
    solver: NativeHslSolver,
    values: Vec<f64>,
    output: Vec<f64>,
}

impl PivotedBus {
    pub fn new(sym: &SymbolicPlan) -> Option<Self> {
        let n = 4 * sym.n;
        let mut col = Vec::with_capacity(n + 1);
        let mut row = Vec::with_capacity(10 * sym.n + 16 * sym.m_uniq);
        for i in 0..sym.n {
            for c in 0..4 {
                col.push(row.len());
                row.extend(4 * i + c..4 * i + 4);
                for j in Self::below(sym, i) {
                    let r = 4 * sym.orig_v[j] as usize;
                    row.extend(r..r + 4);
                }
            }
        }
        col.push(row.len());
        let values = vec![0.; row.len()];
        let matrix = SymCscMatrix::from_lower_csc(n, col, row, values).ok()?;
        let mut solver = solver(OrderingStrategy::Natural);
        solver.analyze(&matrix).ok()?;
        Some(Self {
            solver,
            values: matrix.values,
            output: vec![0.; n],
        })
    }

    fn below(sym: &SymbolicPlan, i: usize) -> impl Iterator<Item = usize> + '_ {
        let start = sym.bus_orig_ptr[i] as usize;
        let end = sym.bus_orig_ptr[i + 1] as usize;
        sym.bus_orig_idx[start..end]
            .iter()
            .filter_map(|&e| (e & 1 == 0).then_some((e >> 1) as usize))
    }

    pub fn factor(&mut self, sym: &SymbolicPlan, diag: &[M], off: &[M]) -> Option<usize> {
        self.values.clear();
        for (i, d) in diag.iter().enumerate() {
            for c in 0..4 {
                self.values.extend(d[c..].iter().map(|r| r[c]));
                for j in Self::below(sym, i) {
                    self.values.extend(off[j].iter().map(|r| r[c]));
                }
            }
        }
        let stats = self.solver.refactor_values(&self.values).ok()?;
        (stats.num_zero_pivots == 0 && stats.num_static_reg == 0 && stats.inertia.zero == 0)
            .then_some(stats.inertia.negative)
    }

    pub fn solve(&mut self, x: &mut [V]) -> Option<()> {
        self.solver
            .solve_into(x.as_flattened(), &mut self.output)
            .ok()?;
        x.as_flattened_mut().copy_from_slice(&self.output);
        self.output.iter().all(|v| v.is_finite()).then_some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pivoted_recovery_reuses_pattern_and_reports_inertia() {
        let sym = SymbolicPlan::new(3, &[[2, 0], [1, 2], [0, 1], [0, 2]]);
        let mut solver = PivotedBus::new(&sym).unwrap();
        let mut diag = [[[0.; 4]; 4]; 3];
        let mut off = vec![[[0.; 4]; 4]; sym.m_uniq];
        for d in &mut diag {
            d[0][0] = 2.;
            d[1][1] = 3.;
            d[2][2] = -1.;
            d[3][3] = -2.;
        }
        off[sym.branch_orig[0] as usize][1][2] = 0.5;
        assert_eq!(solver.factor(&sym, &diag, &off), Some(6));
        let mut x = [[0.; 4]; 3];
        x[0][2] = -2.5;
        x[2][1] = -2.;
        solver.solve(&mut x).unwrap();
        assert!((x[0][2] - 2.).abs() < 1e-14 && (x[2][1] + 1.).abs() < 1e-14);
        diag[1][0][0] = -1.;
        assert_eq!(solver.factor(&sym, &diag, &off), Some(7));
        diag[1][0][0] = 0.;
        assert_eq!(solver.factor(&sym, &diag, &off), None);
    }
}
