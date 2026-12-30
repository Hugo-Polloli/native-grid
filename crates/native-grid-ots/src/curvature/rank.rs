//! Check dependencies among active constraints in the original equations.
use super::{
    OrderingStrategy, Result, SelectedInverse, SensitivityError::Singular, SymCscMatrix, System,
    OMIT,
};
use native_hsl::NativeHslSolver;

fn factor(a: &SymCscMatrix) -> Result<NativeHslSolver> {
    SelectedInverse::factorize(a, OrderingStrategy::Auto).map_err(|_| Singular)
}

// A small pivot alone does not establish a dependency. Check each component
// of A z against the absolute sum of the terms in that same equation.
fn dependent(a: &SymCscMatrix, z: &mut [f64]) -> bool {
    let mut terms = Vec::new();
    for j in 0..a.n {
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            let v = a.values[p];
            if v != 0. && z[j] != 0. {
                terms.push((i, j, v));
            }
            if i != j && v != 0. && z[i] != 0. {
                terms.push((j, i, v));
            }
        }
    }
    terms.sort_unstable_by_key(|t| t.0);
    // Multipliers on different constraints can differ by many orders of
    // magnitude. Improve small coefficients by relative corrections on
    // this support only. No entry of the KKT matrix is changed.
    let mut step = vec![[0_f64; 2]; a.n];
    for pass in 0..=64 {
        let mut worst = 0_f64;
        for row in terms.chunk_by(|x, y| x.0 == y.0) {
            let mut sum = 0.;
            let mut norm = 0.;
            for &(_, j, v) in row {
                sum += v * z[j];
                norm += (v * z[j]).abs();
            }
            let residual = sum / norm;
            if !residual.is_finite() || !norm.is_finite() || residual.abs() > 1e-7 {
                return false;
            }
            worst = worst.max(residual.abs());
            for &(_, j, v) in row {
                let w = v * z[j] / norm;
                step[j][0] += w * residual;
                step[j][1] += w.abs();
            }
        }
        if worst <= 1e-12 {
            return true;
        }
        if pass == 64 {
            break;
        }
        for &(_, j, _) in &terms {
            let [correction, weight] = std::mem::take(&mut step[j]);
            if weight != 0. {
                z[j] *= 1. - correction / weight;
            }
        }
    }
    false
}

#[cfg(test)]
#[test]
fn dependency_is_checked_against_each_equation_at_its_own_scale() {
    let rows = [2, 2, 3];
    let cols = [0, 1, 1];
    let matrix = |extra| SymCscMatrix::from_triplets(4, &rows, &cols, &[1e-8, -1., extra]).unwrap();
    let mut z = [1., 1.00000001e-8, 0., 0.];
    assert!(dependent(&matrix(0.), &mut z));
    assert!((z[1] / z[0] - 1e-8).abs() < 1e-20);
    assert!(!dependent(&matrix(1e-22), &mut z));
}

impl System {
    pub(super) fn inverse(&mut self) -> Result<SelectedInverse> {
        let mut solver = factor(&self.matrix)?;
        let pivots = solver.zero_pivot_indices().ok_or(Singular)?;
        if !pivots.is_empty() {
            drop(solver);
            solver = self.independent_rows(&pivots)?;
        }
        let z = SelectedInverse::from_factor(&mut solver).map_err(|_| Singular)?;
        if !matches!(z.diagonal_error(&self.matrix), Some(error) if error < 1e-6) {
            return Err(Singular);
        }
        Ok(z)
    }

    /// For an omitted multiplier r, solve B x = -A[keep,r]. Inserting one
    /// at r and zero at the other omissions gives a candidate null vector.
    /// The distinct unit entries make these vectors linearly independent.
    fn independent_rows(&mut self, pivots: &[usize]) -> Result<NativeHslSolver> {
        let a = &self.matrix;
        let mut primal = vec![false; a.n];
        for row in &self.slots {
            for &k in &row[..2] {
                if k != OMIT {
                    primal[k] = true;
                }
            }
        }
        let mut map = vec![0; a.n];
        for &r in pivots {
            if primal[r] {
                return Err(Singular);
            }
            map[r] = OMIT;
        }
        let mut b = SymCscMatrix {
            n: 0,
            col_ptr: vec![0],
            row_idx: Vec::new(),
            values: Vec::new(),
        };
        for k in &mut map {
            if *k != OMIT {
                *k = b.n;
                b.n += 1;
            }
        }
        for j in 0..a.n {
            if map[j] == OMIT {
                continue;
            }
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = map[a.row_idx[p]];
                if i != OMIT {
                    b.row_idx.push(i);
                    b.values.push(a.values[p]);
                }
            }
            b.col_ptr.push(b.values.len());
        }
        let mut solver = factor(&b)?;
        if !solver.zero_pivot_indices().ok_or(Singular)?.is_empty() {
            return Err(Singular);
        }
        let mut rhs = vec![0.; b.n];
        let mut x = vec![0.; b.n];
        let mut z = vec![0.; a.n];
        for &r in pivots {
            rhs.fill(0.);
            for j in 0..=r {
                for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                    let i = a.row_idx[p];
                    if i == r && map[j] != OMIT {
                        rhs[map[j]] = -a.values[p];
                    } else if j == r && map[i] != OMIT {
                        rhs[map[i]] = -a.values[p];
                    }
                }
            }
            solver.solve_into(&rhs, &mut x).map_err(|_| Singular)?;
            if x.iter().any(|v| !v.is_finite()) {
                return Err(Singular);
            }
            let norm = x.iter().fold(1_f64, |m, v| m.max(v.abs()));
            // Trim roundoff from the sparse combination, then verify the
            // trimmed vector itself. Never discard a primal mode this way.
            for (i, &k) in map.iter().enumerate() {
                z[i] = if k == OMIT || x[k].abs() <= 1e-9 * norm {
                    0.
                } else {
                    x[k]
                };
                if primal[i] && z[i] != 0. {
                    return Err(Singular);
                }
            }
            z[r] = 1.;
            if !dependent(a, &mut z) {
                return Err(Singular);
            }
            // Only perturbations orthogonal to the nullspace are compatible.
            // Their quadratic forms are independent of the omitted rows.
            for (i, &[_, _, p, q]) in self.slots.iter().enumerate() {
                self.radial.ambiguous_p[i] |= p != OMIT && z[p] != 0.;
                self.radial.ambiguous_q[i] |= q != OMIT && z[q] != 0.;
            }
            for (e, jet) in self.branches.iter().enumerate() {
                let mut sum = 0.;
                let mut scale = 0.;
                for (&k, &v) in jet.ids.iter().zip(&jet.mixed) {
                    if k != OMIT {
                        sum += z[k] * v;
                        scale += (z[k] * v).abs();
                    }
                }
                self.radial.ambiguous_line[e] |= !scale.is_finite() || sum.abs() > 1e-12 * scale;
                // A common rating shifts the two end constraints equally.
                let dual = |i| if i == OMIT { 0. } else { z[i] };
                let (a, b) = (dual(jet.ids[8]), dual(jet.ids[9]));
                self.radial.ambiguous_rating[e] |= (a + b).abs() > 1e-12 * (a.abs() + b.abs());
            }
        }
        for i in self
            .slots
            .iter_mut()
            .flatten()
            .chain(self.branches.iter_mut().flat_map(|x| &mut x.ids))
        {
            if *i != OMIT {
                *i = map[*i];
            }
        }
        self.matrix = b;
        Ok(solver)
    }
}
