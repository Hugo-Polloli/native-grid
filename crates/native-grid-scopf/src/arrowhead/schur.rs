//! Factor the generator Schur complement once for both Newton directions.
#[cfg(feature = "native-hsl")]
use native_hsl::{
    kernel::dense_ldlt::{factor_front_partial, FrontFactorResult},
    numeric::solve::solve_2x2_sym,
    PivotStrategy,
};

pub(super) struct DenseSchur {
    n: usize,
    matrix: Vec<f64>,
    #[cfg(feature = "native-hsl")]
    factor: Option<FrontFactorResult>,
    #[cfg(feature = "native-hsl")]
    work: Vec<f64>,
    #[cfg(not(feature = "native-hsl"))]
    permutation: Vec<usize>,
}

impl DenseSchur {
    pub fn solve_checked(&mut self, a: &[f64], b: &[f64], x: &mut [f64]) -> bool {
        if !self.solve(b, x) {
            return false;
        }
        for (row, &rhs) in a.chunks_exact(self.n.max(1)).zip(b) {
            let mut residual = rhs;
            let mut scale = rhs.abs();
            for (&v, &z) in row.iter().zip(x.iter()) {
                residual -= v * z;
                scale += (v * z).abs();
            }
            if !residual.is_finite() || residual.abs() > 1e-10 * (1. + scale) {
                return false;
            }
        }
        true
    }

    pub fn new(n: usize) -> Self {
        Self {
            n,
            matrix: vec![0.; n * n],
            #[cfg(feature = "native-hsl")]
            factor: None,
            #[cfg(feature = "native-hsl")]
            work: vec![0.; n],
            #[cfg(not(feature = "native-hsl"))]
            permutation: (0..n).collect(),
        }
    }

    #[cfg(feature = "native-hsl")]
    pub fn factor(&mut self, a: &[f64]) -> bool {
        self.factor = None;
        if !a.iter().all(|v| v.is_finite()) {
            return false;
        }
        let n = self.n;
        if n == 0 {
            return true;
        }
        // The symmetric row-major input is also column-major. Keep the
        // physical Schur complement unchanged, including its inertia.
        self.matrix.copy_from_slice(a);
        let f = factor_front_partial(
            &mut self.matrix,
            n,
            n,
            true,
            PivotStrategy::Aptp,
            0.01,
            0.,
            0.,
            None,
        );
        let ok = f.nelim == n && f.num_zero == 0 && f.zero_eigs == 0;
        self.factor = ok.then_some(f);
        ok
    }

    #[cfg(feature = "native-hsl")]
    pub fn solve(&mut self, rhs: &[f64], out: &mut [f64]) -> bool {
        let n = self.n;
        if n == 0 {
            return true;
        }
        let Some(f) = &self.factor else {
            return false;
        };
        let y = &mut self.work;
        for i in 0..n {
            y[i] = rhs[f.local_perm[i]];
        }
        for (i, col) in self.matrix.chunks_exact(n).enumerate() {
            let v = y[i];
            for (dst, &l) in y[i + 1..].iter_mut().zip(&col[i + 1..]) {
                *dst -= l * v;
            }
        }
        let mut i = 0;
        while i < n {
            if f.pivot_type[i] == 2 {
                (y[i], y[i + 1]) =
                    solve_2x2_sym(f.d_diag[i], f.d_sub[i], f.d_diag[i + 1], y[i], y[i + 1]);
                i += 2;
            } else {
                y[i] /= f.d_diag[i];
                i += 1;
            }
        }
        for (i, col) in self.matrix.chunks_exact(n).enumerate().rev() {
            let mut v = y[i];
            for j in i + 1..n {
                v -= col[j] * y[j];
            }
            y[i] = v;
            out[f.local_perm[i]] = v;
        }
        out.iter().all(|v| v.is_finite())
    }

    #[cfg(not(feature = "native-hsl"))]
    pub fn factor(&mut self, a: &[f64]) -> bool {
        if !a.iter().all(|v| v.is_finite()) {
            return false;
        }
        // Standalone builds use partial pivoting on the same border.
        let n = self.n;
        self.matrix.copy_from_slice(a);
        for i in 0..n {
            self.permutation[i] = i;
        }
        for k in 0..n {
            let mut best = k;
            for r in k + 1..n {
                if self.matrix[r * n + k].abs() > self.matrix[best * n + k].abs() {
                    best = r;
                }
            }
            if best != k {
                for j in 0..n {
                    self.matrix.swap(best * n + j, k * n + j);
                }
                self.permutation.swap(best, k);
            }
            let (done, rest) = self.matrix.split_at_mut((k + 1) * n);
            let pivot = &done[k * n..];
            let inv = 1. / pivot[k];
            if !pivot[k].is_finite() || !inv.is_finite() {
                return false;
            }
            for row in rest.chunks_exact_mut(n) {
                let v = row[k] * inv;
                row[k] = v;
                for j in k + 1..n {
                    row[j] -= v * pivot[j];
                }
            }
        }
        true
    }

    #[cfg(not(feature = "native-hsl"))]
    pub fn solve(&mut self, rhs: &[f64], out: &mut [f64]) -> bool {
        let n = self.n;
        for i in 0..n {
            let mut v = rhs[self.permutation[i]];
            for j in 0..i {
                v -= self.matrix[i * n + j] * out[j];
            }
            out[i] = v;
        }
        for i in (0..n).rev() {
            let mut v = out[i];
            for j in i + 1..n {
                v -= self.matrix[i * n + j] * out[j];
            }
            out[i] = v / self.matrix[i * n + i];
        }
        out.iter().all(|v| v.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn indefinite_border_with_zero_diagonal_and_repeated_rhs() {
        let a = [0., 1., 0., 1., 0., 2., 0., 2., -3.];
        let mut border = DenseSchur::new(3);
        assert!(border.factor(&a));
        for b in [[1., 2., -3.], [-5., 0., 4.]] {
            let mut x = [0.; 3];
            assert!(border.solve(&b, &mut x));
            for i in 0..3 {
                let y: f64 = (0..3).map(|j| a[i * 3 + j] * x[j]).sum();
                assert!((y - b[i]).abs() < 1e-13);
            }
        }
        assert!(!border.factor(&[0.; 9]));
        let mut bad = a;
        bad[0] = f64::INFINITY;
        assert!(!border.factor(&bad));
        bad[0] = f64::NAN;
        assert!(!border.factor(&bad));
    }
}
