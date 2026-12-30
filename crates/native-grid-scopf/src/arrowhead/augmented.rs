//! Pivot across the generator border when local elimination breaks down.
use super::Scenario;

#[cfg(feature = "native-hsl")]
use crate::fallback::{solver, Assembly};

pub(super) struct Augmented {
    #[cfg(feature = "native-hsl")]
    solver: native_hsl::NativeHslSolver,
}

impl Augmented {
    #[cfg(feature = "native-hsl")]
    pub fn factor(scenarios: &[Scenario]) -> Option<Self> {
        let base = &scenarios[0];
        let n = 4 * base.nb;
        let border = scenarios.len() * n;
        let mut a = Assembly::default();
        for (k, s) in scenarios.iter().enumerate() {
            let (sym, diag, off) = s.plan.matrix();
            a.spatial(k * n, sym, diag, off);
            for (c, &g) in s.cpl_gens.iter().enumerate() {
                let p = s.rank[s.gen_spec[g][0] as usize];
                a.add(border + c, k * n + 4 * p + 2, s.cpl_step[c].eta);
            }
        }
        for c in 0..base.nc {
            let h = base.cpl_step[c].sigma
                + scenarios[1..]
                    .iter()
                    .map(|s| s.cpl_step[c].tau)
                    .sum::<f64>();
            a.add(border + c, border + c, h);
        }
        let matrix = a.matrix(border + base.nc)?;
        let mut solver = solver(native_hsl::OrderingStrategy::Auto);
        let stats = solver.factor(&matrix).ok()?;
        if stats.num_zero_pivots != 0 {
            return None;
        }
        Some(Self { solver })
    }

    #[cfg(feature = "native-hsl")]
    pub fn solve(&mut self, scenarios: &mut [Scenario], u: &mut [f64], corrector: bool) -> bool {
        let base = &scenarios[0];
        let n = 4 * base.nb;
        let border = scenarios.len() * n;
        let mut rhs = Vec::with_capacity(border + base.nc);
        for s in scenarios.iter() {
            rhs.extend_from_slice(s.rhs_buf.as_flattened());
        }
        for (c, &g) in base.cpl_gens.iter().enumerate() {
            let step = base.gen_step[g][0];
            let mut r = -step.grad_no_box - if corrector { step.r_cor } else { step.r_aff };
            for s in &scenarios[1..] {
                let t = s.cpl_step[c];
                r += if corrector {
                    t.border_rhs_cor
                } else {
                    t.border_rhs_aff
                };
            }
            rhs.push(r);
        }
        let Ok(x) = self.solver.solve(&rhs) else {
            return false;
        };
        if !x.iter().all(|v| v.is_finite()) {
            return false;
        }
        for (k, s) in scenarios.iter_mut().enumerate() {
            s.y_vec
                .as_flattened_mut()
                .copy_from_slice(&x[k * n..(k + 1) * n]);
        }
        u.copy_from_slice(&x[border..]);
        true
    }

    #[cfg(not(feature = "native-hsl"))]
    pub fn factor(_: &[Scenario]) -> Option<Self> {
        None
    }

    #[cfg(not(feature = "native-hsl"))]
    pub fn solve(&mut self, _: &mut [Scenario], _: &mut [f64], _: bool) -> bool {
        false
    }
}

#[cfg(all(test, feature = "native-hsl"))]
mod tests {
    use super::*;
    use crate::ArrowheadScopf;

    #[test]
    fn generator_border_supplies_missing_spatial_pivot() {
        let mut grid = ArrowheadScopf::new(
            &[[0, 1]],
            &[[0., 0., 0.9, 1.1, 0., 0.]; 2],
            &[[0., -1., 0., 1., 0., -1., 0., 1., 4.]],
            &[[-1., 1.]],
            &[[0., 0., 2., -1., 1., 1., 1.]],
            &[[0., 0.]; 2],
            &[],
            1.,
            &[0],
            &[0.],
            1,
        )
        .unwrap();
        let s = &mut grid.scenarios[0];
        let p = s.rank[0];
        let (diag, _) = s.plan.coefficients();
        for block in diag.iter_mut() {
            for i in 0..4 {
                block[i][i] = 1.;
            }
        }
        diag[p][2][2] = 0.;
        s.cpl_step[0].eta = 1.;
        s.cpl_step[0].sigma = 2.;
        s.gen_step[0][0].r_aff = -5.;
        s.gen_step[0][0].r_cor = -7.;
        s.rhs_buf[p][2] = 1.;
        assert!(!s.factor_and_schur(false, 0., 0.));
        let mut full = Augmented::factor(&grid.scenarios).unwrap();
        let mut u = [0.];
        for (corrector, y) in [(false, 3.), (true, 5.)] {
            assert!(full.solve(&mut grid.scenarios, &mut u, corrector));
            assert!((u[0] - 1.).abs() < 1e-13);
            assert!((grid.scenarios[0].y_vec[p][2] - y).abs() < 1e-13);
        }
    }
}
