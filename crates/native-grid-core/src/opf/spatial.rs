//! Shared symbolic analysis and compact generator transfers for scenario solves.
use super::{mul_mv, sub_mv, Plan, SymbolicPlan, M, V};
use std::sync::Arc;

/// Persistent workers shared by the independent scenario passes.
pub struct ScenarioPool(super::ThreadPool);

impl ScenarioPool {
    pub fn new(threads: usize) -> Self {
        Self(super::ThreadPool::new(threads))
    }

    pub fn for_each<T: Send>(&mut self, items: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
        let ptr = items.as_mut_ptr() as usize;
        self.0.run_chunks(items.len(), |i| {
            // Each index is assigned exactly once. The pool joins all jobs
            // before returning or propagating an unwind from any worker.
            f(i, unsafe { &mut *(ptr as *mut T).add(i) });
        });
    }
}

/// Symbolic support of W = L^-1 E, where E selects active balance rows.
/// A source reaches precisely its ancestors in the filled elimination tree.
/// Number the sources by subtree so each row of W occupies a single interval.
pub struct CompactSchur {
    sym: Arc<SymbolicPlan>,
    sources: Vec<usize>,
    is_source: Vec<bool>,
    first: Vec<usize>,
    offset: Vec<usize>,
}

impl CompactSchur {
    /// Source buses and matrix endpoints use the same elimination order.
    /// Multiple generators on a bus share a single source.
    pub fn new(sym: Arc<SymbolicPlan>, buses: &[usize]) -> Arc<Self> {
        let n = sym.n;
        let mut source = vec![false; n];
        for &k in buses {
            source[k] = true;
        }
        let parent = |k: usize| {
            let p = sym.col_row_ptr[k];
            if p < sym.col_row_ptr[k + 1] {
                sym.row_idx[p as usize] as usize
            } else {
                n
            }
        };
        let mut count = vec![0; n + 1];
        let mut offset = vec![0; n + 1];
        for k in 0..n {
            count[k] += usize::from(source[k]);
            count[parent(k)] += count[k];
            offset[k + 1] = offset[k] + count[k];
        }
        let mut first = vec![0; n];
        let mut next = vec![0; n + 1];
        let mut sources = vec![0; n];
        for k in (0..n).rev() {
            let p = parent(k);
            first[k] = next[p];
            next[p] += count[k];
            next[k] = first[k] + usize::from(source[k]);
            if source[k] {
                sources[k] = first[k];
            }
        }
        let sources = buses.iter().map(|&k| sources[k]).collect();
        Arc::new(Self {
            sym,
            sources,
            first,
            offset,
            is_source: source,
        })
    }

    /// Map an input source index to its compact column.
    pub fn column(&self, source: usize) -> usize {
        self.sources[source]
    }

    pub fn width(&self) -> usize {
        self.sources.iter().max().map_or(0, |v| v + 1)
    }
}

/// Numerical storage for one scenario. The base case and all outages
/// share the same symbolic pattern, including branches with a zero stamp.
pub struct SpatialFactor {
    plan: Plan,
    pattern: Arc<CompactSchur>,
    w: Vec<V>,
    dw: [Vec<f64>; 4],
    gram: Vec<f64>,
    active_rows: Vec<usize>,
}

impl SpatialFactor {
    pub fn new(pattern: Arc<CompactSchur>) -> Self {
        let n = pattern.sym.n;
        let m = pattern.width();
        let active_rows = (0..n)
            .filter(|&k| {
                let len = pattern.offset[k + 1] - pattern.offset[k];
                len > 0
            })
            .collect();
        Self {
            plan: Plan::from_symbolic(pattern.sym.clone(), Some(1)),
            w: vec![[0.; 4]; pattern.offset[n]],
            dw: std::array::from_fn(|_| vec![0.; m]),
            gram: vec![0.; m * m],
            active_rows,
            pattern,
        }
    }

    /// Diagonal blocks in rank order, then lower blocks in unique edge order.
    pub fn coefficients(&mut self) -> (&mut [M], &mut [M]) {
        (&mut self.plan.orig_diag, &mut self.plan.orig_off)
    }

    /// Blocks before numeric scaling, in the same coordinates as the RHS.
    #[cfg(feature = "native-hsl")]
    pub fn matrix(&self) -> (&SymbolicPlan, &[M], &[M]) {
        (&self.plan.sym, &self.plan.orig_diag, &self.plan.orig_off)
    }

    /// Factor the supplied blocks and solve the first right-hand side.
    pub fn factor(&mut self, rhs: &[V], x: &mut [V], local_inertia: bool) -> bool {
        let p = &mut self.plan;
        p.rhs.copy_from_slice(rhs);
        p.max_diag_val = 0.;
        let result = if local_inertia {
            p.factor_and_solve_affine::<1>(false)
        } else {
            p.factor_and_solve_affine::<0>(false)
        };
        if result.is_none() {
            return false;
        }
        x.copy_from_slice(&p.rhs);
        x.iter().flatten().all(|v| v.is_finite())
    }

    /// Reuse the spatial factors for a corrector or back substitution.
    pub fn solve(&mut self, rhs: &mut [V]) {
        self.plan.solve_with_factors(rhs);
    }

    /// Compute E^T K^-1 E = W^T D^-1 W without dense basis backsolves.
    /// The returned square matrix is row major in compact column order.
    pub fn extract(&mut self) -> &[f64] {
        let p = &self.plan;
        let layout = &self.pattern;
        let sym = &layout.sym;
        let m = self.dw[0].len();
        self.gram.fill(0.);
        self.w.fill([0.; 4]);
        for &k in &self.active_rows {
            let start = layout.offset[k];
            let end = layout.offset[k + 1];
            let a = layout.first[k];
            let count = end - start;
            let (left, right) = self.w.split_at_mut(end);
            let wk = &mut left[start..];
            if layout.is_source[k] {
                wk[0][2] = if p.equilibrated { p.scale[k][2] } else { 1. };
            }
            let diag = sym.col_diag[k] as usize;
            let rs = sym.col_row_ptr[k] as usize;
            let re = sym.col_row_ptr[k + 1] as usize;
            for (j, &row) in sym.row_idx[rs..re].iter().enumerate() {
                let r = row as usize;
                let dst = layout.offset[r] - end + (a - layout.first[r]);
                let l = &p.blocks[diag + 1 + j];
                for (y, &x) in right[dst..dst + count].iter_mut().zip(wk.iter()) {
                    sub_mv(y, l, x);
                }
            }

            // Store the four lanes separately for contiguous rank-four updates.
            let [d0, d1, d2, d3] = &mut self.dw;
            let d_inv = &p.blocks[diag];
            for (j, &x) in wk.iter().enumerate() {
                let v = mul_mv(d_inv, x);
                d0[j] = v[0];
                d1[j] = v[1];
                d2[j] = v[2];
                d3[j] = v[3];
            }
            let (d0, d1, d2, d3) = (&d0[..count], &d1[..count], &d2[..count], &d3[..count]);
            for (i, &[v0, v1, v2, v3]) in wk.iter().enumerate() {
                let off = (a + i) * m + a;
                let row = &mut self.gram[off..off + i + 1];
                for j in 0..=i {
                    row[j] += v0 * d0[j] + v1 * d1[j] + v2 * d2[j] + v3 * d3[j];
                }
            }
        }
        for i in 0..m {
            for j in 0..i {
                self.gram[j * m + i] = self.gram[i * m + j];
            }
        }
        &self.gram
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_entries_match_full_solves_with_duplicates_and_equilibration() {
        let n = 29;
        let mut edges = Vec::new();
        for i in 0..n - 3 {
            edges.push([i, i + 2]);
            if i % 3 == 0 {
                edges.push([i, i + 1]);
            }
        }
        let sym = SymbolicPlan::build(n, &edges);
        for buses in [&[19, 5, 0, 9, 13, 9, 22, 23, 1, 28, 27][..], &[27], &[]] {
            let pattern = CompactSchur::new(sym.clone(), buses);
            let m = pattern.width();
            let mut factor = SpatialFactor::new(pattern.clone());
            for scale in [1., 1e10, 1.] {
                let (diag, off) = factor.coefficients();
                for d in diag {
                    *d = [
                        [2. * scale, 0., 0.4, -0.5],
                        [0., 3., 1., 0.8],
                        [0.4, 1., -2., 0.1],
                        [-0.5, 0.8, 0.1, -3.],
                    ];
                }
                for (i, d) in off.iter_mut().enumerate() {
                    *d = std::array::from_fn(|r| {
                        std::array::from_fn(|c| ((i + 2 * r + 5 * c) % 13) as f64 * 0.006 - 0.03)
                    });
                }
                let mut x = vec![[0.; 4]; n];
                assert!(factor.factor(&vec![[1.; 4]; n], &mut x, false));
                let gram = factor.extract().to_vec();
                for (j, &k) in buses.iter().enumerate() {
                    x.fill([0.; 4]);
                    x[k][2] = 1.;
                    factor.solve(&mut x);
                    for (i, &r) in buses.iter().enumerate() {
                        let g = gram[pattern.column(i) * m + pattern.column(j)];
                        assert!((g - x[r][2]).abs() < 1e-13, "{i} {j} {g} {:?}", x[r]);
                    }
                }
            }
        }
    }
}
