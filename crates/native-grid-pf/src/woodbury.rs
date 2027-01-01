//! Low-rank Woodbury AC N-1 contingency screening over a shared intact Jacobian.
//!
//! Factors the intact base-case Jacobian `J_0` once, prunes structural zeros for
//! fast read-only triangular solves across all worker threads, and resolves each
//! single-branch outage via a rank-`<= 4` Woodbury update `J_k = J_0 + E_k D_k E_k^T`
//! with Broyden-accelerated Dishonest-Newton iterations certified against the exact
//! post-outage AC power-flow equations. Small Q-limit active-set changes (`PV <-> PQ`)
//! extend the low-rank update (both from `J_0` and incrementally from a Round-1
//! refactored factor); larger switches, ill-conditioned capacitance matrices, or
//! slow contraction seamlessly fall back to exact refactored Newton.

use super::newton::{
    assemble_csc_outage, build_jacobian_pattern, candidate_step, set_magnitude, Bus, BusType,
    Options, SolutionRef, FIXED,
};
use super::{options, Complex as C, Error, Network};
use native_lu::numeric::gp_lu::{
    default_refactor_tol, gp_factor, try_refactor_same_pivots, GpFactors, GpWorkspace,
};
use native_lu::{CscMatrix, LuSolver};

const WOODBURY_MAX_STEPS: usize = 12;
const WOODBURY_MAX_SWITCHES: usize = 8;
const WOODBURY_PIVOT_TOL: f64 = 1e-12;
const WOODBURY_MAX_CAP_DIM: usize = 4 + 2 * WOODBURY_MAX_SWITCHES;
const ROW_UPDATE_CAP: usize = 4 + 64;
const DIRECT_COLUMNS: usize = 24;
const BROYDEN_MAX_HIST: usize = 8;
const FAST_MAX_ANGLE_STEP: f64 = 0.5;
const FAST_MAX_MAG_STEP: f64 = 0.25;

#[inline]
fn fast_step_within_trust(index: &[[usize; 2]], kind: &[BusType], dx: &[f64]) -> bool {
    for (&[p, q], &k) in index.iter().zip(kind) {
        if p != FIXED {
            let da = dx[p];
            if !da.is_finite() || da.abs() > FAST_MAX_ANGLE_STEP {
                return false;
            }
        }
        if k == BusType::Pq && q != FIXED {
            let dm = dx[q];
            if !dm.is_finite() || dm.abs() > FAST_MAX_MAG_STEP {
                return false;
            }
        }
    }
    true
}

/// Shared 4-wide triangular solve `L * U * Y = Y_in` in permuted coordinates.
#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_multi4_lu_perm(
    n: usize,
    j_start: usize,
    l_ptr: &[usize],
    l_row: &[usize],
    l_val: &[f64],
    u_ptr: &[usize],
    u_row: &[usize],
    u_val: &[f64],
    inv_u_diag: &[f64],
    y: &mut [[f64; 4]],
) {
    if j_start >= n {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        assert_eq!(y.len(), n);
        assert_eq!(l_ptr.len(), n + 1);
        assert_eq!(u_ptr.len(), n + 1);
        assert_eq!(inv_u_diag.len(), n);
        unsafe {
            solve_multi4_lu_avx2(
                n, j_start, l_ptr, l_row, l_val, u_ptr, u_row, u_val, inv_u_diag, y,
            );
        }
        return;
    }
    solve_multi4_lu_scalar(
        n, j_start, l_ptr, l_row, l_val, u_ptr, u_row, u_val, inv_u_diag, y,
    );
}

#[allow(clippy::too_many_arguments)]
fn solve_multi4_lu_scalar(
    n: usize,
    j_start: usize,
    l_ptr: &[usize],
    l_row: &[usize],
    l_val: &[f64],
    u_ptr: &[usize],
    u_row: &[usize],
    u_val: &[f64],
    inv_u_diag: &[f64],
    y: &mut [[f64; 4]],
) {
    for j in j_start..n {
        let yj = y[j];
        if yj[0] == 0.0 && yj[1] == 0.0 && yj[2] == 0.0 && yj[3] == 0.0 {
            continue;
        }
        for idx in l_ptr[j]..l_ptr[j + 1] {
            let lv = l_val[idx];
            let dst = &mut y[l_row[idx]];
            dst[0] -= lv * yj[0];
            dst[1] -= lv * yj[1];
            dst[2] -= lv * yj[2];
            dst[3] -= lv * yj[3];
        }
    }
    for j in (0..n).rev() {
        let yj = y[j];
        if yj[0] == 0.0 && yj[1] == 0.0 && yj[2] == 0.0 && yj[3] == 0.0 {
            continue;
        }
        let d = inv_u_diag[j];
        let xj = [yj[0] * d, yj[1] * d, yj[2] * d, yj[3] * d];
        y[j] = xj;
        for idx in u_ptr[j]..u_ptr[j + 1] {
            let uv = u_val[idx];
            let dst = &mut y[u_row[idx]];
            dst[0] -= uv * xj[0];
            dst[1] -= uv * xj[1];
            dst[2] -= uv * xj[2];
            dst[3] -= uv * xj[3];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn solve_multi4_lu_avx2(
    n: usize,
    j_start: usize,
    l_ptr: &[usize],
    l_row: &[usize],
    l_val: &[f64],
    u_ptr: &[usize],
    u_row: &[usize],
    u_val: &[f64],
    inv_u_diag: &[f64],
    y: &mut [[f64; 4]],
) {
    use std::arch::x86_64::*;
    let yp = y.as_mut_ptr() as *mut f64;
    for j in j_start..n {
        let rj = y.get_unchecked(j);
        if rj[0] == 0.0 && rj[1] == 0.0 && rj[2] == 0.0 && rj[3] == 0.0 {
            continue;
        }
        let yj = _mm256_loadu_pd(yp.add(j * 4));
        let start = *l_ptr.get_unchecked(j);
        let end = *l_ptr.get_unchecked(j + 1);
        for idx in start..end {
            let lv = _mm256_set1_pd(*l_val.get_unchecked(idx));
            let dst = yp.add(*l_row.get_unchecked(idx) * 4);
            let cur = _mm256_loadu_pd(dst);
            _mm256_storeu_pd(dst, _mm256_fnmadd_pd(lv, yj, cur));
        }
    }
    for j in (0..n).rev() {
        let rj = y.get_unchecked(j);
        if rj[0] == 0.0 && rj[1] == 0.0 && rj[2] == 0.0 && rj[3] == 0.0 {
            continue;
        }
        let inv_d = _mm256_set1_pd(*inv_u_diag.get_unchecked(j));
        let xj = _mm256_mul_pd(_mm256_loadu_pd(yp.add(j * 4)), inv_d);
        _mm256_storeu_pd(yp.add(j * 4), xj);
        let start = *u_ptr.get_unchecked(j);
        let end = *u_ptr.get_unchecked(j + 1);
        for idx in start..end {
            let uv = _mm256_set1_pd(*u_val.get_unchecked(idx));
            let dst = yp.add(*u_row.get_unchecked(idx) * 4);
            let cur = _mm256_loadu_pd(dst);
            _mm256_storeu_pd(dst, _mm256_fnmadd_pd(uv, xj, cur));
        }
    }
}

/// Shared 4-wide triangular solve `L * U * Y = Y_in` in permuted coordinates (u32 indices).
#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_multi4_lu_perm_u32(
    n: usize,
    j_start: usize,
    l_ptr: &[usize],
    l_row: &[u32],
    l_val: &[f64],
    u_ptr: &[usize],
    u_row: &[u32],
    u_val: &[f64],
    inv_u_diag: &[f64],
    y: &mut [[f64; 4]],
) {
    if j_start >= n {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        assert_eq!(y.len(), n);
        assert_eq!(l_ptr.len(), n + 1);
        assert_eq!(u_ptr.len(), n + 1);
        assert_eq!(inv_u_diag.len(), n);
        unsafe {
            solve_multi4_lu_u32_avx2(
                n, j_start, l_ptr, l_row, l_val, u_ptr, u_row, u_val, inv_u_diag, y,
            );
        }
        return;
    }
    for j in j_start..n {
        let yj = y[j];
        if yj[0] == 0.0 && yj[1] == 0.0 && yj[2] == 0.0 && yj[3] == 0.0 {
            continue;
        }
        for idx in l_ptr[j]..l_ptr[j + 1] {
            let lv = l_val[idx];
            let dst = &mut y[l_row[idx] as usize];
            dst[0] -= lv * yj[0];
            dst[1] -= lv * yj[1];
            dst[2] -= lv * yj[2];
            dst[3] -= lv * yj[3];
        }
    }
    for j in (0..n).rev() {
        let yj = y[j];
        if yj[0] == 0.0 && yj[1] == 0.0 && yj[2] == 0.0 && yj[3] == 0.0 {
            continue;
        }
        let d = inv_u_diag[j];
        let xj = [yj[0] * d, yj[1] * d, yj[2] * d, yj[3] * d];
        y[j] = xj;
        for idx in u_ptr[j]..u_ptr[j + 1] {
            let uv = u_val[idx];
            let dst = &mut y[u_row[idx] as usize];
            dst[0] -= uv * xj[0];
            dst[1] -= uv * xj[1];
            dst[2] -= uv * xj[2];
            dst[3] -= uv * xj[3];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn solve_multi4_lu_u32_avx2(
    n: usize,
    j_start: usize,
    l_ptr: &[usize],
    l_row: &[u32],
    l_val: &[f64],
    u_ptr: &[usize],
    u_row: &[u32],
    u_val: &[f64],
    inv_u_diag: &[f64],
    y: &mut [[f64; 4]],
) {
    use std::arch::x86_64::*;
    let yp = y.as_mut_ptr() as *mut f64;
    for j in j_start..n {
        let rj = y.get_unchecked(j);
        if rj[0] == 0.0 && rj[1] == 0.0 && rj[2] == 0.0 && rj[3] == 0.0 {
            continue;
        }
        let yj = _mm256_loadu_pd(yp.add(j * 4));
        let start = *l_ptr.get_unchecked(j);
        let end = *l_ptr.get_unchecked(j + 1);
        for idx in start..end {
            let lv = _mm256_set1_pd(*l_val.get_unchecked(idx));
            let dst = yp.add((*l_row.get_unchecked(idx) as usize) * 4);
            let cur = _mm256_loadu_pd(dst);
            _mm256_storeu_pd(dst, _mm256_fnmadd_pd(lv, yj, cur));
        }
    }
    for j in (0..n).rev() {
        let rj = y.get_unchecked(j);
        if rj[0] == 0.0 && rj[1] == 0.0 && rj[2] == 0.0 && rj[3] == 0.0 {
            continue;
        }
        let inv_d = _mm256_set1_pd(*inv_u_diag.get_unchecked(j));
        let xj = _mm256_mul_pd(_mm256_loadu_pd(yp.add(j * 4)), inv_d);
        _mm256_storeu_pd(yp.add(j * 4), xj);
        let start = *u_ptr.get_unchecked(j);
        let end = *u_ptr.get_unchecked(j + 1);
        for idx in start..end {
            let uv = _mm256_set1_pd(*u_val.get_unchecked(idx));
            let dst = yp.add((*u_row.get_unchecked(idx) as usize) * 4);
            let cur = _mm256_loadu_pd(dst);
            _mm256_storeu_pd(dst, _mm256_fnmadd_pd(uv, xj, cur));
        }
    }
}

/// Read-only pruned triangular factors of `J_0` (`P * J_0 * Q = L * U`) shared across workers.
/// Explicit numerical zeros (e.g. from pinned PV `q` rows/columns) are stripped and indices
/// are stored as `u32` to halve cache bandwidth during triangular solves.
pub(crate) struct PrunedFactors {
    n: usize,
    l_col_ptr: Vec<usize>,
    l_row_idx: Vec<u32>,
    l_val: Vec<f64>,
    u_col_ptr: Vec<usize>,
    u_row_idx: Vec<u32>,
    u_val: Vec<f64>,
    inv_u_diag: Vec<f64>,
    p: Vec<u32>,
    pinv: Vec<usize>,
    col_perm: Vec<usize>,
    qinv: Vec<usize>,
}

impl PrunedFactors {
    #[allow(dead_code)]
    pub(crate) fn nnz(&self) -> usize {
        self.l_val.len() + self.u_val.len() + self.n
    }

    fn from_gp(f: &GpFactors) -> Option<Self> {
        let n = f.n;
        if n > u32::MAX as usize {
            return None;
        }
        let mut inv_u_diag = Vec::with_capacity(n);
        for &d in &f.u_diag {
            let inv = 1.0 / d;
            if !inv.is_finite() {
                return None;
            }
            inv_u_diag.push(inv);
        }

        let mut l_col_ptr = Vec::with_capacity(n + 1);
        let mut l_row_idx = Vec::with_capacity(f.l_val.len());
        let mut l_val = Vec::with_capacity(f.l_val.len());
        l_col_ptr.push(0);
        for j in 0..n {
            for idx in f.l_col_ptr[j]..f.l_col_ptr[j + 1] {
                let v = f.l_val[idx];
                let r = f.l_row_idx[idx];
                assert!(r < n);
                if v != 0.0 {
                    l_row_idx.push(r as u32);
                    l_val.push(v);
                }
            }
            l_col_ptr.push(l_row_idx.len());
        }

        let mut u_col_ptr = Vec::with_capacity(n + 1);
        let mut u_row_idx = Vec::with_capacity(f.u_val.len());
        let mut u_val = Vec::with_capacity(f.u_val.len());
        u_col_ptr.push(0);
        for j in 0..n {
            for idx in f.u_col_ptr[j]..f.u_col_ptr[j + 1] {
                let v = f.u_val[idx];
                let r = f.u_row_idx[idx];
                assert!(r < n);
                if v != 0.0 {
                    u_row_idx.push(r as u32);
                    u_val.push(v);
                }
            }
            u_col_ptr.push(u_row_idx.len());
        }

        let mut qinv = vec![0usize; n];
        if f.col_perm.is_empty() {
            for (i, slot) in qinv.iter_mut().enumerate() {
                *slot = i;
            }
        } else {
            for (new_c, &old_c) in f.col_perm.iter().enumerate() {
                assert!(old_c < n);
                qinv[old_c] = new_c;
            }
        }
        assert_eq!(f.p.len(), n);
        let p: Vec<u32> = f
            .p
            .iter()
            .map(|&r| {
                assert!(r < n);
                r as u32
            })
            .collect();

        Some(Self {
            n,
            l_col_ptr,
            l_row_idx,
            l_val,
            u_col_ptr,
            u_row_idx,
            u_val,
            inv_u_diag,
            p,
            pinv: f.pinv.clone(),
            col_perm: f.col_perm.clone(),
            qinv,
        })
    }

    /// Solve `J_0 * x = rhs`, returning `y_perm = Q^T * x` in permuted column order.
    #[inline]
    pub(crate) fn solve_single_perm(&self, rhs: &[f64], y_perm: &mut [f64]) {
        let n = self.n;
        assert_eq!(rhs.len(), n);
        assert_eq!(y_perm.len(), n);
        let l_ptr = &self.l_col_ptr;
        let l_row = &self.l_row_idx;
        let l_val = &self.l_val;
        let u_ptr = &self.u_col_ptr;
        let u_row = &self.u_row_idx;
        let u_val = &self.u_val;
        let inv_d = &self.inv_u_diag;
        let p = &self.p;
        // Safety: `from_gp` validated all indices in `p`, `l_row`, `u_row` are `< n`.
        unsafe {
            for k in 0..n {
                *y_perm.get_unchecked_mut(k) = *rhs.get_unchecked(*p.get_unchecked(k) as usize);
            }
            for j in 0..n {
                let yj = *y_perm.get_unchecked(j);
                if yj != 0.0 {
                    let s = *l_ptr.get_unchecked(j);
                    let e = *l_ptr.get_unchecked(j + 1);
                    for idx in s..e {
                        let r = *l_row.get_unchecked(idx) as usize;
                        *y_perm.get_unchecked_mut(r) -= *l_val.get_unchecked(idx) * yj;
                    }
                }
            }
            for j in (0..n).rev() {
                let xj = *y_perm.get_unchecked(j) * *inv_d.get_unchecked(j);
                *y_perm.get_unchecked_mut(j) = xj;
                if xj != 0.0 {
                    let s = *u_ptr.get_unchecked(j);
                    let e = *u_ptr.get_unchecked(j + 1);
                    for idx in s..e {
                        let r = *u_row.get_unchecked(idx) as usize;
                        *y_perm.get_unchecked_mut(r) -= *u_val.get_unchecked(idx) * xj;
                    }
                }
            }
        }
    }

    /// Solve `J_0 * W = E` for `r <= 4` unit vectors `e_{rows[c]}`, returning `Q^T * W`.
    pub(crate) fn solve_multi4_unit_perm(
        &self,
        rows: &[usize; 4],
        r: usize,
        w_perm: &mut [[f64; 4]],
    ) {
        let n = self.n;
        debug_assert_eq!(w_perm.len(), n);
        w_perm.fill([0.0; 4]);
        let mut j_start = n;
        for c in 0..r {
            let pr = self.pinv[rows[c]];
            w_perm[pr][c] = 1.0;
            if pr < j_start {
                j_start = pr;
            }
        }
        solve_multi4_lu_perm_u32(
            n,
            j_start,
            &self.l_col_ptr,
            &self.l_row_idx,
            &self.l_val,
            &self.u_col_ptr,
            &self.u_row_idx,
            &self.u_val,
            &self.inv_u_diag,
            w_perm,
        );
    }

    /// Solve `J_0 * W = U` for up to 4 sparse RHS vectors, returning `Q^T * W`.
    pub(crate) fn solve_multi4_sparse_perm(
        &self,
        cols: &[&[(usize, f64)]],
        w_perm: &mut [[f64; 4]],
    ) {
        let n = self.n;
        debug_assert!(cols.len() <= 4);
        debug_assert_eq!(w_perm.len(), n);
        w_perm.fill([0.0; 4]);
        let mut j_start = n;
        for (c, entries) in cols.iter().enumerate() {
            for &(row, val) in *entries {
                let pr = self.pinv[row];
                w_perm[pr][c] += val;
                if pr < j_start {
                    j_start = pr;
                }
            }
        }
        solve_multi4_lu_perm_u32(
            n,
            j_start,
            &self.l_col_ptr,
            &self.l_row_idx,
            &self.l_val,
            &self.u_col_ptr,
            &self.u_row_idx,
            &self.u_val,
            &self.inv_u_diag,
            w_perm,
        );
    }

    #[inline]
    fn unpermute_into(&self, y_perm: &[f64], x: &mut [f64]) {
        if self.col_perm.is_empty() {
            x.copy_from_slice(y_perm);
        } else {
            for (k, &old_c) in self.col_perm.iter().enumerate() {
                x[old_c] = y_perm[k];
            }
        }
    }
}

/// Fast single-RHS solve with an unpruned `GpFactors` into permuted column coordinates.
#[inline]
fn solve_gp_perm(f: &GpFactors, inv_u_diag: &[f64], rhs: &[f64], y_perm: &mut [f64]) {
    let n = f.n;
    for k in 0..n {
        y_perm[k] = rhs[f.p[k]];
    }
    let l_ptr = &f.l_col_ptr;
    let l_row = &f.l_row_idx;
    let l_val = &f.l_val;
    for j in 0..n {
        let yj = y_perm[j];
        if yj != 0.0 {
            for idx in l_ptr[j]..l_ptr[j + 1] {
                y_perm[l_row[idx]] -= l_val[idx] * yj;
            }
        }
    }
    let u_ptr = &f.u_col_ptr;
    let u_row = &f.u_row_idx;
    let u_val = &f.u_val;
    for j in (0..n).rev() {
        let xj = y_perm[j] * inv_u_diag[j];
        y_perm[j] = xj;
        if xj != 0.0 {
            for idx in u_ptr[j]..u_ptr[j + 1] {
                y_perm[u_row[idx]] -= u_val[idx] * xj;
            }
        }
    }
}

/// Fast single-RHS solve with an unpruned `GpFactors` into original column coordinates.
#[inline]
fn solve_gp_fast(f: &GpFactors, inv_u_diag: &[f64], rhs: &[f64], x: &mut [f64], work: &mut [f64]) {
    let n = f.n;
    let y = &mut work[..n];
    solve_gp_perm(f, inv_u_diag, rhs, y);
    if f.col_perm.is_empty() {
        x.copy_from_slice(y);
    } else {
        for (k, &old_c) in f.col_perm.iter().enumerate() {
            x[old_c] = y[k];
        }
    }
}

/// Packed 4-RHS sparse solve on an unpruned `GpFactors`, returning `Q^T * W`.
fn solve_gp_multi4_sparse_perm(
    f: &GpFactors,
    inv_u_diag: &[f64],
    cols: &[&[(usize, f64)]],
    w_perm: &mut [[f64; 4]],
) {
    let n = f.n;
    debug_assert!(cols.len() <= 4);
    debug_assert_eq!(w_perm.len(), n);
    w_perm.fill([0.0; 4]);
    let mut j_start = n;
    for (c, entries) in cols.iter().enumerate() {
        for &(row, val) in *entries {
            let pr = f.pinv[row];
            w_perm[pr][c] += val;
            if pr < j_start {
                j_start = pr;
            }
        }
    }
    solve_multi4_lu_perm(
        n,
        j_start,
        &f.l_col_ptr,
        &f.l_row_idx,
        &f.l_val,
        &f.u_col_ptr,
        &f.u_row_idx,
        &f.u_val,
        inv_u_diag,
        w_perm,
    );
}

/// Reusable Good-Broyden (Type-I) inverse Jacobian rank-1 update history over a fixed
/// linear preconditioner `H_0`. Gives superlinear convergence with zero extra triangular solves.
struct BroydenBuf {
    size: usize,
    s_hist: Vec<f64>,
    u_hist: Vec<f64>,
    s_prev: Vec<f64>,
    len: usize,
    has_prev: bool,
}

impl BroydenBuf {
    fn new(size: usize) -> Self {
        Self {
            size,
            s_hist: vec![0.0; BROYDEN_MAX_HIST * size],
            u_hist: vec![0.0; BROYDEN_MAX_HIST * size],
            s_prev: vec![0.0; size],
            len: 0,
            has_prev: false,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.len = 0;
        self.has_prev = false;
    }

    #[inline]
    fn record_step(&mut self, dx: &[f64]) {
        self.s_prev.copy_from_slice(dx);
        self.has_prev = true;
    }

    /// Transform `q = H_0 * r_m` into `dx = H_m * r_m` using Good Broyden's inverse update.
    /// Returns `true` if a new rank-1 secant update was appended.
    fn apply_and_update(&mut self, q: &mut [f64]) -> bool {
        if !self.has_prev {
            return false;
        }
        let n = self.size;
        for j in 0..self.len {
            let off = j * n;
            let sj = &self.s_hist[off..off + n];
            let uj = &self.u_hist[off..off + n];
            let mut dot = 0.0;
            for k in 0..n {
                dot += sj[k] * q[k];
            }
            if dot != 0.0 {
                for k in 0..n {
                    q[k] += dot * uj[k];
                }
            }
        }
        // Now q = p = H_{m-1} * r_m. Check Good Broyden secant denominator gamma = s^T (s - p).
        if self.len >= BROYDEN_MAX_HIST {
            return false;
        }
        let mut ss = 0.0;
        let mut sp = 0.0;
        for k in 0..n {
            let sk = self.s_prev[k];
            ss += sk * sk;
            sp += sk * q[k];
        }
        let gamma = ss - sp;
        if !(ss > 0.0 && gamma.is_finite() && gamma > 0.0) {
            return false;
        }
        let scale = ss / gamma;
        if !(0.2..=5.0).contains(&scale) {
            return false;
        }
        let inv_gamma = 1.0 / gamma;
        let off = self.len * n;
        self.s_hist[off..off + n].copy_from_slice(&self.s_prev);
        let u_dst = &mut self.u_hist[off..off + n];
        for k in 0..n {
            let pk = q[k];
            u_dst[k] = pk * inv_gamma;
            q[k] = pk * scale;
        }
        self.len += 1;
        true
    }
}

/// Tiny stack-allocated dense LU with partial pivoting for `m <= N`.
struct SmallLu<const N: usize> {
    m: usize,
    lu: [[f64; N]; N],
    piv: [usize; N],
}

impl<const N: usize> SmallLu<N> {
    fn factor(m: usize, a: &[[f64; N]; N]) -> Option<Self> {
        debug_assert!(m <= N);
        let mut lu = *a;
        let mut piv = [0usize; N];
        let mut max_abs = 0.0_f64;
        for row in &lu[..m] {
            for &val in &row[..m] {
                if !val.is_finite() {
                    return None;
                }
                max_abs = max_abs.max(val.abs());
            }
        }
        if max_abs == 0.0 {
            return None;
        }
        let thresh = WOODBURY_PIVOT_TOL * max_abs;
        for k in 0..m {
            let mut best_row = k;
            let mut best_val = lu[k][k].abs();
            for i in (k + 1)..m {
                let v = lu[i][k].abs();
                if v > best_val {
                    best_val = v;
                    best_row = i;
                }
            }
            if !best_val.is_finite() || best_val <= thresh {
                return None;
            }
            piv[k] = best_row;
            if best_row != k {
                lu.swap(k, best_row);
            }
            let inv_diag = 1.0 / lu[k][k];
            if !inv_diag.is_finite() {
                return None;
            }
            for i in (k + 1)..m {
                let factor = lu[i][k] * inv_diag;
                lu[i][k] = factor;
                for j in (k + 1)..m {
                    lu[i][j] -= factor * lu[k][j];
                }
            }
        }
        Some(Self { m, lu, piv })
    }

    #[inline]
    fn solve(&self, rhs: &[f64; N]) -> Option<[f64; N]> {
        let m = self.m;
        let mut x = *rhs;
        for k in 0..m {
            let p = self.piv[k];
            if p != k {
                x.swap(k, p);
            }
        }
        for k in 0..m {
            let xk = x[k];
            for i in (k + 1)..m {
                x[i] -= self.lu[i][k] * xk;
            }
        }
        for k in (0..m).rev() {
            let mut s = x[k];
            for j in (k + 1)..m {
                s -= self.lu[k][j] * x[j];
            }
            s /= self.lu[k][k];
            if !s.is_finite() {
                return None;
            }
            x[k] = s;
        }
        Some(x)
    }
}

/// Even faster specialized 4x4 dense LU for Round 0 (pure single-branch outage).
struct Lu4 {
    r: usize,
    lu: [[f64; 4]; 4],
    piv: [usize; 4],
}

impl Lu4 {
    #[inline]
    fn factor(r: usize, a: [[f64; 4]; 4]) -> Option<Self> {
        let mut lu = a;
        let mut piv = [0usize; 4];
        let mut max_abs = 0.0_f64;
        for row in &lu[..r] {
            for &val in &row[..r] {
                if !val.is_finite() {
                    return None;
                }
                max_abs = max_abs.max(val.abs());
            }
        }
        if max_abs == 0.0 {
            return None;
        }
        let thresh = WOODBURY_PIVOT_TOL * max_abs;
        for k in 0..r {
            let mut best_row = k;
            let mut best_val = lu[k][k].abs();
            for i in (k + 1)..r {
                let v = lu[i][k].abs();
                if v > best_val {
                    best_val = v;
                    best_row = i;
                }
            }
            if !best_val.is_finite() || best_val <= thresh {
                return None;
            }
            piv[k] = best_row;
            if best_row != k {
                lu.swap(k, best_row);
            }
            let inv_diag = 1.0 / lu[k][k];
            if !inv_diag.is_finite() {
                return None;
            }
            for i in (k + 1)..r {
                let factor = lu[i][k] * inv_diag;
                lu[i][k] = factor;
                for j in (k + 1)..r {
                    lu[i][j] -= factor * lu[k][j];
                }
            }
        }
        Some(Self { r, lu, piv })
    }

    #[inline]
    fn solve(&self, rhs: [f64; 4]) -> Option<[f64; 4]> {
        let r = self.r;
        let mut x = rhs;
        for k in 0..r {
            let p = self.piv[k];
            if p != k {
                x.swap(k, p);
            }
        }
        for k in 0..r {
            let xk = x[k];
            for i in (k + 1)..r {
                x[i] -= self.lu[i][k] * xk;
            }
        }
        for k in (0..r).rev() {
            let mut s = x[k];
            for j in (k + 1)..r {
                s -= self.lu[k][j] * x[j];
            }
            s /= self.lu[k][k];
            if !s.is_finite() {
                return None;
            }
            x[k] = s;
        }
        Some(x)
    }
}

/// Keep all magnitude derivatives in the base Jacobian, even for PV buses.
/// Its PV rows still impose d|V| = b_q. Eliminating those rows before the
/// existing J0 solve just subtracts C_i * b_q from the other equations.
/// Thus A^-1 e_q = J0^-1 (e_q - C_i), and a switch replaces only one row.
/// Both J0 and the branch responses for zero PV RHS remain unchanged.
struct SwitchPlan {
    controllers: Vec<Controller>,
    slot: Vec<usize>,
    responses: Vec<f64>,
}

struct Controller {
    // e_q - C_i for a clamp, e_q for a release (original row coordinates).
    lift: Vec<(usize, f64)>,
    // dQ_i - e_q^T for a clamp, its negative for a release (permuted columns).
    change: Vec<(usize, f64)>,
}

impl SwitchPlan {
    fn new(
        grid: &Network,
        input: &[Bus],
        base: &BaseFactors,
        a: &mut CscMatrix,
        cuts: usize,
    ) -> Option<Self> {
        let mut slot = vec![FIXED; grid.buses()];
        let mut controllers = Vec::new();
        let mut by_row = vec![FIXED; base.size];
        let mut pv = vec![false; base.size];
        for (i, b) in input.iter().enumerate() {
            if b.kind != BusType::Pv {
                continue;
            }
            let q = base.index[i][1];
            pv[q] = base.base_bus[i].kind == BusType::Pv;
            if b.q_min == b.q_max || (!b.q_min.is_finite() && !b.q_max.is_finite()) {
                continue;
            }
            slot[i] = controllers.len();
            by_row[q] = controllers.len();
            controllers.push(Controller {
                lift: vec![(q, 1.0)],
                change: Vec::new(),
            });
        }
        if controllers.is_empty() {
            return None;
        }
        // Capture every controller row including couplings between PV neighbours.
        let all_pq = vec![BusType::Pq; grid.buses()];
        assemble_csc_outage(grid, &base.index, &all_pq, None, &base.v0, &base.s0, a);
        for col in 0..base.size {
            let pc = base.pruned.qinv[col];
            for k in a.col_ptr[col]..a.col_ptr[col + 1] {
                let row = a.row_idx[k];
                let val = a.values[k];
                if by_row[row] != FIXED {
                    let d = if col == row { val - 1.0 } else { val };
                    controllers[by_row[row]]
                        .change
                        .push((pc, if pv[row] { d } else { -d }));
                }
                if pv[col] && by_row[col] != FIXED && !pv[row] {
                    controllers[by_row[col]].lift.push((row, -val));
                }
            }
        }
        let mut plan = Self {
            controllers,
            slot,
            responses: Vec::new(),
        };
        // For short screens or very large grids solve just the requested
        // columns per worker. Bound shared dense storage at 64 MiB.
        let count = plan.controllers.len();
        if cuts >= 16 && cuts >= count.div_ceil(4) && count <= (8 << 20) / base.size {
            let mut work = vec![[0.0; 4]; base.size];
            let mut responses = vec![0.0; count * base.size];
            plan.solve_columns(&base.pruned, 0..count, &mut work, &mut responses);
            plan.responses = responses;
        }
        Some(plan)
    }

    fn column<'a>(&'a self, local: &'a [f64], size: usize, j: usize, id: usize) -> &'a [f64] {
        let (values, idx) = if self.responses.is_empty() {
            (local, j)
        } else {
            (self.responses.as_slice(), id)
        };
        &values[idx * size..(idx + 1) * size]
    }

    fn solve_columns(
        &self,
        factors: &PrunedFactors,
        mut ids: impl Iterator<Item = usize>,
        work: &mut [[f64; 4]],
        out: &mut [f64],
    ) {
        for dst in out.chunks_mut(4 * factors.n) {
            let mut cols: [&[(usize, f64)]; 4] = [&[]; 4];
            let count = dst.len() / factors.n;
            for col in &mut cols[..count] {
                *col = &self.controllers[ids.next().unwrap()].lift;
            }
            factors.solve_multi4_sparse_perm(&cols[..count], work);
            for (j, chunk) in dst.chunks_exact_mut(factors.n).enumerate() {
                for (v, w) in chunk.iter_mut().zip(work.iter()) {
                    *v = w[j];
                }
            }
        }
    }
}

/// Shared intact base-case factorization and state built once per `screen_into` call.
pub(crate) struct BaseFactors {
    pub(crate) base_bus: Vec<Bus>,
    pub(crate) base_limited: Vec<i8>,
    pub(crate) v0: Vec<C>,
    pub(crate) s0: Vec<C>,
    pub(crate) index: Vec<[usize; 2]>,
    pub(crate) size: usize,
    pub(crate) col_ptr: Vec<usize>,
    pub(crate) row_idx: Vec<usize>,
    pub(crate) pruned: PrunedFactors,
    pub(crate) gp_template: GpFactors,
    pub(crate) y_base_perm: Vec<f64>,
    switches: Option<SwitchPlan>,
}

/// Validate `input`, `base`, and `opts` identically to `PowerFlow::solve_once`.
pub(crate) fn validate_screen_inputs(
    grid: &Network,
    input: &[Bus],
    base: &[C],
    opts: Options,
) -> Result<(), Error> {
    let n = grid.buses();
    if input.len() != n
        || base.len() != n
        || input.iter().filter(|b| b.kind == BusType::Slack).count() != 1
        || !opts.tolerance.is_finite()
        || opts.tolerance <= 0.
        || opts.max_steps == 0
    {
        return Err(Error::Invalid(
            "invalid power flow dimensions, reference or tolerances",
        ));
    }
    for (i, b) in input.iter().enumerate() {
        if !b.p.is_finite()
            || !b.q.is_finite()
            || !b.vm.is_finite()
            || (b.kind != BusType::Pq && b.vm <= 0.)
            || b.q_min.is_nan()
            || b.q_max.is_nan()
            || b.q_min > b.q_max
            || b.q_min == f64::INFINITY
            || b.q_max == f64::NEG_INFINITY
            || !base[i].is_finite()
            || base[i] == C::ZERO
        {
            return Err(Error::Invalid("invalid bus data or starting voltage"));
        }
    }
    Ok(())
}

impl BaseFactors {
    pub(crate) fn new(
        grid: &Network,
        input: &[Bus],
        base: &[C],
        opts: Options,
        cuts: usize,
    ) -> Option<Self> {
        let n = grid.buses();
        let mut base_bus = input.to_vec();
        let mut v0 = base.to_vec();
        let mut base_limited = vec![0i8; n];
        let mut s0 = vec![C::ZERO; n];
        let warm_limits = opts.reactive_limits && grid.evaluate_csr(&v0, &mut s0).is_ok();
        let eps = opts.tolerance;
        for (i, b) in base_bus.iter_mut().enumerate() {
            if opts.reactive_limits && b.kind == BusType::Pv {
                let delta = v0[i].norm() - b.vm;
                if b.q_min == b.q_max
                    || (warm_limits && delta < -eps && (s0[i].im - b.q_max).abs() <= eps)
                {
                    base_limited[i] = 1;
                    b.q = b.q_max;
                } else if warm_limits && delta > eps && (s0[i].im - b.q_min).abs() <= eps {
                    base_limited[i] = -1;
                    b.q = b.q_min;
                }
                if base_limited[i] != 0 {
                    b.kind = BusType::Pq;
                }
            }
            if b.kind != BusType::Pq {
                v0[i] = set_magnitude(v0[i], b.vm);
            }
        }
        grid.evaluate_csr(&v0, &mut s0).ok()?;

        let (index, col_ptr, row_idx, size) =
            build_jacobian_pattern(grid, &base_bus, opts.reactive_limits);
        let mut a = CscMatrix {
            n_rows: size,
            n_cols: size,
            values: vec![0.0; row_idx.len()],
            row_idx: row_idx.clone(),
            col_ptr: col_ptr.clone(),
        };
        let kind: Vec<BusType> = base_bus.iter().map(|b| b.kind).collect();
        assemble_csc_outage(grid, &index, &kind, None, &v0, &s0, &mut a);

        let lu_opts = options();
        let order = native_lu::ordering::compute_ordering(&a, lu_opts.ordering, 1);
        let mut ws = GpWorkspace::with_capacity(size);
        let gp_template = gp_factor(&a, Some(&order.perm_c), &lu_opts, &mut ws).ok()?;
        let pruned = PrunedFactors::from_gp(&gp_template)?;

        let mut r_base = vec![0.0; size];
        for ((b, z), &[p, q]) in base_bus.iter().zip(&s0).zip(&index) {
            if p != FIXED {
                r_base[p] = b.p - z.re;
            }
            if q != FIXED {
                r_base[q] = if b.kind == BusType::Pq {
                    b.q - z.im
                } else {
                    0.0
                };
            }
        }
        let mut y_base_perm = vec![0.0; size];
        pruned.solve_single_perm(&r_base, &mut y_base_perm);
        if y_base_perm.iter().any(|x| !x.is_finite()) {
            return None;
        }

        let mut factors = Self {
            switches: None,
            base_bus,
            base_limited,
            v0,
            s0,
            index,
            size,
            col_ptr,
            row_idx,
            pruned,
            gp_template,
            y_base_perm,
        };
        if opts.reactive_limits {
            factors.switches = SwitchPlan::new(grid, input, &factors, &mut a, cuts);
        }
        Some(factors)
    }
}

/// Exact single-branch Jacobian perturbation `ΔJ_k = E_k D_k E_k^T` and initial injection shift.
pub(crate) struct BranchUpdate {
    pub(crate) r: usize,
    pub(crate) rows: [usize; 4],
    pub(crate) d: [[f64; 4]; 4],
    pub(crate) g: [f64; 4],
    local: [usize; 4],
    full_d: [[f64; 4]; 4],
    pub(crate) s_k_f: C,
    pub(crate) s_k_t: C,
}

impl BranchUpdate {
    #[inline]
    pub(crate) fn compute(
        grid: &Network,
        index: &[[usize; 2]],
        base_bus: &[Bus],
        v0: &[C],
        outage: usize,
    ) -> Self {
        let b = grid.branches[outage];
        let (f, t) = (b.from, b.to);
        let [y_ff, y_ft, y_tt, y_tf] = grid.branch_y[outage];
        let vf = v0[f];
        let vt = v0[t];
        let z_ff = vf * (y_ff * vf).conj();
        let z_ft = vf * (y_ft * vt).conj();
        let z_tf = vt * (y_tf * vf).conj();
        let z_tt = vt * (y_tt * vt).conj();
        let s_k_f = z_ff + z_ft;
        let s_k_t = z_tf + z_tt;

        let full_d = [
            [z_ft.im, -(2.0 * z_ff.re + z_ft.re), -z_ft.im, -z_ft.re],
            [-z_ft.re, -(2.0 * z_ff.im + z_ft.im), z_ft.re, -z_ft.im],
            [-z_tf.im, -z_tf.re, z_tf.im, -(2.0 * z_tt.re + z_tf.re)],
            [z_tf.re, -z_tf.im, -z_tf.re, -(2.0 * z_tt.im + z_tf.im)],
        ];
        let full_g = [s_k_f.re, s_k_f.im, s_k_t.re, s_k_t.im];

        let mut local = [0usize; 4];
        let mut rows = [0usize; 4];
        let mut r = 0usize;
        if base_bus[f].kind != BusType::Slack {
            local[r] = 0;
            rows[r] = index[f][0];
            r += 1;
        }
        if base_bus[f].kind == BusType::Pq {
            local[r] = 1;
            rows[r] = index[f][1];
            r += 1;
        }
        if base_bus[t].kind != BusType::Slack {
            local[r] = 2;
            rows[r] = index[t][0];
            r += 1;
        }
        if base_bus[t].kind == BusType::Pq {
            local[r] = 3;
            rows[r] = index[t][1];
            r += 1;
        }

        let mut d = [[0.0; 4]; 4];
        let mut g = [0.0; 4];
        for a in 0..r {
            g[a] = full_g[local[a]];
            for c in 0..r {
                d[a][c] = full_d[local[a]][local[c]];
            }
        }
        Self {
            r,
            rows,
            d,
            g,
            local,
            full_d,
            s_k_f,
            s_k_t,
        }
    }
}

/// Diagnostic counters tracking pure-Woodbury vs fallback paths.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ScreenStats {
    pub(crate) pure_woodbury: usize,
    pub(crate) extended_woodbury: usize,
    pub(crate) refactor_fallback: usize,
    pub(crate) lu_fallback: usize,
    pub(crate) r0_woodbury: usize,
    pub(crate) r0_fallback: usize,
    pub(crate) q_wb_rounds: usize,
    pub(crate) total_refactors: usize,
    pub(crate) total_frozen_steps: usize,
    pub(crate) total_wb_steps: usize,
    pub(crate) q_rounds: usize,
}

/// Per-worker reusable scratch buffers (zero heap allocation per outage after warm-up).
pub(crate) struct WoodburyWorkspace {
    w_perm: Vec<[f64; 4]>,
    extra_w_perm: Vec<f64>,
    extra_w_scratch: Vec<[f64; 4]>,
    y_perm: Vec<f64>,
    rhs: Vec<f64>,
    dx: Vec<f64>,
    v: Vec<C>,
    trial: Vec<C>,
    s: Vec<C>,
    bus: Vec<Bus>,
    kind: Vec<BusType>,
    limited: Vec<i8>,
    is_delta_clamp: Vec<bool>,
    delta_clamp: Vec<usize>,
    delta_release: Vec<usize>,
    u_cols: Vec<Vec<(usize, f64)>>,
    v_rows: Vec<Vec<(usize, f64)>>,
    broyden: BroydenBuf,
    // Lazy fallback / Round-1+ refactor buffers (allocated once per worker only if needed).
    jac_a: Option<CscMatrix>,
    gp_factors: Option<GpFactors>,
    gp_ws: Option<GpWorkspace>,
    gp_work: Vec<f64>,
    gp_inv_u_diag: Vec<f64>,
    // Snapshot of the active set and operating point where `gp_factors` was last refactored
    // for the current outage, enabling low-rank Woodbury updates on Round 2+ Q-limit switches.
    gp_ref_valid: bool,
    gp_ref_kind: Vec<BusType>,
    gp_ref_v: Vec<C>,
    gp_ref_s: Vec<C>,
    pub(crate) stats: ScreenStats,
}

impl WoodburyWorkspace {
    pub(crate) fn new(n_buses: usize, size: usize) -> Self {
        Self {
            w_perm: vec![[0.0; 4]; size],
            extra_w_perm: Vec::new(),
            extra_w_scratch: Vec::new(),
            y_perm: vec![0.0; size],
            rhs: vec![0.0; size],
            dx: vec![0.0; size],
            v: vec![C::ZERO; n_buses],
            trial: vec![C::ZERO; n_buses],
            s: vec![C::ZERO; n_buses],
            bus: Vec::with_capacity(n_buses),
            kind: vec![BusType::Pq; n_buses],
            limited: vec![0; n_buses],
            is_delta_clamp: vec![false; n_buses],
            delta_clamp: Vec::new(),
            delta_release: Vec::new(),
            u_cols: Vec::new(),
            v_rows: Vec::new(),
            broyden: BroydenBuf::new(size),
            jac_a: None,
            gp_factors: None,
            gp_ws: None,
            gp_work: Vec::new(),
            gp_inv_u_diag: Vec::new(),
            gp_ref_valid: false,
            gp_ref_kind: Vec::new(),
            gp_ref_v: Vec::new(),
            gp_ref_s: Vec::new(),
            stats: ScreenStats::default(),
        }
    }

    #[inline]
    fn compute_residual(&mut self, index: &[[usize; 2]]) -> (f64, f64) {
        let mut max = 0.0_f64;
        let mut sum = 0.0_f64;
        for ((b, z), &[p, q]) in self.bus.iter().zip(&self.s).zip(index) {
            if p != FIXED {
                let rp = b.p - z.re;
                self.rhs[p] = rp;
                max = max.max(rp.abs());
                sum += rp * rp;
            }
            if q != FIXED {
                let rq = if b.kind == BusType::Pq {
                    b.q - z.im
                } else {
                    0.0
                };
                self.rhs[q] = rq;
                max = max.max(rq.abs());
                sum += rq * rq;
            }
        }
        (max, sum)
    }

    fn ensure_refactor_buffers(&mut self, base: &BaseFactors) {
        if self.jac_a.is_none() {
            let n_buses = base.v0.len();
            self.jac_a = Some(CscMatrix {
                n_rows: base.size,
                n_cols: base.size,
                values: vec![0.0; base.row_idx.len()],
                row_idx: base.row_idx.clone(),
                col_ptr: base.col_ptr.clone(),
            });
            self.gp_factors = Some(base.gp_template.clone());
            self.gp_ws = Some(GpWorkspace::with_capacity(base.size));
            self.gp_work = vec![0.0; base.size];
            self.gp_inv_u_diag = vec![0.0; base.size];
            self.gp_ref_kind = vec![BusType::Pq; n_buses];
            self.gp_ref_v = vec![C::ZERO; n_buses];
            self.gp_ref_s = vec![C::ZERO; n_buses];
        }
    }

    /// Solve one outage in `screen_into_ref`, borrowing the solution slices directly from
    /// the worker workspace (zero per-outage heap allocations).
    pub(crate) fn solve_outage_ref<'w>(
        &'w mut self,
        grid: &Network,
        input: &[Bus],
        base: &BaseFactors,
        outage: usize,
        opts: Options,
    ) -> Result<SolutionRef<'w>, Error> {
        if outage >= grid.branches.len() {
            return Err(Error::Invalid("outage index out of range"));
        }
        if grid.bridges[outage] {
            return Err(Error::Island(outage));
        }

        let n = grid.buses();
        self.bus.clear();
        self.bus.extend_from_slice(&base.base_bus);
        for (k, b) in self.kind.iter_mut().zip(&self.bus) {
            *k = b.kind;
        }
        self.limited.copy_from_slice(&base.base_limited);
        self.v.copy_from_slice(&base.v0);
        self.gp_ref_valid = false;

        let upd = BranchUpdate::compute(grid, &base.index, &base.base_bus, &base.v0, outage);

        // Initial post-outage injections at v0: exact S_0 - ΔS_k on the two endpoints.
        // Recompute directly from surviving branches whenever cancellation was flagged
        // or before accepting a zero-step solution (prevents rounding cancellation from
        // hiding a non-zero physical residual on badly scaled parallel branches).
        let exact_outage = grid.outage_exact[outage].is_some();
        if exact_outage {
            grid.evaluate_outage(outage, &self.v, &mut self.s)?;
        } else {
            self.s.copy_from_slice(&base.s0);
            let b = grid.branches[outage];
            self.s[b.from] -= upd.s_k_f;
            self.s[b.to] -= upd.s_k_t;
        }
        let (mut mismatch, mut merit) = self.compute_residual(&base.index);
        if !exact_outage && mismatch <= opts.tolerance {
            grid.evaluate_outage(outage, &self.v, &mut self.s)?;
            let (e0, m0) = self.compute_residual(&base.index);
            mismatch = e0;
            merit = m0;
        }

        let mut steps = 0usize;
        let mut have_w_perm = false;
        let mut used_refactor = false;
        let mut used_lu = false;
        let mut used_extended_wb = false;

        // Round 0: pure low-rank Woodbury + Good Broyden over shared J_0 (no refactorization).
        if mismatch > opts.tolerance {
            let mut r0_converged = false;
            if upd.r > 0 && !exact_outage {
                base.pruned
                    .solve_multi4_unit_perm(&upd.rows, upd.r, &mut self.w_perm);
                have_w_perm = true;

                let mut z_k = [[0.0; 4]; 4];
                let mut qrows = [0usize; 4];
                for a in 0..upd.r {
                    let qr = base.pruned.qinv[upd.rows[a]];
                    qrows[a] = qr;
                    for c in 0..upd.r {
                        z_k[a][c] = self.w_perm[qr][c];
                    }
                }
                let mut cap = [[0.0; 4]; 4];
                for a in 0..upd.r {
                    for c in 0..upd.r {
                        let mut sum = if a == c { 1.0 } else { 0.0 };
                        for m in 0..upd.r {
                            sum += upd.d[a][m] * z_k[m][c];
                        }
                        cap[a][c] = sum;
                    }
                }

                if let Some(lu4) = Lu4::factor(upd.r, cap) {
                    // Iteration 0 uses y_0 = y_base + W_k * g_k with zero extra triangular solve.
                    let mut e_y0 = [0.0; 4];
                    for a in 0..upd.r {
                        let mut s_val = base.y_base_perm[qrows[a]];
                        for c in 0..upd.r {
                            s_val += z_k[a][c] * upd.g[c];
                        }
                        e_y0[a] = s_val;
                    }
                    let mut rhs_c = [0.0; 4];
                    for a in 0..upd.r {
                        let mut s_val = 0.0;
                        for m in 0..upd.r {
                            s_val += upd.d[a][m] * e_y0[m];
                        }
                        rhs_c[a] = s_val;
                    }

                    if let Some(c_wood) = lu4.solve(rhs_c) {
                        let mut w_coeff = [0.0; 4];
                        for c in 0..upd.r {
                            w_coeff[c] = upd.g[c] - c_wood[c];
                        }
                        apply_woodbury4_add(
                            base.size,
                            upd.r,
                            &base.pruned.col_perm,
                            &base.y_base_perm,
                            &self.w_perm,
                            w_coeff,
                            &mut self.dx,
                        );

                        if steps < opts.max_steps
                            && fast_step_within_trust(&base.index, &self.kind, &self.dx)
                            && candidate_step(
                                &base.index,
                                &self.kind,
                                &self.dx,
                                &self.v,
                                1.0,
                                &mut self.trial,
                            )
                            && grid.evaluate_outage(outage, &self.trial, &mut self.s).is_ok()
                        {
                            let (err, obj) = self.compute_residual(&base.index);
                            if err <= opts.tolerance {
                                std::mem::swap(&mut self.v, &mut self.trial);
                                mismatch = err;
                                steps += 1;
                                r0_converged = true;
                            } else if obj < merit * (1.0 - 1e-4) {
                                std::mem::swap(&mut self.v, &mut self.trial);
                                mismatch = err;
                                merit = obj;
                                steps += 1;
                                self.broyden.reset();
                                self.broyden.record_step(&self.dx);

                                // Subsequent Broyden-accelerated Woodbury iterations on J_0.
                                let wb_cap = opts.max_steps.min(WOODBURY_MAX_STEPS);
                                while mismatch > opts.tolerance && steps < wb_cap {
                                    // When enforcing reactive limits, skip over-refining Round 0
                                    // once mismatch <= 1e-5 and a clear Q-limit violation exists.
                                    if opts.reactive_limits
                                        && mismatch <= 1e-5
                                        && self.has_clear_q_violation(
                                            input,
                                            (10.0 * mismatch).max(opts.tolerance),
                                        )
                                    {
                                        r0_converged = true;
                                        break;
                                    }
                                    base.pruned.solve_single_perm(&self.rhs, &mut self.y_perm);
                                    let mut rhs_c = [0.0; 4];
                                    for a in 0..upd.r {
                                        let mut s_val = 0.0;
                                        for m in 0..upd.r {
                                            s_val += upd.d[a][m] * self.y_perm[qrows[m]];
                                        }
                                        rhs_c[a] = s_val;
                                    }
                                    let Some(c_wood) = lu4.solve(rhs_c) else {
                                        break;
                                    };
                                    apply_woodbury4_sub(
                                        base.size,
                                        upd.r,
                                        &base.pruned.col_perm,
                                        &self.y_perm,
                                        &self.w_perm,
                                        c_wood,
                                        &mut self.dx,
                                    );
                                    self.broyden.apply_and_update(&mut self.dx);

                                    if !fast_step_within_trust(&base.index, &self.kind, &self.dx)
                                        || !candidate_step(
                                            &base.index,
                                            &self.kind,
                                            &self.dx,
                                            &self.v,
                                            1.0,
                                            &mut self.trial,
                                        )
                                        || grid
                                            .evaluate_outage(outage, &self.trial, &mut self.s)
                                            .is_err()
                                    {
                                        grid.evaluate_outage(outage, &self.v, &mut self.s)?;
                                        let (e0, m0) = self.compute_residual(&base.index);
                                        mismatch = e0;
                                        merit = m0;
                                        break;
                                    }
                                    let (err, obj) = self.compute_residual(&base.index);
                                    if err <= opts.tolerance {
                                        std::mem::swap(&mut self.v, &mut self.trial);
                                        mismatch = err;
                                        steps += 1;
                                        r0_converged = true;
                                        break;
                                    }
                                    if obj < merit * (1.0 - 1e-4) {
                                        let fast_enough = err < 0.5 * mismatch || obj < 0.25 * merit;
                                        std::mem::swap(&mut self.v, &mut self.trial);
                                        mismatch = err;
                                        merit = obj;
                                        steps += 1;
                                        self.broyden.record_step(&self.dx);
                                        if !fast_enough {
                                            break;
                                        }
                                    } else {
                                        grid.evaluate_outage(outage, &self.v, &mut self.s)?;
                                        let (e0, m0) = self.compute_residual(&base.index);
                                        mismatch = e0;
                                        merit = m0;
                                        break;
                                    }
                                }
                            } else {
                                grid.evaluate_outage(outage, &self.v, &mut self.s)?;
                                let (e0, m0) = self.compute_residual(&base.index);
                                mismatch = e0;
                                merit = m0;
                            }
                        } else {
                            grid.evaluate_outage(outage, &self.v, &mut self.s)?;
                            let (e0, m0) = self.compute_residual(&base.index);
                            mismatch = e0;
                            merit = m0;
                        }
                    }
                }
            }

            if !r0_converged {
                self.stats.r0_fallback += 1;
                used_refactor = true;
                let (e, _m, hit_lu) = self.solve_round_refactor(
                    grid,
                    base,
                    outage,
                    opts,
                    &mut steps,
                    mismatch,
                    merit,
                )?;
                mismatch = e;
                used_lu |= hit_lu;
            } else {
                self.stats.r0_woodbury += 1;
                self.stats.total_wb_steps += steps;
            }
        } else {
            self.stats.r0_woodbury += 1;
        }

        if !opts.reactive_limits {
            if used_lu {
                self.stats.lu_fallback += 1;
            } else if used_refactor {
                self.stats.refactor_fallback += 1;
            } else {
                self.stats.pure_woodbury += 1;
            }
            return Ok(SolutionRef {
                voltage: &self.v,
                injection: &self.s,
                limited: &self.limited,
                iterations: steps,
                mismatch,
            });
        }

        // Reactive-limit outer loop.
        for _round in 1..=2 * n {
            if !self.update_reactive_limits(input, opts.tolerance) {
                if mismatch > opts.tolerance {
                    // Safety net: ensure final active set is always certified to opts.tolerance.
                    used_refactor = true;
                    let (e, _m, hit_lu) = self.solve_round_refactor(
                        grid,
                        base,
                        outage,
                        opts,
                        &mut steps,
                        mismatch,
                        merit,
                    )?;
                    mismatch = e;
                    used_lu |= hit_lu;
                    continue;
                }
                if used_lu {
                    self.stats.lu_fallback += 1;
                } else if used_refactor {
                    self.stats.refactor_fallback += 1;
                } else if used_extended_wb {
                    self.stats.extended_woodbury += 1;
                } else {
                    self.stats.pure_woodbury += 1;
                }
                return Ok(SolutionRef {
                    voltage: &self.v,
                    injection: &self.s,
                    limited: &self.limited,
                    iterations: steps,
                    mismatch,
                });
            }

            for (k, b) in self.kind.iter_mut().zip(&self.bus) {
                *k = b.kind;
            }
            self.stats.q_rounds += 1;
            grid.evaluate_outage(outage, &self.v, &mut self.s)?;
            let (e0, m0) = self.compute_residual(&base.index);
            mismatch = e0;
            merit = m0;
            if mismatch <= opts.tolerance {
                continue;
            }

            let mut round_done = false;

            // Path A: If we already refactored `gp_factors` for this outage in an earlier
            // round, check if the incremental active-set change is small enough for a
            // zero-refactor Woodbury update directly on `gp_factors`!
            if self.gp_ref_valid {
                self.delta_clamp.clear();
                self.delta_release.clear();
                for i in 0..n {
                    let bk = self.gp_ref_kind[i];
                    let nk = self.bus[i].kind;
                    if bk == BusType::Pv && nk == BusType::Pq {
                        self.delta_clamp.push(i);
                    } else if bk == BusType::Pq && nk == BusType::Pv {
                        self.delta_release.push(i);
                    }
                }
                let n_inc = self.delta_clamp.len() + self.delta_release.len();
                if n_inc > 0 && n_inc <= WOODBURY_MAX_SWITCHES {
                    if let Some((e, m)) = self.try_round_woodbury_on_gp(
                        grid,
                        base,
                        outage,
                        opts,
                        &mut steps,
                        mismatch,
                        merit,
                    )? {
                        mismatch = e;
                        merit = m;
                        round_done = mismatch <= opts.tolerance;
                        if round_done {
                            self.stats.q_wb_rounds += 1;
                        }
                    }
                }
            }

            // Path B: If not yet refactored, try extended Woodbury directly on shared `J_0`.
            if !round_done && !self.gp_ref_valid {
                self.delta_clamp.clear();
                self.delta_release.clear();
                for i in 0..n {
                    let bk = base.base_bus[i].kind;
                    let nk = self.bus[i].kind;
                    if bk == BusType::Pv && nk == BusType::Pq {
                        self.delta_clamp.push(i);
                    } else if bk == BusType::Pq && nk == BusType::Pv {
                        self.delta_release.push(i);
                    }
                }
                if self.delta_clamp.len() + self.delta_release.len() + upd.r <= ROW_UPDATE_CAP {
                    if !have_w_perm && upd.r > 0 {
                        base.pruned
                            .solve_multi4_unit_perm(&upd.rows, upd.r, &mut self.w_perm);
                        have_w_perm = true;
                    }
                    if let Some((e, m)) = self.try_round_extended_woodbury_base(
                        grid, base, outage, &upd, opts, &mut steps, mismatch, merit,
                    )? {
                        mismatch = e;
                        merit = m;
                        round_done = mismatch <= opts.tolerance;
                        if round_done {
                            used_extended_wb = true;
                            self.stats.q_wb_rounds += 1;
                        }
                    }
                }
            }

            // Path C: Same-pivot refactor + Broyden frozen-factor Newton (with LuSolver fallback).
            if !round_done {
                used_refactor = true;
                let (e, _m, hit_lu) = self.solve_round_refactor(
                    grid,
                    base,
                    outage,
                    opts,
                    &mut steps,
                    mismatch,
                    merit,
                )?;
                mismatch = e;
                used_lu |= hit_lu;
            }
        }
        Err(Error::ReactiveLimits { iterations: steps })
    }

    fn has_clear_q_violation(&self, input: &[Bus], margin: f64) -> bool {
        for (i, b) in self.bus.iter().enumerate() {
            if input[i].kind != BusType::Pv || b.q_min == b.q_max {
                continue;
            }
            let side = self.limited[i];
            if side == 0 {
                if self.s[i].im > b.q_max + margin || self.s[i].im < b.q_min - margin {
                    return true;
                }
            } else if f64::from(side) * (self.v[i].norm() - b.vm) > margin {
                return true;
            }
        }
        false
    }

    fn update_reactive_limits(&mut self, input: &[Bus], eps: f64) -> bool {
        let mut changed = false;
        for (i, b) in self.bus.iter_mut().enumerate() {
            if input[i].kind != BusType::Pv || b.q_min == b.q_max {
                continue;
            }
            let side = self.limited[i];
            if side == 0 {
                if self.s[i].im > b.q_max + eps {
                    b.q = b.q_max;
                    self.limited[i] = 1;
                } else if self.s[i].im < b.q_min - eps {
                    b.q = b.q_min;
                    self.limited[i] = -1;
                } else {
                    continue;
                }
                b.kind = BusType::Pq;
            } else if f64::from(side) * (self.v[i].norm() - b.vm) > eps {
                b.kind = BusType::Pv;
                self.limited[i] = 0;
                self.v[i] = set_magnitude(self.v[i], b.vm);
            } else {
                continue;
            }
            changed = true;
        }
        changed
    }

    /// Build sparse `u_col` and `v_row` vectors for `self.delta_clamp` and `self.delta_release`
    /// evaluated at `(v_ref, s_ref_outage)` on the post-outage network `Y_k`.
    fn build_q_switch_vectors(
        &mut self,
        grid: &Network,
        base: &BaseFactors,
        outage: usize,
        v_ref: &[C],
        s_ref_outage: &[C],
    ) -> (
        [usize; WOODBURY_MAX_SWITCHES],
        [usize; WOODBURY_MAX_SWITCHES],
    ) {
        let b_out = grid.branches[outage];
        let (f_out, t_out) = (b_out.from, b_out.to);
        let csc_slots = grid.slots[outage];
        let csr_slots = grid.csr_slots[outage];
        let dy_out = grid.branch_y[outage];
        let exact_out = grid.outage_exact[outage];

        let s_c = self.delta_clamp.len();
        let s_r = self.delta_release.len();
        for &i in &self.delta_clamp {
            self.is_delta_clamp[i] = true;
        }

        while self.u_cols.len() < s_c + s_r {
            self.u_cols.push(Vec::new());
        }
        while self.v_rows.len() < s_c {
            self.v_rows.push(Vec::new());
        }

        let mut q_clamp_perm = [0usize; WOODBURY_MAX_SWITCHES];
        let mut q_rel_perm = [0usize; WOODBURY_MAX_SWITCHES];

        for idx_c in 0..s_c {
            let i = self.delta_clamp[idx_c];
            let qi = base.index[i][1];
            q_clamp_perm[idx_c] = base.pruned.qinv[qi];

            let s_k_i = s_ref_outage[i];

            let ucol = &mut self.u_cols[idx_c];
            ucol.clear();
            for p in grid.base.col_ptr[i]..grid.base.col_ptr[i + 1] {
                let m = grid.base.row_idx[p];
                let mut y_mi = grid.base.values[p];
                if i == f_out || i == t_out {
                    for s_idx in 0..4 {
                        if p == csc_slots[s_idx] {
                            y_mi = exact_out.map_or(y_mi - dy_out[s_idx], |e| e[s_idx]);
                        }
                    }
                }
                let z = v_ref[m] * (y_mi * v_ref[i]).conj();
                let own = if m == i { s_k_i } else { C::ZERO };
                let dm = z + own;
                let [pm, qm] = base.index[m];
                if pm != FIXED {
                    ucol.push((pm, dm.re));
                }
                if qm != FIXED && self.bus[m].kind == BusType::Pq {
                    let val = if m == i { dm.im - 1.0 } else { dm.im };
                    ucol.push((qm, val));
                }
            }

            let vrow = &mut self.v_rows[idx_c];
            vrow.clear();
            for p in grid.csr_row_ptr[i]..grid.csr_row_ptr[i + 1] {
                let c = grid.csr_col_idx[p] as usize;
                let mut y_ic = grid.csr_values[p];
                if i == f_out || i == t_out {
                    for s_idx in 0..4 {
                        if p == csr_slots[s_idx] {
                            y_ic = exact_out.map_or(y_ic - dy_out[s_idx], |e| e[s_idx]);
                        }
                    }
                }
                let z = v_ref[i] * (y_ic * v_ref[c]).conj();
                let own = if c == i { s_k_i } else { C::ZERO };
                let da_im = own.re - z.re;
                let dm_im = z.im + own.im;
                let [pc, qc] = base.index[c];
                if pc != FIXED {
                    vrow.push((base.pruned.qinv[pc], da_im));
                }
                if qc != FIXED && self.bus[c].kind == BusType::Pq && !self.is_delta_clamp[c] {
                    vrow.push((base.pruned.qinv[qc], dm_im));
                }
            }
        }

        for &i in &self.delta_clamp {
            self.is_delta_clamp[i] = false;
        }

        for idx_r in 0..s_r {
            let r_bus = self.delta_release[idx_r];
            let qr = base.index[r_bus][1];
            q_rel_perm[idx_r] = base.pruned.qinv[qr];
            let ucol = &mut self.u_cols[s_c + idx_r];
            ucol.clear();
            ucol.push((qr, 1.0));
        }

        (q_clamp_perm, q_rel_perm)
    }

    /// Low-rank Woodbury + Broyden on Round 1's already-refactored `self.gp_factors`
    /// for small incremental Round 2+ Q-limit switches (`1..=WOODBURY_MAX_SWITCHES`).
    #[allow(clippy::too_many_arguments)]
    fn try_round_woodbury_on_gp(
        &mut self,
        grid: &Network,
        base: &BaseFactors,
        outage: usize,
        opts: Options,
        steps: &mut usize,
        mut mismatch: f64,
        mut merit: f64,
    ) -> Result<Option<(f64, f64)>, Error> {
        let s_c = self.delta_clamp.len();
        let s_r = self.delta_release.len();
        let m_tot = 2 * s_c + s_r;
        if m_tot == 0 || m_tot > WOODBURY_MAX_CAP_DIM {
            return Ok(None);
        }
        let size = base.size;

        // Build u_cols and v_rows at `(gp_ref_v, gp_ref_s)` where `gp_factors` was factored.
        let v_ref = std::mem::take(&mut self.gp_ref_v);
        let s_ref = std::mem::take(&mut self.gp_ref_s);
        let (q_clamp_perm, q_rel_perm) =
            self.build_q_switch_vectors(grid, base, outage, &v_ref, &s_ref);
        self.gp_ref_v = v_ref;
        self.gp_ref_s = s_ref;

        // Solve `gp_factors * W_extra = u_cols` packed 4 columns at a time.
        let n_extra = s_c + s_r;
        self.extra_w_perm.resize(n_extra * size, 0.0);
        self.extra_w_scratch.resize(size, [0.0; 4]);
        {
            let gp = self.gp_factors.as_ref().unwrap();
            let mut offset = 0;
            while offset < n_extra {
                let take = (n_extra - offset).min(4);
                let mut refs: [&[(usize, f64)]; 4] = [&[]; 4];
                for t in 0..take {
                    refs[t] = &self.u_cols[offset + t];
                }
                solve_gp_multi4_sparse_perm(
                    gp,
                    &self.gp_inv_u_diag,
                    &refs[..take],
                    &mut self.extra_w_scratch,
                );
                for t in 0..take {
                    let dst = &mut self.extra_w_perm[(offset + t) * size..(offset + t + 1) * size];
                    for m in 0..size {
                        dst[m] = self.extra_w_scratch[m][t];
                    }
                }
                offset += take;
            }
        }

        // Columns: 0..s_c = W_col, s_c..2*s_c = e_{q_clamp}, 2*s_c..2*s_c+s_r = W_rel.
        let col_entry = |col: usize, perm_row: usize| -> f64 {
            if col < s_c {
                self.extra_w_perm[col * size + perm_row]
            } else if col < 2 * s_c {
                if perm_row == q_clamp_perm[col - s_c] {
                    1.0
                } else {
                    0.0
                }
            } else {
                self.extra_w_perm[(s_c + col - 2 * s_c) * size + perm_row]
            }
        };

        let mut cap = [[0.0; WOODBURY_MAX_CAP_DIM]; WOODBURY_MAX_CAP_DIM];
        for col in 0..m_tot {
            for a in 0..s_c {
                cap[a][col] = (if a == col { 1.0 } else { 0.0 }) + col_entry(col, q_clamp_perm[a]);
            }
            for a in 0..s_c {
                let row = s_c + a;
                let mut dot = if row == col { 1.0 } else { 0.0 };
                for &(pr, val) in &self.v_rows[a] {
                    dot += val * col_entry(col, pr);
                }
                cap[row][col] = dot;
            }
            for a in 0..s_r {
                let row = 2 * s_c + a;
                cap[row][col] = col_entry(col, q_rel_perm[a]);
            }
        }

        let Some(lu) = SmallLu::factor(m_tot, &cap) else {
            return Ok(None);
        };

        self.broyden.reset();
        let wb_limit = (*steps + WOODBURY_MAX_STEPS).min(opts.max_steps);
        while mismatch > opts.tolerance && *steps < wb_limit {
            let gp = self.gp_factors.as_ref().unwrap();
            solve_gp_perm(gp, &self.gp_inv_u_diag, &self.rhs, &mut self.y_perm);

            let mut rhs_c = [0.0; WOODBURY_MAX_CAP_DIM];
            for a in 0..s_c {
                rhs_c[a] = self.y_perm[q_clamp_perm[a]];
            }
            for a in 0..s_c {
                let mut dot = 0.0;
                for &(pr, val) in &self.v_rows[a] {
                    dot += val * self.y_perm[pr];
                }
                rhs_c[s_c + a] = dot;
            }
            for a in 0..s_r {
                rhs_c[2 * s_c + a] = self.y_perm[q_rel_perm[a]];
            }

            let Some(c_vec) = lu.solve(&rhs_c) else {
                break;
            };

            for a in 0..s_c {
                let ca = c_vec[a];
                let col_slice = &self.extra_w_perm[a * size..(a + 1) * size];
                for m in 0..size {
                    self.y_perm[m] -= col_slice[m] * ca;
                }
            }
            for a in 0..s_c {
                self.y_perm[q_clamp_perm[a]] -= c_vec[s_c + a];
            }
            for a in 0..s_r {
                let ca = c_vec[2 * s_c + a];
                let col_slice = &self.extra_w_perm[(s_c + a) * size..(s_c + a + 1) * size];
                for m in 0..size {
                    self.y_perm[m] -= col_slice[m] * ca;
                }
            }
            base.pruned.unpermute_into(&self.y_perm, &mut self.dx);
            self.broyden.apply_and_update(&mut self.dx);

            if !fast_step_within_trust(&base.index, &self.kind, &self.dx)
                || !candidate_step(
                    &base.index,
                    &self.kind,
                    &self.dx,
                    &self.v,
                    1.0,
                    &mut self.trial,
                )
                || grid
                    .evaluate_outage(outage, &self.trial, &mut self.s)
                    .is_err()
            {
                grid.evaluate_outage(outage, &self.v, &mut self.s)?;
                let (e0, m0) = self.compute_residual(&base.index);
                mismatch = e0;
                merit = m0;
                break;
            }
            let (err, obj) = self.compute_residual(&base.index);
            if err <= opts.tolerance {
                std::mem::swap(&mut self.v, &mut self.trial);
                mismatch = err;
                merit = obj;
                *steps += 1;
                return Ok(Some((mismatch, merit)));
            }
            if obj < merit * (1.0 - 1e-4) {
                let fast_enough = err < 0.5 * mismatch || obj < 0.25 * merit;
                std::mem::swap(&mut self.v, &mut self.trial);
                mismatch = err;
                merit = obj;
                *steps += 1;
                self.broyden.record_step(&self.dx);
                if !fast_enough {
                    break;
                }
            } else {
                grid.evaluate_outage(outage, &self.v, &mut self.s)?;
                let (e0, m0) = self.compute_residual(&base.index);
                mismatch = e0;
                merit = m0;
                break;
            }
        }

        Ok(Some((mismatch, merit)))
    }

    /// Use one row per Q-limit switch and up to four rows per outage.
    #[allow(clippy::too_many_arguments)]
    fn try_round_extended_woodbury_base(
        &mut self,
        grid: &Network,
        base: &BaseFactors,
        outage: usize,
        upd: &BranchUpdate,
        opts: Options,
        steps: &mut usize,
        mut mismatch: f64,
        mut merit: f64,
    ) -> Result<Option<(f64, f64)>, Error> {
        let r = upd.r;
        let n_switch = self.delta_clamp.len() + self.delta_release.len();
        let rank = r + n_switch;
        let Some(plan) = &base.switches else {
            return Ok(None);
        };
        if rank == 0 || rank > ROW_UPDATE_CAP {
            return Ok(None);
        }
        let mut ids = [0; ROW_UPDATE_CAP];
        for (slot, &i) in ids
            .iter_mut()
            .zip(self.delta_clamp.iter().chain(&self.delta_release))
        {
            *slot = plan.slot[i];
            if *slot == FIXED {
                return Ok(None);
            }
        }
        let ids = &ids[..n_switch];
        let size = base.size;
        if plan.responses.is_empty() {
            self.extra_w_perm.resize(size * n_switch, 0.0);
            self.extra_w_scratch.resize(size, [0.0; 4]);
            plan.solve_columns(
                &base.pruned,
                ids.iter().copied(),
                &mut self.extra_w_scratch,
                &mut self.extra_w_perm,
            );
        }
        // Build V in J_k = A + E V. Include all four branch columns, even
        // those fixed in the intact base. A released endpoint has an identity
        // row, so suppress its branch term. A newly clamped endpoint needs it.
        while self.v_rows.len() < rank {
            self.v_rows.push(Vec::new());
        }
        let b = grid.branches[outage];
        let endpoints = [b.from, b.to];
        for row in &mut self.v_rows[..rank] {
            row.clear();
        }
        let mut append_branch = |row: usize, local: usize| {
            for j in 0..4 {
                let col = base.index[endpoints[j / 2]][j % 2];
                if col != FIXED {
                    self.v_rows[row].push((base.pruned.qinv[col], upd.full_d[local][j]));
                }
            }
        };
        for a in 0..r {
            let k = upd.local[a];
            if k % 2 == 0 || self.kind[endpoints[k / 2]] == BusType::Pq {
                append_branch(a, k);
            }
        }
        for (j, &i) in self.delta_clamp.iter().enumerate() {
            if i == b.from {
                append_branch(r + j, 1);
            }
            if i == b.to {
                append_branch(r + j, 3);
            }
        }
        for (j, &id) in ids.iter().enumerate() {
            self.v_rows[r + j].extend_from_slice(&plan.controllers[id].change);
        }
        let mut cap = [[0.0; ROW_UPDATE_CAP]; ROW_UPDATE_CAP];
        for (a, row) in self.v_rows[..rank].iter().enumerate() {
            cap[a][a] = 1.0;
            for &(p, v) in row {
                for j in 0..r {
                    cap[a][j] += v * self.w_perm[p][j];
                }
            }
            for j in 0..n_switch {
                let w = plan.column(&self.extra_w_perm, size, j, ids[j]);
                for &(p, v) in row {
                    cap[a][r + j] += v * w[p];
                }
            }
        }
        let Some(lu) = SmallLu::factor(rank, &cap) else {
            return Ok(None);
        };
        self.broyden.reset();
        let wb_limit = (*steps + WOODBURY_MAX_STEPS).min(opts.max_steps);
        while mismatch > opts.tolerance && *steps < wb_limit {
            // Eliminate the PV entries of the RHS, using dx as scratch.
            self.dx.copy_from_slice(&self.rhs);
            for &id in &ids[..self.delta_clamp.len()] {
                let lift = &plan.controllers[id].lift;
                let bq = self.rhs[lift[0].0];
                for &(p, v) in &lift[1..] {
                    self.dx[p] += bq * v;
                }
            }
            base.pruned.solve_single_perm(&self.dx, &mut self.y_perm);
            let mut projected = [0.0; ROW_UPDATE_CAP];
            for (dst, row) in projected.iter_mut().zip(&self.v_rows[..rank]) {
                for &(p, v) in row {
                    *dst += v * self.y_perm[p];
                }
            }
            let Some(c) = lu.solve(&projected) else {
                break;
            };
            if n_switch <= DIRECT_COLUMNS {
                // For short corrections, stream cached columns directly.
                for j in 0..n_switch {
                    let coeff = c[r + j];
                    let w = plan.column(&self.extra_w_perm, size, j, ids[j]);
                    for (y, w) in self.y_perm.iter_mut().zip(w) {
                        *y -= coeff * w;
                    }
                }
            } else {
                // A second sparse solve avoids scanning O(n * switches) values.
                for j in 0..r {
                    self.dx[upd.rows[j]] -= c[j];
                }
                for (j, &id) in ids.iter().enumerate() {
                    for &(p, v) in &plan.controllers[id].lift {
                        self.dx[p] -= c[r + j] * v;
                    }
                }
                base.pruned.solve_single_perm(&self.dx, &mut self.y_perm);
            }
            if n_switch <= DIRECT_COLUMNS && r > 0 {
                apply_woodbury4_sub(
                    size, r, &base.pruned.col_perm, &self.y_perm, &self.w_perm,
                    [c[0], c[1], c[2], c[3]], &mut self.dx,
                );
            } else {
                base.pruned.unpermute_into(&self.y_perm, &mut self.dx);
            }
            self.broyden.apply_and_update(&mut self.dx);

            if !fast_step_within_trust(&base.index, &self.kind, &self.dx)
                || !candidate_step(
                    &base.index,
                    &self.kind,
                    &self.dx,
                    &self.v,
                    1.0,
                    &mut self.trial,
                )
                || grid
                    .evaluate_outage(outage, &self.trial, &mut self.s)
                    .is_err()
            {
                grid.evaluate_outage(outage, &self.v, &mut self.s)?;
                let (e0, m0) = self.compute_residual(&base.index);
                mismatch = e0;
                merit = m0;
                break;
            }
            let (err, obj) = self.compute_residual(&base.index);
            if err <= opts.tolerance {
                std::mem::swap(&mut self.v, &mut self.trial);
                mismatch = err;
                merit = obj;
                *steps += 1;
                return Ok(Some((mismatch, merit)));
            }
            if obj < merit * (1.0 - 1e-4) {
                let fast_enough = err < 0.5 * mismatch || obj < 0.25 * merit;
                std::mem::swap(&mut self.v, &mut self.trial);
                mismatch = err;
                merit = obj;
                *steps += 1;
                self.broyden.record_step(&self.dx);
                if !fast_enough {
                    break;
                }
            } else {
                grid.evaluate_outage(outage, &self.v, &mut self.s)?;
                let (e0, m0) = self.compute_residual(&base.index);
                mismatch = e0;
                merit = m0;
                break;
            }
        }

        Ok(Some((mismatch, merit)))
    }

    /// Solve the current round with in-place same-pivot refactorization + Broyden-accelerated
    /// frozen-factor Dishonest-Newton, falling back seamlessly to fresh `LuSolver` pivoting.
    #[allow(clippy::too_many_arguments)]
    fn solve_round_refactor(
        &mut self,
        grid: &Network,
        base: &BaseFactors,
        outage: usize,
        opts: Options,
        steps: &mut usize,
        mut mismatch: f64,
        mut merit: f64,
    ) -> Result<(f64, f64, bool), Error> {
        self.ensure_refactor_buffers(base);
        let lu_opts = options();
        let refac_tol = default_refactor_tol(&lu_opts);

        let mut lu_fallback: Option<LuSolver> = None;
        let mut gp_valid = false;
        let mut used_lu = false;
        self.broyden.reset();

        while mismatch > opts.tolerance {
            if *steps >= opts.max_steps || !merit.is_finite() {
                return Err(Error::NoConvergence {
                    iterations: *steps,
                    mismatch,
                });
            }

            let mut used_frozen = false;
            if gp_valid && lu_fallback.is_none() {
                used_frozen = true;
                self.stats.total_frozen_steps += 1;
            } else {
                self.stats.total_refactors += 1;
                let jac_a = self.jac_a.as_mut().unwrap();
                assemble_csc_outage(
                    grid,
                    &base.index,
                    &self.kind,
                    Some(outage),
                    &self.v,
                    &self.s,
                    jac_a,
                );
                if lu_fallback.is_none() {
                    let gp = self.gp_factors.as_mut().unwrap();
                    let ws = self.gp_ws.as_mut().unwrap();
                    let ok = matches!(
                        try_refactor_same_pivots(jac_a, gp, &lu_opts, refac_tol, ws),
                        Ok(true)
                    );
                    if ok {
                        let mut inv_ok = true;
                        for (dst, &d) in self.gp_inv_u_diag.iter_mut().zip(&gp.u_diag) {
                            let inv = 1.0 / d;
                            if !inv.is_finite() {
                                inv_ok = false;
                                break;
                            }
                            *dst = inv;
                        }
                        if inv_ok {
                            gp_valid = true;
                            self.gp_ref_valid = true;
                            self.gp_ref_kind.copy_from_slice(&self.kind);
                            self.gp_ref_v.copy_from_slice(&self.v);
                            self.gp_ref_s.copy_from_slice(&self.s);
                            self.broyden.reset();
                        } else {
                            gp.source_nnz = base.gp_template.source_nnz;
                            self.gp_ref_valid = false;
                            lu_fallback = Some(LuSolver::analyze_and_factor(jac_a, options())?);
                            used_lu = true;
                        }
                    } else {
                        gp.source_nnz = base.gp_template.source_nnz;
                        self.gp_ref_valid = false;
                        lu_fallback = Some(LuSolver::analyze_and_factor(jac_a, options())?);
                        used_lu = true;
                    }
                } else {
                    self.gp_ref_valid = false;
                    let lu = lu_fallback.as_mut().unwrap();
                    if lu.refactor_values(&jac_a.values).is_err() {
                        *lu = LuSolver::analyze_and_factor(jac_a, options())?;
                    }
                }
            }

            if let Some(lu) = &mut lu_fallback {
                lu.solve_into(&self.rhs, &mut self.dx)?;
            } else {
                let gp = self.gp_factors.as_ref().unwrap();
                solve_gp_fast(
                    gp,
                    &self.gp_inv_u_diag,
                    &self.rhs,
                    &mut self.dx,
                    &mut self.gp_work,
                );
                if used_frozen {
                    self.broyden.apply_and_update(&mut self.dx);
                }
            }

            if !self.dx.iter().all(|d| d.is_finite()) {
                if used_frozen {
                    gp_valid = false;
                    continue;
                }
                if lu_fallback.is_none() {
                    let jac_a = self.jac_a.as_ref().unwrap();
                    lu_fallback = Some(LuSolver::analyze_and_factor(jac_a, options())?);
                    used_lu = true;
                    gp_valid = false;
                    self.gp_ref_valid = false;
                    continue;
                }
                return Err(Error::NonFinite);
            }

            if used_frozen {
                if fast_step_within_trust(&base.index, &self.kind, &self.dx)
                    && candidate_step(
                    &base.index,
                    &self.kind,
                    &self.dx,
                    &self.v,
                    1.0,
                    &mut self.trial,
                ) && grid
                    .evaluate_outage(outage, &self.trial, &mut self.s)
                    .is_ok()
                {
                    let (err, obj) = self.compute_residual(&base.index);
                    if err <= opts.tolerance {
                        std::mem::swap(&mut self.v, &mut self.trial);
                        mismatch = err;
                        merit = obj;
                        *steps += 1;
                        return Ok((mismatch, merit, used_lu));
                    }
                    if obj < merit * (1.0 - 1e-4) {
                        let fast_enough = err < 0.5 * mismatch || obj < 0.25 * merit;
                        std::mem::swap(&mut self.v, &mut self.trial);
                        mismatch = err;
                        merit = obj;
                        *steps += 1;
                        self.broyden.record_step(&self.dx);
                        if !fast_enough {
                            gp_valid = false;
                        }
                        continue;
                    }
                }
                grid.evaluate_outage(outage, &self.v, &mut self.s)?;
                let (e0, m0) = self.compute_residual(&base.index);
                mismatch = e0;
                merit = m0;
                gp_valid = false;
                continue;
            }

            let mut alpha = 1.0;
            let mut accepted = false;
            loop {
                if candidate_step(
                    &base.index,
                    &self.kind,
                    &self.dx,
                    &self.v,
                    alpha,
                    &mut self.trial,
                ) && grid
                    .evaluate_outage(outage, &self.trial, &mut self.s)
                    .is_ok()
                {
                    let (err, obj) = self.compute_residual(&base.index);
                    if err <= opts.tolerance || obj < merit * (1.0 - 1e-4 * alpha) {
                        std::mem::swap(&mut self.v, &mut self.trial);
                        mismatch = err;
                        merit = obj;
                        *steps += 1;
                        accepted = true;
                        gp_valid = lu_fallback.is_none() && alpha == 1.0;
                        if gp_valid {
                            self.broyden.record_step(&self.dx);
                        }
                        break;
                    }
                }
                if alpha == 1.0 && lu_fallback.is_none() {
                    let jac_a = self.jac_a.as_ref().unwrap();
                    let max_entry = f64::from_bits(
                        jac_a
                            .values
                            .iter()
                            .map(|x| x.abs().to_bits())
                            .max()
                            .unwrap_or(0),
                    );
                    let berr = native_lu::numeric::solve::compute_backward_error(
                        jac_a,
                        &self.dx,
                        &self.rhs,
                        &mut self.gp_work,
                        max_entry,
                        false,
                    );
                    if berr > lu_opts.ir_tol {
                        grid.evaluate_outage(outage, &self.v, &mut self.s)?;
                        let (e0, m0) = self.compute_residual(&base.index);
                        mismatch = e0;
                        merit = m0;
                        let jac_a = self.jac_a.as_ref().unwrap();
                        lu_fallback = Some(LuSolver::analyze_and_factor(jac_a, options())?);
                        used_lu = true;
                        gp_valid = false;
                        self.gp_ref_valid = false;
                        break;
                    }
                }
                alpha *= 0.5;
                if alpha < 1.0 / 4096.0 {
                    *steps += 1;
                    return Err(Error::NoConvergence {
                        iterations: *steps,
                        mismatch,
                    });
                }
            }
            if !accepted {
                continue;
            }
        }

        Ok((mismatch, merit, used_lu))
    }
}

#[inline]
fn apply_woodbury4_add(
    size: usize,
    r: usize,
    col_perm: &[usize],
    y_perm: &[f64],
    w_perm: &[[f64; 4]],
    c: [f64; 4],
    dx: &mut [f64],
) {
    match r {
        1 => {
            let c0 = c[0];
            if col_perm.is_empty() {
                for m in 0..size {
                    dx[m] = y_perm[m] + w_perm[m][0] * c0;
                }
            } else {
                for m in 0..size {
                    dx[col_perm[m]] = y_perm[m] + w_perm[m][0] * c0;
                }
            }
        }
        2 => {
            let (c0, c1) = (c[0], c[1]);
            if col_perm.is_empty() {
                for m in 0..size {
                    let w = w_perm[m];
                    dx[m] = y_perm[m] + w[0] * c0 + w[1] * c1;
                }
            } else {
                for m in 0..size {
                    let w = w_perm[m];
                    dx[col_perm[m]] = y_perm[m] + w[0] * c0 + w[1] * c1;
                }
            }
        }
        3 => {
            let (c0, c1, c2) = (c[0], c[1], c[2]);
            if col_perm.is_empty() {
                for m in 0..size {
                    let w = w_perm[m];
                    dx[m] = y_perm[m] + w[0] * c0 + w[1] * c1 + w[2] * c2;
                }
            } else {
                for m in 0..size {
                    let w = w_perm[m];
                    dx[col_perm[m]] = y_perm[m] + w[0] * c0 + w[1] * c1 + w[2] * c2;
                }
            }
        }
        _ => {
            let (c0, c1, c2, c3) = (c[0], c[1], c[2], c[3]);
            if col_perm.is_empty() {
                for m in 0..size {
                    let w = w_perm[m];
                    dx[m] = y_perm[m] + w[0] * c0 + w[1] * c1 + w[2] * c2 + w[3] * c3;
                }
            } else {
                for m in 0..size {
                    let w = w_perm[m];
                    dx[col_perm[m]] = y_perm[m] + w[0] * c0 + w[1] * c1 + w[2] * c2 + w[3] * c3;
                }
            }
        }
    }
}

#[inline]
fn apply_woodbury4_sub(
    size: usize,
    r: usize,
    col_perm: &[usize],
    y_perm: &[f64],
    w_perm: &[[f64; 4]],
    c: [f64; 4],
    dx: &mut [f64],
) {
    match r {
        1 => {
            let c0 = c[0];
            if col_perm.is_empty() {
                for m in 0..size {
                    dx[m] = y_perm[m] - w_perm[m][0] * c0;
                }
            } else {
                for m in 0..size {
                    dx[col_perm[m]] = y_perm[m] - w_perm[m][0] * c0;
                }
            }
        }
        2 => {
            let (c0, c1) = (c[0], c[1]);
            if col_perm.is_empty() {
                for m in 0..size {
                    let w = w_perm[m];
                    dx[m] = y_perm[m] - (w[0] * c0 + w[1] * c1);
                }
            } else {
                for m in 0..size {
                    let w = w_perm[m];
                    dx[col_perm[m]] = y_perm[m] - (w[0] * c0 + w[1] * c1);
                }
            }
        }
        3 => {
            let (c0, c1, c2) = (c[0], c[1], c[2]);
            if col_perm.is_empty() {
                for m in 0..size {
                    let w = w_perm[m];
                    dx[m] = y_perm[m] - (w[0] * c0 + w[1] * c1 + w[2] * c2);
                }
            } else {
                for m in 0..size {
                    let w = w_perm[m];
                    dx[col_perm[m]] = y_perm[m] - (w[0] * c0 + w[1] * c1 + w[2] * c2);
                }
            }
        }
        _ => {
            let (c0, c1, c2, c3) = (c[0], c[1], c[2], c[3]);
            if col_perm.is_empty() {
                for m in 0..size {
                    let w = w_perm[m];
                    dx[m] = y_perm[m] - (w[0] * c0 + w[1] * c1 + w[2] * c2 + w[3] * c3);
                }
            } else {
                for m in 0..size {
                    let w = w_perm[m];
                    dx[col_perm[m]] = y_perm[m] - (w[0] * c0 + w[1] * c1 + w[2] * c2 + w[3] * c3);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Branch, PowerFlow};

    fn test_mesh_network() -> (Network, Vec<Bus>) {
        // 5-bus meshed network with tapped phase shifter, line charging,
        // parallel circuit, PQ, PV and Slack buses covering all endpoint pairs.
        let branches = vec![
            Branch {
                from: 0,
                to: 1,
                r: 0.02,
                x: 0.08,
                charging: 0.04,
                tap: 1.03,
                shift: 0.11,
            },
            Branch {
                from: 0,
                to: 2,
                r: 0.03,
                x: 0.12,
                charging: 0.02,
                tap: 1.0,
                shift: 0.0,
            },
            Branch {
                from: 1,
                to: 2,
                r: 0.015,
                x: 0.06,
                charging: 0.03,
                tap: 0.98,
                shift: -0.07,
            },
            Branch {
                from: 1,
                to: 3,
                r: 0.025,
                x: 0.09,
                charging: 0.01,
                tap: 1.0,
                shift: 0.0,
            },
            Branch {
                from: 2,
                to: 4,
                r: 0.02,
                x: 0.10,
                charging: 0.02,
                tap: 1.02,
                shift: 0.05,
            },
            Branch {
                from: 3,
                to: 4,
                r: 0.01,
                x: 0.05,
                charging: 0.01,
                tap: 1.0,
                shift: 0.0,
            },
            Branch {
                from: 3,
                to: 4,
                r: 0.02,
                x: 0.07,
                charging: 0.015,
                tap: 1.01,
                shift: -0.04,
            },
            Branch {
                from: 1,
                to: 4,
                r: 0.03,
                x: 0.11,
                charging: 0.02,
                tap: 1.0,
                shift: 0.0,
            },
        ];
        let shunts = vec![
            C::new(0.01, -0.02),
            C::new(0.0, 0.03),
            C::new(0.02, -0.01),
            C::new(0.0, 0.0),
            C::new(0.01, 0.02),
        ];
        let grid = Network::new(shunts, branches).unwrap();
        let buses = vec![
            Bus {
                kind: BusType::Slack,
                p: 0.0,
                q: 0.0,
                vm: 1.04,
                q_min: -2.0,
                q_max: 2.0,
            },
            Bus {
                kind: BusType::Pv,
                p: 0.4,
                q: 0.0,
                vm: 1.02,
                q_min: -0.5,
                q_max: 0.5,
            },
            Bus {
                kind: BusType::Pv,
                p: 0.25,
                q: 0.0,
                vm: 1.01,
                q_min: -0.4,
                q_max: 0.4,
            },
            Bus {
                kind: BusType::Pq,
                p: -0.45,
                q: -0.2,
                vm: 1.0,
                q_min: 0.0,
                q_max: 0.0,
            },
            Bus {
                kind: BusType::Pq,
                p: -0.5,
                q: -0.25,
                vm: 1.0,
                q_min: 0.0,
                q_max: 0.0,
            },
        ];
        (grid, buses)
    }

    fn csc_to_dense(a: &CscMatrix) -> Vec<Vec<f64>> {
        let mut d = vec![vec![0.0; a.n_cols]; a.n_rows];
        for j in 0..a.n_cols {
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                d[a.row_idx[p]][j] += a.values[p];
            }
        }
        d
    }

    #[test]
    fn branch_update_matches_exact_jacobian_difference_and_woodbury_solve() {
        let (grid, buses) = test_mesh_network();
        let base_sol = PowerFlow::new(&grid)
            .solve(&buses, None, None, Options::default())
            .unwrap();
        for reactive_limits in [false, true] {
            let opts = Options {
                reactive_limits,
                ..Options::default()
            };
            let bf = BaseFactors::new(&grid, &buses, &base_sol.voltage, opts, 1).unwrap();
            let mut j0_csc = CscMatrix {
                n_rows: bf.size,
                n_cols: bf.size,
                values: vec![0.0; bf.row_idx.len()],
                row_idx: bf.row_idx.clone(),
                col_ptr: bf.col_ptr.clone(),
            };
            let kind: Vec<_> = bf.base_bus.iter().map(|b| b.kind).collect();
            assemble_csc_outage(&grid, &bf.index, &kind, None, &bf.v0, &bf.s0, &mut j0_csc);
            let j0_dense = csc_to_dense(&j0_csc);

            let mut s_out = vec![C::ZERO; grid.buses()];
            let mut w_perm = vec![[0.0; 4]; bf.size];
            let mut y_perm = vec![0.0; bf.size];
            let mut dx_wb = vec![0.0; bf.size];
            let rhs: Vec<f64> = (0..bf.size).map(|i| ((i as f64 + 1.0) * 0.37).sin()).collect();

            for k in 0..grid.branches.len() {
                if grid.bridges[k] {
                    continue;
                }
                grid.evaluate_outage(k, &bf.v0, &mut s_out).unwrap();
                let mut jk_csc = j0_csc.clone();
                assemble_csc_outage(
                    &grid,
                    &bf.index,
                    &kind,
                    Some(k),
                    &bf.v0,
                    &s_out,
                    &mut jk_csc,
                );
                let jk_dense = csc_to_dense(&jk_csc);

                let upd = BranchUpdate::compute(&grid, &bf.index, &bf.base_bus, &bf.v0, k);
                let mut reconstructed = j0_dense.clone();
                for a in 0..upd.r {
                    for c in 0..upd.r {
                        reconstructed[upd.rows[a]][upd.rows[c]] += upd.d[a][c];
                    }
                }
                let mut max_diff = 0.0_f64;
                for i in 0..bf.size {
                    for j in 0..bf.size {
                        max_diff = max_diff.max((reconstructed[i][j] - jk_dense[i][j]).abs());
                    }
                }
                assert!(
                    max_diff < 1e-13,
                    "branch {k} (limits={reactive_limits}) ΔJ mismatch {max_diff:e}"
                );

                // Verify Woodbury linear solve J_k^{-1} rhs matches exact LuSolver.
                let dx_exact = LuSolver::analyze_and_factor(&jk_csc, options())
                    .unwrap()
                    .solve(&rhs)
                    .unwrap();
                bf.pruned
                    .solve_multi4_unit_perm(&upd.rows, upd.r, &mut w_perm);
                let mut qrows = [0usize; 4];
                let mut z_k = [[0.0; 4]; 4];
                for a in 0..upd.r {
                    qrows[a] = bf.pruned.qinv[upd.rows[a]];
                    for c in 0..upd.r {
                        z_k[a][c] = w_perm[qrows[a]][c];
                    }
                }
                let mut cap = [[0.0; 4]; 4];
                for a in 0..upd.r {
                    for c in 0..upd.r {
                        let mut sum = if a == c { 1.0 } else { 0.0 };
                        for m in 0..upd.r {
                            sum += upd.d[a][m] * z_k[m][c];
                        }
                        cap[a][c] = sum;
                    }
                }
                let lu4 = Lu4::factor(upd.r, cap).unwrap();
                bf.pruned.solve_single_perm(&rhs, &mut y_perm);
                let mut rhs_c = [0.0; 4];
                for a in 0..upd.r {
                    let mut sum = 0.0;
                    for m in 0..upd.r {
                        sum += upd.d[a][m] * y_perm[qrows[m]];
                    }
                    rhs_c[a] = sum;
                }
                let c_wood = lu4.solve(rhs_c).unwrap();
                apply_woodbury4_sub(
                    bf.size,
                    upd.r,
                    &bf.pruned.col_perm,
                    &y_perm,
                    &w_perm,
                    c_wood,
                    &mut dx_wb,
                );
                let err = dx_exact
                    .iter()
                    .zip(&dx_wb)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    err < 1e-12,
                    "branch {k} (limits={reactive_limits}) Woodbury solve err {err:e}"
                );
            }
        }
    }

    #[test]
    fn screen_woodbury_matches_exact_power_flow_with_and_without_q_switches() {
        let (grid, mut buses) = test_mesh_network();
        // Tighten Q bounds on PV buses 1 and 2 so outages trigger PV->PQ switches and releases.
        buses[1].q_max = 0.12;
        buses[1].q_min = -0.05;
        buses[2].q_max = 0.15;
        buses[2].q_min = -0.02;

        for reactive_limits in [false, true] {
            let opts = Options {
                reactive_limits,
                ..Options::default()
            };
            let base_sol = PowerFlow::new(&grid)
                .solve(&buses, None, None, opts)
                .unwrap();
            let cuts: Vec<usize> = (0..grid.branches.len()).collect();
            let serial = grid.screen(&buses, &base_sol.voltage, &cuts, opts, 1);
            let parallel = grid.screen(&buses, &base_sol.voltage, &cuts, opts, 4);

            for (k, (s_res, p_res)) in serial.into_iter().zip(parallel).enumerate() {
                let exact = PowerFlow::new(&grid).solve(&buses, Some(&base_sol.voltage), Some(k), opts);
                match (s_res, p_res, exact) {
                    (Ok(s), Ok(p), Ok(e)) => {
                        assert_eq!(s.voltage, p.voltage, "1w vs 4w mismatch on cut {k}");
                        assert_eq!(s.limited, p.limited, "1w vs 4w limited mismatch on cut {k}");
                        assert_eq!(s.limited, e.limited, "woodbury vs exact limited on cut {k}");
                        let dv = s
                            .voltage
                            .iter()
                            .zip(&e.voltage)
                            .map(|(a, b)| (*a - *b).norm())
                            .fold(0.0_f64, f64::max);
                        assert!(
                            dv < 1e-10,
                            "cut {k} (limits={reactive_limits}) dv={dv:e}"
                        );
                        assert!(s.mismatch <= opts.tolerance);
                    }
                    (Err(_), Err(_), Err(_)) => {}
                    _ => panic!("outcome mismatch on cut {k} (limits={reactive_limits})"),
                }
            }
        }
    }

    #[test]
    fn simultaneous_clamps_use_one_row_each_with_and_without_cached_columns() {
        // Removing a parallel supply circuit raises Q at every generator.
        // Cover both cached corrections and the second triangular solve.
        for count in [3, DIRECT_COLUMNS + 2] {
            let line = |from, to| Branch {
                from,
                to,
                r: 0.0,
                x: 0.1,
                charging: 0.,
                tap: 1.,
                shift: 0.,
            };
            let mut lines = vec![line(0, 1), line(0, 1)];
            lines.extend((2..count + 2).map(|i| line(1, i)));
            let grid = Network::new(vec![C::ZERO; count + 2], lines).unwrap();
            let pv = Bus {
                kind: BusType::Pv,
                p: 0.0,
                q: 0.0,
                vm: 1.,
                q_min: -1.,
                q_max: 1.,
            };
            let mut buses = vec![pv; count + 2];
            buses[0].kind = BusType::Slack;
            buses[1].kind = BusType::Pq;
            buses[1].q = -0.15;
            let opts = Options {
                reactive_limits: true,
                tolerance: 1e-11,
                ..Options::default()
            };
            let mut pf = PowerFlow::new(&grid);
            let base = pf.solve(&buses, None, None, opts).unwrap();
            let cut = pf
                .solve(&buses, Some(&base.voltage), Some(0), opts)
                .unwrap();
            for i in 2..count + 2 {
                buses[i].q_max = (base.injection[i].im + cut.injection[i].im) * 0.5;
            }
            let exact = pf
                .solve(&buses, Some(&base.voltage), Some(0), opts)
                .unwrap();
            assert!(exact.limited[2..].iter().all(|&s| s == 1));
            for cuts in [1, 128] {
                let bf = BaseFactors::new(&grid, &buses, &base.voltage, opts, cuts).unwrap();
                assert_eq!(
                    bf.switches.as_ref().unwrap().responses.is_empty(),
                    cuts == 1
                );
                let mut ws = WoodburyWorkspace::new(grid.buses(), bf.size);
                let fast = ws.solve_outage_ref(&grid, &buses, &bf, 0, opts).unwrap();
                assert_eq!(fast.limited, exact.limited);
                for (a, b) in fast.voltage.iter().zip(&exact.voltage) {
                    assert!((*a - *b).norm() < 1e-10);
                }
                assert!(ws.stats.q_wb_rounds > 0);
                assert_eq!(ws.stats.total_refactors, 0);
            }
        }
    }

    #[test]
    fn small_lu_and_lu4_handle_late_row_pivots_across_ranks() {
        // Astra P1 reproducer: late pivot at k=1 swaps rows 1 and 2 after column 0 multipliers.
        let mut a4 = [[0.0; 4]; 4];
        a4[0][0] = 4.0;
        a4[1][0] = 1.0;
        a4[1][2] = 1.0;
        a4[2][0] = 2.0;
        a4[2][1] = 1.0;
        let rhs4 = [4.0, 4.0, 4.0, 0.0];
        let x4 = Lu4::factor(3, a4).unwrap().solve(rhs4).unwrap();
        for (i, &expect) in [1.0, 2.0, 3.0].iter().enumerate() {
            assert!(
                (x4[i] - expect).abs() < 1e-14,
                "Lu4 x[{i}] = {}, expected {expect}",
                x4[i]
            );
        }

        let mut am = [[0.0; WOODBURY_MAX_CAP_DIM]; WOODBURY_MAX_CAP_DIM];
        for i in 0..3 {
            for j in 0..3 {
                am[i][j] = a4[i][j];
            }
        }
        let mut rhsm = [0.0; WOODBURY_MAX_CAP_DIM];
        rhsm[0] = 4.0;
        rhsm[1] = 4.0;
        rhsm[2] = 4.0;
        let xm = SmallLu::factor(3, &am).unwrap().solve(&rhsm).unwrap();
        for (i, &expect) in [1.0, 2.0, 3.0].iter().enumerate() {
            assert!(
                (xm[i] - expect).abs() < 1e-14,
                "SmallLu x[{i}] = {}, expected {expect}",
                xm[i]
            );
        }

        // Sweep ranks 1..=WOODBURY_MAX_CAP_DIM with matrices forcing late row swaps at every step.
        for m in 1..=WOODBURY_MAX_CAP_DIM {
            let mut a = [[0.0; WOODBURY_MAX_CAP_DIM]; WOODBURY_MAX_CAP_DIM];
            let mut x_true = [0.0; WOODBURY_MAX_CAP_DIM];
            for i in 0..m {
                x_true[i] = (i as f64) + 1.0;
                // Place dominant entry on a shifted column so pivoting swaps late rows.
                let dom_col = if i == 0 {
                    0
                } else {
                    (i % (m - 1).max(1)) + 1
                };
                for j in 0..m {
                    a[i][j] = ((i * 7 + j * 13 + 1) % 11) as f64 * 0.1;
                }
                if dom_col < m {
                    a[i][dom_col] += 10.0;
                }
            }
            if m >= 3 {
                // Zero out diagonal on middle row to guarantee a late swap after column 0.
                a[1][1] = 0.0;
                a[m - 1][1] += 25.0;
            }
            let mut rhs = [0.0; WOODBURY_MAX_CAP_DIM];
            for i in 0..m {
                let mut sum = 0.0;
                for j in 0..m {
                    sum += a[i][j] * x_true[j];
                }
                rhs[i] = sum;
            }
            let sol = SmallLu::factor(m, &a).unwrap().solve(&rhs).unwrap();
            let err = (0..m)
                .map(|i| (sol[i] - x_true[i]).abs())
                .fold(0.0_f64, f64::max);
            assert!(err < 1e-11, "SmallLu rank {m} err={err:e}");
            if m <= 4 {
                let mut b4 = [[0.0; 4]; 4];
                let mut r4 = [0.0; 4];
                for i in 0..m {
                    r4[i] = rhs[i];
                    for j in 0..m {
                        b4[i][j] = a[i][j];
                    }
                }
                let sol4 = Lu4::factor(m, b4).unwrap().solve(r4).unwrap();
                let err4 = (0..m)
                    .map(|i| (sol4[i] - x_true[i]).abs())
                    .fold(0.0_f64, f64::max);
                assert!(err4 < 1e-12, "Lu4 rank {m} err={err4:e}");
            }
        }
    }

    #[test]
    fn pruned_multi4_matches_single_column_solves() {
        let (grid, buses) = test_mesh_network();
        let base_sol = PowerFlow::new(&grid)
            .solve(&buses, None, None, Options::default())
            .unwrap();
        let bf = BaseFactors::new(&grid, &buses, &base_sol.voltage, Options::default(), 1).unwrap();
        let rows = [0, 1, 2.min(bf.size - 1), 3.min(bf.size - 1)];
        let r = bf.size.min(4);
        let mut w_perm = vec![[0.0; 4]; bf.size];
        bf.pruned.solve_multi4_unit_perm(&rows, r, &mut w_perm);
        let mut rhs = vec![0.0; bf.size];
        let mut y_perm = vec![0.0; bf.size];
        for c in 0..r {
            rhs.fill(0.0);
            rhs[rows[c]] = 1.0;
            bf.pruned.solve_single_perm(&rhs, &mut y_perm);
            for m in 0..bf.size {
                assert!(
                    (w_perm[m][c] - y_perm[m]).abs() < 1e-14,
                    "multi4 vs single mismatch at ({m}, {c})"
                );
            }
        }
    }
}
