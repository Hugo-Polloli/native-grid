// Copyright (c) 2026 Hugo Polloli
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Shared runtime-dispatched x86_64 SIMD microkernels (AVX-512 / AVX2+FMA / scalar).
//!
//! All AVX2 and AVX-512 helpers are gated via `#[target_feature]` and selected via
//! `is_x86_feature_detected!` so generic-CPU wheels (`-C target-cpu=generic`) select
//! the best supported tier at runtime without illegal instructions on older CPUs.

#![allow(clippy::all)]

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::types::{M, V, ZERO_M as ZERO};

pub const SIMD_SCALAR: u8 = 0;
pub const SIMD_AVX2: u8 = 1;
pub const SIMD_AVX512: u8 = 2;

#[inline(always)]
fn max_nan(a: f64, b: f64) -> f64 {
    if b.is_nan() || b > a { b } else { a }
}

/// Detect the highest supported runtime SIMD tier on the current CPU.
///
/// The AVX-512 tier explicitly requires `avx2` as well as `avx512f`, `avx512dq`,
/// and `fma` because 256-bit AVX2 helpers are used for 4-wide tail panels and
/// 4x4 block operations inside AVX-512 routines.
#[inline(always)]
pub fn detect_simd_tier() -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            return SIMD_AVX512;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return SIMD_AVX2;
        }
    }
    SIMD_SCALAR
}

#[inline(always)]
pub fn sub_mtv_scalar(b: &mut V, a: &M, x: V) {
    for j in 0..4 {
        b[j] -= a[0][j] * x[0] + a[1][j] * x[1] + a[2][j] * x[2] + a[3][j] * x[3];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn sub_mtv_avx2(b: &mut V, a: &M, x: V) {
    let mut vb = _mm256_loadu_pd(b.as_ptr());
    let ap = a.as_ptr() as *const f64;
    vb = _mm256_fnmadd_pd(_mm256_set1_pd(x[0]), _mm256_loadu_pd(ap), vb);
    vb = _mm256_fnmadd_pd(_mm256_set1_pd(x[1]), _mm256_loadu_pd(ap.add(4)), vb);
    vb = _mm256_fnmadd_pd(_mm256_set1_pd(x[2]), _mm256_loadu_pd(ap.add(8)), vb);
    vb = _mm256_fnmadd_pd(_mm256_set1_pd(x[3]), _mm256_loadu_pd(ap.add(12)), vb);
    _mm256_storeu_pd(b.as_mut_ptr(), vb);
}

/// `b -= A^T * x` with runtime AVX2+FMA / scalar dispatch.
#[inline(always)]
pub fn sub_mtv(b: &mut V, a: &M, x: V) {
    #[cfg(target_arch = "x86_64")]
    if detect_simd_tier() >= SIMD_AVX2 {
        unsafe { sub_mtv_avx2(b, a, x); }
        return;
    }
    sub_mtv_scalar(b, a, x);
}

#[inline(always)]
pub fn add_block_4x4_scalar(dst: &mut M, src: &M) {
    for r in 0..4 {
        for c in 0..4 {
            dst[r][c] += src[r][c];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn add_block_4x4_avx2(dst: &mut M, src: &M) {
    let dp = dst.as_mut_ptr() as *mut f64;
    let sp = src.as_ptr() as *const f64;
    _mm256_storeu_pd(dp, _mm256_add_pd(_mm256_loadu_pd(dp), _mm256_loadu_pd(sp)));
    _mm256_storeu_pd(dp.add(4), _mm256_add_pd(_mm256_loadu_pd(dp.add(4)), _mm256_loadu_pd(sp.add(4))));
    _mm256_storeu_pd(dp.add(8), _mm256_add_pd(_mm256_loadu_pd(dp.add(8)), _mm256_loadu_pd(sp.add(8))));
    _mm256_storeu_pd(dp.add(12), _mm256_add_pd(_mm256_loadu_pd(dp.add(12)), _mm256_loadu_pd(sp.add(12))));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
#[inline]
pub unsafe fn add_block_4x4_avx512(dst: &mut M, src: &M) {
    let dp = dst.as_mut_ptr() as *mut f64;
    let sp = src.as_ptr() as *const f64;
    _mm512_storeu_pd(dp, _mm512_add_pd(_mm512_loadu_pd(dp), _mm512_loadu_pd(sp)));
    _mm512_storeu_pd(dp.add(8), _mm512_add_pd(_mm512_loadu_pd(dp.add(8)), _mm512_loadu_pd(sp.add(8))));
}

/// `dst += src` for a 4x4 block with runtime AVX-512 / AVX2 / scalar dispatch.
#[inline(always)]
pub fn add_block_4x4(dst: &mut M, src: &M) {
    #[cfg(target_arch = "x86_64")]
    match detect_simd_tier() {
        SIMD_AVX512 => { unsafe { add_block_4x4_avx512(dst, src); } return; }
        SIMD_AVX2 => { unsafe { add_block_4x4_avx2(dst, src); } return; }
        _ => {}
    }
    add_block_4x4_scalar(dst, src);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn mul_left_inv_avx2(inv: &M, a: &M) -> M {
    let p = inv.as_ptr() as *const f64;
    let b0 = _mm256_loadu_pd(p);
    let b1 = _mm256_loadu_pd(p.add(4));
    let b2 = _mm256_loadu_pd(p.add(8));
    let b3 = _mm256_loadu_pd(p.add(12));
    let mut out = ZERO;
    let op = out.as_mut_ptr() as *mut f64;
    for i in 0..4 {
        let mut acc = _mm256_mul_pd(_mm256_set1_pd(a[i][0]), b0);
        acc = _mm256_fmadd_pd(_mm256_set1_pd(a[i][1]), b1, acc);
        acc = _mm256_fmadd_pd(_mm256_set1_pd(a[i][2]), b2, acc);
        acc = _mm256_fmadd_pd(_mm256_set1_pd(a[i][3]), b3, acc);
        _mm256_storeu_pd(op.add(4 * i), acc);
    }
    out
}

#[inline(always)]
pub fn product(a: M, b: M) -> M {
    let mut c = ZERO;
    for i in 0..4 {
        let a0 = a[i][0]; let a1 = a[i][1]; let a2 = a[i][2]; let a3 = a[i][3];
        for j in 0..4 {
            c[i][j] = a0 * b[0][j] + a1 * b[1][j] + a2 * b[2][j] + a3 * b[3][j];
        }
    }
    c
}

#[repr(C, align(64))]
#[derive(Copy, Clone)]
pub struct AtDup {
    pub rows: [[f64; 8]; 4],
}
impl Default for AtDup {
    fn default() -> Self {
        Self { rows: [[0.0; 8]; 4] }
    }
}
impl AtDup {
    #[inline(always)]
    pub fn from_a(a: &M) -> Self {
        Self {
            rows: [
                [a[0][0], a[1][0], a[2][0], a[3][0], a[0][0], a[1][0], a[2][0], a[3][0]],
                [a[0][1], a[1][1], a[2][1], a[3][1], a[0][1], a[1][1], a[2][1], a[3][1]],
                [a[0][2], a[1][2], a[2][2], a[3][2], a[0][2], a[1][2], a[2][2], a[3][2]],
                [a[0][3], a[1][3], a[2][3], a[3][3], a[0][3], a[1][3], a[2][3], a[3][3]],
            ],
        }
    }
}

/// 64-byte-aligned pre-packed 4x4 L block for zero-shuffle AVX-512 panel updates.
#[repr(C, align(64))]
#[derive(Copy, Clone)]
pub struct PackedL {
    pub l01: [[f64; 8]; 4],
    pub l23: [[f64; 8]; 4],
}
impl Default for PackedL {
    fn default() -> Self {
        Self { l01: [[0.0; 8]; 4], l23: [[0.0; 8]; 4] }
    }
}
impl PackedL {
    #[inline(always)]
    pub fn from_l(l: &M) -> Self {
        let mut l01 = [[0.0; 8]; 4];
        let mut l23 = [[0.0; 8]; 4];
        for k in 0..4 {
            let a0 = l[0][k]; let a1 = l[1][k];
            let a2 = l[2][k]; let a3 = l[3][k];
            l01[k] = [a0, a0, a0, a0, a1, a1, a1, a1];
            l23[k] = [a2, a2, a2, a2, a3, a3, a3, a3];
        }
        Self { l01, l23 }
    }
}

#[inline(always)]
pub fn sub_mm_4x4_atdup_scalar(dst: &mut M, l: &M, at: &AtDup) {
    for r in 0..4 {
        let l0 = l[r][0]; let l1 = l[r][1]; let l2 = l[r][2]; let l3 = l[r][3];
        for s in 0..4 {
            dst[r][s] -= l0 * at.rows[0][s] + l1 * at.rows[1][s] + l2 * at.rows[2][s] + l3 * at.rows[3][s];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn sub_mm_4x4_atdup_avx2(dst: &mut M, l: &M, at: &AtDup) {
    let at0 = _mm256_load_pd(at.rows[0].as_ptr());
    let at1 = _mm256_load_pd(at.rows[1].as_ptr());
    let at2 = _mm256_load_pd(at.rows[2].as_ptr());
    let at3 = _mm256_load_pd(at.rows[3].as_ptr());
    let ptr_d = dst.as_mut_ptr() as *mut f64;
    for r in 0..4 {
        let mut d = _mm256_loadu_pd(ptr_d.add(4 * r));
        d = _mm256_fnmadd_pd(_mm256_set1_pd(l[r][0]), at0, d);
        d = _mm256_fnmadd_pd(_mm256_set1_pd(l[r][1]), at1, d);
        d = _mm256_fnmadd_pd(_mm256_set1_pd(l[r][2]), at2, d);
        d = _mm256_fnmadd_pd(_mm256_set1_pd(l[r][3]), at3, d);
        _mm256_storeu_pd(ptr_d.add(4 * r), d);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
#[inline]
pub unsafe fn sub_packed_avx512(dst: &mut M, lp: &PackedL, at: &AtDup) {
    let ptr_d = dst.as_mut_ptr() as *mut f64;
    let at0 = _mm512_load_pd(at.rows[0].as_ptr());
    let at1 = _mm512_load_pd(at.rows[1].as_ptr());
    let at2 = _mm512_load_pd(at.rows[2].as_ptr());
    let at3 = _mm512_load_pd(at.rows[3].as_ptr());
    let mut d01 = _mm512_loadu_pd(ptr_d);
    let mut d23 = _mm512_loadu_pd(ptr_d.add(8));
    d01 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l01[0].as_ptr()), at0, d01);
    d01 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l01[1].as_ptr()), at1, d01);
    d01 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l01[2].as_ptr()), at2, d01);
    d01 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l01[3].as_ptr()), at3, d01);
    d23 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l23[0].as_ptr()), at0, d23);
    d23 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l23[1].as_ptr()), at1, d23);
    d23 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l23[2].as_ptr()), at2, d23);
    d23 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l23[3].as_ptr()), at3, d23);
    _mm512_storeu_pd(ptr_d, d01);
    _mm512_storeu_pd(ptr_d.add(8), d23);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
#[inline]
pub unsafe fn sub_mm_4x4_atdup_avx512(dst: &mut M, l: &M, at: &AtDup) {
    let lp = PackedL::from_l(l);
    sub_packed_avx512(dst, &lp, at);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
pub unsafe fn panel_col_update_avx512(col_sl: &mut [M], l_pack: &[PackedL], at_q: &AtDup) {
    let at0 = _mm512_load_pd(at_q.rows[0].as_ptr());
    let at1 = _mm512_load_pd(at_q.rows[1].as_ptr());
    let at2 = _mm512_load_pd(at_q.rows[2].as_ptr());
    let at3 = _mm512_load_pd(at_q.rows[3].as_ptr());
    for (dst, lp) in col_sl.iter_mut().zip(l_pack.iter()) {
        let ptr_d = dst.as_mut_ptr() as *mut f64;
        let mut d01 = _mm512_loadu_pd(ptr_d);
        let mut d23 = _mm512_loadu_pd(ptr_d.add(8));
        d01 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l01[0].as_ptr()), at0, d01);
        d01 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l01[1].as_ptr()), at1, d01);
        d01 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l01[2].as_ptr()), at2, d01);
        d01 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l01[3].as_ptr()), at3, d01);
        d23 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l23[0].as_ptr()), at0, d23);
        d23 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l23[1].as_ptr()), at1, d23);
        d23 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l23[2].as_ptr()), at2, d23);
        d23 = _mm512_fnmadd_pd(_mm512_load_pd(lp.l23[3].as_ptr()), at3, d23);
        _mm512_storeu_pd(ptr_d, d01);
        _mm512_storeu_pd(ptr_d.add(8), d23);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn panel_col_update_avx2(col_sl: &mut [M], l_buf: &[M], at_q: &AtDup) {
    let at0 = _mm256_load_pd(at_q.rows[0].as_ptr());
    let at1 = _mm256_load_pd(at_q.rows[1].as_ptr());
    let at2 = _mm256_load_pd(at_q.rows[2].as_ptr());
    let at3 = _mm256_load_pd(at_q.rows[3].as_ptr());
    for (dst, l) in col_sl.iter_mut().zip(l_buf.iter()) {
        let ptr_d = dst.as_mut_ptr() as *mut f64;
        for r in 0..4 {
            let mut d = _mm256_loadu_pd(ptr_d.add(4 * r));
            d = _mm256_fnmadd_pd(_mm256_set1_pd(l[r][0]), at0, d);
            d = _mm256_fnmadd_pd(_mm256_set1_pd(l[r][1]), at1, d);
            d = _mm256_fnmadd_pd(_mm256_set1_pd(l[r][2]), at2, d);
            d = _mm256_fnmadd_pd(_mm256_set1_pd(l[r][3]), at3, d);
            _mm256_storeu_pd(ptr_d.add(4 * r), d);
        }
    }
}

#[inline(always)]
pub fn panel_col_update_scalar(col_sl: &mut [M], l_buf: &[M], at_q: &AtDup) {
    for (dst, l) in col_sl.iter_mut().zip(l_buf.iter()) {
        sub_mm_4x4_atdup_scalar(dst, l, at_q);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn sub_u_block_avx2(
    dst: &mut M,
    u_rm: &[f64],
    r0: usize,
    r1: usize,
    r2: usize,
    r3: usize,
    jb: usize,
) {
    let dp = dst.as_mut_ptr() as *mut f64;
    let up = u_rm.as_ptr();
    _mm256_storeu_pd(dp,         _mm256_sub_pd(_mm256_loadu_pd(dp),         _mm256_loadu_pd(up.add(r0 + jb))));
    _mm256_storeu_pd(dp.add(4),  _mm256_sub_pd(_mm256_loadu_pd(dp.add(4)),  _mm256_loadu_pd(up.add(r1 + jb))));
    _mm256_storeu_pd(dp.add(8),  _mm256_sub_pd(_mm256_loadu_pd(dp.add(8)),  _mm256_loadu_pd(up.add(r2 + jb))));
    _mm256_storeu_pd(dp.add(12), _mm256_sub_pd(_mm256_loadu_pd(dp.add(12)), _mm256_loadu_pd(up.add(r3 + jb))));
}

#[inline(always)]
pub fn sub_u_block_scalar(
    dst: &mut M,
    u_rm: &[f64],
    r0: usize,
    r1: usize,
    r2: usize,
    r3: usize,
    jb: usize,
) {
    for c in 0..4 {
        dst[0][c] -= u_rm[r0 + jb + c];
        dst[1][c] -= u_rm[r1 + jb + c];
        dst[2][c] -= u_rm[r2 + jb + c];
        dst[3][c] -= u_rm[r3 + jb + c];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
pub unsafe fn syrk_lower_rm_avx512(
    m_rows: usize,
    kw: usize,
    ld: usize,
    l_cm: &[f64],
    a_cm: &[f64],
    u_rm: &mut [f64],
    u_ld: usize,
    i_start: usize,
    i_end: usize,
) {
    let mut i = i_start;
    while i + 8 <= i_end {
        let j_limit = (i + 8).min(m_rows);
        let mut j = 0usize;
        while j + 16 <= j_limit {
            let mut c00 = _mm512_setzero_pd(); let mut c01 = _mm512_setzero_pd();
            let mut c10 = _mm512_setzero_pd(); let mut c11 = _mm512_setzero_pd();
            let mut c20 = _mm512_setzero_pd(); let mut c21 = _mm512_setzero_pd();
            let mut c30 = _mm512_setzero_pd(); let mut c31 = _mm512_setzero_pd();
            let mut c40 = _mm512_setzero_pd(); let mut c41 = _mm512_setzero_pd();
            let mut c50 = _mm512_setzero_pd(); let mut c51 = _mm512_setzero_pd();
            let mut c60 = _mm512_setzero_pd(); let mut c61 = _mm512_setzero_pd();
            let mut c70 = _mm512_setzero_pd(); let mut c71 = _mm512_setzero_pd();

            let mut l_ptr = l_cm.as_ptr().add(i);
            let mut a_ptr = a_cm.as_ptr().add(j);
            for _k in 0..kw {
                let av0 = _mm512_loadu_pd(a_ptr);
                let av1 = _mm512_loadu_pd(a_ptr.add(8));
                let l0 = _mm512_set1_pd(*l_ptr);        c00 = _mm512_fmadd_pd(l0, av0, c00); c01 = _mm512_fmadd_pd(l0, av1, c01);
                let l1 = _mm512_set1_pd(*l_ptr.add(1)); c10 = _mm512_fmadd_pd(l1, av0, c10); c11 = _mm512_fmadd_pd(l1, av1, c11);
                let l2 = _mm512_set1_pd(*l_ptr.add(2)); c20 = _mm512_fmadd_pd(l2, av0, c20); c21 = _mm512_fmadd_pd(l2, av1, c21);
                let l3 = _mm512_set1_pd(*l_ptr.add(3)); c30 = _mm512_fmadd_pd(l3, av0, c30); c31 = _mm512_fmadd_pd(l3, av1, c31);
                let l4 = _mm512_set1_pd(*l_ptr.add(4)); c40 = _mm512_fmadd_pd(l4, av0, c40); c41 = _mm512_fmadd_pd(l4, av1, c41);
                let l5 = _mm512_set1_pd(*l_ptr.add(5)); c50 = _mm512_fmadd_pd(l5, av0, c50); c51 = _mm512_fmadd_pd(l5, av1, c51);
                let l6 = _mm512_set1_pd(*l_ptr.add(6)); c60 = _mm512_fmadd_pd(l6, av0, c60); c61 = _mm512_fmadd_pd(l6, av1, c61);
                let l7 = _mm512_set1_pd(*l_ptr.add(7)); c70 = _mm512_fmadd_pd(l7, av0, c70); c71 = _mm512_fmadd_pd(l7, av1, c71);
                l_ptr = l_ptr.wrapping_add(ld);
                a_ptr = a_ptr.wrapping_add(ld);
            }
            let ub = u_rm.as_mut_ptr().add((i - i_start) * u_ld + j);
            _mm512_storeu_pd(ub, c00);              _mm512_storeu_pd(ub.add(8), c01);
            _mm512_storeu_pd(ub.add(u_ld), c10);    _mm512_storeu_pd(ub.add(u_ld + 8), c11);
            _mm512_storeu_pd(ub.add(2 * u_ld), c20); _mm512_storeu_pd(ub.add(2 * u_ld + 8), c21);
            _mm512_storeu_pd(ub.add(3 * u_ld), c30); _mm512_storeu_pd(ub.add(3 * u_ld + 8), c31);
            _mm512_storeu_pd(ub.add(4 * u_ld), c40); _mm512_storeu_pd(ub.add(4 * u_ld + 8), c41);
            _mm512_storeu_pd(ub.add(5 * u_ld), c50); _mm512_storeu_pd(ub.add(5 * u_ld + 8), c51);
            _mm512_storeu_pd(ub.add(6 * u_ld), c60); _mm512_storeu_pd(ub.add(6 * u_ld + 8), c61);
            _mm512_storeu_pd(ub.add(7 * u_ld), c70); _mm512_storeu_pd(ub.add(7 * u_ld + 8), c71);
            j += 16;
        }
        while j + 8 <= j_limit {
            let mut c0 = _mm512_setzero_pd(); let mut c1 = _mm512_setzero_pd();
            let mut c2 = _mm512_setzero_pd(); let mut c3 = _mm512_setzero_pd();
            let mut c4 = _mm512_setzero_pd(); let mut c5 = _mm512_setzero_pd();
            let mut c6 = _mm512_setzero_pd(); let mut c7 = _mm512_setzero_pd();
            let mut l_ptr = l_cm.as_ptr().add(i);
            let mut a_ptr = a_cm.as_ptr().add(j);
            for _k in 0..kw {
                let av = _mm512_loadu_pd(a_ptr);
                c0 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr), av, c0);
                c1 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(1)), av, c1);
                c2 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(2)), av, c2);
                c3 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(3)), av, c3);
                c4 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(4)), av, c4);
                c5 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(5)), av, c5);
                c6 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(6)), av, c6);
                c7 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(7)), av, c7);
                l_ptr = l_ptr.wrapping_add(ld);
                a_ptr = a_ptr.wrapping_add(ld);
            }
            let ub = u_rm.as_mut_ptr().add((i - i_start) * u_ld + j);
            _mm512_storeu_pd(ub, c0); _mm512_storeu_pd(ub.add(u_ld), c1);
            _mm512_storeu_pd(ub.add(2 * u_ld), c2); _mm512_storeu_pd(ub.add(3 * u_ld), c3);
            _mm512_storeu_pd(ub.add(4 * u_ld), c4); _mm512_storeu_pd(ub.add(5 * u_ld), c5);
            _mm512_storeu_pd(ub.add(6 * u_ld), c6); _mm512_storeu_pd(ub.add(7 * u_ld), c7);
            j += 8;
        }
        if j + 4 <= j_limit {
            let mut c0 = _mm256_setzero_pd(); let mut c1 = _mm256_setzero_pd();
            let mut c2 = _mm256_setzero_pd(); let mut c3 = _mm256_setzero_pd();
            let mut c4 = _mm256_setzero_pd(); let mut c5 = _mm256_setzero_pd();
            let mut c6 = _mm256_setzero_pd(); let mut c7 = _mm256_setzero_pd();
            let mut l_ptr = l_cm.as_ptr().add(i);
            let mut a_ptr = a_cm.as_ptr().add(j);
            for _k in 0..kw {
                let av = _mm256_loadu_pd(a_ptr);
                c0 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr), av, c0);
                c1 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(1)), av, c1);
                c2 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(2)), av, c2);
                c3 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(3)), av, c3);
                c4 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(4)), av, c4);
                c5 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(5)), av, c5);
                c6 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(6)), av, c6);
                c7 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(7)), av, c7);
                l_ptr = l_ptr.wrapping_add(ld);
                a_ptr = a_ptr.wrapping_add(ld);
            }
            let ub = u_rm.as_mut_ptr().add((i - i_start) * u_ld + j);
            _mm256_storeu_pd(ub, c0); _mm256_storeu_pd(ub.add(u_ld), c1);
            _mm256_storeu_pd(ub.add(2 * u_ld), c2); _mm256_storeu_pd(ub.add(3 * u_ld), c3);
            _mm256_storeu_pd(ub.add(4 * u_ld), c4); _mm256_storeu_pd(ub.add(5 * u_ld), c5);
            _mm256_storeu_pd(ub.add(6 * u_ld), c6); _mm256_storeu_pd(ub.add(7 * u_ld), c7);
        }
        i += 8;
    }
    if i + 4 <= i_end {
        let j_limit = (i + 4).min(m_rows);
        let mut j = 0usize;
        while j + 8 <= j_limit {
            let mut c0 = _mm512_setzero_pd(); let mut c1 = _mm512_setzero_pd();
            let mut c2 = _mm512_setzero_pd(); let mut c3 = _mm512_setzero_pd();
            let mut l_ptr = l_cm.as_ptr().add(i);
            let mut a_ptr = a_cm.as_ptr().add(j);
            for _k in 0..kw {
                let av = _mm512_loadu_pd(a_ptr);
                c0 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr), av, c0);
                c1 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(1)), av, c1);
                c2 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(2)), av, c2);
                c3 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(3)), av, c3);
                l_ptr = l_ptr.wrapping_add(ld);
                a_ptr = a_ptr.wrapping_add(ld);
            }
            let ub = u_rm.as_mut_ptr().add((i - i_start) * u_ld + j);
            _mm512_storeu_pd(ub, c0); _mm512_storeu_pd(ub.add(u_ld), c1);
            _mm512_storeu_pd(ub.add(2 * u_ld), c2); _mm512_storeu_pd(ub.add(3 * u_ld), c3);
            j += 8;
        }
        if j + 4 <= j_limit {
            let mut c0 = _mm256_setzero_pd(); let mut c1 = _mm256_setzero_pd();
            let mut c2 = _mm256_setzero_pd(); let mut c3 = _mm256_setzero_pd();
            let mut l_ptr = l_cm.as_ptr().add(i);
            let mut a_ptr = a_cm.as_ptr().add(j);
            for _k in 0..kw {
                let av = _mm256_loadu_pd(a_ptr);
                c0 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr), av, c0);
                c1 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(1)), av, c1);
                c2 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(2)), av, c2);
                c3 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(3)), av, c3);
                l_ptr = l_ptr.wrapping_add(ld);
                a_ptr = a_ptr.wrapping_add(ld);
            }
            let ub = u_rm.as_mut_ptr().add((i - i_start) * u_ld + j);
            _mm256_storeu_pd(ub, c0); _mm256_storeu_pd(ub.add(u_ld), c1);
            _mm256_storeu_pd(ub.add(2 * u_ld), c2); _mm256_storeu_pd(ub.add(3 * u_ld), c3);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn syrk_lower_rm_avx2(
    m_rows: usize,
    kw: usize,
    ld: usize,
    l_cm: &[f64],
    a_cm: &[f64],
    u_rm: &mut [f64],
    u_ld: usize,
    i_start: usize,
    i_end: usize,
) {
    let mut i = i_start;
    while i + 4 <= i_end {
        let j_limit = (i + 4).min(m_rows);
        let mut j = 0usize;
        while j + 8 <= j_limit {
            let mut c00 = _mm256_setzero_pd(); let mut c01 = _mm256_setzero_pd();
            let mut c10 = _mm256_setzero_pd(); let mut c11 = _mm256_setzero_pd();
            let mut c20 = _mm256_setzero_pd(); let mut c21 = _mm256_setzero_pd();
            let mut c30 = _mm256_setzero_pd(); let mut c31 = _mm256_setzero_pd();
            let mut l_ptr = l_cm.as_ptr().add(i);
            let mut a_ptr = a_cm.as_ptr().add(j);
            for _k in 0..kw {
                let av0 = _mm256_loadu_pd(a_ptr);
                let av1 = _mm256_loadu_pd(a_ptr.add(4));
                let l0 = _mm256_set1_pd(*l_ptr);        c00 = _mm256_fmadd_pd(l0, av0, c00); c01 = _mm256_fmadd_pd(l0, av1, c01);
                let l1 = _mm256_set1_pd(*l_ptr.add(1)); c10 = _mm256_fmadd_pd(l1, av0, c10); c11 = _mm256_fmadd_pd(l1, av1, c11);
                let l2 = _mm256_set1_pd(*l_ptr.add(2)); c20 = _mm256_fmadd_pd(l2, av0, c20); c21 = _mm256_fmadd_pd(l2, av1, c21);
                let l3 = _mm256_set1_pd(*l_ptr.add(3)); c30 = _mm256_fmadd_pd(l3, av0, c30); c31 = _mm256_fmadd_pd(l3, av1, c31);
                l_ptr = l_ptr.wrapping_add(ld);
                a_ptr = a_ptr.wrapping_add(ld);
            }
            let ub = u_rm.as_mut_ptr().add((i - i_start) * u_ld + j);
            _mm256_storeu_pd(ub, c00);              _mm256_storeu_pd(ub.add(4), c01);
            _mm256_storeu_pd(ub.add(u_ld), c10);    _mm256_storeu_pd(ub.add(u_ld + 4), c11);
            _mm256_storeu_pd(ub.add(2 * u_ld), c20); _mm256_storeu_pd(ub.add(2 * u_ld + 4), c21);
            _mm256_storeu_pd(ub.add(3 * u_ld), c30); _mm256_storeu_pd(ub.add(3 * u_ld + 4), c31);
            j += 8;
        }
        if j + 4 <= j_limit {
            let mut c0 = _mm256_setzero_pd(); let mut c1 = _mm256_setzero_pd();
            let mut c2 = _mm256_setzero_pd(); let mut c3 = _mm256_setzero_pd();
            let mut l_ptr = l_cm.as_ptr().add(i);
            let mut a_ptr = a_cm.as_ptr().add(j);
            for _k in 0..kw {
                let av = _mm256_loadu_pd(a_ptr);
                c0 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr), av, c0);
                c1 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(1)), av, c1);
                c2 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(2)), av, c2);
                c3 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(3)), av, c3);
                l_ptr = l_ptr.wrapping_add(ld);
                a_ptr = a_ptr.wrapping_add(ld);
            }
            let ub = u_rm.as_mut_ptr().add((i - i_start) * u_ld + j);
            _mm256_storeu_pd(ub, c0); _mm256_storeu_pd(ub.add(u_ld), c1);
            _mm256_storeu_pd(ub.add(2 * u_ld), c2); _mm256_storeu_pd(ub.add(3 * u_ld), c3);
        }
        i += 4;
    }
}

pub fn syrk_lower_rm_scalar(
    m_rows: usize,
    kw: usize,
    ld: usize,
    l_cm: &[f64],
    a_cm: &[f64],
    u_rm: &mut [f64],
    u_ld: usize,
    i_start: usize,
    i_end: usize,
) {
    for i in i_start..i_end {
        let j_lim = ((i / 4 + 1) * 4).min(m_rows);
        for j in 0..j_lim {
            let mut s = 0.0;
            for k in 0..kw { s += l_cm[k * ld + i] * a_cm[k * ld + j]; }
            u_rm[(i - i_start) * u_ld + j] = s;
        }
    }
}

/// Row-major lower-triangle panel SYRK (8x16 AVX-512 / 4x8 AVX2+FMA / scalar,
/// with runtime dispatch when built with `-C target-cpu=generic`).
pub fn syrk_lower_rm(
    m_rows: usize,
    kw: usize,
    ld: usize,
    l_cm: &[f64],
    a_cm: &[f64],
    u_rm: &mut [f64],
    u_ld: usize,
    i_start: usize,
    i_end: usize,
) {
    let k_len = kw.checked_mul(ld).expect("syrk_lower_rm kw * ld overflow");
    let u_len = i_end
        .checked_sub(i_start)
        .and_then(|rows| rows.checked_mul(u_ld))
        .expect("syrk_lower_rm (i_end - i_start) * u_ld overflow");
    assert!(
        i_end <= m_rows
            && (i_start % 4 == 0)
            && (i_end % 4 == 0)
            && m_rows <= ld
            && m_rows <= u_ld
            && l_cm.len() >= k_len
            && a_cm.len() >= k_len
            && u_rm.len() >= u_len
    );
    if i_start == i_end {
        return;
    }
    if kw == 0 {
        for i in i_start..i_end {
            let j_lim = ((i / 4 + 1) * 4).min(m_rows);
            let row_off = (i - i_start) * u_ld;
            u_rm[row_off..row_off + j_lim].fill(0.0);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match detect_simd_tier() {
        SIMD_AVX512 => {
            unsafe { syrk_lower_rm_avx512(m_rows, kw, ld, l_cm, a_cm, u_rm, u_ld, i_start, i_end); }
            return;
        }
        SIMD_AVX2 => {
            unsafe { syrk_lower_rm_avx2(m_rows, kw, ld, l_cm, a_cm, u_rm, u_ld, i_start, i_end); }
            return;
        }
        _ => {}
    }
    syrk_lower_rm_scalar(m_rows, kw, ld, l_cm, a_cm, u_rm, u_ld, i_start, i_end);
}

// Range-reduction (PIO2_1..PIO2_3) and minimax polynomial constants derived from
// Sun Microsystems fdlibm (e_rem_pio2.c, k_sin.c, k_cos.c):
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
// Developed at SunSoft, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this software is freely
// granted, provided that this notice is preserved.
#[inline(always)]
pub fn sincos_batch8_scalar(x: [f64; 8]) -> ([f64; 8], [f64; 8]) {
    let mut sv = [0.0; 8]; let mut cv = [0.0; 8];
    for i in 0..8 { let (s, c) = x[i].sin_cos(); sv[i] = s; cv[i] = c; }
    (sv, cv)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
pub unsafe fn sincos_batch8_avx512(x: [f64; 8]) -> ([f64; 8], [f64; 8]) {
    let mut max_abs = 0.0f64;
    for &v in &x { max_abs = max_nan(max_abs, v.abs()); }
    if max_abs > 1e5 || !max_abs.is_finite() {
        return sincos_batch8_scalar(x);
    }
    let vx = _mm512_loadu_pd(x.as_ptr());
    let inv_pio2 = _mm512_set1_pd(std::f64::consts::FRAC_2_PI);
    let q = _mm512_roundscale_pd::<0x08>(_mm512_mul_pd(vx, inv_pio2));
    let qi = _mm512_cvtpd_epi64(q);

    const PIO2_1: f64 = 1.57079632673412561417e+00;
    const PIO2_2: f64 = 6.07710050650619224932e-11;
    const PIO2_3: f64 = 2.02226624879595063154e-21;
    let mut r = _mm512_fnmadd_pd(q, _mm512_set1_pd(PIO2_1), vx);
    r = _mm512_fnmadd_pd(q, _mm512_set1_pd(PIO2_2), r);
    r = _mm512_fnmadd_pd(q, _mm512_set1_pd(PIO2_3), r);
    let r2 = _mm512_mul_pd(r, r);

    let mut sp = _mm512_fmadd_pd(_mm512_set1_pd(1.58969099521155010221e-10), r2, _mm512_set1_pd(-2.50507602534068634195e-08));
    sp = _mm512_fmadd_pd(sp, r2, _mm512_set1_pd(2.75573137070700676789e-06));
    sp = _mm512_fmadd_pd(sp, r2, _mm512_set1_pd(-1.98412698298579493134e-04));
    sp = _mm512_fmadd_pd(sp, r2, _mm512_set1_pd(8.33333333332248946124e-03));
    sp = _mm512_fmadd_pd(sp, r2, _mm512_set1_pd(-1.66666666666666324348e-01));
    let sin_r = _mm512_fmadd_pd(_mm512_mul_pd(r, r2), sp, r);

    let mut cp = _mm512_fmadd_pd(_mm512_set1_pd(-1.13585365213876817300e-11), r2, _mm512_set1_pd(2.08757232129817482790e-09));
    cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(-2.75573143513906633035e-07));
    cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(2.48015872894767294178e-05));
    cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(-1.38888888888741095749e-03));
    cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(4.16666666666666019037e-02));
    let cos_r = _mm512_fmadd_pd(_mm512_mul_pd(r2, r2), cp, _mm512_fnmadd_pd(_mm512_set1_pd(0.5), r2, _mm512_set1_pd(1.0)));

    let one_i = _mm512_set1_epi64(1);
    let two_i = _mm512_set1_epi64(2);
    let zero_i = _mm512_setzero_si512();
    let odd_mask = _mm512_cmpneq_epi64_mask(_mm512_and_si512(qi, one_i), zero_i);
    let sin_neg_mask = _mm512_cmpneq_epi64_mask(_mm512_and_si512(qi, two_i), zero_i);
    let cos_neg_mask = _mm512_cmpneq_epi64_mask(_mm512_and_si512(_mm512_add_epi64(qi, one_i), two_i), zero_i);

    let sign_bit = _mm512_castsi512_pd(_mm512_set1_epi64(i64::MIN));
    let mut sout = _mm512_mask_blend_pd(odd_mask, sin_r, cos_r);
    let mut cout = _mm512_mask_blend_pd(odd_mask, cos_r, sin_r);
    sout = _mm512_mask_xor_pd(sout, sin_neg_mask, sout, sign_bit);
    cout = _mm512_mask_xor_pd(cout, cos_neg_mask, cout, sign_bit);

    let mut sv = [0.0; 8]; let mut cv = [0.0; 8];
    _mm512_storeu_pd(sv.as_mut_ptr(), sout);
    _mm512_storeu_pd(cv.as_mut_ptr(), cout);
    (sv, cv)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sincos_batch8_avx2(x: [f64; 8]) -> ([f64; 8], [f64; 8]) {
    let mut max_abs = 0.0f64;
    for &v in &x { max_abs = max_nan(max_abs, v.abs()); }
    if max_abs > 1e5 || !max_abs.is_finite() {
        return sincos_batch8_scalar(x);
    }
    const PIO2_1: f64 = 1.57079632673412561417e+00;
    const PIO2_2: f64 = 6.07710050650619224932e-11;
    const PIO2_3: f64 = 2.02226624879595063154e-21;
    let inv_pio2 = _mm256_set1_pd(std::f64::consts::FRAC_2_PI);
    let one_i = _mm256_set1_epi64x(1);
    let two_i = _mm256_set1_epi64x(2);
    let sign_bit = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MIN));
    let mut sv = [0.0; 8]; let mut cv = [0.0; 8];
    for half in 0..2 {
        let off = half * 4;
        let vx = _mm256_loadu_pd(x.as_ptr().add(off));
        let q = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_pd(vx, inv_pio2));
        let qi = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(q));

        let mut r = _mm256_fnmadd_pd(q, _mm256_set1_pd(PIO2_1), vx);
        r = _mm256_fnmadd_pd(q, _mm256_set1_pd(PIO2_2), r);
        r = _mm256_fnmadd_pd(q, _mm256_set1_pd(PIO2_3), r);
        let r2 = _mm256_mul_pd(r, r);

        let mut sp = _mm256_fmadd_pd(_mm256_set1_pd(1.58969099521155010221e-10), r2, _mm256_set1_pd(-2.50507602534068634195e-08));
        sp = _mm256_fmadd_pd(sp, r2, _mm256_set1_pd(2.75573137070700676789e-06));
        sp = _mm256_fmadd_pd(sp, r2, _mm256_set1_pd(-1.98412698298579493134e-04));
        sp = _mm256_fmadd_pd(sp, r2, _mm256_set1_pd(8.33333333332248946124e-03));
        sp = _mm256_fmadd_pd(sp, r2, _mm256_set1_pd(-1.66666666666666324348e-01));
        let sin_r = _mm256_fmadd_pd(_mm256_mul_pd(r, r2), sp, r);

        let mut cp = _mm256_fmadd_pd(_mm256_set1_pd(-1.13585365213876817300e-11), r2, _mm256_set1_pd(2.08757232129817482790e-09));
        cp = _mm256_fmadd_pd(cp, r2, _mm256_set1_pd(-2.75573143513906633035e-07));
        cp = _mm256_fmadd_pd(cp, r2, _mm256_set1_pd(2.48015872894767294178e-05));
        cp = _mm256_fmadd_pd(cp, r2, _mm256_set1_pd(-1.38888888888741095749e-03));
        cp = _mm256_fmadd_pd(cp, r2, _mm256_set1_pd(4.16666666666666019037e-02));
        let cos_r = _mm256_fmadd_pd(_mm256_mul_pd(r2, r2), cp, _mm256_fnmadd_pd(_mm256_set1_pd(0.5), r2, _mm256_set1_pd(1.0)));

        let odd_mask = _mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(qi, one_i), one_i));
        let sin_neg_mask = _mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(qi, two_i), two_i));
        let cos_neg_mask = _mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(_mm256_add_epi64(qi, one_i), two_i), two_i));

        let mut sout = _mm256_blendv_pd(sin_r, cos_r, odd_mask);
        let mut cout = _mm256_blendv_pd(cos_r, sin_r, odd_mask);
        sout = _mm256_xor_pd(sout, _mm256_and_pd(sin_neg_mask, sign_bit));
        cout = _mm256_xor_pd(cout, _mm256_and_pd(cos_neg_mask, sign_bit));
        _mm256_storeu_pd(sv.as_mut_ptr().add(off), sout);
        _mm256_storeu_pd(cv.as_mut_ptr().add(off), cout);
    }
    (sv, cv)
}

#[inline(always)]
pub fn sincos_batch8(x: [f64; 8]) -> ([f64; 8], [f64; 8]) {
    #[cfg(target_arch = "x86_64")]
    match detect_simd_tier() {
        SIMD_AVX512 => return unsafe { sincos_batch8_avx512(x) },
        SIMD_AVX2 => return unsafe { sincos_batch8_avx2(x) },
        _ => {}
    }
    sincos_batch8_scalar(x)
}
