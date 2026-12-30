//! Verified `native-opf 1.0.0` continuous AC-OPF solver with 2-tier elastic TCRP
//! thermal and voltage slack support (zero extra KKT bus dimensions).
#![allow(clippy::all)]
// Copyright (c) 2026 Hugo Polloli
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Sparse AC-OPF solver with supernodal 4x4 block LDL^T and SIMD kernels.
//!
//! Architecture:
//! 1. IPM Math:
//!    - Unbounded non-slack bus angles per MATPOWER/PowerModels (slack angle fixed at 0)
//!    - Mehrotra Predictor-Corrector + one-sided lower-only Gondzio MCC (with double-negative guard)
//!    - Exact complete-pivoting 4x4 Bunch-Parlett inertia control + exact Newton polish (err <= 1e-2)
//!    - Fused single-backsolve monotone RECOVERY with 3x centering (0.45 * mu) and smart refinement gating
//! 2. Linear Algebra & CPU Systems:
//!    - FIFO-bucketed greedy min-fill ordering + O(n) etree postorder
//!    - O(nnz_L) etree symbolic factorization + zero-bloat subset supernodes
//!    - Tiered AVX-512 (avx512f+avx512dq+fma) / AVX2+FMA / scalar 4x4 and panel SYRK microkernels
//!    - Sparse-only original matrix storage + parallel bus-gather assembly, corrector, MCC, eq, residual
//!    - O(nnz_L) pure-Rust sparse scalar SPD LDL^T transformer start (zero SciPy dependency)
//!    - Panic-safe persistent thread pool with deterministic sn_start spillover merge

use std::cell::UnsafeCell;
pub mod spatial;
use crate::plan::{fast_min_fill_and_postorder, Supernode, SymbolicPlan};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

use crate::simd::{
    add_block_4x4, detect_simd_tier, panel_col_update_scalar, product, sincos_batch8,
    sub_mm_4x4_atdup_scalar, sub_mtv, sub_u_block_scalar, syrk_lower_rm, AtDup, PackedL,
    SIMD_AVX2, SIMD_AVX512, SIMD_SCALAR,
};
#[cfg(target_arch = "x86_64")]
use crate::simd::{
    mul_left_inv_avx2, panel_col_update_avx2, panel_col_update_avx512, sub_mm_4x4_atdup_avx2,
    sub_packed_avx512, sub_u_block_avx2,
};

type V = [f64; 4];
type M = [V; 4];
const ZERO: M = [[0.; 4]; 4];

// A bound and its multiplier can both be of order sqrt(tau) near
// degeneracy. Preserve the tolerance-squared scaling for tight restarts.
fn complementarity_floor(tol: f64) -> f64 {
    (0.1 * tol * tol).clamp(1e-23, 1e-13)
}

/// NaN-propagating maximum: unlike `f64::max` (IEEE maxNum where `0.0.max(NaN) == 0.0`),
/// any NaN input propagates as NaN so convergence checks can never falsely accept NaN.
#[inline(always)]
fn max_nan(a: f64, b: f64) -> f64 {
    if b.is_nan() || b > a { b } else { a }
}

// ============================================================================
// Global Shared Lock-Free Per-Worker Persistent Thread Pool (Panic-Safe)
// ============================================================================
#[derive(Copy, Clone)]
struct TaskPayload {
    func: fn(*const u8, usize, usize),
    data: *const u8,
}
unsafe impl Send for TaskPayload {}
unsafe impl Sync for TaskPayload {}

#[repr(C, align(128))]
struct WorkerSlot {
    gen: AtomicUsize,
    parked: AtomicBool,
    mu: Mutex<()>,
    cv: Condvar,
}

struct PoolInner {
    run_lock: Mutex<()>,
    task: UnsafeCell<TaskPayload>,
    workers: AtomicUsize,
    done: AtomicUsize,
    panicked: AtomicBool,
    slots: Vec<WorkerSlot>,
    n_threads: usize,
    shutdown: AtomicBool,
}
unsafe impl Send for PoolInner {}
unsafe impl Sync for PoolInner {}

struct ThreadPool {
    pid: u32,
    inner: Arc<PoolInner>,
    handles: Vec<JoinHandle<()>>,
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        if std::process::id() != self.pid {
            // After POSIX fork(), parent worker threads no longer exist in the child.
            return;
        }
        self.inner.shutdown.store(true, Ordering::Release);
        for slot in &self.inner.slots {
            let _guard = slot.mu.lock().unwrap_or_else(|e| e.into_inner());
            slot.cv.notify_one();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

impl ThreadPool {
    fn new(n_threads: usize) -> Self {
        let n_threads = n_threads.max(1);
        let mut slots = Vec::with_capacity(n_threads.saturating_sub(1));
        for _ in 1..n_threads {
            slots.push(WorkerSlot {
                gen: AtomicUsize::new(0),
                parked: AtomicBool::new(false),
                mu: Mutex::new(()),
                cv: Condvar::new(),
            });
        }
        let inner = Arc::new(PoolInner {
            run_lock: Mutex::new(()),
            task: UnsafeCell::new(TaskPayload {
                func: |_, _, _| {},
                data: std::ptr::null(),
            }),
            workers: AtomicUsize::new(1),
            done: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            slots,
            n_threads,
            shutdown: AtomicBool::new(false),
        });
        let mut handles = Vec::with_capacity(n_threads.saturating_sub(1));
        for tid in 1..n_threads {
            let shared = Arc::clone(&inner);
            handles.push(thread::spawn(move || {
                struct DoneGuard<'a>(&'a PoolInner);
                impl<'a> Drop for DoneGuard<'a> {
                    fn drop(&mut self) {
                        self.0.done.fetch_add(1, Ordering::Release);
                    }
                }
                let slot = &shared.slots[tid - 1];
                let mut seen = 0usize;
                loop {
                    let mut next_gen = 0usize;
                    let mut woke = false;
                    for _ in 0..3000 {
                        if shared.shutdown.load(Ordering::Relaxed) {
                            return;
                        }
                        let g = slot.gen.load(Ordering::Acquire);
                        if g != seen {
                            next_gen = g;
                            woke = true;
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    if !woke {
                        let mut guard = slot.mu.lock().unwrap_or_else(|e| e.into_inner());
                        slot.parked.store(true, Ordering::SeqCst);
                        loop {
                            let g = slot.gen.load(Ordering::SeqCst);
                            if g != seen {
                                slot.parked.store(false, Ordering::Relaxed);
                                next_gen = g;
                                break;
                            }
                            if shared.shutdown.load(Ordering::Acquire) {
                                return;
                            }
                            guard = slot.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    seen = next_gen;
                    let _done = DoneGuard(&shared);
                    let payload = unsafe { *shared.task.get() };
                    let nw = shared.workers.load(Ordering::Acquire);
                    if catch_unwind(AssertUnwindSafe(|| {
                        (payload.func)(payload.data, tid, nw);
                    }))
                    .is_err()
                    {
                        shared.panicked.store(true, Ordering::Release);
                    }
                }
            }));
        }
        Self { pid: std::process::id(), inner, handles }
    }

    // A later plan may request more chunks than this persistent pool has
    // workers. Every chunk must still be processed exactly once.
    fn run_chunks<F: Fn(usize) + Sync>(&self, chunks: usize, f: F) {
        self.run(chunks, |tid, workers| {
            for i in (tid..chunks).step_by(workers) {
                f(i);
            }
        });
    }

    fn run<F: Fn(usize, usize) + Sync>(&self, max_workers: usize, f: F) {
        let workers = max_workers.min(self.inner.n_threads).max(1);
        if workers <= 1 || std::process::id() != self.pid {
            f(0, 1);
            return;
        }
        fn trampoline<F: Fn(usize, usize) + Sync>(data: *const u8, tid: usize, nw: usize) {
            let f = unsafe { &*(data as *const F) };
            f(tid, nw);
        }
        struct WaitGuard<'a> {
            inner: &'a PoolInner,
            target: usize,
        }
        impl<'a> Drop for WaitGuard<'a> {
            fn drop(&mut self) {
                let mut spins = 0u32;
                while self.inner.done.load(Ordering::Acquire) < self.target {
                    if spins < 4000 {
                        std::hint::spin_loop();
                        spins += 1;
                    } else {
                        thread::yield_now();
                    }
                }
            }
        }
        let _run_guard = self.inner.run_lock.lock().unwrap_or_else(|e| e.into_inner());
        // Write only the non-atomic payload; synchronization atomics live outside UnsafeCell.
        unsafe {
            *self.inner.task.get() = TaskPayload {
                func: trampoline::<F>,
                data: (&f as *const F) as *const u8,
            };
        }
        self.inner.panicked.store(false, Ordering::Relaxed);
        self.inner.workers.store(workers, Ordering::Release);
        self.inner.done.store(0, Ordering::Release);
        std::sync::atomic::fence(Ordering::SeqCst);
        let wait_guard = WaitGuard {
            inner: &self.inner,
            target: workers - 1,
        };
        for tid in 1..workers {
            let slot = &self.inner.slots[tid - 1];
            let g = slot.gen.load(Ordering::Relaxed) + 1;
            slot.gen.store(g, Ordering::SeqCst);
            if slot.parked.load(Ordering::SeqCst) {
                let _guard = slot.mu.lock().unwrap_or_else(|e| e.into_inner());
                slot.cv.notify_one();
            }
        }
        f(0, workers);
        drop(wait_guard);
        if self.inner.panicked.load(Ordering::Acquire) {
            panic!("worker thread panicked during parallel region");
        }
    }
}

/// Detect SMT threads per physical core so non-SMT CPUs (ARM64, Apple Silicon,
/// non-SMT x86 VMs, Arrow Lake) do not lose half their physical cores by default.
fn detect_threads_per_core() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__cpuid, __cpuid_count};
        // Safe in Rust 1.94+, unsafe in older Rust 1.79-1.93.
        #[allow(unused_unsafe)]
        unsafe {
            let leaf0 = __cpuid(0);
            // GenuineIntel: EBX="Genu", EDX="ineI", ECX="ntel"
            let is_intel = leaf0.ebx == 0x756e_6547 && leaf0.edx == 0x4965_6e69 && leaf0.ecx == 0x6c65_746e;
            // AuthenticAMD: EBX="Auth", EDX="enti", ECX="cAMD"
            let is_amd = leaf0.ebx == 0x6874_7541 && leaf0.edx == 0x6974_6e65 && leaf0.ecx == 0x444d_4163;
            if is_amd {
                let ext0 = __cpuid(0x8000_0000);
                if ext0.eax >= 0x8000_001E {
                    let topo = __cpuid(0x8000_001E);
                    let tpc = (((topo.ebx >> 8) & 0xFF) + 1) as usize;
                    if (1..=4).contains(&tpc) {
                        return tpc;
                    }
                }
            } else if is_intel && leaf0.eax >= 0x0B {
                let smt = __cpuid_count(0x0B, 0);
                let level_type = (smt.ecx >> 8) & 0xFF;
                let tpc = (smt.ebx & 0xFFFF) as usize;
                if level_type == 1 && (1..=4).contains(&tpc) {
                    return tpc;
                }
            }
        }
        1
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        1
    }
}

fn configured_threads() -> usize {
    let avail = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let tpc = detect_threads_per_core();
    let phys = (avail / tpc).clamp(1, 8);
    if let Ok(s) = std::env::var("OPF_THREADS") {
        if let Ok(v) = s.parse::<usize>() {
            return v.clamp(1, avail.min(16));
        }
    }
    phys
}

static GLOBAL_POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();

#[inline]
fn get_pool(n_threads: usize) -> Option<&'static ThreadPool> {
    if n_threads <= 1 {
        return None;
    }
    let pool = GLOBAL_POOL
        .get_or_init(|| {
            let avail = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            let max_t = avail.min(16);
            if max_t > 1 {
                Some(ThreadPool::new(max_t))
            } else {
                None
            }
        })
        .as_ref()?;
    // After POSIX fork(), worker threads spawned in the parent do not exist in the child.
    // Fall back cleanly to sequential execution instead of spinning forever on missing workers.
    if std::process::id() != pool.pid {
        return None;
    }
    Some(pool)
}

// ============================================================================
// Scalar 4x4 Helpers (SIMD kernels live in `crate::simd`)
// ============================================================================
#[inline(always)]
fn dot4(u: V, v: V) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2] + u[3] * v[3]
}

/// b -= A * x (4 independent FMA chains)
#[inline(always)]
fn sub_mv(b: &mut V, a: &M, x: V) {
    let x0 = x[0]; let x1 = x[1]; let x2 = x[2]; let x3 = x[3];
    b[0] -= a[0][0].mul_add(x0, a[0][1].mul_add(x1, a[0][2].mul_add(x2, a[0][3] * x3)));
    b[1] -= a[1][0].mul_add(x0, a[1][1].mul_add(x1, a[1][2].mul_add(x2, a[1][3] * x3)));
    b[2] -= a[2][0].mul_add(x0, a[2][1].mul_add(x1, a[2][2].mul_add(x2, a[2][3] * x3)));
    b[3] -= a[3][0].mul_add(x0, a[3][1].mul_add(x1, a[3][2].mul_add(x2, a[3][3] * x3)));
}

#[inline(always)]
fn mul_mv(a: &M, x: V) -> V {
    let x0 = x[0]; let x1 = x[1]; let x2 = x[2]; let x3 = x[3];
    [
        a[0][0].mul_add(x0, a[0][1].mul_add(x1, a[0][2].mul_add(x2, a[0][3] * x3))),
        a[1][0].mul_add(x0, a[1][1].mul_add(x1, a[1][2].mul_add(x2, a[1][3] * x3))),
        a[2][0].mul_add(x0, a[2][1].mul_add(x1, a[2][2].mul_add(x2, a[2][3] * x3))),
        a[3][0].mul_add(x0, a[3][1].mul_add(x1, a[3][2].mul_add(x2, a[3][3] * x3))),
    ]
}

#[inline(always)]
fn inverse_4x4(mut a: M) -> Option<M> {
    let mut b = ZERO;
    let mut scale = [0.0_f64; 4];
    for i in 0..4 {
        b[i][i] = 1.;
        let s = a[i][0].abs().max(a[i][1].abs()).max(a[i][2].abs()).max(a[i][3].abs());
        if s == 0. || !s.is_finite() { return None; }
        scale[i] = s.recip();
    }
    for k in 0..4 {
        let mut p = k;
        let mut best = a[k][k].abs() * scale[k];
        for i in (k + 1)..4 {
            let v = a[i][k].abs() * scale[i];
            if v > best { best = v; p = i; }
        }
        if p != k { a.swap(p, k); b.swap(p, k); scale.swap(p, k); }
        let r = a[k][k].recip();
        if !r.is_finite() { return None; }
        for j in 0..4 { a[k][j] *= r; b[k][j] *= r; }
        for i in 0..4 {
            if i == k { continue; }
            let f = a[i][k];
            for j in 0..4 { a[i][j] -= f * a[k][j]; b[i][j] -= f * b[k][j]; }
        }
    }
    Some(b)
}

/// Complete-pivoting symmetric 4x4 Bunch-Parlett LDL^T inverse + exact inertia count.
/// Zero inertia misclassification and zero structural O(1)-O(1) Schur cancellation.
#[inline]
fn factor_4x4_sym(mut a: M) -> Option<(M, usize)> {
    for i in 0..4 {
        for j in 0..i {
            let v = 0.5 * (a[i][j] + a[j][i]);
            a[i][j] = v; a[j][i] = v;
        }
    }
    let mut perm = [0usize, 1, 2, 3];
    let mut l_mat = [[0.0f64; 4]; 4];
    for i in 0..4 { l_mat[i][i] = 1.0; }
    let mut dinv = ZERO;
    let mut neg = 0usize;
    let mut k = 0usize;

    while k < 4 {
        let (mut d, mut p, mut q) = (k, k, k);
        let mut off = 0.0f64;
        for i in k..4 {
            if a[i][i].abs() > a[d][d].abs() { d = i; }
            for j in k..i {
                let v = a[i][j].abs();
                if v > off { off = v; p = j; q = i; }
            }
        }
        let one = a[d][d].abs() >= 0.5 * off;
        let r = if one { d } else { p };
        if r != k {
            a.swap(r, k);
            for row in &mut a { row.swap(r, k); }
            perm.swap(r, k);
            for col in 0..k { let tmp = l_mat[r][col]; l_mat[r][col] = l_mat[k][col]; l_mat[k][col] = tmp; }
        }
        if !one && q != k + 1 {
            a.swap(q, k + 1);
            for row in &mut a { row.swap(q, k + 1); }
            perm.swap(q, k + 1);
            for col in 0..k { let tmp = l_mat[q][col]; l_mat[q][col] = l_mat[k + 1][col]; l_mat[k + 1][col] = tmp; }
        }
        let (size, x, y, z) = if one {
            let t = a[k][k];
            if t == 0.0 || !t.is_finite() { return None; }
            neg += usize::from(t < 0.0);
            let inv_t = t.recip();
            dinv[k][k] = inv_t;
            (1, inv_t, 0.0, 0.0)
        } else {
            let t = a[k][k + 1];
            if t == 0.0 || !t.is_finite() { return None; }
            let u = a[k][k] / t;
            let v = a[k + 1][k + 1] / t;
            let h = t.recip() / (u * v - 1.0);
            if !h.is_finite() { return None; }
            neg += 1;
            let d00 = v * h; let d01 = -h; let d11 = u * h;
            dinv[k][k] = d00; dinv[k][k + 1] = d01;
            dinv[k + 1][k] = d01; dinv[k + 1][k + 1] = d11;
            (2, d00, d01, d11)
        };
        if !x.is_finite() || !y.is_finite() || !z.is_finite() { return None; }
        for i in (k + size)..4 {
            let b = a[i][k];
            let c = if one { 0.0 } else { a[i][k + 1] };
            let l0 = b * x + c * y;
            let l1 = b * y + c * z;
            l_mat[i][k] = l0;
            if !one { l_mat[i][k + 1] = l1; }
            for j in (k + size)..=i {
                let t = if one { 0.0 } else { a[j][k + 1] };
                let s = a[i][j] - (l0 * a[j][k] + l1 * t);
                if !s.is_finite() { return None; }
                a[i][j] = s; a[j][i] = s;
            }
        }
        k += size;
    }

    let mut linv = [[0.0f64; 4]; 4];
    for i in 0..4 {
        linv[i][i] = 1.0;
        for j in 0..i {
            let mut s = 0.0;
            for m in j..i { s += l_mat[i][m] * linv[m][j]; }
            linv[i][j] = -s;
        }
    }
    let mut t_mat = ZERO;
    for i in 0..4 {
        for j in 0..4 {
            let mut s = 0.0;
            for m in j..4 { s += dinv[i][m] * linv[m][j]; }
            t_mat[i][j] = s;
        }
    }
    let mut b_perm = ZERO;
    for i in 0..4 {
        for j in 0..=i {
            let mut s = 0.0;
            for m in i..4 { s += linv[m][i] * t_mat[m][j]; }
            b_perm[i][j] = s; b_perm[j][i] = s;
        }
    }
    let mut inv = ZERO;
    for i in 0..4 {
        let pi = perm[i];
        for j in 0..4 { inv[pi][perm[j]] = b_perm[i][j]; }
    }
    for row in &inv {
        for &v in row { if !v.is_finite() { return None; } }
    }
    Some((inv, neg))
}

// Ordering provided by `crate::plan::fast_min_fill_and_postorder`.

// ============================================================================
// Supernodal Sparse Plan (Parallel Subtree Factor + Parallel Subtree Backsolve!)
// ============================================================================
struct FactorScratch {
    l_buf: Vec<M>,
    at_dup: Vec<AtDup>,
    l_pack: Vec<PackedL>,
    l_cm: Vec<f64>,
    a_cm: Vec<f64>,
    u_rm: Vec<f64>,
}

impl FactorScratch {
    fn new(max_deg: usize, max_sn_w: usize) -> Self {
        let md = max_deg.max(16);
        let mw = max_sn_w.max(4);
        let max_rows = 4 * (md + mw);
        let ld = (max_rows + 7) & !7;
        let max_r = 4 * md;
        let u_ld = (max_r + 7) & !7;
        Self {
            l_buf: vec![ZERO; md + mw],
            at_dup: vec![AtDup::default(); md + mw],
            l_pack: vec![PackedL::default(); md + mw],
            l_cm: vec![0.0; ld * 4 * mw],
            a_cm: vec![0.0; ld * 4 * mw],
            u_rm: vec![0.0; max_r.max(8) * u_ld],
        }
    }
}

struct SubtreeTask {
    sn_start: usize,
    sn_end: usize,
    blk_start: u32,
    blk_end: u32,
    col_start: usize,
    col_end: usize,
}

#[inline(always)]
fn push_spill(
    dst_i: u32,
    delta: M,
    spill_splits: &[u32],
    spill_b_idx: &mut [Vec<u32>],
    spill_b_val: &mut [Vec<M>],
) {
    let mut b = 0usize;
    while b < spill_splits.len() && dst_i >= spill_splits[b] {
        b += 1;
    }
    spill_b_idx[b].push(dst_i);
    spill_b_val[b].push(delta);
}

struct Plan {
    n: usize,
    n_threads: usize, // adaptive thread count based on problem size!
    negative: usize,
    local_shifts: usize,
    equilibrated: bool,
    max_diag_val: f64,
    sym: Arc<SymbolicPlan>,
    orig_diag: Vec<M>,
    orig_off: Vec<M>,
    blocks: Vec<M>,
    rhs: Vec<V>,
    rhs_orig: Vec<V>,
    scale: Vec<V>,
    work: Vec<V>,
    cand: Vec<V>,
    subtrees: Vec<SubtreeTask>,
    subtree_merge_order: Vec<usize>,
    trunk_sns: Vec<usize>,
    scratch: Vec<FactorScratch>,
    spill_splits: Vec<u32>,
    n_spill_buckets: usize,
    spill_b_idx: Vec<Vec<u32>>,
    spill_b_val: Vec<Vec<M>>,
    spill_rhs_idx: Vec<Vec<u32>>,
    spill_rhs_val: Vec<Vec<V>>,
    use_par_factor: bool,
    use_par_bck: bool,
}

impl Plan {
    #[cfg(test)]
    fn new(n: usize, ends: &[[usize; 2]]) -> Self {
        Self::new_with_extra_edges(n, ends, &[], None).0
    }

    fn new_with_extra_edges(
        n: usize,
        ends: &[[usize; 2]],
        extra_ends: &[[usize; 2]],
        threads_override: Option<usize>,
    ) -> (Self, usize, Vec<u32>, Vec<u8>) {
        let (sym, m_ac_uniq, extra_orig, extra_flip) =
            SymbolicPlan::new_with_extra_edges_mapped(n, ends, extra_ends);
        let plan = Self::from_symbolic(Arc::new(sym), threads_override);
        (plan, m_ac_uniq, extra_orig, extra_flip)
    }

    /// Build a numeric `Plan` workspace sharing an immutable `Arc<SymbolicPlan>` with zero
    /// symbolic rebuild. Pass `threads_override = Some(1)` for outer-parallel batch workers
    /// (zero subtree/spill allocation and zero `GLOBAL_POOL` mutex contention).
    fn from_symbolic(sym: Arc<SymbolicPlan>, threads_override: Option<usize>) -> Self {
        let n = sym.n;
        let m_uniq = sym.m_uniq;
        let total_blocks = sym.total_blocks;
        let max_deg = sym.max_deg;
        let max_sn_w = sym.max_sn_w;
        let (n_threads, subtrees, subtree_merge_order, trunk_sns, spill_splits, n_spill_buckets) =
            Self::build_parallel_schedule(&sym, threads_override);
        let n_sub = subtrees.len();
        let n_scratch = if n_threads > 1 { n_threads } else { 1 };
        let scratch = (0..n_scratch).map(|_| FactorScratch::new(max_deg, max_sn_w)).collect();
        Self {
            n,
            n_threads,
            negative: 0,
            local_shifts: 0,
            equilibrated: false,
            max_diag_val: 0.0,
            sym,
            orig_diag: vec![ZERO; n],
            orig_off: vec![ZERO; m_uniq],
            blocks: vec![ZERO; total_blocks],
            rhs: vec![[0.; 4]; n],
            rhs_orig: vec![[0.; 4]; n],
            scale: vec![[1.; 4]; n],
            work: vec![[0.; 4]; n],
            cand: vec![[0.; 4]; n],
            subtrees,
            subtree_merge_order,
            trunk_sns,
            scratch,
            spill_splits,
            n_spill_buckets,
            spill_b_idx: vec![Vec::new(); n_sub * n_spill_buckets],
            spill_b_val: vec![Vec::new(); n_sub * n_spill_buckets],
            spill_rhs_idx: vec![Vec::new(); n_sub],
            spill_rhs_val: vec![Vec::new(); n_sub],
            use_par_factor: n_sub >= 2,
            use_par_bck: n_sub >= 2 && total_blocks >= 45_000,
        }
    }

    fn set_threads(&mut self, threads: usize) {
        let target = threads.max(1);
        let (n_threads, subtrees, subtree_merge_order, trunk_sns, spill_splits, n_spill_buckets) =
            Self::build_parallel_schedule(&self.sym, Some(target));
        let n_sub = subtrees.len();
        let n_scratch = if n_threads > 1 { n_threads } else { 1 };
        if self.scratch.len() != n_scratch {
            self.scratch = (0..n_scratch)
                .map(|_| FactorScratch::new(self.sym.max_deg, self.sym.max_sn_w))
                .collect();
        }
        self.n_threads = n_threads;
        self.subtrees = subtrees;
        self.subtree_merge_order = subtree_merge_order;
        self.trunk_sns = trunk_sns;
        self.spill_splits = spill_splits;
        self.n_spill_buckets = n_spill_buckets;
        self.spill_b_idx = vec![Vec::new(); n_sub * n_spill_buckets];
        self.spill_b_val = vec![Vec::new(); n_sub * n_spill_buckets];
        self.spill_rhs_idx = vec![Vec::new(); n_sub];
        self.spill_rhs_val = vec![Vec::new(); n_sub];
        self.use_par_factor = n_sub >= 2;
        self.use_par_bck = n_sub >= 2 && self.sym.total_blocks >= 45_000;
    }

    fn build_parallel_schedule(
        sym: &SymbolicPlan,
        threads_override: Option<usize>,
    ) -> (usize, Vec<SubtreeTask>, Vec<usize>, Vec<usize>, Vec<u32>, usize) {
        let n = sym.n;
        let total_blocks = sym.total_blocks;
        let supernodes = &sym.supernodes;
        let sn_rows = &sym.sn_rows;
        let col_diag = &sym.col_diag;
        let n_sn = supernodes.len();

        let max_cfg = match threads_override {
            Some(t) => t.max(1),
            None => configured_threads(),
        };
        if max_cfg <= 1 || n < 5000 {
            return (1, Vec::new(), Vec::new(), Vec::new(), Vec::new(), 1);
        }

        let mut col_of_sn = vec![0u32; n];
        for (si, sn) in supernodes.iter().enumerate() {
            for c in (sn.k0 as usize)..((sn.k0 + sn.width) as usize) {
                col_of_sn[c] = si as u32;
            }
        }
        let mut sn_parent = vec![u32::MAX; n_sn];
        let mut sn_sub_work = vec![0u64; n_sn];
        let mut sn_first_desc = (0..n_sn).collect::<Vec<usize>>();
        let mut total_work = 0u64;
        for (si, sn) in supernodes.iter().enumerate() {
            let w = sn.width as u64; let r = sn.row_len as u64;
            let own = (w * (w * w / 6 + w * r / 2 + r * (r + 1) / 2)).max(1);
            sn_sub_work[si] += own;
            total_work += own;
            if sn.row_len > 0 {
                let first_r = sn_rows[sn.row_start as usize] as usize;
                let p_sn = col_of_sn[first_r] as usize;
                sn_parent[si] = p_sn as u32;
                sn_sub_work[p_sn] += sn_sub_work[si];
                sn_first_desc[p_sn] = sn_first_desc[p_sn].min(sn_first_desc[si]);
            }
        }

        let n_threads = if total_work < 80_000 {
            1
        } else if n < 15_000 && total_work < 450_000 {
            max_cfg.min(4)
        } else {
            max_cfg
        };
        if n_threads <= 1 {
            return (1, Vec::new(), Vec::new(), Vec::new(), Vec::new(), 1);
        }

        let mut subtrees = Vec::new();
        let mut trunk_sns = Vec::new();

        {
            let mut sn_ch_cnt = vec![0u32; n_sn];
            let mut sn_roots = Vec::new();
            for si in 0..n_sn {
                if sn_parent[si] == u32::MAX { sn_roots.push(si); }
                else { sn_ch_cnt[sn_parent[si] as usize] += 1; }
            }
            let mut sn_ch_ptr = vec![0usize; n_sn + 1];
            for si in 0..n_sn { sn_ch_ptr[si + 1] = sn_ch_ptr[si] + sn_ch_cnt[si] as usize; }
            let mut sn_ch = vec![0usize; sn_ch_ptr[n_sn]];
            let mut pos = sn_ch_ptr[..n_sn].to_vec();
            for si in 0..n_sn {
                let p = sn_parent[si];
                if p != u32::MAX { sn_ch[pos[p as usize]] = si; pos[p as usize] += 1; }
            }

            let mut in_trunk = vec![false; n_sn];
            let mut frontier: BinaryHeap<(u64, usize)> = BinaryHeap::new();
            for &r in &sn_roots { frontier.push((sn_sub_work[r], r)); }
            let target_max_sub = (total_work / (n_threads as u64 * 2)).max(6000);
            let mut trunk_count = 0usize;
            while let Some(&(w_top, si)) = frontier.peek() {
                let has_children = sn_ch_ptr[si] < sn_ch_ptr[si + 1];
                if !has_children || (w_top <= target_max_sub && frontier.len() >= n_threads * 2) || trunk_count >= 120 {
                    break;
                }
                frontier.pop();
                in_trunk[si] = true;
                trunk_count += 1;
                for &ch in &sn_ch[sn_ch_ptr[si]..sn_ch_ptr[si + 1]] {
                    frontier.push((sn_sub_work[ch], ch));
                }
            }

            let mut raw_trees: Vec<(usize, usize, u64)> = frontier
                .into_iter()
                .map(|(w, root_si)| (sn_first_desc[root_si], root_si + 1, w))
                .collect();
            raw_trees.sort_by_key(|t| Reverse(t.2));

            for si in 0..n_sn { if in_trunk[si] { trunk_sns.push(si); } }
            if raw_trees.len() >= 2 && !trunk_sns.is_empty() {
                for (s0, s1, _) in raw_trees {
                    let c0 = supernodes[s0].k0 as usize;
                    let last = &supernodes[s1 - 1];
                    let c1 = (last.k0 + last.width) as usize;
                    let b0 = col_diag[c0];
                    let b1 = if c1 < n { col_diag[c1] } else { total_blocks as u32 };
                    subtrees.push(SubtreeTask {
                        sn_start: s0, sn_end: s1,
                        blk_start: b0, blk_end: b1,
                        col_start: c0, col_end: c1,
                    });
                }
            } else {
                trunk_sns.clear();
            }
        }

        // Verify strict postorder disjointness of all subtree and trunk ranges so
        // direct FFI callers passing non-postordered edges can never cause aliasing UB.
        if !subtrees.is_empty() {
            let mut valid_par = true;
            let mut sn_owner = vec![0u8; n_sn];
            for st in &subtrees {
                if st.sn_start >= st.sn_end
                    || st.sn_end > n_sn
                    || st.col_start >= st.col_end
                    || st.col_end > n
                    || st.blk_start >= st.blk_end
                    || (st.blk_end as usize) > total_blocks
                {
                    valid_par = false;
                    break;
                }
                for si in st.sn_start..st.sn_end {
                    if sn_owner[si] != 0 {
                        valid_par = false;
                        break;
                    }
                    sn_owner[si] = 1;
                    let sn = &supernodes[si];
                    let rs = sn.row_start as usize;
                    let rl = sn.row_len as usize;
                    for p in 0..rl {
                        let r_col = sn_rows[rs + p] as usize;
                        if r_col < st.col_start || r_col >= st.col_end {
                            let r_sn = col_of_sn[r_col] as usize;
                            if r_sn < n_sn && sn_owner[r_sn] == 1 {
                                valid_par = false;
                                break;
                            }
                        }
                    }
                    if !valid_par { break; }
                }
                if !valid_par { break; }
            }
            if valid_par {
                for &si in &trunk_sns {
                    if si >= n_sn || sn_owner[si] != 0 {
                        valid_par = false;
                        break;
                    }
                    sn_owner[si] = 2;
                }
            }
            if valid_par && sn_owner.iter().any(|&o| o == 0) {
                valid_par = false;
            }
            if valid_par {
                for st in &subtrees {
                    for si in st.sn_start..st.sn_end {
                        let sn = &supernodes[si];
                        let rs = sn.row_start as usize;
                        let rl = sn.row_len as usize;
                        for p in 0..rl {
                            let r_col = sn_rows[rs + p] as usize;
                            if r_col < st.col_start || r_col >= st.col_end {
                                if sn_owner[col_of_sn[r_col] as usize] != 2 {
                                    valid_par = false;
                                    break;
                                }
                            }
                        }
                        if !valid_par { break; }
                    }
                    if !valid_par { break; }
                }
            }
            if !valid_par {
                subtrees.clear();
                trunk_sns.clear();
            }
        }

        let n_sub = subtrees.len();
        let mut subtree_merge_order: Vec<usize> = (0..n_sub).collect();
        subtree_merge_order.sort_by_key(|&ti| subtrees[ti].sn_start);

        let mut spill_splits = Vec::new();
        let n_spill_buckets = if n_sub >= 2 && n_threads > 1 && !trunk_sns.is_empty() {
            let nb = n_threads.min(trunk_sns.len()).max(1);
            if nb > 1 {
                let mut tr_ranges: Vec<(u32, u32)> = Vec::with_capacity(trunk_sns.len());
                let mut tr_total = 0u64;
                for &si in &trunk_sns {
                    let sn = &supernodes[si];
                    let b0 = col_diag[sn.k0 as usize];
                    let c1 = (sn.k0 + sn.width) as usize;
                    let b1 = if c1 < n { col_diag[c1] } else { total_blocks as u32 };
                    tr_ranges.push((b0, b1));
                    tr_total += (b1 - b0) as u64;
                }
                tr_ranges.sort_unstable_by_key(|&(b0, _)| b0);
                let mut acc = 0u64;
                let mut next_b = 1usize;
                for &(b0, b1) in &tr_ranges {
                    let target = tr_total * (next_b as u64) / (nb as u64);
                    if acc >= target && next_b < nb {
                        if spill_splits.last().copied() != Some(b0) {
                            spill_splits.push(b0);
                        }
                        next_b += 1;
                    }
                    acc += (b1 - b0) as u64;
                }
            }
            spill_splits.len() + 1
        } else {
            1
        };

        (n_threads, subtrees, subtree_merge_order, trunk_sns, spill_splits, n_spill_buckets)
    }

    fn solve_spd_2rhs(&self, edge_weights: &[f64], rhs0: &mut [f64], rhs1: &mut [f64]) -> bool {
        let n = self.n;
        let mut max_w = 0.0f64;
        for &w in edge_weights {
            if !(w >= 0.0 && w.is_finite()) {
                return false;
            }
            if w > max_w { max_w = w; }
        }
        // Keep (w_scale * L_w + I) well-conditioned in float64 even when stiff lines have w > 1e10.
        let w_scale = if max_w > 1e10 { 1e10 / max_w } else { 1.0 };
        if w_scale != 1.0 {
            for i in 0..n {
                rhs0[i] *= w_scale;
                rhs1[i] *= w_scale;
            }
        }
        let sym = &self.sym;
        let mut val = vec![0.0f64; self.blocks.len()];
        for i in 0..n { val[sym.col_diag[i] as usize] = 1.0; }
        for (e, &w_raw) in edge_weights.iter().enumerate() {
            let w = w_raw * w_scale;
            let oe = sym.branch_orig[e] as usize;
            let u = sym.orig_u[oe] as usize;
            let v = sym.orig_v[oe] as usize;
            val[sym.col_diag[u] as usize] += w;
            val[sym.col_diag[v] as usize] += w;
            val[sym.orig_edge_blk[oe] as usize] -= w;
        }
        let mut l_tmp = vec![0.0f64; sym.max_deg + sym.max_sn_w + 4];
        let mut a_tmp = vec![0.0f64; sym.max_deg + sym.max_sn_w + 4];
        for sn in &sym.supernodes {
            let k0 = sn.k0 as usize; let w = sn.width as usize; let r = sn.row_len as usize;
            let r_start = sn.row_start as usize; let u_start = sn.upd_start as usize;
            for j_sn in 0..w {
                let k = k0 + j_sn;
                let diag = sym.col_diag[k] as usize;
                let dk = val[diag];
                if !(dk > 0.0 && dk.is_finite()) {
                    return false;
                }
                let inv_d = dk.recip();
                val[diag] = inv_d;
                let x0 = rhs0[k] * inv_d; let x1 = rhs1[k] * inv_d;
                rhs0[k] = x0; rhs1[k] = x1;
                let rem_in = w - 1 - j_sn;
                let td = rem_in + r;
                if td == 0 { continue; }
                for p in 0..rem_in {
                    let a = val[diag + 1 + p]; let l = a * inv_d;
                    a_tmp[p] = a; l_tmp[p] = l; val[diag + 1 + p] = l;
                    let row = k + 1 + p;
                    rhs0[row] -= a * x0; rhs1[row] -= a * x1;
                }
                for p in 0..r {
                    let a = val[diag + 1 + rem_in + p]; let l = a * inv_d;
                    a_tmp[rem_in + p] = a; l_tmp[rem_in + p] = l; val[diag + 1 + rem_in + p] = l;
                    let row = sym.sn_rows[r_start + p] as usize;
                    rhs0[row] -= a * x0; rhs1[row] -= a * x1;
                }
                for q in 0..rem_in {
                    let td_col = sym.col_diag[k + 1 + q] as usize;
                    let aq = a_tmp[q];
                    val[td_col] -= l_tmp[q] * aq;
                    for p in (q + 1)..td { val[td_col + (p - q)] -= l_tmp[p] * aq; }
                }
                let mut pos = u_start;
                for p in 0..r {
                    let lp = l_tmp[rem_in + p];
                    for q in 0..=p {
                        val[sym.sn_upd[pos] as usize] -= lp * a_tmp[rem_in + q];
                        pos += 1;
                    }
                }
            }
        }
        for k in (0..n).rev() {
            let diag = sym.col_diag[k] as usize;
            let rs = sym.col_row_ptr[k] as usize; let re = sym.col_row_ptr[k + 1] as usize;
            let mut v0 = rhs0[k]; let mut v1 = rhs1[k];
            for p in 0..(re - rs) {
                let row = sym.row_idx[rs + p] as usize;
                let l = val[diag + 1 + p];
                v0 -= l * rhs0[row]; v1 -= l * rhs1[row];
            }
            if !v0.is_finite() || !v1.is_finite() {
                return false;
            }
            rhs0[k] = v0; rhs1[k] = v1;
        }
        true
    }

    #[inline(always)]
    fn factor_pivot<const INERTIA_MODE: u8>(
        k: usize,
        mut d: M,
        scale: &[V],
        orig_diag: &mut M,
        neg_acc: &mut usize,
        shift_acc: &mut usize,
    ) -> Option<M> {
        if INERTIA_MODE == 1 {
            let (mut inv, mut count) = factor_4x4_sym(d)?;
            if count > 2 {
                *shift_acc += 1;
                let s_max = scale[k][0].max(scale[k][1]);
                let inv_s2 = if s_max > 0.0 && s_max < 1.0 { (s_max * s_max).recip() } else { 1.0 };
                let mut delta = 1e-4 * inv_s2;
                let delta_cap = 1e10 * inv_s2;
                while count > 2 && delta < delta_cap {
                    for i in 0..2 {
                        let t = delta * scale[k][i].powi(2);
                        d[i][i] += t;
                        orig_diag[i][i] += delta;
                    }
                    delta *= 4.;
                    let (inv2, c2) = factor_4x4_sym(d)?;
                    inv = inv2; count = c2;
                }
            }
            *neg_acc += count;
            Some(inv)
        } else if INERTIA_MODE == 2 {
            let (inv, count) = factor_4x4_sym(d)?;
            if count > 2 {
                *shift_acc += 1;
            }
            *neg_acc += count;
            Some(inv)
        } else {
            *neg_acc += 2;
            inverse_4x4(d)
        }
    }

    #[inline]
    fn factor_supernode<const INERTIA_MODE: u8, const SPILL: bool>(
        sn: &Supernode,
        col_diag: &[u32],
        sn_rows: &[u32],
        sn_upd: &[u32],
        blocks: &mut [M],
        rhs: &mut [V],
        scale: &[V],
        orig_diag: &mut [M],
        scratch: &mut FactorScratch,
        neg_acc: &mut usize,
        shift_acc: &mut usize,
        own_blk_lo: u32,
        own_blk_hi: u32,
        own_col_lo: usize,
        own_col_hi: usize,
        spill_splits: &[u32],
        spill_b_idx: &mut [Vec<u32>],
        spill_b_val: &mut [Vec<M>],
        spill_rhs_idx: &mut Vec<u32>,
        spill_rhs_val: &mut Vec<V>,
        pool_opt: Option<(&ThreadPool, usize)>,
    ) -> Option<()> {
        #[cfg(target_arch = "x86_64")]
        match detect_simd_tier() {
            SIMD_AVX512 => {
                return unsafe {
                    Self::factor_supernode_avx512::<INERTIA_MODE, SPILL>(
                        sn, col_diag, sn_rows, sn_upd, blocks, rhs, scale, orig_diag, scratch,
                        neg_acc, shift_acc, own_blk_lo, own_blk_hi, own_col_lo, own_col_hi,
                        spill_splits, spill_b_idx, spill_b_val, spill_rhs_idx, spill_rhs_val,
                        pool_opt,
                    )
                };
            }
            SIMD_AVX2 => {
                return unsafe {
                    Self::factor_supernode_avx2::<INERTIA_MODE, SPILL>(
                        sn, col_diag, sn_rows, sn_upd, blocks, rhs, scale, orig_diag, scratch,
                        neg_acc, shift_acc, own_blk_lo, own_blk_hi, own_col_lo, own_col_hi,
                        spill_splits, spill_b_idx, spill_b_val, spill_rhs_idx, spill_rhs_val,
                        pool_opt,
                    )
                };
            }
            _ => {}
        }
        Self::factor_supernode_impl::<INERTIA_MODE, SPILL, SIMD_SCALAR>(
            sn, col_diag, sn_rows, sn_upd, blocks, rhs, scale, orig_diag, scratch,
            neg_acc, shift_acc, own_blk_lo, own_blk_hi, own_col_lo, own_col_hi,
            spill_splits, spill_b_idx, spill_b_val, spill_rhs_idx, spill_rhs_val,
            pool_opt,
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
    unsafe fn factor_supernode_avx512<const INERTIA_MODE: u8, const SPILL: bool>(
        sn: &Supernode,
        col_diag: &[u32],
        sn_rows: &[u32],
        sn_upd: &[u32],
        blocks: &mut [M],
        rhs: &mut [V],
        scale: &[V],
        orig_diag: &mut [M],
        scratch: &mut FactorScratch,
        neg_acc: &mut usize,
        shift_acc: &mut usize,
        own_blk_lo: u32,
        own_blk_hi: u32,
        own_col_lo: usize,
        own_col_hi: usize,
        spill_splits: &[u32],
        spill_b_idx: &mut [Vec<u32>],
        spill_b_val: &mut [Vec<M>],
        spill_rhs_idx: &mut Vec<u32>,
        spill_rhs_val: &mut Vec<V>,
        pool_opt: Option<(&ThreadPool, usize)>,
    ) -> Option<()> {
        Self::factor_supernode_impl::<INERTIA_MODE, SPILL, SIMD_AVX512>(
            sn, col_diag, sn_rows, sn_upd, blocks, rhs, scale, orig_diag, scratch,
            neg_acc, shift_acc, own_blk_lo, own_blk_hi, own_col_lo, own_col_hi,
            spill_splits, spill_b_idx, spill_b_val, spill_rhs_idx, spill_rhs_val,
            pool_opt,
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn factor_supernode_avx2<const INERTIA_MODE: u8, const SPILL: bool>(
        sn: &Supernode,
        col_diag: &[u32],
        sn_rows: &[u32],
        sn_upd: &[u32],
        blocks: &mut [M],
        rhs: &mut [V],
        scale: &[V],
        orig_diag: &mut [M],
        scratch: &mut FactorScratch,
        neg_acc: &mut usize,
        shift_acc: &mut usize,
        own_blk_lo: u32,
        own_blk_hi: u32,
        own_col_lo: usize,
        own_col_hi: usize,
        spill_splits: &[u32],
        spill_b_idx: &mut [Vec<u32>],
        spill_b_val: &mut [Vec<M>],
        spill_rhs_idx: &mut Vec<u32>,
        spill_rhs_val: &mut Vec<V>,
        pool_opt: Option<(&ThreadPool, usize)>,
    ) -> Option<()> {
        Self::factor_supernode_impl::<INERTIA_MODE, SPILL, SIMD_AVX2>(
            sn, col_diag, sn_rows, sn_upd, blocks, rhs, scale, orig_diag, scratch,
            neg_acc, shift_acc, own_blk_lo, own_blk_hi, own_col_lo, own_col_hi,
            spill_splits, spill_b_idx, spill_b_val, spill_rhs_idx, spill_rhs_val,
            pool_opt,
        )
    }

    #[inline(always)]
    fn factor_supernode_impl<const INERTIA_MODE: u8, const SPILL: bool, const TIER: u8>(
        sn: &Supernode,
        col_diag: &[u32],
        sn_rows: &[u32],
        sn_upd: &[u32],
        blocks: &mut [M],
        rhs: &mut [V],
        scale: &[V],
        orig_diag: &mut [M],
        scratch: &mut FactorScratch,
        neg_acc: &mut usize,
        shift_acc: &mut usize,
        own_blk_lo: u32,
        own_blk_hi: u32,
        own_col_lo: usize,
        own_col_hi: usize,
        spill_splits: &[u32],
        spill_b_idx: &mut [Vec<u32>],
        spill_b_val: &mut [Vec<M>],
        spill_rhs_idx: &mut Vec<u32>,
        spill_rhs_val: &mut Vec<V>,
        pool_opt: Option<(&ThreadPool, usize)>,
    ) -> Option<()> {
        let k0 = sn.k0 as usize; let w = sn.width as usize; let r = sn.row_len as usize;
        let r_start = sn.row_start as usize; let u_start = sn.upd_start as usize;

        if w == 1 {
            let k = k0;
            let diag = (col_diag[k] - own_blk_lo) as usize;
            let inv = Self::factor_pivot::<INERTIA_MODE>(k, blocks[diag], scale, &mut orig_diag[k - own_col_lo], neg_acc, shift_acc)?;
            blocks[diag] = inv;
            let xk = mul_mv(&inv, rhs[k - own_col_lo]);
            rhs[k - own_col_lo] = xk;
            if r == 0 { return Some(()); }
            for p in 0..r {
                let a = blocks[diag + 1 + p];
                let row = sn_rows[r_start + p] as usize;
                if SPILL && (row < own_col_lo || row >= own_col_hi) {
                    let mut dr = [0.0; 4]; sub_mv(&mut dr, &a, xk);
                    spill_rhs_idx.push(row as u32); spill_rhs_val.push(dr);
                } else {
                    sub_mv(&mut rhs[row - own_col_lo], &a, xk);
                }
                let l = {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if TIER >= SIMD_AVX2 { unsafe { mul_left_inv_avx2(&inv, &a) } }
                        else { product(a, inv) }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    { product(a, inv) }
                };
                scratch.l_buf[p] = l;
                scratch.at_dup[p] = AtDup::from_a(&a);
                blocks[diag + 1 + p] = l;
            }
            if r < 14 {
                let mut pos = u_start;
                for p in 0..r {
                    #[cfg(target_arch = "x86_64")]
                    let pl = if TIER == SIMD_AVX512 { Some(PackedL::from_l(&scratch.l_buf[p])) } else { None };
                    for q in 0..=p {
                        let dst_i = sn_upd[pos]; pos += 1;
                        if SPILL && (dst_i < own_blk_lo || dst_i >= own_blk_hi) {
                            let mut delta = ZERO;
                            #[cfg(target_arch = "x86_64")]
                            {
                                if let Some(ref lp) = pl {
                                    unsafe { sub_packed_avx512(&mut delta, lp, &scratch.at_dup[q]); }
                                } else if TIER == SIMD_AVX2 {
                                    unsafe { sub_mm_4x4_atdup_avx2(&mut delta, &scratch.l_buf[p], &scratch.at_dup[q]); }
                                } else {
                                    sub_mm_4x4_atdup_scalar(&mut delta, &scratch.l_buf[p], &scratch.at_dup[q]);
                                }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            sub_mm_4x4_atdup_scalar(&mut delta, &scratch.l_buf[p], &scratch.at_dup[q]);
                            push_spill(dst_i, delta, spill_splits, spill_b_idx, spill_b_val);
                        } else {
                            let dst = &mut blocks[(dst_i - own_blk_lo) as usize];
                            #[cfg(target_arch = "x86_64")]
                            {
                                if let Some(ref lp) = pl {
                                    unsafe { sub_packed_avx512(dst, lp, &scratch.at_dup[q]); }
                                } else if TIER == SIMD_AVX2 {
                                    unsafe { sub_mm_4x4_atdup_avx2(dst, &scratch.l_buf[p], &scratch.at_dup[q]); }
                                } else {
                                    sub_mm_4x4_atdup_scalar(dst, &scratch.l_buf[p], &scratch.at_dup[q]);
                                }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            sub_mm_4x4_atdup_scalar(dst, &scratch.l_buf[p], &scratch.at_dup[q]);
                        }
                    }
                }
            } else {
                let m_rows = 4 * r;
                let ld = (m_rows + 7) & !7;
                for p in 0..r {
                    let lp = &scratch.l_buf[p]; let atp = &scratch.at_dup[p]; let base = 4 * p;
                    for c in 0..4 {
                        let col_off = c * ld + base;
                        for rr in 0..4 {
                            scratch.l_cm[col_off + rr] = lp[rr][c];
                            scratch.a_cm[col_off + rr] = atp.rows[c][rr];
                        }
                    }
                }
                syrk_lower_rm(m_rows, 4, ld, &scratch.l_cm, &scratch.a_cm, &mut scratch.u_rm, ld, 0, m_rows);
                Self::scatter_u_rm::<SPILL, TIER>(
                    0, r, u_start, ld, sn_upd, &scratch.u_rm, blocks,
                    own_blk_lo, own_blk_hi, spill_splits, spill_b_idx, spill_b_val,
                );
            }
            return Some(());
        }

        // ====== SUPERNODE WIDTH >= 2 ======
        let use_syrk = r >= 6;
        let m_rows = 4 * r;
        let ld = (m_rows + 7) & !7;
        let kw = 4 * w;

        for j_sn in 0..w {
            let k = k0 + j_sn;
            let diag = (col_diag[k] - own_blk_lo) as usize;
            let inv = Self::factor_pivot::<INERTIA_MODE>(k, blocks[diag], scale, &mut orig_diag[k - own_col_lo], neg_acc, shift_acc)?;
            blocks[diag] = inv;
            let xk = mul_mv(&inv, rhs[k - own_col_lo]);
            rhs[k - own_col_lo] = xk;

            let rem_in = w - 1 - j_sn;
            let total_d = rem_in + r;
            if total_d == 0 { continue; }
            for p in 0..rem_in {
                let a = blocks[diag + 1 + p];
                sub_mv(&mut rhs[k - own_col_lo + 1 + p], &a, xk);
                let l = {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if TIER >= SIMD_AVX2 { unsafe { mul_left_inv_avx2(&inv, &a) } }
                        else { product(a, inv) }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    { product(a, inv) }
                };
                scratch.l_buf[p] = l;
                scratch.at_dup[p] = AtDup::from_a(&a);
                blocks[diag + 1 + p] = l;
            }
            for p in 0..r {
                let a = blocks[diag + 1 + rem_in + p];
                let row = sn_rows[r_start + p] as usize;
                if SPILL && (row < own_col_lo || row >= own_col_hi) {
                    let mut dr = [0.0; 4]; sub_mv(&mut dr, &a, xk);
                    spill_rhs_idx.push(row as u32); spill_rhs_val.push(dr);
                } else {
                    sub_mv(&mut rhs[row - own_col_lo], &a, xk);
                }
                let l = {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if TIER >= SIMD_AVX2 { unsafe { mul_left_inv_avx2(&inv, &a) } }
                        else { product(a, inv) }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    { product(a, inv) }
                };
                scratch.l_buf[rem_in + p] = l;
                blocks[diag + 1 + rem_in + p] = l;
                if use_syrk {
                    let base_r = 4 * p;
                    for c in 0..4 {
                        let col_off = (4 * j_sn + c) * ld + base_r;
                        for rr in 0..4 {
                            scratch.l_cm[col_off + rr] = l[rr][c];
                            scratch.a_cm[col_off + rr] = a[rr][c];
                        }
                    }
                } else {
                    scratch.at_dup[rem_in + p] = AtDup::from_a(&a);
                }
            }
            // Internal supernode panel update (runtime AVX-512 / AVX2 / scalar)
            if rem_in > 0 {
                if TIER == SIMD_AVX512 {
                    for p in 0..total_d {
                        scratch.l_pack[p] = PackedL::from_l(&scratch.l_buf[p]);
                    }
                }
                let did_par_pan = if !SPILL && rem_in >= 10 && total_d >= 32 {
                    if let Some((pool, max_t)) = pool_opt {
                        let nw = max_t.min(rem_in / 3);
                        if nw > 1 {
                            let blk_ptr = blocks.as_mut_ptr() as usize;
                            let at_dup = &scratch.at_dup[..rem_in];
                            let l_pack = &scratch.l_pack[..total_d];
                            let l_buf = &scratch.l_buf[..total_d];
                            pool.run(nw, |tid, n_w| {
                                let mut q = tid;
                                while q < rem_in {
                                    let target_col = k + 1 + q;
                                    let t_diag = (col_diag[target_col] - own_blk_lo) as usize;
                                    let col_len = total_d - q;
                                    let col_sl = unsafe {
                                        slice::from_raw_parts_mut((blk_ptr as *mut M).add(t_diag), col_len)
                                    };
                                    #[cfg(target_arch = "x86_64")]
                                    {
                                        if TIER == SIMD_AVX512 {
                                            unsafe { panel_col_update_avx512(col_sl, &l_pack[q..total_d], &at_dup[q]); }
                                        } else if TIER == SIMD_AVX2 {
                                            unsafe { panel_col_update_avx2(col_sl, &l_buf[q..total_d], &at_dup[q]); }
                                        } else {
                                            panel_col_update_scalar(col_sl, &l_buf[q..total_d], &at_dup[q]);
                                        }
                                    }
                                    #[cfg(not(target_arch = "x86_64"))]
                                    panel_col_update_scalar(col_sl, &l_buf[q..total_d], &at_dup[q]);
                                    q += n_w;
                                }
                            });
                            true
                        } else { false }
                    } else { false }
                } else { false };
                if !did_par_pan {
                    for q in 0..rem_in {
                        let target_col = k + 1 + q;
                        let t_diag = (col_diag[target_col] - own_blk_lo) as usize;
                        let col_len = total_d - q;
                        let col_sl = &mut blocks[t_diag..t_diag + col_len];
                        #[cfg(target_arch = "x86_64")]
                        {
                            if TIER == SIMD_AVX512 {
                                unsafe { panel_col_update_avx512(col_sl, &scratch.l_pack[q..total_d], &scratch.at_dup[q]); }
                            } else if TIER == SIMD_AVX2 {
                                unsafe { panel_col_update_avx2(col_sl, &scratch.l_buf[q..total_d], &scratch.at_dup[q]); }
                            } else {
                                panel_col_update_scalar(col_sl, &scratch.l_buf[q..total_d], &scratch.at_dup[q]);
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        panel_col_update_scalar(col_sl, &scratch.l_buf[q..total_d], &scratch.at_dup[q]);
                    }
                }
            }
            if !use_syrk && r > 0 {
                let mut pos = u_start;
                for p in 0..r {
                    #[cfg(target_arch = "x86_64")]
                    let pl = if TIER == SIMD_AVX512 { Some(PackedL::from_l(&scratch.l_buf[rem_in + p])) } else { None };
                    for q in 0..=p {
                        let dst_i = sn_upd[pos]; pos += 1;
                        if SPILL && (dst_i < own_blk_lo || dst_i >= own_blk_hi) {
                            let mut delta = ZERO;
                            #[cfg(target_arch = "x86_64")]
                            {
                                if let Some(ref lp) = pl {
                                    unsafe { sub_packed_avx512(&mut delta, lp, &scratch.at_dup[rem_in + q]); }
                                } else if TIER == SIMD_AVX2 {
                                    unsafe { sub_mm_4x4_atdup_avx2(&mut delta, &scratch.l_buf[rem_in + p], &scratch.at_dup[rem_in + q]); }
                                } else {
                                    sub_mm_4x4_atdup_scalar(&mut delta, &scratch.l_buf[rem_in + p], &scratch.at_dup[rem_in + q]);
                                }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            sub_mm_4x4_atdup_scalar(&mut delta, &scratch.l_buf[rem_in + p], &scratch.at_dup[rem_in + q]);
                            push_spill(dst_i, delta, spill_splits, spill_b_idx, spill_b_val);
                        } else {
                            let dst = &mut blocks[(dst_i - own_blk_lo) as usize];
                            #[cfg(target_arch = "x86_64")]
                            {
                                if let Some(ref lp) = pl {
                                    unsafe { sub_packed_avx512(dst, lp, &scratch.at_dup[rem_in + q]); }
                                } else if TIER == SIMD_AVX2 {
                                    unsafe { sub_mm_4x4_atdup_avx2(dst, &scratch.l_buf[rem_in + p], &scratch.at_dup[rem_in + q]); }
                                } else {
                                    sub_mm_4x4_atdup_scalar(dst, &scratch.l_buf[rem_in + p], &scratch.at_dup[rem_in + q]);
                                }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            sub_mm_4x4_atdup_scalar(dst, &scratch.l_buf[rem_in + p], &scratch.at_dup[rem_in + q]);
                        }
                    }
                }
            }
        }

        if r == 0 || !use_syrk { return Some(()); }
        let u_ld = ld;
        // Fused parallel trunk SYRK + scatter_u_rm: each worker computes its L1-hot
        // triangular row strip [r0..r1) and immediately scatters into unique blocks!
        if !SPILL && r >= 28 && w >= 4 {
            if let Some((pool, max_t)) = pool_opt {
                let nw = max_t.min(r / 6);
                if nw > 1 {
                    let l_ptr = scratch.l_cm.as_ptr() as usize;
                    let a_ptr = scratch.a_cm.as_ptr() as usize;
                    let u_ptr = scratch.u_rm.as_mut_ptr() as usize;
                    let blk_ptr = blocks.as_mut_ptr() as usize;
                    assert!(scratch.u_rm.len() >= m_rows * u_ld);
                    let l_len = scratch.l_cm.len();
                    pool.run(nw, |tid, n_workers| {
                        let total_tri = (r * r) as f64;
                        let r0 = if tid == 0 { 0 } else { ((total_tri * (tid as f64) / (n_workers as f64)).sqrt() as usize & !1).min(r) };
                        let r1 = if tid + 1 == n_workers { r } else { ((total_tri * ((tid + 1) as f64) / (n_workers as f64)).sqrt() as usize & !1).min(r) };
                        if r0 < r1 {
                            let l_sl = unsafe { slice::from_raw_parts(l_ptr as *const f64, l_len) };
                            let a_sl = unsafe { slice::from_raw_parts(a_ptr as *const f64, l_len) };
                            let u_sl = unsafe {
                                slice::from_raw_parts_mut((u_ptr as *mut f64).add(4 * r0 * u_ld), 4 * (r1 - r0) * u_ld)
                            };
                            syrk_lower_rm(m_rows, kw, ld, l_sl, a_sl, u_sl, u_ld, 4 * r0, 4 * r1);
                            let mut pos = u_start + r0 * (r0 + 1) / 2;
                            for p in r0..r1 {
                                let pr0 = (4 * (p - r0)) * u_ld;
                                let pr1 = pr0 + u_ld; let pr2 = pr1 + u_ld; let pr3 = pr2 + u_ld;
                                for q in 0..=p {
                                    let jb = 4 * q;
                                    let dst_i = sn_upd[pos]; pos += 1;
                                    let dst = unsafe { &mut *(blk_ptr as *mut M).add((dst_i - own_blk_lo) as usize) };
                                    #[cfg(target_arch = "x86_64")]
                                    {
                                        if TIER >= SIMD_AVX2 {
                                            unsafe { sub_u_block_avx2(dst, u_sl, pr0, pr1, pr2, pr3, jb); }
                                        } else {
                                            sub_u_block_scalar(dst, u_sl, pr0, pr1, pr2, pr3, jb);
                                        }
                                    }
                                    #[cfg(not(target_arch = "x86_64"))]
                                    sub_u_block_scalar(dst, u_sl, pr0, pr1, pr2, pr3, jb);
                                }
                            }
                        }
                    });
                    return Some(());
                }
            }
        }
        syrk_lower_rm(m_rows, kw, ld, &scratch.l_cm, &scratch.a_cm, &mut scratch.u_rm, u_ld, 0, m_rows);
        Self::scatter_u_rm::<SPILL, TIER>(
            0, r, u_start, u_ld, sn_upd, &scratch.u_rm, blocks,
            own_blk_lo, own_blk_hi, spill_splits, spill_b_idx, spill_b_val,
        );
        Some(())
    }

    #[inline(always)]
    fn scatter_u_rm<const SPILL: bool, const TIER: u8>(
        p_start: usize, p_end: usize, u_start: usize, u_ld: usize, sn_upd: &[u32], u_rm: &[f64],
        blocks: &mut [M], own_blk_lo: u32, own_blk_hi: u32,
        spill_splits: &[u32], spill_b_idx: &mut [Vec<u32>], spill_b_val: &mut [Vec<M>],
    ) {
        let mut pos = u_start + p_start * (p_start + 1) / 2;
        for p in p_start..p_end {
            let r0 = (4 * (p - p_start)) * u_ld; let r1 = r0 + u_ld; let r2 = r1 + u_ld; let r3 = r2 + u_ld;
            for q in 0..=p {
                let jb = 4 * q;
                let dst_i = sn_upd[pos]; pos += 1;
                if SPILL && (dst_i < own_blk_lo || dst_i >= own_blk_hi) {
                    let mut delta = ZERO;
                    for c in 0..4 {
                        delta[0][c] = -u_rm[r0 + jb + c]; delta[1][c] = -u_rm[r1 + jb + c];
                        delta[2][c] = -u_rm[r2 + jb + c]; delta[3][c] = -u_rm[r3 + jb + c];
                    }
                    push_spill(dst_i, delta, spill_splits, spill_b_idx, spill_b_val);
                } else {
                    let dst = &mut blocks[(dst_i - own_blk_lo) as usize];
                    #[cfg(target_arch = "x86_64")]
                    {
                        if TIER >= SIMD_AVX2 {
                            unsafe { sub_u_block_avx2(dst, u_rm, r0, r1, r2, r3, jb); }
                        } else {
                            sub_u_block_scalar(dst, u_rm, r0, r1, r2, r3, jb);
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    sub_u_block_scalar(dst, u_rm, r0, r1, r2, r3, jb);
                }
            }
        }
    }

    /// Parallel backward substitution L^T x = y with optional fused post-scaling.
    fn backward_sub<const SCALED: bool>(&self, y: &mut [V]) {
        let sym = &self.sym;
        if self.use_par_bck {
            if let Some(pool) = get_pool(self.n_threads) {
                for &si in self.trunk_sns.iter().rev() {
                    let sn = &sym.supernodes[si];
                    let k0 = sn.k0 as usize;
                    let k1 = k0 + sn.width as usize;
                    for k in (k0..k1).rev() {
                        let diag = sym.col_diag[k] as usize;
                        let rs = sym.col_row_ptr[k] as usize;
                        let re = sym.col_row_ptr[k + 1] as usize;
                        let mut v = y[k];
                        for p in 0..(re - rs) {
                            let row = sym.row_idx[rs + p] as usize;
                            sub_mtv(&mut v, &self.blocks[diag + 1 + p], y[row]);
                        }
                        y[k] = v;
                    }
                }
                let n_sub = self.subtrees.len();
                let next_task = AtomicUsize::new(0);
                let y_ptr = y.as_mut_ptr() as usize;
                let subtrees = &self.subtrees;
                let col_diag = &sym.col_diag;
                let col_row_ptr = &sym.col_row_ptr;
                let row_idx = &sym.row_idx;
                let blocks = &self.blocks;
                let scale = &self.scale;
                pool.run(self.n_threads.min(n_sub), |_, _| {
                    loop {
                        let ti = next_task.fetch_add(1, Ordering::Relaxed);
                        if ti >= n_sub { break; }
                        let st = &subtrees[ti];
                        // This worker owns only the subtree. Rows outside it
                        // belong to the already solved, read-only (un-post-scaled) trunk.
                        let y_sl = unsafe {
                            slice::from_raw_parts_mut((y_ptr as *mut V).add(st.col_start), st.col_end - st.col_start)
                        };
                        for k in (st.col_start..st.col_end).rev() {
                            let diag = col_diag[k] as usize;
                            let rs = col_row_ptr[k] as usize;
                            let re = col_row_ptr[k + 1] as usize;
                            let mut v = y_sl[k - st.col_start];
                            for p in 0..(re - rs) {
                                let row = row_idx[rs + p] as usize;
                                let x = if (st.col_start..st.col_end).contains(&row) {
                                    y_sl[row - st.col_start]
                                } else {
                                    unsafe { *(y_ptr as *const V).add(row) }
                                };
                                sub_mtv(&mut v, &blocks[diag + 1 + p], x);
                            }
                            y_sl[k - st.col_start] = v;
                        }
                        if SCALED {
                            for k in st.col_start..st.col_end {
                                let sk = scale[k];
                                let yk = &mut y_sl[k - st.col_start];
                                for j in 0..4 { yk[j] *= sk[j]; }
                            }
                        }
                    }
                });
                if SCALED {
                    for &si in &self.trunk_sns {
                        let sn = &sym.supernodes[si];
                        let k0 = sn.k0 as usize;
                        let k1 = k0 + sn.width as usize;
                        for k in k0..k1 {
                            for j in 0..4 { y[k][j] *= self.scale[k][j]; }
                        }
                    }
                }
                return;
            }
        }
        for k in (0..self.n).rev() {
            let diag = sym.col_diag[k] as usize;
            let rs = sym.col_row_ptr[k] as usize;
            let re = sym.col_row_ptr[k + 1] as usize;
            let mut v = y[k];
            for p in 0..(re - rs) {
                let row = sym.row_idx[rs + p] as usize;
                sub_mtv(&mut v, &self.blocks[diag + 1 + p], y[row]);
            }
            y[k] = v;
        }
        if SCALED {
            for k in 0..self.n {
                for j in 0..4 { y[k][j] *= self.scale[k][j]; }
            }
        }
    }

    fn factor_and_solve<const INERTIA_MODE: u8, const SCALED: bool>(&mut self) -> Option<()> {
        self.negative = 0;
        self.local_shifts = 0;
        let pool_opt = if self.use_par_factor { get_pool(self.n_threads) } else { None };
        if pool_opt.is_none() {
            let sym = &self.sym;
            let mut neg = 0usize; let mut shifts = 0usize;
            let (mut du2, mut dv) = (Vec::new(), Vec::new());
            for sn in &sym.supernodes {
                Self::factor_supernode::<INERTIA_MODE, false>(
                    sn, &sym.col_diag, &sym.sn_rows, &sym.sn_upd,
                    &mut self.blocks, &mut self.rhs, &self.scale, &mut self.orig_diag,
                    &mut self.scratch[0], &mut neg, &mut shifts,
                    0, u32::MAX, 0, usize::MAX,
                    &[], &mut [], &mut [], &mut du2, &mut dv, None,
                )?;
            }
            self.negative = neg; self.local_shifts = shifts;
        } else {
            let pool = pool_opt.unwrap();
            let sym = &self.sym;
            let n_sub = self.subtrees.len();
            let nb = self.n_spill_buckets;
            let max_w = self.n_threads.min(n_sub);
            let next_task = AtomicUsize::new(0);
            let failed = AtomicBool::new(false);
            let neg_total = AtomicUsize::new(0);
            let shift_total = AtomicUsize::new(0);

            let blocks_ptr = self.blocks.as_mut_ptr() as usize;
            let rhs_ptr = self.rhs.as_mut_ptr() as usize;
            let orig_diag_ptr = self.orig_diag.as_mut_ptr() as usize;
            let scratch_ptr = self.scratch.as_mut_ptr() as usize;
            let spill_b_idx_ptr = self.spill_b_idx.as_mut_ptr() as usize;
            let spill_b_val_ptr = self.spill_b_val.as_mut_ptr() as usize;
            let spill_ridx_ptr = self.spill_rhs_idx.as_mut_ptr() as usize;
            let spill_rval_ptr = self.spill_rhs_val.as_mut_ptr() as usize;

            let col_diag = &sym.col_diag; let supernodes = &sym.supernodes;
            let sn_rows = &sym.sn_rows; let sn_upd = &sym.sn_upd;
            let scale = &self.scale; let subtrees = &self.subtrees;
            let spill_splits = &self.spill_splits;

            pool.run(max_w, |tid, _| {
                let scr = unsafe { &mut *(scratch_ptr as *mut FactorScratch).add(tid) };
                let mut local_neg = 0usize; let mut local_sh = 0usize;
                loop {
                    if failed.load(Ordering::Relaxed) { break; }
                    let ti = next_task.fetch_add(1, Ordering::Relaxed);
                    if ti >= n_sub { break; }
                    let st = &subtrees[ti];
                    let blocks_sl = unsafe {
                        slice::from_raw_parts_mut((blocks_ptr as *mut M).add(st.blk_start as usize),
                                                  (st.blk_end - st.blk_start) as usize)
                    };
                    let rhs_sl = unsafe { slice::from_raw_parts_mut((rhs_ptr as *mut V).add(st.col_start), st.col_end - st.col_start) };
                    let od_sl = unsafe { slice::from_raw_parts_mut((orig_diag_ptr as *mut M).add(st.col_start), st.col_end - st.col_start) };
                    let sb_idx = unsafe { slice::from_raw_parts_mut((spill_b_idx_ptr as *mut Vec<u32>).add(ti * nb), nb) };
                    let sb_val = unsafe { slice::from_raw_parts_mut((spill_b_val_ptr as *mut Vec<M>).add(ti * nb), nb) };
                    for b in 0..nb { sb_idx[b].clear(); sb_val[b].clear(); }
                    let sr_idx = unsafe { &mut *(spill_ridx_ptr as *mut Vec<u32>).add(ti) };
                    let sr_val = unsafe { &mut *(spill_rval_ptr as *mut Vec<V>).add(ti) };
                    sr_idx.clear(); sr_val.clear();
                    for si in st.sn_start..st.sn_end {
                        let ok = Self::factor_supernode::<INERTIA_MODE, true>(
                            &supernodes[si], col_diag, sn_rows, sn_upd,
                            blocks_sl, rhs_sl, scale, od_sl, scr, &mut local_neg, &mut local_sh,
                            st.blk_start, st.blk_end, st.col_start, st.col_end,
                            spill_splits, sb_idx, sb_val, sr_idx, sr_val, None,
                        );
                        if ok.is_none() { failed.store(true, Ordering::Release); break; }
                    }
                }
                neg_total.fetch_add(local_neg, Ordering::Relaxed);
                shift_total.fetch_add(local_sh, Ordering::Relaxed);
            });

            if failed.load(Ordering::Acquire) { return None; }

            // Parallel AVX-512/AVX2 spillover merge in deterministic ascending sn_start order!
            // Each bucket b owns strictly disjoint trunk dst_i blocks via spill_splits.
            let merge_order = &self.subtree_merge_order;
            if nb > 1 {
                let spill_b_idx = &self.spill_b_idx;
                let spill_b_val = &self.spill_b_val;
                pool.run_chunks(nb, |b| {
                    for &ti in merge_order {
                        let s_idx = &spill_b_idx[ti * nb + b];
                        let s_val = &spill_b_val[ti * nb + b];
                        for p in 0..s_idx.len() {
                            let dst = unsafe { &mut *(blocks_ptr as *mut M).add(s_idx[p] as usize) };
                            add_block_4x4(dst, &s_val[p]);
                        }
                    }
                });
            } else {
                for &ti in merge_order {
                    let s_idx = &self.spill_b_idx[ti];
                    let s_val = &self.spill_b_val[ti];
                    for p in 0..s_idx.len() {
                        add_block_4x4(&mut self.blocks[s_idx[p] as usize], &s_val[p]);
                    }
                }
            }
            for &ti in merge_order {
                let sr_idx = &self.spill_rhs_idx[ti]; let sr_val = &self.spill_rhs_val[ti];
                for p in 0..sr_idx.len() {
                    let dst = &mut self.rhs[sr_idx[p] as usize];
                    let dv = &sr_val[p];
                    for r in 0..4 { dst[r] += dv[r]; }
                }
            }
            let mut trunk_neg = neg_total.load(Ordering::Relaxed);
            let mut trunk_sh = shift_total.load(Ordering::Relaxed);
            let (mut du2, mut dv) = (Vec::new(), Vec::new());
            let pool_arg = Some((pool, self.n_threads));
            for &si in &self.trunk_sns {
                Self::factor_supernode::<INERTIA_MODE, false>(
                    &self.sym.supernodes[si], &self.sym.col_diag, &self.sym.sn_rows, &self.sym.sn_upd,
                    &mut self.blocks, &mut self.rhs, &self.scale, &mut self.orig_diag,
                    &mut self.scratch[0], &mut trunk_neg, &mut trunk_sh,
                    0, u32::MAX, 0, usize::MAX,
                    &[], &mut [], &mut [], &mut du2, &mut dv, pool_arg,
                )?;
            }
            self.negative = trunk_neg; self.local_shifts = trunk_sh;
        }

        if INERTIA_MODE != 2 {
            let mut rhs = std::mem::take(&mut self.rhs);
            self.backward_sub::<SCALED>(&mut rhs);
            self.rhs = rhs;
        }
        Some(())
    }

    /// Parallel subtree-based forward/diag/backward triangular solve (`L D L^T x = y`)
    /// with optional fused pre/post diagonal scaling and deterministic sn_start spill merge!
    fn backsolve_impl<const SCALED: bool>(&mut self, y: &mut [V]) {
        let n = self.n;
        if self.use_par_bck {
            if let Some(pool) = get_pool(self.n_threads) {
                let sym = &self.sym;
                let n_sub = self.subtrees.len();
                let next_task = AtomicUsize::new(0);
                let y_ptr = y.as_mut_ptr() as usize;
                let sr_idx_ptr = self.spill_rhs_idx.as_mut_ptr() as usize;
                let sr_val_ptr = self.spill_rhs_val.as_mut_ptr() as usize;
                let subtrees = &self.subtrees;
                let col_diag = &sym.col_diag;
                let col_row_ptr = &sym.col_row_ptr;
                let row_idx = &sym.row_idx;
                let blocks = &self.blocks;
                let scale = &self.scale;

                // 1. Parallel forward sweep on disjoint subtrees (+ fused pre-scaling & diag scale)
                pool.run(self.n_threads.min(n_sub), |_, _| {
                    loop {
                        let ti = next_task.fetch_add(1, Ordering::Relaxed);
                        if ti >= n_sub { break; }
                        let st = &subtrees[ti];
                        let sr_idx = unsafe { &mut *(sr_idx_ptr as *mut Vec<u32>).add(ti) };
                        let sr_val = unsafe { &mut *(sr_val_ptr as *mut Vec<V>).add(ti) };
                        sr_idx.clear(); sr_val.clear();
                        let y_sl = unsafe {
                            slice::from_raw_parts_mut((y_ptr as *mut V).add(st.col_start), st.col_end - st.col_start)
                        };
                        if SCALED {
                            for k in st.col_start..st.col_end {
                                let sk = scale[k];
                                let yk = &mut y_sl[k - st.col_start];
                                for j in 0..4 { yk[j] *= sk[j]; }
                            }
                        }
                        for k in st.col_start..st.col_end {
                            let yk = y_sl[k - st.col_start];
                            let diag = col_diag[k] as usize;
                            let rs = col_row_ptr[k] as usize;
                            let re = col_row_ptr[k + 1] as usize;
                            for p in 0..(re - rs) {
                                let row = row_idx[rs + p] as usize;
                                if row < st.col_start || row >= st.col_end {
                                    let mut dr = [0.0; 4];
                                    sub_mv(&mut dr, &blocks[diag + 1 + p], yk);
                                    sr_idx.push(row as u32); sr_val.push(dr);
                                } else {
                                    sub_mv(&mut y_sl[row - st.col_start], &blocks[diag + 1 + p], yk);
                                }
                            }
                            y_sl[k - st.col_start] = mul_mv(&blocks[diag], yk);
                        }
                    }
                });

                if SCALED {
                    for &si in &self.trunk_sns {
                        let sn = &sym.supernodes[si];
                        let k0 = sn.k0 as usize;
                        let k1 = k0 + sn.width as usize;
                        for k in k0..k1 {
                            for j in 0..4 { y[k][j] *= self.scale[k][j]; }
                        }
                    }
                }
                // Merge spillover into trunk RHS in deterministic sn_start order
                for &ti in &self.subtree_merge_order {
                    let sr_idx = &self.spill_rhs_idx[ti];
                    let sr_val = &self.spill_rhs_val[ti];
                    for p in 0..sr_idx.len() {
                        let dst = &mut y[sr_idx[p] as usize];
                        let dv = &sr_val[p];
                        for r in 0..4 { dst[r] += dv[r]; }
                    }
                }
                // Trunk forward + diagonal
                for &si in &self.trunk_sns {
                    let sn = &sym.supernodes[si];
                    let k0 = sn.k0 as usize;
                    let k1 = k0 + sn.width as usize;
                    for k in k0..k1 {
                        let yk = y[k];
                        let diag = sym.col_diag[k] as usize;
                        let rs = sym.col_row_ptr[k] as usize;
                        let re = sym.col_row_ptr[k + 1] as usize;
                        for p in 0..(re - rs) {
                            let row = sym.row_idx[rs + p] as usize;
                            sub_mv(&mut y[row], &self.blocks[diag + 1 + p], yk);
                        }
                        y[k] = mul_mv(&self.blocks[diag], yk);
                    }
                }
                // Parallel backward sweep (+ fused post-scaling)
                self.backward_sub::<SCALED>(y);
                return;
            }
        }
        // Single-threaded fused pre-scale + forward + diag + backward + post-scale
        let sym = &self.sym;
        if SCALED {
            for i in 0..n {
                for j in 0..4 { y[i][j] *= self.scale[i][j]; }
            }
        }
        for k in 0..n {
            let yk = y[k];
            let diag = sym.col_diag[k] as usize;
            let rs = sym.col_row_ptr[k] as usize;
            let re = sym.col_row_ptr[k + 1] as usize;
            for p in 0..(re - rs) {
                let row = sym.row_idx[rs + p] as usize;
                sub_mv(&mut y[row], &self.blocks[diag + 1 + p], yk);
            }
            y[k] = mul_mv(&self.blocks[diag], yk);
        }
        for k in (0..n).rev() {
            let diag = sym.col_diag[k] as usize;
            let rs = sym.col_row_ptr[k] as usize;
            let re = sym.col_row_ptr[k + 1] as usize;
            let mut v = y[k];
            for p in 0..(re - rs) {
                let row = sym.row_idx[rs + p] as usize;
                sub_mtv(&mut v, &self.blocks[diag + 1 + p], y[row]);
            }
            y[k] = v;
        }
        if SCALED {
            for i in 0..n {
                for j in 0..4 { y[i][j] *= self.scale[i][j]; }
            }
        }
    }

    #[inline]
    fn solve_with_factors(&mut self, y: &mut [V]) {
        if self.equilibrated {
            self.backsolve_impl::<true>(y);
        } else {
            self.backsolve_impl::<false>(y);
        }
    }

    fn refine_solution(&mut self, x: &mut [V], b_full: &[V], err: f64, tol: f64) -> f64 {
        let n = self.n;
        let mut work = std::mem::take(&mut self.work);
        let (mut best_r, bmax) = self.residual(x, b_full, &mut work);
        let thresh = ((if err < 1e-4 { 1e-10 } else { 1e-7 }) * (1. + bmax)).min(0.01 * err.max(tol));
        let max_ref = if err < 1e-4 { 3 } else { 2 };
        for _ in 0..max_ref {
            if best_r <= thresh || !best_r.is_finite() { break; }
            self.solve_with_factors(&mut work);
            for i in 0..n {
                for j in 0..4 { self.cand[i][j] = x[i][j] + work[i][j]; }
            }
            let (new_r, _) = self.residual(&self.cand, b_full, &mut work);
            if new_r < best_r {
                x.copy_from_slice(&self.cand);
                best_r = new_r;
            } else { break; }
        }
        self.work = work;
        best_r
    }

    fn residual(&self, x: &[V], b: &[V], out: &mut [V]) -> (f64, f64) {
        let n = self.n;
        let sym = &self.sym;
        if n >= 8000 && self.n_threads > 1 {
            if let Some(pool) = get_pool(self.n_threads) {
                let nw = self.n_threads.min(16);
                let mut partials = [(0.0f64, 0.0f64); 16];
                let p_ptr = partials.as_mut_ptr() as usize;
                let out_ptr = out.as_mut_ptr() as usize;
                let orig_diag = &self.orig_diag;
                let orig_off = &self.orig_off;
                let orig_u = &sym.orig_u;
                let orig_v = &sym.orig_v;
                let bo_ptr = &sym.bus_orig_ptr;
                let bo_idx = &sym.bus_orig_idx;
                pool.run(nw, |tid, n_w| {
                    let k0 = n * tid / n_w;
                    let k1 = n * (tid + 1) / n_w;
                    let out_sl = unsafe { slice::from_raw_parts_mut((out_ptr as *mut V).add(k0), k1 - k0) };
                    let mut rmax = 0.0f64;
                    let mut bmax = 0.0f64;
                    for off in 0..(k1 - k0) {
                        let k = k0 + off;
                        let mut v = b[k];
                        sub_mv(&mut v, &orig_diag[k], x[k]);
                        let s = bo_ptr[k] as usize;
                        let e = bo_ptr[k + 1] as usize;
                        for p in s..e {
                            let code = bo_idx[p];
                            let idx = (code >> 1) as usize;
                            if (code & 1) != 0 {
                                sub_mv(&mut v, &orig_off[idx], x[orig_u[idx] as usize]);
                            } else {
                                sub_mtv(&mut v, &orig_off[idx], x[orig_v[idx] as usize]);
                            }
                        }
                        out_sl[off] = v;
                        for j in 0..4 {
                            rmax = max_nan(rmax, v[j].abs());
                            bmax = max_nan(bmax, b[k][j].abs());
                        }
                    }
                    unsafe { *(p_ptr as *mut (f64, f64)).add(tid) = (rmax, bmax); }
                });
                let mut rmax = 0.0f64;
                let mut bmax = 0.0f64;
                for t in 0..nw {
                    rmax = max_nan(rmax, partials[t].0);
                    bmax = max_nan(bmax, partials[t].1);
                }
                return (rmax, bmax);
            }
        }
        for k in 0..n {
            let mut v = b[k];
            sub_mv(&mut v, &self.orig_diag[k], x[k]);
            out[k] = v;
        }
        for idx in 0..sym.orig_u.len() {
            let u = sym.orig_u[idx] as usize;
            let v = sym.orig_v[idx] as usize;
            let a = &self.orig_off[idx];
            sub_mv(&mut out[v], a, x[u]);
            sub_mtv(&mut out[u], a, x[v]);
        }
        let mut rmax = 0.0_f64;
        let mut bmax = 0.0_f64;
        for i in 0..n {
            for j in 0..4 {
                rmax = max_nan(rmax, out[i][j].abs());
                bmax = max_nan(bmax, b[i][j].abs());
            }
        }
        (rmax, bmax)
    }

    fn scatter_to_blocks(&mut self, equilibrate: bool) {
        let n = self.n;
        let m_uniq = self.sym.orig_u.len();
        let pool_opt = if self.n_threads > 1 { get_pool(self.n_threads) } else { None };
        if let Some(pool) = pool_opt {
            if self.blocks.len() >= 32_768 {
                let ptr = self.blocks.as_mut_ptr() as usize;
                let len = self.blocks.len();
                pool.run(self.n_threads, |tid, nw| {
                    let s = len * tid / nw; let e = len * (tid + 1) / nw;
                    let sl = unsafe { slice::from_raw_parts_mut((ptr as *mut M).add(s), e - s) };
                    sl.fill(ZERO);
                });
            } else {
                self.blocks.fill(ZERO);
            }
        } else {
            self.blocks.fill(ZERO);
        }

        let sym = &self.sym;
        if let Some(pool) = pool_opt {
            if n >= 8000 {
                let blk_ptr = self.blocks.as_mut_ptr() as usize;
                let col_diag = &sym.col_diag; let orig_diag = &self.orig_diag;
                let orig_u = &sym.orig_u; let orig_v = &sym.orig_v;
                let orig_off = &self.orig_off; let orig_edge_blk = &sym.orig_edge_blk;
                let scale = &self.scale;
                if !equilibrate {
                    pool.run(self.n_threads, |tid, nw| {
                        let ks = n * tid / nw; let ke = n * (tid + 1) / nw;
                        for k in ks..ke {
                            unsafe { *(blk_ptr as *mut M).add(col_diag[k] as usize) = orig_diag[k]; }
                        }
                        let es = m_uniq * tid / nw; let ee = m_uniq * (tid + 1) / nw;
                        for idx in es..ee {
                            unsafe { *(blk_ptr as *mut M).add(orig_edge_blk[idx] as usize) = orig_off[idx]; }
                        }
                    });
                } else {
                    pool.run(self.n_threads, |tid, nw| {
                        let ks = n * tid / nw; let ke = n * (tid + 1) / nw;
                        for k in ks..ke {
                            let dk = scale[k]; let d = &orig_diag[k];
                            let dst = unsafe { &mut *(blk_ptr as *mut M).add(col_diag[k] as usize) };
                            for r in 0..4 { let dkr = dk[r]; for s in 0..4 { dst[r][s] = d[r][s] * (dkr * dk[s]); } }
                        }
                        let es = m_uniq * tid / nw; let ee = m_uniq * (tid + 1) / nw;
                        for idx in es..ee {
                            let du = scale[orig_u[idx] as usize]; let dv = scale[orig_v[idx] as usize];
                            let a = &orig_off[idx];
                            let dst = unsafe { &mut *(blk_ptr as *mut M).add(orig_edge_blk[idx] as usize) };
                            for r in 0..4 { let dvr = dv[r]; for s in 0..4 { dst[r][s] = a[r][s] * (dvr * du[s]); } }
                        }
                    });
                }
                return;
            }
        }
        if !equilibrate {
            for k in 0..n { self.blocks[sym.col_diag[k] as usize] = self.orig_diag[k]; }
            for idx in 0..m_uniq { self.blocks[sym.orig_edge_blk[idx] as usize] = self.orig_off[idx]; }
        } else {
            for k in 0..n {
                let dk = self.scale[k]; let d = &self.orig_diag[k];
                let dst = &mut self.blocks[sym.col_diag[k] as usize];
                for r in 0..4 { let dkr = dk[r]; for s in 0..4 { dst[r][s] = d[r][s] * (dkr * dk[s]); } }
            }
            for idx in 0..m_uniq {
                let du = self.scale[sym.orig_u[idx] as usize]; let dv = self.scale[sym.orig_v[idx] as usize];
                let a = &self.orig_off[idx];
                let dst = &mut self.blocks[sym.orig_edge_blk[idx] as usize];
                for r in 0..4 { let dvr = dv[r]; for s in 0..4 { dst[r][s] = a[r][s] * (dvr * du[s]); } }
            }
        }
    }

    fn factor_and_solve_affine<const INERTIA_MODE: u8>(&mut self, check_res: bool) -> Option<()> {
        let n = self.n;
        let max_diag = if self.max_diag_val > 0.0 {
            self.max_diag_val
        } else {
            let mut md = 0.0_f64;
            for d in &self.orig_diag {
                md = md.max(d[0][0].abs()).max(d[1][1].abs()).max(d[2][2].abs()).max(d[3][3].abs());
            }
            self.max_diag_val = md;
            md
        };
        if INERTIA_MODE != 2 {
            self.rhs_orig.copy_from_slice(&self.rhs);
        }
        if max_diag <= 1e7 && !check_res {
            if self.equilibrated {
                self.equilibrated = false;
                self.scale.fill([1.; 4]);
            }
            self.scatter_to_blocks(false);
            self.factor_and_solve::<INERTIA_MODE, false>()?;
            return Some(());
        }

        self.equilibrated = true;
        // Parallel bus-gather equilibration: computes row max-norms, scale[k], and rhs[k] *= scale[k] in 1 pass!
        if n >= 8000 && self.n_threads > 1 {
            if let Some(pool) = get_pool(self.n_threads) {
                let orig_diag = &self.orig_diag;
                let orig_off = &self.orig_off;
                let bo_ptr = &self.sym.bus_orig_ptr;
                let bo_idx = &self.sym.bus_orig_idx;
                let scale_ptr = self.scale.as_mut_ptr() as usize;
                let rhs_ptr = self.rhs.as_mut_ptr() as usize;
                pool.run(self.n_threads, |tid, nw| {
                    let k0 = n * tid / nw;
                    let k1 = n * (tid + 1) / nw;
                    let sc_sl = unsafe { slice::from_raw_parts_mut((scale_ptr as *mut V).add(k0), k1 - k0) };
                    let rhs_sl = unsafe { slice::from_raw_parts_mut((rhs_ptr as *mut V).add(k0), k1 - k0) };
                    for off in 0..(k1 - k0) {
                        let k = k0 + off;
                        let d = &orig_diag[k];
                        let mut w = [
                            d[0][0].abs().max(d[0][1].abs()).max(d[0][2].abs()).max(d[0][3].abs()),
                            d[1][0].abs().max(d[1][1].abs()).max(d[1][2].abs()).max(d[1][3].abs()),
                            d[2][0].abs().max(d[2][1].abs()).max(d[2][2].abs()).max(d[2][3].abs()),
                            d[3][0].abs().max(d[3][1].abs()).max(d[3][2].abs()).max(d[3][3].abs()),
                        ];
                        let s = bo_ptr[k] as usize;
                        let e = bo_ptr[k + 1] as usize;
                        for p in s..e {
                            let code = bo_idx[p];
                            let a = &orig_off[(code >> 1) as usize];
                            if (code & 1) != 0 {
                                for r in 0..4 {
                                    let m = a[r][0].abs().max(a[r][1].abs()).max(a[r][2].abs()).max(a[r][3].abs());
                                    if m > w[r] { w[r] = m; }
                                }
                            } else {
                                for c in 0..4 {
                                    let m = a[0][c].abs().max(a[1][c].abs()).max(a[2][c].abs()).max(a[3][c].abs());
                                    if m > w[c] { w[c] = m; }
                                }
                            }
                        }
                        let mut sk = [1.0f64; 4];
                        for j in 0..4 {
                            if w[j] > 0. { sk[j] = w[j].sqrt().recip(); }
                            rhs_sl[off][j] *= sk[j];
                        }
                        sc_sl[off] = sk;
                    }
                });
                self.scatter_to_blocks(true);
                self.factor_and_solve::<INERTIA_MODE, true>()?;
                return Some(());
            }
        }
        for k in 0..n {
            let d = &self.orig_diag[k];
            let mut w = [0.0f64; 4];
            for r in 0..4 { w[r] = d[r][0].abs().max(d[r][1].abs()).max(d[r][2].abs()).max(d[r][3].abs()); }
            self.work[k] = w;
        }
        for idx in 0..self.sym.orig_u.len() {
            let u = self.sym.orig_u[idx] as usize; let v = self.sym.orig_v[idx] as usize;
            let a = &self.orig_off[idx];
            for r in 0..4 {
                for s in 0..4 {
                    let val = a[r][s].abs();
                    if val > self.work[v][r] { self.work[v][r] = val; }
                    if val > self.work[u][s] { self.work[u][s] = val; }
                }
            }
        }
        for i in 0..n {
            for j in 0..4 {
                let v = self.work[i][j];
                let s = if v > 0. { v.sqrt().recip() } else { 1.0 };
                self.scale[i][j] = s;
                self.rhs[i][j] *= s;
            }
        }
        self.scatter_to_blocks(true);
        self.factor_and_solve::<INERTIA_MODE, true>()?;
        Some(())
    }
}

// ============================================================================
// Interior-Point Model (Fused Mehrotra PC + Smart Gondzio MCC)
// ============================================================================
#[derive(Default, Copy, Clone)]
struct Bound { base: f64, slope: f64 }
impl Bound {
    #[inline(always)]
    fn at(self, dx: f64) -> f64 { self.base + self.slope * dx }
}

#[inline(always)]
fn normal(x: f64, lo: f64, hi: f64, dual: f64) -> f64 {
    if !x.is_finite() || !dual.is_finite() {
        return f64::NAN;
    }
    if !lo.is_finite() && !hi.is_finite() {
        return dual.abs();
    }
    max_nan(
        (x - (x + dual).clamp(lo, hi)).abs(),
        dual.abs() * (x - x.clamp(lo, hi)).abs(),
    )
}

/// Gondzio lower-only complementarity delta with double-negative guard:
/// if both s_try <= 0 and z_try <= 0, their product would look positive, so negate it.
#[inline(always)]
fn mcc_dt(s_try: f64, z_try: f64, lo_box: f64, dtau_lim: f64) -> f64 {
    let v = if s_try <= 0.0 && z_try <= 0.0 {
        -(s_try * z_try)
    } else {
        s_try * z_try
    };
    if v < lo_box { (lo_box - v).min(dtau_lim) } else { 0.0 }
}

#[derive(Default, Copy, Clone)]
struct GeneratorStep { r: f64, inv: f64, bound: Bound }

#[derive(Copy, Clone, Default)]
struct ThermalSoftSpec {
    w1: f64,
    c1: f64,
    c2: f64,
    enabled: bool,
}

#[derive(Copy, Clone, Default)]
struct ThermalSoftState {
    s1: f64,
    s2: f64,
    m1: f64,
    m2: f64,
    ds1: f64,
    ds2: f64,
    p1: Pair,
    p2: Interior,
}

impl ThermalSoftState {
    #[inline(always)]
    fn advance(&mut self, step: [f64; 2], w1: f64) -> (f64, usize) {
        let mut prod = 0.0;
        let mut cnt = 0usize;
        if w1 > 0.0 {
            self.s1 += step[0] * self.ds1;
            self.m1 = self.p1.hi.advance(step) - self.p1.lo.advance(step);
            prod += self.p1.lo.z * self.p1.lo.slack + self.p1.hi.z * self.p1.hi.slack;
            cnt += 2;
        }
        self.s2 += step[0] * self.ds2;
        self.m2 = self.p2.advance(step);
        prod += self.p2.z * self.p2.slack;
        cnt += 1;
        (prod, cnt)
    }
}

#[derive(Copy, Clone, Default)]
struct VoltageSoftSpec {
    w1: f64,
    c1: f64,
    c2: f64,
    enabled: bool,
}

#[derive(Copy, Clone, Default)]
struct VoltageSideState {
    s1: f64,
    s2: f64,
    m1: f64,
    m2: f64,
    ds1: f64,
    ds2: f64,
    p1: Pair,
    p2: Interior,
}

impl VoltageSideState {
    #[inline(always)]
    fn advance(&mut self, step: [f64; 2], w1: f64) -> (f64, usize) {
        let mut prod = 0.0;
        let mut cnt = 0usize;
        if w1 > 0.0 {
            self.s1 += step[0] * self.ds1;
            self.m1 = self.p1.hi.advance(step) - self.p1.lo.advance(step);
            prod += self.p1.lo.z * self.p1.lo.slack + self.p1.hi.z * self.p1.hi.slack;
            cnt += 2;
        }
        self.s2 += step[0] * self.ds2;
        self.m2 = self.p2.advance(step);
        prod += self.p2.z * self.p2.slack;
        cnt += 1;
        (prod, cnt)
    }
}

#[derive(Copy, Clone, Default)]
struct VoltageSoftState {
    lo: VoltageSideState,
    hi: VoltageSideState,
}

#[derive(Copy, Clone, Default)]
struct VoltageSideStep {
    inv_d: f64,
    alpha: f64,
    h1_inv: f64,
    h2_inv: f64,
    g1_0: f64,
    g2_0: f64,
}

impl VoltageSideStep {
    #[inline(always)]
    fn delta_z(&self, v_int: &Interior, side: &VoltageSideState, w1: f64, dt_v: f64, dt_s: [f64; 3]) -> f64 {
        let dg1 = if w1 > 0.0 {
            -(dt_s[1] * side.p1.hi.inv_denom - dt_s[0] * side.p1.lo.inv_denom)
        } else {
            0.0
        };
        let dg2 = dt_s[2] * side.p2.inv_denom;
        let du = self.h1_inv * dg1 + self.h2_inv * dg2;
        (dt_v - v_int.z * du) * self.inv_d
    }

    #[inline(always)]
    fn eval_dir(
        &self,
        d_sign: f64,
        v_int: &mut Interior,
        side: &mut VoltageSideState,
        w1: f64,
        t_v: f64,
        t_s: [f64; 3],
        frac: f64,
        step: &mut [f64; 2],
    ) -> ([f64; 4], usize) {
        let g1 = if w1 > 0.0 {
            self.g1_0 - (t_s[1] * side.p1.hi.inv_denom - t_s[0] * side.p1.lo.inv_denom)
        } else {
            0.0
        };
        let g2 = self.g2_0 + t_s[2] * side.p2.inv_denom;
        let u = self.h1_inv * g1 + self.h2_inv * g2;
        let dz = (t_v - v_int.z * (v_int.margin - d_sign + u)) * self.inv_d;
        let dsig = u + self.alpha * dz;
        let ds = v_int.margin - d_sign + dsig - v_int.slack + v_int.prox * dz;
        v_int.ds = ds;
        v_int.dz = dz;
        if ds < 0.0 { step[0] = step[0].min(-frac * v_int.slack / ds); }
        if dz < 0.0 { step[1] = step[1].min(-frac * v_int.z / dz); }
        let mut q = [v_int.slack * v_int.z, v_int.z * ds, v_int.slack * dz, ds * dz];
        let mut cnt = 1usize;
        if w1 > 0.0 {
            let ds1 = self.h1_inv * (g1 + dz);
            side.ds1 = ds1;
            side.p1.lo.direction(-ds1, t_s[0], frac, step);
            side.p1.hi.direction(ds1, t_s[1], frac, step);
            let lo = &side.p1.lo;
            let hi = &side.p1.hi;
            q[0] += lo.slack * lo.z + hi.slack * hi.z;
            q[1] += lo.z * lo.ds + hi.z * hi.ds;
            q[2] += lo.slack * lo.dz + hi.slack * hi.dz;
            q[3] += lo.ds * lo.dz + hi.ds * hi.dz;
            cnt += 2;
        } else {
            side.ds1 = 0.0;
        }
        let ds2 = self.h2_inv * (g2 + dz);
        side.ds2 = ds2;
        side.p2.direction(-ds2, t_s[2], frac, step);
        q[0] += side.p2.slack * side.p2.z;
        q[1] += side.p2.z * side.p2.ds;
        q[2] += side.p2.slack * side.p2.dz;
        q[3] += side.p2.ds * side.p2.dz;
        cnt += 1;
        (q, cnt)
    }
}

#[derive(Copy, Clone, Default)]
struct VoltageSoftStep {
    lo: VoltageSideStep,
    hi: VoltageSideStep,
}

#[inline(always)]
fn linearize_vsoft_side(
    v_int: &mut Interior,
    side: &mut VoltageSideState,
    margin_base: f64,
    z_init: f64,
    spec: VoltageSoftSpec,
    reg: f64,
    push: f64,
    target_init: f64,
    target_rhs: f64,
) -> (Bound, VoltageSideStep, f64, f64) {
    let margin = margin_base + side.s1 + side.s2;
    let mut err = 0.0f64;
    let mut stat = 0.0f64;
    if push > 0.0 {
        v_int.slack = margin.max(push);
        v_int.z = z_init.max(target_init / v_int.slack);
        let z_cur = v_int.z;
        if spec.w1 > 0.0 {
            let p1_cap = push.min(0.25 * spec.w1).max(1e-12);
            let p1_lo = (target_init / spec.c1.max(1.0)).min(p1_cap).max(1e-5_f64.min(p1_cap));
            let p1_hi = p1_cap;
            side.p1.lo.slack = side.s1.max(p1_lo);
            side.p1.hi.slack = (spec.w1 - side.s1).max(p1_hi);
            side.p1.hi.z = (target_init / side.p1.hi.slack).max(1e-12);
            side.p1.lo.z = (spec.c1 - z_cur + side.p1.hi.z).max(target_init / side.p1.lo.slack);
            side.m1 = side.p1.hi.z - side.p1.lo.z;
        } else {
            side.s1 = 0.0;
            side.m1 = 0.0;
            side.p1 = Pair::default();
        }
        let p2_cap = push.min(0.1).max(1e-12);
        let p2_lo = (target_init / spec.c2.max(1.0)).min(p2_cap).max(1e-5_f64.min(p2_cap));
        side.p2.slack = side.s2.max(p2_lo);
        side.p2.z = (spec.c2 - z_cur).max(target_init / side.p2.slack);
        side.m2 = side.p2.z;
    }
    let z_v = v_int.z;
    let prox_v = 1e-6 / z_v.abs().clamp(1.0, 1e5);
    v_int.margin = margin;
    v_int.prox = prox_v;
    let d_v = v_int.slack + prox_v * z_v;
    v_int.inv_denom = d_v.recip();

    let (h1_inv, g1_0, b1_tau_coeff) = if spec.w1 > 0.0 {
        let st1 = (spec.c1 - z_v + side.m1).abs();
        err = max_nan(err, max_nan(normal(side.s1, 0.0, spec.w1, side.m1), st1));
        stat = max_nan(stat, st1);
        let b1_0 = side.p1.linearize_soft(side.s1, 0.0, spec.w1, side.m1, target_init, 0.0);
        let h1_i = (b1_0.slope + reg).recip();
        let g1_0 = -(spec.c1 - z_v + b1_0.base);
        (h1_i, g1_0, side.p1.hi.inv_denom - side.p1.lo.inv_denom)
    } else {
        (0.0, 0.0, 0.0)
    };
    let st2 = (spec.c2 - z_v - side.m2).abs();
    err = max_nan(err, max_nan(normal(side.s2, 0.0, f64::INFINITY, -side.m2), st2));
    stat = max_nan(stat, st2);
    let prox2 = 1e-15 / side.m2.abs().clamp(1.0, 1e10);
    let a2_0 = side.p2.linearize(side.s2, side.m2, 0.0, target_init, 0.0, prox2, 0.0);
    let h2_inv = (a2_0.slope + reg).recip();
    let g2_0 = -(spec.c2 - z_v - a2_0.base);

    let alpha = h1_inv + h2_inv;
    let u_0 = h1_inv * g1_0 + h2_inv * g2_0;
    let u_rhs = u_0 + target_rhs * (h2_inv * side.p2.inv_denom - h1_inv * b1_tau_coeff);
    let inv_d = (d_v + alpha * z_v).recip();
    let base = z_v + (target_rhs - z_v * (margin + u_rhs)) * inv_d;
    let slope = z_v * inv_d;
    (
        Bound { base, slope },
        VoltageSideStep { inv_d, alpha, h1_inv, h2_inv, g1_0, g2_0 },
        err,
        stat,
    )
}

#[inline(always)]
fn linearize_bus_vm(
    v: f64,
    vmin: f64,
    vmax: f64,
    mv: f64,
    pair: &mut Pair,
    vspec: VoltageSoftSpec,
    vsoft: &mut VoltageSoftState,
    reg: f64,
    push: f64,
    target_init: f64,
    target_rhs: f64,
) -> (Bound, VoltageSoftStep, f64, f64) {
    if !vspec.enabled {
        let bv = pair.linearize(v, vmin, vmax, mv, push, target_init, target_rhs);
        return (bv, VoltageSoftStep::default(), normal(v, vmin, vmax, mv), 0.0);
    }
    let (lo_b, lo_st, err_l, stat_l) = linearize_vsoft_side(
        &mut pair.lo, &mut vsoft.lo, v - vmin, (-mv).max(0.0), vspec, reg, push, target_init, target_rhs,
    );
    let (hi_b, hi_st, err_h, stat_h) = linearize_vsoft_side(
        &mut pair.hi, &mut vsoft.hi, vmax - v, mv.max(0.0), vspec, reg, push, target_init, target_rhs,
    );
    let sig_l = vsoft.lo.s1 + vsoft.lo.s2;
    let sig_u = vsoft.hi.s1 + vsoft.hi.s2;
    let mut err = max_nan(err_l, err_h);
    err = max_nan(err, normal(v, vmin - sig_l, vmax + sig_u, mv));
    let stat = max_nan(stat_l, stat_h);
    (
        Bound { base: hi_b.base - lo_b.base, slope: hi_b.slope + lo_b.slope },
        VoltageSoftStep { lo: lo_st, hi: hi_st },
        err,
        stat,
    )
}

// ============================================================================
// Elastic Bus P/Q Mismatch Slacks (Local Schur Elimination into 4x4 Bus Block)
// ============================================================================
#[derive(Copy, Clone, Default)]
struct BusPqChannelSpec {
    w1: f64,
    c1: f64,
    c2: f64,
    enabled: bool,
}

#[derive(Copy, Clone, Default)]
struct BusPqSideState {
    s1: f64,
    s2: f64,
    m1: f64,
    m2: f64,
    ds1: f64,
    ds2: f64,
    p1: Pair,
    p2: Interior,
}

impl BusPqSideState {
    #[inline(always)]
    fn advance(&mut self, step: [f64; 2], w1: f64) -> (f64, usize) {
        let mut prod = 0.0;
        let mut cnt = 0usize;
        if w1 > 0.0 {
            self.s1 += step[0] * self.ds1;
            self.m1 = self.p1.hi.advance(step) - self.p1.lo.advance(step);
            prod += self.p1.lo.z * self.p1.lo.slack + self.p1.hi.z * self.p1.hi.slack;
            cnt += 2;
        }
        self.s2 += step[0] * self.ds2;
        self.m2 = self.p2.advance(step);
        prod += self.p2.z * self.p2.slack;
        cnt += 1;
        (prod, cnt)
    }
}

#[derive(Copy, Clone, Default)]
struct BusPqChannelState {
    pos: BusPqSideState,
    neg: BusPqSideState,
}

impl BusPqChannelState {
    #[inline(always)]
    fn mehrotra_tau(&self, w1: f64, tau_base: f64, w_me: f64, tau_cap: f64) -> [[f64; 3]; 2] {
        let side = |s: &BusPqSideState| -> [f64; 3] {
            [
                if w1 > 0.0 { (tau_base - w_me * s.p1.lo.ds * s.p1.lo.dz).clamp(0.0, tau_cap) } else { 0.0 },
                if w1 > 0.0 { (tau_base - w_me * s.p1.hi.ds * s.p1.hi.dz).clamp(0.0, tau_cap) } else { 0.0 },
                (tau_base - w_me * s.p2.ds * s.p2.dz).clamp(0.0, tau_cap),
            ]
        };
        [side(&self.pos), side(&self.neg)]
    }

    #[inline(always)]
    fn mcc_dt(&self, w1: f64, ap_try: f64, ad_try: f64, lo_box: f64, dtau_lim: f64) -> ([[f64; 3]; 2], bool) {
        let side = |s: &BusPqSideState| -> [f64; 3] {
            [
                if w1 > 0.0 { mcc_dt(s.p1.lo.slack + ap_try * s.p1.lo.ds, s.p1.lo.z + ad_try * s.p1.lo.dz, lo_box, dtau_lim) } else { 0.0 },
                if w1 > 0.0 { mcc_dt(s.p1.hi.slack + ap_try * s.p1.hi.ds, s.p1.hi.z + ad_try * s.p1.hi.dz, lo_box, dtau_lim) } else { 0.0 },
                mcc_dt(s.p2.slack + ap_try * s.p2.ds, s.p2.z + ad_try * s.p2.dz, lo_box, dtau_lim),
            ]
        };
        let dp = side(&self.pos);
        let dn = side(&self.neg);
        let nz = dp[0] != 0.0 || dp[1] != 0.0 || dp[2] != 0.0 || dn[0] != 0.0 || dn[1] != 0.0 || dn[2] != 0.0;
        ([dp, dn], nz)
    }
}

#[derive(Copy, Clone, Default)]
struct BusPqChannelStep {
    h_p1: f64,
    h_p2: f64,
    h_m1: f64,
    h_m2: f64,
    r_p1_0: f64,
    r_p2_0: f64,
    r_m1_0: f64,
    r_m2_0: f64,
}

impl BusPqChannelStep {
    /// Additive delta-RHS contribution to `rhs_cor[i][u + 2]` for Mehrotra / Gondzio MCC.
    #[inline(always)]
    fn delta_rhs(&self, st: &BusPqChannelState, w1: f64, dt_pos: [f64; 3], dt_neg: [f64; 3]) -> f64 {
        let mut dr = 0.0;
        if w1 > 0.0 {
            let db_p1 = dt_pos[1] * st.pos.p1.hi.inv_denom - dt_pos[0] * st.pos.p1.lo.inv_denom;
            let db_m1 = dt_neg[1] * st.neg.p1.hi.inv_denom - dt_neg[0] * st.neg.p1.lo.inv_denom;
            dr += db_p1 * self.h_p1 - db_m1 * self.h_m1;
        }
        let da_p2 = dt_pos[2] * st.pos.p2.inv_denom;
        let da_m2 = dt_neg[2] * st.neg.p2.inv_denom;
        dr += -da_p2 * self.h_p2 + da_m2 * self.h_m2;
        dr
    }

    #[inline(always)]
    fn eval_dir(
        &self,
        dlam: f64,
        st: &mut BusPqChannelState,
        w1: f64,
        t_pos: [f64; 3],
        t_neg: [f64; 3],
        frac: f64,
        step: &mut [f64; 2],
    ) -> ([f64; 4], usize) {
        let mut q = [0.0f64; 4];
        let mut cnt = 0usize;
        // Deficit (pos, enters balance with +1)
        if w1 > 0.0 {
            let db = t_pos[1] * st.pos.p1.hi.inv_denom - t_pos[0] * st.pos.p1.lo.inv_denom;
            let ds1 = self.r_p1_0 - self.h_p1 * (db + dlam);
            st.pos.ds1 = ds1;
            st.pos.p1.lo.direction(-ds1, t_pos[0], frac, step);
            st.pos.p1.hi.direction(ds1, t_pos[1], frac, step);
            let lo = &st.pos.p1.lo;
            let hi = &st.pos.p1.hi;
            q[0] += lo.slack * lo.z + hi.slack * hi.z;
            q[1] += lo.z * lo.ds + hi.z * hi.ds;
            q[2] += lo.slack * lo.dz + hi.slack * hi.dz;
            q[3] += lo.ds * lo.dz + hi.ds * hi.dz;
            cnt += 2;
        } else {
            st.pos.ds1 = 0.0;
        }
        {
            let da = t_pos[2] * st.pos.p2.inv_denom;
            let ds2 = self.r_p2_0 + self.h_p2 * (da - dlam);
            st.pos.ds2 = ds2;
            st.pos.p2.direction(-ds2, t_pos[2], frac, step);
            let p2 = &st.pos.p2;
            q[0] += p2.slack * p2.z;
            q[1] += p2.z * p2.ds;
            q[2] += p2.slack * p2.dz;
            q[3] += p2.ds * p2.dz;
            cnt += 1;
        }
        // Surplus (neg, enters balance with -1)
        if w1 > 0.0 {
            let db = t_neg[1] * st.neg.p1.hi.inv_denom - t_neg[0] * st.neg.p1.lo.inv_denom;
            let ds1 = self.r_m1_0 - self.h_m1 * db + self.h_m1 * dlam;
            st.neg.ds1 = ds1;
            st.neg.p1.lo.direction(-ds1, t_neg[0], frac, step);
            st.neg.p1.hi.direction(ds1, t_neg[1], frac, step);
            let lo = &st.neg.p1.lo;
            let hi = &st.neg.p1.hi;
            q[0] += lo.slack * lo.z + hi.slack * hi.z;
            q[1] += lo.z * lo.ds + hi.z * hi.ds;
            q[2] += lo.slack * lo.dz + hi.slack * hi.dz;
            q[3] += lo.ds * lo.dz + hi.ds * hi.dz;
            cnt += 2;
        } else {
            st.neg.ds1 = 0.0;
        }
        {
            let da = t_neg[2] * st.neg.p2.inv_denom;
            let ds2 = self.r_m2_0 + self.h_m2 * da + self.h_m2 * dlam;
            st.neg.ds2 = ds2;
            st.neg.p2.direction(-ds2, t_neg[2], frac, step);
            let p2 = &st.neg.p2;
            q[0] += p2.slack * p2.z;
            q[1] += p2.z * p2.ds;
            q[2] += p2.slack * p2.dz;
            q[3] += p2.ds * p2.dz;
            cnt += 1;
        }
        (q, cnt)
    }
}

#[inline(always)]
fn linearize_bus_pq_side(
    side: &mut BusPqSideState,
    sign: f64,
    lam: f64,
    spec: BusPqChannelSpec,
    reg: f64,
    push: f64,
    target_init: f64,
    target_rhs: f64,
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let mut err = 0.0f64;
    let mut stat = 0.0f64;
    let s_lam = sign * lam;
    if push > 0.0 {
        if spec.w1 > 0.0 {
            let p1_cap = push.min(0.25 * spec.w1).max(1e-12);
            let p1_lo = (target_init / spec.c1.max(1.0)).min(p1_cap).max(1e-5_f64.min(p1_cap));
            let p1_hi = p1_cap;
            side.p1.lo.slack = side.s1.max(p1_lo);
            side.p1.hi.slack = (spec.w1 - side.s1).max(p1_hi);
            side.p1.hi.z = (target_init / side.p1.hi.slack).max(1e-12);
            side.p1.lo.z = (spec.c1 + s_lam + side.p1.hi.z).max(target_init / side.p1.lo.slack);
            side.m1 = side.p1.hi.z - side.p1.lo.z;
        } else {
            side.s1 = 0.0;
            side.m1 = 0.0;
            side.p1 = Pair::default();
        }
        let p2_cap = push.min(0.1).max(1e-12);
        let p2_lo = (target_init / spec.c2.max(1.0)).min(p2_cap).max(1e-5_f64.min(p2_cap));
        side.p2.slack = side.s2.max(p2_lo);
        side.p2.z = (spec.c2 + s_lam).max(target_init / side.p2.slack);
        side.m2 = side.p2.z;
    }
    let (h1, r1_0, r1_rhs) = if spec.w1 > 0.0 {
        let st1 = (spec.c1 + s_lam + side.m1).abs();
        err = max_nan(err, max_nan(normal(side.s1, 0.0, spec.w1, side.m1), st1));
        stat = max_nan(stat, st1);
        let b1_0 = side.p1.linearize_soft(side.s1, 0.0, spec.w1, side.m1, target_init, 0.0);
        let h1 = (b1_0.slope + reg).recip();
        let r1_0 = -(spec.c1 + s_lam + b1_0.base) * h1;
        let r1_rhs = r1_0 - h1 * target_rhs * (side.p1.hi.inv_denom - side.p1.lo.inv_denom);
        (h1, r1_0, r1_rhs)
    } else {
        (0.0, 0.0, 0.0)
    };
    let st2 = (spec.c2 + s_lam - side.m2).abs();
    err = max_nan(err, max_nan(normal(side.s2, 0.0, f64::INFINITY, -side.m2), st2));
    stat = max_nan(stat, st2);
    let prox2 = 1e-15 / side.m2.abs().clamp(1.0, 1e10);
    let a2_0 = side.p2.linearize(side.s2, side.m2, 0.0, target_init, 0.0, prox2, 0.0);
    let h2 = (a2_0.slope + reg).recip();
    let r2_0 = -(spec.c2 + s_lam - a2_0.base) * h2;
    let r2_rhs = r2_0 + h2 * target_rhs * side.p2.inv_denom;
    (h1, h2, r1_0, r2_0, r1_rhs + r2_rhs, err, stat)
}

#[inline(always)]
fn linearize_bus_pq_channel(
    lam: f64,
    spec: BusPqChannelSpec,
    st: &mut BusPqChannelState,
    reg: f64,
    push: f64,
    target_init: f64,
    target_rhs: f64,
) -> (f64, f64, f64, BusPqChannelStep, f64, f64) {
    if !spec.enabled {
        return (0.0, 0.0, 0.0, BusPqChannelStep::default(), 0.0, 0.0);
    }
    let (h_p1, h_p2, r_p1_0, r_p2_0, r_p_rhs, err_p, stat_p) =
        linearize_bus_pq_side(&mut st.pos, 1.0, lam, spec, reg, push, target_init, target_rhs);
    let (h_m1, h_m2, r_m1_0, r_m2_0, r_m_rhs, err_m, stat_m) =
        linearize_bus_pq_side(&mut st.neg, -1.0, lam, spec, reg, push, target_init, target_rhs);
    let h_sum = h_p1 + h_p2 + h_m1 + h_m2;
    let s_net = (st.pos.s1 + st.pos.s2) - (st.neg.s1 + st.neg.s2);
    let r_net_rhs = r_p_rhs - r_m_rhs;
    (
        h_sum,
        s_net,
        r_net_rhs,
        BusPqChannelStep { h_p1, h_p2, h_m1, h_m2, r_p1_0, r_p2_0, r_m1_0, r_m2_0 },
        max_nan(err_p, err_m),
        max_nan(stat_p, stat_m),
    )
}

// ============================================================================
// Native HVDC Links (Edge-Coupled 4x4 Local Schur Elimination, Zero Extra Nodes)
// ============================================================================
#[derive(Copy, Clone, Default)]
struct HvdcInternalSpec {
    a: usize,
    b: usize,
    p_min: f64,
    p_max: f64,
    q_fr_min: f64,
    q_fr_max: f64,
    q_to_min: f64,
    q_to_max: f64,
    loss0_fr: f64,
    loss0_to: f64,
    alpha_fr: f64,
    alpha_to: f64,
    s_fr_sq: f64,
    s_to_sq: f64,
    c1: f64,
    c2: f64,
    bidir_lin_loss: bool,
    has_mva: bool,
}

#[derive(Copy, Clone, Default)]
struct HvdcState {
    p_pos: f64,
    p_neg: f64,
    m_ppos: f64,
    m_pneg: f64,
    mu_sfr: f64,
    mu_sto: f64,
    p_fr_last: f64,
    p_to_last: f64,
    dx_last: V,
    pair_p: Pair,
    pair_p_neg: Pair,
    pair_qfr: Pair,
    pair_qto: Pair,
    conv_fr: Interior,
    conv_to: Interior,
}

impl HvdcState {
    #[inline(always)]
    fn mehrotra_tau(&self, spec: &HvdcInternalSpec, tau_base: f64, w_me: f64, tau_cap: f64) -> ([[f64; 2]; 4], [f64; 2]) {
        let pt = |p: &Pair| -> [f64; 2] {
            if p.hi.slack > 0.0 {
                [
                    (tau_base - w_me * p.lo.ds * p.lo.dz).clamp(0.0, tau_cap),
                    (tau_base - w_me * p.hi.ds * p.hi.dz).clamp(0.0, tau_cap),
                ]
            } else {
                [0.0, 0.0]
            }
        };
        let tb = [
            pt(&self.pair_p),
            if spec.bidir_lin_loss { pt(&self.pair_p_neg) } else { [0.0, 0.0] },
            pt(&self.pair_qfr),
            pt(&self.pair_qto),
        ];
        let tc = [
            if spec.s_fr_sq.is_finite() { (tau_base - w_me * self.conv_fr.ds * self.conv_fr.dz).clamp(0.0, tau_cap) } else { 0.0 },
            if spec.s_to_sq.is_finite() { (tau_base - w_me * self.conv_to.ds * self.conv_to.dz).clamp(0.0, tau_cap) } else { 0.0 },
        ];
        (tb, tc)
    }

    #[inline(always)]
    fn mcc_dt(&self, spec: &HvdcInternalSpec, ap_try: f64, ad_try: f64, lo_box: f64, dtau_lim: f64) -> ([[f64; 2]; 4], [f64; 2], bool) {
        let pm = |p: &Pair| -> [f64; 2] {
            if p.hi.slack > 0.0 {
                [
                    mcc_dt(p.lo.slack + ap_try * p.lo.ds, p.lo.z + ad_try * p.lo.dz, lo_box, dtau_lim),
                    mcc_dt(p.hi.slack + ap_try * p.hi.ds, p.hi.z + ad_try * p.hi.dz, lo_box, dtau_lim),
                ]
            } else {
                [0.0, 0.0]
            }
        };
        let dtb = [
            pm(&self.pair_p),
            if spec.bidir_lin_loss { pm(&self.pair_p_neg) } else { [0.0, 0.0] },
            pm(&self.pair_qfr),
            pm(&self.pair_qto),
        ];
        let dtc = [
            if spec.s_fr_sq.is_finite() { mcc_dt(self.conv_fr.slack + ap_try * self.conv_fr.ds, self.conv_fr.z + ad_try * self.conv_fr.dz, lo_box, dtau_lim) } else { 0.0 },
            if spec.s_to_sq.is_finite() { mcc_dt(self.conv_to.slack + ap_try * self.conv_to.ds, self.conv_to.z + ad_try * self.conv_to.dz, lo_box, dtau_lim) } else { 0.0 },
        ];
        let mut nz = dtc[0] != 0.0 || dtc[1] != 0.0;
        for row in &dtb {
            if row[0] != 0.0 || row[1] != 0.0 { nz = true; }
        }
        (dtb, dtc, nz)
    }
}

#[derive(Copy, Clone, Default)]
struct HvdcStep {
    j_fr: [f64; 2],
    j_to: [f64; 2],
    w: M,
    r0: V,
    grad_cfr: V,
    grad_cto: V,
    b_p: Bound,
    b_p_neg: Bound,
    b_qfr: Bound,
    b_qto: Bound,
}

#[derive(Copy, Clone, Default)]
struct HvdcBusOut {
    p_fr: f64,
    p_to: f64,
    q_fr: f64,
    q_to: f64,
    diag_a: [f64; 3], // [22, 23, 33]
    diag_b: [f64; 3], // [22, 23, 33]
    rhs_a: [f64; 2],  // [2, 3]
    rhs_b: [f64; 2],  // [2, 3]
    err: f64,
    stat: f64,
}

impl HvdcStep {
    /// Compute `[dr_a_p, dr_a_q, dr_b_p, dr_b_q]` added to `rhs_cor[a][2..4]` and `rhs_cor[b][2..4]`.
    #[inline(always)]
    fn delta_rhs(&self, spec: &HvdcInternalSpec, st: &HvdcState, dt_box: [[f64; 2]; 4], dt_conv: [f64; 2]) -> [f64; 4] {
        let mut dg = [0.0f64; 4];
        if st.pair_p.hi.slack > 0.0 {
            dg[0] += dt_box[0][1] * st.pair_p.hi.inv_denom - dt_box[0][0] * st.pair_p.lo.inv_denom;
        }
        if spec.bidir_lin_loss && st.pair_p_neg.hi.slack > 0.0 {
            dg[1] += dt_box[1][1] * st.pair_p_neg.hi.inv_denom - dt_box[1][0] * st.pair_p_neg.lo.inv_denom;
        }
        if st.pair_qfr.hi.slack > 0.0 {
            dg[2] += dt_box[2][1] * st.pair_qfr.hi.inv_denom - dt_box[2][0] * st.pair_qfr.lo.inv_denom;
        }
        if st.pair_qto.hi.slack > 0.0 {
            dg[3] += dt_box[3][1] * st.pair_qto.hi.inv_denom - dt_box[3][0] * st.pair_qto.lo.inv_denom;
        }
        if spec.s_fr_sq.is_finite() {
            let dm = dt_conv[0] * st.conv_fr.inv_denom;
            for k in 0..4 { dg[k] += dm * self.grad_cfr[k]; }
        }
        if spec.s_to_sq.is_finite() {
            let dm = dt_conv[1] * st.conv_to.inv_denom;
            for k in 0..4 { dg[k] += dm * self.grad_cto[k]; }
        }
        let wdg = mul_mv(&self.w, dg);
        let dr = [-wdg[0], -wdg[1], -wdg[2], -wdg[3]];
        [
            self.j_fr[0] * dr[0] + self.j_fr[1] * dr[1],
            dr[2],
            self.j_to[0] * dr[0] + self.j_to[1] * dr[1],
            dr[3],
        ]
    }

    #[inline(always)]
    fn eval_dir(
        &self,
        spec: &HvdcInternalSpec,
        dl_ab: [f64; 4], // [dlp_a, dlq_a, dlp_b, dlq_b]
        st: &mut HvdcState,
        t_box: [[f64; 2]; 4],
        t_conv: [f64; 2],
        frac: f64,
        step: &mut [f64; 2],
    ) -> ([f64; 4], usize) {
        let mut dg = [0.0f64; 4];
        if st.pair_p.hi.slack > 0.0 {
            dg[0] += t_box[0][1] * st.pair_p.hi.inv_denom - t_box[0][0] * st.pair_p.lo.inv_denom;
        }
        if spec.bidir_lin_loss && st.pair_p_neg.hi.slack > 0.0 {
            dg[1] += t_box[1][1] * st.pair_p_neg.hi.inv_denom - t_box[1][0] * st.pair_p_neg.lo.inv_denom;
        }
        if st.pair_qfr.hi.slack > 0.0 {
            dg[2] += t_box[2][1] * st.pair_qfr.hi.inv_denom - t_box[2][0] * st.pair_qfr.lo.inv_denom;
        }
        if st.pair_qto.hi.slack > 0.0 {
            dg[3] += t_box[3][1] * st.pair_qto.hi.inv_denom - t_box[3][0] * st.pair_qto.lo.inv_denom;
        }
        if spec.s_fr_sq.is_finite() {
            let dm = t_conv[0] * st.conv_fr.inv_denom;
            for k in 0..4 { dg[k] += dm * self.grad_cfr[k]; }
        }
        if spec.s_to_sq.is_finite() {
            let dm = t_conv[1] * st.conv_to.inv_denom;
            for k in 0..4 { dg[k] += dm * self.grad_cto[k]; }
        }
        let rhs = [
            self.j_fr[0] * dl_ab[0] + self.j_to[0] * dl_ab[2] - dg[0],
            self.j_fr[1] * dl_ab[0] + self.j_to[1] * dl_ab[2] - dg[1],
            dl_ab[1] - dg[2],
            dl_ab[3] - dg[3],
        ];
        let w_rhs = mul_mv(&self.w, rhs);
        let dx_d = [
            self.r0[0] + w_rhs[0],
            if spec.bidir_lin_loss { self.r0[1] + w_rhs[1] } else { 0.0 },
            self.r0[2] + w_rhs[2],
            self.r0[3] + w_rhs[3],
        ];
        st.dx_last = dx_d;

        let mut q = [0.0f64; 4];
        let mut cnt = 0usize;
        if st.pair_p.hi.slack > 0.0 {
            st.pair_p.lo.direction(-dx_d[0], t_box[0][0], frac, step);
            st.pair_p.hi.direction(dx_d[0], t_box[0][1], frac, step);
            let lo = &st.pair_p.lo; let hi = &st.pair_p.hi;
            q[0] += lo.slack * lo.z + hi.slack * hi.z;
            q[1] += lo.z * lo.ds + hi.z * hi.ds;
            q[2] += lo.slack * lo.dz + hi.slack * hi.dz;
            q[3] += lo.ds * lo.dz + hi.ds * hi.dz;
            cnt += 2;
        }
        if spec.bidir_lin_loss && st.pair_p_neg.hi.slack > 0.0 {
            st.pair_p_neg.lo.direction(-dx_d[1], t_box[1][0], frac, step);
            st.pair_p_neg.hi.direction(dx_d[1], t_box[1][1], frac, step);
            let lo = &st.pair_p_neg.lo; let hi = &st.pair_p_neg.hi;
            q[0] += lo.slack * lo.z + hi.slack * hi.z;
            q[1] += lo.z * lo.ds + hi.z * hi.ds;
            q[2] += lo.slack * lo.dz + hi.slack * hi.dz;
            q[3] += lo.ds * lo.dz + hi.ds * hi.dz;
            cnt += 2;
        }
        if st.pair_qfr.hi.slack > 0.0 {
            st.pair_qfr.lo.direction(-dx_d[2], t_box[2][0], frac, step);
            st.pair_qfr.hi.direction(dx_d[2], t_box[2][1], frac, step);
            let lo = &st.pair_qfr.lo; let hi = &st.pair_qfr.hi;
            q[0] += lo.slack * lo.z + hi.slack * hi.z;
            q[1] += lo.z * lo.ds + hi.z * hi.ds;
            q[2] += lo.slack * lo.dz + hi.slack * hi.dz;
            q[3] += lo.ds * lo.dz + hi.ds * hi.dz;
            cnt += 2;
        }
        if st.pair_qto.hi.slack > 0.0 {
            st.pair_qto.lo.direction(-dx_d[3], t_box[3][0], frac, step);
            st.pair_qto.hi.direction(dx_d[3], t_box[3][1], frac, step);
            let lo = &st.pair_qto.lo; let hi = &st.pair_qto.hi;
            q[0] += lo.slack * lo.z + hi.slack * hi.z;
            q[1] += lo.z * lo.ds + hi.z * hi.ds;
            q[2] += lo.slack * lo.dz + hi.slack * hi.dz;
            q[3] += lo.ds * lo.dz + hi.ds * hi.dz;
            cnt += 2;
        }
        if spec.s_fr_sq.is_finite() {
            let jdx = dot4(self.grad_cfr, dx_d);
            st.conv_fr.direction(jdx, t_conv[0], frac, step);
            let c = &st.conv_fr;
            q[0] += c.slack * c.z;
            q[1] += c.z * c.ds;
            q[2] += c.slack * c.dz;
            q[3] += c.ds * c.dz;
            cnt += 1;
        }
        if spec.s_to_sq.is_finite() {
            let jdx = dot4(self.grad_cto, dx_d);
            st.conv_to.direction(jdx, t_conv[1], frac, step);
            let c = &st.conv_to;
            q[0] += c.slack * c.z;
            q[1] += c.z * c.ds;
            q[2] += c.slack * c.dz;
            q[3] += c.ds * c.dz;
            cnt += 1;
        }
        (q, cnt)
    }

    #[inline(always)]
    fn advance(&self, spec: &HvdcInternalSpec, st: &mut HvdcState, io: &mut [f64; 6], step: [f64; 2]) -> (f64, usize) {
        let mut prod = 0.0;
        let mut cnt = 0usize;
        let dx_d = st.dx_last;
        if spec.bidir_lin_loss {
            st.p_pos += step[0] * dx_d[0];
            st.p_neg += step[0] * dx_d[1];
            if st.pair_p.hi.slack > 0.0 {
                st.m_ppos = st.pair_p.hi.advance(step) - st.pair_p.lo.advance(step);
                prod += st.pair_p.lo.z * st.pair_p.lo.slack + st.pair_p.hi.z * st.pair_p.hi.slack;
                cnt += 2;
            } else {
                st.m_ppos += step[1] * (self.b_p.at(dx_d[0]) - st.m_ppos);
            }
            if st.pair_p_neg.hi.slack > 0.0 {
                st.m_pneg = st.pair_p_neg.hi.advance(step) - st.pair_p_neg.lo.advance(step);
                prod += st.pair_p_neg.lo.z * st.pair_p_neg.lo.slack + st.pair_p_neg.hi.z * st.pair_p_neg.hi.slack;
                cnt += 2;
            } else {
                st.m_pneg += step[1] * (self.b_p_neg.at(dx_d[1]) - st.m_pneg);
            }
            io[0] = st.p_pos - st.p_neg;
            io[3] = st.m_ppos - st.m_pneg;
        } else {
            io[0] += step[0] * dx_d[0];
            if st.pair_p.hi.slack > 0.0 {
                io[3] = st.pair_p.hi.advance(step) - st.pair_p.lo.advance(step);
                prod += st.pair_p.lo.z * st.pair_p.lo.slack + st.pair_p.hi.z * st.pair_p.hi.slack;
                cnt += 2;
            } else {
                io[3] += step[1] * (self.b_p.at(dx_d[0]) - io[3]);
            }
        }
        io[1] += step[0] * dx_d[2];
        if st.pair_qfr.hi.slack > 0.0 {
            io[4] = st.pair_qfr.hi.advance(step) - st.pair_qfr.lo.advance(step);
            prod += st.pair_qfr.lo.z * st.pair_qfr.lo.slack + st.pair_qfr.hi.z * st.pair_qfr.hi.slack;
            cnt += 2;
        } else {
            io[4] += step[1] * (self.b_qfr.at(dx_d[2]) - io[4]);
        }
        io[2] += step[0] * dx_d[3];
        if st.pair_qto.hi.slack > 0.0 {
            io[5] = st.pair_qto.hi.advance(step) - st.pair_qto.lo.advance(step);
            prod += st.pair_qto.lo.z * st.pair_qto.lo.slack + st.pair_qto.hi.z * st.pair_qto.hi.slack;
            cnt += 2;
        } else {
            io[5] += step[1] * (self.b_qto.at(dx_d[3]) - io[5]);
        }
        if spec.s_fr_sq.is_finite() {
            st.mu_sfr = st.conv_fr.advance(step);
            prod += st.conv_fr.z * st.conv_fr.slack;
            cnt += 1;
        }
        if spec.s_to_sq.is_finite() {
            st.mu_sto = st.conv_to.advance(step);
            prod += st.conv_to.z * st.conv_to.slack;
            cnt += 1;
        }
        (prod, cnt)
    }
}

#[inline(always)]
fn compute_hvdc(
    flip: bool,
    spec: &HvdcInternalSpec,
    lp_a: f64,
    lq_a: f64,
    lp_b: f64,
    lq_b: f64,
    io: [f64; 6],
    st: &mut HvdcState,
    reg: f64,
    push: f64,
    target_init: f64,
    target_rhs: f64,
    cross: &mut M,
) -> (HvdcBusOut, HvdcStep) {
    let mut err = 0.0f64;
    let bidir = spec.bidir_lin_loss;
    let (x0, x1, m0, m1, lo0, hi0, lo1, hi1, j_fr, j_to, p_fr, p_to) = if bidir {
        let p_pos = st.p_pos;
        let p_neg = st.p_neg;
        let eta = spec.alpha_to;
        let pf = spec.loss0_fr + p_pos - eta * p_neg;
        let pt = spec.loss0_to - eta * p_pos + p_neg;
        (
            p_pos, p_neg, st.m_ppos, st.m_pneg,
            0.0, spec.p_max, 0.0, -spec.p_min,
            [1.0, -eta], [-eta, 1.0], pf, pt,
        )
    } else {
        let pf = spec.loss0_fr + spec.alpha_fr * io[0];
        let pt = spec.loss0_to - spec.alpha_to * io[0];
        (
            io[0], 0.0, io[3], 0.0,
            spec.p_min, spec.p_max, 0.0, 0.0,
            [spec.alpha_fr, 0.0], [-spec.alpha_to, 0.0], pf, pt,
        )
    };
    let q_fr = io[1];
    let q_to = io[2];
    st.p_fr_last = p_fr;
    st.p_to_last = p_to;

    let b_p = st.pair_p.linearize(x0, lo0, hi0, m0, push, target_init, 0.0);
    let b_p_neg = if bidir {
        st.pair_p_neg.linearize(x1, lo1, hi1, m1, push, target_init, 0.0)
    } else {
        st.pair_p_neg = Pair::default();
        Bound::default()
    };
    let b_qfr = st.pair_qfr.linearize(q_fr, spec.q_fr_min, spec.q_fr_max, io[4], push, target_init, 0.0);
    let b_qto = st.pair_qto.linearize(q_to, spec.q_to_min, spec.q_to_max, io[5], push, target_init, 0.0);

    err = max_nan(err, normal(x0, lo0, hi0, m0));
    if bidir {
        err = max_nan(err, normal(x1, lo1, hi1, m1));
    }
    err = max_nan(err, normal(q_fr, spec.q_fr_min, spec.q_fr_max, io[4]));
    err = max_nan(err, normal(q_to, spec.q_to_min, spec.q_to_max, io[5]));

    let mut grad_cfr = [0.0f64; 4];
    let mut b_cfr = Bound::default();
    let s_fr_on = spec.s_fr_sq.is_finite();
    if s_fr_on {
        let c_fr = p_fr * p_fr + q_fr * q_fr;
        err = max_nan(err, normal(c_fr, f64::NEG_INFINITY, spec.s_fr_sq, st.mu_sfr));
        if c_fr > spec.s_fr_sq {
            err = max_nan(err, c_fr.sqrt() - spec.s_fr_sq.sqrt());
        }
        grad_cfr = [2.0 * p_fr * j_fr[0], 2.0 * p_fr * j_fr[1], 2.0 * q_fr, 0.0];
        let prox_fr = 1e-6 / st.mu_sfr.abs().clamp(1.0, 1e5);
        b_cfr = st.conv_fr.linearize(spec.s_fr_sq - c_fr, st.mu_sfr, push, target_init, 0.0, prox_fr, 0.0);
    }
    let mut grad_cto = [0.0f64; 4];
    let mut b_cto = Bound::default();
    let s_to_on = spec.s_to_sq.is_finite();
    if s_to_on {
        let c_to = p_to * p_to + q_to * q_to;
        err = max_nan(err, normal(c_to, f64::NEG_INFINITY, spec.s_to_sq, st.mu_sto));
        if c_to > spec.s_to_sq {
            err = max_nan(err, c_to.sqrt() - spec.s_to_sq.sqrt());
        }
        grad_cto = [2.0 * p_to * j_to[0], 2.0 * p_to * j_to[1], 0.0, 2.0 * q_to];
        let prox_to = 1e-6 / st.mu_sto.abs().clamp(1.0, 1e5);
        b_cto = st.conv_to.linearize(spec.s_to_sq - c_to, st.mu_sto, push, target_init, 0.0, prox_to, 0.0);
    }

    let gp0_raw = 2.0 * spec.c2 * x0 + spec.c1 - j_fr[0] * lp_a - j_to[0] * lp_b;
    let gp1_raw = if bidir {
        2.0 * spec.c2 * x1 - spec.c1 - j_fr[1] * lp_a - j_to[1] * lp_b
    } else {
        0.0
    };
    let gqf_raw = -lq_a;
    let gqt_raw = -lq_b;

    let st0 = (gp0_raw + st.mu_sfr * grad_cfr[0] + st.mu_sto * grad_cto[0] + m0).abs();
    let st1 = if bidir {
        (gp1_raw + st.mu_sfr * grad_cfr[1] + st.mu_sto * grad_cto[1] + m1).abs()
    } else {
        0.0
    };
    let st2 = (gqf_raw + st.mu_sfr * grad_cfr[2] + io[4]).abs();
    let st3 = (gqt_raw + st.mu_sto * grad_cto[3] + io[5]).abs();
    let stat = max_nan(max_nan(st0, st1), max_nan(st2, st3));
    err = max_nan(err, stat);

    let g0 = [
        gp0_raw + b_p.base + b_cfr.base * grad_cfr[0] + b_cto.base * grad_cto[0],
        if bidir {
            gp1_raw + b_p_neg.base + b_cfr.base * grad_cfr[1] + b_cto.base * grad_cto[1]
        } else {
            0.0
        },
        gqf_raw + b_qfr.base + b_cfr.base * grad_cfr[2],
        gqt_raw + b_qto.base + b_cto.base * grad_cto[3],
    ];

    let mut w = ZERO;
    if !spec.has_mva {
        w[0][0] = (2.0 * spec.c2 + reg + b_p.slope).recip();
        if bidir {
            w[1][1] = (2.0 * spec.c2 + reg + b_p_neg.slope).recip();
        }
        w[2][2] = (reg + b_qfr.slope).recip();
        w[3][3] = (reg + b_qto.slope).recip();
    } else if !bidir {
        let mut h00 = 2.0 * spec.c2 + reg + b_p.slope;
        let mut h22 = reg + b_qfr.slope;
        let mut h33 = reg + b_qto.slope;
        let mut h02 = 0.0;
        let mut h03 = 0.0;
        if s_fr_on {
            let z2 = 2.0 * st.conv_fr.z.max(0.0);
            h00 += z2 * j_fr[0] * j_fr[0] + b_cfr.slope * grad_cfr[0] * grad_cfr[0];
            h22 += z2 + b_cfr.slope * grad_cfr[2] * grad_cfr[2];
            h02 += b_cfr.slope * grad_cfr[0] * grad_cfr[2];
        }
        if s_to_on {
            let z2 = 2.0 * st.conv_to.z.max(0.0);
            h00 += z2 * j_to[0] * j_to[0] + b_cto.slope * grad_cto[0] * grad_cto[0];
            h33 += z2 + b_cto.slope * grad_cto[3] * grad_cto[3];
            h03 += b_cto.slope * grad_cto[0] * grad_cto[3];
        }
        let inv22 = h22.recip();
        let inv33 = h33.recip();
        let t2 = -h02 * inv22;
        let t3 = -h03 * inv33;
        let s0 = (h00 + h02 * t2 + h03 * t3).max(1e-18);
        let i0 = s0.recip();
        w[0][0] = i0;
        w[0][2] = i0 * t2; w[2][0] = w[0][2];
        w[0][3] = i0 * t3; w[3][0] = w[0][3];
        w[2][2] = inv22 + i0 * t2 * t2;
        w[2][3] = i0 * t2 * t3; w[3][2] = w[2][3];
        w[3][3] = inv33 + i0 * t3 * t3;
    } else {
        let mut h = ZERO;
        h[0][0] = 2.0 * spec.c2 + reg + b_p.slope;
        h[1][1] = 2.0 * spec.c2 + reg + b_p_neg.slope;
        h[2][2] = reg + b_qfr.slope;
        h[3][3] = reg + b_qto.slope;
        if s_fr_on {
            let z2 = 2.0 * st.conv_fr.z.max(0.0);
            h[0][0] += z2 * j_fr[0] * j_fr[0];
            h[0][1] += z2 * j_fr[0] * j_fr[1];
            h[1][0] += z2 * j_fr[1] * j_fr[0];
            h[1][1] += z2 * j_fr[1] * j_fr[1];
            h[2][2] += z2;
            for r in 0..4 {
                for c in 0..4 {
                    h[r][c] += b_cfr.slope * grad_cfr[r] * grad_cfr[c];
                }
            }
        }
        if s_to_on {
            let z2 = 2.0 * st.conv_to.z.max(0.0);
            h[0][0] += z2 * j_to[0] * j_to[0];
            h[0][1] += z2 * j_to[0] * j_to[1];
            h[1][0] += z2 * j_to[1] * j_to[0];
            h[1][1] += z2 * j_to[1] * j_to[1];
            h[3][3] += z2;
            for r in 0..4 {
                for c in 0..4 {
                    h[r][c] += b_cto.slope * grad_cto[r] * grad_cto[c];
                }
            }
        }
        w = inverse_4x4(h).unwrap_or_else(|| {
            let mut d = ZERO;
            d[0][0] = h[0][0].recip();
            d[1][1] = h[1][1].recip();
            d[2][2] = h[2][2].recip();
            d[3][3] = h[3][3].recip();
            d
        });
    }

    let wg0 = mul_mv(&w, g0);
    let r0 = [-wg0[0], -wg0[1], -wg0[2], -wg0[3]];
    let r_rhs = if target_rhs != 0.0 {
        let mut dg = [0.0f64; 4];
        if st.pair_p.hi.slack > 0.0 {
            dg[0] += target_rhs * (st.pair_p.hi.inv_denom - st.pair_p.lo.inv_denom);
        }
        if bidir && st.pair_p_neg.hi.slack > 0.0 {
            dg[1] += target_rhs * (st.pair_p_neg.hi.inv_denom - st.pair_p_neg.lo.inv_denom);
        }
        if st.pair_qfr.hi.slack > 0.0 {
            dg[2] += target_rhs * (st.pair_qfr.hi.inv_denom - st.pair_qfr.lo.inv_denom);
        }
        if st.pair_qto.hi.slack > 0.0 {
            dg[3] += target_rhs * (st.pair_qto.hi.inv_denom - st.pair_qto.lo.inv_denom);
        }
        if s_fr_on {
            let dm = target_rhs * st.conv_fr.inv_denom;
            for k in 0..4 { dg[k] += dm * grad_cfr[k]; }
        }
        if s_to_on {
            let dm = target_rhs * st.conv_to.inv_denom;
            for k in 0..4 { dg[k] += dm * grad_cto[k]; }
        }
        let wdg = mul_mv(&w, dg);
        [r0[0] - wdg[0], r0[1] - wdg[1], r0[2] - wdg[2], r0[3] - wdg[3]]
    } else {
        r0
    };

    // Schur complement S_d = -J_d * W * J_d^T
    let u_fr = [
        w[0][0] * j_fr[0] + w[0][1] * j_fr[1],
        w[1][0] * j_fr[0] + w[1][1] * j_fr[1],
        w[2][0] * j_fr[0] + w[2][1] * j_fr[1],
        w[3][0] * j_fr[0] + w[3][1] * j_fr[1],
    ];
    let u_to = [
        w[0][0] * j_to[0] + w[0][1] * j_to[1],
        w[1][0] * j_to[0] + w[1][1] * j_to[1],
        w[2][0] * j_to[0] + w[2][1] * j_to[1],
        w[3][0] * j_to[0] + w[3][1] * j_to[1],
    ];
    let diag_a = [-(j_fr[0] * u_fr[0] + j_fr[1] * u_fr[1]), -u_fr[2], -w[2][2]];
    let diag_b = [-(j_to[0] * u_to[0] + j_to[1] * u_to[1]), -u_to[3], -w[3][3]];
    let off_22 = -(j_to[0] * u_fr[0] + j_to[1] * u_fr[1]);
    if !flip {
        cross[2][2] += off_22;
        cross[2][3] -= u_to[2];
        cross[3][2] -= u_fr[3];
        cross[3][3] -= w[3][2];
    } else {
        cross[2][2] += off_22;
        cross[2][3] -= u_fr[3];
        cross[3][2] -= u_to[2];
        cross[3][3] -= w[3][2];
    }
    let rhs_a = [j_fr[0] * r_rhs[0] + j_fr[1] * r_rhs[1], r_rhs[2]];
    let rhs_b = [j_to[0] * r_rhs[0] + j_to[1] * r_rhs[1], r_rhs[3]];

    (
        HvdcBusOut { p_fr, p_to, q_fr, q_to, diag_a, diag_b, rhs_a, rhs_b, err, stat },
        HvdcStep { j_fr, j_to, w, r0, grad_cfr, grad_cto, b_p, b_p_neg, b_qfr, b_qto },
    )
}

#[derive(Default, Copy, Clone)]
struct ThermalStep {
    jac: [V; 2],
    denom: [f64; 2],
    c: [f64; 2],
    p: [f64; 3],
    inv_rho: f64,
}

#[derive(Default, Copy, Clone)]
struct ThermalSoftStep {
    active: bool,
    gamma: f64,
    kappa: f64,
    h1_inv: f64,
    h2_inv: f64,
    g1_0: f64,
    g2_0: f64,
    a00: f64,
    a11: f64,
    a01_0: f64,
    a01_1: f64,
    gu0: f64,
    gu1: f64,
    det_i: f64,
    age0: f64,
    age1: f64,
}

impl ThermalSoftStep {
    #[inline(always)]
    fn delta_mu_soft(&self, soft: &ThermalSoftState, w1: f64, dt_line: [f64; 2], dt_soft: [f64; 3]) -> (f64, f64) {
        let dg1 = if w1 > 0.0 {
            -(dt_soft[1] * soft.p1.hi.inv_denom - dt_soft[0] * soft.p1.lo.inv_denom)
        } else {
            0.0
        };
        let du_sig = self.h1_inv * dg1 + self.h2_inv * (dt_soft[2] * soft.p2.inv_denom);
        let t0 = dt_line[0];
        let t1 = dt_line[1];
        (
            self.a00 * t0 + self.a01_0 * t1 - self.gu0 * du_sig,
            self.a01_1 * t0 + self.a11 * t1 - self.gu1 * du_sig,
        )
    }

    #[inline(always)]
    fn eval_soft_dir(
        &self,
        ts: &ThermalStep,
        dx_ab: V,
        pair: &mut [Interior; 2],
        soft: &mut ThermalSoftState,
        w1: f64,
        t_line: [f64; 2],
        t_soft: [f64; 3],
        frac: f64,
        step: &mut [f64; 2],
    ) -> ([f64; 4], usize) {
        let jdx0 = dot4(ts.jac[0], dx_ab);
        let jdx1 = dot4(ts.jac[1], dx_ab);
        let b0 = t_line[0] - pair[0].z * (pair[0].margin - jdx0);
        let b1 = t_line[1] - pair[1].z * (pair[1].margin - jdx1);
        let g1 = if w1 > 0.0 {
            self.g1_0 - (t_soft[1] * soft.p1.hi.inv_denom - t_soft[0] * soft.p1.lo.inv_denom)
        } else {
            0.0
        };
        let g2 = self.g2_0 + t_soft[2] * soft.p2.inv_denom;
        let u_sig = self.h1_inv * g1 + self.h2_inv * g2;

        let dz0 = self.a00 * b0 + self.a01_0 * b1 - self.gu0 * u_sig;
        let dz1 = self.a01_1 * b0 + self.a11 * b1 - self.gu1 * u_sig;
        let dsig = self.det_i * u_sig + self.age0 * b0 + self.age1 * b1;

        let ds0 = pair[0].margin - jdx0 + self.gamma * dsig - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
        let ds1 = pair[1].margin - jdx1 + self.gamma * dsig - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
        pair[0].ds = ds0;
        pair[1].ds = ds1;
        pair[0].dz = dz0;
        pair[1].dz = dz1;
        if ds0 < 0.0 { step[0] = step[0].min(-frac * pair[0].slack / ds0); }
        if dz0 < 0.0 { step[1] = step[1].min(-frac * pair[0].z / dz0); }
        if ds1 < 0.0 { step[0] = step[0].min(-frac * pair[1].slack / ds1); }
        if dz1 < 0.0 { step[1] = step[1].min(-frac * pair[1].z / dz1); }

        let mut q = [
            pair[0].slack * pair[0].z + pair[1].slack * pair[1].z,
            pair[0].z * ds0 + pair[1].z * ds1,
            pair[0].slack * dz0 + pair[1].slack * dz1,
            ds0 * dz0 + ds1 * dz1,
        ];
        let mut cnt = 2usize;

        let couple = self.kappa * dsig + self.gamma * (dz0 + dz1);
        if w1 > 0.0 {
            let ds1_s = self.h1_inv * (g1 + couple);
            soft.ds1 = ds1_s;
            soft.p1.lo.direction(-ds1_s, t_soft[0], frac, step);
            soft.p1.hi.direction(ds1_s, t_soft[1], frac, step);
            let lo = &soft.p1.lo;
            let hi = &soft.p1.hi;
            q[0] += lo.slack * lo.z + hi.slack * hi.z;
            q[1] += lo.z * lo.ds + hi.z * hi.ds;
            q[2] += lo.slack * lo.dz + hi.slack * hi.dz;
            q[3] += lo.ds * lo.dz + hi.ds * hi.dz;
            cnt += 2;
        } else {
            soft.ds1 = 0.0;
        }
        let ds2_s = self.h2_inv * (g2 + couple);
        soft.ds2 = ds2_s;
        soft.p2.direction(-ds2_s, t_soft[2], frac, step);
        q[0] += soft.p2.slack * soft.p2.z;
        q[1] += soft.p2.z * soft.p2.ds;
        q[2] += soft.p2.slack * soft.p2.dz;
        q[3] += soft.p2.ds * soft.p2.dz;
        cnt += 1;
        (q, cnt)
    }
}

#[derive(Clone, Copy, Default)]
struct Interior { slack: f64, z: f64, margin: f64, ds: f64, dz: f64, prox: f64, inv_denom: f64 }
impl Interior {
    #[inline(always)]
    fn linearize(
        &mut self,
        margin: f64,
        z: f64,
        push: f64,
        target_init: f64,
        target_rhs: f64,
        prox: f64,
        min_rhs_z_mul: f64,
    ) -> Bound {
        if push > 0. {
            self.slack = margin.max(push);
            self.z = z.max(target_init / self.slack);
        }
        self.margin = margin;
        self.prox = prox;
        let inv_denom = (self.slack + prox * self.z).recip();
        self.inv_denom = inv_denom;
        let rhs_t = if min_rhs_z_mul > 0.0 && target_rhs > 0.0 {
            target_rhs.max(min_rhs_z_mul * self.z)
        } else {
            target_rhs
        };
        Bound { base: self.z + (rhs_t - self.z * margin) * inv_denom, slope: self.z * inv_denom }
    }
    #[inline(always)]
    fn eval_dir(&self, dx: f64, target: f64) -> (f64, f64) {
        let dz = (target - self.z * (self.margin - dx)) * self.inv_denom;
        let ds = self.margin - dx - self.slack + self.prox * dz;
        (ds, dz)
    }
    #[inline(always)]
    fn direction(&mut self, dx: f64, target: f64, frac: f64, step: &mut [f64; 2]) {
        let (ds, dz) = self.eval_dir(dx, target);
        self.ds = ds; self.dz = dz;
        if ds < 0. { step[0] = step[0].min(-frac * self.slack / ds); }
        if dz < 0. { step[1] = step[1].min(-frac * self.z / dz); }
    }
    #[inline(always)]
    fn advance_with(&mut self, ds: f64, dz: f64, step: [f64; 2]) -> f64 {
        self.slack += step[0] * ds;
        self.z += step[1] * dz;
        self.z
    }
    #[inline(always)]
    fn advance(&mut self, step: [f64; 2]) -> f64 {
        self.slack += step[0] * self.ds;
        self.z += step[1] * self.dz;
        self.z
    }
}

#[derive(Clone, Copy, Default)]
struct Pair { lo: Interior, hi: Interior }
impl Pair {
    #[inline(always)]
    fn linearize(&mut self, x: f64, lo: f64, hi: f64, dual: f64, push: f64, target_init: f64, target_rhs: f64) -> Bound {
        if !lo.is_finite() && !hi.is_finite() {
            self.lo = Interior::default();
            self.hi = Interior::default();
            return Bound { base: 0.0, slope: 0.0 };
        }
        let prox = 1e-6 / dual.abs().clamp(1., 1e5);
        if hi == lo {
            self.lo = Interior::default();
            self.hi = Interior::default();
            return Bound { base: dual + (x - lo) / prox, slope: prox.recip() };
        }
        let a = self.lo.linearize(x - lo, -dual, push, target_init, target_rhs, prox, 0.0);
        let b = self.hi.linearize(hi - x, dual, push, target_init, target_rhs, prox, 0.0);
        Bound { base: b.base - a.base, slope: b.slope + a.slope }
    }
    #[inline(always)]
    fn linearize_soft(&mut self, x: f64, lo: f64, hi: f64, dual: f64, target_init: f64, target_rhs: f64) -> Bound {
        let prox = 1e-15 / dual.abs().clamp(1., 1e10);
        let a = self.lo.linearize(x - lo, -dual, 0.0, target_init, target_rhs, prox, 0.0);
        let b = self.hi.linearize(hi - x, dual, 0.0, target_init, target_rhs, prox, 0.0);
        Bound { base: b.base - a.base, slope: b.slope + a.slope }
    }
    #[inline(always)]
    fn angle_eps(lo: f64, hi: f64) -> f64 { (1e-10_f64).min(1e-4 * (hi - lo)) }
    #[inline(always)]
    fn linearize_angle(&mut self, x: f64, lo: f64, hi: f64, dual: f64, push: f64, target_init: f64, target_rhs: f64) -> Bound {
        let prox = 1e-6 / dual.abs().clamp(1., 1e5);
        if hi == lo {
            self.lo = Interior::default();
            self.hi = Interior::default();
            return Bound { base: dual + (x - lo) / prox, slope: prox.recip() };
        }
        let eps = Self::angle_eps(lo, hi);
        let z_lo = if push > 0. { (-dual).max(0.) } else { self.lo.z };
        let z_hi = if push > 0. { dual.max(0.) } else { self.hi.z };
        let a = self.lo.linearize(x - lo, -dual, push, target_init.max(eps * z_lo), target_rhs, prox, eps);
        let b = self.hi.linearize(hi - x, dual, push, target_init.max(eps * z_hi), target_rhs, prox, eps);
        Bound { base: b.base - a.base, slope: b.slope + a.slope }
    }
}

const THERMAL_PROX: f64 = 1e-3;
const THERMAL_HESS_CAP: f64 = 3e10;
const THERMAL_COUPLE: f64 = 1. - 1e-7;

#[inline(always)]
fn thermal_prox(limit: f64, dual: f64) -> f64 { THERMAL_PROX.min(1e-4 * limit) / dual.max(1.) }

struct Path {
    boxes: Vec<[Pair; 2]>,
    generators: Vec<[Pair; 2]>,
    lines: Vec<[Interior; 2]>,
    line_soft: Vec<ThermalSoftState>,
    bus_vsoft: Vec<VoltageSoftState>,
    bus_pq: Vec<[BusPqChannelState; 2]>,
    hvdc: Vec<HvdcState>,
    push: f64,
    target: f64,
}

#[derive(Copy, Clone, Default)]
struct BranchBusOut {
    diag_a: [f64; 7],
    diag_b: [f64; 7],
    rhs_a: V,
    rhs_b: V,
    stat_a: [f64; 2],
    stat_b: [f64; 2],
    err: f64,
    angle_viol: f64,
    soft_stat: f64,
}

#[derive(Default)]
struct SolveScratch {
    init_bus: Vec<[f64; 6]>,
    init_gen: Vec<V>,
    init_hvdc: Vec<[f64; 6]>,
    init_th: Vec<[f64; 2]>,
    init_ang: Vec<[f64; 3]>,
    conv_bus: Vec<[f64; 6]>,
    conv_gen: Vec<V>,
    conv_hvdc: Vec<[f64; 6]>,
    conv_th: Vec<[f64; 2]>,
    conv_ang: Vec<[f64; 3]>,
    conv_lsoft: Vec<ThermalSoftState>,
    conv_vsoft: Vec<VoltageSoftState>,
    conv_boxes: Vec<[Pair; 2]>,
    conv_pq: Vec<[BusPqChannelState; 2]>,
    conv_hvdc_st: Vec<HvdcState>,
    esc_trace: Vec<f64>,
    err_hist: Vec<f64>,
}

/// Immutable topology + supernodal `Arc<SymbolicPlan>` shared across `T` periods
/// in `BatchOpfSolver` with zero symbolic rebuild and minimal per-worker memory overhead.
pub(crate) struct SharedGridTopology {
    pub n: usize,
    pub m: usize,
    pub sym: Arc<SymbolicPlan>,
    pub m_ac_uniq: usize,
    pub branch_perm: Vec<usize>,
    pub ends_sorted: Vec<[usize; 2]>,
    pub bus_edge_ptr: Vec<u32>,
    pub bus_edge_idx: Vec<u32>,
    pub hvdc_ends_ranked: Vec<[usize; 2]>,
    pub hvdc_orig: Vec<u32>,
    pub hvdc_flip: Vec<u8>,
    pub bus_hvdc_ptr: Vec<u32>,
    pub bus_hvdc_idx: Vec<u32>,
}

impl SharedGridTopology {
    pub(crate) fn new(
        n: usize,
        raw_ends_ranked: &[[usize; 2]],
        hvdc_ends_ranked: &[[usize; 2]],
    ) -> Result<Arc<Self>, &'static str> {
        let m = raw_ends_ranked.len();
        if n == 0 || m == 0 || n > u32::MAX as usize || m > (u32::MAX as usize / 2) {
            return Err("invalid grid dimensions");
        }
        if hvdc_ends_ranked.len() > (u32::MAX as usize / 2) {
            return Err("too many HVDC links");
        }
        for &[a, b] in raw_ends_ranked {
            if a >= n || b >= n || a == b {
                return Err("invalid branch endpoints");
            }
        }
        for &[a, b] in hvdc_ends_ranked {
            if a >= n || b >= n || a == b {
                return Err("invalid HVDC bus endpoints");
            }
        }
        let mut perm: Vec<usize> = (0..m).collect();
        perm.sort_unstable_by_key(|&e| {
            let [a, b] = raw_ends_ranked[e];
            (a.min(b), a.max(b), e)
        });
        let ends_sorted: Vec<[usize; 2]> = perm.iter().map(|&e| raw_ends_ranked[e]).collect();
        let (sym_raw, m_ac_uniq, hvdc_orig, hvdc_flip) =
            SymbolicPlan::new_with_extra_edges_mapped(n, &ends_sorted, hvdc_ends_ranked);
        let sym = Arc::new(sym_raw);

        let mut bus_edge_cnt = vec![0u32; n];
        for &[a, b] in &ends_sorted {
            bus_edge_cnt[a] += 1;
            bus_edge_cnt[b] += 1;
        }
        let mut bus_edge_ptr = vec![0u32; n + 1];
        for i in 0..n {
            bus_edge_ptr[i + 1] = bus_edge_ptr[i] + bus_edge_cnt[i];
        }
        let mut bus_edge_idx = vec![0u32; bus_edge_ptr[n] as usize];
        let mut be_pos = bus_edge_ptr[..n].to_vec();
        for (e, &[a, b]) in ends_sorted.iter().enumerate() {
            bus_edge_idx[be_pos[a] as usize] = (e as u32) << 1;
            be_pos[a] += 1;
            bus_edge_idx[be_pos[b] as usize] = ((e as u32) << 1) | 1;
            be_pos[b] += 1;
        }

        let (bus_hvdc_ptr, bus_hvdc_idx) = if hvdc_ends_ranked.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let mut cnt = vec![0u32; n];
            for &[a, b] in hvdc_ends_ranked {
                cnt[a] += 1;
                cnt[b] += 1;
            }
            let mut ptr = vec![0u32; n + 1];
            for i in 0..n {
                ptr[i + 1] = ptr[i] + cnt[i];
            }
            let mut idx = vec![0u32; ptr[n] as usize];
            let mut pos = ptr[..n].to_vec();
            for (d, &[a, b]) in hvdc_ends_ranked.iter().enumerate() {
                idx[pos[a] as usize] = (d as u32) << 1;
                pos[a] += 1;
                idx[pos[b] as usize] = ((d as u32) << 1) | 1;
                pos[b] += 1;
            }
            (ptr, idx)
        };

        Ok(Arc::new(Self {
            n,
            m,
            sym,
            m_ac_uniq,
            branch_perm: perm,
            ends_sorted,
            bus_edge_ptr,
            bus_edge_idx,
            hvdc_ends_ranked: hvdc_ends_ranked.to_vec(),
            hvdc_orig,
            hvdc_flip,
            bus_hvdc_ptr,
            bus_hvdc_idx,
        }))
    }
}

/// Check the replacement thermal rows against the cached branch mask and voltage box.
pub(crate) fn valid_terminal_limits(
    row: [f64; 4], rated: bool, ends: [usize; 2], buses: &[[f64; 6]],
) -> bool {
    if !row.iter().all(|v| v.is_finite() && *v >= 0.)
        || row.iter().any(|v| *v > 0.) != rated
    {
        return false;
    }
    for (pair, bus) in row.chunks_exact(2).zip(ends) {
        let [_, _, low, high, ..] = buses[bus];
        let (a, b) = (pair[0], pair[1]);
        if b > 0. && (!(low > 0. && high >= low) || !b.mul_add(high * high, a).is_finite()
            || b.mul_add(low * low, a) <= 0.) {
            return false;
        }
    }
    true
}

pub struct Grid {
    angles: Vec<([f64; 3], Pair)>,
    plan: Plan,
    branch_perm: Vec<usize>,
    par_edge_splits: Vec<usize>,
    par_orig_splits: Vec<(usize, usize)>,
    bus_edge_ptr: Vec<u32>,
    bus_edge_idx: Vec<u32>,
    bus_gen_ptr: Vec<u32>,
    bus_gen_idx: Vec<u32>,
    ends: Vec<[usize; 2]>,
    buses: Vec<[f64; 6]>,
    lines: Vec<[f64; 9]>,
    terminal_limits: Option<Vec<[f64; 4]>>,
    line_has_rate: Vec<u8>,
    all_lines_rated: bool,
    thermal_soft_spec: Vec<ThermalSoftSpec>,
    has_soft_thermal: bool,
    voltage_soft_spec: Vec<VoltageSoftSpec>,
    has_soft_voltage: bool,
    bus_pq_spec: Vec<[BusPqChannelSpec; 2]>,
    has_soft_bus_pq: bool,
    m_ac_uniq: usize,
    hvdc: Vec<HvdcInternalSpec>,
    has_hvdc: bool,
    hvdc_orig: Vec<u32>,
    hvdc_flip: Vec<u8>,
    bus_hvdc_ptr: Vec<u32>,
    bus_hvdc_idx: Vec<u32>,
    gen: Vec<[f64; 7]>,
    gen_bus: Vec<u32>,
    thermal_sorted: Vec<[f64; 2]>,
    box_step: Vec<[Bound; 2]>,
    vsoft_step: Vec<VoltageSoftStep>,
    pq_step: Vec<[BusPqChannelStep; 2]>,
    hvdc_step: Vec<HvdcStep>,
    hvdc_out: Vec<HvdcBusOut>,
    hvdc_dr: Vec<[f64; 4]>,
    gen_step: Vec<[GeneratorStep; 2]>,
    thermal_step: Vec<ThermalStep>,
    thermal_soft_step: Vec<ThermalSoftStep>,
    stationarity: Vec<[f64; 2]>,
    branch_out: Vec<BranchBusOut>,
    branch_dr: Vec<[f64; 4]>,
    tau_box: Vec<[[f64; 2]; 2]>,
    tau_vsoft: Vec<[[f64; 3]; 2]>,
    tau_pq: Vec<[[[f64; 3]; 2]; 2]>,
    tau_hvdc: Vec<[[f64; 2]; 4]>,
    tau_hvdc_conv: Vec<[f64; 2]>,
    tau_gen: Vec<[[f64; 2]; 2]>,
    tau_line: Vec<[f64; 2]>,
    tau_tsoft: Vec<[f64; 3]>,
    tau_ang: Vec<[f64; 2]>,
    gen_db: Vec<[f64; 2]>,
    dx_cur: Vec<V>,
    rhs_cor: Vec<V>,
    rhs_total: Vec<V>,
    dx_try: Vec<V>,
    tau_box_try: Vec<[[f64; 2]; 2]>,
    tau_vsoft_try: Vec<[[f64; 3]; 2]>,
    tau_pq_try: Vec<[[[f64; 3]; 2]; 2]>,
    tau_hvdc_try: Vec<[[f64; 2]; 4]>,
    tau_hvdc_conv_try: Vec<[f64; 2]>,
    tau_gen_try: Vec<[[f64; 2]; 2]>,
    tau_line_try: Vec<[f64; 2]>,
    tau_tsoft_try: Vec<[f64; 3]>,
    tau_ang_try: Vec<[f64; 2]>,
    gen_db_try: Vec<[f64; 2]>,
    path: Path,
    solve_scratch: SolveScratch,
    poisoned: bool,
}

#[inline(always)]
fn compute_branch(
    flip: bool,
    va_a: f64, th_a: f64, lp_a: f64, lq_a: f64,
    va_b: f64, th_b: f64, lp_b: f64, lq_b: f64,
    sin: f64, cos: f64,
    line: &[f64; 9],
    terminal: Option<&[f64; 4]>,
    mu_e: [f64; 2],
    has_angle: bool,
    angle_row: Option<&mut ([f64; 3], Pair)>,
    line_int: &mut [Interior; 2],
    soft_spec: ThermalSoftSpec,
    soft_state: &mut ThermalSoftState,
    reg: f64,
    push: f64,
    target_init: f64,
    target_rhs: f64,
    thermal_cap: f64,
    cross: &mut M,
) -> (BranchBusOut, ThermalStep, ThermalSoftStep) {
    let mut out = BranchBusOut::default();
    let mut err = 0.0f64;
    let mut angle_viol = 0.0f64;
    let mut soft_stat = 0.0f64;

    if has_angle {
        let ([lo, hi, mu], pair) = angle_row.unwrap();
        let delta = th_a - th_b;
        let h = pair.linearize_angle(delta, *lo, *hi, *mu, push, target_init, target_rhs);
        err = max_nan(err, normal(delta, *lo, *hi, *mu));
        angle_viol = max_nan(max_nan(angle_viol, *lo - delta), delta - *hi);
        out.stat_a[1] += *mu; out.stat_b[1] -= *mu;
        out.rhs_a[1] -= h.base; out.rhs_b[1] += h.base;
        out.diag_a[2] += h.slope; out.diag_b[2] += h.slope;
        cross[1][1] -= h.slope;
    }

    let limit = line[8];
    let soft_on = limit.is_finite() && soft_spec.enabled;
    let r_base = if limit.is_finite() { limit.sqrt() } else { f64::INFINITY };
    let r_eff = if soft_on {
        (r_base + soft_state.s1 + soft_state.s2).max(0.1 * r_base)
    } else {
        r_base
    };
    let eff_limit = if soft_on { r_eff * r_eff } else { limit };
    let vab = va_a * va_b;
    let va2 = va_a * va_a;
    let vb2 = va_b * va_b;

    // Hard terminal bounds a + b V². A missing side of a rated branch keeps
    // a constant -1 inequality so the two-row interior block stays nonsingular.
    let ([lim0, lim1], [b0, b1], [on0, on1]) = if let Some(&[af, bf, at, bt]) = terminal {
        let active_f = af > 0. || bf > 0.;
        let active_t = at > 0. || bt > 0.;
        let lim_f = if active_f { bf.mul_add(va2, af) } else { 1. };
        let lim_t = if active_t { bt.mul_add(vb2, at) } else { 1. };
        ([lim_f, lim_t], [bf, bt], [active_f, active_t])
    } else {
        ([eff_limit; 2], [0.; 2], [true; 2])
    };

    let c0 = line[2] * cos + line[3] * sin;
    let d0 = line[2] * sin - line[3] * cos;
    let p0_val = line[0] * va2 + vab * c0;
    let q0_val = -line[1] * va2 + vab * d0;
    let p0_j = [2. * line[0] * va_a + va_b * c0, -vab * d0, va_a * c0, vab * d0];
    let q0_j = [-2. * line[1] * va_a + va_b * d0, vab * c0, va_a * d0, -vab * c0];

    let pow0 = if on0 { p0_val * p0_val + q0_val * q0_val } else { 0. };
    let mu0 = if on0 { mu_e[0] } else { 0. };
    err = max_nan(err, normal(pow0, f64::NEG_INFINITY, lim0, mu_e[0]));
    if pow0 > lim0 { err = max_nan(err, pow0.sqrt() - lim0.sqrt()); }
    let jac0 = if !on0 { [0.; 4] } else { [
        2. * (p0_val * p0_j[0] + q0_val * q0_j[0] - b0 * va_a),
        2. * (p0_val * p0_j[1] + q0_val * q0_j[1]),
        2. * (p0_val * p0_j[2] + q0_val * q0_j[2]),
        2. * (p0_val * p0_j[3] + q0_val * q0_j[3]),
    ] };

    let wp0 = -lp_a + 2. * mu0 * p0_val;
    let wq0 = -lq_a + 2. * mu0 * q0_val;
    let wc0 = wp0 * c0 + wq0 * d0;
    let wa0 = -wp0 * d0 + wq0 * c0;
    let mut h00 = 2. * (wp0 * line[0] - wq0 * line[1]);
    let mut h01 = va_b * wa0;
    let mut h02 = wc0;
    let mut h03 = -h01;
    let mut h11 = -vab * wc0;
    let mut h12 = va_a * wa0;
    let mut h13 = -h11;
    let mut h22 = 0.0;
    let mut h23 = -h12;
    let mut h33 = h11;

    if mu0 != 0. {
        let m2 = 2. * mu0;
        h00 += m2 * (p0_j[0] * p0_j[0] + q0_j[0] * q0_j[0] - b0);
        h01 += m2 * (p0_j[0] * p0_j[1] + q0_j[0] * q0_j[1]);
        h02 += m2 * (p0_j[0] * p0_j[2] + q0_j[0] * q0_j[2]);
        h03 += m2 * (p0_j[0] * p0_j[3] + q0_j[0] * q0_j[3]);
        h11 += m2 * (p0_j[1] * p0_j[1] + q0_j[1] * q0_j[1]);
        h12 += m2 * (p0_j[1] * p0_j[2] + q0_j[1] * q0_j[2]);
        h13 += m2 * (p0_j[1] * p0_j[3] + q0_j[1] * q0_j[3]);
        h22 += m2 * (p0_j[2] * p0_j[2] + q0_j[2] * q0_j[2]);
        h23 += m2 * (p0_j[2] * p0_j[3] + q0_j[2] * q0_j[3]);
        h33 += m2 * (p0_j[3] * p0_j[3] + q0_j[3] * q0_j[3]);
    }

    let g0_0 = -lp_a * p0_j[0] - lq_a * q0_j[0];
    let g0_1 = -lp_a * p0_j[1] - lq_a * q0_j[1];
    let g0_2 = -lp_a * p0_j[2] - lq_a * q0_j[2];
    let g0_3 = -lp_a * p0_j[3] - lq_a * q0_j[3];
    out.stat_a[0] += g0_0 + mu0 * jac0[0]; out.stat_a[1] += g0_1 + mu0 * jac0[1];
    out.stat_b[0] += g0_2 + mu0 * jac0[2]; out.stat_b[1] += g0_3 + mu0 * jac0[3];
    out.rhs_a[0] -= g0_0; out.rhs_a[1] -= g0_1;
    out.rhs_b[0] -= g0_2; out.rhs_b[1] -= g0_3;
    out.rhs_a[2] += p0_val; out.rhs_a[3] += q0_val;

    let c1 = line[6] * cos - line[7] * sin;
    let d1 = -line[6] * sin - line[7] * cos;
    let p1_val = line[4] * vb2 + vab * c1;
    let q1_val = -line[5] * vb2 + vab * d1;
    let p1_ja = [va_b * c1, vab * d1, 2. * line[4] * va_b + va_a * c1, -vab * d1];
    let q1_ja = [va_b * d1, -vab * c1, -2. * line[5] * va_b + va_a * d1, vab * c1];

    let pow1 = if on1 { p1_val * p1_val + q1_val * q1_val } else { 0. };
    let mu1 = if on1 { mu_e[1] } else { 0. };
    err = max_nan(err, normal(pow1, f64::NEG_INFINITY, lim1, mu_e[1]));
    if pow1 > lim1 { err = max_nan(err, pow1.sqrt() - lim1.sqrt()); }
    let jac1 = if !on1 { [0.; 4] } else { [
        2. * (p1_val * p1_ja[0] + q1_val * q1_ja[0]),
        2. * (p1_val * p1_ja[1] + q1_val * q1_ja[1]),
        2. * (p1_val * p1_ja[2] + q1_val * q1_ja[2] - b1 * va_b),
        2. * (p1_val * p1_ja[3] + q1_val * q1_ja[3]),
    ] };

    let wp1 = -lp_b + 2. * mu1 * p1_val;
    let wq1 = -lq_b + 2. * mu1 * q1_val;
    let wc1 = wp1 * c1 + wq1 * d1;
    let wa1 = -wp1 * d1 + wq1 * c1;
    h22 += 2. * (wp1 * line[4] - wq1 * line[5]);
    h23 += va_a * wa1;
    h02 += wc1;
    h12 -= va_a * wa1;
    h33 -= vab * wc1;
    h03 += va_b * wa1;
    h13 += vab * wc1;
    h01 -= va_b * wa1;
    h11 -= vab * wc1;

    if mu1 != 0. {
        let m2 = 2. * mu1;
        h00 += m2 * (p1_ja[0] * p1_ja[0] + q1_ja[0] * q1_ja[0]);
        h01 += m2 * (p1_ja[0] * p1_ja[1] + q1_ja[0] * q1_ja[1]);
        h02 += m2 * (p1_ja[0] * p1_ja[2] + q1_ja[0] * q1_ja[2]);
        h03 += m2 * (p1_ja[0] * p1_ja[3] + q1_ja[0] * q1_ja[3]);
        h11 += m2 * (p1_ja[1] * p1_ja[1] + q1_ja[1] * q1_ja[1]);
        h12 += m2 * (p1_ja[1] * p1_ja[2] + q1_ja[1] * q1_ja[2]);
        h13 += m2 * (p1_ja[1] * p1_ja[3] + q1_ja[1] * q1_ja[3]);
        h22 += m2 * (p1_ja[2] * p1_ja[2] + q1_ja[2] * q1_ja[2] - b1);
        h23 += m2 * (p1_ja[2] * p1_ja[3] + q1_ja[2] * q1_ja[3]);
        h33 += m2 * (p1_ja[3] * p1_ja[3] + q1_ja[3] * q1_ja[3]);
    }

    let g1_0 = -lp_b * p1_ja[0] - lq_b * q1_ja[0];
    let g1_1 = -lp_b * p1_ja[1] - lq_b * q1_ja[1];
    let g1_2 = -lp_b * p1_ja[2] - lq_b * q1_ja[2];
    let g1_3 = -lp_b * p1_ja[3] - lq_b * q1_ja[3];
    out.stat_a[0] += g1_0 + mu1 * jac1[0]; out.stat_a[1] += g1_1 + mu1 * jac1[1];
    out.stat_b[0] += g1_2 + mu1 * jac1[2]; out.stat_b[1] += g1_3 + mu1 * jac1[3];
    out.rhs_a[0] -= g1_0; out.rhs_a[1] -= g1_1;
    out.rhs_b[0] -= g1_2; out.rhs_b[1] -= g1_3;
    out.rhs_b[2] += p1_val; out.rhs_b[3] += q1_val;

    out.diag_a[3] = -p0_j[0]; out.diag_a[4] = -p0_j[1];
    out.diag_a[5] = -q0_j[0]; out.diag_a[6] = -q0_j[1];
    out.diag_b[3] = -p1_ja[2]; out.diag_b[4] = -p1_ja[3];
    out.diag_b[5] = -q1_ja[2]; out.diag_b[6] = -q1_ja[3];

    if !flip {
        cross[0][2] -= p0_j[2]; cross[0][3] -= q0_j[2];
        cross[1][2] -= p0_j[3]; cross[1][3] -= q0_j[3];
        cross[2][0] -= p1_ja[0]; cross[2][1] -= p1_ja[1];
        cross[3][0] -= q1_ja[0]; cross[3][1] -= q1_ja[1];
    } else {
        cross[0][2] -= p1_ja[0]; cross[0][3] -= q1_ja[0];
        cross[1][2] -= p1_ja[1]; cross[1][3] -= q1_ja[1];
        cross[2][0] -= p0_j[2]; cross[2][1] -= p0_j[3];
        cross[3][0] -= q0_j[2]; cross[3][1] -= q0_j[3];
    }

    let mut ts = ThermalStep::default();
    let mut tss = ThermalSoftStep::default();
    if limit.is_finite() {
        let mut m_vec = [0.; 2]; let mut z_vec = [0.; 2]; let mut s_vec = [0.; 2];
        let powers = [pow0, pow1];
        for side in 0..2 {
            let margin = [lim0, lim1][side] - powers[side];
            let ls = &mut line_int[side];
            if push > 0. {
                ls.slack = margin.max(push);
                ls.z = mu_e[side].max(target_init / ls.slack);
            }
            ls.margin = margin;
            m_vec[side] = margin; z_vec[side] = ls.z; s_vec[side] = ls.slack;
        }
        let dual_scale = (mu0 + mu1).max(1.);
        let cap_inv = (thermal_cap * dual_scale).recip();
        let g00 = dot4(jac0, jac0); let g11 = dot4(jac1, jac1); let g01 = dot4(jac0, jac1);
        let effective = if !on0 { lim1 } else if !on1 { lim0 } else { lim0.min(lim1) };
        let e_line = thermal_prox(effective, dual_scale);
        let gprod = (g00 * g11).sqrt();
        let cos_j = if gprod > 0. { (g01 / gprod).clamp(-1., 1.) } else { 0. };
        let p00 = g00 * cap_inv + e_line;
        let p11 = g11 * cap_inv + e_line;
        let p01_raw = g01 * cap_inv + cos_j * e_line;
        let p01 = THERMAL_COUPLE * p01_raw;
        let d0_t = s_vec[0] + p00 * z_vec[0];
        let d1_t = s_vec[1] + p11 * z_vec[1];
        let c0_t = z_vec[0] / d0_t; let c1_t = z_vec[1] / d1_t;
        let inv_rho = (1. - c0_t * c1_t * p01 * p01).recip();
        ts = ThermalStep {
            jac: [jac0, jac1],
            denom: [d0_t, d1_t],
            c: [c0_t, c1_t],
            p: [p00, p11, p01],
            inv_rho,
        };

        let (base0, base1, w00, w11, w01) = if !soft_on {
            let q0_t = (target_rhs - z_vec[0] * m_vec[0]) / d0_t;
            let q1_t = (target_rhs - z_vec[1] * m_vec[1]) / d1_t;
            (
                z_vec[0] + (q0_t - c0_t * p01 * q1_t) * inv_rho,
                z_vec[1] + (q1_t - c1_t * p01 * q0_t) * inv_rho,
                c0_t * inv_rho,
                c1_t * inv_rho,
                -(c0_t * c1_t * p01) * inv_rho,
            )
        } else {
            let gamma = 2.0 * r_eff;
            let mu_sum = z_vec[0] + z_vec[1];
            if push > 0.0 {
                if soft_spec.w1 > 0.0 {
                    let p1_cap = push.min(0.25 * soft_spec.w1).max(1e-12);
                    let p1_lo = (target_init / soft_spec.c1.max(1.0)).min(p1_cap).max(1e-5_f64.min(p1_cap));
                    let p1_hi = p1_cap;
                    soft_state.p1.lo.slack = soft_state.s1.max(p1_lo);
                    soft_state.p1.hi.slack = (soft_spec.w1 - soft_state.s1).max(p1_hi);
                    soft_state.p1.hi.z = (target_init / soft_state.p1.hi.slack).max(1e-12);
                    soft_state.p1.lo.z = (soft_spec.c1 - gamma * mu_sum + soft_state.p1.hi.z)
                        .max(target_init / soft_state.p1.lo.slack);
                    soft_state.m1 = soft_state.p1.hi.z - soft_state.p1.lo.z;
                } else {
                    soft_state.s1 = 0.0;
                    soft_state.m1 = 0.0;
                    soft_state.p1 = Pair::default();
                }
                let p2_cap = push.min(0.1 * r_base.max(0.1)).max(1e-12);
                let p2_lo = (target_init / soft_spec.c2.max(1.0)).min(p2_cap).max(1e-5_f64.min(p2_cap));
                soft_state.p2.slack = soft_state.s2.max(p2_lo);
                soft_state.p2.z = (soft_spec.c2 - gamma * mu_sum).max(target_init / soft_state.p2.slack);
                soft_state.m2 = soft_state.p2.z;
            }
            let mu_sum_raw = mu0 + mu1;
            let (h1_inv, g1_0, b1_tau_coeff) = if soft_spec.w1 > 0.0 {
                let st1 = (soft_spec.c1 - gamma * mu_sum_raw + soft_state.m1).abs();
                err = max_nan(err, max_nan(normal(soft_state.s1, 0.0, soft_spec.w1, soft_state.m1), st1));
                soft_stat = max_nan(soft_stat, st1);
                let b1_0 = soft_state.p1.linearize_soft(soft_state.s1, 0.0, soft_spec.w1, soft_state.m1, target_init, 0.0);
                let h1_i = (b1_0.slope + reg).recip();
                let g1_0 = -(soft_spec.c1 - gamma * mu_sum + b1_0.base);
                (h1_i, g1_0, soft_state.p1.hi.inv_denom - soft_state.p1.lo.inv_denom)
            } else {
                (0.0, 0.0, 0.0)
            };
            let st2 = (soft_spec.c2 - gamma * mu_sum_raw - soft_state.m2).abs();
            err = max_nan(err, max_nan(normal(soft_state.s2, 0.0, f64::INFINITY, -soft_state.m2), st2));
            soft_stat = max_nan(soft_stat, st2);
            let prox2 = 1e-15 / soft_state.m2.abs().clamp(1.0, 1e10);
            let a2_0 = soft_state.p2.linearize(soft_state.s2, soft_state.m2, 0.0, target_init, 0.0, prox2, 0.0);
            let h2_inv = (a2_0.slope + reg).recip();
            let g2_0 = -(soft_spec.c2 - gamma * mu_sum - a2_0.base);

            // Exact cancellation-free 2x2 Schur complement determinant for (s1, s2, mu0, mu1)
            let p_det_raw = p00.mul_add(p11, -(p01_raw * p01_raw)).max(0.0)
                + (1.0 - THERMAL_COUPLE * THERMAL_COUPLE) * (p01_raw * p01_raw);
            let det_p = s_vec[0] * s_vec[1]
                + s_vec[0] * p11 * z_vec[1]
                + s_vec[1] * p00 * z_vec[0]
                + z_vec[0] * z_vec[1] * p_det_raw;
            let e0 = s_vec[1] + (p11 - p01) * z_vec[1];
            let e1 = s_vec[0] + (p00 - p01) * z_vec[0];
            let u0 = z_vec[0] * e0;
            let u1 = z_vec[1] * e1;
            let p_sum_raw = p00 + p11 - 2.0 * p01;
            let p_sum_gap = if p_sum_raw > 1e-4 * (p00 + p11) {
                p_sum_raw
            } else {
                let sp0 = p00.sqrt();
                let sp1 = p11.sqrt();
                (sp0 - sp1) * (sp0 - sp1) + 2.0 * (sp0 * sp1 - p01).max(0.0)
            };
            let u_sum = z_vec[0] * s_vec[1] + z_vec[1] * s_vec[0] + z_vec[0] * z_vec[1] * p_sum_gap;

            let alpha = h1_inv + h2_inv;
            let gamma2 = gamma * gamma;
            let theta = alpha * gamma2;
            let pos_part = det_p + theta * u_sum;
            let pow_max = pow0.max(pow1);
            let curv_scale = if pow_max > eff_limit {
                eff_limit / pow_max
            } else {
                1.0
            };
            let kappa_exact = 2.0 * mu_sum * curv_scale;
            let neg_exact = alpha * kappa_exact * det_p;
            let kappa = if neg_exact <= 0.9 * pos_part {
                kappa_exact
            } else {
                (0.9 * pos_part) / (alpha * det_p).max(1e-300)
            };
            let eta = 1.0 - alpha * kappa;
            let d_soft = pos_part - alpha * kappa * det_p;
            let inv_d_soft = d_soft.recip();
            let ep_th = eta * p01 + theta;
            let a00 = (eta * d1_t + theta * z_vec[1]) * inv_d_soft;
            let a11 = (eta * d0_t + theta * z_vec[0]) * inv_d_soft;
            let a01_0 = -z_vec[0] * ep_th * inv_d_soft;
            let a01_1 = -z_vec[1] * ep_th * inv_d_soft;
            let gu0 = gamma * u0 * inv_d_soft;
            let gu1 = gamma * u1 * inv_d_soft;
            let det_i = det_p * inv_d_soft;
            let ag_i = alpha * gamma * inv_d_soft;

            tss = ThermalSoftStep {
                active: true,
                gamma,
                kappa,
                h1_inv,
                h2_inv,
                g1_0,
                g2_0,
                a00,
                a11,
                a01_0,
                a01_1,
                gu0,
                gu1,
                det_i,
                age0: ag_i * e0,
                age1: ag_i * e1,
            };

            let r0 = target_rhs - z_vec[0] * m_vec[0];
            let r1 = target_rhs - z_vec[1] * m_vec[1];
            let u_sig = h1_inv * (g1_0 - target_rhs * b1_tau_coeff)
                + h2_inv * (g2_0 + target_rhs * soft_state.p2.inv_denom);
            let b0_s = z_vec[0] + a00 * r0 + a01_0 * r1 - gu0 * u_sig;
            let b1_s = z_vec[1] + a01_1 * r0 + a11 * r1 - gu1 * u_sig;
            let w00_s = z_vec[0] * a00;
            let w11_s = z_vec[1] * a11;
            let w01_s = z_vec[1] * a01_0;
            (b0_s, b1_s, w00_s, w11_s, w01_s)
        };

        out.rhs_a[0] -= base0 * jac0[0] + base1 * jac1[0];
        out.rhs_a[1] -= base0 * jac0[1] + base1 * jac1[1];
        out.rhs_b[0] -= base0 * jac0[2] + base1 * jac1[2];
        out.rhs_b[1] -= base0 * jac0[3] + base1 * jac1[3];

        let wj0_0 = w00 * jac0[0] + w01 * jac1[0]; let wj1_0 = w01 * jac0[0] + w11 * jac1[0];
        let wj0_1 = w00 * jac0[1] + w01 * jac1[1]; let wj1_1 = w01 * jac0[1] + w11 * jac1[1];
        let wj0_2 = w00 * jac0[2] + w01 * jac1[2]; let wj1_2 = w01 * jac0[2] + w11 * jac1[2];
        let wj0_3 = w00 * jac0[3] + w01 * jac1[3]; let wj1_3 = w01 * jac0[3] + w11 * jac1[3];

        h00 += wj0_0 * jac0[0] + wj1_0 * jac1[0]; h01 += wj0_0 * jac0[1] + wj1_0 * jac1[1];
        h02 += wj0_0 * jac0[2] + wj1_0 * jac1[2]; h03 += wj0_0 * jac0[3] + wj1_0 * jac1[3];
        h11 += wj0_1 * jac0[1] + wj1_1 * jac1[1]; h12 += wj0_1 * jac0[2] + wj1_1 * jac1[2];
        h13 += wj0_1 * jac0[3] + wj1_1 * jac1[3]; h22 += wj0_2 * jac0[2] + wj1_2 * jac1[2];
        h23 += wj0_2 * jac0[3] + wj1_2 * jac1[3]; h33 += wj0_3 * jac0[3] + wj1_3 * jac1[3];
    }

    out.diag_a[0] += h00; out.diag_a[1] += h01; out.diag_a[2] += h11;
    out.diag_b[0] += h22; out.diag_b[1] += h23; out.diag_b[2] += h33;
    if !flip {
        cross[0][0] += h02; cross[0][1] += h12; cross[1][0] += h03; cross[1][1] += h13;
    } else {
        cross[0][0] += h02; cross[0][1] += h03; cross[1][0] += h12; cross[1][1] += h13;
    }
    out.err = err; out.angle_viol = angle_viol; out.soft_stat = soft_stat;
    (out, ts, tss)
}

impl Grid {
    fn assemble_affine(
        &mut self,
        bus: &[[f64; 6]],
        gen: &[V],
        hvdc_io: &[[f64; 6]],
        load: &[[f64; 2]],
        reg: f64,
        thermal_cap: f64,
        target_rhs: f64,
    ) -> (f64, f64, f64) {
        let n = self.buses.len();
        let m = self.ends.len();
        let target_init = self.path.target;
        let has_angle = !self.angles.is_empty();
        let has_pqsoft = self.has_soft_bus_pq;
        let has_hvdc = self.has_hvdc;
        let push = self.path.push;

        let par_pool = if m >= 10_000 && self.par_edge_splits.len() >= 3 {
            get_pool(self.plan.n_threads)
        } else {
            None
        };

        if let Some(pool) = par_pool {
            let ends = &self.ends; let lines = &self.lines;
            let terminal = self.terminal_limits.as_deref();
            let thermal = &self.thermal_sorted;
            let bflip = &self.plan.sym.branch_flip; let borig = &self.plan.sym.branch_orig;
            let splits = &self.par_edge_splits; let orig_splits = &self.par_orig_splits;
            let n_chunks = splits.len() - 1;
            let tsoft_spec = &self.thermal_soft_spec;
            let angles_ptr = self.angles.as_mut_ptr() as usize;
            let line_int_ptr = self.path.lines.as_mut_ptr() as usize;
            let lsoft_ptr = self.path.line_soft.as_mut_ptr() as usize;
            let bout_ptr = self.branch_out.as_mut_ptr() as usize;
            let tstep_ptr = self.thermal_step.as_mut_ptr() as usize;
            let tsstep_ptr = self.thermal_soft_step.as_mut_ptr() as usize;
            let orig_off_ptr = self.plan.orig_off.as_mut_ptr() as usize;
            let has_tsoft = self.has_soft_thermal;

            // Pass 1: Parallel branch evaluation + fused parallel orig_off zeroing.
            pool.run_chunks(n_chunks, |tid| {
                let (os, oe) = orig_splits[tid];
                if os < oe {
                    let oo_sl = unsafe { slice::from_raw_parts_mut((orig_off_ptr as *mut M).add(os), oe - os) };
                    oo_sl.fill(ZERO);
                }
                let s = splits[tid]; let e_end = splits[tid + 1];
                let mut e = s;
                while e < e_end {
                    let chunk = (e_end - e).min(8);
                    let mut dx = [0.0f64; 8];
                    for j in 0..chunk { let [a, b] = ends[e + j]; dx[j] = bus[a][1] - bus[b][1]; }
                    let (sv, cv) = sincos_batch8(dx);
                    for j in 0..chunk {
                        let idx = e + j;
                        let [a, b] = ends[idx];
                        let ba = bus[a]; let bb = bus[b];
                        let a_opt = if has_angle { Some(unsafe { &mut *(angles_ptr as *mut ([f64; 3], Pair)).add(idx) }) } else { None };
                        let lint = unsafe { &mut *(line_int_ptr as *mut [Interior; 2]).add(idx) };
                        let lsoft = unsafe { &mut *(lsoft_ptr as *mut ThermalSoftState).add(idx) };
                        let cross = unsafe { &mut *(orig_off_ptr as *mut M).add(borig[idx] as usize) };
                        let (bo, ts, tss) = compute_branch(
                            bflip[idx] != 0,
                            ba[0], ba[1], ba[2], ba[3], bb[0], bb[1], bb[2], bb[3],
                            sv[j], cv[j], &lines[idx], terminal.map(|v| &v[idx]), thermal[idx], has_angle, a_opt, lint,
                            tsoft_spec[idx], lsoft, reg,
                            push, target_init, target_rhs, thermal_cap, cross,
                        );
                        unsafe {
                            *(bout_ptr as *mut BranchBusOut).add(idx) = bo;
                            *(tstep_ptr as *mut ThermalStep).add(idx) = ts;
                            if has_tsoft {
                                *(tsstep_ptr as *mut ThermalSoftStep).add(idx) = tss;
                            }
                        }
                    }
                    e += chunk;
                }
            });

            // Pass 1b (HVDC only): zero HVDC-only orig_off slots and compute hvdc_out + orig_off.
            if has_hvdc {
                if self.m_ac_uniq < self.plan.orig_off.len() {
                    self.plan.orig_off[self.m_ac_uniq..].fill(ZERO);
                }
                for d in 0..self.hvdc.len() {
                    let sp = &self.hvdc[d];
                    let ba = bus[sp.a];
                    let bb = bus[sp.b];
                    let oi = self.hvdc_orig[d] as usize;
                    let (ho, hs) = compute_hvdc(
                        self.hvdc_flip[d] != 0,
                        sp,
                        ba[2], ba[3], bb[2], bb[3],
                        hvdc_io[d],
                        &mut self.path.hvdc[d],
                        reg, push, target_init, target_rhs,
                        &mut self.plan.orig_off[oi],
                    );
                    self.hvdc_out[d] = ho;
                    self.hvdc_step[d] = hs;
                }
            }

            // Pass 2: Parallel bus-gather fusing bus init + branch/HVDC reduction + gen & bus-PQ elimination!
            let nw = self.plan.n_threads.min(16);
            let mut partials = [(0.0f64, 0.0f64, 0.0f64, 0.0f64); 16];
            let p_ptr = partials.as_mut_ptr() as usize;
            let buses_spec = &self.buses;
            let vsoft_spec = &self.voltage_soft_spec;
            let has_vsoft = self.has_soft_voltage;
            let pq_spec = &self.bus_pq_spec;
            let gen_spec = &self.gen;
            let be_ptr = &self.bus_edge_ptr;
            let be_idx = &self.bus_edge_idx;
            let bg_ptr = &self.bus_gen_ptr;
            let bg_idx = &self.bus_gen_idx;
            let bh_ptr = &self.bus_hvdc_ptr;
            let bh_idx = &self.bus_hvdc_idx;
            let branch_out = &self.branch_out;
            let hvdc_out = &self.hvdc_out;

            let boxes_ptr = self.path.boxes.as_mut_ptr() as usize;
            let vsoft_ptr = self.path.bus_vsoft.as_mut_ptr() as usize;
            let pq_state_ptr = self.path.bus_pq.as_mut_ptr() as usize;
            let box_step_ptr = self.box_step.as_mut_ptr() as usize;
            let vstep_ptr = self.vsoft_step.as_mut_ptr() as usize;
            let pq_step_ptr = self.pq_step.as_mut_ptr() as usize;
            let orig_diag_ptr = self.plan.orig_diag.as_mut_ptr() as usize;
            let rhs_ptr = self.plan.rhs.as_mut_ptr() as usize;
            let stat_ptr = self.stationarity.as_mut_ptr() as usize;
            let gens_p_ptr = self.path.generators.as_mut_ptr() as usize;
            let gen_step_ptr = self.gen_step.as_mut_ptr() as usize;

            pool.run(nw, |tid, n_w| {
                let i0 = n * tid / n_w;
                let i1 = n * (tid + 1) / n_w;
                let boxes_sl = unsafe { slice::from_raw_parts_mut((boxes_ptr as *mut [Pair; 2]).add(i0), i1 - i0) };
                let vsoft_sl = unsafe { slice::from_raw_parts_mut((vsoft_ptr as *mut VoltageSoftState).add(i0), i1 - i0) };
                let bstep_sl = unsafe { slice::from_raw_parts_mut((box_step_ptr as *mut [Bound; 2]).add(i0), i1 - i0) };
                let vstep_sl = unsafe { slice::from_raw_parts_mut((vstep_ptr as *mut VoltageSoftStep).add(i0), i1 - i0) };
                let od_sl = unsafe { slice::from_raw_parts_mut((orig_diag_ptr as *mut M).add(i0), i1 - i0) };
                let rhs_sl = unsafe { slice::from_raw_parts_mut((rhs_ptr as *mut V).add(i0), i1 - i0) };
                let stat_sl = unsafe { slice::from_raw_parts_mut((stat_ptr as *mut [f64; 2]).add(i0), i1 - i0) };
                let mut err_l = 0.0f64;
                let mut angv_l = 0.0f64;
                let mut md_l = 0.0f64;
                let mut res_l = 0.0f64;

                for off in 0..(i1 - i0) {
                    let i = i0 + off;
                    let [v, theta, lp, lq, mv, mt] = bus[i];
                    let [gs, bs, vmin, vmax, amin, amax] = buses_spec[i];
                    let (bv, vst, verr, vstat) = if has_vsoft {
                        linearize_bus_vm(
                            v, vmin, vmax, mv, &mut boxes_sl[off][0], vsoft_spec[i], &mut vsoft_sl[off],
                            reg, push, target_init, target_rhs,
                        )
                    } else {
                        (
                            boxes_sl[off][0].linearize(v, vmin, vmax, mv, push, target_init, target_rhs),
                            VoltageSoftStep::default(),
                            normal(v, vmin, vmax, mv),
                            0.0,
                        )
                    };
                    let ba = boxes_sl[off][1].linearize(theta, amin, amax, mt, push, target_init, target_rhs);
                    bstep_sl[off] = [bv, ba];
                    vstep_sl[off] = vst;
                    let dv = 2. * (bs * lq - gs * lp);
                    let mut diag = ZERO;
                    diag[0][0] = reg + bv.slope + dv; diag[1][1] = reg + ba.slope;
                    diag[2][2] = -1e-11; diag[3][3] = -1e-11;
                    diag[0][2] = -2. * gs * v; diag[2][0] = diag[0][2];
                    diag[0][3] = 2. * bs * v;  diag[3][0] = diag[0][3];
                    let mut r_i = [-dv * v - bv.base, -ba.base, load[i][0] + gs * v * v, load[i][1] - bs * v * v];
                    let mut st_i = [dv * v + mv, mt];
                    err_l = max_nan(err_l, max_nan(verr, normal(theta, amin, amax, mt)));
                    res_l = max_nan(res_l, vstat);

                    let es = be_ptr[i] as usize;
                    let ee = be_ptr[i + 1] as usize;
                    for p in es..ee {
                        let code = be_idx[p];
                        let e = (code >> 1) as usize;
                        let bo = &branch_out[e];
                        if (code & 1) == 0 {
                            err_l = max_nan(err_l, bo.err);
                            angv_l = max_nan(angv_l, bo.angle_viol);
                            res_l = max_nan(res_l, bo.soft_stat);
                            st_i[0] += bo.stat_a[0]; st_i[1] += bo.stat_a[1];
                            for u in 0..4 { r_i[u] += bo.rhs_a[u]; }
                            diag[0][0] += bo.diag_a[0]; diag[0][1] += bo.diag_a[1]; diag[1][0] += bo.diag_a[1]; diag[1][1] += bo.diag_a[2];
                            diag[0][2] += bo.diag_a[3]; diag[2][0] += bo.diag_a[3]; diag[1][2] += bo.diag_a[4]; diag[2][1] += bo.diag_a[4];
                            diag[0][3] += bo.diag_a[5]; diag[3][0] += bo.diag_a[5]; diag[1][3] += bo.diag_a[6]; diag[3][1] += bo.diag_a[6];
                        } else {
                            st_i[0] += bo.stat_b[0]; st_i[1] += bo.stat_b[1];
                            for u in 0..4 { r_i[u] += bo.rhs_b[u]; }
                            diag[0][0] += bo.diag_b[0]; diag[0][1] += bo.diag_b[1]; diag[1][0] += bo.diag_b[1]; diag[1][1] += bo.diag_b[2];
                            diag[0][2] += bo.diag_b[3]; diag[2][0] += bo.diag_b[3]; diag[1][2] += bo.diag_b[4]; diag[2][1] += bo.diag_b[4];
                            diag[0][3] += bo.diag_b[5]; diag[3][0] += bo.diag_b[5]; diag[1][3] += bo.diag_b[6]; diag[3][1] += bo.diag_b[6];
                        }
                    }

                    let mut hvdc_rhs_2 = 0.0f64;
                    let mut hvdc_rhs_3 = 0.0f64;
                    if has_hvdc {
                        let hs = bh_ptr[i] as usize;
                        let he = bh_ptr[i + 1] as usize;
                        for p in hs..he {
                            let code = bh_idx[p];
                            let d = (code >> 1) as usize;
                            let ho = &hvdc_out[d];
                            if (code & 1) == 0 {
                                err_l = max_nan(err_l, ho.err);
                                res_l = max_nan(res_l, ho.stat);
                                r_i[2] += ho.p_fr; r_i[3] += ho.q_fr;
                                diag[2][2] += ho.diag_a[0];
                                diag[2][3] += ho.diag_a[1]; diag[3][2] += ho.diag_a[1];
                                diag[3][3] += ho.diag_a[2];
                                hvdc_rhs_2 += ho.rhs_a[0]; hvdc_rhs_3 += ho.rhs_a[1];
                            } else {
                                r_i[2] += ho.p_to; r_i[3] += ho.q_to;
                                diag[2][2] += ho.diag_b[0];
                                diag[2][3] += ho.diag_b[1]; diag[3][2] += ho.diag_b[1];
                                diag[3][3] += ho.diag_b[2];
                                hvdc_rhs_2 += ho.rhs_b[0]; hvdc_rhs_3 += ho.rhs_b[1];
                            }
                        }
                    }

                    let st_max = max_nan(st_i[0].abs(), st_i[1].abs());
                    err_l = max_nan(err_l, st_max);
                    res_l = max_nan(res_l, st_max);
                    r_i[2] = -r_i[2]; r_i[3] = -r_i[3];

                    let gs_p = bg_ptr[i] as usize;
                    let ge_p = bg_ptr[i + 1] as usize;
                    let mut sum_r0 = 0.0f64;
                    let mut sum_r1 = 0.0f64;
                    for p in gs_p..ge_p {
                        let g = bg_idx[p] as usize;
                        let spec = gen_spec[g];
                        let xg = gen[g];
                        let gpair = unsafe { &mut *(gens_p_ptr as *mut [Pair; 2]).add(g) };
                        let gstep = unsafe { &mut *(gen_step_ptr as *mut [GeneratorStep; 2]).add(g) };
                        for u in 0..2 {
                            let lo = spec[1 + 2 * u]; let hi = spec[2 + 2 * u];
                            let bound = gpair[u].linearize(xg[u], lo, hi, xg[u + 2], push, target_init, target_rhs);
                            let (c2, c1) = if u == 0 { (2. * spec[5], spec[6]) } else { (0., 0.) };
                            let grad = c2 * xg[u] + c1 + bus[i][2 + u];
                            let gstat = (grad + xg[u + 2]).abs();
                            err_l = max_nan(err_l, max_nan(normal(xg[u], lo, hi, xg[u + 2]), gstat));
                            res_l = max_nan(res_l, gstat);
                            let inv = (c2 + reg + bound.slope).recip();
                            let r = -(grad + bound.base) * inv;
                            gstep[u] = GeneratorStep { r, inv, bound };
                            r_i[u + 2] += xg[u];
                            diag[u + 2][u + 2] -= inv;
                            if u == 0 { sum_r0 += r; } else { sum_r1 += r; }
                        }
                    }
                    if has_pqsoft {
                        let pq_st = unsafe { &mut *(pq_state_ptr as *mut [BusPqChannelState; 2]).add(i) };
                        let pq_sp = unsafe { &mut *(pq_step_ptr as *mut [BusPqChannelStep; 2]).add(i) };
                        for u in 0..2 {
                            let ch_spec = pq_spec[i][u];
                            if ch_spec.enabled {
                                let (h_sum, s_net, r_net_rhs, stp, perr, pstat) = linearize_bus_pq_channel(
                                    bus[i][2 + u], ch_spec, &mut pq_st[u], reg, push, target_init, target_rhs,
                                );
                                pq_sp[u] = stp;
                                r_i[u + 2] += s_net;
                                diag[u + 2][u + 2] -= h_sum;
                                if u == 0 { sum_r0 += r_net_rhs; } else { sum_r1 += r_net_rhs; }
                                err_l = max_nan(err_l, perr);
                                res_l = max_nan(res_l, pstat);
                            }
                        }
                    }
                    let pb_max = max_nan(r_i[2].abs(), r_i[3].abs());
                    err_l = max_nan(err_l, pb_max);
                    res_l = max_nan(res_l, pb_max);
                    r_i[2] = -r_i[2] - sum_r0 + hvdc_rhs_2;
                    r_i[3] = -r_i[3] - sum_r1 + hvdc_rhs_3;
                    od_sl[off] = diag;
                    md_l = md_l
                        .max(diag[0][0].abs())
                        .max(diag[1][1].abs())
                        .max(diag[2][2].abs())
                        .max(diag[3][3].abs());
                    rhs_sl[off] = r_i;
                    stat_sl[off] = st_i;
                }
                unsafe { *(p_ptr as *mut (f64, f64, f64, f64)).add(tid) = (err_l, angv_l, md_l, res_l); }
            });

            let mut err = 0.0f64;
            let mut angle_viol = 0.0f64;
            let mut max_diag = 0.0f64;
            let mut eq_stat_res = 0.0f64;
            for t in 0..nw {
                err = max_nan(err, partials[t].0);
                angle_viol = max_nan(angle_viol, partials[t].1);
                max_diag = max_diag.max(partials[t].2);
                eq_stat_res = max_nan(eq_stat_res, partials[t].3);
            }
            self.plan.max_diag_val = max_diag;
            return (err, angle_viol, eq_stat_res);
        }

        // Sequential path for small grids or single-threaded execution
        self.plan.max_diag_val = 0.0;
        self.plan.orig_off.fill(ZERO);
        let mut err = 0.0_f64;
        let mut angle_viol = 0.0_f64;
        let mut eq_stat_res = 0.0_f64;
        let has_vsoft = self.has_soft_voltage;

        for i in 0..n {
            let [v, theta, lp, lq, mv, mt] = bus[i];
            let [gs, bs, vmin, vmax, amin, amax] = self.buses[i];
            let (bv, vst, verr, vstat) = if has_vsoft {
                linearize_bus_vm(
                    v, vmin, vmax, mv, &mut self.path.boxes[i][0], self.voltage_soft_spec[i], &mut self.path.bus_vsoft[i],
                    reg, push, target_init, target_rhs,
                )
            } else {
                (
                    self.path.boxes[i][0].linearize(v, vmin, vmax, mv, push, target_init, target_rhs),
                    VoltageSoftStep::default(),
                    normal(v, vmin, vmax, mv),
                    0.0,
                )
            };
            let ba = self.path.boxes[i][1].linearize(theta, amin, amax, mt, push, target_init, target_rhs);
            self.box_step[i] = [bv, ba];
            self.vsoft_step[i] = vst;
            let dv = 2. * (bs * lq - gs * lp);
            let mut diag = ZERO;
            diag[0][0] = reg + bv.slope + dv; diag[1][1] = reg + ba.slope;
            diag[2][2] = -1e-11; diag[3][3] = -1e-11;
            diag[0][2] = -2. * gs * v; diag[2][0] = diag[0][2];
            diag[0][3] = 2. * bs * v;  diag[3][0] = diag[0][3];
            self.plan.orig_diag[i] = diag;
            self.plan.rhs[i] = [-dv * v - bv.base, -ba.base, load[i][0] + gs * v * v, load[i][1] - bs * v * v];
            self.stationarity[i] = [dv * v + mv, mt];
            err = max_nan(err, max_nan(verr, normal(theta, amin, amax, mt)));
            eq_stat_res = max_nan(eq_stat_res, vstat);
        }

        self.assemble_branches_seq(bus, reg, target_init, target_rhs, thermal_cap, &mut err, &mut angle_viol, &mut eq_stat_res);

        if has_hvdc {
            for d in 0..self.hvdc.len() {
                let sp = self.hvdc[d];
                let ba = bus[sp.a];
                let bb = bus[sp.b];
                let oi = self.hvdc_orig[d] as usize;
                let (ho, hs) = compute_hvdc(
                    self.hvdc_flip[d] != 0,
                    &sp,
                    ba[2], ba[3], bb[2], bb[3],
                    hvdc_io[d],
                    &mut self.path.hvdc[d],
                    reg, push, target_init, target_rhs,
                    &mut self.plan.orig_off[oi],
                );
                self.hvdc_out[d] = ho;
                self.hvdc_step[d] = hs;
                err = max_nan(err, ho.err);
                eq_stat_res = max_nan(eq_stat_res, ho.stat);
                let plan = &mut self.plan;
                plan.rhs[sp.a][2] += ho.p_fr;
                plan.rhs[sp.a][3] += ho.q_fr;
                plan.rhs[sp.b][2] += ho.p_to;
                plan.rhs[sp.b][3] += ho.q_to;
                let da = &mut plan.orig_diag[sp.a];
                da[2][2] += ho.diag_a[0];
                da[2][3] += ho.diag_a[1]; da[3][2] += ho.diag_a[1];
                da[3][3] += ho.diag_a[2];
                let db = &mut plan.orig_diag[sp.b];
                db[2][2] += ho.diag_b[0];
                db[2][3] += ho.diag_b[1]; db[3][2] += ho.diag_b[1];
                db[3][3] += ho.diag_b[2];
            }
        }

        let plan = &mut self.plan;
        for (i, stat) in self.stationarity.iter().enumerate() {
            let st_max = max_nan(stat[0].abs(), stat[1].abs());
            err = max_nan(err, st_max);
            eq_stat_res = max_nan(eq_stat_res, st_max);
            plan.rhs[i][2] = -plan.rhs[i][2]; plan.rhs[i][3] = -plan.rhs[i][3];
        }
        for (g, x) in gen.iter().enumerate() {
            let spec = self.gen[g];
            let i = spec[0] as usize;
            for u in 0..2 {
                let lo = spec[1 + 2 * u]; let hi = spec[2 + 2 * u];
                let bound = self.path.generators[g][u].linearize(x[u], lo, hi, x[u + 2], push, target_init, target_rhs);
                let (c2, c1) = if u == 0 { (2. * spec[5], spec[6]) } else { (0., 0.) };
                let grad = c2 * x[u] + c1 + bus[i][2 + u];
                let gstat = (grad + x[u + 2]).abs();
                err = max_nan(err, max_nan(normal(x[u], lo, hi, x[u + 2]), gstat));
                eq_stat_res = max_nan(eq_stat_res, gstat);
                let inv = (c2 + reg + bound.slope).recip();
                let r = -(grad + bound.base) * inv;
                self.gen_step[g][u] = GeneratorStep { r, inv, bound };
                plan.rhs[i][u + 2] += x[u];
                plan.orig_diag[i][u + 2][u + 2] -= inv;
            }
        }
        if has_pqsoft {
            for i in 0..n {
                for u in 0..2 {
                    let ch_spec = self.bus_pq_spec[i][u];
                    if ch_spec.enabled {
                        let (h_sum, s_net, r_net_rhs, stp, perr, pstat) = linearize_bus_pq_channel(
                            bus[i][2 + u], ch_spec, &mut self.path.bus_pq[i][u], reg, push, target_init, target_rhs,
                        );
                        self.pq_step[i][u] = stp;
                        plan.rhs[i][u + 2] += s_net;
                        plan.orig_diag[i][u + 2][u + 2] -= h_sum;
                        err = max_nan(err, perr);
                        eq_stat_res = max_nan(eq_stat_res, pstat);
                        // Store r_net_rhs temporarily in stationarity? No, compute cleanly after Flip #2 below!
                        // Reuse r_net_rhs by storing directly in pq_out? Wait: we only need it right after Flip #2:
                        let _ = r_net_rhs;
                    }
                }
            }
        }
        for row in &mut plan.rhs {
            let pb_max = max_nan(row[2].abs(), row[3].abs());
            err = max_nan(err, pb_max);
            eq_stat_res = max_nan(eq_stat_res, pb_max);
            row[2] = -row[2]; row[3] = -row[3];
        }
        for (g, step) in self.gen_step.iter().enumerate() {
            let i = self.gen[g][0] as usize;
            for u in 0..2 { plan.rhs[i][u + 2] -= step[u].r; }
        }
        if has_pqsoft {
            for i in 0..n {
                for u in 0..2 {
                    let ch_spec = self.bus_pq_spec[i][u];
                    if ch_spec.enabled {
                        let stp = &self.pq_step[i][u];
                        let st = &self.path.bus_pq[i][u];
                        let mut r_net = (stp.r_p1_0 + stp.r_p2_0) - (stp.r_m1_0 + stp.r_m2_0);
                        if target_rhs != 0.0 {
                            let dt = [target_rhs; 3];
                            r_net -= stp.delta_rhs(st, ch_spec.w1, dt, dt);
                        }
                        plan.rhs[i][u + 2] -= r_net;
                    }
                }
            }
        }
        if has_hvdc {
            for d in 0..self.hvdc.len() {
                let sp = &self.hvdc[d];
                let ho = &self.hvdc_out[d];
                plan.rhs[sp.a][2] += ho.rhs_a[0];
                plan.rhs[sp.a][3] += ho.rhs_a[1];
                plan.rhs[sp.b][2] += ho.rhs_b[0];
                plan.rhs[sp.b][3] += ho.rhs_b[1];
            }
        }
        let mut max_diag = 0.0_f64;
        for d in &plan.orig_diag {
            max_diag = max_diag
                .max(d[0][0].abs())
                .max(d[1][1].abs())
                .max(d[2][2].abs())
                .max(d[3][3].abs());
        }
        plan.max_diag_val = max_diag;
        (err, angle_viol, eq_stat_res)
    }

    fn assemble_branches_seq(
        &mut self, bus: &[[f64; 6]], reg: f64, target_init: f64, target_rhs: f64, thermal_cap: f64,
        err: &mut f64, angle_viol: &mut f64, eq_stat_res: &mut f64,
    ) {
        let m = self.ends.len();
        let has_angle = !self.angles.is_empty();
        let push = self.path.push;
        let mut e = 0usize;
        while e < m {
            let chunk = (m - e).min(8);
            let mut dx = [0.0f64; 8];
            for j in 0..chunk { let [a, b] = self.ends[e + j]; dx[j] = bus[a][1] - bus[b][1]; }
            let (sv, cv) = sincos_batch8(dx);
            for j in 0..chunk {
                let idx = e + j;
                let [a, b] = self.ends[idx];
                let ba = bus[a]; let bb = bus[b];
                let a_opt = if has_angle { Some(&mut self.angles[idx]) } else { None };
                let oe = self.plan.sym.branch_orig[idx] as usize;
                let (bo, ts, tss) = compute_branch(
                    self.plan.sym.branch_flip[idx] != 0,
                    ba[0], ba[1], ba[2], ba[3], bb[0], bb[1], bb[2], bb[3],
                    sv[j], cv[j], &self.lines[idx], self.terminal_limits.as_ref().map(|v| &v[idx]),
                    self.thermal_sorted[idx], has_angle, a_opt,
                    &mut self.path.lines[idx], self.thermal_soft_spec[idx], &mut self.path.line_soft[idx],
                    reg, push, target_init, target_rhs, thermal_cap,
                    &mut self.plan.orig_off[oe],
                );
                self.thermal_step[idx] = ts;
                if self.has_soft_thermal {
                    self.thermal_soft_step[idx] = tss;
                }
                *err = max_nan(*err, bo.err);
                *angle_viol = max_nan(*angle_viol, bo.angle_viol);
                *eq_stat_res = max_nan(*eq_stat_res, bo.soft_stat);
                self.stationarity[a][0] += bo.stat_a[0]; self.stationarity[a][1] += bo.stat_a[1];
                self.stationarity[b][0] += bo.stat_b[0]; self.stationarity[b][1] += bo.stat_b[1];
                let plan = &mut self.plan;
                for u in 0..4 { plan.rhs[a][u] += bo.rhs_a[u]; plan.rhs[b][u] += bo.rhs_b[u]; }
                let da = &mut plan.orig_diag[a];
                da[0][0] += bo.diag_a[0]; da[0][1] += bo.diag_a[1]; da[1][0] += bo.diag_a[1]; da[1][1] += bo.diag_a[2];
                da[0][2] += bo.diag_a[3]; da[2][0] += bo.diag_a[3]; da[1][2] += bo.diag_a[4]; da[2][1] += bo.diag_a[4];
                da[0][3] += bo.diag_a[5]; da[3][0] += bo.diag_a[5]; da[1][3] += bo.diag_a[6]; da[3][1] += bo.diag_a[6];
                let db = &mut plan.orig_diag[b];
                db[0][0] += bo.diag_b[0]; db[0][1] += bo.diag_b[1]; db[1][0] += bo.diag_b[1]; db[1][1] += bo.diag_b[2];
                db[0][2] += bo.diag_b[3]; db[2][0] += bo.diag_b[3]; db[1][2] += bo.diag_b[4]; db[2][1] += bo.diag_b[4];
                db[0][3] += bo.diag_b[5]; db[3][0] += bo.diag_b[5]; db[1][3] += bo.diag_b[6]; db[3][1] += bo.diag_b[6];
            }
            e += chunk;
        }
    }

    fn eval_directions_const_tau(&mut self, dx: &[V], tau_base: f64, frac: f64) -> [f64; 2] {
        let n = self.buses.len();
        let ng = self.gen.len();
        let m = self.ends.len();
        let na = self.angles.len();
        let nw_cfg = self.plan.n_threads;
        let has_vsoft = self.has_soft_voltage;
        let has_tsoft = self.has_soft_thermal;
        let has_pqsoft = self.has_soft_bus_pq;
        let has_hvdc = self.has_hvdc;

        if m >= 12_000 && nw_cfg > 1 {
            if let Some(pool) = get_pool(nw_cfg) {
                let nw = nw_cfg.min(16);
                let mut partials = [[1.0f64; 2]; 16];
                let p_ptr = partials.as_mut_ptr() as usize;
                let boxes_ptr = self.path.boxes.as_mut_ptr() as usize;
                let vsoft_ptr = self.path.bus_vsoft.as_mut_ptr() as usize;
                let pq_state_ptr = self.path.bus_pq.as_mut_ptr() as usize;
                let gens_ptr = self.path.generators.as_mut_ptr() as usize;
                let lines_p_ptr = self.path.lines.as_mut_ptr() as usize;
                let lsoft_ptr = self.path.line_soft.as_mut_ptr() as usize;
                let ang_ptr = self.angles.as_mut_ptr() as usize;
                let vsoft_spec = &self.voltage_soft_spec;
                let vsoft_step = &self.vsoft_step;
                let pq_spec = &self.bus_pq_spec;
                let pq_step = &self.pq_step;
                let tsoft_spec = &self.thermal_soft_spec;
                let gen_bus = &self.gen_bus;
                let gen_step = &self.gen_step;
                let has_rate = &self.line_has_rate;
                let all_rated = self.all_lines_rated;
                let ends = &self.ends;
                let thermal_step = &self.thermal_step;
                let thermal_soft_step = &self.thermal_soft_step;
                let tau_s = [tau_base; 3];
                pool.run(nw, |tid, n_w| {
                    let mut st = [1.0f64, 1.0f64];
                    let i0 = n * tid / n_w; let i1 = n * (tid + 1) / n_w;
                    let boxes_sl = unsafe { slice::from_raw_parts_mut((boxes_ptr as *mut [Pair; 2]).add(i0), i1 - i0) };
                    let vsoft_sl = unsafe { slice::from_raw_parts_mut((vsoft_ptr as *mut VoltageSoftState).add(i0), i1 - i0) };
                    for (off, pairs) in boxes_sl.iter_mut().enumerate() {
                        let i = i0 + off;
                        if has_vsoft && vsoft_spec[i].enabled {
                            let d = dx[i][0];
                            let w1 = vsoft_spec[i].w1;
                            vsoft_step[i].lo.eval_dir(-d, &mut pairs[0].lo, &mut vsoft_sl[off].lo, w1, tau_base, tau_s, frac, &mut st);
                            vsoft_step[i].hi.eval_dir(d, &mut pairs[0].hi, &mut vsoft_sl[off].hi, w1, tau_base, tau_s, frac, &mut st);
                        } else if pairs[0].hi.slack > 0. {
                            let d = dx[i][0];
                            pairs[0].lo.direction(-d, tau_base, frac, &mut st);
                            pairs[0].hi.direction(d, tau_base, frac, &mut st);
                        }
                        if pairs[1].hi.slack > 0. {
                            let d = dx[i][1];
                            pairs[1].lo.direction(-d, tau_base, frac, &mut st);
                            pairs[1].hi.direction(d, tau_base, frac, &mut st);
                        }
                        if has_pqsoft {
                            let pq_st = unsafe { &mut *(pq_state_ptr as *mut [BusPqChannelState; 2]).add(i) };
                            for u in 0..2 {
                                if pq_spec[i][u].enabled {
                                    pq_step[i][u].eval_dir(dx[i][2 + u], &mut pq_st[u], pq_spec[i][u].w1, tau_s, tau_s, frac, &mut st);
                                }
                            }
                        }
                    }
                    let g0 = ng * tid / n_w; let g1 = ng * (tid + 1) / n_w;
                    let gens_sl = unsafe { slice::from_raw_parts_mut((gens_ptr as *mut [Pair; 2]).add(g0), g1 - g0) };
                    for (off, pairs) in gens_sl.iter_mut().enumerate() {
                        let g = g0 + off;
                        let i = gen_bus[g] as usize;
                        for j in 0..2 {
                            if pairs[j].hi.slack > 0. {
                                let s = gen_step[g][j];
                                let d = s.r - s.inv * dx[i][j + 2];
                                pairs[j].lo.direction(-d, tau_base, frac, &mut st);
                                pairs[j].hi.direction(d, tau_base, frac, &mut st);
                            }
                        }
                    }
                    let e0 = m * tid / n_w; let e1 = m * (tid + 1) / n_w;
                    let lp_sl = unsafe { slice::from_raw_parts_mut((lines_p_ptr as *mut [Interior; 2]).add(e0), e1 - e0) };
                    let ls_sl = unsafe { slice::from_raw_parts_mut((lsoft_ptr as *mut ThermalSoftState).add(e0), e1 - e0) };
                    for (off, pair) in lp_sl.iter_mut().enumerate() {
                        let e = e0 + off;
                        if !all_rated && has_rate[e] == 0 { continue; }
                        let [a, b] = ends[e];
                        let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
                        let ts = &thermal_step[e];
                        if has_tsoft && thermal_soft_step[e].active {
                            thermal_soft_step[e].eval_soft_dir(ts, dx_ab, pair, &mut ls_sl[off], tsoft_spec[e].w1, [tau_base, tau_base], tau_s, frac, &mut st);
                        } else {
                            let jdx0 = dot4(ts.jac[0], dx_ab);
                            let jdx1 = dot4(ts.jac[1], dx_ab);
                            let q0 = (tau_base - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                            let q1 = (tau_base - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                            let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                            let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                            pair[0].ds = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                            pair[1].ds = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                            pair[0].dz = dz0; pair[1].dz = dz1;
                            if pair[0].ds < 0. { st[0] = st[0].min(-frac * pair[0].slack / pair[0].ds); }
                            if pair[0].dz < 0. { st[1] = st[1].min(-frac * pair[0].z / pair[0].dz); }
                            if pair[1].ds < 0. { st[0] = st[0].min(-frac * pair[1].slack / pair[1].ds); }
                            if pair[1].dz < 0. { st[1] = st[1].min(-frac * pair[1].z / pair[1].dz); }
                        }
                    }
                    if na > 0 {
                        let a0 = na * tid / n_w; let a1 = na * (tid + 1) / n_w;
                        let ang_sl = unsafe { slice::from_raw_parts_mut((ang_ptr as *mut ([f64; 3], Pair)).add(a0), a1 - a0) };
                        for (off, (row, pair)) in ang_sl.iter_mut().enumerate() {
                            let e = a0 + off;
                            if pair.hi.slack > 0. {
                                let [a, b] = ends[e];
                                let d = dx[a][1] - dx[b][1];
                                let eps = Pair::angle_eps(row[0], row[1]);
                                let t_lo = tau_base.max(eps * pair.lo.z);
                                let t_hi = tau_base.max(eps * pair.hi.z);
                                pair.lo.direction(-d, t_lo, frac, &mut st);
                                pair.hi.direction(d, t_hi, frac, &mut st);
                            }
                        }
                    }
                    unsafe { *(p_ptr as *mut [f64; 2]).add(tid) = st; }
                });
                let mut step = [1.0f64, 1.0];
                for t in 0..nw {
                    step[0] = step[0].min(partials[t][0]);
                    step[1] = step[1].min(partials[t][1]);
                }
                if has_hvdc {
                    let t_box = [[tau_base; 2]; 4];
                    let t_conv = [tau_base; 2];
                    for d in 0..self.hvdc.len() {
                        let sp = &self.hvdc[d];
                        let dl_ab = [dx[sp.a][2], dx[sp.a][3], dx[sp.b][2], dx[sp.b][3]];
                        self.hvdc_step[d].eval_dir(sp, dl_ab, &mut self.path.hvdc[d], t_box, t_conv, frac, &mut step);
                    }
                }
                return step;
            }
        }

        let mut step = [1.0, 1.0];
        let tau_s = [tau_base; 3];
        let path = &mut self.path;
        for (i, pairs) in path.boxes.iter_mut().enumerate() {
            if has_vsoft && self.voltage_soft_spec[i].enabled {
                let d = dx[i][0];
                let w1 = self.voltage_soft_spec[i].w1;
                self.vsoft_step[i].lo.eval_dir(-d, &mut pairs[0].lo, &mut path.bus_vsoft[i].lo, w1, tau_base, tau_s, frac, &mut step);
                self.vsoft_step[i].hi.eval_dir(d, &mut pairs[0].hi, &mut path.bus_vsoft[i].hi, w1, tau_base, tau_s, frac, &mut step);
            } else if pairs[0].hi.slack > 0. {
                let d = dx[i][0];
                pairs[0].lo.direction(-d, tau_base, frac, &mut step);
                pairs[0].hi.direction(d, tau_base, frac, &mut step);
            }
            if pairs[1].hi.slack > 0. {
                let d = dx[i][1];
                pairs[1].lo.direction(-d, tau_base, frac, &mut step);
                pairs[1].hi.direction(d, tau_base, frac, &mut step);
            }
            if has_pqsoft {
                for u in 0..2 {
                    if self.bus_pq_spec[i][u].enabled {
                        self.pq_step[i][u].eval_dir(dx[i][2 + u], &mut path.bus_pq[i][u], self.bus_pq_spec[i][u].w1, tau_s, tau_s, frac, &mut step);
                    }
                }
            }
        }
        for (g, pairs) in path.generators.iter_mut().enumerate() {
            let i = self.gen[g][0] as usize;
            for j in 0..2 {
                if pairs[j].hi.slack > 0. {
                    let s = self.gen_step[g][j];
                    let d = s.r - s.inv * dx[i][j + 2];
                    pairs[j].lo.direction(-d, tau_base, frac, &mut step);
                    pairs[j].hi.direction(d, tau_base, frac, &mut step);
                }
            }
        }
        if has_hvdc {
            let t_box = [[tau_base; 2]; 4];
            let t_conv = [tau_base; 2];
            for d in 0..self.hvdc.len() {
                let sp = &self.hvdc[d];
                let dl_ab = [dx[sp.a][2], dx[sp.a][3], dx[sp.b][2], dx[sp.b][3]];
                self.hvdc_step[d].eval_dir(sp, dl_ab, &mut path.hvdc[d], t_box, t_conv, frac, &mut step);
            }
        }
        for (e, pair) in path.lines.iter_mut().enumerate() {
            if !self.lines[e][8].is_finite() { continue; }
            let [a, b] = self.ends[e];
            let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
            let ts = &self.thermal_step[e];
            if has_tsoft && self.thermal_soft_step[e].active {
                self.thermal_soft_step[e].eval_soft_dir(ts, dx_ab, pair, &mut path.line_soft[e], self.thermal_soft_spec[e].w1, [tau_base, tau_base], tau_s, frac, &mut step);
            } else {
                let jdx0 = dot4(ts.jac[0], dx_ab);
                let jdx1 = dot4(ts.jac[1], dx_ab);
                let q0 = (tau_base - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                let q1 = (tau_base - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                pair[0].ds = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                pair[1].ds = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                pair[0].dz = dz0; pair[1].dz = dz1;
                for j in 0..2 {
                    if pair[j].ds < 0. { step[0] = step[0].min(-frac * pair[j].slack / pair[j].ds); }
                    if pair[j].dz < 0. { step[1] = step[1].min(-frac * pair[j].z / pair[j].dz); }
                }
            }
        }
        for (e, (row, pair)) in self.angles.iter_mut().enumerate() {
            if pair.hi.slack > 0. {
                let [a, b] = self.ends[e];
                let d = dx[a][1] - dx[b][1];
                let eps = Pair::angle_eps(row[0], row[1]);
                let t_lo = tau_base.max(eps * pair.lo.z);
                let t_hi = tau_base.max(eps * pair.hi.z);
                pair.lo.direction(-d, t_lo, frac, &mut step);
                pair.hi.direction(d, t_hi, frac, &mut step);
            }
        }
        step
    }

    fn eval_directions(
        &mut self,
        dx: &[V],
        tau_box: &[[[f64; 2]; 2]],
        tau_vsoft: &[[[f64; 3]; 2]],
        tau_pq: &[[[[f64; 3]; 2]; 2]],
        tau_hvdc: &[[[f64; 2]; 4]],
        tau_hvdc_conv: &[[f64; 2]],
        tau_gen: &[[[f64; 2]; 2]],
        tau_line: &[[f64; 2]],
        tau_tsoft: &[[f64; 3]],
        tau_ang: &[[f64; 2]],
        gen_db: &[[f64; 2]],
        frac: f64,
    ) -> [f64; 2] {
        let n = self.buses.len();
        let ng = self.gen.len();
        let m = self.ends.len();
        let na = self.angles.len();
        let nw_cfg = self.plan.n_threads;
        let has_vsoft = self.has_soft_voltage;
        let has_tsoft = self.has_soft_thermal;
        let has_pqsoft = self.has_soft_bus_pq;
        let has_hvdc = self.has_hvdc;

        if m >= 12_000 && nw_cfg > 1 {
            if let Some(pool) = get_pool(nw_cfg) {
                let nw = nw_cfg.min(16);
                let mut partials = [[1.0f64; 2]; 16];
                let p_ptr = partials.as_mut_ptr() as usize;
                let boxes_ptr = self.path.boxes.as_mut_ptr() as usize;
                let vsoft_ptr = self.path.bus_vsoft.as_mut_ptr() as usize;
                let pq_state_ptr = self.path.bus_pq.as_mut_ptr() as usize;
                let gens_ptr = self.path.generators.as_mut_ptr() as usize;
                let lines_p_ptr = self.path.lines.as_mut_ptr() as usize;
                let lsoft_ptr = self.path.line_soft.as_mut_ptr() as usize;
                let ang_ptr = self.angles.as_mut_ptr() as usize;
                let vsoft_spec = &self.voltage_soft_spec;
                let vsoft_step = &self.vsoft_step;
                let pq_spec = &self.bus_pq_spec;
                let pq_step = &self.pq_step;
                let tsoft_spec = &self.thermal_soft_spec;
                let gen_bus = &self.gen_bus;
                let gen_step = &self.gen_step;
                let has_rate = &self.line_has_rate;
                let all_rated = self.all_lines_rated;
                let ends = &self.ends;
                let thermal_step = &self.thermal_step;
                let thermal_soft_step = &self.thermal_soft_step;
                pool.run(nw, |tid, n_w| {
                    let mut st = [1.0f64, 1.0f64];
                    let i0 = n * tid / n_w; let i1 = n * (tid + 1) / n_w;
                    let boxes_sl = unsafe { slice::from_raw_parts_mut((boxes_ptr as *mut [Pair; 2]).add(i0), i1 - i0) };
                    let vsoft_sl = unsafe { slice::from_raw_parts_mut((vsoft_ptr as *mut VoltageSoftState).add(i0), i1 - i0) };
                    for (off, pairs) in boxes_sl.iter_mut().enumerate() {
                        let i = i0 + off;
                        if has_vsoft && vsoft_spec[i].enabled {
                            let d = dx[i][0];
                            let w1 = vsoft_spec[i].w1;
                            vsoft_step[i].lo.eval_dir(-d, &mut pairs[0].lo, &mut vsoft_sl[off].lo, w1, tau_box[i][0][0], tau_vsoft[i][0], frac, &mut st);
                            vsoft_step[i].hi.eval_dir(d, &mut pairs[0].hi, &mut vsoft_sl[off].hi, w1, tau_box[i][0][1], tau_vsoft[i][1], frac, &mut st);
                        } else if pairs[0].hi.slack > 0. {
                            let d = dx[i][0];
                            pairs[0].lo.direction(-d, tau_box[i][0][0], frac, &mut st);
                            pairs[0].hi.direction(d, tau_box[i][0][1], frac, &mut st);
                        }
                        if pairs[1].hi.slack > 0. {
                            let d = dx[i][1];
                            pairs[1].lo.direction(-d, tau_box[i][1][0], frac, &mut st);
                            pairs[1].hi.direction(d, tau_box[i][1][1], frac, &mut st);
                        }
                        if has_pqsoft {
                            let pq_st = unsafe { &mut *(pq_state_ptr as *mut [BusPqChannelState; 2]).add(i) };
                            for u in 0..2 {
                                if pq_spec[i][u].enabled {
                                    pq_step[i][u].eval_dir(dx[i][2 + u], &mut pq_st[u], pq_spec[i][u].w1, tau_pq[i][u][0], tau_pq[i][u][1], frac, &mut st);
                                }
                            }
                        }
                    }
                    let g0 = ng * tid / n_w; let g1 = ng * (tid + 1) / n_w;
                    let gens_sl = unsafe { slice::from_raw_parts_mut((gens_ptr as *mut [Pair; 2]).add(g0), g1 - g0) };
                    for (off, pairs) in gens_sl.iter_mut().enumerate() {
                        let g = g0 + off;
                        let i = gen_bus[g] as usize;
                        for j in 0..2 {
                            if pairs[j].hi.slack > 0. {
                                let s = gen_step[g][j];
                                let d = (s.r - s.inv * gen_db[g][j]) - s.inv * dx[i][j + 2];
                                pairs[j].lo.direction(-d, tau_gen[g][j][0], frac, &mut st);
                                pairs[j].hi.direction(d, tau_gen[g][j][1], frac, &mut st);
                            }
                        }
                    }
                    let e0 = m * tid / n_w; let e1 = m * (tid + 1) / n_w;
                    let lp_sl = unsafe { slice::from_raw_parts_mut((lines_p_ptr as *mut [Interior; 2]).add(e0), e1 - e0) };
                    let ls_sl = unsafe { slice::from_raw_parts_mut((lsoft_ptr as *mut ThermalSoftState).add(e0), e1 - e0) };
                    for (off, pair) in lp_sl.iter_mut().enumerate() {
                        let e = e0 + off;
                        if !all_rated && has_rate[e] == 0 { continue; }
                        let [a, b] = ends[e];
                        let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
                        let ts = &thermal_step[e];
                        if has_tsoft && thermal_soft_step[e].active {
                            thermal_soft_step[e].eval_soft_dir(ts, dx_ab, pair, &mut ls_sl[off], tsoft_spec[e].w1, tau_line[e], tau_tsoft[e], frac, &mut st);
                        } else {
                            let jdx0 = dot4(ts.jac[0], dx_ab);
                            let jdx1 = dot4(ts.jac[1], dx_ab);
                            let q0 = (tau_line[e][0] - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                            let q1 = (tau_line[e][1] - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                            let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                            let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                            pair[0].ds = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                            pair[1].ds = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                            pair[0].dz = dz0; pair[1].dz = dz1;
                            if pair[0].ds < 0. { st[0] = st[0].min(-frac * pair[0].slack / pair[0].ds); }
                            if pair[0].dz < 0. { st[1] = st[1].min(-frac * pair[0].z / pair[0].dz); }
                            if pair[1].ds < 0. { st[0] = st[0].min(-frac * pair[1].slack / pair[1].ds); }
                            if pair[1].dz < 0. { st[1] = st[1].min(-frac * pair[1].z / pair[1].dz); }
                        }
                    }
                    if na > 0 {
                        let a0 = na * tid / n_w; let a1 = na * (tid + 1) / n_w;
                        let ang_sl = unsafe { slice::from_raw_parts_mut((ang_ptr as *mut ([f64; 3], Pair)).add(a0), a1 - a0) };
                        for (off, (_row, pair)) in ang_sl.iter_mut().enumerate() {
                            let e = a0 + off;
                            if pair.hi.slack > 0. {
                                let [a, b] = ends[e];
                                let d = dx[a][1] - dx[b][1];
                                pair.lo.direction(-d, tau_ang[e][0], frac, &mut st);
                                pair.hi.direction(d, tau_ang[e][1], frac, &mut st);
                            }
                        }
                    }
                    unsafe { *(p_ptr as *mut [f64; 2]).add(tid) = st; }
                });
                let mut step = [1.0f64, 1.0];
                for t in 0..nw {
                    step[0] = step[0].min(partials[t][0]);
                    step[1] = step[1].min(partials[t][1]);
                }
                if has_hvdc {
                    for d in 0..self.hvdc.len() {
                        let sp = &self.hvdc[d];
                        let dl_ab = [dx[sp.a][2], dx[sp.a][3], dx[sp.b][2], dx[sp.b][3]];
                        self.hvdc_step[d].eval_dir(sp, dl_ab, &mut self.path.hvdc[d], tau_hvdc[d], tau_hvdc_conv[d], frac, &mut step);
                    }
                }
                return step;
            }
        }

        let mut step = [1.0, 1.0];
        let path = &mut self.path;

        for (i, pairs) in path.boxes.iter_mut().enumerate() {
            if has_vsoft && self.voltage_soft_spec[i].enabled {
                let d = dx[i][0];
                let w1 = self.voltage_soft_spec[i].w1;
                self.vsoft_step[i].lo.eval_dir(-d, &mut pairs[0].lo, &mut path.bus_vsoft[i].lo, w1, tau_box[i][0][0], tau_vsoft[i][0], frac, &mut step);
                self.vsoft_step[i].hi.eval_dir(d, &mut pairs[0].hi, &mut path.bus_vsoft[i].hi, w1, tau_box[i][0][1], tau_vsoft[i][1], frac, &mut step);
            } else if pairs[0].hi.slack > 0. {
                let d = dx[i][0];
                pairs[0].lo.direction(-d, tau_box[i][0][0], frac, &mut step);
                pairs[0].hi.direction(d, tau_box[i][0][1], frac, &mut step);
            }
            if pairs[1].hi.slack > 0. {
                let d = dx[i][1];
                pairs[1].lo.direction(-d, tau_box[i][1][0], frac, &mut step);
                pairs[1].hi.direction(d, tau_box[i][1][1], frac, &mut step);
            }
            if has_pqsoft {
                for u in 0..2 {
                    if self.bus_pq_spec[i][u].enabled {
                        self.pq_step[i][u].eval_dir(dx[i][2 + u], &mut path.bus_pq[i][u], self.bus_pq_spec[i][u].w1, tau_pq[i][u][0], tau_pq[i][u][1], frac, &mut step);
                    }
                }
            }
        }
        for (g, pairs) in path.generators.iter_mut().enumerate() {
            let i = self.gen[g][0] as usize;
            for j in 0..2 {
                if pairs[j].hi.slack > 0. {
                    let s = self.gen_step[g][j];
                    let d = (s.r - s.inv * gen_db[g][j]) - s.inv * dx[i][j + 2];
                    pairs[j].lo.direction(-d, tau_gen[g][j][0], frac, &mut step);
                    pairs[j].hi.direction(d, tau_gen[g][j][1], frac, &mut step);
                }
            }
        }
        if has_hvdc {
            for d in 0..self.hvdc.len() {
                let sp = &self.hvdc[d];
                let dl_ab = [dx[sp.a][2], dx[sp.a][3], dx[sp.b][2], dx[sp.b][3]];
                self.hvdc_step[d].eval_dir(sp, dl_ab, &mut path.hvdc[d], tau_hvdc[d], tau_hvdc_conv[d], frac, &mut step);
            }
        }
        for (e, pair) in path.lines.iter_mut().enumerate() {
            if !self.lines[e][8].is_finite() { continue; }
            let [a, b] = self.ends[e];
            let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
            let ts = &self.thermal_step[e];
            if has_tsoft && self.thermal_soft_step[e].active {
                self.thermal_soft_step[e].eval_soft_dir(ts, dx_ab, pair, &mut path.line_soft[e], self.thermal_soft_spec[e].w1, tau_line[e], tau_tsoft[e], frac, &mut step);
            } else {
                let jdx0 = dot4(ts.jac[0], dx_ab);
                let jdx1 = dot4(ts.jac[1], dx_ab);
                let q0 = (tau_line[e][0] - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                let q1 = (tau_line[e][1] - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                pair[0].ds = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                pair[1].ds = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                pair[0].dz = dz0; pair[1].dz = dz1;
                for j in 0..2 {
                    if pair[j].ds < 0. { step[0] = step[0].min(-frac * pair[j].slack / pair[j].ds); }
                    if pair[j].dz < 0. { step[1] = step[1].min(-frac * pair[j].z / pair[j].dz); }
                }
            }
        }
        for (e, (_row, pair)) in self.angles.iter_mut().enumerate() {
            if pair.hi.slack > 0. {
                let [a, b] = self.ends[e];
                let d = dx[a][1] - dx[b][1];
                pair.lo.direction(-d, tau_ang[e][0], frac, &mut step);
                pair.hi.direction(d, tau_ang[e][1], frac, &mut step);
            }
        }
        step
    }

    fn mehrotra_mcc_step<const RECOVERY: bool>(
        &mut self,
        bus: &mut [[f64; 6]],
        gen: &mut [V],
        hvdc_io: &mut [[f64; 6]],
        err: f64,
        res: f64,
        tol: f64,
        check_res: bool,
        last_alpha: f64,
    ) -> Option<(f64, f64, bool)> {
        let n = self.buses.len();
        let ng = self.gen.len();
        let m = self.ends.len();
        let na = self.angles.len();
        let has_ang = na > 0;
        let has_tsoft = self.has_soft_thermal;
        let has_vsoft = self.has_soft_voltage;
        let has_pqsoft = self.has_soft_bus_pq;
        let has_hvdc = self.has_hvdc;
        let nw_cfg = self.plan.n_threads;
        let use_par = m >= 12_000 && nw_cfg > 1;
        let pool_opt = if use_par { get_pool(nw_cfg) } else { None };

        self.dx_cur.copy_from_slice(&self.plan.rhs);

        let mut recompute_adv = false;
        let mut step: [f64; 2];

        let tau_floor = complementarity_floor(tol);

        if RECOVERY {
            // Fused single-backsolve RECOVERY path: target_rhs = self.path.target was already
            // assembled directly in assemble_affine, eliminating cbld and the second backsolve!
            let tau_base = self.path.target.max(tau_floor);
            let mut dx_max = 0.0f64;
            for i in 0..n {
                for j in 0..4 {
                    if !self.dx_cur[i][j].is_finite() { return None; }
                }
                dx_max = dx_max.max(self.dx_cur[i][0].abs()).max(self.dx_cur[i][1].abs());
            }
            // Gated RECOVERY refinement: skip wasted residual checks on well-conditioned steps.
            let need_refine = check_res
                || (self.plan.equilibrated
                    && (err < 1e-2 || dx_max > 2.5 || last_alpha < 0.10 || self.plan.max_diag_val > 1e11));
            if need_refine {
                let mut dx_tmp = std::mem::take(&mut self.dx_cur);
                let rhs_tot = std::mem::take(&mut self.plan.rhs_orig);
                let lin_res = self.plan.refine_solution(&mut dx_tmp, &rhs_tot, err, tol);
                self.dx_cur = dx_tmp;
                self.plan.rhs_orig = rhs_tot;
                if !lin_res.is_finite() || (lin_res > 0.05 * err.max(tol)) {
                    return Some((0.0, 0.0, true));
                }
            }
            let dx_cur = std::mem::take(&mut self.dx_cur);
            step = self.eval_directions_const_tau(&dx_cur, tau_base, 0.995);
            self.dx_cur = dx_cur;
        } else {
            // 1. Single-pass affine predictor + exact 4-term polynomial expansion for mu_aff!
            // Since s + ap_aff*ds >= 0 and z + ad_aff*dz >= 0 for all interior constraints,
            // sum((s+ap*ds)(z+ad*dz)) = P00 + ap*P10 + ad*P01 + ap*ad*P11 (eliminates Pass 2!).
            let mut aff_step = [1.0f64, 1.0];
            let mut p00 = 0.0f64;
            let mut p10 = 0.0f64;
            let mut p01 = 0.0f64;
            let mut p11 = 0.0f64;
            let mut count = 0usize;
            if let Some(pool) = pool_opt {
                let nw = nw_cfg.min(16);
                let mut partials = [([1.0f64; 2], [0.0f64; 4], 0usize); 16];
                let p_ptr = partials.as_mut_ptr() as usize;
                let dx = &self.dx_cur;
                let boxes_ptr = self.path.boxes.as_mut_ptr() as usize;
                let vsoft_ptr = self.path.bus_vsoft.as_mut_ptr() as usize;
                let pq_state_ptr = self.path.bus_pq.as_mut_ptr() as usize;
                let gens_ptr = self.path.generators.as_mut_ptr() as usize;
                let lines_p_ptr = self.path.lines.as_mut_ptr() as usize;
                let lsoft_ptr = self.path.line_soft.as_mut_ptr() as usize;
                let ang_ptr = self.angles.as_mut_ptr() as usize;
                let vsoft_spec = &self.voltage_soft_spec;
                let vsoft_step = &self.vsoft_step;
                let pq_spec = &self.bus_pq_spec;
                let pq_step = &self.pq_step;
                let tsoft_spec = &self.thermal_soft_spec;
                let gen_bus = &self.gen_bus;
                let gen_step = &self.gen_step;
                let has_rate = &self.line_has_rate;
                let all_rated = self.all_lines_rated;
                let ends = &self.ends;
                let thermal_step = &self.thermal_step;
                let thermal_soft_step = &self.thermal_soft_step;
                pool.run(nw, |tid, n_w| {
                    let mut st = [1.0f64, 1.0f64];
                    let mut q00 = 0.0f64; let mut q10 = 0.0f64;
                    let mut q01 = 0.0f64; let mut q11 = 0.0f64;
                    let mut cnt = 0usize;
                    let i0 = n * tid / n_w; let i1 = n * (tid + 1) / n_w;
                    let boxes_sl = unsafe { slice::from_raw_parts_mut((boxes_ptr as *mut [Pair; 2]).add(i0), i1 - i0) };
                    let vsoft_sl = unsafe { slice::from_raw_parts_mut((vsoft_ptr as *mut VoltageSoftState).add(i0), i1 - i0) };
                    for (off, pairs) in boxes_sl.iter_mut().enumerate() {
                        let i = i0 + off;
                        if has_vsoft && vsoft_spec[i].enabled {
                            let d = dx[i][0];
                            let w1 = vsoft_spec[i].w1;
                            let (ql, cl) = vsoft_step[i].lo.eval_dir(-d, &mut pairs[0].lo, &mut vsoft_sl[off].lo, w1, 0.0, [0.0; 3], 1.0, &mut st);
                            let (qh, ch) = vsoft_step[i].hi.eval_dir(d, &mut pairs[0].hi, &mut vsoft_sl[off].hi, w1, 0.0, [0.0; 3], 1.0, &mut st);
                            q00 += ql[0] + qh[0]; q10 += ql[1] + qh[1]; q01 += ql[2] + qh[2]; q11 += ql[3] + qh[3];
                            cnt += cl + ch;
                        } else if pairs[0].hi.slack > 0. {
                            let d = dx[i][0];
                            pairs[0].lo.direction(-d, 0.0, 1.0, &mut st);
                            pairs[0].hi.direction(d, 0.0, 1.0, &mut st);
                            let lo = &pairs[0].lo; let hi = &pairs[0].hi;
                            q00 += lo.slack * lo.z + hi.slack * hi.z;
                            q10 += lo.z * lo.ds + hi.z * hi.ds;
                            q01 += lo.slack * lo.dz + hi.slack * hi.dz;
                            q11 += lo.ds * lo.dz + hi.ds * hi.dz;
                            cnt += 2;
                        }
                        if pairs[1].hi.slack > 0. {
                            let d = dx[i][1];
                            pairs[1].lo.direction(-d, 0.0, 1.0, &mut st);
                            pairs[1].hi.direction(d, 0.0, 1.0, &mut st);
                            let lo = &pairs[1].lo; let hi = &pairs[1].hi;
                            q00 += lo.slack * lo.z + hi.slack * hi.z;
                            q10 += lo.z * lo.ds + hi.z * hi.ds;
                            q01 += lo.slack * lo.dz + hi.slack * hi.dz;
                            q11 += lo.ds * lo.dz + hi.ds * hi.dz;
                            cnt += 2;
                        }
                        if has_pqsoft {
                            let pq_st = unsafe { &mut *(pq_state_ptr as *mut [BusPqChannelState; 2]).add(i) };
                            for u in 0..2 {
                                if pq_spec[i][u].enabled {
                                    let (qp, cp) = pq_step[i][u].eval_dir(dx[i][2 + u], &mut pq_st[u], pq_spec[i][u].w1, [0.0; 3], [0.0; 3], 1.0, &mut st);
                                    q00 += qp[0]; q10 += qp[1]; q01 += qp[2]; q11 += qp[3];
                                    cnt += cp;
                                }
                            }
                        }
                    }
                    let g0 = ng * tid / n_w; let g1 = ng * (tid + 1) / n_w;
                    let gens_sl = unsafe { slice::from_raw_parts_mut((gens_ptr as *mut [Pair; 2]).add(g0), g1 - g0) };
                    for (off, pairs) in gens_sl.iter_mut().enumerate() {
                        let g = g0 + off;
                        let i = gen_bus[g] as usize;
                        for j in 0..2 {
                            if pairs[j].hi.slack > 0. {
                                let s = gen_step[g][j];
                                let d = s.r - s.inv * dx[i][j + 2];
                                pairs[j].lo.direction(-d, 0.0, 1.0, &mut st);
                                pairs[j].hi.direction(d, 0.0, 1.0, &mut st);
                                let lo = &pairs[j].lo; let hi = &pairs[j].hi;
                                q00 += lo.slack * lo.z + hi.slack * hi.z;
                                q10 += lo.z * lo.ds + hi.z * hi.ds;
                                q01 += lo.slack * lo.dz + hi.slack * hi.dz;
                                q11 += lo.ds * lo.dz + hi.ds * hi.dz;
                                cnt += 2;
                            }
                        }
                    }
                    let e0 = m * tid / n_w; let e1 = m * (tid + 1) / n_w;
                    let lp_sl = unsafe { slice::from_raw_parts_mut((lines_p_ptr as *mut [Interior; 2]).add(e0), e1 - e0) };
                    let ls_sl = unsafe { slice::from_raw_parts_mut((lsoft_ptr as *mut ThermalSoftState).add(e0), e1 - e0) };
                    for (off, pair) in lp_sl.iter_mut().enumerate() {
                        let e = e0 + off;
                        if !all_rated && has_rate[e] == 0 { continue; }
                        let [a, b] = ends[e];
                        let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
                        let ts = &thermal_step[e];
                        if has_tsoft && thermal_soft_step[e].active {
                            let (qt, ct) = thermal_soft_step[e].eval_soft_dir(ts, dx_ab, pair, &mut ls_sl[off], tsoft_spec[e].w1, [0.0; 2], [0.0; 3], 1.0, &mut st);
                            q00 += qt[0]; q10 += qt[1]; q01 += qt[2]; q11 += qt[3];
                            cnt += ct;
                        } else {
                            let jdx0 = dot4(ts.jac[0], dx_ab);
                            let jdx1 = dot4(ts.jac[1], dx_ab);
                            let q0 = (-pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                            let q1 = (-pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                            let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                            let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                            let ds0 = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                            let ds1 = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                            pair[0].ds = ds0; pair[1].ds = ds1;
                            pair[0].dz = dz0; pair[1].dz = dz1;
                            if ds0 < 0. { st[0] = st[0].min(-pair[0].slack / ds0); }
                            if dz0 < 0. { st[1] = st[1].min(-pair[0].z / dz0); }
                            if ds1 < 0. { st[0] = st[0].min(-pair[1].slack / ds1); }
                            if dz1 < 0. { st[1] = st[1].min(-pair[1].z / dz1); }
                            q00 += pair[0].slack * pair[0].z + pair[1].slack * pair[1].z;
                            q10 += pair[0].z * ds0 + pair[1].z * ds1;
                            q01 += pair[0].slack * dz0 + pair[1].slack * dz1;
                            q11 += ds0 * dz0 + ds1 * dz1;
                            cnt += 2;
                        }
                    }
                    if na > 0 {
                        let a0 = na * tid / n_w; let a1 = na * (tid + 1) / n_w;
                        let ang_sl = unsafe { slice::from_raw_parts_mut((ang_ptr as *mut ([f64; 3], Pair)).add(a0), a1 - a0) };
                        for (off, (row, pair)) in ang_sl.iter_mut().enumerate() {
                            let e = a0 + off;
                            if pair.hi.slack > 0. {
                                let [a, b] = ends[e];
                                let d = dx[a][1] - dx[b][1];
                                pair.lo.direction(-d, 0.0, 1.0, &mut st);
                                pair.hi.direction(d, 0.0, 1.0, &mut st);
                                let eps = Pair::angle_eps(row[0], row[1]);
                                let lo = &pair.lo; let hi = &pair.hi;
                                let s_lo = (lo.slack - eps).max(0.0);
                                let s_hi = (hi.slack - eps).max(0.0);
                                q00 += s_lo * lo.z + s_hi * hi.z;
                                q10 += lo.z * lo.ds + hi.z * hi.ds;
                                q01 += s_lo * lo.dz + s_hi * hi.dz;
                                q11 += lo.ds * lo.dz + hi.ds * hi.dz;
                                cnt += 2;
                            }
                        }
                    }
                    unsafe { *(p_ptr as *mut ([f64; 2], [f64; 4], usize)).add(tid) = (st, [q00, q10, q01, q11], cnt); }
                });
                for t in 0..nw {
                    aff_step[0] = aff_step[0].min(partials[t].0[0]);
                    aff_step[1] = aff_step[1].min(partials[t].0[1]);
                    p00 += partials[t].1[0];
                    p10 += partials[t].1[1];
                    p01 += partials[t].1[2];
                    p11 += partials[t].1[3];
                    count += partials[t].2;
                }
                if has_hvdc {
                    let dx = &self.dx_cur;
                    for d in 0..self.hvdc.len() {
                        let sp = &self.hvdc[d];
                        let dl_ab = [dx[sp.a][2], dx[sp.a][3], dx[sp.b][2], dx[sp.b][3]];
                        let (qh, ch) = self.hvdc_step[d].eval_dir(sp, dl_ab, &mut self.path.hvdc[d], [[0.0; 2]; 4], [0.0; 2], 1.0, &mut aff_step);
                        p00 += qh[0]; p10 += qh[1]; p01 += qh[2]; p11 += qh[3];
                        count += ch;
                    }
                }
            } else {
                let dx = &self.dx_cur;
                let path = &mut self.path;
                for (i, pairs) in path.boxes.iter_mut().enumerate() {
                    if has_vsoft && self.voltage_soft_spec[i].enabled {
                        let d = dx[i][0];
                        let w1 = self.voltage_soft_spec[i].w1;
                        let (ql, cl) = self.vsoft_step[i].lo.eval_dir(-d, &mut pairs[0].lo, &mut path.bus_vsoft[i].lo, w1, 0.0, [0.0; 3], 1.0, &mut aff_step);
                        let (qh, ch) = self.vsoft_step[i].hi.eval_dir(d, &mut pairs[0].hi, &mut path.bus_vsoft[i].hi, w1, 0.0, [0.0; 3], 1.0, &mut aff_step);
                        p00 += ql[0] + qh[0]; p10 += ql[1] + qh[1]; p01 += ql[2] + qh[2]; p11 += ql[3] + qh[3];
                        count += cl + ch;
                    } else if pairs[0].hi.slack > 0. {
                        let d = dx[i][0];
                        pairs[0].lo.direction(-d, 0.0, 1.0, &mut aff_step);
                        pairs[0].hi.direction(d, 0.0, 1.0, &mut aff_step);
                        let lo = &pairs[0].lo; let hi = &pairs[0].hi;
                        p00 += lo.slack * lo.z + hi.slack * hi.z;
                        p10 += lo.z * lo.ds + hi.z * hi.ds;
                        p01 += lo.slack * lo.dz + hi.slack * hi.dz;
                        p11 += lo.ds * lo.dz + hi.ds * hi.dz;
                        count += 2;
                    }
                    if pairs[1].hi.slack > 0. {
                        let d = dx[i][1];
                        pairs[1].lo.direction(-d, 0.0, 1.0, &mut aff_step);
                        pairs[1].hi.direction(d, 0.0, 1.0, &mut aff_step);
                        let lo = &pairs[1].lo; let hi = &pairs[1].hi;
                        p00 += lo.slack * lo.z + hi.slack * hi.z;
                        p10 += lo.z * lo.ds + hi.z * hi.ds;
                        p01 += lo.slack * lo.dz + hi.slack * hi.dz;
                        p11 += lo.ds * lo.dz + hi.ds * hi.dz;
                        count += 2;
                    }
                    if has_pqsoft {
                        for u in 0..2 {
                            if self.bus_pq_spec[i][u].enabled {
                                let (qp, cp) = self.pq_step[i][u].eval_dir(dx[i][2 + u], &mut path.bus_pq[i][u], self.bus_pq_spec[i][u].w1, [0.0; 3], [0.0; 3], 1.0, &mut aff_step);
                                p00 += qp[0]; p10 += qp[1]; p01 += qp[2]; p11 += qp[3];
                                count += cp;
                            }
                        }
                    }
                }
                if has_hvdc {
                    for d in 0..self.hvdc.len() {
                        let sp = &self.hvdc[d];
                        let dl_ab = [dx[sp.a][2], dx[sp.a][3], dx[sp.b][2], dx[sp.b][3]];
                        let (qh, ch) = self.hvdc_step[d].eval_dir(sp, dl_ab, &mut path.hvdc[d], [[0.0; 2]; 4], [0.0; 2], 1.0, &mut aff_step);
                        p00 += qh[0]; p10 += qh[1]; p01 += qh[2]; p11 += qh[3];
                        count += ch;
                    }
                }
                for (g, pairs) in path.generators.iter_mut().enumerate() {
                    let i = self.gen[g][0] as usize;
                    for j in 0..2 {
                        if pairs[j].hi.slack > 0. {
                            let s = self.gen_step[g][j];
                            let d = s.r - s.inv * dx[i][j + 2];
                            pairs[j].lo.direction(-d, 0.0, 1.0, &mut aff_step);
                            pairs[j].hi.direction(d, 0.0, 1.0, &mut aff_step);
                            let lo = &pairs[j].lo; let hi = &pairs[j].hi;
                            p00 += lo.slack * lo.z + hi.slack * hi.z;
                            p10 += lo.z * lo.ds + hi.z * hi.ds;
                            p01 += lo.slack * lo.dz + hi.slack * hi.dz;
                            p11 += lo.ds * lo.dz + hi.ds * hi.dz;
                            count += 2;
                        }
                    }
                }
                for (e, pair) in path.lines.iter_mut().enumerate() {
                    if !self.lines[e][8].is_finite() { continue; }
                    let [a, b] = self.ends[e];
                    let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
                    let ts = &self.thermal_step[e];
                    if has_tsoft && self.thermal_soft_step[e].active {
                        let (qt, ct) = self.thermal_soft_step[e].eval_soft_dir(ts, dx_ab, pair, &mut path.line_soft[e], self.thermal_soft_spec[e].w1, [0.0; 2], [0.0; 3], 1.0, &mut aff_step);
                        p00 += qt[0]; p10 += qt[1]; p01 += qt[2]; p11 += qt[3];
                        count += ct;
                    } else {
                        let jdx0 = dot4(ts.jac[0], dx_ab);
                        let jdx1 = dot4(ts.jac[1], dx_ab);
                        let q0 = (-pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                        let q1 = (-pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                        let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                        let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                        let ds0 = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                        let ds1 = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                        pair[0].ds = ds0; pair[1].ds = ds1;
                        pair[0].dz = dz0; pair[1].dz = dz1;
                        if ds0 < 0. { aff_step[0] = aff_step[0].min(-pair[0].slack / ds0); }
                        if dz0 < 0. { aff_step[1] = aff_step[1].min(-pair[0].z / dz0); }
                        if ds1 < 0. { aff_step[0] = aff_step[0].min(-pair[1].slack / ds1); }
                        if dz1 < 0. { aff_step[1] = aff_step[1].min(-pair[1].z / dz1); }
                        p00 += pair[0].slack * pair[0].z + pair[1].slack * pair[1].z;
                        p10 += pair[0].z * ds0 + pair[1].z * ds1;
                        p01 += pair[0].slack * dz0 + pair[1].slack * dz1;
                        p11 += ds0 * dz0 + ds1 * dz1;
                        count += 2;
                    }
                }
                for (e, (row, pair)) in self.angles.iter_mut().enumerate() {
                    if pair.hi.slack > 0. {
                        let [a, b] = self.ends[e];
                        let d = dx[a][1] - dx[b][1];
                        pair.lo.direction(-d, 0.0, 1.0, &mut aff_step);
                        pair.hi.direction(d, 0.0, 1.0, &mut aff_step);
                        let eps = Pair::angle_eps(row[0], row[1]);
                        let lo = &pair.lo; let hi = &pair.hi;
                        let s_lo = (lo.slack - eps).max(0.0);
                        let s_hi = (hi.slack - eps).max(0.0);
                        p00 += s_lo * lo.z + s_hi * hi.z;
                        p10 += lo.z * lo.ds + hi.z * hi.ds;
                        p01 += s_lo * lo.dz + s_hi * hi.dz;
                        p11 += lo.ds * lo.dz + hi.ds * hi.dz;
                        count += 2;
                    }
                }
            }

            // 2. O(1) affine predicted complementarity mu_aff from exact 4-term polynomial!
            let (ap_aff, ad_aff) = (aff_step[0], aff_step[1]);
            let prod = p00;
            let prod_aff = (p00 + ap_aff * p10 + ad_aff * p01 + ap_aff * ad_aff * p11).max(0.0);

            let mu = (prod / (count.max(1) as f64)).max(tau_floor);
            let mu_aff = (prod_aff / (count.max(1) as f64)).max(0.0);
            let ratio = (mu_aff / mu).clamp(0.0, 1.0);
            let mut sigma = ratio * ratio * ratio;
            let nonconvex_step = self.plan.local_shifts * 200 > n && err > 5e-2;
            let barrier_floor = err > 5e-2 && mu < 1e-4 * err.min(10.0);
            let sigma_min = if barrier_floor {
                0.25
            } else if nonconvex_step {
                0.15
            } else if err > 5e-2 && mu < 1e-2 {
                0.05
            } else {
                1e-4
            };
            let sigma_max = if barrier_floor || nonconvex_step { 0.85 } else { 0.70 };
            sigma = sigma.clamp(sigma_min, sigma_max);
            let tau_base = (sigma * mu).max(tau_floor);
            let aff_prod = ap_aff * ad_aff;
            let w_me = if barrier_floor || nonconvex_step {
                (aff_prod * 1.5).min(0.8)
            } else {
                (aff_prod * 2.5).min(1.0)
            };
            let tau_cap = 8.0 * tau_base.max(mu);

            // 3. Build Mehrotra corrector delta-RHS (parallel bus-gather when large!)
            if let Some(pool) = pool_opt {
                let nw = nw_cfg.min(16);
                let has_rate = &self.line_has_rate;
                let all_rated = self.all_lines_rated;
                let lines_p = &self.path.lines;
                let lsoft_p = &self.path.line_soft;
                let tsoft_spec = &self.thermal_soft_spec;
                let thermal_step = &self.thermal_step;
                let thermal_soft_step = &self.thermal_soft_step;
                let angles = &self.angles;
                let tau_line_ptr = self.tau_line.as_mut_ptr() as usize;
                let tau_tsoft_ptr = self.tau_tsoft.as_mut_ptr() as usize;
                let tau_ang_ptr = self.tau_ang.as_mut_ptr() as usize;
                let bdr_ptr = self.branch_dr.as_mut_ptr() as usize;

                // Pass 3a: Parallel branch thermal + angle deltas -> branch_dr[e]
                pool.run(nw, |tid, n_w| {
                    let e0 = m * tid / n_w; let e1 = m * (tid + 1) / n_w;
                    let tl_sl = unsafe { slice::from_raw_parts_mut((tau_line_ptr as *mut [f64; 2]).add(e0), e1 - e0) };
                    let tts_sl = unsafe { slice::from_raw_parts_mut((tau_tsoft_ptr as *mut [f64; 3]).add(e0), e1 - e0) };
                    let bdr_sl = unsafe { slice::from_raw_parts_mut((bdr_ptr as *mut [f64; 4]).add(e0), e1 - e0) };
                    for off in 0..(e1 - e0) {
                        let e = e0 + off;
                        let mut dr = [0.0f64; 4];
                        if all_rated || has_rate[e] != 0 {
                            let pair = &lines_p[e];
                            let t0 = (tau_base - w_me * pair[0].ds * pair[0].dz).clamp(0.0, tau_cap);
                            let t1 = (tau_base - w_me * pair[1].ds * pair[1].dz).clamp(0.0, tau_cap);
                            tl_sl[off] = [t0, t1];
                            let ts = &thermal_step[e];
                            let (db0, db1) = if has_tsoft && thermal_soft_step[e].active {
                                let soft = &lsoft_p[e];
                                let w1 = tsoft_spec[e].w1;
                                let t1_lo = if w1 > 0.0 { (tau_base - w_me * soft.p1.lo.ds * soft.p1.lo.dz).clamp(0.0, tau_cap) } else { 0.0 };
                                let t1_hi = if w1 > 0.0 { (tau_base - w_me * soft.p1.hi.ds * soft.p1.hi.dz).clamp(0.0, tau_cap) } else { 0.0 };
                                let t2_lo = (tau_base - w_me * soft.p2.ds * soft.p2.dz).clamp(0.0, tau_cap);
                                tts_sl[off] = [t1_lo, t1_hi, t2_lo];
                                thermal_soft_step[e].delta_mu_soft(soft, w1, [t0, t1], [t1_lo, t1_hi, t2_lo])
                            } else {
                                let dq0 = t0 / ts.denom[0]; let dq1 = t1 / ts.denom[1];
                                ((dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho, (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho)
                            };
                            dr[0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                            dr[1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                            dr[2] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                            dr[3] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                        }
                        if has_ang {
                            let (row, pair) = &angles[e];
                            if pair.hi.slack > 0. {
                                let eps = Pair::angle_eps(row[0], row[1]);
                                let f_lo = eps * pair.lo.z; let f_hi = eps * pair.hi.z;
                                let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(f_lo, tau_cap.max(f_lo));
                                let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(f_hi, tau_cap.max(f_hi));
                                unsafe { *(tau_ang_ptr as *mut [f64; 2]).add(e) = [t_lo, t_hi]; }
                                let db = t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                                dr[1] -= db; dr[3] += db;
                            }
                        }
                        bdr_sl[off] = dr;
                    }
                });

                // Pass 3b: Parallel bus-gather (boxes + branch_dr + gens -> rhs_cor & rhs_total)
                let boxes = &self.path.boxes;
                let vsoft_p = &self.path.bus_vsoft;
                let vsoft_spec = &self.voltage_soft_spec;
                let vsoft_step = &self.vsoft_step;
                let pq_p = &self.path.bus_pq;
                let pq_spec = &self.bus_pq_spec;
                let pq_step = &self.pq_step;
                let gens_p = &self.path.generators;
                let gen_step = &self.gen_step;
                let be_ptr = &self.bus_edge_ptr;
                let be_idx = &self.bus_edge_idx;
                let bg_ptr = &self.bus_gen_ptr;
                let bg_idx = &self.bus_gen_idx;
                let branch_dr = &self.branch_dr;
                let rhs_orig = &self.plan.rhs_orig;
                let tau_box_ptr = self.tau_box.as_mut_ptr() as usize;
                let tau_vsoft_ptr = self.tau_vsoft.as_mut_ptr() as usize;
                let tau_pq_ptr = self.tau_pq.as_mut_ptr() as usize;
                let tau_gen_ptr = self.tau_gen.as_mut_ptr() as usize;
                let gen_db_ptr = self.gen_db.as_mut_ptr() as usize;
                let rhs_cor_ptr = self.rhs_cor.as_mut_ptr() as usize;
                let rhs_tot_ptr = self.rhs_total.as_mut_ptr() as usize;

                pool.run(nw, |tid, n_w| {
                    let i0 = n * tid / n_w; let i1 = n * (tid + 1) / n_w;
                    let tb_sl = unsafe { slice::from_raw_parts_mut((tau_box_ptr as *mut [[f64; 2]; 2]).add(i0), i1 - i0) };
                    let tvs_sl = unsafe { slice::from_raw_parts_mut((tau_vsoft_ptr as *mut [[f64; 3]; 2]).add(i0), i1 - i0) };
                    let rc_sl = unsafe { slice::from_raw_parts_mut((rhs_cor_ptr as *mut V).add(i0), i1 - i0) };
                    let rt_sl = unsafe { slice::from_raw_parts_mut((rhs_tot_ptr as *mut V).add(i0), i1 - i0) };
                    for off in 0..(i1 - i0) {
                        let i = i0 + off;
                        let mut rc = [0.0f64; 4];
                        if has_vsoft && vsoft_spec[i].enabled {
                            let pair = &boxes[i][0];
                            let vs = &vsoft_p[i];
                            let w1 = vsoft_spec[i].w1;
                            let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(0.0, tau_cap);
                            let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(0.0, tau_cap);
                            tb_sl[off][0] = [t_lo, t_hi];
                            let ts_lo = [
                                if w1 > 0.0 { (tau_base - w_me * vs.lo.p1.lo.ds * vs.lo.p1.lo.dz).clamp(0.0, tau_cap) } else { 0.0 },
                                if w1 > 0.0 { (tau_base - w_me * vs.lo.p1.hi.ds * vs.lo.p1.hi.dz).clamp(0.0, tau_cap) } else { 0.0 },
                                (tau_base - w_me * vs.lo.p2.ds * vs.lo.p2.dz).clamp(0.0, tau_cap),
                            ];
                            let ts_hi = [
                                if w1 > 0.0 { (tau_base - w_me * vs.hi.p1.lo.ds * vs.hi.p1.lo.dz).clamp(0.0, tau_cap) } else { 0.0 },
                                if w1 > 0.0 { (tau_base - w_me * vs.hi.p1.hi.ds * vs.hi.p1.hi.dz).clamp(0.0, tau_cap) } else { 0.0 },
                                (tau_base - w_me * vs.hi.p2.ds * vs.hi.p2.dz).clamp(0.0, tau_cap),
                            ];
                            tvs_sl[off] = [ts_lo, ts_hi];
                            let dz_lo = vsoft_step[i].lo.delta_z(&pair.lo, &vs.lo, w1, t_lo, ts_lo);
                            let dz_hi = vsoft_step[i].hi.delta_z(&pair.hi, &vs.hi, w1, t_hi, ts_hi);
                            rc[0] -= dz_hi - dz_lo;
                        } else {
                            let pair = &boxes[i][0];
                            if pair.hi.slack > 0. {
                                let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(0.0, tau_cap);
                                let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(0.0, tau_cap);
                                tb_sl[off][0] = [t_lo, t_hi];
                                rc[0] -= t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                            }
                        }
                        {
                            let pair = &boxes[i][1];
                            if pair.hi.slack > 0. {
                                let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(0.0, tau_cap);
                                let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(0.0, tau_cap);
                                tb_sl[off][1] = [t_lo, t_hi];
                                rc[1] -= t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                            }
                        }
                        let es = be_ptr[i] as usize; let ee = be_ptr[i + 1] as usize;
                        for p in es..ee {
                            let code = be_idx[p];
                            let dr = branch_dr[(code >> 1) as usize];
                            if (code & 1) == 0 {
                                rc[0] += dr[0]; rc[1] += dr[1];
                            } else {
                                rc[0] += dr[2]; rc[1] += dr[3];
                            }
                        }
                        let gs_p = bg_ptr[i] as usize; let ge_p = bg_ptr[i + 1] as usize;
                        for p in gs_p..ge_p {
                            let g = bg_idx[p] as usize;
                            let tg = unsafe { &mut *(tau_gen_ptr as *mut [[f64; 2]; 2]).add(g) };
                            let gdb = unsafe { &mut *(gen_db_ptr as *mut [f64; 2]).add(g) };
                            for j in 0..2 {
                                let pair = &gens_p[g][j];
                                if pair.hi.slack > 0. {
                                    let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(0.0, tau_cap);
                                    let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(0.0, tau_cap);
                                    tg[j] = [t_lo, t_hi];
                                    let db = t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                                    gdb[j] = db;
                                    rc[j + 2] += db * gen_step[g][j].inv;
                                } else {
                                    gdb[j] = 0.0;
                                }
                            }
                        }
                        if has_pqsoft {
                            let tpq = unsafe { &mut *(tau_pq_ptr as *mut [[[f64; 3]; 2]; 2]).add(i) };
                            for u in 0..2 {
                                if pq_spec[i][u].enabled {
                                    let w1 = pq_spec[i][u].w1;
                                    let t = pq_p[i][u].mehrotra_tau(w1, tau_base, w_me, tau_cap);
                                    tpq[u] = t;
                                    rc[2 + u] += pq_step[i][u].delta_rhs(&pq_p[i][u], w1, t[0], t[1]);
                                }
                            }
                        }
                        rc_sl[off] = rc;
                        let ro = rhs_orig[i];
                        rt_sl[off] = [ro[0] + rc[0], ro[1] + rc[1], ro[2] + rc[2], ro[3] + rc[3]];
                    }
                });
                if has_hvdc {
                    for d in 0..self.hvdc.len() {
                        let sp = &self.hvdc[d];
                        let (tb, tc) = self.path.hvdc[d].mehrotra_tau(sp, tau_base, w_me, tau_cap);
                        self.tau_hvdc[d] = tb;
                        self.tau_hvdc_conv[d] = tc;
                        let dr = self.hvdc_step[d].delta_rhs(sp, &self.path.hvdc[d], tb, tc);
                        self.rhs_cor[sp.a][2] += dr[0]; self.rhs_cor[sp.a][3] += dr[1];
                        self.rhs_cor[sp.b][2] += dr[2]; self.rhs_cor[sp.b][3] += dr[3];
                        self.rhs_total[sp.a][2] += dr[0]; self.rhs_total[sp.a][3] += dr[1];
                        self.rhs_total[sp.b][2] += dr[2]; self.rhs_total[sp.b][3] += dr[3];
                    }
                }
            } else {
                self.rhs_cor.fill([0.0; 4]);
                self.gen_db.fill([0.0; 2]);
                for i in 0..n {
                    if has_vsoft && self.voltage_soft_spec[i].enabled {
                        let pair = &self.path.boxes[i][0];
                        let vs = &self.path.bus_vsoft[i];
                        let w1 = self.voltage_soft_spec[i].w1;
                        let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(0.0, tau_cap);
                        let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(0.0, tau_cap);
                        self.tau_box[i][0] = [t_lo, t_hi];
                        let ts_lo = [
                            if w1 > 0.0 { (tau_base - w_me * vs.lo.p1.lo.ds * vs.lo.p1.lo.dz).clamp(0.0, tau_cap) } else { 0.0 },
                            if w1 > 0.0 { (tau_base - w_me * vs.lo.p1.hi.ds * vs.lo.p1.hi.dz).clamp(0.0, tau_cap) } else { 0.0 },
                            (tau_base - w_me * vs.lo.p2.ds * vs.lo.p2.dz).clamp(0.0, tau_cap),
                        ];
                        let ts_hi = [
                            if w1 > 0.0 { (tau_base - w_me * vs.hi.p1.lo.ds * vs.hi.p1.lo.dz).clamp(0.0, tau_cap) } else { 0.0 },
                            if w1 > 0.0 { (tau_base - w_me * vs.hi.p1.hi.ds * vs.hi.p1.hi.dz).clamp(0.0, tau_cap) } else { 0.0 },
                            (tau_base - w_me * vs.hi.p2.ds * vs.hi.p2.dz).clamp(0.0, tau_cap),
                        ];
                        self.tau_vsoft[i] = [ts_lo, ts_hi];
                        let dz_lo = self.vsoft_step[i].lo.delta_z(&pair.lo, &vs.lo, w1, t_lo, ts_lo);
                        let dz_hi = self.vsoft_step[i].hi.delta_z(&pair.hi, &vs.hi, w1, t_hi, ts_hi);
                        self.rhs_cor[i][0] -= dz_hi - dz_lo;
                    } else {
                        let pair = &self.path.boxes[i][0];
                        if pair.hi.slack > 0. {
                            let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(0.0, tau_cap);
                            let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(0.0, tau_cap);
                            self.tau_box[i][0] = [t_lo, t_hi];
                            self.rhs_cor[i][0] -= t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                        }
                    }
                    {
                        let pair = &self.path.boxes[i][1];
                        if pair.hi.slack > 0. {
                            let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(0.0, tau_cap);
                            let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(0.0, tau_cap);
                            self.tau_box[i][1] = [t_lo, t_hi];
                            self.rhs_cor[i][1] -= t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                        }
                    }
                    if has_pqsoft {
                        for u in 0..2 {
                            if self.bus_pq_spec[i][u].enabled {
                                let w1 = self.bus_pq_spec[i][u].w1;
                                let t = self.path.bus_pq[i][u].mehrotra_tau(w1, tau_base, w_me, tau_cap);
                                self.tau_pq[i][u] = t;
                                self.rhs_cor[i][2 + u] += self.pq_step[i][u].delta_rhs(&self.path.bus_pq[i][u], w1, t[0], t[1]);
                            }
                        }
                    }
                }
                if has_hvdc {
                    for d in 0..self.hvdc.len() {
                        let sp = &self.hvdc[d];
                        let (tb, tc) = self.path.hvdc[d].mehrotra_tau(sp, tau_base, w_me, tau_cap);
                        self.tau_hvdc[d] = tb;
                        self.tau_hvdc_conv[d] = tc;
                        let dr = self.hvdc_step[d].delta_rhs(sp, &self.path.hvdc[d], tb, tc);
                        self.rhs_cor[sp.a][2] += dr[0]; self.rhs_cor[sp.a][3] += dr[1];
                        self.rhs_cor[sp.b][2] += dr[2]; self.rhs_cor[sp.b][3] += dr[3];
                    }
                }
                for g in 0..ng {
                    let i = self.gen[g][0] as usize;
                    for j in 0..2 {
                        let pair = &self.path.generators[g][j];
                        if pair.hi.slack > 0. {
                            let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(0.0, tau_cap);
                            let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(0.0, tau_cap);
                            self.tau_gen[g][j] = [t_lo, t_hi];
                            let db = t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                            self.gen_db[g][j] = db;
                            self.rhs_cor[i][j + 2] += db * self.gen_step[g][j].inv;
                        }
                    }
                }
                for e in 0..m {
                    if !self.lines[e][8].is_finite() { continue; }
                    let pair = &self.path.lines[e];
                    let t0 = (tau_base - w_me * pair[0].ds * pair[0].dz).clamp(0.0, tau_cap);
                    let t1 = (tau_base - w_me * pair[1].ds * pair[1].dz).clamp(0.0, tau_cap);
                    self.tau_line[e] = [t0, t1];
                    let ts = &self.thermal_step[e];
                    let (db0, db1) = if has_tsoft && self.thermal_soft_step[e].active {
                        let soft = &self.path.line_soft[e];
                        let w1 = self.thermal_soft_spec[e].w1;
                        let t1_lo = if w1 > 0.0 { (tau_base - w_me * soft.p1.lo.ds * soft.p1.lo.dz).clamp(0.0, tau_cap) } else { 0.0 };
                        let t1_hi = if w1 > 0.0 { (tau_base - w_me * soft.p1.hi.ds * soft.p1.hi.dz).clamp(0.0, tau_cap) } else { 0.0 };
                        let t2_lo = (tau_base - w_me * soft.p2.ds * soft.p2.dz).clamp(0.0, tau_cap);
                        self.tau_tsoft[e] = [t1_lo, t1_hi, t2_lo];
                        self.thermal_soft_step[e].delta_mu_soft(soft, w1, [t0, t1], [t1_lo, t1_hi, t2_lo])
                    } else {
                        let dq0 = t0 / ts.denom[0]; let dq1 = t1 / ts.denom[1];
                        ((dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho, (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho)
                    };
                    let [a, b] = self.ends[e];
                    self.rhs_cor[a][0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                    self.rhs_cor[a][1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                    self.rhs_cor[b][0] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                    self.rhs_cor[b][1] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                }
                if has_ang {
                    for e in 0..m {
                        let (row, pair) = &self.angles[e];
                        if pair.hi.slack > 0. {
                            let eps = Pair::angle_eps(row[0], row[1]);
                            let f_lo = eps * pair.lo.z; let f_hi = eps * pair.hi.z;
                            let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(f_lo, tau_cap.max(f_lo));
                            let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(f_hi, tau_cap.max(f_hi));
                            self.tau_ang[e] = [t_lo, t_hi];
                            let db = t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                            let [a, b] = self.ends[e];
                            self.rhs_cor[a][1] -= db; self.rhs_cor[b][1] += db;
                        }
                    }
                }
                for i in 0..n {
                    for j in 0..4 { self.rhs_total[i][j] = self.plan.rhs_orig[i][j] + self.rhs_cor[i][j]; }
                }
            }

            self.plan.solve_with_factors(&mut self.rhs_cor);
            let mut dx_max = 0.0f64;
            for i in 0..n {
                for j in 0..4 {
                    let v = self.dx_cur[i][j] + self.rhs_cor[i][j];
                    if !v.is_finite() { return None; }
                    self.dx_cur[i][j] = v;
                }
                dx_max = dx_max.max(self.dx_cur[i][0].abs()).max(self.dx_cur[i][1].abs());
            }

            let need_refine = check_res
                || (self.plan.equilibrated
                    && (err < 1e-2 || dx_max > 2.5 || last_alpha < 0.10 || self.plan.max_diag_val > 1e12));
            if need_refine {
                let mut dx_tmp = std::mem::take(&mut self.dx_cur);
                let rhs_tot = std::mem::take(&mut self.rhs_total);
                let lin_res = self.plan.refine_solution(&mut dx_tmp, &rhs_tot, err, tol);
                self.dx_cur = dx_tmp;
                self.rhs_total = rhs_tot;
                if !lin_res.is_finite() || (lin_res > 0.05 * err.max(tol)) {
                    return Some((0.0, 0.0, true));
                }
            }

            let dx_cur = std::mem::take(&mut self.dx_cur);
            let tau_box = std::mem::take(&mut self.tau_box);
            let tau_vsoft = std::mem::take(&mut self.tau_vsoft);
            let tau_pq = std::mem::take(&mut self.tau_pq);
            let tau_hvdc = std::mem::take(&mut self.tau_hvdc);
            let tau_hvdc_conv = std::mem::take(&mut self.tau_hvdc_conv);
            let tau_gen = std::mem::take(&mut self.tau_gen);
            let tau_line = std::mem::take(&mut self.tau_line);
            let tau_tsoft = std::mem::take(&mut self.tau_tsoft);
            let tau_ang = std::mem::take(&mut self.tau_ang);
            let gen_db = std::mem::take(&mut self.gen_db);
            step = self.eval_directions(
                &dx_cur, &tau_box, &tau_vsoft, &tau_pq, &tau_hvdc, &tau_hvdc_conv,
                &tau_gen, &tau_line, &tau_tsoft, &tau_ang, &gen_db, 0.995,
            );
            self.dx_cur = dx_cur; self.tau_box = tau_box; self.tau_vsoft = tau_vsoft;
            self.tau_pq = tau_pq; self.tau_hvdc = tau_hvdc; self.tau_hvdc_conv = tau_hvdc_conv;
            self.tau_gen = tau_gen; self.tau_line = tau_line; self.tau_tsoft = tau_tsoft;
            self.tau_ang = tau_ang; self.gen_db = gen_db;

            // 4. One-sided lower-only Gondzio MCC (with double-negative guard & parallel RHS build!)
            let alpha_min = step[0].min(step[1]);
            if alpha_min > 0.02 && alpha_min < 0.80 {
                let delta_a = (0.10_f64).max(0.25 * (1.0 - alpha_min));
                let ap_try = (step[0] + delta_a).min(1.0);
                let ad_try = (step[1] + delta_a).min(1.0);
                let lo_box = 0.1 * tau_base;
                let dtau_lim = 5.0 * tau_base.max(1e-12);

                let any_nz: bool = if let Some(pool) = pool_opt {
                    let nw = nw_cfg.min(16);
                    let any_flag = AtomicBool::new(false);
                    let has_rate = &self.line_has_rate;
                    let all_rated = self.all_lines_rated;
                    let lines_p = &self.path.lines;
                    let lsoft_p = &self.path.line_soft;
                    let tsoft_spec = &self.thermal_soft_spec;
                    let thermal_step = &self.thermal_step;
                    let thermal_soft_step = &self.thermal_soft_step;
                    let angles = &self.angles;
                    let tau_line = &self.tau_line;
                    let tau_tsoft = &self.tau_tsoft;
                    let tau_ang = &self.tau_ang;
                    let tl_try_ptr = self.tau_line_try.as_mut_ptr() as usize;
                    let tts_try_ptr = self.tau_tsoft_try.as_mut_ptr() as usize;
                    let ta_try_ptr = self.tau_ang_try.as_mut_ptr() as usize;
                    let bdr_ptr = self.branch_dr.as_mut_ptr() as usize;

                    pool.run(nw, |tid, n_w| {
                        let e0 = m * tid / n_w; let e1 = m * (tid + 1) / n_w;
                        let tl_sl = unsafe { slice::from_raw_parts_mut((tl_try_ptr as *mut [f64; 2]).add(e0), e1 - e0) };
                        let tts_sl = unsafe { slice::from_raw_parts_mut((tts_try_ptr as *mut [f64; 3]).add(e0), e1 - e0) };
                        let bdr_sl = unsafe { slice::from_raw_parts_mut((bdr_ptr as *mut [f64; 4]).add(e0), e1 - e0) };
                        let mut local_nz = false;
                        for off in 0..(e1 - e0) {
                            let e = e0 + off;
                            let mut dr = [0.0f64; 4];
                            if all_rated || has_rate[e] != 0 {
                                let pair = &lines_p[e];
                                let dt0 = mcc_dt(pair[0].slack + ap_try * pair[0].ds, pair[0].z + ad_try * pair[0].dz, lo_box, dtau_lim);
                                let dt1 = mcc_dt(pair[1].slack + ap_try * pair[1].ds, pair[1].z + ad_try * pair[1].dz, lo_box, dtau_lim);
                                let base = tau_line[e];
                                tl_sl[off] = [base[0] + dt0, base[1] + dt1];
                                let ts = &thermal_step[e];
                                if has_tsoft && thermal_soft_step[e].active {
                                    let soft = &lsoft_p[e];
                                    let w1 = tsoft_spec[e].w1;
                                    let dt1_lo = if w1 > 0.0 { mcc_dt(soft.p1.lo.slack + ap_try * soft.p1.lo.ds, soft.p1.lo.z + ad_try * soft.p1.lo.dz, lo_box, dtau_lim) } else { 0.0 };
                                    let dt1_hi = if w1 > 0.0 { mcc_dt(soft.p1.hi.slack + ap_try * soft.p1.hi.ds, soft.p1.hi.z + ad_try * soft.p1.hi.dz, lo_box, dtau_lim) } else { 0.0 };
                                    let dt2_lo = mcc_dt(soft.p2.slack + ap_try * soft.p2.ds, soft.p2.z + ad_try * soft.p2.dz, lo_box, dtau_lim);
                                    let sb = tau_tsoft[e];
                                    tts_sl[off] = [sb[0] + dt1_lo, sb[1] + dt1_hi, sb[2] + dt2_lo];
                                    if dt0 != 0.0 || dt1 != 0.0 || dt1_lo != 0.0 || dt1_hi != 0.0 || dt2_lo != 0.0 {
                                        local_nz = true;
                                        let (db0, db1) = thermal_soft_step[e].delta_mu_soft(soft, w1, [dt0, dt1], [dt1_lo, dt1_hi, dt2_lo]);
                                        dr[0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                                        dr[1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                                        dr[2] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                                        dr[3] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                                    }
                                } else if dt0 != 0.0 || dt1 != 0.0 {
                                    local_nz = true;
                                    let dq0 = dt0 / ts.denom[0]; let dq1 = dt1 / ts.denom[1];
                                    let db0 = (dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho;
                                    let db1 = (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho;
                                    dr[0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                                    dr[1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                                    dr[2] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                                    dr[3] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                                }
                            }
                            if has_ang {
                                let (row, pair) = &angles[e];
                                if pair.hi.slack > 0. {
                                    let eps = Pair::angle_eps(row[0], row[1]);
                                    let lo_a0 = lo_box.max(eps * pair.lo.z);
                                    let lo_a1 = lo_box.max(eps * pair.hi.z);
                                    let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_a0, dtau_lim);
                                    let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_a1, dtau_lim);
                                    let base = tau_ang[e];
                                    unsafe { *(ta_try_ptr as *mut [f64; 2]).add(e) = [base[0] + dt_lo, base[1] + dt_hi]; }
                                    if dt_lo != 0.0 || dt_hi != 0.0 {
                                        local_nz = true;
                                        let db = dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                        dr[1] -= db; dr[3] += db;
                                    }
                                }
                            }
                            bdr_sl[off] = dr;
                        }
                        if local_nz { any_flag.store(true, Ordering::Relaxed); }
                    });

                    let boxes = &self.path.boxes;
                    let vsoft_p = &self.path.bus_vsoft;
                    let vsoft_spec = &self.voltage_soft_spec;
                    let vsoft_step = &self.vsoft_step;
                    let pq_p = &self.path.bus_pq;
                    let pq_spec = &self.bus_pq_spec;
                    let pq_step = &self.pq_step;
                    let gens_p = &self.path.generators;
                    let gen_step = &self.gen_step;
                    let tau_box = &self.tau_box;
                    let tau_vsoft = &self.tau_vsoft;
                    let tau_pq = &self.tau_pq;
                    let tau_gen = &self.tau_gen;
                    let gen_db = &self.gen_db;
                    let be_ptr = &self.bus_edge_ptr;
                    let be_idx = &self.bus_edge_idx;
                    let bg_ptr = &self.bus_gen_ptr;
                    let bg_idx = &self.bus_gen_idx;
                    let branch_dr = &self.branch_dr;
                    let tb_try_ptr = self.tau_box_try.as_mut_ptr() as usize;
                    let tvs_try_ptr = self.tau_vsoft_try.as_mut_ptr() as usize;
                    let tpq_try_ptr = self.tau_pq_try.as_mut_ptr() as usize;
                    let tg_try_ptr = self.tau_gen_try.as_mut_ptr() as usize;
                    let gdb_try_ptr = self.gen_db_try.as_mut_ptr() as usize;
                    let rhs_cor_ptr = self.rhs_cor.as_mut_ptr() as usize;

                    pool.run(nw, |tid, n_w| {
                        let i0 = n * tid / n_w; let i1 = n * (tid + 1) / n_w;
                        let tb_sl = unsafe { slice::from_raw_parts_mut((tb_try_ptr as *mut [[f64; 2]; 2]).add(i0), i1 - i0) };
                        let tvs_sl = unsafe { slice::from_raw_parts_mut((tvs_try_ptr as *mut [[f64; 3]; 2]).add(i0), i1 - i0) };
                        let rc_sl = unsafe { slice::from_raw_parts_mut((rhs_cor_ptr as *mut V).add(i0), i1 - i0) };
                        let mut local_nz = false;
                        for off in 0..(i1 - i0) {
                            let i = i0 + off;
                            let mut rc = [0.0f64; 4];
                            if has_vsoft && vsoft_spec[i].enabled {
                                let pair = &boxes[i][0];
                                let vs = &vsoft_p[i];
                                let w1 = vsoft_spec[i].w1;
                                let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                                let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                                let base = tau_box[i][0];
                                tb_sl[off][0] = [base[0] + dt_lo, base[1] + dt_hi];
                                let dts_lo = [
                                    if w1 > 0.0 { mcc_dt(vs.lo.p1.lo.slack + ap_try * vs.lo.p1.lo.ds, vs.lo.p1.lo.z + ad_try * vs.lo.p1.lo.dz, lo_box, dtau_lim) } else { 0.0 },
                                    if w1 > 0.0 { mcc_dt(vs.lo.p1.hi.slack + ap_try * vs.lo.p1.hi.ds, vs.lo.p1.hi.z + ad_try * vs.lo.p1.hi.dz, lo_box, dtau_lim) } else { 0.0 },
                                    mcc_dt(vs.lo.p2.slack + ap_try * vs.lo.p2.ds, vs.lo.p2.z + ad_try * vs.lo.p2.dz, lo_box, dtau_lim),
                                ];
                                let dts_hi = [
                                    if w1 > 0.0 { mcc_dt(vs.hi.p1.lo.slack + ap_try * vs.hi.p1.lo.ds, vs.hi.p1.lo.z + ad_try * vs.hi.p1.lo.dz, lo_box, dtau_lim) } else { 0.0 },
                                    if w1 > 0.0 { mcc_dt(vs.hi.p1.hi.slack + ap_try * vs.hi.p1.hi.ds, vs.hi.p1.hi.z + ad_try * vs.hi.p1.hi.dz, lo_box, dtau_lim) } else { 0.0 },
                                    mcc_dt(vs.hi.p2.slack + ap_try * vs.hi.p2.ds, vs.hi.p2.z + ad_try * vs.hi.p2.dz, lo_box, dtau_lim),
                                ];
                                let sb = tau_vsoft[i];
                                tvs_sl[off] = [
                                    [sb[0][0] + dts_lo[0], sb[0][1] + dts_lo[1], sb[0][2] + dts_lo[2]],
                                    [sb[1][0] + dts_hi[0], sb[1][1] + dts_hi[1], sb[1][2] + dts_hi[2]],
                                ];
                                if dt_lo != 0.0 || dt_hi != 0.0
                                    || dts_lo[0] != 0.0 || dts_lo[1] != 0.0 || dts_lo[2] != 0.0
                                    || dts_hi[0] != 0.0 || dts_hi[1] != 0.0 || dts_hi[2] != 0.0
                                {
                                    local_nz = true;
                                    let dz_lo = vsoft_step[i].lo.delta_z(&pair.lo, &vs.lo, w1, dt_lo, dts_lo);
                                    let dz_hi = vsoft_step[i].hi.delta_z(&pair.hi, &vs.hi, w1, dt_hi, dts_hi);
                                    rc[0] -= dz_hi - dz_lo;
                                }
                            } else {
                                let pair = &boxes[i][0];
                                if pair.hi.slack > 0. {
                                    let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                                    let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                                    let base = tau_box[i][0];
                                    tb_sl[off][0] = [base[0] + dt_lo, base[1] + dt_hi];
                                    if dt_lo != 0.0 || dt_hi != 0.0 {
                                        local_nz = true;
                                        rc[0] -= dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                    }
                                }
                            }
                            {
                                let pair = &boxes[i][1];
                                if pair.hi.slack > 0. {
                                    let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                                    let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                                    let base = tau_box[i][1];
                                    tb_sl[off][1] = [base[0] + dt_lo, base[1] + dt_hi];
                                    if dt_lo != 0.0 || dt_hi != 0.0 {
                                        local_nz = true;
                                        rc[1] -= dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                    }
                                }
                            }
                            let es = be_ptr[i] as usize; let ee = be_ptr[i + 1] as usize;
                            for p in es..ee {
                                let code = be_idx[p];
                                let dr = branch_dr[(code >> 1) as usize];
                                if (code & 1) == 0 {
                                    rc[0] += dr[0]; rc[1] += dr[1];
                                } else {
                                    rc[0] += dr[2]; rc[1] += dr[3];
                                }
                            }
                            let gs_p = bg_ptr[i] as usize; let ge_p = bg_ptr[i + 1] as usize;
                            for p in gs_p..ge_p {
                                let g = bg_idx[p] as usize;
                                let tg_t = unsafe { &mut *(tg_try_ptr as *mut [[f64; 2]; 2]).add(g) };
                                let gdb_t = unsafe { &mut *(gdb_try_ptr as *mut [f64; 2]).add(g) };
                                for j in 0..2 {
                                    let pair = &gens_p[g][j];
                                    if pair.hi.slack > 0. {
                                        let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                                        let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                                        let base = tau_gen[g][j];
                                        tg_t[j] = [base[0] + dt_lo, base[1] + dt_hi];
                                        if dt_lo != 0.0 || dt_hi != 0.0 {
                                            local_nz = true;
                                            let ddb = dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                            gdb_t[j] = gen_db[g][j] + ddb;
                                            rc[j + 2] += ddb * gen_step[g][j].inv;
                                        } else {
                                            gdb_t[j] = gen_db[g][j];
                                        }
                                    } else {
                                        gdb_t[j] = gen_db[g][j];
                                    }
                                }
                            }
                            if has_pqsoft {
                                let tpq_t = unsafe { &mut *(tpq_try_ptr as *mut [[[f64; 3]; 2]; 2]).add(i) };
                                for u in 0..2 {
                                    if pq_spec[i][u].enabled {
                                        let w1 = pq_spec[i][u].w1;
                                        let (dt, pq_nz) = pq_p[i][u].mcc_dt(w1, ap_try, ad_try, lo_box, dtau_lim);
                                        let base = tau_pq[i][u];
                                        tpq_t[u] = [
                                            [base[0][0] + dt[0][0], base[0][1] + dt[0][1], base[0][2] + dt[0][2]],
                                            [base[1][0] + dt[1][0], base[1][1] + dt[1][1], base[1][2] + dt[1][2]],
                                        ];
                                        if pq_nz {
                                            local_nz = true;
                                            rc[2 + u] += pq_step[i][u].delta_rhs(&pq_p[i][u], w1, dt[0], dt[1]);
                                        }
                                    }
                                }
                            }
                            rc_sl[off] = rc;
                        }
                        if local_nz { any_flag.store(true, Ordering::Relaxed); }
                    });
                    let mut par_nz = any_flag.load(Ordering::Relaxed);
                    if has_hvdc {
                        for d in 0..self.hvdc.len() {
                            let sp = &self.hvdc[d];
                            let (dtb, dtc, h_nz) = self.path.hvdc[d].mcc_dt(sp, ap_try, ad_try, lo_box, dtau_lim);
                            for k in 0..4 {
                                self.tau_hvdc_try[d][k] = [self.tau_hvdc[d][k][0] + dtb[k][0], self.tau_hvdc[d][k][1] + dtb[k][1]];
                            }
                            self.tau_hvdc_conv_try[d] = [self.tau_hvdc_conv[d][0] + dtc[0], self.tau_hvdc_conv[d][1] + dtc[1]];
                            if h_nz {
                                par_nz = true;
                                let dr = self.hvdc_step[d].delta_rhs(sp, &self.path.hvdc[d], dtb, dtc);
                                self.rhs_cor[sp.a][2] += dr[0]; self.rhs_cor[sp.a][3] += dr[1];
                                self.rhs_cor[sp.b][2] += dr[2]; self.rhs_cor[sp.b][3] += dr[3];
                            }
                        }
                    }
                    par_nz
                } else {
                    self.rhs_cor.fill([0.0; 4]);
                    let mut nz = false;
                    for i in 0..n {
                        if has_vsoft && self.voltage_soft_spec[i].enabled {
                            let pair = &self.path.boxes[i][0];
                            let vs = &self.path.bus_vsoft[i];
                            let w1 = self.voltage_soft_spec[i].w1;
                            let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                            let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                            let base = self.tau_box[i][0];
                            self.tau_box_try[i][0] = [base[0] + dt_lo, base[1] + dt_hi];
                            let dts_lo = [
                                if w1 > 0.0 { mcc_dt(vs.lo.p1.lo.slack + ap_try * vs.lo.p1.lo.ds, vs.lo.p1.lo.z + ad_try * vs.lo.p1.lo.dz, lo_box, dtau_lim) } else { 0.0 },
                                if w1 > 0.0 { mcc_dt(vs.lo.p1.hi.slack + ap_try * vs.lo.p1.hi.ds, vs.lo.p1.hi.z + ad_try * vs.lo.p1.hi.dz, lo_box, dtau_lim) } else { 0.0 },
                                mcc_dt(vs.lo.p2.slack + ap_try * vs.lo.p2.ds, vs.lo.p2.z + ad_try * vs.lo.p2.dz, lo_box, dtau_lim),
                            ];
                            let dts_hi = [
                                if w1 > 0.0 { mcc_dt(vs.hi.p1.lo.slack + ap_try * vs.hi.p1.lo.ds, vs.hi.p1.lo.z + ad_try * vs.hi.p1.lo.dz, lo_box, dtau_lim) } else { 0.0 },
                                if w1 > 0.0 { mcc_dt(vs.hi.p1.hi.slack + ap_try * vs.hi.p1.hi.ds, vs.hi.p1.hi.z + ad_try * vs.hi.p1.hi.dz, lo_box, dtau_lim) } else { 0.0 },
                                mcc_dt(vs.hi.p2.slack + ap_try * vs.hi.p2.ds, vs.hi.p2.z + ad_try * vs.hi.p2.dz, lo_box, dtau_lim),
                            ];
                            let sb = self.tau_vsoft[i];
                            self.tau_vsoft_try[i] = [
                                [sb[0][0] + dts_lo[0], sb[0][1] + dts_lo[1], sb[0][2] + dts_lo[2]],
                                [sb[1][0] + dts_hi[0], sb[1][1] + dts_hi[1], sb[1][2] + dts_hi[2]],
                            ];
                            if dt_lo != 0.0 || dt_hi != 0.0
                                || dts_lo[0] != 0.0 || dts_lo[1] != 0.0 || dts_lo[2] != 0.0
                                || dts_hi[0] != 0.0 || dts_hi[1] != 0.0 || dts_hi[2] != 0.0
                            {
                                nz = true;
                                let dz_lo = self.vsoft_step[i].lo.delta_z(&pair.lo, &vs.lo, w1, dt_lo, dts_lo);
                                let dz_hi = self.vsoft_step[i].hi.delta_z(&pair.hi, &vs.hi, w1, dt_hi, dts_hi);
                                self.rhs_cor[i][0] -= dz_hi - dz_lo;
                            }
                        } else {
                            let pair = &self.path.boxes[i][0];
                            if pair.hi.slack > 0. {
                                let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                                let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                                let base = self.tau_box[i][0];
                                self.tau_box_try[i][0] = [base[0] + dt_lo, base[1] + dt_hi];
                                if dt_lo != 0.0 || dt_hi != 0.0 {
                                    nz = true;
                                    self.rhs_cor[i][0] -= dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                }
                            }
                        }
                        {
                            let pair = &self.path.boxes[i][1];
                            if pair.hi.slack > 0. {
                                let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                                let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                                let base = self.tau_box[i][1];
                                self.tau_box_try[i][1] = [base[0] + dt_lo, base[1] + dt_hi];
                                if dt_lo != 0.0 || dt_hi != 0.0 {
                                    nz = true;
                                    self.rhs_cor[i][1] -= dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                }
                            }
                        }
                        if has_pqsoft {
                            for u in 0..2 {
                                if self.bus_pq_spec[i][u].enabled {
                                    let w1 = self.bus_pq_spec[i][u].w1;
                                    let (dt, pq_nz) = self.path.bus_pq[i][u].mcc_dt(w1, ap_try, ad_try, lo_box, dtau_lim);
                                    let base = self.tau_pq[i][u];
                                    self.tau_pq_try[i][u] = [
                                        [base[0][0] + dt[0][0], base[0][1] + dt[0][1], base[0][2] + dt[0][2]],
                                        [base[1][0] + dt[1][0], base[1][1] + dt[1][1], base[1][2] + dt[1][2]],
                                    ];
                                    if pq_nz {
                                        nz = true;
                                        self.rhs_cor[i][2 + u] += self.pq_step[i][u].delta_rhs(&self.path.bus_pq[i][u], w1, dt[0], dt[1]);
                                    }
                                }
                            }
                        }
                    }
                    if has_hvdc {
                        for d in 0..self.hvdc.len() {
                            let sp = &self.hvdc[d];
                            let (dtb, dtc, h_nz) = self.path.hvdc[d].mcc_dt(sp, ap_try, ad_try, lo_box, dtau_lim);
                            for k in 0..4 {
                                self.tau_hvdc_try[d][k] = [self.tau_hvdc[d][k][0] + dtb[k][0], self.tau_hvdc[d][k][1] + dtb[k][1]];
                            }
                            self.tau_hvdc_conv_try[d] = [self.tau_hvdc_conv[d][0] + dtc[0], self.tau_hvdc_conv[d][1] + dtc[1]];
                            if h_nz {
                                nz = true;
                                let dr = self.hvdc_step[d].delta_rhs(sp, &self.path.hvdc[d], dtb, dtc);
                                self.rhs_cor[sp.a][2] += dr[0]; self.rhs_cor[sp.a][3] += dr[1];
                                self.rhs_cor[sp.b][2] += dr[2]; self.rhs_cor[sp.b][3] += dr[3];
                            }
                        }
                    }
                    for g in 0..ng {
                        let i = self.gen[g][0] as usize;
                        for j in 0..2 {
                            let pair = &self.path.generators[g][j];
                            if pair.hi.slack > 0. {
                                let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                                let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                                let base = self.tau_gen[g][j];
                                self.tau_gen_try[g][j] = [base[0] + dt_lo, base[1] + dt_hi];
                                if dt_lo != 0.0 || dt_hi != 0.0 {
                                    nz = true;
                                    let ddb = dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                    self.gen_db_try[g][j] = self.gen_db[g][j] + ddb;
                                    self.rhs_cor[i][j + 2] += ddb * self.gen_step[g][j].inv;
                                } else {
                                    self.gen_db_try[g][j] = self.gen_db[g][j];
                                }
                            } else {
                                self.gen_db_try[g][j] = self.gen_db[g][j];
                            }
                        }
                    }
                    for e in 0..m {
                        if !self.lines[e][8].is_finite() { continue; }
                        let pair = &self.path.lines[e];
                        let dt0 = mcc_dt(pair[0].slack + ap_try * pair[0].ds, pair[0].z + ad_try * pair[0].dz, lo_box, dtau_lim);
                        let dt1 = mcc_dt(pair[1].slack + ap_try * pair[1].ds, pair[1].z + ad_try * pair[1].dz, lo_box, dtau_lim);
                        let base = self.tau_line[e];
                        self.tau_line_try[e] = [base[0] + dt0, base[1] + dt1];
                        let ts = &self.thermal_step[e];
                        if has_tsoft && self.thermal_soft_step[e].active {
                            let soft = &self.path.line_soft[e];
                            let w1 = self.thermal_soft_spec[e].w1;
                            let dt1_lo = if w1 > 0.0 { mcc_dt(soft.p1.lo.slack + ap_try * soft.p1.lo.ds, soft.p1.lo.z + ad_try * soft.p1.lo.dz, lo_box, dtau_lim) } else { 0.0 };
                            let dt1_hi = if w1 > 0.0 { mcc_dt(soft.p1.hi.slack + ap_try * soft.p1.hi.ds, soft.p1.hi.z + ad_try * soft.p1.hi.dz, lo_box, dtau_lim) } else { 0.0 };
                            let dt2_lo = mcc_dt(soft.p2.slack + ap_try * soft.p2.ds, soft.p2.z + ad_try * soft.p2.dz, lo_box, dtau_lim);
                            let sb = self.tau_tsoft[e];
                            self.tau_tsoft_try[e] = [sb[0] + dt1_lo, sb[1] + dt1_hi, sb[2] + dt2_lo];
                            if dt0 != 0.0 || dt1 != 0.0 || dt1_lo != 0.0 || dt1_hi != 0.0 || dt2_lo != 0.0 {
                                nz = true;
                                let (db0, db1) = self.thermal_soft_step[e].delta_mu_soft(soft, w1, [dt0, dt1], [dt1_lo, dt1_hi, dt2_lo]);
                                let [a, b] = self.ends[e];
                                self.rhs_cor[a][0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                                self.rhs_cor[a][1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                                self.rhs_cor[b][0] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                                self.rhs_cor[b][1] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                            }
                        } else if dt0 != 0.0 || dt1 != 0.0 {
                            nz = true;
                            let dq0 = dt0 / ts.denom[0]; let dq1 = dt1 / ts.denom[1];
                            let db0 = (dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho;
                            let db1 = (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho;
                            let [a, b] = self.ends[e];
                            self.rhs_cor[a][0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                            self.rhs_cor[a][1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                            self.rhs_cor[b][0] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                            self.rhs_cor[b][1] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                        }
                    }
                    if has_ang {
                        for e in 0..m {
                            let (row, pair) = &self.angles[e];
                            if pair.hi.slack > 0. {
                                let eps = Pair::angle_eps(row[0], row[1]);
                                let lo_a0 = lo_box.max(eps * pair.lo.z);
                                let lo_a1 = lo_box.max(eps * pair.hi.z);
                                let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_a0, dtau_lim);
                                let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_a1, dtau_lim);
                                let base = self.tau_ang[e];
                                self.tau_ang_try[e] = [base[0] + dt_lo, base[1] + dt_hi];
                                if dt_lo != 0.0 || dt_hi != 0.0 {
                                    nz = true;
                                    let db = dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                    let [a, b] = self.ends[e];
                                    self.rhs_cor[a][1] -= db; self.rhs_cor[b][1] += db;
                                }
                            }
                        }
                    }
                    nz
                };

                if any_nz {
                    if need_refine {
                        for i in 0..n {
                            for j in 0..4 { self.rhs_total[i][j] += self.rhs_cor[i][j]; }
                        }
                    }
                    self.plan.solve_with_factors(&mut self.rhs_cor);
                    let mut all_fin = true;
                    for i in 0..n {
                        for j in 0..4 {
                            let v = self.dx_cur[i][j] + self.rhs_cor[i][j];
                            if !v.is_finite() { all_fin = false; }
                            self.dx_try[i][j] = v;
                        }
                    }
                    if all_fin {
                        let mut mcc_ok = true;
                        if need_refine {
                            let mut dx_tmp = std::mem::take(&mut self.dx_try);
                            let rhs_tot = std::mem::take(&mut self.rhs_total);
                            let lin_res = self.plan.refine_solution(&mut dx_tmp, &rhs_tot, err, tol);
                            self.dx_try = dx_tmp;
                            self.rhs_total = rhs_tot;
                            if !lin_res.is_finite() || (lin_res > 0.05 * err.max(tol)) {
                                mcc_ok = false;
                            }
                        }
                        if mcc_ok {
                            let dx_try = std::mem::take(&mut self.dx_try);
                            let tb_try = std::mem::take(&mut self.tau_box_try);
                            let tvs_try = std::mem::take(&mut self.tau_vsoft_try);
                            let tpq_try = std::mem::take(&mut self.tau_pq_try);
                            let th_try = std::mem::take(&mut self.tau_hvdc_try);
                            let thc_try = std::mem::take(&mut self.tau_hvdc_conv_try);
                            let tg_try = std::mem::take(&mut self.tau_gen_try);
                            let tl_try = std::mem::take(&mut self.tau_line_try);
                            let tts_try = std::mem::take(&mut self.tau_tsoft_try);
                            let ta_try = std::mem::take(&mut self.tau_ang_try);
                            let gdb_try = std::mem::take(&mut self.gen_db_try);
                            let step_try = self.eval_directions(
                                &dx_try, &tb_try, &tvs_try, &tpq_try, &th_try, &thc_try,
                                &tg_try, &tl_try, &tts_try, &ta_try, &gdb_try, 0.995,
                            );
                            self.dx_try = dx_try; self.tau_box_try = tb_try; self.tau_vsoft_try = tvs_try;
                            self.tau_pq_try = tpq_try; self.tau_hvdc_try = th_try; self.tau_hvdc_conv_try = thc_try;
                            self.tau_gen_try = tg_try; self.tau_line_try = tl_try; self.tau_tsoft_try = tts_try;
                            self.tau_ang_try = ta_try; self.gen_db_try = gdb_try;
                            if step_try[0].min(step_try[1]) > alpha_min + 0.025 {
                                std::mem::swap(&mut self.dx_cur, &mut self.dx_try);
                                std::mem::swap(&mut self.tau_box, &mut self.tau_box_try);
                                std::mem::swap(&mut self.tau_vsoft, &mut self.tau_vsoft_try);
                                std::mem::swap(&mut self.tau_pq, &mut self.tau_pq_try);
                                std::mem::swap(&mut self.tau_hvdc, &mut self.tau_hvdc_try);
                                std::mem::swap(&mut self.tau_hvdc_conv, &mut self.tau_hvdc_conv_try);
                                std::mem::swap(&mut self.tau_gen, &mut self.tau_gen_try);
                                std::mem::swap(&mut self.tau_line, &mut self.tau_line_try);
                                std::mem::swap(&mut self.tau_tsoft, &mut self.tau_tsoft_try);
                                std::mem::swap(&mut self.tau_ang, &mut self.tau_ang_try);
                                std::mem::swap(&mut self.gen_db, &mut self.gen_db_try);
                                step = step_try;
                            } else {
                                recompute_adv = true;
                            }
                        }
                    }
                }
            }
        }

        // 5. Physical primal step trust guard (cold path only; recovery uses pure monotone step)
        let mut max_dv = 0.0f64; let mut max_da = 0.0f64; let mut max_dx = 0.0f64;
        for r in &self.dx_cur {
            max_dv = max_dv.max(r[0].abs()); max_da = max_da.max(r[1].abs());
            max_dx = max_dx.max(r[0].abs().max(r[1].abs()));
        }
        if !RECOVERY {
            if step[0] * max_dv > 0.30 { step[0] = (0.30 / max_dv).min(step[0]); }
            if step[0] * max_da > 0.65 { step[0] = (0.65 / max_da).min(step[0]); }
        }

        // 6. Parallel Fused Advance (with proper else fallback & active-only complementarity count!)
        let dx = &self.dx_cur;
        let mut new_prod = 0.0f64;
        let mut new_cnt = 0usize;

        if let Some(pool) = pool_opt {
            let nw = nw_cfg.min(16);
            let mut partials = [(0.0f64, 0usize); 16];
            let p_ptr = partials.as_mut_ptr() as usize;
            let bus_ptr = bus.as_mut_ptr() as usize;
            let gen_ptr = gen.as_mut_ptr() as usize;
            let th_ptr = self.thermal_sorted.as_mut_ptr() as usize;
            let boxes_ptr = self.path.boxes.as_mut_ptr() as usize;
            let vsoft_ptr = self.path.bus_vsoft.as_mut_ptr() as usize;
            let pq_state_ptr = self.path.bus_pq.as_mut_ptr() as usize;
            let gens_ptr = self.path.generators.as_mut_ptr() as usize;
            let lines_p_ptr = self.path.lines.as_mut_ptr() as usize;
            let lsoft_ptr = self.path.line_soft.as_mut_ptr() as usize;
            let ang_ptr = self.angles.as_mut_ptr() as usize;
            let box_step = &self.box_step;
            let vsoft_spec = &self.voltage_soft_spec;
            let vsoft_step = &self.vsoft_step;
            let pq_spec = &self.bus_pq_spec;
            let pq_step = &self.pq_step;
            let tsoft_spec = &self.thermal_soft_spec;
            let gen_bus = &self.gen_bus;
            let gen_step = &self.gen_step;
            let gen_db = &self.gen_db;
            let has_rate = &self.line_has_rate;
            let all_rated = self.all_lines_rated;
            let ends = &self.ends;
            let thermal_step = &self.thermal_step;
            let thermal_soft_step = &self.thermal_soft_step;
            let tau_box = &self.tau_box;
            let tau_vsoft = &self.tau_vsoft;
            let tau_pq = &self.tau_pq;
            let tau_gen = &self.tau_gen;
            let tau_line = &self.tau_line;
            let tau_tsoft = &self.tau_tsoft;
            let tau_ang = &self.tau_ang;
            pool.run(nw, |tid, n_w| {
                let mut pr = 0.0f64;
                let mut cnt = 0usize;
                let i0 = n * tid / n_w; let i1 = n * (tid + 1) / n_w;
                let g0 = ng * tid / n_w; let g1 = ng * (tid + 1) / n_w;
                let e0 = m * tid / n_w; let e1 = m * (tid + 1) / n_w;
                let a0 = na * tid / n_w; let a1 = na * (tid + 1) / n_w;

                let bus_sl = unsafe { slice::from_raw_parts_mut((bus_ptr as *mut [f64; 6]).add(i0), i1 - i0) };
                let boxes_sl = unsafe { slice::from_raw_parts_mut((boxes_ptr as *mut [Pair; 2]).add(i0), i1 - i0) };
                let vsoft_sl = unsafe { slice::from_raw_parts_mut((vsoft_ptr as *mut VoltageSoftState).add(i0), i1 - i0) };
                let gen_sl = unsafe { slice::from_raw_parts_mut((gen_ptr as *mut V).add(g0), g1 - g0) };
                let gens_sl = unsafe { slice::from_raw_parts_mut((gens_ptr as *mut [Pair; 2]).add(g0), g1 - g0) };
                let th_sl = unsafe { slice::from_raw_parts_mut((th_ptr as *mut [f64; 2]).add(e0), e1 - e0) };
                let lp_sl = unsafe { slice::from_raw_parts_mut((lines_p_ptr as *mut [Interior; 2]).add(e0), e1 - e0) };
                let ls_sl = unsafe { slice::from_raw_parts_mut((lsoft_ptr as *mut ThermalSoftState).add(e0), e1 - e0) };

                if recompute_adv {
                    if na > 0 {
                        let ang_sl = unsafe { slice::from_raw_parts_mut((ang_ptr as *mut ([f64; 3], Pair)).add(a0), a1 - a0) };
                        for (off, (row, pair)) in ang_sl.iter_mut().enumerate() {
                            let e = a0 + off;
                            if pair.hi.slack > 0. {
                                let [a, b] = ends[e];
                                let d = dx[a][1] - dx[b][1];
                                let (ds_lo, dz_lo) = pair.lo.eval_dir(-d, tau_ang[e][0]);
                                let (ds_hi, dz_hi) = pair.hi.eval_dir(d, tau_ang[e][1]);
                                row[2] = pair.hi.advance_with(ds_hi, dz_hi, step) - pair.lo.advance_with(ds_lo, dz_lo, step);
                                let eps = Pair::angle_eps(row[0], row[1]);
                                pr += pair.lo.z * (pair.lo.slack - eps).max(0.) + pair.hi.z * (pair.hi.slack - eps).max(0.);
                                cnt += 2;
                            } else { row[2] = 0.0; }
                        }
                    }
                    for off in 0..(i1 - i0) {
                        let i = i0 + off;
                        let x = &mut bus_sl[off];
                        let pairs = &mut boxes_sl[off];
                        let d0 = dx[i][0];
                        x[0] += step[0] * d0;
                        x[2] += step[1] * dx[i][2];
                        if has_vsoft && vsoft_spec[i].enabled {
                            let w1 = vsoft_spec[i].w1;
                            let mut dummy = [1.0; 2];
                            let vs = &mut vsoft_sl[off];
                            vsoft_step[i].lo.eval_dir(-d0, &mut pairs[0].lo, &mut vs.lo, w1, tau_box[i][0][0], tau_vsoft[i][0], 1.0, &mut dummy);
                            vsoft_step[i].hi.eval_dir(d0, &mut pairs[0].hi, &mut vs.hi, w1, tau_box[i][0][1], tau_vsoft[i][1], 1.0, &mut dummy);
                            x[4] = pairs[0].hi.advance(step) - pairs[0].lo.advance(step);
                            pr += pairs[0].lo.z * pairs[0].lo.slack + pairs[0].hi.z * pairs[0].hi.slack;
                            cnt += 2;
                            let (pl, cl) = vs.lo.advance(step, w1);
                            let (ph, ch) = vs.hi.advance(step, w1);
                            pr += pl + ph;
                            cnt += cl + ch;
                        } else if pairs[0].hi.slack > 0. {
                            let (ds_lo, dz_lo) = pairs[0].lo.eval_dir(-d0, tau_box[i][0][0]);
                            let (ds_hi, dz_hi) = pairs[0].hi.eval_dir(d0, tau_box[i][0][1]);
                            x[4] = pairs[0].hi.advance_with(ds_hi, dz_hi, step) - pairs[0].lo.advance_with(ds_lo, dz_lo, step);
                            pr += pairs[0].lo.z * pairs[0].lo.slack + pairs[0].hi.z * pairs[0].hi.slack;
                            cnt += 2;
                        } else {
                            x[4] += step[1] * (box_step[i][0].at(d0) - x[4]);
                        }
                        let d1 = dx[i][1];
                        x[1] += step[0] * d1;
                        x[3] += step[1] * dx[i][3];
                        if pairs[1].hi.slack > 0. {
                            let (ds_lo, dz_lo) = pairs[1].lo.eval_dir(-d1, tau_box[i][1][0]);
                            let (ds_hi, dz_hi) = pairs[1].hi.eval_dir(d1, tau_box[i][1][1]);
                            x[5] = pairs[1].hi.advance_with(ds_hi, dz_hi, step) - pairs[1].lo.advance_with(ds_lo, dz_lo, step);
                            pr += pairs[1].lo.z * pairs[1].lo.slack + pairs[1].hi.z * pairs[1].hi.slack;
                            cnt += 2;
                        } else {
                            x[5] += step[1] * (box_step[i][1].at(d1) - x[5]);
                        }
                        if has_pqsoft {
                            let pq_st = unsafe { &mut *(pq_state_ptr as *mut [BusPqChannelState; 2]).add(i) };
                            for u in 0..2 {
                                if pq_spec[i][u].enabled {
                                    let w1 = pq_spec[i][u].w1;
                                    let mut dummy = [1.0; 2];
                                    pq_step[i][u].eval_dir(dx[i][2 + u], &mut pq_st[u], w1, tau_pq[i][u][0], tau_pq[i][u][1], 1.0, &mut dummy);
                                    let (pp, cp) = pq_st[u].pos.advance(step, w1);
                                    let (pn, cn) = pq_st[u].neg.advance(step, w1);
                                    pr += pp + pn; cnt += cp + cn;
                                }
                            }
                        }
                    }
                    for off in 0..(g1 - g0) {
                        let g = g0 + off;
                        let i = gen_bus[g] as usize;
                        let x = &mut gen_sl[off];
                        let pairs = &mut gens_sl[off];
                        for j in 0..2 {
                            let s = gen_step[g][j];
                            let delta = (s.r - s.inv * gen_db[g][j]) - s.inv * dx[i][2 + j];
                            x[j] += step[0] * delta;
                            let pair = &mut pairs[j];
                            if pair.hi.slack > 0. {
                                let (ds_lo, dz_lo) = pair.lo.eval_dir(-delta, tau_gen[g][j][0]);
                                let (ds_hi, dz_hi) = pair.hi.eval_dir(delta, tau_gen[g][j][1]);
                                x[j + 2] = pair.hi.advance_with(ds_hi, dz_hi, step) - pair.lo.advance_with(ds_lo, dz_lo, step);
                                pr += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                                cnt += 2;
                            } else {
                                x[j + 2] += step[1] * (s.bound.at(delta) - x[j + 2]);
                            }
                        }
                    }
                    for off in 0..(e1 - e0) {
                        let e = e0 + off;
                        if !all_rated && has_rate[e] == 0 { continue; }
                        let [a, b] = ends[e];
                        let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
                        let ts = &thermal_step[e];
                        let pair = &mut lp_sl[off];
                        if has_tsoft && thermal_soft_step[e].active {
                            let w1 = tsoft_spec[e].w1;
                            let mut dummy = [1.0; 2];
                            let soft = &mut ls_sl[off];
                            thermal_soft_step[e].eval_soft_dir(ts, dx_ab, pair, soft, w1, tau_line[e], tau_tsoft[e], 1.0, &mut dummy);
                            th_sl[off][0] = pair[0].advance(step);
                            th_sl[off][1] = pair[1].advance(step);
                            pr += pair[0].z * pair[0].slack + pair[1].z * pair[1].slack;
                            cnt += 2;
                            let (ps, cs) = soft.advance(step, w1);
                            pr += ps; cnt += cs;
                        } else {
                            let jdx0 = dot4(ts.jac[0], dx_ab);
                            let jdx1 = dot4(ts.jac[1], dx_ab);
                            let q0 = (tau_line[e][0] - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                            let q1 = (tau_line[e][1] - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                            let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                            let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                            let ds0 = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                            let ds1 = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                            th_sl[off][0] = pair[0].advance_with(ds0, dz0, step);
                            th_sl[off][1] = pair[1].advance_with(ds1, dz1, step);
                            pr += pair[0].z * pair[0].slack + pair[1].z * pair[1].slack;
                            cnt += 2;
                        }
                    }
                } else {
                    if na > 0 {
                        let ang_sl = unsafe { slice::from_raw_parts_mut((ang_ptr as *mut ([f64; 3], Pair)).add(a0), a1 - a0) };
                        for (row, pair) in ang_sl.iter_mut() {
                            if pair.hi.slack > 0. {
                                row[2] = pair.hi.advance(step) - pair.lo.advance(step);
                                let eps = Pair::angle_eps(row[0], row[1]);
                                pr += pair.lo.z * (pair.lo.slack - eps).max(0.) + pair.hi.z * (pair.hi.slack - eps).max(0.);
                                cnt += 2;
                            } else {
                                row[2] = 0.0;
                            }
                        }
                    }
                    for off in 0..(i1 - i0) {
                        let i = i0 + off;
                        let x = &mut bus_sl[off];
                        let pairs = &mut boxes_sl[off];
                        x[0] += step[0] * dx[i][0];
                        x[2] += step[1] * dx[i][2];
                        if has_vsoft && vsoft_spec[i].enabled {
                            let w1 = vsoft_spec[i].w1;
                            let vs = &mut vsoft_sl[off];
                            x[4] = pairs[0].hi.advance(step) - pairs[0].lo.advance(step);
                            pr += pairs[0].lo.z * pairs[0].lo.slack + pairs[0].hi.z * pairs[0].hi.slack;
                            cnt += 2;
                            let (pl, cl) = vs.lo.advance(step, w1);
                            let (ph, ch) = vs.hi.advance(step, w1);
                            pr += pl + ph; cnt += cl + ch;
                        } else if pairs[0].hi.slack > 0. {
                            x[4] = pairs[0].hi.advance(step) - pairs[0].lo.advance(step);
                            pr += pairs[0].lo.z * pairs[0].lo.slack + pairs[0].hi.z * pairs[0].hi.slack;
                            cnt += 2;
                        } else {
                            let proposed = box_step[i][0].at(dx[i][0]);
                            x[4] += step[1] * (proposed - x[4]);
                        }
                        x[1] += step[0] * dx[i][1];
                        x[3] += step[1] * dx[i][3];
                        if pairs[1].hi.slack > 0. {
                            x[5] = pairs[1].hi.advance(step) - pairs[1].lo.advance(step);
                            pr += pairs[1].lo.z * pairs[1].lo.slack + pairs[1].hi.z * pairs[1].hi.slack;
                            cnt += 2;
                        } else {
                            let proposed = box_step[i][1].at(dx[i][1]);
                            x[5] += step[1] * (proposed - x[5]);
                        }
                        if has_pqsoft {
                            let pq_st = unsafe { &mut *(pq_state_ptr as *mut [BusPqChannelState; 2]).add(i) };
                            for u in 0..2 {
                                if pq_spec[i][u].enabled {
                                    let w1 = pq_spec[i][u].w1;
                                    let (pp, cp) = pq_st[u].pos.advance(step, w1);
                                    let (pn, cn) = pq_st[u].neg.advance(step, w1);
                                    pr += pp + pn; cnt += cp + cn;
                                }
                            }
                        }
                    }
                    for off in 0..(g1 - g0) {
                        let g = g0 + off;
                        let i = gen_bus[g] as usize;
                        let x = &mut gen_sl[off];
                        let pairs = &mut gens_sl[off];
                        for j in 0..2 {
                            let s = gen_step[g][j];
                            let delta = if RECOVERY {
                                s.r - s.inv * dx[i][2 + j]
                            } else {
                                (s.r - s.inv * gen_db[g][j]) - s.inv * dx[i][2 + j]
                            };
                            x[j] += step[0] * delta;
                            let pair = &mut pairs[j];
                            if pair.hi.slack > 0. {
                                x[j + 2] = pair.hi.advance(step) - pair.lo.advance(step);
                                pr += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                                cnt += 2;
                            } else {
                                x[j + 2] += step[1] * (s.bound.at(delta) - x[j + 2]);
                            }
                        }
                    }
                    for off in 0..(e1 - e0) {
                        let e = e0 + off;
                        if !all_rated && has_rate[e] == 0 { continue; }
                        let pair = &mut lp_sl[off];
                        th_sl[off][0] = pair[0].advance(step);
                        th_sl[off][1] = pair[1].advance(step);
                        pr += pair[0].z * pair[0].slack + pair[1].z * pair[1].slack;
                        cnt += 2;
                        if has_tsoft && thermal_soft_step[e].active {
                            let (ps, cs) = ls_sl[off].advance(step, tsoft_spec[e].w1);
                            pr += ps; cnt += cs;
                        }
                    }
                }
                unsafe { *(p_ptr as *mut (f64, usize)).add(tid) = (pr, cnt); }
            });
            for t in 0..nw { new_prod += partials[t].0; new_cnt += partials[t].1; }
            if has_hvdc {
                for d in 0..self.hvdc.len() {
                    let sp = &self.hvdc[d];
                    if recompute_adv {
                        let dl_ab = [dx[sp.a][2], dx[sp.a][3], dx[sp.b][2], dx[sp.b][3]];
                        let mut dummy = [1.0; 2];
                        self.hvdc_step[d].eval_dir(sp, dl_ab, &mut self.path.hvdc[d], self.tau_hvdc[d], self.tau_hvdc_conv[d], 1.0, &mut dummy);
                    }
                    let (ph, ch) = self.hvdc_step[d].advance(sp, &mut self.path.hvdc[d], &mut hvdc_io[d], step);
                    new_prod += ph; new_cnt += ch;
                }
            }
        } else if recompute_adv {
            let path = &mut self.path;
            for (e, (row, pair)) in self.angles.iter_mut().enumerate() {
                if pair.hi.slack > 0. {
                    let [a, b] = self.ends[e];
                    let d = dx[a][1] - dx[b][1];
                    let (ds_lo, dz_lo) = pair.lo.eval_dir(-d, self.tau_ang[e][0]);
                    let (ds_hi, dz_hi) = pair.hi.eval_dir(d, self.tau_ang[e][1]);
                    row[2] = pair.hi.advance_with(ds_hi, dz_hi, step) - pair.lo.advance_with(ds_lo, dz_lo, step);
                    let eps = Pair::angle_eps(row[0], row[1]);
                    new_prod += pair.lo.z * (pair.lo.slack - eps).max(0.) + pair.hi.z * (pair.hi.slack - eps).max(0.);
                    new_cnt += 2;
                } else {
                    row[2] = 0.0;
                }
            }
            for (i, x) in bus.iter_mut().enumerate() {
                let d0 = dx[i][0];
                x[0] += step[0] * d0;
                x[2] += step[1] * dx[i][2];
                if has_vsoft && self.voltage_soft_spec[i].enabled {
                    let w1 = self.voltage_soft_spec[i].w1;
                    let mut dummy = [1.0; 2];
                    let pair = &mut path.boxes[i][0];
                    let vs = &mut path.bus_vsoft[i];
                    self.vsoft_step[i].lo.eval_dir(-d0, &mut pair.lo, &mut vs.lo, w1, self.tau_box[i][0][0], self.tau_vsoft[i][0], 1.0, &mut dummy);
                    self.vsoft_step[i].hi.eval_dir(d0, &mut pair.hi, &mut vs.hi, w1, self.tau_box[i][0][1], self.tau_vsoft[i][1], 1.0, &mut dummy);
                    x[4] = pair.hi.advance(step) - pair.lo.advance(step);
                    new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                    new_cnt += 2;
                    let (pl, cl) = vs.lo.advance(step, w1);
                    let (ph, ch) = vs.hi.advance(step, w1);
                    new_prod += pl + ph; new_cnt += cl + ch;
                } else {
                    let pair = &mut path.boxes[i][0];
                    if pair.hi.slack > 0. {
                        let (ds_lo, dz_lo) = pair.lo.eval_dir(-d0, self.tau_box[i][0][0]);
                        let (ds_hi, dz_hi) = pair.hi.eval_dir(d0, self.tau_box[i][0][1]);
                        x[4] = pair.hi.advance_with(ds_hi, dz_hi, step) - pair.lo.advance_with(ds_lo, dz_lo, step);
                        new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                        new_cnt += 2;
                    } else {
                        let proposed = self.box_step[i][0].at(d0);
                        x[4] += step[1] * (proposed - x[4]);
                    }
                }
                let d1 = dx[i][1];
                x[1] += step[0] * d1;
                x[3] += step[1] * dx[i][3];
                let pair = &mut path.boxes[i][1];
                if pair.hi.slack > 0. {
                    let (ds_lo, dz_lo) = pair.lo.eval_dir(-d1, self.tau_box[i][1][0]);
                    let (ds_hi, dz_hi) = pair.hi.eval_dir(d1, self.tau_box[i][1][1]);
                    x[5] = pair.hi.advance_with(ds_hi, dz_hi, step) - pair.lo.advance_with(ds_lo, dz_lo, step);
                    new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                    new_cnt += 2;
                } else {
                    let proposed = self.box_step[i][1].at(d1);
                    x[5] += step[1] * (proposed - x[5]);
                }
                if has_pqsoft {
                    for u in 0..2 {
                        if self.bus_pq_spec[i][u].enabled {
                            let w1 = self.bus_pq_spec[i][u].w1;
                            let mut dummy = [1.0; 2];
                            let pq = &mut path.bus_pq[i][u];
                            self.pq_step[i][u].eval_dir(dx[i][2 + u], pq, w1, self.tau_pq[i][u][0], self.tau_pq[i][u][1], 1.0, &mut dummy);
                            let (pp, cp) = pq.pos.advance(step, w1);
                            let (pn, cn) = pq.neg.advance(step, w1);
                            new_prod += pp + pn; new_cnt += cp + cn;
                        }
                    }
                }
            }
            if has_hvdc {
                for d in 0..self.hvdc.len() {
                    let sp = &self.hvdc[d];
                    let dl_ab = [dx[sp.a][2], dx[sp.a][3], dx[sp.b][2], dx[sp.b][3]];
                    let mut dummy = [1.0; 2];
                    self.hvdc_step[d].eval_dir(sp, dl_ab, &mut path.hvdc[d], self.tau_hvdc[d], self.tau_hvdc_conv[d], 1.0, &mut dummy);
                    let (ph, ch) = self.hvdc_step[d].advance(sp, &mut path.hvdc[d], &mut hvdc_io[d], step);
                    new_prod += ph; new_cnt += ch;
                }
            }
            for (g, x) in gen.iter_mut().enumerate() {
                let i = self.gen[g][0] as usize;
                for j in 0..2 {
                    let s = self.gen_step[g][j];
                    let delta = (s.r - s.inv * self.gen_db[g][j]) - s.inv * dx[i][2 + j];
                    x[j] += step[0] * delta;
                    let pair = &mut path.generators[g][j];
                    if pair.hi.slack > 0. {
                        let (ds_lo, dz_lo) = pair.lo.eval_dir(-delta, self.tau_gen[g][j][0]);
                        let (ds_hi, dz_hi) = pair.hi.eval_dir(delta, self.tau_gen[g][j][1]);
                        x[j + 2] = pair.hi.advance_with(ds_hi, dz_hi, step) - pair.lo.advance_with(ds_lo, dz_lo, step);
                        new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                        new_cnt += 2;
                    } else {
                        x[j + 2] += step[1] * (s.bound.at(delta) - x[j + 2]);
                    }
                }
            }
            for (e, mu_e) in self.thermal_sorted.iter_mut().enumerate() {
                if !self.lines[e][8].is_finite() { continue; }
                let [a, b] = self.ends[e];
                let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
                let ts = &self.thermal_step[e];
                let pair = &mut path.lines[e];
                if has_tsoft && self.thermal_soft_step[e].active {
                    let w1 = self.thermal_soft_spec[e].w1;
                    let mut dummy = [1.0; 2];
                    let soft = &mut path.line_soft[e];
                    self.thermal_soft_step[e].eval_soft_dir(ts, dx_ab, pair, soft, w1, self.tau_line[e], self.tau_tsoft[e], 1.0, &mut dummy);
                    mu_e[0] = pair[0].advance(step);
                    mu_e[1] = pair[1].advance(step);
                    new_prod += pair[0].z * pair[0].slack + pair[1].z * pair[1].slack;
                    new_cnt += 2;
                    let (ps, cs) = soft.advance(step, w1);
                    new_prod += ps; new_cnt += cs;
                } else {
                    let jdx0 = dot4(ts.jac[0], dx_ab);
                    let jdx1 = dot4(ts.jac[1], dx_ab);
                    let q0 = (self.tau_line[e][0] - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                    let q1 = (self.tau_line[e][1] - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                    let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                    let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                    let ds0 = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                    let ds1 = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                    mu_e[0] = pair[0].advance_with(ds0, dz0, step);
                    mu_e[1] = pair[1].advance_with(ds1, dz1, step);
                    new_prod += pair[0].z * pair[0].slack + pair[1].z * pair[1].slack;
                    new_cnt += 2;
                }
            }
        } else {
            let path = &mut self.path;
            for (row, pair) in &mut self.angles {
                if pair.hi.slack > 0. {
                    row[2] = pair.hi.advance(step) - pair.lo.advance(step);
                    let eps = Pair::angle_eps(row[0], row[1]);
                    new_prod += pair.lo.z * (pair.lo.slack - eps).max(0.) + pair.hi.z * (pair.hi.slack - eps).max(0.);
                    new_cnt += 2;
                } else {
                    row[2] = 0.0;
                }
            }
            for (i, x) in bus.iter_mut().enumerate() {
                x[0] += step[0] * dx[i][0];
                x[2] += step[1] * dx[i][2];
                if has_vsoft && self.voltage_soft_spec[i].enabled {
                    let w1 = self.voltage_soft_spec[i].w1;
                    let pair = &mut path.boxes[i][0];
                    let vs = &mut path.bus_vsoft[i];
                    x[4] = pair.hi.advance(step) - pair.lo.advance(step);
                    new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                    new_cnt += 2;
                    let (pl, cl) = vs.lo.advance(step, w1);
                    let (ph, ch) = vs.hi.advance(step, w1);
                    new_prod += pl + ph; new_cnt += cl + ch;
                } else {
                    let pair = &mut path.boxes[i][0];
                    if pair.hi.slack > 0. {
                        x[4] = pair.hi.advance(step) - pair.lo.advance(step);
                        new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                        new_cnt += 2;
                    } else {
                        let proposed = self.box_step[i][0].at(dx[i][0]);
                        x[4] += step[1] * (proposed - x[4]);
                    }
                }
                x[1] += step[0] * dx[i][1];
                x[3] += step[1] * dx[i][3];
                let pair = &mut path.boxes[i][1];
                if pair.hi.slack > 0. {
                    x[5] = pair.hi.advance(step) - pair.lo.advance(step);
                    new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                    new_cnt += 2;
                } else {
                    let proposed = self.box_step[i][1].at(dx[i][1]);
                    x[5] += step[1] * (proposed - x[5]);
                }
                if has_pqsoft {
                    for u in 0..2 {
                        if self.bus_pq_spec[i][u].enabled {
                            let w1 = self.bus_pq_spec[i][u].w1;
                            let pq = &mut path.bus_pq[i][u];
                            let (pp, cp) = pq.pos.advance(step, w1);
                            let (pn, cn) = pq.neg.advance(step, w1);
                            new_prod += pp + pn; new_cnt += cp + cn;
                        }
                    }
                }
            }
            if has_hvdc {
                for d in 0..self.hvdc.len() {
                    let sp = &self.hvdc[d];
                    let (ph, ch) = self.hvdc_step[d].advance(sp, &mut path.hvdc[d], &mut hvdc_io[d], step);
                    new_prod += ph; new_cnt += ch;
                }
            }
            for (g, x) in gen.iter_mut().enumerate() {
                let i = self.gen[g][0] as usize;
                for j in 0..2 {
                    let s = self.gen_step[g][j];
                    let delta = if RECOVERY {
                        s.r - s.inv * dx[i][2 + j]
                    } else {
                        (s.r - s.inv * self.gen_db[g][j]) - s.inv * dx[i][2 + j]
                    };
                    x[j] += step[0] * delta;
                    let pair = &mut path.generators[g][j];
                    if pair.hi.slack > 0. {
                        x[j + 2] = pair.hi.advance(step) - pair.lo.advance(step);
                        new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                        new_cnt += 2;
                    } else {
                        x[j + 2] += step[1] * (s.bound.at(delta) - x[j + 2]);
                    }
                }
            }
            for (e, mu_e) in self.thermal_sorted.iter_mut().enumerate() {
                if !self.lines[e][8].is_finite() { continue; }
                for j in 0..2 {
                    let s = &mut path.lines[e][j];
                    mu_e[j] = s.advance(step);
                    new_prod += s.z * s.slack;
                    new_cnt += 1;
                }
                if has_tsoft && self.thermal_soft_step[e].active {
                    let (ps, cs) = path.line_soft[e].advance(step, self.thermal_soft_spec[e].w1);
                    new_prod += ps; new_cnt += cs;
                }
            }
        }
        // Restore v8's 3x RECOVERY centering (0.45 * mu vs 0.15 * mu) for monotone central-path stability,
        // and gate target collapse in RECOVERY while power-balance / stationarity residual remains large.
        let old_target = self.path.target;
        let center_mult = if RECOVERY { 0.45 } else { 0.15 };
        self.path.target = (center_mult * new_prod / (new_cnt.max(1) as f64)).max(tau_floor);
        if RECOVERY && res > 1e-3 && res > 10.0 * old_target {
            self.path.target = self.path.target.max(old_target);
        }
        self.path.push = 0.;
        Some((step[0].min(step[1]), max_dx, false))
    }

    fn scaled_soft_cost(
        &self,
        line_soft: &[ThermalSoftState],
        bus_vsoft: &[VoltageSoftState],
        bus_pq: &[[BusPqChannelState; 2]],
    ) -> f64 {
        let mut cost = 0.0f64;
        if self.has_soft_thermal {
            for (e, sp) in self.thermal_soft_spec.iter().enumerate() {
                if sp.enabled && self.lines[e][8].is_finite() {
                    let st = &line_soft[e];
                    cost += sp.c1 * st.s1.max(0.0) + sp.c2 * st.s2.max(0.0);
                }
            }
        }
        if self.has_soft_voltage {
            for (i, sp) in self.voltage_soft_spec.iter().enumerate() {
                if sp.enabled {
                    let st = &bus_vsoft[i];
                    cost += sp.c1 * (st.lo.s1.max(0.0) + st.hi.s1.max(0.0))
                        + sp.c2 * (st.lo.s2.max(0.0) + st.hi.s2.max(0.0));
                }
            }
        }
        if self.has_soft_bus_pq && bus_pq.len() == self.buses.len() {
            for (i, sp_pair) in self.bus_pq_spec.iter().enumerate() {
                for u in 0..2 {
                    let sp = sp_pair[u];
                    if sp.enabled {
                        let st = &bus_pq[i][u];
                        cost += sp.c1 * (st.pos.s1.max(0.0) + st.neg.s1.max(0.0))
                            + sp.c2 * (st.pos.s2.max(0.0) + st.neg.s2.max(0.0));
                    }
                }
            }
        }
        cost
    }

    fn scaled_hvdc_cost(&self, hvdc_io: &[[f64; 6]], hvdc_st: &[HvdcState]) -> f64 {
        if !self.has_hvdc {
            return 0.0;
        }
        let mut cost = 0.0f64;
        for (d, sp) in self.hvdc.iter().enumerate() {
            if sp.c1 == 0.0 && sp.c2 == 0.0 {
                continue;
            }
            if sp.bidir_lin_loss {
                let pp = hvdc_st[d].p_pos;
                let pn = hvdc_st[d].p_neg;
                cost += (sp.c2 * pp + sp.c1) * pp + (sp.c2 * pn - sp.c1) * pn;
            } else {
                let p = hvdc_io[d][0];
                cost += (sp.c2 * p + sp.c1) * p;
            }
        }
        cost
    }

    fn scaled_cost_delta(
        &self,
        gen_a: &[V],
        gen_b: &[V],
        hvdc_a: &[[f64; 6]],
        hvdc_b: &[[f64; 6]],
        hvdc_st_a: &[HvdcState],
        lsoft_a: &[ThermalSoftState],
        vsoft_a: &[VoltageSoftState],
        pq_a: &[[BusPqChannelState; 2]],
    ) -> f64 {
        let mut delta = 0.0f64;
        for g in 0..self.gen.len() {
            let pa = gen_a[g][0];
            let pb = gen_b[g][0];
            let c2 = self.gen[g][5];
            let c1 = self.gen[g][6];
            delta += (pb - pa) * (c1 + c2 * (pa + pb));
        }
        delta += self.scaled_hvdc_cost(hvdc_b, &self.path.hvdc)
            - self.scaled_hvdc_cost(hvdc_a, hvdc_st_a);
        delta += self.scaled_soft_cost(&self.path.line_soft, &self.path.bus_vsoft, &self.path.bus_pq)
            - self.scaled_soft_cost(lsoft_a, vsoft_a, pq_a);
        delta
    }

    fn run_ipm_loop<const RECOVERY: bool>(
        &mut self,
        load: &[[f64; 2]],
        bus: &mut [[f64; 6]],
        gen: &mut [V],
        hvdc_io: &mut [[f64; 6]],
        steps: usize,
        damping: f64,
        tol: f64,
        push: f64,
        trace: &mut [f64],
        deadline: Option<std::time::Instant>,
    ) -> i32 {
        let n = self.buses.len();
        self.path.push = push;
        self.path.target = push * push;
        let mut reg = damping;
        let mut last_reg = 0.;
        let mut thermal_cap = THERMAL_HESS_CAP;
        let mut last_alpha = 0.0f64;
        let mut last_max_dx = f64::INFINITY;

        let prof = std::env::var_os("OPF_PROFILE").is_some();
        let mut t_assem = 0.0f64;
        let mut t_fac = 0.0f64;
        let mut t_meh = 0.0f64;
        let mut total_shifts = 0usize;
        let mut iters_done = 0usize;
        let mut inertia_active = RECOVERY;
        let mut inertia_age = 0usize;
        let mut err_hist = std::mem::take(&mut self.solve_scratch.err_hist);
        err_hist.clear();
        let mut stall_streak = 0usize;
        let mut rec_stall_streak = 0usize;
        let mut was_retry = false;

        let tau_floor = complementarity_floor(tol);

        let mut rc: i32 = -1;
        for k in 0..=steps {
            if let Some(dl) = deadline {
                if std::time::Instant::now() >= dl {
                    rc = -(k as i32) - 1;
                    break;
                }
            }
            let target_rhs = if RECOVERY { self.path.target.max(tau_floor) } else { 0.0 };
            let ts0 = if prof { Some(std::time::Instant::now()) } else { None };
            let (err, angle_viol, res) = self.assemble_affine(bus, gen, hvdc_io, load, reg, thermal_cap, target_rhs);
            if let Some(t) = ts0 { t_assem += t.elapsed().as_secs_f64() * 1000.0; }
            trace[k] = err;
            if !err.is_finite() || !angle_viol.is_finite() || !res.is_finite() {
                if prof {
                    eprintln!(
                        "PROF NAN n={} nt={} it={} err={:.2e} angv={:.2e} assem={:.1}ms fac={:.1}ms meh={:.1}ms shifts={}",
                        n, self.plan.n_threads, iters_done, err, angle_viol, t_assem, t_fac, t_meh, total_shifts
                    );
                }
                rc = -(k as i32) - 1;
                break;
            }
            if !was_retry {
                err_hist.push(err);
            }
            if err < tol && angle_viol == 0.0 {
                if prof {
                    eprintln!(
                        "PROF n={} nt={} it={} assem={:.1}ms fac={:.1}ms meh={:.1}ms shifts={} sn={} sub={} trunk={} blks={} par_bck={}",
                        n, self.plan.n_threads, iters_done, t_assem, t_fac, t_meh, total_shifts,
                        self.plan.sym.supernodes.len(), self.plan.subtrees.len(), self.plan.trunk_sns.len(),
                        self.plan.blocks.len(), self.plan.use_par_bck
                    );
                }
                rc = k as i32;
                break;
            }
            if k == steps || err > 1e8 {
                if prof {
                    eprintln!(
                        "PROF FAIL n={} nt={} it={} err={:.2e} assem={:.1}ms fac={:.1}ms meh={:.1}ms shifts={}",
                        n, self.plan.n_threads, iters_done, err, t_assem, t_fac, t_meh, total_shifts
                    );
                }
                rc = -(k as i32) - 1;
                break;
            }

            // Adaptive lazy local inertia control (windowed saddle detector):
            // Start cold with pure unperturbed Newton-Mehrotra (optimal on API & normal grids).
            // Engage local pivot inertia only if truly stalled over a sliding window
            // (never fooled by iter-1 transients) or on an extreme >200x iter-1 blowup, and
            // release to exact unperturbed Newton polish once inside the local basin (err <= 1e-2).
            // If cold remains completely flat for 40 straight iterations after inertia engaged,
            // hand off early to monotone recovery instead of burning dead iterations.
            if !RECOVERY && !was_retry {
                let eh_len = err_hist.len();
                if !inertia_active {
                    if eh_len >= 2 && eh_len <= 4 && err > 200.0 * err_hist[0] {
                        inertia_active = true;
                        inertia_age = 0;
                        stall_streak = 0;
                    } else if eh_len >= 15 {
                        if err > 0.65 * err_hist[eh_len - 15] {
                            stall_streak += 1;
                            if stall_streak >= 7 {
                                inertia_active = true;
                                inertia_age = 0;
                                stall_streak = 0;
                            }
                        } else {
                            stall_streak = 0;
                        }
                    }
                } else {
                    inertia_age += 1;
                    let basin_release = (err <= 1e-2 && (last_alpha >= 0.20 || inertia_age >= 20))
                        || ((self.has_soft_thermal || self.has_soft_voltage || self.has_soft_bus_pq)
                            && err <= 1.0
                            && last_alpha >= 0.90
                            && last_max_dx < 1e-2
                            && inertia_age >= 5);
                    if basin_release {
                        inertia_active = false;
                        inertia_age = 0;
                        stall_streak = 0;
                    } else if inertia_age >= 50 && eh_len >= 91 && err > 0.85 * err_hist[eh_len - 41] {
                        if prof {
                            eprintln!(
                                "PROF EARLY-HANDOFF n={} nt={} it={} err={:.2e} assem={:.1}ms fac={:.1}ms meh={:.1}ms shifts={}",
                                n, self.plan.n_threads, iters_done, err, t_assem, t_fac, t_meh, total_shifts
                            );
                        }
                        rc = -(k as i32) - 1;
                        break;
                    }
                }
            }
            if RECOVERY && !was_retry {
                let eh_len = err_hist.len();
                if k >= 160 && eh_len >= 80 && err > 1e-2 && err > 0.90 * err_hist[eh_len - 60] {
                    rec_stall_streak += 1;
                    if rec_stall_streak >= 45 {
                        rc = -(k as i32) - 1;
                        break;
                    }
                } else {
                    rec_stall_streak = 0;
                }
            }
            was_retry = false;
            // In RECOVERY with active soft slacks, once full-step local convergence is reached
            // (alpha >= 0.90, dx < 1e-3, err < 0.5), release local pivot shifts to exact Newton
            // polish so a few shifted congested buses cannot damp final quadratic convergence.
            let rec_polish = RECOVERY
                && (self.has_soft_thermal || self.has_soft_voltage || self.has_soft_bus_pq)
                && err < 0.5
                && last_alpha >= 0.90
                && last_max_dx < 1e-3;
            let use_local_inertia = inertia_active && !rec_polish;
            let check_res = thermal_cap < THERMAL_HESS_CAP;
            let ts1 = if prof { Some(std::time::Instant::now()) } else { None };
            let ok_fac = if use_local_inertia {
                self.plan.factor_and_solve_affine::<1>(check_res)
            } else {
                self.plan.factor_and_solve_affine::<0>(check_res)
            };
            if let Some(t) = ts1 { t_fac += t.elapsed().as_secs_f64() * 1000.0; }
            total_shifts += self.plan.local_shifts;
            if ok_fac.is_none() || !self.plan.rhs.iter().flatten().all(|v| v.is_finite()) {
                if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                rc = -(k as i32) - 1;
                break;
            }
            if RECOVERY && !rec_polish && self.plan.negative != 2 * n {
                reg = if reg == damping { if last_reg == 0. { 1e-4 } else { last_reg * 2. } } else { reg * 10. };
                if reg > 1e7 { rc = -(k as i32) - 1; break; }
                was_retry = true;
                continue;
            }
            let ts2 = if prof { Some(std::time::Instant::now()) } else { None };
            let Some((alpha, max_dx, backoff)) = self.mehrotra_mcc_step::<RECOVERY>(bus, gen, hvdc_io, err, res, tol, check_res, last_alpha) else {
                if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                rc = -(k as i32) - 1;
                break;
            };
            if let Some(t) = ts2 { t_meh += t.elapsed().as_secs_f64() * 1000.0; }
            iters_done += 1;
            if backoff {
                if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                rc = -(k as i32) - 1;
                break;
            }
            last_alpha = alpha;
            last_max_dx = max_dx;
            if RECOVERY {
                if reg > damping { last_reg = reg; }
                reg = (reg * 0.25).max(damping);
            }
            if alpha < 0.05 && max_dx > 5. * err {
                reg = (reg * 4.).min(1e-3);
            } else if alpha > 0.2 {
                reg = (reg * 0.25).max(damping);
            }
        }
        self.solve_scratch.err_hist = err_hist;
        rc
    }
}

// ============================================================================
// C FFI Exports (null-checked, index-checked, panic-isolated)
// ============================================================================
pub unsafe fn order(n: usize, m: usize, edges: *const [usize; 2], out: *mut usize) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if n == 0 || out.is_null() { return; }
        let out_sl = slice::from_raw_parts_mut(out, n);
        if m > 0 && edges.is_null() {
            for i in 0..n { out_sl[i] = i; }
            return;
        }
        let edge_sl = if m == 0 { &[] } else { slice::from_raw_parts(edges, m) };
        if edge_sl.iter().any(|&[a, b]| a >= n || b >= n) {
            for i in 0..n { out_sl[i] = i; }
            return;
        }
        let rank = fast_min_fill_and_postorder(n, edge_sl);
        out_sl.copy_from_slice(&rank);
    }));
}

fn count_connected_components(n: usize, edges: &[[usize; 2]]) -> usize {
    if n == 0 { return 0; }
    let mut parent: Vec<usize> = (0..n).collect();
    let mut rank = vec![0u8; n];
    let mut comps = n;
    for &[a, b] in edges {
        if a >= n || b >= n { return usize::MAX; }
        let mut ra = a;
        while parent[ra] != ra {
            parent[ra] = parent[parent[ra]];
            ra = parent[ra];
        }
        let mut rb = b;
        while parent[rb] != rb {
            parent[rb] = parent[parent[rb]];
            rb = parent[rb];
        }
        if ra != rb {
            if rank[ra] < rank[rb] {
                parent[ra] = rb;
            } else if rank[ra] > rank[rb] {
                parent[rb] = ra;
            } else {
                parent[rb] = ra;
                rank[ra] += 1;
            }
            comps -= 1;
        }
    }
    comps
}

pub unsafe fn connected_components(
    n: usize,
    m: usize,
    edges: *const [usize; 2],
) -> usize {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if m > 0 && edges.is_null() { return usize::MAX; }
        let edge_slice = if m == 0 { &[] } else { slice::from_raw_parts(edges, m) };
        count_connected_components(n, edge_slice)
    })).unwrap_or(usize::MAX)
}

// Independently implemented in Rust (no source copied), following the sparse symbolic/numeric LDL^T formulation of
// Tim Davis, "Algorithm 849: A Concise Sparse Cholesky Factorization Package", ACM TOMS 31(4), 2005,
// and "Direct Methods for Sparse Linear Systems", SIAM, 2006.
pub fn solve_laplacian_2rhs_standalone(
    n: usize,
    raw_edges: &[[usize; 2]],
    weights: &[f64],
    log_tap: &[f64],
    shift_rad: &[f64],
    slack: usize,
    vm_out: &mut [f64],
    va_out: &mut [f64],
) -> i32 {
    let m = raw_edges.len();
    if n == 0
        || slack >= n
        || weights.len() != m
        || log_tap.len() != m
        || shift_rad.len() != m
        || vm_out.len() != n
        || va_out.len() != n
    {
        return -1;
    }
    let mut max_w = 0.0f64;
    for e in 0..m {
        let [a, b] = raw_edges[e];
        let w = weights[e];
        if a >= n || b >= n || !(w >= 0.0 && w.is_finite()) || !log_tap[e].is_finite() || !shift_rad[e].is_finite() {
            return -1;
        }
        if w > max_w { max_w = w; }
    }
    // Scale down extreme branch weights so (L_w + I) stays strictly SPD in float64.
    let w_scale = if max_w > 1e10 { 1e10 / max_w } else { 1.0 };

    let rank = fast_min_fill_and_postorder(n, raw_edges);
    let mut diag = vec![1.0f64; n];
    let mut rhs0 = vec![0.0f64; n];
    let mut rhs1 = vec![0.0f64; n];
    let mut upper_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for e in 0..m {
        let [oa, ob] = raw_edges[e];
        let a = rank[oa];
        let b = rank[ob];
        let w = weights[e] * w_scale;
        let w0 = w * log_tap[e];
        let w1 = w * shift_rad[e];
        rhs0[a] += w0;
        rhs0[b] -= w0;
        rhs1[a] += w1;
        rhs1[b] -= w1;
        if a != b {
            diag[a] += w;
            diag[b] += w;
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            upper_cols[hi].push((lo, -w));
        }
    }
    for col in &mut upper_cols {
        if col.len() > 1 {
            col.sort_unstable_by_key(|&(row, _)| row);
            let mut w_idx = 0usize;
            for r_idx in 1..col.len() {
                if col[r_idx].0 == col[w_idx].0 {
                    col[w_idx].1 += col[r_idx].1;
                } else {
                    w_idx += 1;
                    col[w_idx] = col[r_idx];
                }
            }
            col.truncate(w_idx + 1);
        }
    }

    const NONE: usize = usize::MAX;
    let mut parent = vec![NONE; n];
    let mut lnz = vec![0usize; n];
    let mut flag = vec![NONE; n];
    for k in 0..n {
        flag[k] = k;
        for &(row, _) in &upper_cols[k] {
            let mut c = row;
            while flag[c] != k {
                if parent[c] == NONE {
                    parent[c] = k;
                }
                lnz[c] += 1;
                flag[c] = k;
                c = parent[c];
                if c == NONE {
                    break;
                }
            }
        }
    }

    let mut lp = vec![0usize; n + 1];
    for k in 0..n {
        lp[k + 1] = lp[k] + lnz[k];
    }
    let nnz_l = lp[n];
    let mut li = vec![0usize; nnz_l];
    let mut lx = vec![0.0f64; nnz_l];
    let mut next_pos = lp[..n].to_vec();
    let mut d_val = vec![0.0f64; n];
    let mut y = vec![0.0f64; n];
    let mut pattern = vec![0usize; n];
    let mut branch = Vec::new();
    flag.fill(NONE);

    for k in 0..n {
        y[k] = 0.0;
        flag[k] = k;
        let mut top = n;
        for &(row, val) in &upper_cols[k] {
            y[row] += val;
            branch.clear();
            let mut c = row;
            while flag[c] != k {
                branch.push(c);
                flag[c] = k;
                c = parent[c];
                if c == NONE {
                    break;
                }
            }
            let len = branch.len();
            if len > 0 {
                top -= len;
                pattern[top..top + len].copy_from_slice(&branch);
            }
        }
        let mut dk = diag[k];
        for &i in &pattern[top..n] {
            let yi = y[i];
            y[i] = 0.0;
            let p_start = lp[i];
            let p_end = next_pos[i];
            for q in p_start..p_end {
                y[li[q]] -= lx[q] * yi;
            }
            let l_ki = yi / d_val[i];
            dk -= l_ki * yi;
            li[p_end] = k;
            lx[p_end] = l_ki;
            next_pos[i] = p_end + 1;
        }
        if !(dk > 0.0 && dk.is_finite()) {
            return -1;
        }
        d_val[k] = dk;
    }

    for k in 0..n {
        let y0 = rhs0[k];
        let y1 = rhs1[k];
        for p in lp[k]..lp[k + 1] {
            let r = li[p];
            let l = lx[p];
            rhs0[r] -= l * y0;
            rhs1[r] -= l * y1;
        }
    }
    for k in 0..n {
        let inv_d = d_val[k].recip();
        rhs0[k] *= inv_d;
        rhs1[k] *= inv_d;
    }
    for k in (0..n).rev() {
        let mut x0 = rhs0[k];
        let mut x1 = rhs1[k];
        for p in lp[k]..lp[k + 1] {
            let r = li[p];
            let l = lx[p];
            x0 -= l * rhs0[r];
            x1 -= l * rhs1[r];
        }
        rhs0[k] = x0;
        rhs1[k] = x1;
    }

    let va_slack = rhs1[rank[slack]];
    if !va_slack.is_finite() {
        return -1;
    }
    for orig in 0..n {
        let rk = rank[orig];
        let vm_i = rhs0[rk].exp();
        let va_i = rhs1[rk] - va_slack;
        if !(vm_i > 0.0 && vm_i.is_finite() && va_i.is_finite()) {
            return -1;
        }
        vm_out[orig] = vm_i;
        va_out[orig] = va_i;
    }
    0
}

pub unsafe fn transformer_start_standalone(
    n: usize,
    m: usize,
    edges: *const [usize; 2],
    weights: *const f64,
    log_tap: *const f64,
    shift_rad: *const f64,
    slack: usize,
    vm_out: *mut f64,
    va_out: *mut f64,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if n == 0 || vm_out.is_null() || va_out.is_null() {
            return -1;
        }
        if m > 0 && (edges.is_null() || weights.is_null() || log_tap.is_null() || shift_rad.is_null()) {
            return -1;
        }
        let edge_slice = if m == 0 { &[] } else { slice::from_raw_parts(edges, m) };
        let w_slice = if m == 0 { &[] } else { slice::from_raw_parts(weights, m) };
        let lt_slice = if m == 0 { &[] } else { slice::from_raw_parts(log_tap, m) };
        let sh_slice = if m == 0 { &[] } else { slice::from_raw_parts(shift_rad, m) };
        let vm = slice::from_raw_parts_mut(vm_out, n);
        let va = slice::from_raw_parts_mut(va_out, n);
        solve_laplacian_2rhs_standalone(n, edge_slice, w_slice, lt_slice, sh_slice, slack, vm, va)
    })).unwrap_or(-1)
}

fn build_par_edge_splits(sym: &SymbolicPlan, nw: usize, m: usize) -> (Vec<usize>, Vec<(usize, usize)>) {
    let mut par_edge_splits = Vec::new();
    let mut par_orig_splits = Vec::new();
    if nw > 1 && m >= 10_000 {
        par_edge_splits.push(0usize);
        for t in 1..nw {
            let mut idx = m * t / nw;
            while idx < m && idx > 0 && sym.branch_orig[idx] == sym.branch_orig[idx - 1] {
                idx += 1;
            }
            if idx > *par_edge_splits.last().unwrap() && idx < m {
                par_edge_splits.push(idx);
            }
        }
        par_edge_splits.push(m);
        for t in 0..(par_edge_splits.len() - 1) {
            let s = par_edge_splits[t];
            let e_end = par_edge_splits[t + 1];
            let os = sym.branch_orig[s] as usize;
            let oe = sym.branch_orig[e_end - 1] as usize + 1;
            par_orig_splits.push((os, oe));
        }
        let mut ok_splits = par_orig_splits.first().map(|&(os, _)| os == 0).unwrap_or(false)
            && par_orig_splits.last().map(|&(_, oe)| oe == sym.orig_u.len()).unwrap_or(false);
        if ok_splits {
            for w in par_orig_splits.windows(2) {
                if w[0].1 != w[1].0 { ok_splits = false; break; }
            }
        }
        if !ok_splits {
            par_edge_splits.clear();
            par_orig_splits.clear();
        }
    }
    (par_edge_splits, par_orig_splits)
}

fn validate_hvdc_specs(
    n: usize,
    ends_sl: &[[usize; 2]],
    params_sl: &[[f64; 12]],
) -> Result<Vec<HvdcInternalSpec>, &'static str> {
    let n_dc = ends_sl.len();
    if params_sl.len() != n_dc || n_dc > (u32::MAX as usize / 2) {
        return Err("invalid HVDC specification");
    }
    let mut specs = Vec::with_capacity(n_dc);
    for d in 0..n_dc {
        let [a, b] = ends_sl[d];
        if a >= n || b >= n || a == b {
            return Err("invalid HVDC bus endpoints");
        }
        let [p_min, p_max, q_fr_min, q_fr_max, q_to_min, q_to_max, loss0, loss1, s_fr_max, s_to_max, c1, c2] =
            params_sl[d];
        if p_min.is_nan() || p_max.is_nan() || p_min > p_max
            || q_fr_min.is_nan() || q_fr_max.is_nan() || q_fr_min > q_fr_max
            || q_to_min.is_nan() || q_to_max.is_nan() || q_to_min > q_to_max
            || !loss0.is_finite() || loss0 < 0.0
            || !loss1.is_finite() || loss1 < 0.0 || loss1 >= 1.0
            || s_fr_max.is_nan() || s_fr_max < 0.0
            || s_to_max.is_nan() || s_to_max < 0.0
            || !c1.is_finite() || !c2.is_finite() || c2 < 0.0
        {
            return Err("invalid HVDC specification");
        }
        let bidir_lin_loss = loss1 > 0.0 && p_min < 0.0 && p_max > 0.0;
        if bidir_lin_loss && (!p_min.is_finite() || !p_max.is_finite()) {
            return Err("invalid HVDC specification");
        }
        let (loss0_fr, loss0_to, alpha_fr, alpha_to) = if bidir_lin_loss {
            (0.5 * loss0, 0.5 * loss0, 1.0, 1.0 - loss1)
        } else if loss1 == 0.0 {
            (0.5 * loss0, 0.5 * loss0, 1.0, 1.0)
        } else if p_min >= 0.0 {
            (0.0, loss0, 1.0, 1.0 - loss1)
        } else {
            (loss0, 0.0, 1.0 - loss1, 1.0)
        };
        let s_fr_sq = if s_fr_max > 0.0 && s_fr_max.is_finite() {
            s_fr_max * s_fr_max
        } else {
            f64::INFINITY
        };
        let s_to_sq = if s_to_max > 0.0 && s_to_max.is_finite() {
            s_to_max * s_to_max
        } else {
            f64::INFINITY
        };
        let has_mva = s_fr_sq.is_finite() || s_to_sq.is_finite();
        specs.push(HvdcInternalSpec {
            a, b, p_min, p_max, q_fr_min, q_fr_max, q_to_min, q_to_max,
            loss0_fr, loss0_to, alpha_fr, alpha_to, s_fr_sq, s_to_sq,
            c1, c2, bidir_lin_loss, has_mva,
        });
    }
    Ok(specs)
}

fn build_bus_gen_csr(n: usize, gen_vec: &[[f64; 7]]) -> (Vec<u32>, Vec<u32>) {
    let g = gen_vec.len();
    let mut bus_gen_cnt = vec![0u32; n];
    for row in gen_vec {
        bus_gen_cnt[row[0] as usize] += 1;
    }
    let mut bus_gen_ptr = vec![0u32; n + 1];
    for i in 0..n {
        bus_gen_ptr[i + 1] = bus_gen_ptr[i] + bus_gen_cnt[i];
    }
    let mut bus_gen_idx = vec![0u32; g];
    let mut bg_pos = bus_gen_ptr[..n].to_vec();
    for (gi, row) in gen_vec.iter().enumerate() {
        let bi = row[0] as usize;
        bus_gen_idx[bg_pos[bi] as usize] = gi as u32;
        bg_pos[bi] += 1;
    }
    (bus_gen_ptr, bus_gen_idx)
}

impl Grid {
    /// Construct a `Grid` reusing an immutable `Arc<SharedGridTopology>` (zero symbolic rebuild).
    pub(crate) fn from_shared_topology(
        topo: &Arc<SharedGridTopology>,
        raw_buses: &[[f64; 6]],
        raw_lines: &[[f64; 9]],
        raw_gen: &[[f64; 7]],
        hvdc_params: &[[f64; 12]],
        threads_override: Option<usize>,
    ) -> Result<Box<Self>, &'static str> {
        let n = topo.n;
        let m = topo.m;
        let g = raw_gen.len();
        if raw_buses.len() != n || raw_lines.len() != m || g == 0 || g > u32::MAX as usize {
            return Err("invalid grid dimensions");
        }
        if hvdc_params.len() != topo.hvdc_ends_ranked.len() {
            return Err("HVDC count mismatch with shared topology");
        }
        for b in raw_buses {
            if !b[0].is_finite() || !b[1].is_finite() || !b[2].is_finite() || !b[3].is_finite()
                || b[2] > b[3] || b[4].is_nan() || b[5].is_nan() || b[4] > b[5]
            {
                return Err("invalid bus parameters");
            }
        }
        for l in raw_lines {
            if !l[0..8].iter().all(|v| v.is_finite()) || l[8].is_nan() {
                return Err("invalid line parameters");
            }
        }
        for row in raw_gen {
            if !row.iter().all(|v| v.is_finite()) {
                return Err("invalid generator parameters");
            }
            if row[0] < 0.0 || row[0] >= n as f64 || (row[0] as usize) >= n {
                return Err("invalid generator bus index");
            }
            if row[1] > row[2] || row[3] > row[4] || row[5] < 0.0 {
                return Err("invalid generator bounds or cost");
            }
        }
        let hvdc_specs = if hvdc_params.is_empty() {
            Vec::new()
        } else {
            validate_hvdc_specs(n, &topo.hvdc_ends_ranked, hvdc_params)?
        };
        let n_dc = hvdc_specs.len();
        let has_hvdc = n_dc > 0;

        let lines: Vec<[f64; 9]> = topo.branch_perm.iter().map(|&e| raw_lines[e]).collect();
        let gen_vec = raw_gen.to_vec();
        let plan = Plan::from_symbolic(Arc::clone(&topo.sym), threads_override);
        let (par_edge_splits, par_orig_splits) = build_par_edge_splits(&plan.sym, plan.n_threads, m);
        let need_par_bufs = par_edge_splits.len() >= 3;
        let (bus_gen_ptr, bus_gen_idx) = build_bus_gen_csr(n, &gen_vec);
        let line_has_rate: Vec<u8> = lines.iter().map(|l| l[8].is_finite() as u8).collect();
        let all_lines_rated = line_has_rate.iter().all(|&b| b != 0);
        let gen_bus: Vec<u32> = gen_vec.iter().map(|r| r[0] as u32).collect();

        Ok(Box::new(Grid {
            angles: Vec::new(),
            plan,
            branch_perm: topo.branch_perm.clone(),
            par_edge_splits,
            par_orig_splits,
            bus_edge_ptr: topo.bus_edge_ptr.clone(),
            bus_edge_idx: topo.bus_edge_idx.clone(),
            bus_gen_ptr,
            bus_gen_idx,
            ends: topo.ends_sorted.clone(),
            buses: raw_buses.to_vec(),
            lines,
            line_has_rate,
            all_lines_rated,
            terminal_limits: None,
            thermal_soft_spec: vec![ThermalSoftSpec::default(); m],
            has_soft_thermal: false,
            voltage_soft_spec: vec![VoltageSoftSpec::default(); n],
            has_soft_voltage: false,
            bus_pq_spec: Vec::new(),
            has_soft_bus_pq: false,
            m_ac_uniq: topo.m_ac_uniq,
            hvdc: hvdc_specs,
            has_hvdc,
            hvdc_orig: if has_hvdc { topo.hvdc_orig.clone() } else { Vec::new() },
            hvdc_flip: if has_hvdc { topo.hvdc_flip.clone() } else { Vec::new() },
            bus_hvdc_ptr: if has_hvdc { topo.bus_hvdc_ptr.clone() } else { Vec::new() },
            bus_hvdc_idx: if has_hvdc { topo.bus_hvdc_idx.clone() } else { Vec::new() },
            gen: gen_vec,
            gen_bus,
            thermal_sorted: vec![[0.; 2]; m],
            box_step: vec![[Bound::default(); 2]; n],
            vsoft_step: vec![VoltageSoftStep::default(); n],
            pq_step: Vec::new(),
            hvdc_step: if has_hvdc { vec![HvdcStep::default(); n_dc] } else { Vec::new() },
            hvdc_out: if has_hvdc { vec![HvdcBusOut::default(); n_dc] } else { Vec::new() },
            hvdc_dr: if has_hvdc { vec![[0.0; 4]; n_dc] } else { Vec::new() },
            gen_step: vec![[GeneratorStep::default(); 2]; g],
            thermal_step: vec![ThermalStep::default(); m],
            thermal_soft_step: vec![ThermalSoftStep::default(); m],
            stationarity: vec![[0.; 2]; n],
            branch_out: if need_par_bufs { vec![BranchBusOut::default(); m] } else { Vec::new() },
            branch_dr: if need_par_bufs { vec![[0.0; 4]; m] } else { Vec::new() },
            tau_box: vec![[[0.0; 2]; 2]; n],
            tau_vsoft: vec![[[0.0; 3]; 2]; n],
            tau_pq: Vec::new(),
            tau_hvdc: if has_hvdc { vec![[[0.0; 2]; 4]; n_dc] } else { Vec::new() },
            tau_hvdc_conv: if has_hvdc { vec![[0.0; 2]; n_dc] } else { Vec::new() },
            tau_gen: vec![[[0.0; 2]; 2]; g],
            tau_line: vec![[0.0; 2]; m],
            tau_tsoft: vec![[0.0; 3]; m],
            tau_ang: vec![[0.0; 2]; m],
            gen_db: vec![[0.0; 2]; g],
            dx_cur: vec![[0.0; 4]; n],
            rhs_cor: vec![[0.0; 4]; n],
            rhs_total: vec![[0.0; 4]; n],
            dx_try: vec![[0.0; 4]; n],
            tau_box_try: vec![[[0.0; 2]; 2]; n],
            tau_vsoft_try: vec![[[0.0; 3]; 2]; n],
            tau_pq_try: Vec::new(),
            tau_hvdc_try: if has_hvdc { vec![[[0.0; 2]; 4]; n_dc] } else { Vec::new() },
            tau_hvdc_conv_try: if has_hvdc { vec![[0.0; 2]; n_dc] } else { Vec::new() },
            tau_gen_try: vec![[[0.0; 2]; 2]; g],
            tau_line_try: vec![[0.0; 2]; m],
            tau_tsoft_try: vec![[0.0; 3]; m],
            tau_ang_try: vec![[0.0; 2]; m],
            gen_db_try: vec![[0.0; 2]; g],
            path: Path {
                boxes: vec![[Pair::default(); 2]; n],
                generators: vec![[Pair::default(); 2]; g],
                lines: vec![[Interior::default(); 2]; m],
                line_soft: vec![ThermalSoftState::default(); m],
                bus_vsoft: vec![VoltageSoftState::default(); n],
                bus_pq: Vec::new(),
                hvdc: if has_hvdc { vec![HvdcState::default(); n_dc] } else { Vec::new() },
                target: 0.,
                push: 0.,
            },
            solve_scratch: SolveScratch::default(),
            poisoned: false,
        }))
    }

    /// Construct a `Grid` with optional HVDC links in a SINGLE symbolic factorization.
    pub(crate) fn create_with_hvdc_ranked(
        raw_ends_ranked: &[[usize; 2]],
        raw_buses_ranked: &[[f64; 6]],
        raw_lines_orig: &[[f64; 9]],
        raw_gens_ranked: &[[f64; 7]],
        hvdc_ends_ranked: &[[usize; 2]],
        hvdc_params: &[[f64; 12]],
        threads_override: Option<usize>,
    ) -> Result<Box<Self>, &'static str> {
        let topo = SharedGridTopology::new(raw_buses_ranked.len(), raw_ends_ranked, hvdc_ends_ranked)?;
        Self::from_shared_topology(
            &topo,
            raw_buses_ranked,
            raw_lines_orig,
            raw_gens_ranked,
            hvdc_params,
            threads_override,
        )
    }

    /// Update bus parameters `[gs, bs, vmin, vmax, amin, amax]` in-place (RANKED bus order, zero rebuild).
    pub(crate) fn update_buses_ranked(&mut self, buses_r: &[[f64; 6]]) -> Result<(), &'static str> {
        if self.poisoned || buses_r.len() != self.buses.len() {
            return Err("bus table dimension mismatch");
        }
        if self.terminal_limits.is_some() && self.buses.iter().zip(buses_r).any(|(a, b)| a[2..4] != b[2..4]) {
            return Err("clear terminal limits before changing the voltage interval");
        }
        for b in buses_r {
            if !b[0].is_finite() || !b[1].is_finite() || !b[2].is_finite() || !b[3].is_finite()
                || b[2] > b[3] || b[4].is_nan() || b[5].is_nan() || b[4] > b[5]
            {
                return Err("invalid bus parameters");
            }
        }
        self.buses.copy_from_slice(buses_r);
        Ok(())
    }

    /// Update bus shunts `[gs, bs]` in-place (RANKED bus order, zero rebuild).
    pub(crate) fn update_bus_shunts_ranked(&mut self, shunts_r: &[[f64; 2]]) -> Result<(), &'static str> {
        if self.poisoned || shunts_r.len() != self.buses.len() {
            return Err("bus shunt dimension mismatch");
        }
        for &[gs, bs] in shunts_r {
            if !gs.is_finite() || !bs.is_finite() {
                return Err("invalid bus shunt values");
            }
        }
        for (b, &[gs, bs]) in self.buses.iter_mut().zip(shunts_r.iter()) {
            b[0] = gs;
            b[1] = bs;
        }
        Ok(())
    }

    pub(crate) fn set_terminal_limits_orig(&mut self, data: Option<&[[f64; 4]]>) -> Result<(), &'static str> {
        if self.poisoned {
            return Err("unavailable solver");
        }
        let Some(rows) = data else {
            self.terminal_limits = None;
            return Ok(());
        };
        if self.has_soft_thermal || self.has_soft_voltage || self.has_soft_bus_pq || self.has_hvdc {
            return Err("terminal ratings require a hard AC model");
        }
        if rows.len() != self.lines.len() {
            return Err("terminal rating table dimension mismatch");
        }
        let mut sorted = Vec::with_capacity(rows.len());
        for (e, &orig) in self.branch_perm.iter().enumerate() {
            let row = rows[orig];
            if !valid_terminal_limits(row, self.line_has_rate[e] != 0, self.ends[e], &self.buses) {
                return Err("invalid terminal rating or change to rated branch mask");
            }
            sorted.push(row);
        }
        self.terminal_limits = Some(sorted);
        Ok(())
    }

    fn terminal_prices(&self, e: usize, mut dual: [f64; 2]) -> [f64; 2] {
        if let Some(rows) = &self.terminal_limits {
            // A strictly interior placeholder has no physical price, even
            // when the warm start came from a symmetric MVA model.
            for (value, pair) in dual.iter_mut().zip(rows[e].chunks_exact(2)) {
                if pair == [0., 0.] { *value = 0.; }
            }
        }
        dual
    }

    fn export_thermal(&self, out: &mut [[f64; 2]]) {
        for (e, &orig) in self.branch_perm.iter().enumerate() {
            out[orig] = self.terminal_prices(e, self.thermal_sorted[e]);
        }
    }

    /// Update branch admittances & thermal ratings in-place (ORIGINAL branch order, zero rebuild).
    pub(crate) fn update_lines_orig(&mut self, lines_orig: &[[f64; 9]]) -> Result<(), &'static str> {
        if self.terminal_limits.is_some() {
            return Err("clear terminal limits before replacing line data");
        }
        let m = self.lines.len();
        if self.poisoned || lines_orig.len() != m {
            return Err("line table dimension mismatch");
        }
        for l in lines_orig {
            if !l[0..8].iter().all(|v| v.is_finite()) || l[8].is_nan() {
                return Err("invalid line parameters");
            }
        }
        let mut all_rated = true;
        for e in 0..m {
            let row = lines_orig[self.branch_perm[e]];
            self.lines[e] = row;
            let rated = row[8].is_finite();
            self.line_has_rate[e] = rated as u8;
            if !rated {
                all_rated = false;
                if self.has_soft_thermal {
                    self.thermal_soft_spec[e].enabled = false;
                }
            }
        }
        self.all_lines_rated = all_rated;
        Ok(())
    }

    /// Update generator bounds & costs in-place (RANKED bus index in column 0, zero symbolic rebuild).
    pub(crate) fn update_gens_ranked(&mut self, gens_r: &[[f64; 7]]) -> Result<(), &'static str> {
        let n = self.buses.len();
        let g = self.gen.len();
        if self.poisoned || gens_r.len() != g {
            return Err("generator table dimension mismatch");
        }
        let mut bus_changed = false;
        for (gi, row) in gens_r.iter().enumerate() {
            if !row.iter().all(|v| v.is_finite())
                || row[0] < 0.0
                || row[0] >= n as f64
                || (row[0] as usize) >= n
                || row[1] > row[2]
                || row[3] > row[4]
                || row[5] < 0.0
            {
                return Err("invalid generator parameters");
            }
            if (row[0] as u32) != self.gen_bus[gi] {
                bus_changed = true;
            }
        }
        self.gen.copy_from_slice(gens_r);
        if bus_changed {
            for (gi, row) in self.gen.iter().enumerate() {
                self.gen_bus[gi] = row[0] as u32;
            }
            let (ptr, idx) = build_bus_gen_csr(n, &self.gen);
            self.bus_gen_ptr = ptr;
            self.bus_gen_idx = idx;
        }
        Ok(())
    }

    /// Update HVDC parameters in-place (RANKED endpoints must match existing links; zero rebuild).
    pub(crate) fn update_hvdc_params_ranked(
        &mut self,
        ends_r: &[[usize; 2]],
        params: &[[f64; 12]],
    ) -> Result<(), &'static str> {
        if self.poisoned || ends_r.len() != self.hvdc.len() || params.len() != self.hvdc.len() {
            return Err("HVDC count mismatch");
        }
        let specs = validate_hvdc_specs(self.buses.len(), ends_r, params)?;
        for (old, new) in self.hvdc.iter().zip(specs.iter()) {
            if old.a != new.a || old.b != new.b {
                return Err("HVDC endpoints changed; cannot update in-place");
            }
        }
        self.hvdc = specs;
        Ok(())
    }

    /// Set internal thread count for this solver without rebuilding `SymbolicPlan`.
    /// Use `1` when running multiple `Grid` solves concurrently across an outer thread pool.
    pub(crate) fn set_internal_threads(&mut self, n_threads: usize) {
        let m = self.lines.len();
        self.plan.set_threads(n_threads);
        let (par_edge_splits, par_orig_splits) =
            build_par_edge_splits(&self.plan.sym, self.plan.n_threads, m);
        let need_par_bufs = par_edge_splits.len() >= 3;
        self.par_edge_splits = par_edge_splits;
        self.par_orig_splits = par_orig_splits;
        if need_par_bufs && self.branch_out.len() != m {
            self.branch_out = vec![BranchBusOut::default(); m];
            self.branch_dr = vec![[0.0; 4]; m];
        } else if !need_par_bufs {
            self.branch_out.clear();
            self.branch_out.shrink_to_fit();
            self.branch_dr.clear();
            self.branch_dr.shrink_to_fit();
        }
    }
}

pub unsafe fn create(
    n: usize,
    m: usize,
    g: usize,
    ends_in: *const [usize; 2],
    buses: *const [f64; 6],
    lines_in: *const [f64; 9],
    gen: *const [f64; 7],
) -> *mut Grid {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if n == 0 || m == 0 || g == 0 {
            return std::ptr::null_mut();
        }
        if ends_in.is_null() || buses.is_null() || lines_in.is_null() || gen.is_null() {
            return std::ptr::null_mut();
        }
        let raw_ends = slice::from_raw_parts(ends_in, m);
        let raw_buses = slice::from_raw_parts(buses, n);
        let raw_lines = slice::from_raw_parts(lines_in, m);
        let raw_gen = slice::from_raw_parts(gen, g);
        match Grid::create_with_hvdc_ranked(raw_ends, raw_buses, raw_lines, raw_gen, &[], &[], None) {
            Ok(grid) => Box::into_raw(grid),
            Err(_) => std::ptr::null_mut(),
        }
    })).unwrap_or(std::ptr::null_mut())
}

pub unsafe fn set_thermal_soft(grid: *mut Grid, cfg: *const [f64; 3]) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if grid.is_null() {
            return -1;
        }
        let model = &mut *grid;
        if model.poisoned || (!cfg.is_null() && model.terminal_limits.is_some()) {
            return -1;
        }
        let m = model.lines.len();
        if cfg.is_null() {
            model.thermal_soft_spec.fill(ThermalSoftSpec::default());
            model.has_soft_thermal = false;
            return 0;
        }
        let rows = slice::from_raw_parts(cfg, m);
        let mut any = false;
        let mut specs = vec![ThermalSoftSpec::default(); m];
        for e in 0..m {
            let [w1, c1, c2] = rows[model.branch_perm[e]];
            if w1.is_nan() || c1.is_nan() || c2.is_nan() {
                return -1;
            }
            if c1.is_infinite() && c1 > 0.0 {
                specs[e] = ThermalSoftSpec::default();
            } else {
                if !(w1 >= 0.0 && w1.is_finite() && c1 > 0.0 && c1.is_finite() && c2 >= c1 && c2.is_finite()) {
                    return -1;
                }
                if model.lines[e][8].is_finite() {
                    specs[e] = ThermalSoftSpec { w1, c1, c2, enabled: true };
                    any = true;
                }
            }
        }
        model.thermal_soft_spec = specs;
        model.has_soft_thermal = any;
        0
    })).unwrap_or(-1)
}

pub unsafe fn set_voltage_soft(grid: *mut Grid, cfg: *const [f64; 3]) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if grid.is_null() {
            return -1;
        }
        let model = &mut *grid;
        if model.poisoned || (!cfg.is_null() && model.terminal_limits.is_some()) {
            return -1;
        }
        let n = model.buses.len();
        if cfg.is_null() {
            model.voltage_soft_spec.fill(VoltageSoftSpec::default());
            model.has_soft_voltage = false;
            return 0;
        }
        let rows = slice::from_raw_parts(cfg, n);
        let mut any = false;
        let mut specs = vec![VoltageSoftSpec::default(); n];
        for i in 0..n {
            let [w1, c1, c2] = rows[i];
            if w1.is_nan() || c1.is_nan() || c2.is_nan() {
                return -1;
            }
            if c1.is_infinite() && c1 > 0.0 {
                specs[i] = VoltageSoftSpec::default();
            } else {
                if !(w1 >= 0.0 && w1.is_finite() && c1 > 0.0 && c1.is_finite() && c2 >= c1 && c2.is_finite()) {
                    return -1;
                }
                specs[i] = VoltageSoftSpec { w1, c1, c2, enabled: true };
                any = true;
            }
        }
        model.voltage_soft_spec = specs;
        model.has_soft_voltage = any;
        0
    })).unwrap_or(-1)
}

pub unsafe fn get_thermal_slacks(grid: *const Grid, out: *mut [f64; 4]) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if grid.is_null() || out.is_null() {
            return -1;
        }
        let model = &*grid;
        if model.poisoned {
            return -1;
        }
        let m = model.lines.len();
        let out_sl = slice::from_raw_parts_mut(out, m);
        for e in 0..m {
            let orig_e = model.branch_perm[e];
            if model.thermal_soft_spec[e].enabled {
                let st = &model.path.line_soft[e];
                out_sl[orig_e] = [st.s1, st.s2, st.m1, st.m2];
            } else {
                out_sl[orig_e] = [0.0; 4];
            }
        }
        0
    })).unwrap_or(-1)
}

pub unsafe fn get_voltage_slacks(grid: *const Grid, out: *mut [f64; 10]) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if grid.is_null() || out.is_null() {
            return -1;
        }
        let model = &*grid;
        if model.poisoned {
            return -1;
        }
        let n = model.buses.len();
        let out_sl = slice::from_raw_parts_mut(out, n);
        for i in 0..n {
            if model.voltage_soft_spec[i].enabled {
                let st = &model.path.bus_vsoft[i];
                let bp = &model.path.boxes[i][0];
                out_sl[i] = [
                    st.lo.s1, st.lo.s2, st.hi.s1, st.hi.s2,
                    bp.lo.z, bp.hi.z,
                    st.lo.m1, st.lo.m2, st.hi.m1, st.hi.m2,
                ];
            } else {
                out_sl[i] = [0.0; 10];
            }
        }
        0
    })).unwrap_or(-1)
}

/// Configure 2-tier convex elastic bus P/Q mismatch slacks in RANKED bus order.
/// `cfg`: NULL disables; non-null `[n][6]` = `[w_p1, c_p1, c_p2, w_q1, c_q1, c_q2]` (cost-scaled).
/// `c_p1 = +inf` disables P-slack on bus i; `c_q1 = +inf` disables Q-slack on bus i.
pub unsafe fn set_bus_pq_soft(grid: *mut Grid, cfg: *const [f64; 6]) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if grid.is_null() {
            return -1;
        }
        let model = &mut *grid;
        if model.poisoned || (!cfg.is_null() && model.terminal_limits.is_some()) {
            return -1;
        }
        let n = model.buses.len();
        if cfg.is_null() {
            model.bus_pq_spec.clear();
            model.has_soft_bus_pq = false;
            model.pq_step.clear();
            model.tau_pq.clear();
            model.tau_pq_try.clear();
            model.path.bus_pq.clear();
            return 0;
        }
        let rows = slice::from_raw_parts(cfg, n);
        let mut any = false;
        let mut specs = vec![[BusPqChannelSpec::default(); 2]; n];
        for i in 0..n {
            for ch in 0..2 {
                let w1 = rows[i][3 * ch];
                let c1 = rows[i][3 * ch + 1];
                let c2 = rows[i][3 * ch + 2];
                if w1.is_nan() || c1.is_nan() || c2.is_nan() {
                    return -1;
                }
                if c1.is_infinite() && c1 > 0.0 {
                    specs[i][ch] = BusPqChannelSpec::default();
                } else {
                    if !(w1 >= 0.0 && w1.is_finite() && c1 > 0.0 && c1.is_finite() && c2 >= c1 && c2.is_finite()) {
                        return -1;
                    }
                    specs[i][ch] = BusPqChannelSpec { w1, c1, c2, enabled: true };
                    any = true;
                }
            }
        }
        if any {
            model.bus_pq_spec = specs;
            model.has_soft_bus_pq = true;
            if model.pq_step.len() != n {
                model.pq_step = vec![[BusPqChannelStep::default(); 2]; n];
                model.tau_pq = vec![[[[0.0; 3]; 2]; 2]; n];
                model.tau_pq_try = vec![[[[0.0; 3]; 2]; 2]; n];
                model.path.bus_pq = vec![[BusPqChannelState::default(); 2]; n];
            } else {
                model.path.bus_pq.fill([BusPqChannelState::default(); 2]);
            }
        } else {
            model.bus_pq_spec.clear();
            model.has_soft_bus_pq = false;
            model.pq_step.clear();
            model.tau_pq.clear();
            model.tau_pq_try.clear();
            model.path.bus_pq.clear();
        }
        0
    })).unwrap_or(-1)
}

/// Read elastic bus P/Q slacks and bound duals in RANKED bus order (`out`: `[n][16]`).
/// Row layout: `[sp+1, sp+2, sp-1, sp-2, mp+1, mp+2, mp-1, mp-2, sq+1, sq+2, sq-1, sq-2, mq+1, mq+2, mq-1, mq-2]`.
pub unsafe fn get_bus_pq_slacks(grid: *const Grid, out: *mut [f64; 16]) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if grid.is_null() || out.is_null() {
            return -1;
        }
        let model = &*grid;
        if model.poisoned {
            return -1;
        }
        let n = model.buses.len();
        let out_sl = slice::from_raw_parts_mut(out, n);
        if !model.has_soft_bus_pq {
            out_sl.fill([0.0; 16]);
            return 0;
        }
        for i in 0..n {
            let mut row = [0.0f64; 16];
            for ch in 0..2 {
                if model.bus_pq_spec[i][ch].enabled {
                    let st = &model.path.bus_pq[i][ch];
                    let base = 8 * ch;
                    row[base] = st.pos.s1;
                    row[base + 1] = st.pos.s2;
                    row[base + 2] = st.neg.s1;
                    row[base + 3] = st.neg.s2;
                    row[base + 4] = st.pos.m1;
                    row[base + 5] = st.pos.m2;
                    row[base + 6] = st.neg.m1;
                    row[base + 7] = st.neg.m2;
                }
            }
            out_sl[i] = row;
        }
        0
    })).unwrap_or(-1)
}

/// Configure native HVDC links on `grid` (atomic validation; `n_dc == 0` disables HVDC).
/// - `dc_ends`: `[n_dc][2]` in RANKED bus order `[fr_bus, to_bus]` (`fr != to`).
/// - `dc_params`: `[n_dc][12]` = `[p_min, p_max, q_fr_min, q_fr_max, q_to_min, q_to_max, loss0, loss1, s_fr_max, s_to_max, c1, c2]`.
pub unsafe fn set_hvdc(
    grid: *mut Grid,
    n_dc: usize,
    dc_ends: *const [usize; 2],
    dc_params: *const [f64; 12],
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if grid.is_null() {
            return -1;
        }
        let model = &mut *grid;
        if model.poisoned || (n_dc != 0 && model.terminal_limits.is_some()) {
            return -1;
        }
        let n = model.buses.len();
        if n_dc == 0 {
            model.hvdc.clear();
            model.has_hvdc = false;
            model.hvdc_orig.clear();
            model.hvdc_flip.clear();
            model.bus_hvdc_ptr.clear();
            model.bus_hvdc_idx.clear();
            model.hvdc_step.clear();
            model.hvdc_out.clear();
            model.hvdc_dr.clear();
            model.tau_hvdc.clear();
            model.tau_hvdc_try.clear();
            model.tau_hvdc_conv.clear();
            model.tau_hvdc_conv_try.clear();
            model.path.hvdc.clear();
            if model.plan.sym.orig_u.len() != model.m_ac_uniq {
                let nt = model.plan.n_threads;
                let (plan, m_ac_uniq, _, _) = Plan::new_with_extra_edges(n, &model.ends, &[], Some(nt));
                model.plan = plan;
                model.m_ac_uniq = m_ac_uniq;
            }
            return 0;
        }
        if dc_ends.is_null() || dc_params.is_null() || n_dc > (u32::MAX as usize / 2) {
            return -1;
        }
        let ends_sl = slice::from_raw_parts(dc_ends, n_dc);
        let params_sl = slice::from_raw_parts(dc_params, n_dc);
        let Ok(specs) = validate_hvdc_specs(n, ends_sl, params_sl) else {
            return -1;
        };

        // Fast path: if HVDC endpoints match existing links, update parameters in-place
        // with ZERO symbolic factorization rebuild!
        if model.has_hvdc
            && model.hvdc.len() == n_dc
            && model.hvdc.iter().zip(specs.iter()).all(|(a, b)| a.a == b.a && a.b == b.b)
        {
            model.hvdc = specs;
            return 0;
        }

        let nt = model.plan.n_threads;
        let (plan, m_ac_uniq, hvdc_orig, hvdc_flip) =
            Plan::new_with_extra_edges(n, &model.ends, ends_sl, Some(nt));

        // Build per-bus CSR over HVDC links for lock-free parallel Pass 2 gather.
        let mut cnt = vec![0u32; n];
        for sp in &specs {
            cnt[sp.a] += 1;
            cnt[sp.b] += 1;
        }
        let mut bus_hvdc_ptr = vec![0u32; n + 1];
        for i in 0..n {
            bus_hvdc_ptr[i + 1] = bus_hvdc_ptr[i] + cnt[i];
        }
        let mut bus_hvdc_idx = vec![0u32; bus_hvdc_ptr[n] as usize];
        let mut pos = bus_hvdc_ptr[..n].to_vec();
        for (d, sp) in specs.iter().enumerate() {
            bus_hvdc_idx[pos[sp.a] as usize] = (d as u32) << 1;
            pos[sp.a] += 1;
            bus_hvdc_idx[pos[sp.b] as usize] = ((d as u32) << 1) | 1;
            pos[sp.b] += 1;
        }

        model.plan = plan;
        model.m_ac_uniq = m_ac_uniq;
        model.hvdc = specs;
        model.has_hvdc = true;
        model.hvdc_orig = hvdc_orig;
        model.hvdc_flip = hvdc_flip;
        model.bus_hvdc_ptr = bus_hvdc_ptr;
        model.bus_hvdc_idx = bus_hvdc_idx;
        model.hvdc_step = vec![HvdcStep::default(); n_dc];
        model.hvdc_out = vec![HvdcBusOut::default(); n_dc];
        model.hvdc_dr = vec![[0.0; 4]; n_dc];
        model.tau_hvdc = vec![[[0.0; 2]; 4]; n_dc];
        model.tau_hvdc_try = vec![[[0.0; 2]; 4]; n_dc];
        model.tau_hvdc_conv = vec![[0.0; 2]; n_dc];
        model.tau_hvdc_conv_try = vec![[0.0; 2]; n_dc];
        model.path.hvdc = vec![HvdcState::default(); n_dc];
        0
    })).unwrap_or(-1)
}

/// Read HVDC auxiliary state `[p_fr, p_to, p_pos, p_neg, m_ppos, m_pneg, mu_sfr, mu_sto]` (`out`: `[n_dc][8]`).
pub unsafe fn get_hvdc_aux(grid: *const Grid, out: *mut [f64; 8]) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if grid.is_null() {
            return -1;
        }
        let model = &*grid;
        if model.poisoned {
            return -1;
        }
        let n_dc = model.hvdc.len();
        if n_dc == 0 {
            return 0;
        }
        if out.is_null() {
            return -1;
        }
        let out_sl = slice::from_raw_parts_mut(out, n_dc);
        for d in 0..n_dc {
            let st = &model.path.hvdc[d];
            out_sl[d] = [
                st.p_fr_last,
                st.p_to_last,
                st.p_pos,
                st.p_neg,
                st.m_ppos,
                st.m_pneg,
                st.mu_sfr,
                st.mu_sto,
            ];
        }
        0
    })).unwrap_or(-1)
}

pub unsafe fn destroy(grid: *mut Grid) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !grid.is_null() {
            drop(Box::from_raw(grid));
        }
    }));
}

#[inline]
fn wrap_shift_rad(s: f64) -> f64 {
    let pi = std::f64::consts::PI;
    pi - (pi - s).rem_euclid(2.0 * pi)
}

pub unsafe fn transformer_start(
    grid: *const Grid, log_tap: *const f64, shift_rad: *const f64,
    slack_ranked: usize, vm_out: *mut f64, va_out: *mut f64,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if grid.is_null() || log_tap.is_null() || shift_rad.is_null() || vm_out.is_null() || va_out.is_null() {
            return -1;
        }
        let model = &*grid;
        if model.poisoned {
            return -1;
        }
        let n = model.buses.len();
        let m = model.lines.len();
        if n == 0 || slack_ranked >= n {
            return -1;
        }
        let lt = slice::from_raw_parts(log_tap, m);
        let sh = slice::from_raw_parts(shift_rad, m);
        let mut weights = Vec::with_capacity(m);
        let mut rhs0 = vec![0.0f64; n];
        let mut rhs1 = vec![0.0f64; n];
        for e in 0..m {
            let orig_e = model.branch_perm[e];
            let lte = lt[orig_e];
            let she_raw = sh[orig_e];
            if !lte.is_finite() || !she_raw.is_finite() {
                return -1;
            }
            let she = wrap_shift_rad(she_raw);
            let gft = model.lines[e][2];
            let bft = model.lines[e][3];
            let w = gft * gft + bft * bft;
            if !w.is_finite() {
                return -1;
            }
            weights.push(w);
            let [a, b] = model.ends[e];
            let w0 = w * lte;
            let w1 = w * she;
            rhs0[a] += w0; rhs0[b] -= w0;
            rhs1[a] += w1; rhs1[b] -= w1;
        }
        if !model.plan.solve_spd_2rhs(&weights, &mut rhs0, &mut rhs1) {
            return -1;
        }
        let vm = slice::from_raw_parts_mut(vm_out, n);
        let va = slice::from_raw_parts_mut(va_out, n);
        let va_slack = rhs1[slack_ranked];
        if !va_slack.is_finite() {
            return -1;
        }
        for i in 0..n {
            let vmi = rhs0[i].exp();
            let vai = rhs1[i] - va_slack;
            if !(vmi > 0.0 && vmi.is_finite() && vai.is_finite()) {
                return -1;
            }
            vm[i] = vmi;
            va[i] = vai;
        }
        0
    })).unwrap_or(-1)
}

pub unsafe fn solve(
    grid: *mut Grid, load: *const [f64; 2], bus: *mut [f64; 6], gen: *mut V,
    thermal: *mut [f64; 2], steps: usize, damping: f64, tol: f64, push: f64,
    trace: *mut f64, limits: *mut [f64; 3], recovery: u8,
) -> i32 {
    solve_ext(
        grid, load, bus, gen, thermal, steps, damping, tol, push, trace, limits, recovery,
        std::ptr::null_mut(),
    )
}

/// Extended single-period AC-OPF solve supporting native HVDC primal/dual IO `[n_dc][6]`
/// (`[p_dc, q_fr, q_to, m_p, m_q_fr, m_q_to]`). When `n_dc == 0`, `hvdc_io` may be null.
pub unsafe fn solve_ext(
    grid: *mut Grid, load: *const [f64; 2], bus: *mut [f64; 6], gen: *mut V,
    thermal: *mut [f64; 2], steps: usize, damping: f64, tol: f64, push: f64,
    trace: *mut f64, limits: *mut [f64; 3], recovery: u8,
    hvdc_io: *mut [f64; 6],
) -> i32 {
    solve_ext_with_deadline(
        grid, load, bus, gen, thermal, steps, damping, tol, push, trace, limits, recovery,
        hvdc_io, None,
    )
}

/// Extended single-period AC-OPF solve with optional wall-clock deadline checked inside every IPM iteration.
pub unsafe fn solve_ext_with_deadline(
    grid: *mut Grid, load: *const [f64; 2], bus: *mut [f64; 6], gen: *mut V,
    thermal: *mut [f64; 2], steps: usize, damping: f64, tol: f64, push: f64,
    trace: *mut f64, limits: *mut [f64; 3], recovery: u8,
    hvdc_io: *mut [f64; 6],
    deadline: Option<std::time::Instant>,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if grid.is_null() || load.is_null() || bus.is_null() || gen.is_null() || thermal.is_null() || trace.is_null() {
            return -1;
        }
        if steps > (i32::MAX - 1) as usize
            || !(damping >= 0.0 && damping.is_finite())
            || !(tol > 0.0 && tol.is_finite())
            || !(push >= 0.0 && push.is_finite())
        {
            return -1;
        }
        if (*grid).poisoned {
            return -1;
        }
        if (*grid).has_hvdc && hvdc_io.is_null() {
            return -1;
        }
        (*grid).poisoned = true;
        let rc = if recovery != 0 {
            iterate::<true>(grid, load, bus, gen, thermal, steps, damping, tol, push, trace, limits, hvdc_io, deadline)
        } else {
            iterate::<false>(grid, load, bus, gen, thermal, steps, damping, tol, push, trace, limits, hvdc_io, deadline)
        };
        (*grid).poisoned = false;
        rc
    })).unwrap_or(-1)
}

unsafe fn iterate<const RECOVERY: bool>(
    grid: *mut Grid, load: *const [f64; 2], bus: *mut [f64; 6], gen: *mut V,
    thermal_io: *mut [f64; 2], steps: usize, damping: f64, tol: f64, push: f64,
    trace: *mut f64, limits: *mut [f64; 3],
    hvdc_ptr: *mut [f64; 6],
    deadline: Option<std::time::Instant>,
) -> i32 {
    let model = &mut *grid;
    let n = model.buses.len(); let m = model.lines.len();
    let n_dc = model.hvdc.len();
    let load = slice::from_raw_parts(load, n);
    let bus = slice::from_raw_parts_mut(bus, n);
    let gen = slice::from_raw_parts_mut(gen, model.gen.len());
    let thermal_user = slice::from_raw_parts_mut(thermal_io, m);
    let trace_sl = slice::from_raw_parts_mut(trace, steps + 1);
    let mut empty_hvdc: [[f64; 6]; 0] = [];
    let hvdc_io: &mut [[f64; 6]] = if n_dc > 0 {
        slice::from_raw_parts_mut(hvdc_ptr, n_dc)
    } else {
        &mut empty_hvdc[..]
    };

    // Entry finiteness guard: reject NaN/Inf inputs cleanly before touching solver state.
    if !load.iter().flatten().all(|v| v.is_finite())
        || !bus.iter().flatten().all(|v| v.is_finite())
        || !gen.iter().flatten().all(|v| v.is_finite())
        || !thermal_user.iter().flatten().all(|v| v.is_finite())
        || !hvdc_io.iter().flatten().all(|v| v.is_finite())
    {
        return -1;
    }

    for e in 0..m {
        model.thermal_sorted[e] = model.terminal_prices(e, thermal_user[model.branch_perm[e]]);
    }
    if model.has_soft_thermal {
        model.path.line_soft.fill(ThermalSoftState::default());
    }
    if model.has_soft_voltage {
        model.path.bus_vsoft.fill(VoltageSoftState::default());
    }
    if model.has_soft_bus_pq {
        model.path.bus_pq.fill([BusPqChannelState::default(); 2]);
    }
    if model.has_hvdc {
        model.path.hvdc.fill(HvdcState::default());
        for d in 0..n_dc {
            let sp = &model.hvdc[d];
            if sp.bidir_lin_loss {
                let p0 = hvdc_io[d][0];
                model.path.hvdc[d].p_pos = p0.max(0.0).min(sp.p_max);
                model.path.hvdc[d].p_neg = (-p0).max(0.0).min(-sp.p_min);
            }
        }
    }
    model.angles.clear();
    if !limits.is_null() {
        let rows = slice::from_raw_parts(limits, m);
        for r in rows {
            if r[0].is_nan() || r[1].is_nan() || r[0] > r[1] || !r[2].is_finite() {
                return -1;
            }
        }
        model.angles.reserve(m);
        for e in 0..m { model.angles.push((rows[model.branch_perm[e]], Pair::default())); }
    }

    // Snapshot initial state into reusable scratch buffers before cold/warm solve
    // so saddle escape can restart cleanly with zero per-solve heap allocations.
    let save_init = !RECOVERY && steps >= 16;
    if save_init {
        let sc = &mut model.solve_scratch;
        sc.init_bus.clear(); sc.init_bus.extend_from_slice(bus);
        sc.init_gen.clear(); sc.init_gen.extend_from_slice(gen);
        sc.init_hvdc.clear(); sc.init_hvdc.extend_from_slice(hvdc_io);
        sc.init_th.clear(); sc.init_th.extend_from_slice(&model.thermal_sorted);
        sc.init_ang.clear(); sc.init_ang.extend(model.angles.iter().map(|(r, _)| *r));
    }

    let mut k_final = model.run_ipm_loop::<RECOVERY>(load, bus, gen, hvdc_io, steps, damping, tol, push, trace_sl, deadline);
    if k_final < 0 {
        // Write back last iterate thermal & angle duals even on non-convergence so callers can resume cleanly.
        model.export_thermal(thermal_user);
        if !limits.is_null() {
            for (e, (row, _)) in model.angles.iter().enumerate() {
                (*limits.add(model.branch_perm[e]))[2] = row[2];
            }
        }
        return k_final;
    }

    // Post-convergence second-order inertia check and saddle escape (non-recovery solves):
    // Factor the converged KKT system once with local shifts disabled at reg_check = 5e-4.
    // If negative pivots exceed 2n, attempt a monotone global-inertia solve from the initial
    // start and keep whichever converged KKT point achieves strictly lower objective cost.
    if save_init {
        {
            let sc = &mut model.solve_scratch;
            if model.has_soft_thermal {
                sc.conv_lsoft.clear(); sc.conv_lsoft.extend_from_slice(&model.path.line_soft);
            }
            if model.has_soft_voltage {
                sc.conv_vsoft.clear(); sc.conv_vsoft.extend_from_slice(&model.path.bus_vsoft);
                sc.conv_boxes.clear(); sc.conv_boxes.extend_from_slice(&model.path.boxes);
            }
            if model.has_soft_bus_pq {
                sc.conv_pq.clear(); sc.conv_pq.extend_from_slice(&model.path.bus_pq);
            }
            if model.has_hvdc {
                sc.conv_hvdc_st.clear(); sc.conv_hvdc_st.extend_from_slice(&model.path.hvdc);
            }
        }

        model.path.push = 1e-10;
        model.path.target = 1e-12;
        let _ = model.assemble_affine(bus, gen, hvdc_io, load, 5e-4, THERMAL_HESS_CAP, 0.0);
        let check_ok = model.plan.factor_and_solve_affine::<2>(false).is_some();
        let neg_excess = if check_ok {
            model.plan.negative.saturating_sub(2 * n)
        } else {
            0
        };
        let mut escaped = false;
        if neg_excess > 0 {
            {
                let sc = &mut model.solve_scratch;
                sc.conv_bus.clear(); sc.conv_bus.extend_from_slice(bus);
                sc.conv_gen.clear(); sc.conv_gen.extend_from_slice(gen);
                sc.conv_hvdc.clear(); sc.conv_hvdc.extend_from_slice(hvdc_io);
                sc.conv_th.clear(); sc.conv_th.extend_from_slice(&model.thermal_sorted);
                sc.conv_ang.clear(); sc.conv_ang.extend(model.angles.iter().map(|(r, _)| *r));

                bus.copy_from_slice(&sc.init_bus);
                gen.copy_from_slice(&sc.init_gen);
                hvdc_io.copy_from_slice(&sc.init_hvdc);
                model.thermal_sorted.copy_from_slice(&sc.init_th);
                for (e, (row, pair)) in model.angles.iter_mut().enumerate() {
                    *row = sc.init_ang[e];
                    *pair = Pair::default();
                }
            }
            if model.has_soft_thermal {
                model.path.line_soft.fill(ThermalSoftState::default());
            }
            if model.has_soft_voltage {
                model.path.bus_vsoft.fill(VoltageSoftState::default());
            }
            if model.has_soft_bus_pq {
                model.path.bus_pq.fill([BusPqChannelState::default(); 2]);
            }
            if model.has_hvdc {
                model.path.hvdc.fill(HvdcState::default());
                for d in 0..n_dc {
                    let sp = &model.hvdc[d];
                    if sp.bidir_lin_loss {
                        let p0 = hvdc_io[d][0];
                        model.path.hvdc[d].p_pos = p0.max(0.0).min(sp.p_max);
                        model.path.hvdc[d].p_neg = (-p0).max(0.0).min(-sp.p_min);
                    }
                }
            }
            let esc_steps = steps.max(120);
            let mut esc_trace = std::mem::take(&mut model.solve_scratch.esc_trace);
            esc_trace.clear();
            esc_trace.resize(esc_steps + 1, f64::NAN);
            let esc_k = model.run_ipm_loop::<true>(
                load, bus, gen, hvdc_io, esc_steps, damping, tol, push.max(0.2), &mut esc_trace, deadline,
            );
            escaped = if esc_k >= 0 {
                let dc = model.scaled_cost_delta(
                    &model.solve_scratch.conv_gen, gen, &model.solve_scratch.conv_hvdc, hvdc_io,
                    &model.solve_scratch.conv_hvdc_st, &model.solve_scratch.conv_lsoft,
                    &model.solve_scratch.conv_vsoft, &model.solve_scratch.conv_pq,
                );
                dc.is_finite() && dc < 0.0
            } else {
                false
            };
            if escaped {
                let ku = k_final as usize;
                let ek = esc_k as usize;
                let k_out = (ku + ek).min(steps);
                if ku + ek <= steps {
                    for j in 1..=ek {
                        trace_sl[ku + j] = esc_trace[j];
                    }
                } else {
                    trace_sl[k_out] = esc_trace[ek];
                }
                k_final = k_out as i32;
            } else {
                let sc = &model.solve_scratch;
                bus.copy_from_slice(&sc.conv_bus);
                gen.copy_from_slice(&sc.conv_gen);
                hvdc_io.copy_from_slice(&sc.conv_hvdc);
                model.thermal_sorted.copy_from_slice(&sc.conv_th);
                for (e, (row, _)) in model.angles.iter_mut().enumerate() {
                    *row = sc.conv_ang[e];
                }
            }
            model.solve_scratch.esc_trace = esc_trace;
        }
        if !escaped {
            let sc = &model.solve_scratch;
            if model.has_soft_thermal {
                model.path.line_soft.copy_from_slice(&sc.conv_lsoft);
            }
            if model.has_soft_voltage {
                model.path.bus_vsoft.copy_from_slice(&sc.conv_vsoft);
                model.path.boxes.copy_from_slice(&sc.conv_boxes);
            }
            if model.has_soft_bus_pq {
                model.path.bus_pq.copy_from_slice(&sc.conv_pq);
            }
            if model.has_hvdc {
                model.path.hvdc.copy_from_slice(&sc.conv_hvdc_st);
            }
        }
    }

    model.export_thermal(thermal_user);
    if !limits.is_null() {
        for (e, (row, _)) in model.angles.iter().enumerate() {
            (*limits.add(model.branch_perm[e]))[2] = row[2];
        }
    }
    k_final
}


impl Grid {
    /// Return an immutable shared `Arc<SymbolicPlan>` representing this grid's
    /// symbolic elimination pattern (O(1) zero-copy `Arc::clone`).
    pub fn shared_symbolic_plan(&self) -> Arc<SymbolicPlan> {
        Arc::clone(&self.plan.sym)
    }

    pub fn num_buses(&self) -> usize {
        self.buses.len()
    }

    pub fn num_branches(&self) -> usize {
        self.lines.len()
    }

    pub fn num_gens(&self) -> usize {
        self.gen.len()
    }

    pub fn has_soft_thermal(&self) -> bool {
        self.has_soft_thermal
    }

    pub fn has_soft_voltage(&self) -> bool {
        self.has_soft_voltage
    }

    pub fn has_soft_bus_pq(&self) -> bool {
        self.has_soft_bus_pq
    }

    pub fn num_hvdc(&self) -> usize {
        self.hvdc.len()
    }

    pub fn has_hvdc(&self) -> bool {
        self.has_hvdc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_jacobian_and_lagrangian_hessian_match_centered_differences() {
        let line = [1.12, -7.5, -0.91, 7.12, 1.24, -7.9, -1.5, 6.96, 0.6];
        let x = [1.02, 0.05, 0.99, -0.04];
        for row in [[0., 0.49, 0.17, 0.34], [0., 0., 0., 0.44], [0.1, 0.2, 0., 0.]] {
            let eval = |u: [f64; 4]| {
                // Zero barrier duals isolate the Lagrangian Hessian from
                // the positive semidefinite interior-point Schur term.
                let mut interior = [Interior { slack: 1., ..Default::default() }; 2];
                let mut cross = ZERO;
                let (s, c) = (u[1] - u[3]).sin_cos();
                let (o, step, _) = compute_branch(
                    false, u[0], u[1], -0.3, 0.05, u[2], u[3], -0.28, 0.02,
                    s, c, &line, Some(&row), [0.52, 0.67], false, None,
                    &mut interior, ThermalSoftSpec::default(), &mut ThermalSoftState::default(),
                    0., 0., 0., 0., THERMAL_HESS_CAP, &mut cross,
                );
                let h = [
                    [o.diag_a[0], o.diag_a[1], cross[0][0], cross[1][0]],
                    [o.diag_a[1], o.diag_a[2], cross[0][1], cross[1][1]],
                    [cross[0][0], cross[0][1], o.diag_b[0], o.diag_b[1]],
                    [cross[1][0], cross[1][1], o.diag_b[1], o.diag_b[2]],
                ];
                let grad = [o.stat_a[0], o.stat_a[1], o.stat_b[0], o.stat_b[1]];
                let limits = [-interior[0].margin, -interior[1].margin];
                (limits, grad, step.jac, h)
            };
            let (_, _, jac, h) = eval(x);
            let eps = 2.0e-6;
            for k in 0..4 {
                let (mut xp, mut xm) = (x, x);
                xp[k] += eps;
                xm[k] -= eps;
                let (cp, gp, ..) = eval(xp);
                let (cm, gm, ..) = eval(xm);
                for i in 0..2 {
                    assert!(((cp[i] - cm[i]) / (2. * eps) - jac[i][k]).abs() < 1e-7);
                }
                for i in 0..4 {
                    assert!(((gp[i] - gm[i]) / (2. * eps) - h[i][k]).abs() < 1e-7);
                }
            }
        }
    }

    fn sym4_neg_eigenvalues(mut a: M) -> usize {
        // Exact cyclic Jacobi diagonalization for 4x4 symmetric matrices.
        for _ in 0..40 {
            for p in 0..4 {
                for q in (p + 1)..4 {
                    let apq = a[p][q];
                    if apq.abs() < 1e-15 { continue; }
                    let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = (1.0 + t * t).sqrt().recip();
                    let s = t * c;
                    let app = a[p][p];
                    let aqq = a[q][q];
                    a[p][p] = app - t * apq;
                    a[q][q] = aqq + t * apq;
                    a[p][q] = 0.0;
                    a[q][p] = 0.0;
                    for r in 0..4 {
                        if r == p || r == q { continue; }
                        let arp = a[r][p];
                        let arq = a[r][q];
                        a[r][p] = c * arp - s * arq;
                        a[p][r] = a[r][p];
                        a[r][q] = s * arp + c * arq;
                        a[q][r] = a[r][q];
                    }
                }
            }
        }
        (0..4).filter(|&i| a[i][i] < 0.0).count()
    }

    #[test]
    fn chunks_outnumber_workers() {
        let pool = ThreadPool::new(2);
        let counts = [const { AtomicUsize::new(0) }; 5];
        pool.run_chunks(counts.len(), |i| { counts[i].fetch_add(1, Ordering::Relaxed); });
        assert!(counts.iter().all(|count| count.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn test_thread_pool_panic_safety() {
        let pool = ThreadPool::new(4);
        // 1. Main-thread panic inside parallel region must not leave workers dangling.
        let r1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(4, |tid, _| {
                if tid == 0 { panic!("intentional main panic"); }
            });
        }));
        assert!(r1.is_err());
        // Pool remains clean and functional afterwards.
        let sum = AtomicUsize::new(0);
        pool.run(4, |tid, _| { sum.fetch_add(tid + 1, Ordering::Relaxed); });
        assert_eq!(sum.load(Ordering::Relaxed), 10);

        // 2. Worker-thread panic must not deadlock main thread and must propagate panic.
        let r2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(4, |tid, _| {
                if tid == 2 { panic!("intentional worker panic"); }
            });
        }));
        assert!(r2.is_err());
        // Pool recovers cleanly for subsequent work.
        let sum2 = AtomicUsize::new(0);
        pool.run(4, |tid, _| { sum2.fetch_add(tid + 1, Ordering::Relaxed); });
        assert_eq!(sum2.load(Ordering::Relaxed), 10);

        // 3. Simulated fork() PID mismatch falls back cleanly to sequential execution.
        let mut forked = ThreadPool::new(2);
        assert_eq!(forked.pid, std::process::id());
        forked.pid = std::process::id().wrapping_add(1);
        let ran = AtomicUsize::new(0);
        forked.run(2, |tid, nw| {
            assert_eq!(tid, 0);
            assert_eq!(nw, 1);
            ran.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ran.load(Ordering::Relaxed), 1);
        // Restore real PID before drop so test worker thread joins cleanly.
        forked.pid = std::process::id();
    }

    #[test]
    fn test_factor_4x4_sym() {
        let mut d = ZERO;
        for i in 0..2 { d[i][i + 2] = 1.; d[i + 2][i] = 1.; }
        let (inv, neg) = factor_4x4_sym(d).unwrap();
        assert_eq!(neg, 2);
        let prod = product(d, inv);
        for i in 0..4 { for j in 0..4 { assert!((prod[i][j] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-13); } }
        assert!(factor_4x4_sym(ZERO).is_none());

        // Adversarial positive-C counterexample (caused false neg=2 in old fast Schur path):
        // Eigenvalues of [[1,0,1,0],[0,1,0,1],[1,0,2,0],[0,1,0,2]] are (3 +/- sqrt(5))/2 > 0 -> neg = 0.
        let pos_c: M = [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 2.0, 0.0],
            [0.0, 1.0, 0.0, 2.0],
        ];
        let (inv_pc, neg_pc) = factor_4x4_sym(pos_c).unwrap();
        assert_eq!(neg_pc, 0);
        assert_eq!(neg_pc, sym4_neg_eigenvalues(pos_c));
        let prod_pc = product(pos_c, inv_pc);
        for i in 0..4 { for j in 0..4 { assert!((prod_pc[i][j] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-13); } }

        // Stress-test exact inertia and inverse accuracy on 600 random symmetric 4x4 matrices
        // (including positive-C, indefinite-C, negative-C, and near-singular scales).
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f = || -> f64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        for case_idx in 0..600 {
            let mut a = ZERO;
            for r in 0..4 {
                for c in r..4 {
                    let v = 3.0 * next_f();
                    a[r][c] = v;
                    a[c][r] = v;
                }
            }
            if case_idx < 300 {
                // KKT-like with possibly positive C block (simulating Schur fill-in).
                a[0][0] = 2.0 + 5.0 * next_f().abs();
                a[1][1] = 2.0 + 5.0 * next_f().abs();
                a[2][2] = 2.0 * next_f();
                a[3][3] = 2.0 * next_f();
            }
            if let Some((inv_a, neg_a)) = factor_4x4_sym(a) {
                let prod_a = product(a, inv_a);
                let mut err_id = 0.0f64;
                for r in 0..4 {
                    for c in 0..4 {
                        err_id = err_id.max((prod_a[r][c] - if r == c { 1.0 } else { 0.0 }).abs());
                    }
                }
                assert!(err_id < 1e-10, "case={case_idx} err_id={err_id:e}");
                // Check inertia whenever well-conditioned (away from exact zero eigenvalue).
                if err_id < 1e-11 {
                    let neg_ref = sym4_neg_eigenvalues(a);
                    assert_eq!(neg_a, neg_ref, "inertia mismatch on case={case_idx}");
                }
            }
        }
    }

    #[test]
    fn test_sincos_batch8() {
        let mut max_err = 0.0f64;
        for blk in 0..1000 {
            let mut x = [0.0f64; 8];
            for j in 0..8 { x[j] = -50.0 + (blk * 8 + j) as f64 * 0.0125; }
            let (sv, cv) = sincos_batch8(x);
            for j in 0..8 {
                let (sr, cr) = x[j].sin_cos();
                max_err = max_err.max((sv[j] - sr).abs()).max((cv[j] - cr).abs());
            }
        }
        assert!(max_err < 1e-15, "max_err={:e}", max_err);
    }

    #[test]
    fn test_syrk_lower_rm_parity() {
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut next_f = || -> f64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        for &(nb, wb) in &[(1usize, 1usize), (3, 4), (4, 8), (7, 13), (12, 17), (19, 25)] {
            let m_rows = 4 * nb;
            let kw = 4 * wb;
            let ld = m_rows + 4;
            let mut l_cm = vec![0.0f64; kw * ld];
            let mut a_cm = vec![0.0f64; kw * ld];
            for k in 0..kw {
                for r in 0..m_rows {
                    l_cm[k * ld + r] = next_f();
                    a_cm[k * ld + r] = next_f();
                }
            }
            let mut u_rm = vec![0.0f64; m_rows * m_rows];
            // Test full call and split row-band call.
            let mid = (nb / 2) * 4;
            syrk_lower_rm(m_rows, kw, ld, &l_cm, &a_cm, &mut u_rm[..mid * m_rows], m_rows, 0, mid);
            syrk_lower_rm(m_rows, kw, ld, &l_cm, &a_cm, &mut u_rm[mid * m_rows..], m_rows, mid, m_rows);
            for pb in 0..nb {
                for qb in 0..=pb {
                    for rr in 0..4 {
                        let i = 4 * pb + rr;
                        for cc in 0..4 {
                            let j = 4 * qb + cc;
                            let mut ref_v = 0.0f64;
                            for k in 0..kw {
                                ref_v += l_cm[k * ld + i] * a_cm[k * ld + j];
                            }
                            assert!(
                                (u_rm[i * m_rows + j] - ref_v).abs() < 1e-11,
                                "syrk parity fail nb={nb} wb={wb} i={i} j={j}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_supernodal_plan_solve() {
        let n = 20;
        let mut edges = Vec::new();
        for i in 0..n {
            edges.push([i, (i + 1) % n]);
            if i + 3 < n { edges.push([i, i + 3]); }
            if i + 7 < n { edges.push([i, i + 7]); }
        }
        let rank = fast_min_fill_and_postorder(n, &edges);
        let ranked_edges: Vec<[usize; 2]> = edges.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let mut plan = Plan::new(n, &ranked_edges);
        for k in 0..n {
            let mut d = ZERO;
            d[0][0] = 5.0 + k as f64 * 0.1; d[1][1] = 4.0 + k as f64 * 0.05;
            d[2][2] = -2.0; d[3][3] = -2.5;
            d[0][2] = 0.8; d[2][0] = 0.8; d[1][3] = -0.7; d[3][1] = -0.7;
            plan.orig_diag[k] = d;
            plan.rhs[k] = [1.0, -0.5, 0.25, 0.75];
        }
        for idx in 0..plan.sym.orig_u.len() {
            let mut o = ZERO;
            o[0][0] = -0.3; o[1][1] = -0.2; o[0][2] = 0.1; o[2][0] = -0.15; o[1][3] = 0.12; o[3][1] = -0.11;
            plan.orig_off[idx] = o;
        }
        let rhs_copy = plan.rhs.clone();
        plan.factor_and_solve_affine::<2>(false).unwrap();
        assert_eq!(plan.negative, 2 * n);
        plan.rhs = rhs_copy.clone();
        plan.factor_and_solve_affine::<1>(true).unwrap();
        assert_eq!(plan.negative, 2 * n);
        let mut x = std::mem::take(&mut plan.rhs);
        let res = plan.refine_solution(&mut x, &rhs_copy, 1e-5, 1e-6);
        assert!(res < 1e-13, "res={:e}", res);
    }

    #[test]
    fn test_plan_non_postorder_safe_fallback() {
        // Deliberately interleaved non-postorder labels (0-2, 1-3, 2-4, 3-4) must solve cleanly.
        let n = 10;
        let edges = vec![[0, 2], [1, 3], [2, 6], [3, 7], [4, 8], [5, 8], [6, 9], [7, 9], [8, 9]];
        let mut plan = Plan::new(n, &edges);
        for k in 0..n {
            let mut d = ZERO;
            d[0][0] = 4.0; d[1][1] = 3.5; d[2][2] = -1.5; d[3][3] = -1.8;
            d[0][2] = 0.5; d[2][0] = 0.5; d[1][3] = -0.4; d[3][1] = -0.4;
            plan.orig_diag[k] = d;
            plan.rhs[k] = [1.0, 0.5, -0.5, 0.25];
        }
        for idx in 0..plan.sym.orig_u.len() {
            let mut o = ZERO;
            o[0][0] = -0.2; o[1][1] = -0.15;
            plan.orig_off[idx] = o;
        }
        let rhs_copy = plan.rhs.clone();
        plan.factor_and_solve_affine::<1>(true).unwrap();
        let mut x = std::mem::take(&mut plan.rhs);
        let res = plan.refine_solution(&mut x, &rhs_copy, 1e-5, 1e-6);
        assert!(res < 1e-13, "non-postorder res={:e}", res);
    }

    #[test]
    fn test_max_nan_unbounded_pair_and_mcc_dt() {
        assert!(max_nan(0.0, f64::NAN).is_nan());
        assert!(max_nan(f64::NAN, 0.0).is_nan());
        assert_eq!(max_nan(1.5, 2.5), 2.5);

        assert_eq!(normal(4.5, f64::NEG_INFINITY, f64::INFINITY, 0.0), 0.0);
        assert_eq!(normal(4.5, f64::NEG_INFINITY, f64::INFINITY, 0.25), 0.25);
        assert!(normal(f64::NAN, f64::NEG_INFINITY, f64::INFINITY, 0.0).is_nan());

        // Gondzio MCC double-negative guard: s_try < 0 and z_try < 0 must NOT cancel sign.
        let dt_neg = mcc_dt(-0.02, -0.02, 0.1, 10.0);
        assert!(dt_neg > 0.0, "expected positive correction on double-negative, got {dt_neg}");
    }

    #[test]
    fn test_connected_components() {
        assert_eq!(count_connected_components(0, &[]), 0);
        assert_eq!(count_connected_components(1, &[]), 1);
        assert_eq!(count_connected_components(4, &[[0, 1], [1, 2], [2, 3]]), 1);
        assert_eq!(count_connected_components(4, &[[0, 1], [2, 3]]), 2);
        assert_eq!(count_connected_components(5, &[[0, 1], [1, 0], [3, 4]]), 3);
        assert_eq!(count_connected_components(3, &[[0, 3]]), usize::MAX);
    }

    #[test]
    fn test_transformer_start_standalone_matches_plan_and_stiff() {
        let n = 12;
        let edges = vec![
            [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0],
            [1, 6], [6, 7], [7, 8], [8, 9], [9, 10], [10, 11], [11, 2], [3, 8], [1, 2],
        ];
        let weights: Vec<f64> = (0..edges.len()).map(|e| 10.0 + 3.5 * (e as f64)).collect();
        let log_tap: Vec<f64> = (0..edges.len()).map(|e| 0.02 * ((e as f64) - 5.0)).collect();
        let shift: Vec<f64> = (0..edges.len()).map(|e| 0.05 * ((e % 4) as f64 - 1.5)).collect();
        let slack = 4usize;

        let mut vm = vec![0.0; n];
        let mut va = vec![0.0; n];
        let rc = solve_laplacian_2rhs_standalone(n, &edges, &weights, &log_tap, &shift, slack, &mut vm, &mut va);
        assert_eq!(rc, 0);
        assert!(va[slack].abs() < 1e-15);

        let mut rhs0 = vec![0.0; n];
        let mut rhs1 = vec![0.0; n];
        let mut lhs0 = vec![0.0; n];
        let x0: Vec<f64> = vm.iter().map(|v| v.ln()).collect();
        for i in 0..n { lhs0[i] = x0[i]; }
        for (e, &[a, b]) in edges.iter().enumerate() {
            let w = weights[e];
            rhs0[a] += w * log_tap[e]; rhs0[b] -= w * log_tap[e];
            rhs1[a] += w * shift[e]; rhs1[b] -= w * shift[e];
            lhs0[a] += w * (x0[a] - x0[b]); lhs0[b] -= w * (x0[a] - x0[b]);
        }
        for i in 0..n {
            assert!((lhs0[i] - rhs0[i]).abs() < 1e-12, "vm eq mismatch at {i}");
        }
        let rank = fast_min_fill_and_postorder(n, &edges);
        let ranked_edges: Vec<[usize; 2]> = edges.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let plan = Plan::new(n, &ranked_edges);
        let mut p_rhs0 = vec![0.0; n];
        let mut p_rhs1 = vec![0.0; n];
        for i in 0..n { p_rhs0[rank[i]] = rhs0[i]; p_rhs1[rank[i]] = rhs1[i]; }
        assert!(plan.solve_spd_2rhs(&weights, &mut p_rhs0, &mut p_rhs1));
        let va_s = p_rhs1[rank[slack]];
        for i in 0..n {
            let rk = rank[i];
            assert!((vm[i] - p_rhs0[rk].exp()).abs() < 1e-13);
            assert!((va[i] - (p_rhs1[rk] - va_s)).abs() < 1e-13);
        }

        // Stiff 1e16-weight branch must stay SPD and finite without NaN/Inf.
        let mut stiff_w = weights.clone();
        stiff_w[0] = 1e16;
        assert_eq!(solve_laplacian_2rhs_standalone(n, &edges, &stiff_w, &log_tap, &shift, slack, &mut vm, &mut va), 0);
        assert!(vm.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(va.iter().all(|v| v.is_finite()));

        let mut sr0 = vec![0.0; n];
        let mut sr1 = vec![0.0; n];
        for (e, &[a, b]) in ranked_edges.iter().enumerate() {
            let w = stiff_w[e];
            sr0[a] += w * log_tap[e]; sr0[b] -= w * log_tap[e];
            sr1[a] += w * shift[e]; sr1[b] -= w * shift[e];
        }
        assert!(plan.solve_spd_2rhs(&stiff_w, &mut sr0, &mut sr1));
        assert!(sr0.iter().all(|v| v.is_finite()) && sr1.iter().all(|v| v.is_finite()));

        // Invalid inputs rejected cleanly.
        assert_eq!(solve_laplacian_2rhs_standalone(n, &edges, &weights, &log_tap, &shift, n, &mut vm, &mut va), -1);
    }

    #[test]
    fn test_soft_thermal_schur_exact_equivalence() {
        // Verify cancellation-free 2x2 soft ThermalStep local elimination satisfies
        // all 4 linearized local KKT equations for (ds1, ds2, dmu0, dmu1) to machine precision.
        let line: [f64; 9] = [1.5, -8.0, -1.4, 7.8, 1.5, -8.0, -1.4, 7.8, 0.25]; // rate_a = 0.5
        let regimes = [
            // (s1, s2, mu0, mu1, w1, c1, c2)
            (1e-8, 1e-9, 0.5, 0.1, 0.05, 36.359, 363.592),     // feasible
            (0.025, 1e-8, 30.0, 2.0, 0.05, 36.359, 363.592),   // tier-1 active
            (0.05 - 1e-7, 1e-7, 100.0, 10.0, 0.05, 36.359, 363.592), // kink
            (0.05 - 1e-8, 0.12, 240.0, 50.0, 0.05, 36.359, 363.592), // tier-2 active
            (0.0, 0.08, 280.0, 10.0, 0.0, 36.359, 363.592),    // single-tier w1=0
        ];
        for (idx, &(s1, s2, mu0, mu1, w1, c1, c2)) in regimes.iter().enumerate() {
            let mut line_int = [Interior::default(); 2];
            let mut soft = ThermalSoftState { s1, s2, m1: -c1 * 0.2, m2: c2 * 0.2, ..ThermalSoftState::default() };
            let spec = ThermalSoftSpec { w1, c1, c2, enabled: true };
            let mut cross = ZERO;
            let (_bo, ts, tss) = compute_branch(
                false, 1.02, 0.05, -0.3, 0.05, 0.99, -0.04, -0.28, 0.02,
                0.09f64.sin(), 0.09f64.cos(), &line, None, [mu0, mu1], false, None,
                &mut line_int, spec, &mut soft, 1e-6, 0.1, 0.01, 0.0, THERMAL_HESS_CAP, &mut cross,
            );
            assert!(tss.active && tss.det_i.is_finite() && tss.det_i > 0.0, "regime {idx}");

            let dx_ab = [0.002, -0.005, -0.001, 0.004];
            let t_line = [0.003, 0.0015];
            let t_soft = [0.0005, 0.0007, 0.0009];
            let mut st = [1.0, 1.0];
            let _ = tss.eval_soft_dir(&ts, dx_ab, &mut line_int, &mut soft, w1, t_line, t_soft, 0.995, &mut st);

            let dz0 = line_int[0].dz;
            let dz1 = line_int[1].dz;
            let ds1_s = soft.ds1;
            let ds2_s = soft.ds2;
            let dsig = ds1_s + ds2_s;
            let jdx0 = dot4(ts.jac[0], dx_ab);
            let jdx1 = dot4(ts.jac[1], dx_ab);

            // Eq 1 & 2: d_k * dz_k + z_k * p01 * dz_{1-k} + gamma * z_k * dsig = t_k - z_k * (m_k - jdx_k)
            let res0 = ts.denom[0] * dz0 + line_int[0].z * ts.p[2] * dz1 + tss.gamma * line_int[0].z * dsig
                - (t_line[0] - line_int[0].z * (line_int[0].margin - jdx0));
            let res1 = line_int[1].z * ts.p[2] * dz0 + ts.denom[1] * dz1 + tss.gamma * line_int[1].z * dsig
                - (t_line[1] - line_int[1].z * (line_int[1].margin - jdx1));
            assert!(res0.abs() < 1e-10, "regime {idx} res0={res0:e}");
            assert!(res1.abs() < 1e-10, "regime {idx} res1={res1:e}");

            // Eq 3 (if w1 > 0): h1 * ds1 - kappa * dsig - gamma * (dz0 + dz1) = g1(t_soft)
            if w1 > 0.0 {
                let g1 = tss.g1_0 - (t_soft[1] * soft.p1.hi.inv_denom - t_soft[0] * soft.p1.lo.inv_denom);
                let res_s1 = (ds1_s / tss.h1_inv) - tss.kappa * dsig - tss.gamma * (dz0 + dz1) - g1;
                assert!(res_s1.abs() < 1e-10, "regime {idx} res_s1={res_s1:e}");
            }
            // Eq 4: h2 * ds2 - kappa * dsig - gamma * (dz0 + dz1) = g2(t_soft)
            let g2 = tss.g2_0 + t_soft[2] * soft.p2.inv_denom;
            let res_s2 = (ds2_s / tss.h2_inv) - tss.kappa * dsig - tss.gamma * (dz0 + dz1) - g2;
            assert!(res_s2.abs() < 1e-10, "regime {idx} res_s2={res_s2:e}");
        }
    }

    #[test]
    fn test_soft_voltage_local_elimination() {
        let mut pair = Pair::default();
        let mut vsoft = VoltageSoftState::default();
        vsoft.hi.s1 = 0.01;
        vsoft.hi.s2 = 0.02;
        let spec = VoltageSoftSpec { w1: 0.02, c1: 50.0, c2: 500.0, enabled: true };
        let (bv, vst, _err, _stat) = linearize_bus_vm(
            1.13, 0.95, 1.05, 100.0, &mut pair, spec, &mut vsoft, 1e-6, 0.1, 0.01, 0.0,
        );
        assert!(bv.slope > 0.0 && bv.base.is_finite());
        let dv = -0.003;
        let t_v = 0.002;
        let t_s = [0.0004, 0.0006, 0.0008];
        let mut st = [1.0, 1.0];
        let _ = vst.hi.eval_dir(dv, &mut pair.hi, &mut vsoft.hi, spec.w1, t_v, t_s, 0.995, &mut st);
        let dz = pair.hi.dz;
        let dsig = vsoft.hi.ds1 + vsoft.hi.ds2;
        let d_v = pair.hi.slack + pair.hi.prox * pair.hi.z;
        let res_v = d_v * dz + pair.hi.z * dsig - (t_v - pair.hi.z * (pair.hi.margin - dv));
        assert!(res_v.abs() < 1e-11, "res_v={res_v:e}");
    }

    #[test]
    fn test_bus_pq_soft_local_elimination() {
        // Verify single-tier C3 (w1=0) and 2-tier (w1>0) local Schur equations across
        // feasible, tier-1, kink, tier-2, deficit, and surplus regimes to < 1e-11.
        let reg = 1e-6;
        let regimes = [
            // (w1, c1, c2, lam, sp1, sp2, sn1, sn2)
            (0.0, 500.0, 500.0, -10.0, 0.0, 1e-7, 0.0, 1e-7),
            (0.0, 500.0, 500.0, -500.0, 0.0, 0.25, 0.0, 1e-8),
            (0.0, 500.0, 500.0, 500.0, 0.0, 1e-8, 0.0, 0.18),
            (0.05, 50.0, 500.0, -50.0, 0.02, 1e-8, 1e-8, 1e-8),
            (0.05, 50.0, 500.0, -250.0, 0.05 - 1e-6, 1e-6, 1e-8, 1e-8),
            (0.05, 50.0, 500.0, -500.0, 0.05 - 1e-8, 0.15, 1e-8, 1e-8),
            (0.05, 50.0, 500.0, 500.0, 1e-8, 1e-8, 0.05 - 1e-8, 0.12),
        ];
        for (idx, &(w1, c1, c2, lam, sp1, sp2, sn1, sn2)) in regimes.iter().enumerate() {
            let spec = BusPqChannelSpec { w1, c1, c2, enabled: true };
            let mut st = BusPqChannelState::default();
            st.pos.s1 = sp1; st.pos.s2 = sp2;
            st.neg.s1 = sn1; st.neg.s2 = sn2;
            let (h_sum, _s_net, r_rhs, step, _err, _stat) = linearize_bus_pq_channel(
                lam, spec, &mut st, reg, 0.1, 0.01, 0.0,
            );
            assert!(h_sum > 0.0 && h_sum.is_finite(), "regime {idx}");
            let r_check = (step.r_p1_0 + step.r_p2_0) - (step.r_m1_0 + step.r_m2_0);
            assert!((r_rhs - r_check).abs() < 1e-12, "regime {idx}");

            let dlam = -0.37;
            let t_pos = [0.0003, 0.0005, 0.0007];
            let t_neg = [0.0002, 0.0004, 0.0009];
            let mut ftb = [1.0, 1.0];
            let (_q, cnt) = step.eval_dir(dlam, &mut st, w1, t_pos, t_neg, 0.995, &mut ftb);
            assert_eq!(cnt, if w1 > 0.0 { 6 } else { 2 });

            // Check Schur equivalence: d(s+ - s-) == r_0 - delta_rhs - h_sum * dlam
            let drhs = step.delta_rhs(&st, w1, t_pos, t_neg);
            let ds_net = (st.pos.ds1 + st.pos.ds2) - (st.neg.ds1 + st.neg.ds2);
            let ds_schur = r_check - drhs - h_sum * dlam;
            assert!((ds_net - ds_schur).abs() < 1e-11, "regime {idx}: ds_net={ds_net:e} ds_schur={ds_schur:e}");

            // Check exact linearized stationarity of tier-2 deficit & surplus:
            let p2 = &st.pos.p2;
            let res_p2 = (c2 + lam + dlam) - (p2.z + p2.dz) + reg * st.pos.ds2;
            assert!(res_p2.abs() < 1e-11, "regime {idx}: res_p2={res_p2:e}");
            let n2 = &st.neg.p2;
            let res_n2 = (c2 - lam - dlam) - (n2.z + n2.dz) + reg * st.neg.ds2;
            assert!(res_n2.abs() < 1e-11, "regime {idx}: res_n2={res_n2:e}");
            if w1 > 0.0 {
                let mp1_new = (st.pos.p1.hi.z + st.pos.p1.hi.dz) - (st.pos.p1.lo.z + st.pos.p1.lo.dz);
                let res_p1 = (c1 + lam + dlam) + mp1_new + reg * st.pos.ds1;
                assert!(res_p1.abs() < 1e-11, "regime {idx}: res_p1={res_p1:e}");
                let mn1_new = (st.neg.p1.hi.z + st.neg.p1.hi.dz) - (st.neg.p1.lo.z + st.neg.p1.lo.dz);
                let res_n1 = (c1 - lam - dlam) + mn1_new + reg * st.neg.ds1;
                assert!(res_n1.abs() < 1e-11, "regime {idx}: res_n1={res_n1:e}");
            }
        }
    }

    #[test]
    fn test_hvdc_schur_exact_equivalence() {
        // Verify exact Schur complement equivalence across:
        // (0) C3 lossless, (1) unidirectional linear loss, (2) bidirectional linear loss,
        // (3) lossless + active converter MVA circle (3x3 arrowhead inverse),
        // (4) bidirectional linear loss + active converter MVA circle (4x4 inverse).
        let reg = 1e-6;
        let cases = [
            // (p_min, p_max, loss0, loss1, s_fr_max, s_to_max, c1, c2, flip)
            (-1.0, 1.0, 0.0, 0.0, f64::INFINITY, f64::INFINITY, 0.0, 0.0, false),
            (0.0, 1.0, 0.02, 0.03, f64::INFINITY, f64::INFINITY, 0.5, 0.1, true),
            (-1.0, 1.0, 0.01, 0.04, f64::INFINITY, f64::INFINITY, 0.2, 0.05, false),
            (-1.0, 1.0, 0.0, 0.0, 0.85, 0.85, 0.0, 0.0, true),
            (-1.0, 1.0, 0.01, 0.03, 0.90, 0.90, 0.1, 0.02, false),
        ];
        for (idx, &(p_min, p_max, loss0, loss1, s_fr, s_to, c1, c2, flip)) in cases.iter().enumerate() {
            let bidir = loss1 > 0.0 && p_min < 0.0 && p_max > 0.0;
            let (l0_fr, l0_to, a_fr, a_to) = if bidir {
                (0.5 * loss0, 0.5 * loss0, 1.0, 1.0 - loss1)
            } else if loss1 == 0.0 {
                (0.5 * loss0, 0.5 * loss0, 1.0, 1.0)
            } else {
                (0.0, loss0, 1.0, 1.0 - loss1)
            };
            let spec = HvdcInternalSpec {
                a: 0, b: 1, p_min, p_max,
                q_fr_min: -0.5, q_fr_max: 0.6, q_to_min: -0.5, q_to_max: 0.6,
                loss0_fr: l0_fr, loss0_to: l0_to, alpha_fr: a_fr, alpha_to: a_to,
                s_fr_sq: if s_fr.is_finite() { s_fr * s_fr } else { f64::INFINITY },
                s_to_sq: if s_to.is_finite() { s_to * s_to } else { f64::INFINITY },
                c1, c2, bidir_lin_loss: bidir, has_mva: s_fr.is_finite() || s_to.is_finite(),
            };
            let io = [0.45, 0.20, -0.15, 0.02, -0.01, 0.03];
            let mut st = HvdcState { p_pos: 0.45, p_neg: 0.02, m_ppos: 0.01, m_pneg: 0.02, mu_sfr: 0.5, mu_sto: 0.3, ..HvdcState::default() };
            let mut cross = ZERO;
            let lp_a = -2.1; let lq_a = -0.3; let lp_b = -2.4; let lq_b = 0.2;
            let (ho, hs) = compute_hvdc(flip, &spec, lp_a, lq_a, lp_b, lq_b, io, &mut st, reg, 0.1, 0.01, 0.0, &mut cross);
            assert!(ho.err.is_finite(), "case {idx}");

            let dl_ab = [0.05, -0.02, -0.04, 0.03];
            let t_box = [[0.0002, 0.0003], [0.0001, 0.0004], [0.0005, 0.0002], [0.0003, 0.0006]];
            let t_conv = [0.0007, 0.0008];
            let mut ftb = [1.0, 1.0];
            let _ = hs.eval_dir(&spec, dl_ab, &mut st, t_box, t_conv, 0.995, &mut ftb);
            let dx = st.dx_last;
            let dr = hs.delta_rhs(&spec, &st, t_box, t_conv);

            // Verify -J_d * dx == S_d * dl_ab - (rhs_0 + dr)
            // Compute actual -J_d * dx:
            let neg_jdx = [
                -(hs.j_fr[0] * dx[0] + hs.j_fr[1] * dx[1]),
                -dx[2],
                -(hs.j_to[0] * dx[0] + hs.j_to[1] * dx[1]),
                -dx[3],
            ];
            // Compute S_d * dl_ab - (ho.rhs + dr) using assembled diag_a, diag_b, cross:
            let (k_ba_22, k_ba_23, k_ba_32, k_ba_33) = if !flip {
                (cross[2][2], cross[2][3], cross[3][2], cross[3][3])
            } else {
                (cross[2][2], cross[3][2], cross[2][3], cross[3][3])
            };
            let schur_a_p = ho.diag_a[0] * dl_ab[0] + ho.diag_a[1] * dl_ab[1] + k_ba_22 * dl_ab[2] + k_ba_32 * dl_ab[3] - (ho.rhs_a[0] + dr[0]);
            let schur_a_q = ho.diag_a[1] * dl_ab[0] + ho.diag_a[2] * dl_ab[1] + k_ba_23 * dl_ab[2] + k_ba_33 * dl_ab[3] - (ho.rhs_a[1] + dr[1]);
            let schur_b_p = k_ba_22 * dl_ab[0] + k_ba_23 * dl_ab[1] + ho.diag_b[0] * dl_ab[2] + ho.diag_b[1] * dl_ab[3] - (ho.rhs_b[0] + dr[2]);
            let schur_b_q = k_ba_32 * dl_ab[0] + k_ba_33 * dl_ab[1] + ho.diag_b[1] * dl_ab[2] + ho.diag_b[2] * dl_ab[3] - (ho.rhs_b[1] + dr[3]);

            assert!((neg_jdx[0] - schur_a_p).abs() < 1e-11, "case {idx} a_p: {:e}", neg_jdx[0] - schur_a_p);
            assert!((neg_jdx[1] - schur_a_q).abs() < 1e-11, "case {idx} a_q: {:e}", neg_jdx[1] - schur_a_q);
            assert!((neg_jdx[2] - schur_b_p).abs() < 1e-11, "case {idx} b_p: {:e}", neg_jdx[2] - schur_b_p);
            assert!((neg_jdx[3] - schur_b_q).abs() < 1e-11, "case {idx} b_q: {:e}", neg_jdx[3] - schur_b_q);
        }
    }

    #[test]
    fn test_runtime_simd_tier_parity() {
        use crate::simd::{
            add_block_4x4_scalar, sincos_batch8_scalar, sub_mtv_scalar, syrk_lower_rm_scalar,
        };
        #[cfg(target_arch = "x86_64")]
        use crate::simd::{
            add_block_4x4_avx2, add_block_4x4_avx512, sincos_batch8_avx2, sincos_batch8_avx512,
            sub_mm_4x4_atdup_avx512, sub_mtv_avx2, syrk_lower_rm_avx2, syrk_lower_rm_avx512,
        };
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f = || -> f64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };

        // 1. sincos_batch8 parity across scalar / AVX2+FMA / AVX-512 (including large & nonfinite fallback)
        for blk in 0..256 {
            let mut x = [0.0f64; 8];
            for j in 0..8 {
                x[j] = if blk == 255 && j == 0 {
                    2.5e5
                } else if blk == 255 && j == 1 {
                    f64::NAN
                } else {
                    -100.0 + (blk * 8 + j) as f64 * 0.1
                };
            }
            let (s_sc, c_sc) = sincos_batch8_scalar(x);
            let (s_rt, c_rt) = sincos_batch8(x);
            for j in 0..8 {
                if x[j].is_nan() {
                    assert!(s_sc[j].is_nan() && c_sc[j].is_nan() && s_rt[j].is_nan() && c_rt[j].is_nan());
                } else {
                    assert!((s_rt[j] - s_sc[j]).abs() < 1e-15);
                    assert!((c_rt[j] - c_sc[j]).abs() < 1e-15);
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                    let (s2, c2) = unsafe { sincos_batch8_avx2(x) };
                    for j in 0..8 {
                        if x[j].is_nan() {
                            assert!(s2[j].is_nan() && c2[j].is_nan());
                        } else {
                            assert!((s2[j] - s_sc[j]).abs() < 1e-15, "avx2 sin diff at blk={blk} j={j}");
                            assert!((c2[j] - c_sc[j]).abs() < 1e-15, "avx2 cos diff at blk={blk} j={j}");
                        }
                    }
                }
                if crate::simd::detect_simd_tier() == crate::simd::SIMD_AVX512
                {
                    let (s5, c5) = unsafe { sincos_batch8_avx512(x) };
                    for j in 0..8 {
                        if x[j].is_nan() {
                            assert!(s5[j].is_nan() && c5[j].is_nan());
                        } else {
                            assert!((s5[j] - s_sc[j]).abs() < 1e-15, "avx512 sin diff at blk={blk} j={j}");
                            assert!((c5[j] - c_sc[j]).abs() < 1e-15, "avx512 cos diff at blk={blk} j={j}");
                        }
                    }
                }
            }
        }

        // 2. syrk_lower_rm parity across scalar / AVX2+FMA / AVX-512
        for &(nb, wb) in &[(1usize, 1usize), (3, 4), (5, 7), (10, 12)] {
            let m_rows = 4 * nb;
            let kw = 4 * wb;
            let ld = (m_rows + 7) & !7;
            let mut l_cm = vec![0.0f64; kw * ld];
            let mut a_cm = vec![0.0f64; kw * ld];
            for k in 0..kw {
                for r in 0..m_rows {
                    l_cm[k * ld + r] = next_f();
                    a_cm[k * ld + r] = next_f();
                }
            }
            let mut u_sc = vec![0.0f64; m_rows * ld];
            syrk_lower_rm_scalar(m_rows, kw, ld, &l_cm, &a_cm, &mut u_sc, ld, 0, m_rows);
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                    let mut u2 = vec![0.0f64; m_rows * ld];
                    unsafe { syrk_lower_rm_avx2(m_rows, kw, ld, &l_cm, &a_cm, &mut u2, ld, 0, m_rows); }
                    for i in 0..m_rows {
                        let j_lim = ((i / 4 + 1) * 4).min(m_rows);
                        for j in 0..j_lim {
                            assert!((u2[i * ld + j] - u_sc[i * ld + j]).abs() < 1e-12);
                        }
                    }
                }
                if crate::simd::detect_simd_tier() == crate::simd::SIMD_AVX512
                {
                    let mut u5 = vec![0.0f64; m_rows * ld];
                    unsafe { syrk_lower_rm_avx512(m_rows, kw, ld, &l_cm, &a_cm, &mut u5, ld, 0, m_rows); }
                    for i in 0..m_rows {
                        let j_lim = ((i / 4 + 1) * 4).min(m_rows);
                        for j in 0..j_lim {
                            assert!((u5[i * ld + j] - u_sc[i * ld + j]).abs() < 1e-12);
                        }
                    }
                }
            }
        }

        // 3. 4x4 block microkernels + full supernodal factor_supernode parity across tiers
        let mut a = ZERO;
        let mut inv = ZERO;
        let mut dst_init = ZERO;
        let mut src = ZERO;
        for r in 0..4 {
            for c in 0..4 {
                a[r][c] = next_f();
                inv[r][c] = next_f();
                dst_init[r][c] = next_f();
                src[r][c] = next_f();
            }
        }
        let x = [next_f(), next_f(), next_f(), next_f()];
        let b_init = [next_f(), next_f(), next_f(), next_f()];
        let at = AtDup::from_a(&a);
        let l_sc = product(a, inv);
        let mut d_sc = dst_init;
        sub_mm_4x4_atdup_scalar(&mut d_sc, &l_sc, &at);
        let mut add_sc = dst_init;
        add_block_4x4_scalar(&mut add_sc, &src);
        let mut b_sc = b_init;
        sub_mtv_scalar(&mut b_sc, &a, x);

        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                let l2 = unsafe { mul_left_inv_avx2(&inv, &a) };
                let mut d2 = dst_init;
                unsafe { sub_mm_4x4_atdup_avx2(&mut d2, &l2, &at); }
                let mut add2 = dst_init;
                unsafe { add_block_4x4_avx2(&mut add2, &src); }
                let mut b2 = b_init;
                unsafe { sub_mtv_avx2(&mut b2, &a, x); }
                for r in 0..4 {
                    assert!((b2[r] - b_sc[r]).abs() < 1e-13);
                    for c in 0..4 {
                        assert!((l2[r][c] - l_sc[r][c]).abs() < 1e-13);
                        assert!((d2[r][c] - d_sc[r][c]).abs() < 1e-13);
                        assert!((add2[r][c] - add_sc[r][c]).abs() < 1e-13);
                    }
                }
            }
            if crate::simd::detect_simd_tier() == crate::simd::SIMD_AVX512
            {
                let mut d5 = dst_init;
                unsafe { sub_mm_4x4_atdup_avx512(&mut d5, &l_sc, &at); }
                let mut add5 = dst_init;
                unsafe { add_block_4x4_avx512(&mut add5, &src); }
                for r in 0..4 {
                    for c in 0..4 {
                        assert!((d5[r][c] - d_sc[r][c]).abs() < 1e-13);
                        assert!((add5[r][c] - add_sc[r][c]).abs() < 1e-13);
                    }
                }
            }
        }

        // End-to-end supernodal factorization parity across SIMD_SCALAR / SIMD_AVX2 / SIMD_AVX512
        let n = 24;
        let mut edges = Vec::new();
        for i in 0..n {
            edges.push([i, (i + 1) % n]);
            if i + 3 < n { edges.push([i, i + 3]); }
            if i + 7 < n { edges.push([i, i + 7]); }
        }
        let rank = fast_min_fill_and_postorder(n, &edges);
        let ranked_edges: Vec<[usize; 2]> = edges.iter().map(|&[u, v]| [rank[u], rank[v]]).collect();
        let sym = SymbolicPlan::new(n, &ranked_edges);
        let mut blocks_init = vec![ZERO; sym.total_blocks];
        let mut orig_diag_init = vec![ZERO; n];
        let mut rhs_init = vec![[0.0; 4]; n];
        let scale = vec![[1.0; 4]; n];
        for k in 0..n {
            let mut d = ZERO;
            d[0][0] = 5.0 + 0.1 * k as f64; d[1][1] = 4.0 + 0.05 * k as f64;
            d[2][2] = -2.0; d[3][3] = -2.5;
            d[0][2] = 0.8; d[2][0] = 0.8; d[1][3] = -0.7; d[3][1] = -0.7;
            orig_diag_init[k] = d;
            blocks_init[sym.col_diag[k] as usize] = d;
            rhs_init[k] = [next_f(), next_f(), next_f(), next_f()];
        }
        for idx in 0..sym.orig_u.len() {
            let mut o = ZERO;
            o[0][0] = -0.3; o[1][1] = -0.2; o[0][2] = 0.1; o[2][0] = -0.15;
            o[1][3] = 0.12; o[3][1] = -0.11;
            blocks_init[sym.orig_edge_blk[idx] as usize] = o;
        }

        let run_tier = |tier: u8| -> Vec<V> {
            let mut blocks = blocks_init.clone();
            let mut orig_diag = orig_diag_init.clone();
            let mut rhs = rhs_init.clone();
            let mut scr = FactorScratch::new(sym.max_deg, sym.max_sn_w);
            let mut neg = 0usize;
            let mut shifts = 0usize;
            let (mut du2, mut dv) = (Vec::new(), Vec::new());
            for sn in &sym.supernodes {
                let ok = match tier {
                    #[cfg(target_arch = "x86_64")]
                    SIMD_AVX512 => unsafe {
                        Plan::factor_supernode_avx512::<0, false>(
                            sn, &sym.col_diag, &sym.sn_rows, &sym.sn_upd,
                            &mut blocks, &mut rhs, &scale, &mut orig_diag,
                            &mut scr, &mut neg, &mut shifts,
                            0, u32::MAX, 0, usize::MAX,
                            &[], &mut [], &mut [], &mut du2, &mut dv, None,
                        )
                    },
                    #[cfg(target_arch = "x86_64")]
                    SIMD_AVX2 => unsafe {
                        Plan::factor_supernode_avx2::<0, false>(
                            sn, &sym.col_diag, &sym.sn_rows, &sym.sn_upd,
                            &mut blocks, &mut rhs, &scale, &mut orig_diag,
                            &mut scr, &mut neg, &mut shifts,
                            0, u32::MAX, 0, usize::MAX,
                            &[], &mut [], &mut [], &mut du2, &mut dv, None,
                        )
                    },
                    _ => Plan::factor_supernode_impl::<0, false, SIMD_SCALAR>(
                        sn, &sym.col_diag, &sym.sn_rows, &sym.sn_upd,
                        &mut blocks, &mut rhs, &scale, &mut orig_diag,
                        &mut scr, &mut neg, &mut shifts,
                        0, u32::MAX, 0, usize::MAX,
                        &[], &mut [], &mut [], &mut du2, &mut dv, None,
                    ),
                };
                assert!(ok.is_some());
            }
            for k in (0..n).rev() {
                let diag = sym.col_diag[k] as usize;
                let rs = sym.col_row_ptr[k] as usize;
                let re = sym.col_row_ptr[k + 1] as usize;
                let mut v = rhs[k];
                for p in 0..(re - rs) {
                    let row = sym.row_idx[rs + p] as usize;
                    sub_mtv_scalar(&mut v, &blocks[diag + 1 + p], rhs[row]);
                }
                rhs[k] = v;
            }
            rhs
        };

        let ref_x = run_tier(SIMD_SCALAR);
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                let x2 = run_tier(SIMD_AVX2);
                for k in 0..n {
                    for j in 0..4 {
                        assert!((x2[k][j] - ref_x[k][j]).abs() < 1e-12);
                    }
                }
            }
            if crate::simd::detect_simd_tier() == crate::simd::SIMD_AVX512
            {
                let x5 = run_tier(SIMD_AVX512);
                for k in 0..n {
                    for j in 0..4 {
                        assert!((x5[k][j] - ref_x[k][j]).abs() < 1e-12);
                    }
                }
            }
        }
    }
}
