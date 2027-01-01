//! Pure-Rust zero-cancellation SPD `MP-BlockTridiag` multi-period time-coupled
//! AC-OPF + BESS + generator-ramp solver.
#![allow(clippy::all)]

// Copyright (c) 2026 Hugo Polloli
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Multi-Period Block-Tridiagonal Time-Coupled AC-OPF Solver (SCOPF-12).
//!
//! Architecture:
//! 1. Exact Multi-Period AC-OPF Interior-Point Method:
//!    - T coupled periods (T = 24..96+) with generator ramp limits |Pg_t - Pg_{t-1}| <= R_g
//!      and BESS storage SoC dynamics SoC_t = SoC_{t-1} + dt*(eta_c*Pc_t - Pd_t/eta_d).
//!    - Exact Mehrotra Predictor-Corrector + lower-only Gondzio MCC + monotone recovery.
//! 2. Exact Spatial-Temporal Schur Complement & Block-Tridiagonal Linear Algebra:
//!    - Shared spatial symbolic ordering (FIFO min-fill + etree postorder + subset supernodes).
//!    - Per-period 4x4 bus-block supernodal LDL^T with AVX-512 / AVX2+FMA kernels,
//!      executed lock-free in parallel across all T time steps.
//!    - Exact etree-sparse forward solve L_t^{-1} E_{C_P} to form the active-bus Schur
//!      complement G_t = (A_t^{-1})_{C_P, C_P} in O(nnz_reach) work.
//!    - Exact symmetric quasi-definite (SQD) block-tridiagonal temporal Schur complement S
//!      over the (T-1) inter-temporal interfaces (scaled ramp duals + BESS SoC).
//!    - Hybrid Parallel Block Cyclic Reduction (for large interfaces/horizons) and Block Thomas,
//!      with SQD 2-block Cholesky and automatic partial-pivoted LU fallback.
#![allow(clippy::needless_range_loop)]

use std::cell::UnsafeCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

type V = [f64; 4];
type M = [V; 4];
const ZERO: M = [[0.0; 4]; 4];

#[inline(always)]
fn max_nan(a: f64, b: f64) -> f64 {
    if b.is_nan() || b > a { b } else { a }
}

// ============================================================================
// Persistent Panic-Safe Thread Pool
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
            task: UnsafeCell::new(TaskPayload { func: |_, _, _| {}, data: std::ptr::null() }),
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

    fn run_chunks<F: Fn(usize) + Sync>(&self, chunks: usize, max_threads: usize, f: F) {
        if chunks <= 1 {
            if chunks == 1 {
                f(0);
            }
            return;
        }
        let lim = chunks.min(max_threads).max(1);
        self.run(lim, |tid, workers| {
            for i in (tid..chunks).step_by(workers) {
                f(i);
            }
        });
    }

    fn run_chunks_tid<F: Fn(usize, usize) + Sync>(&self, chunks: usize, max_threads: usize, f: F) {
        if chunks <= 1 {
            if chunks == 1 {
                f(0, 0);
            }
            return;
        }
        let lim = chunks.min(max_threads).max(1);
        self.run(lim, |tid, workers| {
            for i in (tid..chunks).step_by(workers) {
                f(tid, i);
            }
        });
    }

    fn run_dynamic_tid<F: Fn(usize, usize) + Sync>(&self, chunks: usize, max_threads: usize, f: F) {
        if chunks <= 1 {
            if chunks == 1 {
                f(0, 0);
            }
            return;
        }
        let next = AtomicUsize::new(0);
        let lim = chunks.min(max_threads).max(1);
        self.run(lim, |tid, _workers| loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= chunks {
                break;
            }
            f(tid, i);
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
        let wait_guard = WaitGuard { inner: &self.inner, target: workers - 1 };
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

fn detect_threads_per_core() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__cpuid, __cpuid_count};
        #[allow(unused_unsafe)]
        unsafe {
            let leaf0 = __cpuid(0);
            let is_intel = leaf0.ebx == 0x756e_6547 && leaf0.edx == 0x4965_6e69 && leaf0.ecx == 0x6c65_746e;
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
    let phys = (avail / tpc).clamp(1, 16);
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
            if max_t > 1 { Some(ThreadPool::new(max_t)) } else { None }
        })
        .as_ref()?;
    if std::process::id() != pool.pid {
        return None;
    }
    Some(pool)
}

// ============================================================================
// 4x4 Block Vector & Matrix SIMD Kernels
// ============================================================================
#[inline(always)]
fn dot4(u: V, v: V) -> f64 {
    u[0].mul_add(v[0], u[1].mul_add(v[1], u[2].mul_add(v[2], u[3] * v[3])))
}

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
fn sub_mtv(b: &mut V, a: &M, x: V) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        let mut vb = _mm256_loadu_pd(b.as_ptr());
        let ap = a.as_ptr() as *const f64;
        vb = _mm256_fnmadd_pd(_mm256_set1_pd(x[0]), _mm256_loadu_pd(ap), vb);
        vb = _mm256_fnmadd_pd(_mm256_set1_pd(x[1]), _mm256_loadu_pd(ap.add(4)), vb);
        vb = _mm256_fnmadd_pd(_mm256_set1_pd(x[2]), _mm256_loadu_pd(ap.add(8)), vb);
        vb = _mm256_fnmadd_pd(_mm256_set1_pd(x[3]), _mm256_loadu_pd(ap.add(12)), vb);
        _mm256_storeu_pd(b.as_mut_ptr(), vb);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for j in 0..4 {
            b[j] -= a[0][j] * x[0] + a[1][j] * x[1] + a[2][j] * x[2] + a[3][j] * x[3];
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
struct HoistedInv {
    b0: __m256d,
    b1: __m256d,
    b2: __m256d,
    b3: __m256d,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
impl HoistedInv {
    #[inline(always)]
    unsafe fn from_inv(inv: &M) -> Self {
        let p = inv.as_ptr() as *const f64;
        Self {
            b0: _mm256_loadu_pd(p),
            b1: _mm256_loadu_pd(p.add(4)),
            b2: _mm256_loadu_pd(p.add(8)),
            b3: _mm256_loadu_pd(p.add(12)),
        }
    }

    #[inline(always)]
    unsafe fn mul_left(&self, a: &M) -> M {
        let mut out = ZERO;
        let op = out.as_mut_ptr() as *mut f64;
        for i in 0..4 {
            let mut acc = _mm256_mul_pd(_mm256_set1_pd(a[i][0]), self.b0);
            acc = _mm256_fmadd_pd(_mm256_set1_pd(a[i][1]), self.b1, acc);
            acc = _mm256_fmadd_pd(_mm256_set1_pd(a[i][2]), self.b2, acc);
            acc = _mm256_fmadd_pd(_mm256_set1_pd(a[i][3]), self.b3, acc);
            _mm256_storeu_pd(op.add(4 * i), acc);
        }
        out
    }
}

#[repr(C, align(64))]
#[derive(Copy, Clone)]
struct AtDup {
    rows: [[f64; 8]; 4],
}
impl Default for AtDup {
    fn default() -> Self { Self { rows: [[0.0; 8]; 4] } }
}
impl AtDup {
    #[inline(always)]
    fn from_a(a: &M) -> Self {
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

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
#[derive(Copy, Clone)]
struct HoistedL {
    l01: [__m512d; 4],
    l23: [__m512d; 4],
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
impl HoistedL {
    #[inline(always)]
    unsafe fn from_l(l: &M) -> Self {
        Self {
            l01: [
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[0][0])), _mm256_set1_pd(l[1][0]), 1),
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[0][1])), _mm256_set1_pd(l[1][1]), 1),
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[0][2])), _mm256_set1_pd(l[1][2]), 1),
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[0][3])), _mm256_set1_pd(l[1][3]), 1),
            ],
            l23: [
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[2][0])), _mm256_set1_pd(l[3][0]), 1),
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[2][1])), _mm256_set1_pd(l[3][1]), 1),
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[2][2])), _mm256_set1_pd(l[3][2]), 1),
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[2][3])), _mm256_set1_pd(l[3][3]), 1),
            ],
        }
    }

    #[inline(always)]
    unsafe fn sub_into(&self, dst: &mut M, at: &AtDup) {
        let ptr_d = dst.as_mut_ptr() as *mut f64;
        let at0 = _mm512_load_pd(at.rows[0].as_ptr());
        let at1 = _mm512_load_pd(at.rows[1].as_ptr());
        let at2 = _mm512_load_pd(at.rows[2].as_ptr());
        let at3 = _mm512_load_pd(at.rows[3].as_ptr());
        let mut d01 = _mm512_loadu_pd(ptr_d);
        let mut d23 = _mm512_loadu_pd(ptr_d.add(8));
        d01 = _mm512_fnmadd_pd(self.l01[0], at0, d01);
        d01 = _mm512_fnmadd_pd(self.l01[1], at1, d01);
        d01 = _mm512_fnmadd_pd(self.l01[2], at2, d01);
        d01 = _mm512_fnmadd_pd(self.l01[3], at3, d01);
        d23 = _mm512_fnmadd_pd(self.l23[0], at0, d23);
        d23 = _mm512_fnmadd_pd(self.l23[1], at1, d23);
        d23 = _mm512_fnmadd_pd(self.l23[2], at2, d23);
        d23 = _mm512_fnmadd_pd(self.l23[3], at3, d23);
        _mm512_storeu_pd(ptr_d, d01);
        _mm512_storeu_pd(ptr_d.add(8), d23);
    }
}

#[inline(always)]
fn sub_mm_4x4_atdup(dst: &mut M, l: &M, at: &AtDup) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
    unsafe {
        HoistedL::from_l(l).sub_into(dst, at);
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma",
        not(all(target_feature = "avx512f", target_feature = "avx512dq"))
    ))]
    unsafe {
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
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for r in 0..4 {
            let l0 = l[r][0]; let l1 = l[r][1]; let l2 = l[r][2]; let l3 = l[r][3];
            for s in 0..4 {
                dst[r][s] -= l0 * at.rows[0][s] + l1 * at.rows[1][s] + l2 * at.rows[2][s] + l3 * at.rows[3][s];
            }
        }
    }
}

#[allow(dead_code)]
#[inline(always)]
fn product(a: M, b: M) -> M {
    let mut c = ZERO;
    for i in 0..4 {
        let a0 = a[i][0]; let a1 = a[i][1]; let a2 = a[i][2]; let a3 = a[i][3];
        for j in 0..4 {
            c[i][j] = a0 * b[0][j] + a1 * b[1][j] + a2 * b[2][j] + a3 * b[3][j];
        }
    }
    c
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
unsafe fn syrk_lower_rm_avx512(
    m_rows: usize,
    kw: usize,
    ld: usize,
    l_cm: &[f64],
    a_cm: &[f64],
    u_rm: &mut [f64],
    u_ld: usize,
) {
    let mut i = 0usize;
    while i + 8 <= m_rows {
        let j_limit = (i + 8).min(m_rows);
        let mut j = 0usize;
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
                l_ptr = l_ptr.add(ld);
                a_ptr = a_ptr.add(ld);
            }
            let ub = u_rm.as_mut_ptr().add(i * u_ld + j);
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
                l_ptr = l_ptr.add(ld);
                a_ptr = a_ptr.add(ld);
            }
            let ub = u_rm.as_mut_ptr().add(i * u_ld + j);
            _mm256_storeu_pd(ub, c0); _mm256_storeu_pd(ub.add(u_ld), c1);
            _mm256_storeu_pd(ub.add(2 * u_ld), c2); _mm256_storeu_pd(ub.add(3 * u_ld), c3);
            _mm256_storeu_pd(ub.add(4 * u_ld), c4); _mm256_storeu_pd(ub.add(5 * u_ld), c5);
            _mm256_storeu_pd(ub.add(6 * u_ld), c6); _mm256_storeu_pd(ub.add(7 * u_ld), c7);
        }
        i += 8;
    }
    if i + 4 <= m_rows {
        let j_limit = m_rows;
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
                l_ptr = l_ptr.add(ld);
                a_ptr = a_ptr.add(ld);
            }
            let ub = u_rm.as_mut_ptr().add(i * u_ld + j);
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
                l_ptr = l_ptr.add(ld);
                a_ptr = a_ptr.add(ld);
            }
            let ub = u_rm.as_mut_ptr().add(i * u_ld + j);
            _mm256_storeu_pd(ub, c0); _mm256_storeu_pd(ub.add(u_ld), c1);
            _mm256_storeu_pd(ub.add(2 * u_ld), c2); _mm256_storeu_pd(ub.add(3 * u_ld), c3);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn syrk_lower_rm_avx2(
    m_rows: usize,
    kw: usize,
    ld: usize,
    l_cm: &[f64],
    a_cm: &[f64],
    u_rm: &mut [f64],
    u_ld: usize,
) {
    let mut i = 0usize;
    while i + 4 <= m_rows {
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
                let a0 = _mm256_loadu_pd(a_ptr);
                let a1 = _mm256_loadu_pd(a_ptr.add(4));
                let l0 = _mm256_set1_pd(*l_ptr);
                c00 = _mm256_fmadd_pd(l0, a0, c00); c01 = _mm256_fmadd_pd(l0, a1, c01);
                let l1 = _mm256_set1_pd(*l_ptr.add(1));
                c10 = _mm256_fmadd_pd(l1, a0, c10); c11 = _mm256_fmadd_pd(l1, a1, c11);
                let l2 = _mm256_set1_pd(*l_ptr.add(2));
                c20 = _mm256_fmadd_pd(l2, a0, c20); c21 = _mm256_fmadd_pd(l2, a1, c21);
                let l3 = _mm256_set1_pd(*l_ptr.add(3));
                c30 = _mm256_fmadd_pd(l3, a0, c30); c31 = _mm256_fmadd_pd(l3, a1, c31);
                l_ptr = l_ptr.add(ld);
                a_ptr = a_ptr.add(ld);
            }
            let ub = u_rm.as_mut_ptr().add(i * u_ld + j);
            _mm256_storeu_pd(ub, c00); _mm256_storeu_pd(ub.add(4), c01);
            _mm256_storeu_pd(ub.add(u_ld), c10); _mm256_storeu_pd(ub.add(u_ld + 4), c11);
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
                l_ptr = l_ptr.add(ld);
                a_ptr = a_ptr.add(ld);
            }
            let ub = u_rm.as_mut_ptr().add(i * u_ld + j);
            _mm256_storeu_pd(ub, c0); _mm256_storeu_pd(ub.add(u_ld), c1);
            _mm256_storeu_pd(ub.add(2 * u_ld), c2); _mm256_storeu_pd(ub.add(3 * u_ld), c3);
        }
        i += 4;
    }
}

fn syrk_lower_rm(m_rows: usize, kw: usize, ld: usize, l_cm: &[f64], a_cm: &[f64], u_rm: &mut [f64], u_ld: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        match native_grid_core::simd::detect_simd_tier() {
            native_grid_core::simd::SIMD_AVX512 => {
                unsafe { syrk_lower_rm_avx512(m_rows, kw, ld, l_cm, a_cm, u_rm, u_ld); }
                return;
            }
            native_grid_core::simd::SIMD_AVX2 => {
                unsafe { syrk_lower_rm_avx2(m_rows, kw, ld, l_cm, a_cm, u_rm, u_ld); }
                return;
            }
            _ => {}
        }
    }
    for i in 0..m_rows {
        let j_lim = ((i / 4 + 1) * 4).min(m_rows);
        for j in 0..j_lim {
            let mut s = 0.0;
            for k in 0..kw { s += l_cm[k * ld + i] * a_cm[k * ld + j]; }
            u_rm[i * u_ld + j] = s;
        }
    }
}

#[inline(always)]
fn inverse_4x4(mut a: M) -> Option<M> {
    let mut b = ZERO;
    let mut scale = [0.0_f64; 4];
    for i in 0..4 {
        b[i][i] = 1.0;
        let s = a[i][0].abs().max(a[i][1].abs()).max(a[i][2].abs()).max(a[i][3].abs());
        if s == 0.0 || !s.is_finite() { return None; }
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

// ============================================================================
// Ordering: FIFO-Bucketed Min-Fill + Elimination-Tree Postorder
// ============================================================================
fn fast_min_fill_and_postorder(n: usize, edges: &[[usize; 2]]) -> Vec<usize> {
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for &[a, b] in edges {
        if a != b { adj[a].push(b as u32); adj[b].push(a as u32); }
    }
    for row in &mut adj { row.sort_unstable(); row.dedup(); }
    let mut orig_edges: Vec<(u32, u32)> = Vec::with_capacity(edges.len());
    for (u, row) in adj.iter().enumerate() {
        for &v in row {
            if (u as u32) < v { orig_edges.push((u as u32, v)); }
        }
    }

    let mut rank0 = vec![usize::MAX; n];
    let mut next_k = 0usize;
    let mut q1 = VecDeque::with_capacity(n);
    let mut in_q = vec![false; n];
    for i in 0..n {
        if adj[i].len() <= 1 { q1.push_back(i as u32); in_q[i] = true; }
    }
    while let Some(v_u32) = q1.pop_front() {
        let v = v_u32 as usize;
        if rank0[v] != usize::MAX { continue; }
        rank0[v] = next_k; next_k += 1;
        let nbrs = std::mem::take(&mut adj[v]);
        for &u_u32 in &nbrs {
            let u = u_u32 as usize;
            let row = &mut adj[u];
            if let Some(pos) = row.iter().position(|&x| x == v_u32) { row.swap_remove(pos); }
            if row.len() <= 1 && !in_q[u] && rank0[u] == usize::MAX {
                in_q[u] = true; q1.push_back(u_u32);
            }
        }
    }

    let rem_nodes: Vec<usize> = (0..n).filter(|&i| rank0[i] == usize::MAX).collect();
    let m_rem = rem_nodes.len();
    if m_rem > 0 {
        let mut g2l = vec![u32::MAX; n];
        for (li, &gi) in rem_nodes.iter().enumerate() { g2l[gi] = li as u32; }
        let mut ladj: Vec<Vec<u32>> = vec![Vec::new(); m_rem];
        for (li, &gi) in rem_nodes.iter().enumerate() {
            ladj[li] = adj[gi].iter().map(|&u| g2l[u as usize]).collect();
        }
        let mut triangles = vec![0u32; m_rem];
        let mut mark = vec![0u32; m_rem];
        for i in 0..m_rem {
            let tag = (i + 1) as u32;
            for &j in &ladj[i] { mark[j as usize] = tag; }
            let mut cnt = 0u32;
            for &j in &ladj[i] {
                for &k in &ladj[j as usize] {
                    if mark[k as usize] == tag { cnt += 1; }
                }
            }
            triangles[i] = cnt / 2;
        }
        let mut epoch = m_rem as u32;
        let score = |d: u32, t: u32| -> u64 {
            let fill = (d as u64) * (d.saturating_sub(1) as u64) / 2 - (t as u64);
            (fill << 20) | (d as u64)
        };
        const FILL_BUCKETS: usize = 16;
        const DEG_BUCKETS: usize = 16;
        let mut buckets: Vec<VecDeque<u32>> = vec![VecDeque::new(); FILL_BUCKETS * DEG_BUCKETS];
        let mut heap: BinaryHeap<Reverse<(u64, u32)>> = BinaryHeap::with_capacity(m_rem);
        let mut keys = vec![0u64; m_rem];
        let mut done = vec![false; m_rem];
        let mut min_b = buckets.len();

        let push_item = |i: u32, sc: u64, buckets: &mut [VecDeque<u32>], heap: &mut BinaryHeap<Reverse<(u64, u32)>>, min_b: &mut usize| {
            let f = (sc >> 20) as usize;
            let d = (sc & ((1 << 20) - 1)) as usize;
            if f < FILL_BUCKETS && d < DEG_BUCKETS {
                let bi = f * DEG_BUCKETS + d;
                buckets[bi].push_back(i);
                if bi < *min_b { *min_b = bi; }
            } else {
                heap.push(Reverse((sc, i)));
            }
        };
        for i in 0..m_rem {
            let sc = score(ladj[i].len() as u32, triangles[i]);
            keys[i] = sc;
            push_item(i as u32, sc, &mut buckets, &mut heap, &mut min_b);
        }
        let mut dirty: Vec<u32> = Vec::with_capacity(256);
        let mut changed = vec![u32::MAX; m_rem];
        let mut in_clique = vec![u32::MAX; m_rem];
        for step in 0..m_rem {
            let step_u32 = step as u32;
            let v = loop {
                while min_b < buckets.len() && buckets[min_b].is_empty() { min_b += 1; }
                let b_key = if min_b < buckets.len() {
                    (((min_b / DEG_BUCKETS) as u64) << 20) | ((min_b % DEG_BUCKETS) as u64)
                } else {
                    u64::MAX
                };
                let h_key = heap.peek().map(|Reverse((k, _))| *k).unwrap_or(u64::MAX);
                if b_key <= h_key && min_b < buckets.len() {
                    let cand = buckets[min_b].pop_front().unwrap() as usize;
                    if !done[cand] && keys[cand] == b_key { break cand; }
                } else {
                    let Reverse((k, cand)) = heap.pop().unwrap();
                    let cu = cand as usize;
                    if !done[cu] && keys[cu] == k { break cu; }
                }
            };
            done[v] = true;
            let fill_v = (keys[v] >> 20) as usize;
            rank0[rem_nodes[v]] = next_k;
            next_k += 1;
            let v_u32 = v as u32;
            let neighbors = std::mem::take(&mut ladj[v]);
            for &i in &neighbors { in_clique[i as usize] = step_u32; }
            for &i in &neighbors {
                let iu = i as usize;
                let row = &mut ladj[iu];
                let pos = row.iter().position(|&x| x == v_u32).unwrap();
                row.swap_remove(pos);
                let mut sub_t = 0u32;
                for &j in row.iter() { if in_clique[j as usize] == step_u32 { sub_t += 1; } }
                triangles[iu] -= sub_t;
                dirty.push(i); changed[iu] = step_u32;
            }
            if fill_v > 0 && neighbors.len() > 1 {
                let deg_v = neighbors.len();
                for p in 0..deg_v {
                    let i = neighbors[p]; let iu = i as usize;
                    epoch = epoch.wrapping_add(1);
                    if epoch == 0 { mark.fill(0); epoch = 1; }
                    for &j in &ladj[iu] { mark[j as usize] = epoch; }
                    for q in (p + 1)..deg_v {
                        let j = neighbors[q]; let ju = j as usize;
                        if mark[ju] == epoch { continue; }
                        for &u in &ladj[ju] {
                            let uu = u as usize;
                            if mark[uu] == epoch {
                                triangles[iu] += 1; triangles[ju] += 1; triangles[uu] += 1;
                                if changed[uu] != step_u32 { dirty.push(u); changed[uu] = step_u32; }
                            }
                        }
                        ladj[iu].push(j); ladj[ju].push(i); mark[ju] = epoch;
                    }
                }
            }
            for &i in &dirty {
                let iu = i as usize;
                let key = score(ladj[iu].len() as u32, triangles[iu]);
                if key != keys[iu] {
                    keys[iu] = key;
                    push_item(i, key, &mut buckets, &mut heap, &mut min_b);
                }
            }
            dirty.clear();
        }
    }

    let mut lower_head = vec![u32::MAX; n];
    let mut lower_next = vec![u32::MAX; orig_edges.len()];
    let mut lower_val = vec![0u32; orig_edges.len()];
    for (idx, &(a, b)) in orig_edges.iter().enumerate() {
        let ra = rank0[a as usize]; let rb = rank0[b as usize];
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        lower_val[idx] = lo as u32;
        lower_next[idx] = lower_head[hi];
        lower_head[hi] = idx as u32;
    }
    let mut anc = vec![u32::MAX; n];
    let mut parent = vec![u32::MAX; n];
    for v in 0..n {
        let mut e = lower_head[v];
        while e != u32::MAX {
            let mut u = lower_val[e as usize] as usize;
            while u < v {
                let next = anc[u];
                anc[u] = v as u32;
                if next == u32::MAX { parent[u] = v as u32; break; }
                u = next as usize;
            }
            e = lower_next[e as usize];
        }
    }
    let mut sub_size = vec![1u32; n];
    let mut child_cnt = vec![0u32; n];
    let mut roots = Vec::new();
    for k in 0..n {
        let p = parent[k];
        if p == u32::MAX { roots.push(k as u32); }
        else { sub_size[p as usize] += sub_size[k]; child_cnt[p as usize] += 1; }
    }
    let mut child_ptr = vec![0usize; n + 1];
    for k in 0..n { child_ptr[k + 1] = child_ptr[k] + child_cnt[k] as usize; }
    let mut children = vec![0u32; child_ptr[n]];
    let mut fill_pos = child_ptr[..n].to_vec();
    for k in 0..n {
        let p = parent[k];
        if p != u32::MAX { children[fill_pos[p as usize]] = k as u32; fill_pos[p as usize] += 1; }
    }
    for k in 0..n {
        let s = child_ptr[k]; let e = child_ptr[k + 1];
        if e - s > 1 { children[s..e].sort_unstable_by_key(|&c| sub_size[c as usize]); }
    }
    let mut post = vec![0usize; n];
    let mut p_idx = 0usize;
    let mut stack: Vec<(u32, usize)> = Vec::with_capacity(n);
    for &root in &roots {
        stack.push((root, child_ptr[root as usize]));
        while let Some((node, ci)) = stack.last_mut() {
            let nu = *node as usize;
            if *ci < child_ptr[nu + 1] {
                let ch = children[*ci]; *ci += 1;
                stack.push((ch, child_ptr[ch as usize]));
            } else {
                post[nu] = p_idx; p_idx += 1;
                stack.pop();
            }
        }
    }
    let mut rank = vec![0usize; n];
    for orig in 0..n { rank[orig] = post[rank0[orig]]; }
    rank
}

// ============================================================================
// Shared Spatial Symbolic Plan + Etree Reach for Coupled Buses
// ============================================================================
struct Supernode {
    k0: u32,
    width: u32,
    row_start: u32,
    row_len: u32,
    upd_start: u32,
}

struct SpatialSymbol {
    n: usize,
    total_blocks: usize,
    col_diag: Vec<u32>,
    col_row_ptr: Vec<u32>,
    row_idx: Vec<u32>,
    supernodes: Vec<Supernode>,
    sn_rows: Vec<u32>,
    sn_upd: Vec<u32>,
    orig_u: Vec<u32>,
    orig_v: Vec<u32>,
    orig_edge_blk: Vec<u32>,
    branch_orig: Vec<u32>,
    branch_flip: Vec<u8>,
    dc_orig: Vec<u32>,
    dc_flip: Vec<u8>,
    max_deg: usize,
    max_sn_w: usize,
    max_syrk_r: usize,
    max_syrk_w: usize,
    // Exact etree reach for active coupled buses C
    coupled_buses: Vec<u32>,
    c_path_ptr: Vec<usize>,
    c_path_nodes: Vec<u32>,
    c_path_slot: Vec<u32>,
    k_active_ptr: Vec<usize>,
    k_active_c: Vec<u32>,
    total_kc: usize,
    max_k_active: usize,
}

impl SpatialSymbol {
    fn new(n: usize, ends: &[[usize; 2]], coupled_buses_raw: &[usize]) -> Self {
        Self::new_with_dc(n, ends, &[], coupled_buses_raw)
    }

    fn new_with_dc(
        n: usize,
        ends: &[[usize; 2]],
        dc_ends: &[[usize; 2]],
        coupled_buses_raw: &[usize],
    ) -> Self {
        let m = ends.len();
        let n_dc = dc_ends.len();
        // Tuple: (u_lo, v_hi, idx, flip, is_dc)
        let mut raw_edges: Vec<(u32, u32, u32, u8, u8)> = Vec::with_capacity(m + n_dc);
        for (e, &[a, b]) in ends.iter().enumerate() {
            if a < b { raw_edges.push((a as u32, b as u32, e as u32, 0, 0)); }
            else { raw_edges.push((b as u32, a as u32, e as u32, 1, 0)); }
        }
        for (d, &[a, b]) in dc_ends.iter().enumerate() {
            if a < b { raw_edges.push((a as u32, b as u32, d as u32, 0, 1)); }
            else { raw_edges.push((b as u32, a as u32, d as u32, 1, 1)); }
        }
        raw_edges.sort_unstable_by_key(|&(u, v, _, _, _)| (u, v));

        let mut orig_u = Vec::with_capacity(m + n_dc);
        let mut orig_v = Vec::with_capacity(m + n_dc);
        let mut branch_orig = vec![0u32; m];
        let mut branch_flip = vec![0u8; m];
        let mut dc_orig = vec![0u32; n_dc];
        let mut dc_flip = vec![0u8; n_dc];
        for &(u, v, idx, fl, is_dc) in &raw_edges {
            if orig_u.last() != Some(&u) || orig_v.last() != Some(&v) {
                orig_u.push(u); orig_v.push(v);
            }
            let oe = (orig_u.len() - 1) as u32;
            if is_dc == 0 {
                branch_orig[idx as usize] = oe;
                branch_flip[idx as usize] = fl;
            } else {
                dc_orig[idx as usize] = oe;
                dc_flip[idx as usize] = fl;
            }
        }
        let m_uniq = orig_u.len();

        let mut lower_cnt = vec![0u32; n];
        for &v in &orig_v { lower_cnt[v as usize] += 1; }
        let mut lower_ptr = vec![0usize; n + 1];
        for v in 0..n { lower_ptr[v + 1] = lower_ptr[v] + lower_cnt[v] as usize; }
        let mut lower_u = vec![0u32; m_uniq];
        let mut lpos = lower_ptr[..n].to_vec();
        for idx in 0..m_uniq {
            let v = orig_v[idx] as usize;
            lower_u[lpos[v]] = orig_u[idx]; lpos[v] += 1;
        }

        let mut anc = vec![u32::MAX; n];
        let mut parent = vec![u32::MAX; n];
        for v in 0..n {
            for &u0 in &lower_u[lower_ptr[v]..lower_ptr[v + 1]] {
                let mut u = u0 as usize;
                while u < v {
                    let next = anc[u]; anc[u] = v as u32;
                    if next == u32::MAX { parent[u] = v as u32; break; }
                    u = next as usize;
                }
            }
        }

        let mut mark = vec![u32::MAX; n];
        let mut col_rows: Vec<Vec<u32>> = vec![Vec::new(); n];
        for v in 0..n {
            mark[v] = v as u32;
            for &u0 in &lower_u[lower_ptr[v]..lower_ptr[v + 1]] {
                let mut u = u0 as usize;
                while u < v && mark[u] != v as u32 {
                    mark[u] = v as u32;
                    col_rows[u].push(v as u32);
                    let p = parent[u];
                    if p == u32::MAX { break; }
                    u = p as usize;
                }
            }
        }

        struct SnBuild { k0: usize, w: usize, rows: Vec<u32> }
        let mut child_cnt = vec![0u32; n];
        for k in 0..n { if parent[k] != u32::MAX { child_cnt[parent[k] as usize] += 1; } }
        let mut sn_list: Vec<SnBuild> = Vec::with_capacity(n);
        let mut k = 0usize;
        while k < n {
            let k0 = k; let mut w = 1usize;
            while k + 1 < n
                && parent[k] == (k + 1) as u32
                && child_cnt[k + 1] == 1
                && col_rows[k].len() == col_rows[k + 1].len() + 1
            {
                k += 1; w += 1;
            }
            let rows = std::mem::take(&mut col_rows[k]);
            sn_list.push(SnBuild { k0, w, rows });
            k += 1;
        }

        const MAX_SN_W: usize = 32;
        let mut merged: Vec<SnBuild> = Vec::with_capacity(sn_list.len());
        for cur in sn_list {
            let mut cur = cur;
            while let Some(prev) = merged.last() {
                let prev_parent_in_cur = prev.rows.first()
                    .map(|&r| (r as usize) >= cur.k0 && (r as usize) < cur.k0 + cur.w)
                    .unwrap_or(false);
                let new_w = prev.w + cur.w;
                if !prev_parent_in_cur || new_w > MAX_SN_W || cur.rows.len() < 8 { break; }
                let cur_end = (cur.k0 + cur.w) as u32;
                let mut pi = 0usize;
                while pi < prev.rows.len() && prev.rows[pi] < cur_end { pi += 1; }
                let prev_in_cur = pi;
                let mut is_subset = true;
                let mut ci = 0usize;
                while pi < prev.rows.len() {
                    while ci < cur.rows.len() && cur.rows[ci] < prev.rows[pi] { ci += 1; }
                    if ci == cur.rows.len() || cur.rows[ci] != prev.rows[pi] { is_subset = false; break; }
                    pi += 1; ci += 1;
                }
                if !is_subset { break; }
                let prev_after = prev.rows.len() - prev_in_cur;
                let added = prev.w * ((cur.w - prev_in_cur) + (cur.rows.len() - prev_after));
                if added <= 6 || added * 12 <= prev.w * (cur.w + cur.rows.len()) {
                    let prev = merged.pop().unwrap();
                    cur = SnBuild { k0: prev.k0, w: new_w, rows: cur.rows };
                } else { break; }
            }
            merged.push(cur);
        }

        let mut col_diag = vec![0u32; n];
        let mut col_row_ptr = vec![0u32; n + 1];
        let mut total_blocks = 0usize;
        let mut total_off_rows = 0usize;
        let mut max_deg = 0usize;
        let mut max_sn_w = 0usize;
        let mut max_syrk_r = 0usize;
        let mut max_syrk_w = 0usize;
        for sn in &merged {
            max_sn_w = max_sn_w.max(sn.w);
            if sn.w > 1 && sn.rows.len() >= 6 {
                max_syrk_r = max_syrk_r.max(sn.rows.len());
                max_syrk_w = max_syrk_w.max(sn.w);
            }
            for offset in 0..sn.w {
                let col = sn.k0 + offset;
                let rem_in_sn = sn.w - 1 - offset;
                let deg = rem_in_sn + sn.rows.len();
                max_deg = max_deg.max(deg);
                col_diag[col] = total_blocks as u32;
                total_blocks += 1 + deg;
                total_off_rows += deg;
                col_row_ptr[col + 1] = total_off_rows as u32;
            }
        }
        let mut row_idx = Vec::with_capacity(total_off_rows);
        for sn in &merged {
            for offset in 0..sn.w {
                let col = sn.k0 + offset;
                for r in (col + 1)..(sn.k0 + sn.w) { row_idx.push(r as u32); }
                row_idx.extend_from_slice(&sn.rows);
            }
        }

        let find_blk = |i: usize, j: usize| -> u32 {
            let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
            if lo == hi { col_diag[lo] } else {
                let s = col_row_ptr[lo] as usize;
                let e = col_row_ptr[lo + 1] as usize;
                let pos = row_idx[s..e].binary_search(&(hi as u32)).unwrap();
                col_diag[lo] + 1 + pos as u32
            }
        };

        let mut orig_edge_blk = Vec::with_capacity(m_uniq);
        for idx in 0..m_uniq { orig_edge_blk.push(find_blk(orig_u[idx] as usize, orig_v[idx] as usize)); }

        let mut supernodes = Vec::with_capacity(merged.len());
        let mut sn_rows = Vec::new();
        let mut sn_upd = Vec::new();
        for sn in &merged {
            let row_start = sn_rows.len() as u32;
            sn_rows.extend_from_slice(&sn.rows);
            let r = sn.rows.len();
            let upd_start = sn_upd.len() as u32;
            for p in 0..r {
                let row_p = sn.rows[p];
                for q in 0..=p {
                    let col_q = sn.rows[q] as usize;
                    if q == p { sn_upd.push(col_diag[col_q]); }
                    else {
                        let s = col_row_ptr[col_q] as usize;
                        let e = col_row_ptr[col_q + 1] as usize;
                        let pos = row_idx[s..e].binary_search(&row_p).unwrap();
                        sn_upd.push(col_diag[col_q] + 1 + pos as u32);
                    }
                }
            }
            supernodes.push(Supernode { k0: sn.k0 as u32, width: sn.w as u32, row_start, row_len: r as u32, upd_start });
        }

        // Exact reach of each coupled bus c in the supernodal L factor (note: subset amalgamation
        // can add explicit off-diagonals within merged supernodes, so compute exact graph reach
        // in L_sn via BFS/DAG traversal of row_idx rather than assuming un-amalgamated etree!).
        let mut coupled_buses: Vec<u32> = coupled_buses_raw.iter().map(|&b| b as u32).collect();
        coupled_buses.sort_unstable();
        coupled_buses.dedup();
        let nc = coupled_buses.len();

        let mut c_path_ptr = Vec::with_capacity(nc + 1);
        let mut c_path_nodes = Vec::new();
        let mut k_lists: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut visited = vec![u32::MAX; n];
        let mut heap_reach: BinaryHeap<Reverse<u32>> = BinaryHeap::new();

        for (ci, &cb) in coupled_buses.iter().enumerate() {
            let tag = ci as u32;
            c_path_ptr.push(c_path_nodes.len());
            visited[cb as usize] = tag;
            heap_reach.push(Reverse(cb));
            while let Some(Reverse(k_cur)) = heap_reach.pop() {
                c_path_nodes.push(k_cur);
                k_lists[k_cur as usize].push(tag);
                let ku = k_cur as usize;
                let rs = col_row_ptr[ku] as usize;
                let re = col_row_ptr[ku + 1] as usize;
                for &r_next in &row_idx[rs..re] {
                    if visited[r_next as usize] != tag {
                        visited[r_next as usize] = tag;
                        heap_reach.push(Reverse(r_next));
                    }
                }
            }
        }
        c_path_ptr.push(c_path_nodes.len());

        let mut k_active_ptr = Vec::with_capacity(n + 1);
        let mut k_active_c = Vec::with_capacity(c_path_nodes.len());
        let mut max_k_active = 0usize;
        for k_cur in 0..n {
            k_active_ptr.push(k_active_c.len());
            max_k_active = max_k_active.max(k_lists[k_cur].len());
            k_active_c.extend_from_slice(&k_lists[k_cur]);
        }
        k_active_ptr.push(k_active_c.len());
        let total_kc = k_active_c.len();

        // Map each (ci, node_in_path) -> exact slot in W_compact (indexed by k_active_ptr[k] + offset)
        let mut c_path_slot = Vec::with_capacity(c_path_nodes.len());
        let mut k_cur_pos = k_active_ptr[..n].to_vec();
        for ci in 0..nc {
            let ps = c_path_ptr[ci];
            let pe = c_path_ptr[ci + 1];
            for idx in ps..pe {
                let kn = c_path_nodes[idx] as usize;
                let slot = k_cur_pos[kn];
                debug_assert_eq!(k_active_c[slot], ci as u32);
                k_cur_pos[kn] += 1;
                c_path_slot.push(slot as u32);
            }
        }

        Self {
            n,
            total_blocks,
            col_diag,
            col_row_ptr,
            row_idx,
            supernodes,
            sn_rows,
            sn_upd,
            orig_u,
            orig_v,
            orig_edge_blk,
            branch_orig,
            branch_flip,
            dc_orig,
            dc_flip,
            max_deg,
            max_sn_w,
            max_syrk_r,
            max_syrk_w,
            coupled_buses,
            c_path_ptr,
            c_path_nodes,
            c_path_slot,
            k_active_ptr,
            k_active_c,
            total_kc,
            max_k_active,
        }
    }

    fn solve_spd_2rhs(&self, edge_weights: &[f64], rhs0: &mut [f64], rhs1: &mut [f64]) -> bool {
        let n = self.n;
        let mut max_w = 0.0f64;
        for &w in edge_weights {
            if !(w >= 0.0 && w.is_finite()) { return false; }
            if w > max_w { max_w = w; }
        }
        let w_scale = if max_w > 1e10 { 1e10 / max_w } else { 1.0 };
        if w_scale != 1.0 {
            for i in 0..n { rhs0[i] *= w_scale; rhs1[i] *= w_scale; }
        }
        let mut val = vec![0.0f64; self.total_blocks];
        for i in 0..n { val[self.col_diag[i] as usize] = 1.0; }
        for (e, &w_raw) in edge_weights.iter().enumerate() {
            let w = w_raw * w_scale;
            let oe = self.branch_orig[e] as usize;
            let u = self.orig_u[oe] as usize;
            let v = self.orig_v[oe] as usize;
            val[self.col_diag[u] as usize] += w;
            val[self.col_diag[v] as usize] += w;
            val[self.orig_edge_blk[oe] as usize] -= w;
        }
        let mut l_tmp = vec![0.0f64; self.max_deg + self.max_sn_w + 4];
        let mut a_tmp = vec![0.0f64; self.max_deg + self.max_sn_w + 4];
        for sn in &self.supernodes {
            let k0 = sn.k0 as usize; let w = sn.width as usize; let r = sn.row_len as usize;
            let r_start = sn.row_start as usize; let u_start = sn.upd_start as usize;
            for j_sn in 0..w {
                let k = k0 + j_sn;
                let diag = self.col_diag[k] as usize;
                let dk = val[diag];
                if !(dk > 0.0 && dk.is_finite()) { return false; }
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
                    let row = self.sn_rows[r_start + p] as usize;
                    rhs0[row] -= a * x0; rhs1[row] -= a * x1;
                }
                for q in 0..rem_in {
                    let td_col = self.col_diag[k + 1 + q] as usize;
                    let aq = a_tmp[q];
                    val[td_col] -= l_tmp[q] * aq;
                    for p in (q + 1)..td { val[td_col + (p - q)] -= l_tmp[p] * aq; }
                }
                let mut pos = u_start;
                for p in 0..r {
                    let lp = l_tmp[rem_in + p];
                    for q in 0..=p {
                        val[self.sn_upd[pos] as usize] -= lp * a_tmp[rem_in + q];
                        pos += 1;
                    }
                }
            }
        }
        for k in (0..n).rev() {
            let diag = self.col_diag[k] as usize;
            let rs = self.col_row_ptr[k] as usize; let re = self.col_row_ptr[k + 1] as usize;
            let mut v0 = rhs0[k]; let mut v1 = rhs1[k];
            for p in 0..(re - rs) {
                let row = self.row_idx[rs + p] as usize;
                let l = val[diag + 1 + p];
                v0 -= l * rhs0[row]; v1 -= l * rhs1[row];
            }
            if !v0.is_finite() || !v1.is_finite() { return false; }
            rhs0[k] = v0; rhs1[k] = v1;
        }
        true
    }
}

// ============================================================================
// Per-Worker Spatial 4x4 Block LDL^T Scratch (reused across periods, O(n_threads) RAM)
// ============================================================================
struct PeriodScratch {
    l_buf: Vec<M>,
    at_dup: Vec<AtDup>,
    l_cm: Vec<f64>,
    a_cm: Vec<f64>,
    u_rm: Vec<f64>,
    work: Vec<V>,
    w_tmp: Vec<V>,
    w_compact: Vec<V>,
    dw_k: Vec<V>,
}

impl PeriodScratch {
    fn new(sym: &SpatialSymbol) -> Self {
        let md = sym.max_deg.max(16);
        let mw = sym.max_sn_w.max(4);
        let (l_cm_len, u_rm_len) = if sym.max_syrk_r > 0 && sym.max_syrk_w > 1 {
            let max_r = 4 * sym.max_syrk_r;
            let ld = (max_r + 7) & !7;
            (ld * 4 * sym.max_syrk_w, max_r.max(8) * ld)
        } else {
            (0, 0)
        };
        let has_c = !sym.coupled_buses.is_empty();
        Self {
            l_buf: vec![ZERO; md + mw],
            at_dup: vec![AtDup::default(); md + mw],
            l_cm: vec![0.0; l_cm_len],
            a_cm: vec![0.0; l_cm_len],
            u_rm: vec![0.0; u_rm_len],
            work: vec![[0.0; 4]; sym.n],
            w_tmp: if has_c { vec![[0.0; 4]; sym.n] } else { Vec::new() },
            w_compact: if has_c { vec![[0.0; 4]; sym.total_kc] } else { Vec::new() },
            dw_k: if has_c { vec![[0.0; 4]; sym.max_k_active] } else { Vec::new() },
        }
    }

    fn mem_bytes(&self) -> usize {
        self.l_buf.capacity() * std::mem::size_of::<M>()
            + self.at_dup.capacity() * std::mem::size_of::<AtDup>()
            + (self.l_cm.capacity() + self.a_cm.capacity() + self.u_rm.capacity()) * 8
            + (self.work.capacity() + self.w_tmp.capacity() + self.w_compact.capacity() + self.dw_k.capacity())
                * std::mem::size_of::<V>()
    }
}

struct PeriodFactor {
    orig_diag: Vec<M>,
    orig_off: Vec<M>,
    blocks: Vec<M>,
    rhs: Vec<V>,
    rhs_orig: Vec<V>,
    scale: Vec<V>,
    equilibrated: bool,
    negative: usize,
    local_shifts: usize,
    max_diag_val: f64,
    g_mat: Vec<f64>, // nc x nc symmetric active-bus Schur (A_t^{-1})_{C_P, C_P}
}

impl PeriodFactor {
    fn new(sym: &SpatialSymbol) -> Self {
        let nc = sym.coupled_buses.len();
        Self {
            orig_diag: vec![ZERO; sym.n],
            orig_off: vec![ZERO; sym.orig_u.len()],
            blocks: vec![ZERO; sym.total_blocks],
            rhs: vec![[0.0; 4]; sym.n],
            rhs_orig: vec![[0.0; 4]; sym.n],
            scale: vec![[1.0; 4]; sym.n],
            equilibrated: false,
            negative: 0,
            local_shifts: 0,
            max_diag_val: 0.0,
            g_mat: vec![0.0; nc * nc],
        }
    }

    fn mem_bytes(&self) -> usize {
        (self.orig_diag.capacity() + self.orig_off.capacity() + self.blocks.capacity()) * std::mem::size_of::<M>()
            + (self.rhs.capacity() + self.rhs_orig.capacity() + self.scale.capacity()) * std::mem::size_of::<V>()
            + self.g_mat.capacity() * 8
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
                    delta *= 4.0;
                    let (inv2, c2) = factor_4x4_sym(d)?;
                    inv = inv2; count = c2;
                }
            }
            *neg_acc += count;
            Some(inv)
        } else if INERTIA_MODE == 2 {
            let (inv, count) = factor_4x4_sym(d)?;
            if count > 2 { *shift_acc += 1; }
            *neg_acc += count;
            Some(inv)
        } else {
            *neg_acc += 2;
            inverse_4x4(d)
        }
    }

    fn factor_and_solve_spatial<const INERTIA_MODE: u8>(
        &mut self,
        sym: &SpatialSymbol,
        scratch: &mut PeriodScratch,
        check_res: bool,
    ) -> Option<()> {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { self.factor_and_solve_spatial_avx2::<INERTIA_MODE>(sym, scratch, check_res) };
        }
        self.factor_and_solve_spatial_impl::<INERTIA_MODE>(sym, scratch, check_res)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn factor_and_solve_spatial_avx2<const INERTIA_MODE: u8>(
        &mut self,
        sym: &SpatialSymbol,
        scratch: &mut PeriodScratch,
        check_res: bool,
    ) -> Option<()> {
        self.factor_and_solve_spatial_impl::<INERTIA_MODE>(sym, scratch, check_res)
    }

    #[inline(always)]
    fn factor_and_solve_spatial_impl<const INERTIA_MODE: u8>(
        &mut self,
        sym: &SpatialSymbol,
        scratch: &mut PeriodScratch,
        check_res: bool,
    ) -> Option<()> {
        let n = sym.n;
        let m_uniq = sym.orig_u.len();
        let mut md = 0.0f64;
        for d in &self.orig_diag {
            md = md.max(d[0][0].abs()).max(d[1][1].abs()).max(d[2][2].abs()).max(d[3][3].abs());
        }
        self.max_diag_val = md;
        self.rhs_orig.copy_from_slice(&self.rhs);

        let equilibrate = md > 1e7 || check_res;
        self.equilibrated = equilibrate;
        self.blocks.fill(ZERO);

        if !equilibrate {
            self.scale.fill([1.0; 4]);
            for k in 0..n { self.blocks[sym.col_diag[k] as usize] = self.orig_diag[k]; }
            for idx in 0..m_uniq { self.blocks[sym.orig_edge_blk[idx] as usize] = self.orig_off[idx]; }
        } else {
            for k in 0..n {
                let d = &self.orig_diag[k];
                let mut w = [0.0f64; 4];
                for r in 0..4 { w[r] = d[r][0].abs().max(d[r][1].abs()).max(d[r][2].abs()).max(d[r][3].abs()); }
                scratch.work[k] = w;
            }
            for idx in 0..m_uniq {
                let u = sym.orig_u[idx] as usize; let v = sym.orig_v[idx] as usize;
                let a = &self.orig_off[idx];
                for r in 0..4 {
                    for s in 0..4 {
                        let val = a[r][s].abs();
                        if val > scratch.work[v][r] { scratch.work[v][r] = val; }
                        if val > scratch.work[u][s] { scratch.work[u][s] = val; }
                    }
                }
            }
            for i in 0..n {
                for j in 0..4 {
                    let v = scratch.work[i][j];
                    let s = if v > 0.0 { v.sqrt().recip() } else { 1.0 };
                    self.scale[i][j] = s;
                    self.rhs[i][j] *= s;
                }
            }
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

        let mut neg = 0usize;
        let mut shifts = 0usize;
        for sn in &sym.supernodes {
            let k0 = sn.k0 as usize; let w = sn.width as usize; let r = sn.row_len as usize;
            let r_start = sn.row_start as usize; let u_start = sn.upd_start as usize;
            if w == 1 {
                let k = k0;
                let diag = sym.col_diag[k] as usize;
                let inv = Self::factor_pivot::<INERTIA_MODE>(k, self.blocks[diag], &self.scale, &mut self.orig_diag[k], &mut neg, &mut shifts)?;
                self.blocks[diag] = inv;
                let xk = mul_mv(&inv, self.rhs[k]);
                self.rhs[k] = xk;
                if r == 0 { continue; }
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                let hinv = unsafe { HoistedInv::from_inv(&inv) };
                for p in 0..r {
                    let a = self.blocks[diag + 1 + p];
                    let row = sym.sn_rows[r_start + p] as usize;
                    sub_mv(&mut self.rhs[row], &a, xk);
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                    let l = unsafe { hinv.mul_left(&a) };
                    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
                    let l = product(a, inv);
                    scratch.l_buf[p] = l;
                    scratch.at_dup[p] = AtDup::from_a(&a);
                    self.blocks[diag + 1 + p] = l;
                }
                let mut pos = u_start;
                for p in 0..r {
                    let lp = &scratch.l_buf[p];
                    for q in 0..=p {
                        let dst_i = sym.sn_upd[pos] as usize; pos += 1;
                        sub_mm_4x4_atdup(&mut self.blocks[dst_i], lp, &scratch.at_dup[q]);
                    }
                }
            } else {
                let use_syrk = r >= 6;
                let m_rows = 4 * r;
                let ld = (m_rows + 7) & !7;
                let kw = 4 * w;
                for j_sn in 0..w {
                    let k = k0 + j_sn;
                    let diag = sym.col_diag[k] as usize;
                    let inv = Self::factor_pivot::<INERTIA_MODE>(k, self.blocks[diag], &self.scale, &mut self.orig_diag[k], &mut neg, &mut shifts)?;
                    self.blocks[diag] = inv;
                    let xk = mul_mv(&inv, self.rhs[k]);
                    self.rhs[k] = xk;
                    let rem_in = w - 1 - j_sn;
                    let total_d = rem_in + r;
                    if total_d == 0 { continue; }
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                    let hinv = unsafe { HoistedInv::from_inv(&inv) };
                    for p in 0..rem_in {
                        let a = self.blocks[diag + 1 + p];
                        sub_mv(&mut self.rhs[k + 1 + p], &a, xk);
                        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                        let l = unsafe { hinv.mul_left(&a) };
                        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
                        let l = product(a, inv);
                        scratch.l_buf[p] = l;
                        scratch.at_dup[p] = AtDup::from_a(&a);
                        self.blocks[diag + 1 + p] = l;
                    }
                    for p in 0..r {
                        let a = self.blocks[diag + 1 + rem_in + p];
                        let row = sym.sn_rows[r_start + p] as usize;
                        sub_mv(&mut self.rhs[row], &a, xk);
                        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                        let l = unsafe { hinv.mul_left(&a) };
                        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
                        let l = product(a, inv);
                        scratch.l_buf[rem_in + p] = l;
                        self.blocks[diag + 1 + rem_in + p] = l;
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
                    for q in 0..rem_in {
                        let t_diag = sym.col_diag[k + 1 + q] as usize;
                        let at_q = &scratch.at_dup[q];
                        sub_mm_4x4_atdup(&mut self.blocks[t_diag], &scratch.l_buf[q], at_q);
                        let mut dst_blk = t_diag + 1;
                        for p in (q + 1)..total_d {
                            sub_mm_4x4_atdup(&mut self.blocks[dst_blk], &scratch.l_buf[p], at_q);
                            dst_blk += 1;
                        }
                    }
                    if !use_syrk && r > 0 {
                        let mut pos = u_start;
                        for p in 0..r {
                            let lp = &scratch.l_buf[rem_in + p];
                            for q in 0..=p {
                                let dst_i = sym.sn_upd[pos] as usize; pos += 1;
                                sub_mm_4x4_atdup(&mut self.blocks[dst_i], lp, &scratch.at_dup[rem_in + q]);
                            }
                        }
                    }
                }
                if r > 0 && use_syrk {
                    syrk_lower_rm(m_rows, kw, ld, &scratch.l_cm, &scratch.a_cm, &mut scratch.u_rm, ld);
                    let mut pos = u_start;
                    for p in 0..r {
                        let r0 = (4 * p) * ld; let r1 = r0 + ld; let r2 = r1 + ld; let r3 = r2 + ld;
                        for q in 0..=p {
                            let jb = 4 * q;
                            let dst = &mut self.blocks[sym.sn_upd[pos] as usize]; pos += 1;
                            for c in 0..4 {
                                dst[0][c] -= scratch.u_rm[r0 + jb + c];
                                dst[1][c] -= scratch.u_rm[r1 + jb + c];
                                dst[2][c] -= scratch.u_rm[r2 + jb + c];
                                dst[3][c] -= scratch.u_rm[r3 + jb + c];
                            }
                        }
                    }
                }
            }
        }
        self.negative = neg;
        self.local_shifts = shifts;

        // Backward sweep for fused spatial initial solve y_t^(0) = A_t^{-1} f_t
        for k in (0..n).rev() {
            let diag = sym.col_diag[k] as usize;
            let rs = sym.col_row_ptr[k] as usize;
            let re = sym.col_row_ptr[k + 1] as usize;
            let mut v = self.rhs[k];
            for p in 0..(re - rs) {
                let row = sym.row_idx[rs + p] as usize;
                sub_mtv(&mut v, &self.blocks[diag + 1 + p], self.rhs[row]);
            }
            self.rhs[k] = v;
        }
        if equilibrate {
            for k in 0..n {
                for j in 0..4 { self.rhs[k][j] *= self.scale[k][j]; }
            }
        }
        Some(())
    }

    /// Exact active-bus Schur matrix G_t = (A_t^{-1})_{C_P, C_P} via sparse reach forward solve
    /// L_t W_t = E_{C_P} followed by G_t = S_C (sum_k W_k^T D_k^{-1} W_k) S_C.
    fn compute_schur_g(&mut self, sym: &SpatialSymbol, scratch: &mut PeriodScratch) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { self.compute_schur_g_avx2(sym, scratch); }
            return;
        }
        self.compute_schur_g_impl(sym, scratch);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn compute_schur_g_avx2(&mut self, sym: &SpatialSymbol, scratch: &mut PeriodScratch) {
        self.compute_schur_g_impl(sym, scratch);
    }

    #[inline(always)]
    fn compute_schur_g_impl(&mut self, sym: &SpatialSymbol, scratch: &mut PeriodScratch) {
        let nc = sym.coupled_buses.len();
        if nc == 0 { return; }
        let w_tmp = &mut scratch.w_tmp;
        let w_compact = &mut scratch.w_compact;

        // 1. Sparse forward solve for each coupled bus c along its exact DAG reach in L_t
        for ci in 0..nc {
            let ps = sym.c_path_ptr[ci];
            let pe = sym.c_path_ptr[ci + 1];
            for idx in ps..pe {
                w_tmp[sym.c_path_nodes[idx] as usize] = [0.0; 4];
            }
            w_tmp[sym.coupled_buses[ci] as usize][2] = 1.0;
            for idx in ps..pe {
                let k = sym.c_path_nodes[idx] as usize;
                let wk = w_tmp[k];
                w_compact[sym.c_path_slot[idx] as usize] = wk;
                let diag = sym.col_diag[k] as usize;
                let rs = sym.col_row_ptr[k] as usize;
                let re = sym.col_row_ptr[k + 1] as usize;
                for p in 0..(re - rs) {
                    let row = sym.row_idx[rs + p] as usize;
                    sub_mv(&mut w_tmp[row], &self.blocks[diag + 1 + p], wk);
                }
            }
        }

        // 2. Accumulate symmetric lower triangle G_t = sum_k W_k^T D_k^{-1} W_k
        self.g_mat.fill(0.0);
        let dw_k = &mut scratch.dw_k;
        for k in 0..sym.n {
            let ks = sym.k_active_ptr[k];
            let ke = sym.k_active_ptr[k + 1];
            let mk = ke - ks;
            if mk == 0 { continue; }
            let d_inv = &self.blocks[sym.col_diag[k] as usize];
            for a in 0..mk {
                dw_k[a] = mul_mv(d_inv, w_compact[ks + a]);
            }
            for a in 0..mk {
                let ca = sym.k_active_c[ks + a] as usize;
                let wa = w_compact[ks + a];
                let row_off = ca * nc;
                for b in 0..=a {
                    let cb = sym.k_active_c[ks + b] as usize;
                    self.g_mat[row_off + cb] += dot4(wa, dw_k[b]);
                }
            }
        }

        // 3. Symmetrize & apply diagonal equilibration scaling
        if self.equilibrated {
            for a in 0..nc {
                let sa = self.scale[sym.coupled_buses[a] as usize][2];
                for b in 0..=a {
                    let sb = self.scale[sym.coupled_buses[b] as usize][2];
                    let v = self.g_mat[a * nc + b] * (sa * sb);
                    self.g_mat[a * nc + b] = v;
                    self.g_mat[b * nc + a] = v;
                }
            }
        } else {
            for a in 0..nc {
                for b in 0..a {
                    let v = self.g_mat[a * nc + b];
                    self.g_mat[b * nc + a] = v;
                }
            }
        }
    }

    fn backsolve(&self, sym: &SpatialSymbol, y: &mut [V]) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { self.backsolve_avx2(sym, y); }
            return;
        }
        self.backsolve_impl(sym, y);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn backsolve_avx2(&self, sym: &SpatialSymbol, y: &mut [V]) {
        self.backsolve_impl(sym, y);
    }

    #[inline(always)]
    fn backsolve_impl(&self, sym: &SpatialSymbol, y: &mut [V]) {
        let n = sym.n;
        if self.equilibrated {
            for i in 0..n { for j in 0..4 { y[i][j] *= self.scale[i][j]; } }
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
        if self.equilibrated {
            for i in 0..n { for j in 0..4 { y[i][j] *= self.scale[i][j]; } }
        }
    }

    /// Compute r_y = f - A_t * y
    fn matvec_res(&self, sym: &SpatialSymbol, y: &[V], f: &[V], out: &mut [V]) {
        let n = sym.n;
        for k in 0..n {
            let mut v = f[k];
            sub_mv(&mut v, &self.orig_diag[k], y[k]);
            out[k] = v;
        }
        for idx in 0..sym.orig_u.len() {
            let u = sym.orig_u[idx] as usize;
            let v = sym.orig_v[idx] as usize;
            let a = &self.orig_off[idx];
            sub_mv(&mut out[v], a, y[u]);
            sub_mtv(&mut out[u], a, y[v]);
        }
    }
}

// ============================================================================
// Dense Matrix Kernels & Hybrid Block-Tridiagonal / Parallel Cyclic Reduction
// ============================================================================
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn gemm_acc_avx512(m: usize, n: usize, k: usize, first_col: usize, alpha: f64, a: &[f64], b: &[f64], c: &mut [f64]) {
    const KC: usize = 64;
    let mut pb_buf = [0.0f64; KC * 16];
    let mut p0 = 0usize;
    while p0 < k {
        let pk = (k - p0).min(KC);
        let mut j = first_col;
        while j + 16 <= n {
            for p in 0..pk {
                let src = b.as_ptr().add((p0 + p) * n + j);
                let dst = pb_buf.as_mut_ptr().add(p * 16);
                _mm512_storeu_pd(dst, _mm512_loadu_pd(src));
                _mm512_storeu_pd(dst.add(8), _mm512_loadu_pd(src.add(8)));
            }
            let mut i = 0usize;
            while i + 4 <= m {
                let c0p = c.as_mut_ptr().add(i * n + j);
                let c1p = c.as_mut_ptr().add((i + 1) * n + j);
                let c2p = c.as_mut_ptr().add((i + 2) * n + j);
                let c3p = c.as_mut_ptr().add((i + 3) * n + j);
                let mut c00 = _mm512_loadu_pd(c0p); let mut c01 = _mm512_loadu_pd(c0p.add(8));
                let mut c10 = _mm512_loadu_pd(c1p); let mut c11 = _mm512_loadu_pd(c1p.add(8));
                let mut c20 = _mm512_loadu_pd(c2p); let mut c21 = _mm512_loadu_pd(c2p.add(8));
                let mut c30 = _mm512_loadu_pd(c3p); let mut c31 = _mm512_loadu_pd(c3p.add(8));
                let a0 = a.as_ptr().add(i * k + p0);
                let a1 = a.as_ptr().add((i + 1) * k + p0);
                let a2 = a.as_ptr().add((i + 2) * k + p0);
                let a3 = a.as_ptr().add((i + 3) * k + p0);
                let mut bp = pb_buf.as_ptr();
                for p in 0..pk {
                    let b0 = _mm512_loadu_pd(bp);
                    let b1 = _mm512_loadu_pd(bp.add(8));
                    let v0 = _mm512_set1_pd(alpha * *a0.add(p));
                    c00 = _mm512_fmadd_pd(v0, b0, c00); c01 = _mm512_fmadd_pd(v0, b1, c01);
                    let v1 = _mm512_set1_pd(alpha * *a1.add(p));
                    c10 = _mm512_fmadd_pd(v1, b0, c10); c11 = _mm512_fmadd_pd(v1, b1, c11);
                    let v2 = _mm512_set1_pd(alpha * *a2.add(p));
                    c20 = _mm512_fmadd_pd(v2, b0, c20); c21 = _mm512_fmadd_pd(v2, b1, c21);
                    let v3 = _mm512_set1_pd(alpha * *a3.add(p));
                    c30 = _mm512_fmadd_pd(v3, b0, c30); c31 = _mm512_fmadd_pd(v3, b1, c31);
                    bp = bp.add(16);
                }
                _mm512_storeu_pd(c0p, c00); _mm512_storeu_pd(c0p.add(8), c01);
                _mm512_storeu_pd(c1p, c10); _mm512_storeu_pd(c1p.add(8), c11);
                _mm512_storeu_pd(c2p, c20); _mm512_storeu_pd(c2p.add(8), c21);
                _mm512_storeu_pd(c3p, c30); _mm512_storeu_pd(c3p.add(8), c31);
                i += 4;
            }
            while i < m {
                let cp = c.as_mut_ptr().add(i * n + j);
                let mut c00 = _mm512_loadu_pd(cp); let mut c01 = _mm512_loadu_pd(cp.add(8));
                let ap = a.as_ptr().add(i * k + p0);
                let mut bp = pb_buf.as_ptr();
                for p in 0..pk {
                    let v0 = _mm512_set1_pd(alpha * *ap.add(p));
                    c00 = _mm512_fmadd_pd(v0, _mm512_loadu_pd(bp), c00);
                    c01 = _mm512_fmadd_pd(v0, _mm512_loadu_pd(bp.add(8)), c01);
                    bp = bp.add(16);
                }
                _mm512_storeu_pd(cp, c00); _mm512_storeu_pd(cp.add(8), c01);
                i += 1;
            }
            j += 16;
        }
        if j + 8 <= n {
            let mut i = 0usize;
            while i + 4 <= m {
                let c0p = c.as_mut_ptr().add(i * n + j);
                let c1p = c.as_mut_ptr().add((i + 1) * n + j);
                let c2p = c.as_mut_ptr().add((i + 2) * n + j);
                let c3p = c.as_mut_ptr().add((i + 3) * n + j);
                let mut c00 = _mm512_loadu_pd(c0p); let mut c10 = _mm512_loadu_pd(c1p);
                let mut c20 = _mm512_loadu_pd(c2p); let mut c30 = _mm512_loadu_pd(c3p);
                let a0 = a.as_ptr().add(i * k + p0);
                let a1 = a.as_ptr().add((i + 1) * k + p0);
                let a2 = a.as_ptr().add((i + 2) * k + p0);
                let a3 = a.as_ptr().add((i + 3) * k + p0);
                let mut bp = b.as_ptr().add(p0 * n + j);
                for p in 0..pk {
                    let b0 = _mm512_loadu_pd(bp);
                    c00 = _mm512_fmadd_pd(_mm512_set1_pd(alpha * *a0.add(p)), b0, c00);
                    c10 = _mm512_fmadd_pd(_mm512_set1_pd(alpha * *a1.add(p)), b0, c10);
                    c20 = _mm512_fmadd_pd(_mm512_set1_pd(alpha * *a2.add(p)), b0, c20);
                    c30 = _mm512_fmadd_pd(_mm512_set1_pd(alpha * *a3.add(p)), b0, c30);
                    bp = bp.add(n);
                }
                _mm512_storeu_pd(c0p, c00); _mm512_storeu_pd(c1p, c10);
                _mm512_storeu_pd(c2p, c20); _mm512_storeu_pd(c3p, c30);
                i += 4;
            }
            while i < m {
                let cp = c.as_mut_ptr().add(i * n + j);
                let mut c00 = _mm512_loadu_pd(cp);
                let ap = a.as_ptr().add(i * k + p0);
                let mut bp = b.as_ptr().add(p0 * n + j);
                for p in 0..pk {
                    c00 = _mm512_fmadd_pd(_mm512_set1_pd(alpha * *ap.add(p)), _mm512_loadu_pd(bp), c00);
                    bp = bp.add(n);
                }
                _mm512_storeu_pd(cp, c00);
                i += 1;
            }
            j += 8;
        }
        while j < n {
            for i in 0..m {
                let mut s = c[i * n + j];
                for p in 0..pk {
                    s = (alpha * a[i * k + p0 + p]).mul_add(b[(p0 + p) * n + j], s);
                }
                c[i * n + j] = s;
            }
            j += 1;
        }
        p0 += pk;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_acc_avx2(m: usize, n: usize, k: usize, first_col: usize, alpha: f64, a: &[f64], b: &[f64], c: &mut [f64]) {
    const KC: usize = 64;
    let mut pb_buf = [0.0f64; KC * 8];
    let mut p0 = 0usize;
    while p0 < k {
        let pk = (k - p0).min(KC);
        let mut j = first_col;
        while j + 8 <= n {
            for p in 0..pk {
                let src = b.as_ptr().add((p0 + p) * n + j);
                let dst = pb_buf.as_mut_ptr().add(p * 8);
                _mm256_storeu_pd(dst, _mm256_loadu_pd(src));
                _mm256_storeu_pd(dst.add(4), _mm256_loadu_pd(src.add(4)));
            }
            let mut i = 0usize;
            while i + 4 <= m {
                let c0p = c.as_mut_ptr().add(i * n + j);
                let c1p = c.as_mut_ptr().add((i + 1) * n + j);
                let c2p = c.as_mut_ptr().add((i + 2) * n + j);
                let c3p = c.as_mut_ptr().add((i + 3) * n + j);
                let mut c00 = _mm256_loadu_pd(c0p); let mut c01 = _mm256_loadu_pd(c0p.add(4));
                let mut c10 = _mm256_loadu_pd(c1p); let mut c11 = _mm256_loadu_pd(c1p.add(4));
                let mut c20 = _mm256_loadu_pd(c2p); let mut c21 = _mm256_loadu_pd(c2p.add(4));
                let mut c30 = _mm256_loadu_pd(c3p); let mut c31 = _mm256_loadu_pd(c3p.add(4));
                let a0 = a.as_ptr().add(i * k + p0);
                let a1 = a.as_ptr().add((i + 1) * k + p0);
                let a2 = a.as_ptr().add((i + 2) * k + p0);
                let a3 = a.as_ptr().add((i + 3) * k + p0);
                let mut bp = pb_buf.as_ptr();
                for p in 0..pk {
                    let b0 = _mm256_loadu_pd(bp);
                    let b1 = _mm256_loadu_pd(bp.add(4));
                    let v0 = _mm256_set1_pd(alpha * *a0.add(p));
                    c00 = _mm256_fmadd_pd(v0, b0, c00); c01 = _mm256_fmadd_pd(v0, b1, c01);
                    let v1 = _mm256_set1_pd(alpha * *a1.add(p));
                    c10 = _mm256_fmadd_pd(v1, b0, c10); c11 = _mm256_fmadd_pd(v1, b1, c11);
                    let v2 = _mm256_set1_pd(alpha * *a2.add(p));
                    c20 = _mm256_fmadd_pd(v2, b0, c20); c21 = _mm256_fmadd_pd(v2, b1, c21);
                    let v3 = _mm256_set1_pd(alpha * *a3.add(p));
                    c30 = _mm256_fmadd_pd(v3, b0, c30); c31 = _mm256_fmadd_pd(v3, b1, c31);
                    bp = bp.add(8);
                }
                _mm256_storeu_pd(c0p, c00); _mm256_storeu_pd(c0p.add(4), c01);
                _mm256_storeu_pd(c1p, c10); _mm256_storeu_pd(c1p.add(4), c11);
                _mm256_storeu_pd(c2p, c20); _mm256_storeu_pd(c2p.add(4), c21);
                _mm256_storeu_pd(c3p, c30); _mm256_storeu_pd(c3p.add(4), c31);
                i += 4;
            }
            while i < m {
                let cp = c.as_mut_ptr().add(i * n + j);
                let mut c00 = _mm256_loadu_pd(cp); let mut c01 = _mm256_loadu_pd(cp.add(4));
                let ap = a.as_ptr().add(i * k + p0);
                let mut bp = pb_buf.as_ptr();
                for p in 0..pk {
                    let v0 = _mm256_set1_pd(alpha * *ap.add(p));
                    c00 = _mm256_fmadd_pd(v0, _mm256_loadu_pd(bp), c00);
                    c01 = _mm256_fmadd_pd(v0, _mm256_loadu_pd(bp.add(4)), c01);
                    bp = bp.add(8);
                }
                _mm256_storeu_pd(cp, c00); _mm256_storeu_pd(cp.add(4), c01);
                i += 1;
            }
            j += 8;
        }
        while j < n {
            for i in 0..m {
                let mut s = c[i * n + j];
                for p in 0..pk {
                    s = (alpha * a[i * k + p0 + p]).mul_add(b[(p0 + p) * n + j], s);
                }
                c[i * n + j] = s;
            }
            j += 1;
        }
        p0 += pk;
    }
}

/// Row-major dense GEMM: C += alpha * A * B (m x k) * (k x n) -> (m x n)
/// Runtime-dispatched L1-tiled AVX-512 / AVX2+FMA / scalar kernel.
#[inline]
fn gemm_acc(m: usize, n: usize, k: usize, alpha: f64, a: &[f64], b: &[f64], c: &mut [f64]) {
    gemm_acc_from(m, n, k, 0, alpha, a, b, c);
}

// Skip columns already eliminated in a triangular panel. The leading
// dimension remains n for both B and C, so no trailing matrix is copied.
#[inline]
fn gemm_acc_from(m: usize, n: usize, k: usize, first_col: usize, alpha: f64, a: &[f64], b: &[f64], c: &mut [f64]) {
    if m == 0 || first_col >= n || k == 0 { return; }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
            unsafe { gemm_acc_avx512(m, n, k, first_col, alpha, a, b, c); }
            return;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { gemm_acc_avx2(m, n, k, first_col, alpha, a, b, c); }
            return;
        }
    }
    for i in 0..m {
        let ci = &mut c[i * n..(i + 1) * n];
        let a_row = &a[i * k..(i + 1) * k];
        for p in 0..k {
            let aip = alpha * a_row[p];
            if aip == 0.0 { continue; }
            let bp = &b[p * n..(p + 1) * n];
            for j in first_col..n { ci[j] = aip.mul_add(bp[j], ci[j]); }
        }
    }
}

/// Blocked forward triangular solve L X = B in-place (L is n x n lower triangular, B is n x nrhs).
fn trsm_lower(n: usize, nrhs: usize, l: &[f64], b: &mut [f64]) {
    const BK: usize = 32;
    let mut panel = Vec::new();
    let mut b0 = 0usize;
    while b0 < n {
        let bs = (n - b0).min(BK);
        let b1 = b0 + bs;
        for i in b0..b1 {
            for k in b0..i {
                let lik = l[i * n + k];
                if lik == 0.0 { continue; }
                let (src, dst) = b.split_at_mut(i * nrhs);
                axpy_slice(-lik, &src[k * nrhs..(k + 1) * nrhs], &mut dst[0..nrhs]);
            }
            let inv_d = l[i * n + i].recip();
            let ri = &mut b[i * nrhs..(i + 1) * nrhs];
            for j in 0..nrhs { ri[j] *= inv_d; }
        }
        let rem = n - b1;
        if rem > 0 {
            panel.resize(rem * bs, 0.0);
            for r in 0..rem {
                let src = &l[(b1 + r) * n + b0..(b1 + r) * n + b1];
                panel[r * bs..(r + 1) * bs].copy_from_slice(src);
            }
            let (top, bot) = b.split_at_mut(b1 * nrhs);
            gemm_acc(rem, nrhs, bs, -1.0, &panel, &top[b0 * nrhs..b1 * nrhs], bot);
        }
        b0 = b1;
    }
}

/// Blocked backward triangular solve L^T X = B in-place (L is n x n lower triangular, B is n x nrhs).
fn trsm_lower_t(n: usize, nrhs: usize, l: &[f64], b: &mut [f64]) {
    const BK: usize = 32;
    let mut panel_t = Vec::new();
    let mut b1 = n;
    while b1 > 0 {
        let b0 = b1.saturating_sub(BK);
        let bs = b1 - b0;
        for i in (b0..b1).rev() {
            for k in (i + 1)..b1 {
                let lki = l[k * n + i];
                if lki == 0.0 { continue; }
                let (dst, src) = b.split_at_mut(k * nrhs);
                axpy_slice(-lki, &src[0..nrhs], &mut dst[i * nrhs..(i + 1) * nrhs]);
            }
            let inv_d = l[i * n + i].recip();
            let ri = &mut b[i * nrhs..(i + 1) * nrhs];
            for j in 0..nrhs { ri[j] *= inv_d; }
        }
        if b0 > 0 {
            panel_t.resize(b0 * bs, 0.0);
            for c in 0..bs {
                let row_l = &l[(b0 + c) * n..(b0 + c) * n + b0];
                for r in 0..b0 {
                    panel_t[r * bs + c] = row_l[r];
                }
            }
            let (top, bot) = b.split_at_mut(b0 * nrhs);
            gemm_acc(b0, nrhs, bs, -1.0, &panel_t, &bot[0..bs * nrhs], top);
        }
        b1 = b0;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn axpy_slice_avx512(alpha: f64, src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let va = _mm512_set1_pd(alpha);
    let mut j = 0usize;
    while j + 16 <= n {
        let d0 = _mm512_loadu_pd(dst.as_ptr().add(j));
        let s0 = _mm512_loadu_pd(src.as_ptr().add(j));
        let d1 = _mm512_loadu_pd(dst.as_ptr().add(j + 8));
        let s1 = _mm512_loadu_pd(src.as_ptr().add(j + 8));
        _mm512_storeu_pd(dst.as_mut_ptr().add(j), _mm512_fmadd_pd(va, s0, d0));
        _mm512_storeu_pd(dst.as_mut_ptr().add(j + 8), _mm512_fmadd_pd(va, s1, d1));
        j += 16;
    }
    if j + 8 <= n {
        let d0 = _mm512_loadu_pd(dst.as_ptr().add(j));
        let s0 = _mm512_loadu_pd(src.as_ptr().add(j));
        _mm512_storeu_pd(dst.as_mut_ptr().add(j), _mm512_fmadd_pd(va, s0, d0));
        j += 8;
    }
    while j < n { dst[j] = alpha.mul_add(src[j], dst[j]); j += 1; }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_slice_avx2(alpha: f64, src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    let va = _mm256_set1_pd(alpha);
    let mut j = 0usize;
    while j + 8 <= n {
        let d0 = _mm256_loadu_pd(dst.as_ptr().add(j));
        let s0 = _mm256_loadu_pd(src.as_ptr().add(j));
        let d1 = _mm256_loadu_pd(dst.as_ptr().add(j + 4));
        let s1 = _mm256_loadu_pd(src.as_ptr().add(j + 4));
        _mm256_storeu_pd(dst.as_mut_ptr().add(j), _mm256_fmadd_pd(va, s0, d0));
        _mm256_storeu_pd(dst.as_mut_ptr().add(j + 4), _mm256_fmadd_pd(va, s1, d1));
        j += 8;
    }
    if j + 4 <= n {
        let d0 = _mm256_loadu_pd(dst.as_ptr().add(j));
        let s0 = _mm256_loadu_pd(src.as_ptr().add(j));
        _mm256_storeu_pd(dst.as_mut_ptr().add(j), _mm256_fmadd_pd(va, s0, d0));
        j += 4;
    }
    while j < n { dst[j] = alpha.mul_add(src[j], dst[j]); j += 1; }
}

/// Vectorized axpy: dst[j] += alpha * src[j]
#[inline(always)]
fn axpy_slice(alpha: f64, src: &[f64], dst: &mut [f64]) {
    let n = dst.len();
    #[cfg(target_arch = "x86_64")]
    if n >= 8 {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
            unsafe { axpy_slice_avx512(alpha, src, dst); }
            return;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { axpy_slice_avx2(alpha, src, dst); }
            return;
        }
    }
    for j in 0..n { dst[j] = alpha.mul_add(src[j], dst[j]); }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dot_slice_avx512(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let mut acc = _mm512_setzero_pd();
    let mut j = 0usize;
    while j + 8 <= n {
        acc = _mm512_fmadd_pd(_mm512_loadu_pd(a.as_ptr().add(j)), _mm512_loadu_pd(b.as_ptr().add(j)), acc);
        j += 8;
    }
    let mut tmp = [0.0f64; 8];
    _mm512_storeu_pd(tmp.as_mut_ptr(), acc);
    let mut s = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
    while j < n { s = a[j].mul_add(b[j], s); j += 1; }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_slice_avx2(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let mut acc = _mm256_setzero_pd();
    let mut j = 0usize;
    while j + 4 <= n {
        acc = _mm256_fmadd_pd(_mm256_loadu_pd(a.as_ptr().add(j)), _mm256_loadu_pd(b.as_ptr().add(j)), acc);
        j += 4;
    }
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), acc);
    let mut s = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    while j < n { s = a[j].mul_add(b[j], s); j += 1; }
    s
}

/// Vectorized dot product of two slices
#[inline(always)]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    #[cfg(target_arch = "x86_64")]
    if n >= 8 {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
            return unsafe { dot_slice_avx512(a, b) };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_slice_avx2(a, b) };
        }
    }
    let mut s = 0.0;
    for j in 0..n { s = a[j].mul_add(b[j], s); }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn syrk_at_a_acc_avx512(m: usize, k: usize, alpha: f64, vt: &[f64], v: &[f64], c: &mut [f64]) {
    const KC: usize = 64;
    let mut pb_buf = [0.0f64; KC * 16];
    let mut p0 = 0usize;
    while p0 < k {
        let pk = (k - p0).min(KC);
        let mut j = 0usize;
        while j + 16 <= m {
            for p in 0..pk {
                let src = v.as_ptr().add((p0 + p) * m + j);
                let dst = pb_buf.as_mut_ptr().add(p * 16);
                _mm512_storeu_pd(dst, _mm512_loadu_pd(src));
                _mm512_storeu_pd(dst.add(8), _mm512_loadu_pd(src.add(8)));
            }
            let mut i = (j / 4) * 4;
            while i + 4 <= m {
                let c0p = c.as_mut_ptr().add(i * m + j);
                let c1p = c.as_mut_ptr().add((i + 1) * m + j);
                let c2p = c.as_mut_ptr().add((i + 2) * m + j);
                let c3p = c.as_mut_ptr().add((i + 3) * m + j);
                let mut c00 = _mm512_loadu_pd(c0p); let mut c01 = _mm512_loadu_pd(c0p.add(8));
                let mut c10 = _mm512_loadu_pd(c1p); let mut c11 = _mm512_loadu_pd(c1p.add(8));
                let mut c20 = _mm512_loadu_pd(c2p); let mut c21 = _mm512_loadu_pd(c2p.add(8));
                let mut c30 = _mm512_loadu_pd(c3p); let mut c31 = _mm512_loadu_pd(c3p.add(8));
                let a0 = vt.as_ptr().add(i * k + p0);
                let a1 = vt.as_ptr().add((i + 1) * k + p0);
                let a2 = vt.as_ptr().add((i + 2) * k + p0);
                let a3 = vt.as_ptr().add((i + 3) * k + p0);
                let mut bp = pb_buf.as_ptr();
                for p in 0..pk {
                    let b0 = _mm512_loadu_pd(bp);
                    let b1 = _mm512_loadu_pd(bp.add(8));
                    let v0 = _mm512_set1_pd(alpha * *a0.add(p));
                    c00 = _mm512_fmadd_pd(v0, b0, c00); c01 = _mm512_fmadd_pd(v0, b1, c01);
                    let v1 = _mm512_set1_pd(alpha * *a1.add(p));
                    c10 = _mm512_fmadd_pd(v1, b0, c10); c11 = _mm512_fmadd_pd(v1, b1, c11);
                    let v2 = _mm512_set1_pd(alpha * *a2.add(p));
                    c20 = _mm512_fmadd_pd(v2, b0, c20); c21 = _mm512_fmadd_pd(v2, b1, c21);
                    let v3 = _mm512_set1_pd(alpha * *a3.add(p));
                    c30 = _mm512_fmadd_pd(v3, b0, c30); c31 = _mm512_fmadd_pd(v3, b1, c31);
                    bp = bp.add(16);
                }
                _mm512_storeu_pd(c0p, c00); _mm512_storeu_pd(c0p.add(8), c01);
                _mm512_storeu_pd(c1p, c10); _mm512_storeu_pd(c1p.add(8), c11);
                _mm512_storeu_pd(c2p, c20); _mm512_storeu_pd(c2p.add(8), c21);
                _mm512_storeu_pd(c3p, c30); _mm512_storeu_pd(c3p.add(8), c31);
                i += 4;
            }
            while i < m {
                let cp = c.as_mut_ptr().add(i * m + j);
                let mut c00 = _mm512_loadu_pd(cp); let mut c01 = _mm512_loadu_pd(cp.add(8));
                let ap = vt.as_ptr().add(i * k + p0);
                let mut bp = pb_buf.as_ptr();
                for p in 0..pk {
                    let v0 = _mm512_set1_pd(alpha * *ap.add(p));
                    c00 = _mm512_fmadd_pd(v0, _mm512_loadu_pd(bp), c00);
                    c01 = _mm512_fmadd_pd(v0, _mm512_loadu_pd(bp.add(8)), c01);
                    bp = bp.add(16);
                }
                _mm512_storeu_pd(cp, c00); _mm512_storeu_pd(cp.add(8), c01);
                i += 1;
            }
            j += 16;
        }
        while j < m {
            for i in j..m {
                let mut s = c[i * m + j];
                for p in 0..pk {
                    s = (alpha * vt[i * k + p0 + p]).mul_add(v[(p0 + p) * m + j], s);
                }
                c[i * m + j] = s;
            }
            j += 1;
        }
        p0 += pk;
    }
    for i in 0..m {
        for j in 0..i { c[j * m + i] = c[i * m + j]; }
    }
}

/// Symmetric lower-triangle rank-k update: C += alpha * V^T * V
/// where V is (k x m) row-major, C is (m x m) row-major (lower triangle updated & mirrored to upper).
#[inline]
fn syrk_at_a_acc(m: usize, k: usize, alpha: f64, v: &[f64], c: &mut [f64]) {
    if m == 0 || k == 0 { return; }
    let mut vt = vec![0.0; m * k];
    for p in 0..k {
        let vp = &v[p * m..(p + 1) * m];
        for i in 0..m { vt[i * k + p] = vp[i]; }
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
        unsafe { syrk_at_a_acc_avx512(m, k, alpha, &vt, v, c); }
        return;
    }
    gemm_acc(m, m, k, alpha, &vt, v, c);
}

/// C += alpha * A^T * B where A is (k x m), B is (k x n), C is (m x n)
#[inline]
fn gemm_at_b_acc(m: usize, n: usize, k: usize, alpha: f64, a: &[f64], b: &[f64], c: &mut [f64]) {
    if m == 0 || n == 0 || k == 0 { return; }
    let mut at = vec![0.0; m * k];
    for p in 0..k {
        let ap = &a[p * m..(p + 1) * m];
        for i in 0..m { at[i * k + p] = ap[i]; }
    }
    gemm_acc(m, n, k, alpha, &at, b, c);
}

/// Parallel symmetric C += alpha * A^T * B where A, B are (k x m) row-major and C = A^T * B is
/// symmetric (m x m). Strips rows of C across worker threads with zero full-matrix transpose.
fn gemm_at_b_sym_par(
    m: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    n_threads: usize,
) {
    if m == 0 || k == 0 { return; }
    let use_par = n_threads > 1 && m >= 32 && (m * m * k) >= 262_144;
    if !use_par {
        gemm_at_b_acc(m, m, k, alpha, a, b, c);
        return;
    }
    if let Some(pool) = get_pool(n_threads) {
        const STRIP: usize = 32;
        let n_strips = (m + STRIP - 1) / STRIP;
        let c_ptr = c.as_mut_ptr() as usize;
        pool.run_dynamic_tid(n_strips, n_threads, |_tid, si| {
            let r0 = si * STRIP;
            let r1 = (r0 + STRIP).min(m);
            let rm = r1 - r0;
            // Transpose only A[:, r0..r1] -> at_strip (rm x k), small L2-resident buffer
            let mut at_strip = vec![0.0; rm * k];
            for p in 0..k {
                let ap = &a[p * m + r0..p * m + r1];
                for i in 0..rm { at_strip[i * k + p] = ap[i]; }
            }
            let c_strip = unsafe { slice::from_raw_parts_mut((c_ptr as *mut f64).add(r0 * m), rm * m) };
            gemm_acc(rm, m, k, alpha, &at_strip, b, c_strip);
        });
        // Exact symmetrization of C
        for i in 0..m {
            for j in 0..i {
                let avg = 0.5 * (c[i * m + j] + c[j * m + i]);
                c[i * m + j] = avg;
                c[j * m + i] = avg;
            }
        }
    } else {
        gemm_at_b_acc(m, m, k, alpha, a, b, c);
    }
}

#[inline]
fn matvec_sub(m: usize, n: usize, a: &[f64], x: &[f64], y: &mut [f64]) {
    for i in 0..m {
        let row = &a[i * n..(i + 1) * n];
        let mut s = 0.0;
        for j in 0..n { s = row[j].mul_add(x[j], s); }
        y[i] -= s;
    }
}

#[inline]
fn matvec_t_sub(m: usize, n: usize, a: &[f64], x: &[f64], y: &mut [f64]) {
    // y (len n) -= A^T (n x m) * x (len m)
    for i in 0..m {
        let xi = x[i];
        if xi == 0.0 { continue; }
        let row = &a[i * n..(i + 1) * n];
        for j in 0..n { y[j] -= row[j] * xi; }
    }
}

fn transpose_sq(m: usize, a: &[f64], out: &mut [f64]) {
    for i in 0..m {
        for j in 0..m { out[j * m + i] = a[i * m + j]; }
    }
}

/// Dense symmetric quasi-definite (SQD) 2-block Cholesky factorization with automatic
/// partial-pivoted LU fallback. Handles both exact SQD (n_neg negative, n_pos positive)
/// and general indefinite blocks on early nonconvex iterations.
#[derive(Clone)]
enum DenseFactor {
    Sqd {
        n_neg: usize,
        n_pos: usize,
        l0: Vec<f64>, // n_neg x n_neg lower triangular (-S00 = L0 L0^T)
        u: Vec<f64>,  // n_neg x n_pos (L0 U = S01)
        l1: Vec<f64>, // n_pos x n_pos lower triangular (S11 + U^T U = L1 L1^T)
    },
    Lu {
        m: usize,
        lu: Vec<f64>,
        piv: Vec<usize>,
    },
}

impl DenseFactor {
    fn factor(m: usize, n_neg: usize, a: &[f64]) -> Option<(Self, bool)> {
        if m == 0 {
            return Some((DenseFactor::Sqd { n_neg: 0, n_pos: 0, l0: Vec::new(), u: Vec::new(), l1: Vec::new() }, true));
        }
        if n_neg == 0 {
            if let Some(spd) = Self::try_chol_spd(m, a) {
                return Some((spd, true));
            }
            return Self::factor_lu(m, a).map(|f| (f, false));
        }
        let n_pos = m - n_neg;
        if let Some(sqd) = Self::try_sqd(m, n_neg, n_pos, a) {
            return Some((sqd, true));
        }
        Self::factor_lu(m, a).map(|f| (f, false))
    }

    fn factor_par(m: usize, n_neg: usize, a: &[f64], n_threads: usize) -> Option<(Self, bool)> {
        if m == 0 {
            return Some((DenseFactor::Sqd { n_neg: 0, n_pos: 0, l0: Vec::new(), u: Vec::new(), l1: Vec::new() }, true));
        }
        if n_neg == 0 {
            if let Some(spd) = Self::try_chol_spd_par(m, a, n_threads) {
                return Some((spd, true));
            }
            return Self::factor_lu(m, a).map(|f| (f, false));
        }
        let n_pos = m - n_neg;
        if let Some(sqd) = Self::try_sqd(m, n_neg, n_pos, a) {
            return Some((sqd, true));
        }
        Self::factor_lu(m, a).map(|f| (f, false))
    }

    /// Blocked L1-tiled SPD Cholesky (A = L1 L1^T) with runtime SIMD trailing SYRK update.
    fn try_chol_spd(m: usize, a: &[f64]) -> Option<Self> {
        Self::try_chol_spd_par(m, a, 1)
    }

    fn try_chol_spd_par(m: usize, a: &[f64], n_threads: usize) -> Option<Self> {
        const BK: usize = 32;
        let mut l1 = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..=i {
                l1[i * m + j] = 0.5 * (a[i * m + j] + a[j * m + i]);
            }
        }
        let mut panel_t = Vec::new();
        let mut upd = Vec::new();
        let mut b0 = 0usize;
        while b0 < m {
            let bs = (m - b0).min(BK);
            let b1 = b0 + bs;
            // 1. Unblocked Cholesky on diagonal block b0..b1
            for i in b0..b1 {
                for j in b0..=i {
                    let mut sum = l1[i * m + j];
                    for k in b0..j {
                        sum -= l1[i * m + k] * l1[j * m + k];
                    }
                    if i == j {
                        if !(sum > 1e-30 && sum.is_finite()) { return None; }
                        l1[i * m + i] = sum.sqrt();
                    } else {
                        l1[i * m + j] = sum / l1[j * m + j];
                    }
                }
            }
            let rem = m - b1;
            if rem > 0 {
                // 2. Solve L[b1..m, b0..b1] * L_diag^T = A[b1..m, b0..b1]
                for i in b1..m {
                    for c in 0..bs {
                        let col = b0 + c;
                        let mut sum = l1[i * m + col];
                        for k in 0..c {
                            sum -= l1[i * m + b0 + k] * l1[col * m + b0 + k];
                        }
                        l1[i * m + col] = sum / l1[col * m + col];
                    }
                }
                // 3. Trailing lower-triangle update: L[b1..m, b1..m] -= L_panel * L_panel^T
                if rem >= 128 && n_threads > 1 {
                    if let Some(pool) = get_pool(n_threads) {
                        let l1_ptr = l1.as_mut_ptr() as usize;
                        // Pack panel (rem x bs) contiguous for cache-friendly parallel row updates
                        let mut panel = vec![0.0; rem * bs];
                        for r in 0..rem {
                            panel[r * bs..(r + 1) * bs].copy_from_slice(&l1[(b1 + r) * m + b0..(b1 + r) * m + b1]);
                        }
                        let panel_ref = &panel;
                        pool.run_dynamic_tid(rem, n_threads, |_tid, r| {
                            let ri = &panel_ref[r * bs..(r + 1) * bs];
                            let dst = unsafe { slice::from_raw_parts_mut((l1_ptr as *mut f64).add((b1 + r) * m + b1), r + 1) };
                            for c in 0..=r {
                                let rj = &panel_ref[c * bs..(c + 1) * bs];
                                dst[c] -= dot_slice(ri, rj);
                            }
                        });
                        b0 = b1;
                        continue;
                    }
                }
                if rem >= 32 {
                    panel_t.resize(bs * rem, 0.0);
                    for r in 0..rem {
                        let row = &l1[(b1 + r) * m + b0..(b1 + r) * m + b1];
                        for c in 0..bs { panel_t[c * rem + r] = row[c]; }
                    }
                    upd.clear();
                    upd.resize(rem * rem, 0.0);
                    syrk_at_a_acc(rem, bs, 1.0, &panel_t, &mut upd);
                    for r in 0..rem {
                        let dst = &mut l1[(b1 + r) * m + b1..(b1 + r) * m + b1 + r + 1];
                        let src = &upd[r * rem..r * rem + r + 1];
                        axpy_slice(-1.0, src, dst);
                    }
                } else {
                    for r in 0..rem {
                        for c in 0..=r {
                            let ri = &l1[(b1 + r) * m + b0..(b1 + r) * m + b1];
                            let rj = &l1[(b1 + c) * m + b0..(b1 + c) * m + b1];
                            l1[(b1 + r) * m + b1 + c] -= dot_slice(ri, rj);
                        }
                    }
                }
            }
            b0 = b1;
        }
        Some(DenseFactor::Sqd { n_neg: 0, n_pos: m, l0: Vec::new(), u: Vec::new(), l1 })
    }

    /// If pure SPD Cholesky (n_neg == 0), solve L1 V = B in-place (HALF the cost of solve_mat!)
    /// and return true; otherwise return false.
    #[inline]
    fn try_solve_lower_mat(&self, nrhs: usize, b: &mut [f64]) -> bool {
        if let DenseFactor::Sqd { n_neg: 0, n_pos, l1, .. } = self {
            if *n_pos > 0 {
                trsm_lower(*n_pos, nrhs, l1, b);
            }
            true
        } else {
            false
        }
    }

    fn try_sqd(m: usize, n_neg: usize, n_pos: usize, a: &[f64]) -> Option<Self> {
        let mut l0 = vec![0.0; n_neg * n_neg];
        for i in 0..n_neg {
            for j in 0..=i {
                let ri = &l0[i * n_neg..i * n_neg + j];
                let rj = &l0[j * n_neg..j * n_neg + j];
                let sum = -0.5 * (a[i * m + j] + a[j * m + i]) - dot_slice(ri, rj);
                if i == j {
                    if !(sum > 1e-30 && sum.is_finite()) { return None; }
                    l0[i * n_neg + i] = sum.sqrt();
                } else {
                    l0[i * n_neg + j] = sum / l0[j * n_neg + j];
                }
            }
        }

        let mut u = vec![0.0; n_neg * n_pos];
        for i in 0..n_neg {
            let ui = &mut u[i * n_pos..(i + 1) * n_pos];
            for c in 0..n_pos {
                ui[c] = 0.5 * (a[i * m + (n_neg + c)] + a[(n_neg + c) * m + i]);
            }
            for k in 0..i {
                let lik = l0[i * n_neg + k];
                if lik == 0.0 { continue; }
                let (src, dst) = u.split_at_mut(i * n_pos);
                axpy_slice(-lik, &src[k * n_pos..(k + 1) * n_pos], &mut dst[0..n_pos]);
            }
            let inv_lii = l0[i * n_neg + i].recip();
            let ui = &mut u[i * n_pos..(i + 1) * n_pos];
            for c in 0..n_pos { ui[c] *= inv_lii; }
        }

        let mut s11 = vec![0.0; n_pos * n_pos];
        for i in 0..n_pos {
            for j in 0..=i {
                let v = 0.5 * (a[(n_neg + i) * m + (n_neg + j)] + a[(n_neg + j) * m + (n_neg + i)]);
                s11[i * n_pos + j] = v;
                s11[j * n_pos + i] = v;
            }
        }
        if n_neg > 0 && n_pos > 0 {
            gemm_at_b_acc(n_pos, n_pos, n_neg, 1.0, &u, &u, &mut s11);
        }

        let mut l1 = vec![0.0; n_pos * n_pos];
        for i in 0..n_pos {
            for j in 0..=i {
                let ri = &l1[i * n_pos..i * n_pos + j];
                let rj = &l1[j * n_pos..j * n_pos + j];
                let sum = s11[i * n_pos + j] - dot_slice(ri, rj);
                if i == j {
                    if !(sum > 1e-30 && sum.is_finite()) { return None; }
                    l1[i * n_pos + i] = sum.sqrt();
                } else {
                    l1[i * n_pos + j] = sum / l1[j * n_pos + j];
                }
            }
        }
        Some(DenseFactor::Sqd { n_neg, n_pos, l0, u, l1 })
    }

    fn factor_lu(m: usize, a: &[f64]) -> Option<Self> {
        let mut lu = a.to_vec();
        let mut piv: Vec<usize> = (0..m).collect();
        for k in 0..m {
            let mut best = lu[k * m + k].abs();
            let mut p = k;
            for i in (k + 1)..m {
                let v = lu[i * m + k].abs();
                if v > best { best = v; p = i; }
            }
            if !(best > 0.0 && best.is_finite()) { return None; }
            if p != k {
                piv.swap(p, k);
                for j in 0..m { lu.swap(k * m + j, p * m + j); }
            }
            let inv_diag = lu[k * m + k].recip();
            if !inv_diag.is_finite() { return None; }
            let rem = m - (k + 1);
            if rem == 0 { continue; }
            for i in (k + 1)..m {
                let lik = lu[i * m + k] * inv_diag;
                lu[i * m + k] = lik;
                if lik == 0.0 { continue; }
                let (src, dst) = lu.split_at_mut(i * m);
                axpy_slice(-lik, &src[k * m + k + 1..(k + 1) * m], &mut dst[k + 1..m]);
            }
        }
        Some(DenseFactor::Lu { m, lu, piv })
    }

    /// Solve A x = b in-place (single RHS vector b of length m)
    fn solve_vec(&self, b: &mut [f64]) {
        match self {
            DenseFactor::Sqd { n_neg, n_pos, l0, u, l1 } => {
                let n0 = *n_neg;
                let n1 = *n_pos;
                // 1. Solve L0 w0 = b0 (in-place in b[0..n0])
                for i in 0..n0 {
                    let mut s = b[i];
                    let row = &l0[i * n0..i * n0 + i];
                    for k in 0..i { s -= row[k] * b[k]; }
                    b[i] = s / l0[i * n0 + i];
                }
                // 2. b1 += U^T w0
                for k in 0..n0 {
                    let wk = b[k];
                    let uk = &u[k * n1..(k + 1) * n1];
                    for c in 0..n1 { b[n0 + c] += uk[c] * wk; }
                }
                // 3. Solve L1 L1^T x1 = b1
                for i in 0..n1 {
                    let mut s = b[n0 + i];
                    let row = &l1[i * n1..i * n1 + i];
                    for k in 0..i { s -= row[k] * b[n0 + k]; }
                    b[n0 + i] = s / l1[i * n1 + i];
                }
                for i in (0..n1).rev() {
                    let mut s = b[n0 + i];
                    for k in (i + 1)..n1 { s -= l1[k * n1 + i] * b[n0 + k]; }
                    b[n0 + i] = s / l1[i * n1 + i];
                }
                // 4. Solve L0^T x0 = U x1 - w0
                for i in 0..n0 {
                    let mut ux = -b[i];
                    let ui = &u[i * n1..(i + 1) * n1];
                    for c in 0..n1 { ux += ui[c] * b[n0 + c]; }
                    b[i] = ux;
                }
                for i in (0..n0).rev() {
                    let mut s = b[i];
                    for k in (i + 1)..n0 { s -= l0[k * n0 + i] * b[k]; }
                    b[i] = s / l0[i * n0 + i];
                }
            }
            DenseFactor::Lu { m, lu, piv } => {
                let m = *m;
                let mut x = vec![0.0; m];
                for i in 0..m { x[i] = b[piv[i]]; }
                for i in 0..m {
                    let mut s = x[i];
                    for k in 0..i { s -= lu[i * m + k] * x[k]; }
                    x[i] = s;
                }
                for i in (0..m).rev() {
                    let mut s = x[i];
                    for k in (i + 1)..m { s -= lu[i * m + k] * x[k]; }
                    x[i] = s / lu[i * m + i];
                }
                b.copy_from_slice(&x);
            }
        }
    }

    /// Solve A X = B in-place where B is (m x nrhs) row-major
    fn solve_mat(&self, nrhs: usize, b: &mut [f64]) {
        match self {
            DenseFactor::Sqd { n_neg, n_pos, l0, u, l1 } => {
                let n0 = *n_neg;
                let n1 = *n_pos;
                // 1. L0 W0 = B0 (blocked L1-tiled TRSM)
                if n0 > 0 {
                    trsm_lower(n0, nrhs, l0, &mut b[0..n0 * nrhs]);
                }
                // 2. B1 += U^T W0
                if n0 > 0 && n1 > 0 {
                    let (b0, b1) = b.split_at_mut(n0 * nrhs);
                    gemm_at_b_acc(n1, nrhs, n0, 1.0, u, b0, b1);
                }
                // 3. L1 L1^T X1 = B1
                if n1 > 0 {
                    trsm_lower(n1, nrhs, l1, &mut b[n0 * nrhs..(n0 + n1) * nrhs]);
                    trsm_lower_t(n1, nrhs, l1, &mut b[n0 * nrhs..(n0 + n1) * nrhs]);
                }
                // 4. B0 = U X1 - W0, then L0^T X0 = B0
                for v in &mut b[0..n0 * nrhs] { *v = -*v; }
                if n0 > 0 && n1 > 0 {
                    let (b0, b1) = b.split_at_mut(n0 * nrhs);
                    gemm_acc(n0, nrhs, n1, 1.0, u, b1, b0);
                }
                if n0 > 0 {
                    trsm_lower_t(n0, nrhs, l0, &mut b[0..n0 * nrhs]);
                }
            }
            DenseFactor::Lu { m, lu, piv } => {
                let m = *m;
                let mut x = vec![0.0; m * nrhs];
                for i in 0..m {
                    let pi = piv[i];
                    x[i * nrhs..(i + 1) * nrhs].copy_from_slice(&b[pi * nrhs..(pi + 1) * nrhs]);
                }
                for i in 0..m {
                    for k in 0..i {
                        let lik = lu[i * m + k];
                        if lik == 0.0 { continue; }
                        let (src, dst) = x.split_at_mut(i * nrhs);
                        axpy_slice(-lik, &src[k * nrhs..(k + 1) * nrhs], &mut dst[0..nrhs]);
                    }
                }
                for i in (0..m).rev() {
                    for k in (i + 1)..m {
                        let uik = lu[i * m + k];
                        if uik == 0.0 { continue; }
                        let (dst, src) = x.split_at_mut(k * nrhs);
                        axpy_slice(-uik, &src[0..nrhs], &mut dst[i * nrhs..(i + 1) * nrhs]);
                    }
                    let inv_d = lu[i * m + i].recip();
                    let ri = &mut x[i * nrhs..(i + 1) * nrhs];
                    for j in 0..nrhs { ri[j] *= inv_d; }
                }
                b.copy_from_slice(&x);
            }
        }
    }
}

struct CrOddBlock {
    fac: DenseFactor,
    l_left: Vec<f64>,   // L_o (m x m), row o col 2i
    l_right: Vec<f64>,  // L_{o+1} (m x m), row 2i+2 col o (empty if o+1 == K)
}

struct CrLevel {
    k_blocks: usize,
    odds: Vec<CrOddBlock>,
}

mod packed;

enum TemporalFactors {
    Empty,
    Packed(Box<packed::PackedThomas>),
    Thomas {
        m: usize,
        blocks: usize,
        facs: Vec<DenseFactor>,
        l_off: Vec<Vec<f64>>, // L_t for t = 1..blocks (row t col t-1)
    },
    CyclicReduction {
        m: usize,
        levels: Vec<CrLevel>,
        top_k: usize,
        top_fac0: DenseFactor,
        top_fac1: Option<DenseFactor>,
        top_l1: Vec<f64>,
    },
}

impl TemporalFactors {
    /// Reuse the two Thomas workspaces on wide interfaces. Keep the existing
    /// batched solves for energy borders and pivoted LU for indefinite steps.
    fn refactor_spd(
        &mut self, m: usize, diag: &[Vec<f64>], sub: &[Vec<f64>],
        threads: usize, require_spd: bool, windows: usize,
    ) -> Option<bool> {
        if m >= 128 && windows == 0 && diag.len() >= 4 {
            if !matches!(self, Self::Packed(_)) { *self = Self::Packed(Box::default()); }
            let Self::Packed(f) = self else { unreachable!() };
            if f.factor(m, diag, sub, threads) { return Some(true); }
            // Recovery will retry with more regularization. It never uses
            // an indefinite direction, so a pivoted factor would be wasted.
            if require_spd { return Some(false); }
            *self = Self::Empty;
        }
        let (f, sqd) = Self::factor(m, 0, diag, sub, threads)?;
        *self = f;
        Some(sqd)
    }

    /// Factor symmetric block-tridiagonal matrix S with diagonal blocks `diag[0..M]`
    /// and sub-diagonal blocks `sub[0..M-1]` where `sub[k]` is row (k+1), col k.
    fn factor(
        m: usize,
        n_neg: usize,
        diag: &[Vec<f64>],
        sub: &[Vec<f64>],
        n_threads: usize,
    ) -> Option<(Self, bool)> {
        let nb = diag.len();
        if nb == 0 || m == 0 {
            return Some((TemporalFactors::Empty, true));
        }
        let use_cr = n_threads > 1 && m >= 48 && nb >= 6 && get_pool(n_threads).is_some();
        if !use_cr {
            return Self::factor_thomas(m, n_neg, diag, sub);
        }
        Self::factor_cr(m, n_neg, diag, sub, n_threads)
    }

    fn factor_thomas(
        m: usize,
        n_neg: usize,
        diag: &[Vec<f64>],
        sub: &[Vec<f64>],
    ) -> Option<(Self, bool)> {
        let nb = diag.len();
        let mut facs = Vec::with_capacity(nb);
        let mut l_off = Vec::with_capacity(nb.saturating_sub(1));
        let mut cur_d = diag[0].clone();
        let mut all_sqd = true;
        let mut work = vec![0.0; m * m];

        for t in 0..nb {
            let (fac, sqd) = DenseFactor::factor(m, n_neg, &cur_d)?;
            all_sqd &= sqd;
            if t + 1 < nb {
                let l_next = &sub[t]; // row t+1, col t
                transpose_sq(m, l_next, &mut work); // L_{t+1}^T
                cur_d.copy_from_slice(&diag[t + 1]);
                if fac.try_solve_lower_mat(m, &mut work) {
                    // SPD Cholesky half-solve: L_1 V = L_{t+1}^T => D_{t+1} -= V^T V (2x fewer FLOPs!)
                    syrk_at_a_acc(m, m, -1.0, &work, &mut cur_d);
                } else {
                    fac.solve_mat(m, &mut work);
                    gemm_acc(m, m, m, -1.0, l_next, &work, &mut cur_d);
                }
                l_off.push(l_next.clone());
            }
            facs.push(fac);
        }
        Some((TemporalFactors::Thomas { m, blocks: nb, facs, l_off }, all_sqd))
    }

    fn factor_cr(
        m: usize,
        n_neg: usize,
        diag: &[Vec<f64>],
        sub: &[Vec<f64>],
        n_threads: usize,
    ) -> Option<(Self, bool)> {
        let pool = get_pool(n_threads).unwrap();
        let mut cur_d: Vec<Vec<f64>> = diag.to_vec();
        let mut cur_l: Vec<Vec<f64>> = sub.to_vec(); // len = K - 1, cur_l[k] is row k+1, col k
        let mut levels = Vec::new();
        let mut all_sqd = true;

        while cur_d.len() > 2 {
            let k_blocks = cur_d.len();
            let n_odd = k_blocks / 2;
            let n_even = (k_blocks + 1) / 2;

            // Parallel elimination of all odd blocks o = 2*i + 1
            let failed = AtomicBool::new(false);
            let sqd_ok = AtomicBool::new(true);
            let mut odd_results: Vec<Option<(CrOddBlock, Vec<f64>, Vec<f64>, Vec<f64>)>> =
                (0..n_odd).map(|_| None).collect();
            let res_ptr = odd_results.as_mut_ptr() as usize;
            let cur_d_ref = &cur_d;
            let cur_l_ref = &cur_l;

            pool.run_chunks(n_odd, n_threads, |i| {
                if failed.load(Ordering::Relaxed) { return; }
                let o = 2 * i + 1;
                let Some((fac, sqd)) = DenseFactor::factor(m, n_neg, &cur_d_ref[o]) else {
                    failed.store(true, Ordering::Release);
                    return;
                };
                if !sqd { sqd_ok.store(false, Ordering::Relaxed); }

                let l_left = cur_l_ref[o - 1].clone(); // row o, col 2i
                let mut v_left = l_left.clone();
                let mut dl_left = vec![0.0; m * m];
                let (l_right, dr_right, l_next) = if fac.try_solve_lower_mat(m, &mut v_left) {
                    // SPD Cholesky half-solve: V_left = L1^{-1} L_o => L_o^T D_o^{-1} L_o = V_left^T V_left!
                    syrk_at_a_acc(m, m, 1.0, &v_left, &mut dl_left);
                    if o + 1 < k_blocks {
                        let lr = cur_l_ref[o].clone(); // row o+1, col o
                        let mut v_right = vec![0.0; m * m];
                        transpose_sq(m, &lr, &mut v_right); // L_{o+1}^T
                        fac.try_solve_lower_mat(m, &mut v_right); // V_right = L1^{-1} L_{o+1}^T
                        let mut dr = vec![0.0; m * m];
                        syrk_at_a_acc(m, m, 1.0, &v_right, &mut dr); // V_right^T V_right
                        let mut ln = vec![0.0; m * m];
                        gemm_at_b_acc(m, m, m, -1.0, &v_right, &v_left, &mut ln); // -V_right^T V_left
                        (lr, dr, ln)
                    } else {
                        (Vec::new(), Vec::new(), Vec::new())
                    }
                } else {
                    fac.solve_mat(m, &mut v_left); // D_o^{-1} L_o
                    gemm_at_b_acc(m, m, m, 1.0, &l_left, &v_left, &mut dl_left);
                    if o + 1 < k_blocks {
                        let lr = cur_l_ref[o].clone();
                        let mut yr = vec![0.0; m * m];
                        transpose_sq(m, &lr, &mut yr);
                        fac.solve_mat(m, &mut yr);
                        let mut dr = vec![0.0; m * m];
                        gemm_acc(m, m, m, 1.0, &lr, &yr, &mut dr);
                        let mut ln = vec![0.0; m * m];
                        gemm_acc(m, m, m, -1.0, &lr, &v_left, &mut ln);
                        (lr, dr, ln)
                    } else {
                        (Vec::new(), Vec::new(), Vec::new())
                    }
                };

                let ob = CrOddBlock { fac, l_left, l_right };
                unsafe {
                    *(res_ptr as *mut Option<(CrOddBlock, Vec<f64>, Vec<f64>, Vec<f64>)>).add(i) =
                        Some((ob, dl_left, dr_right, l_next));
                }
            });

            if failed.load(Ordering::Acquire) { return None; }
            all_sqd &= sqd_ok.load(Ordering::Relaxed);

            let mut next_d = Vec::with_capacity(n_even);
            for i in 0..n_even { next_d.push(cur_d[2 * i].clone()); }
            let mut next_l = Vec::with_capacity(n_even.saturating_sub(1));
            let mut odds = Vec::with_capacity(n_odd);

            for (i, slot) in odd_results.into_iter().enumerate() {
                let (ob, dl_left, dr_right, l_next) = slot.unwrap();
                axpy_slice(-1.0, &dl_left, &mut next_d[i]);
                if i + 1 < n_even {
                    axpy_slice(-1.0, &dr_right, &mut next_d[i + 1]);
                    next_l.push(l_next);
                }
                odds.push(ob);
            }
            levels.push(CrLevel { k_blocks, odds });
            cur_d = next_d;
            cur_l = next_l;
        }

        let top_k = cur_d.len();
        let (top_fac0, sqd0) = DenseFactor::factor(m, n_neg, &cur_d[0])?;
        all_sqd &= sqd0;
        let (top_fac1, top_l1) = if top_k == 2 {
            let l1 = cur_l[0].clone();
            let mut work = vec![0.0; m * m];
            transpose_sq(m, &l1, &mut work);
            let mut d1 = cur_d[1].clone();
            if top_fac0.try_solve_lower_mat(m, &mut work) {
                syrk_at_a_acc(m, m, -1.0, &work, &mut d1);
            } else {
                top_fac0.solve_mat(m, &mut work);
                gemm_acc(m, m, m, -1.0, &l1, &work, &mut d1);
            }
            let (f1, sqd1) = DenseFactor::factor(m, n_neg, &d1)?;
            all_sqd &= sqd1;
            (Some(f1), l1)
        } else {
            (None, Vec::new())
        };

        Some((
            TemporalFactors::CyclicReduction { m, levels, top_k, top_fac0, top_fac1, top_l1 },
            all_sqd,
        ))
    }

    /// Solve S z = rhs in-place (`rhs` has length `M * m`, split as M blocks of len m).
    fn solve(&self, rhs: &mut [f64], n_threads: usize) {
        match self {
            TemporalFactors::Empty => {}
            TemporalFactors::Packed(f) => f.solve(1, rhs),
            TemporalFactors::Thomas { m, blocks, facs, l_off } => {
                let m = *m;
                let nb = *blocks;
                // Forward elimination: rhs[t] = D_t^{-1} (r_t - L_t rhs[t-1])
                for t in 0..nb {
                    let wt = &mut rhs[t * m..(t + 1) * m];
                    facs[t].solve_vec(wt);
                    if t + 1 < nb {
                        let (left, right) = rhs.split_at_mut((t + 1) * m);
                        let w_prev = &left[t * m..(t + 1) * m];
                        matvec_sub(m, m, &l_off[t], w_prev, &mut right[0..m]);
                    }
                }
                // Backward substitution: z_t = w_t - D_t^{-1} (L_{t+1}^T z_{t+1})
                let mut tmp = vec![0.0; m];
                for t in (0..nb.saturating_sub(1)).rev() {
                    tmp.fill(0.0);
                    let (left, right) = rhs.split_at_mut((t + 1) * m);
                    let z_next = &right[0..m];
                    matvec_t_sub(m, m, &l_off[t], z_next, &mut tmp); // tmp = -L_{t+1}^T z_{t+1}
                    facs[t].solve_vec(&mut tmp);
                    let zt = &mut left[t * m..(t + 1) * m];
                    for j in 0..m { zt[j] += tmp[j]; }
                }
            }
            TemporalFactors::CyclicReduction { m, levels, top_k, top_fac0, top_fac1, top_l1 } => {
                let m = *m;
                let n_lev = levels.len();
                let mut r_stack: Vec<Vec<f64>> = Vec::with_capacity(n_lev + 1);
                r_stack.push(rhs.to_vec());

                // Forward reduction
                for lev in levels {
                    let cur = r_stack.last().unwrap();
                    let k_blocks = lev.k_blocks;
                    let n_odd = lev.odds.len();
                    let n_even = (k_blocks + 1) / 2;
                    let mut w_odds = vec![0.0; n_odd * m];

                    if let Some(pool) = if n_odd >= 2 && n_threads > 1 { get_pool(n_threads) } else { None } {
                        let w_ptr = w_odds.as_mut_ptr() as usize;
                        let odds_ref = &lev.odds;
                        pool.run_chunks(n_odd, n_threads, |i| {
                            let o = 2 * i + 1;
                            let w_sl = unsafe { slice::from_raw_parts_mut((w_ptr as *mut f64).add(i * m), m) };
                            w_sl.copy_from_slice(&cur[o * m..(o + 1) * m]);
                            odds_ref[i].fac.solve_vec(w_sl);
                        });
                    } else {
                        for i in 0..n_odd {
                            let o = 2 * i + 1;
                            let w_sl = &mut w_odds[i * m..(i + 1) * m];
                            w_sl.copy_from_slice(&cur[o * m..(o + 1) * m]);
                            lev.odds[i].fac.solve_vec(w_sl);
                        }
                    }

                    let mut next_r = vec![0.0; n_even * m];
                    for i in 0..n_even {
                        next_r[i * m..(i + 1) * m].copy_from_slice(&cur[(2 * i) * m..(2 * i + 1) * m]);
                    }
                    for i in 0..n_odd {
                        let wi = &w_odds[i * m..(i + 1) * m];
                        matvec_t_sub(m, m, &lev.odds[i].l_left, wi, &mut next_r[i * m..(i + 1) * m]);
                        if i + 1 < n_even {
                            matvec_sub(m, m, &lev.odds[i].l_right, wi, &mut next_r[(i + 1) * m..(i + 2) * m]);
                        }
                    }
                    r_stack.push(next_r);
                }

                // Top solve (1 or 2 blocks)
                let mut z_cur = r_stack.pop().unwrap();
                top_fac0.solve_vec(&mut z_cur[0..m]);
                if *top_k == 2 {
                    let (z0, z1) = z_cur.split_at_mut(m);
                    matvec_sub(m, m, top_l1, z0, z1);
                    top_fac1.as_ref().unwrap().solve_vec(z1);
                    let mut tmp = vec![0.0; m];
                    matvec_t_sub(m, m, top_l1, z1, &mut tmp);
                    top_fac0.solve_vec(&mut tmp);
                    for j in 0..m { z0[j] += tmp[j]; }
                }

                // Backward substitution: z_o = D_o^{-1} (r_o - L_o z_{2i} - L_{o+1}^T z_{2i+2})
                for lev_idx in (0..n_lev).rev() {
                    let lev = &levels[lev_idx];
                    let cur_r = &r_stack[lev_idx];
                    let k_blocks = lev.k_blocks;
                    let n_odd = lev.odds.len();
                    let n_even = (k_blocks + 1) / 2;
                    let mut z_full = vec![0.0; k_blocks * m];
                    for i in 0..n_even {
                        z_full[(2 * i) * m..(2 * i + 1) * m].copy_from_slice(&z_cur[i * m..(i + 1) * m]);
                    }
                    if let Some(pool) = if n_odd >= 2 && n_threads > 1 { get_pool(n_threads) } else { None } {
                        let zf_ptr = z_full.as_mut_ptr() as usize;
                        let zc_ref = &z_cur;
                        let odds_ref = &lev.odds;
                        pool.run_chunks(n_odd, n_threads, |i| {
                            let o = 2 * i + 1;
                            let zo = unsafe { slice::from_raw_parts_mut((zf_ptr as *mut f64).add(o * m), m) };
                            zo.copy_from_slice(&cur_r[o * m..(o + 1) * m]);
                            matvec_sub(m, m, &odds_ref[i].l_left, &zc_ref[i * m..(i + 1) * m], zo);
                            if o + 1 < k_blocks {
                                matvec_t_sub(m, m, &odds_ref[i].l_right, &zc_ref[(i + 1) * m..(i + 2) * m], zo);
                            }
                            odds_ref[i].fac.solve_vec(zo);
                        });
                    } else {
                        for i in 0..n_odd {
                            let o = 2 * i + 1;
                            let zo = &mut z_full[o * m..(o + 1) * m];
                            zo.copy_from_slice(&cur_r[o * m..(o + 1) * m]);
                            matvec_sub(m, m, &lev.odds[i].l_left, &z_cur[i * m..(i + 1) * m], zo);
                            if o + 1 < k_blocks {
                                matvec_t_sub(m, m, &lev.odds[i].l_right, &z_cur[(i + 1) * m..(i + 2) * m], zo);
                            }
                            lev.odds[i].fac.solve_vec(zo);
                        }
                    }
                    z_cur = z_full;
                }
                rhs.copy_from_slice(&z_cur);
            }
        }
    }

    /// Solve S Z = RHS in-place for `nrhs` columns (`rhs` has length `M * m * nrhs`,
    /// where block `t` is stored as `(m x nrhs)` row-major at `t * m * nrhs..(t+1) * m * nrhs`).
    fn solve_mat(&self, nrhs: usize, rhs: &mut [f64], n_threads: usize) {
        if nrhs == 0 { return; }
        if nrhs == 1 {
            self.solve(rhs, n_threads);
            return;
        }
        match self {
            TemporalFactors::Empty => {}
            TemporalFactors::Packed(f) => f.solve(nrhs, rhs),
            TemporalFactors::Thomas { m, blocks, facs, l_off } => {
                let m = *m;
                let nb = *blocks;
                let blk = m * nrhs;
                if nrhs >= 16 && n_threads > 1 {
                    if let Some(pool) = get_pool(n_threads) {
                        let chunks = n_threads.min((nrhs + 7) / 8).max(1);
                        let rhs_ptr = rhs.as_mut_ptr() as usize;
                        pool.run_chunks(chunks, n_threads, |ci| {
                            let c0 = ci * nrhs / chunks;
                            let c1 = (ci + 1) * nrhs / chunks;
                            let cw = c1 - c0;
                            if cw == 0 { return; }
                            let mut buf = vec![0.0; nb * m * cw];
                            let cblk = m * cw;
                            for t in 0..nb {
                                for r in 0..m {
                                    let src = unsafe { slice::from_raw_parts((rhs_ptr as *const f64).add(t * blk + r * nrhs + c0), cw) };
                                    buf[t * cblk + r * cw..t * cblk + (r + 1) * cw].copy_from_slice(src);
                                }
                            }
                            for t in 0..nb {
                                facs[t].solve_mat(cw, &mut buf[t * cblk..(t + 1) * cblk]);
                                if t + 1 < nb {
                                    let (left, right) = buf.split_at_mut((t + 1) * cblk);
                                    gemm_acc(m, cw, m, -1.0, &l_off[t], &left[t * cblk..(t + 1) * cblk], &mut right[0..cblk]);
                                }
                            }
                            let mut tmp = vec![0.0; cblk];
                            for t in (0..nb.saturating_sub(1)).rev() {
                                tmp.fill(0.0);
                                let (left, right) = buf.split_at_mut((t + 1) * cblk);
                                gemm_at_b_acc(m, cw, m, -1.0, &l_off[t], &right[0..cblk], &mut tmp);
                                facs[t].solve_mat(cw, &mut tmp);
                                axpy_slice(1.0, &tmp, &mut left[t * cblk..(t + 1) * cblk]);
                            }
                            for t in 0..nb {
                                for r in 0..m {
                                    let dst = unsafe { slice::from_raw_parts_mut((rhs_ptr as *mut f64).add(t * blk + r * nrhs + c0), cw) };
                                    dst.copy_from_slice(&buf[t * cblk + r * cw..t * cblk + (r + 1) * cw]);
                                }
                            }
                        });
                        return;
                    }
                }
                for t in 0..nb {
                    facs[t].solve_mat(nrhs, &mut rhs[t * blk..(t + 1) * blk]);
                    if t + 1 < nb {
                        let (left, right) = rhs.split_at_mut((t + 1) * blk);
                        gemm_acc(m, nrhs, m, -1.0, &l_off[t], &left[t * blk..(t + 1) * blk], &mut right[0..blk]);
                    }
                }
                let mut tmp = vec![0.0; blk];
                for t in (0..nb.saturating_sub(1)).rev() {
                    tmp.fill(0.0);
                    let (left, right) = rhs.split_at_mut((t + 1) * blk);
                    gemm_at_b_acc(m, nrhs, m, -1.0, &l_off[t], &right[0..blk], &mut tmp);
                    facs[t].solve_mat(nrhs, &mut tmp);
                    axpy_slice(1.0, &tmp, &mut left[t * blk..(t + 1) * blk]);
                }
            }
            TemporalFactors::CyclicReduction { m, levels, top_k, top_fac0, top_fac1, top_l1 } => {
                let m = *m;
                let blk = m * nrhs;
                let n_lev = levels.len();
                let mut r_stack: Vec<Vec<f64>> = Vec::with_capacity(n_lev + 1);
                r_stack.push(rhs.to_vec());

                for lev in levels {
                    let cur = r_stack.last().unwrap();
                    let k_blocks = lev.k_blocks;
                    let n_odd = lev.odds.len();
                    let n_even = (k_blocks + 1) / 2;
                    let mut w_odds = vec![0.0; n_odd * blk];
                    if let Some(pool) = if n_odd >= 2 && n_threads > 1 { get_pool(n_threads) } else { None } {
                        let w_ptr = w_odds.as_mut_ptr() as usize;
                        let odds_ref = &lev.odds;
                        pool.run_chunks(n_odd, n_threads, |i| {
                            let o = 2 * i + 1;
                            let w_sl = unsafe { slice::from_raw_parts_mut((w_ptr as *mut f64).add(i * blk), blk) };
                            w_sl.copy_from_slice(&cur[o * blk..(o + 1) * blk]);
                            odds_ref[i].fac.solve_mat(nrhs, w_sl);
                        });
                    } else {
                        for i in 0..n_odd {
                            let o = 2 * i + 1;
                            let w_sl = &mut w_odds[i * blk..(i + 1) * blk];
                            w_sl.copy_from_slice(&cur[o * blk..(o + 1) * blk]);
                            lev.odds[i].fac.solve_mat(nrhs, w_sl);
                        }
                    }
                    let mut next_r = vec![0.0; n_even * blk];
                    for i in 0..n_even {
                        next_r[i * blk..(i + 1) * blk].copy_from_slice(&cur[(2 * i) * blk..(2 * i + 1) * blk]);
                    }
                    for i in 0..n_odd {
                        let wi = &w_odds[i * blk..(i + 1) * blk];
                        gemm_at_b_acc(m, nrhs, m, -1.0, &lev.odds[i].l_left, wi, &mut next_r[i * blk..(i + 1) * blk]);
                        if i + 1 < n_even {
                            gemm_acc(m, nrhs, m, -1.0, &lev.odds[i].l_right, wi, &mut next_r[(i + 1) * blk..(i + 2) * blk]);
                        }
                    }
                    r_stack.push(next_r);
                }

                let mut z_cur = r_stack.pop().unwrap();
                top_fac0.solve_mat(nrhs, &mut z_cur[0..blk]);
                if *top_k == 2 {
                    let (z0, z1) = z_cur.split_at_mut(blk);
                    gemm_acc(m, nrhs, m, -1.0, top_l1, z0, z1);
                    top_fac1.as_ref().unwrap().solve_mat(nrhs, z1);
                    let mut tmp = vec![0.0; blk];
                    gemm_at_b_acc(m, nrhs, m, -1.0, top_l1, z1, &mut tmp);
                    top_fac0.solve_mat(nrhs, &mut tmp);
                    axpy_slice(1.0, &tmp, z0);
                }

                for lev_idx in (0..n_lev).rev() {
                    let lev = &levels[lev_idx];
                    let cur_r = &r_stack[lev_idx];
                    let k_blocks = lev.k_blocks;
                    let n_odd = lev.odds.len();
                    let n_even = (k_blocks + 1) / 2;
                    let mut z_full = vec![0.0; k_blocks * blk];
                    for i in 0..n_even {
                        z_full[(2 * i) * blk..(2 * i + 1) * blk].copy_from_slice(&z_cur[i * blk..(i + 1) * blk]);
                    }
                    if let Some(pool) = if n_odd >= 2 && n_threads > 1 { get_pool(n_threads) } else { None } {
                        let zf_ptr = z_full.as_mut_ptr() as usize;
                        let zc_ref = &z_cur;
                        let odds_ref = &lev.odds;
                        pool.run_chunks(n_odd, n_threads, |i| {
                            let o = 2 * i + 1;
                            let zo = unsafe { slice::from_raw_parts_mut((zf_ptr as *mut f64).add(o * blk), blk) };
                            zo.copy_from_slice(&cur_r[o * blk..(o + 1) * blk]);
                            gemm_acc(m, nrhs, m, -1.0, &odds_ref[i].l_left, &zc_ref[i * blk..(i + 1) * blk], zo);
                            if o + 1 < k_blocks {
                                gemm_at_b_acc(m, nrhs, m, -1.0, &odds_ref[i].l_right, &zc_ref[(i + 1) * blk..(i + 2) * blk], zo);
                            }
                            odds_ref[i].fac.solve_mat(nrhs, zo);
                        });
                    } else {
                        for i in 0..n_odd {
                            let o = 2 * i + 1;
                            let zo = &mut z_full[o * blk..(o + 1) * blk];
                            zo.copy_from_slice(&cur_r[o * blk..(o + 1) * blk]);
                            gemm_acc(m, nrhs, m, -1.0, &lev.odds[i].l_left, &z_cur[i * blk..(i + 1) * blk], zo);
                            if o + 1 < k_blocks {
                                gemm_at_b_acc(m, nrhs, m, -1.0, &lev.odds[i].l_right, &z_cur[(i + 1) * blk..(i + 2) * blk], zo);
                            }
                            lev.odds[i].fac.solve_mat(nrhs, zo);
                        }
                    }
                    z_cur = z_full;
                }
                rhs.copy_from_slice(&z_cur);
            }
        }
    }
}

// ============================================================================
// Interior-Point Primitives (Multi-Period AC-OPF + Ramps & BESS)
// ============================================================================
#[derive(Default, Copy, Clone)]
struct Bound { base: f64, slope: f64 }
impl Bound {
    #[inline(always)]
    fn at(self, dx: f64) -> f64 { self.base + self.slope * dx }
}

#[inline(always)]
fn normal(x: f64, lo: f64, hi: f64, dual: f64) -> f64 {
    if !x.is_finite() || !dual.is_finite() { return f64::NAN; }
    if !lo.is_finite() && !hi.is_finite() { return dual.abs(); }
    max_nan((x - (x + dual).clamp(lo, hi)).abs(), dual.abs() * (x - x.clamp(lo, hi)).abs())
}

#[inline(always)]
fn mcc_dt(s_try: f64, z_try: f64, lo_box: f64, dtau_lim: f64) -> f64 {
    let v = if s_try <= 0.0 && z_try <= 0.0 { -(s_try * z_try) } else { s_try * z_try };
    if v < lo_box { (lo_box - v).min(dtau_lim) } else { 0.0 }
}

#[derive(Default, Copy, Clone)]
struct GeneratorStep { r: f64, inv: f64, d_base: f64, bound: Bound }

#[derive(Default, Copy, Clone)]
struct ThermalStep { jac: [V; 2], denom: [f64; 2], c: [f64; 2], p: [f64; 3], inv_rho: f64 }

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
        if push > 0.0 {
            let s_min = if push >= 0.10 { push } else { (push / z.max(1.0)).max(1e-7) };
            self.slack = margin.max(s_min);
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
        if ds < 0.0 { step[0] = step[0].min(-frac * self.slack / ds); }
        if dz < 0.0 { step[1] = step[1].min(-frac * self.z / dz); }
    }
    #[allow(dead_code)]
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
        let has_lo = lo.is_finite();
        let has_hi = hi.is_finite();
        if !has_lo && !has_hi {
            self.lo = Interior::default();
            self.hi = Interior::default();
            return Bound { base: 0.0, slope: 0.0 };
        }
        let prox = 1e-6 / dual.abs().clamp(1.0, 1e5);
        if has_lo && has_hi && hi == lo {
            self.lo = Interior::default();
            self.hi = Interior::default();
            return Bound { base: dual + (x - lo) / prox, slope: prox.recip() };
        }
        let a = if has_lo {
            self.lo.linearize(x - lo, -dual, push, target_init, target_rhs, prox, 0.0)
        } else {
            self.lo = Interior::default();
            Bound { base: 0.0, slope: 0.0 }
        };
        let b = if has_hi {
            self.hi.linearize(hi - x, dual, push, target_init, target_rhs, prox, 0.0)
        } else {
            self.hi = Interior::default();
            Bound { base: 0.0, slope: 0.0 }
        };
        Bound { base: b.base - a.base, slope: b.slope + a.slope }
    }
    #[inline(always)]
    fn linearize_soft(&mut self, x: f64, lo: f64, hi: f64, dual: f64, target_init: f64, target_rhs: f64) -> Bound {
        let prox = 1e-15 / dual.abs().clamp(1.0, 1e10);
        let a = self.lo.linearize(x - lo, -dual, 0.0, target_init, target_rhs, prox, 0.0);
        let b = self.hi.linearize(hi - x, dual, 0.0, target_init, target_rhs, prox, 0.0);
        Bound { base: b.base - a.base, slope: b.slope + a.slope }
    }
    #[inline(always)]
    fn angle_eps(lo: f64, hi: f64) -> f64 { (1e-10_f64).min(1e-4 * (hi - lo)) }
    #[inline(always)]
    fn linearize_angle(&mut self, x: f64, lo: f64, hi: f64, dual: f64, push: f64, target_init: f64, target_rhs: f64) -> Bound {
        let prox = 1e-6 / dual.abs().clamp(1.0, 1e5);
        if hi == lo {
            self.lo = Interior::default();
            self.hi = Interior::default();
            return Bound { base: dual + (x - lo) / prox, slope: prox.recip() };
        }
        let eps = Self::angle_eps(lo, hi);
        let z_lo = if push > 0.0 { (-dual).max(0.0) } else { self.lo.z };
        let z_hi = if push > 0.0 { dual.max(0.0) } else { self.hi.z };
        let a = self.lo.linearize(x - lo, -dual, push, target_init.max(eps * z_lo), target_rhs, prox, eps);
        let b = self.hi.linearize(hi - x, dual, push, target_init.max(eps * z_hi), target_rhs, prox, eps);
        Bound { base: b.base - a.base, slope: b.slope + a.slope }
    }
    #[inline(always)]
    fn is_ineq(&self) -> bool { self.lo.slack > 0.0 || self.hi.slack > 0.0 }
    #[inline(always)]
    fn delta_b(&self, t_lo: f64, t_hi: f64) -> f64 {
        (if self.hi.slack > 0.0 { t_hi * self.hi.inv_denom } else { 0.0 })
            - (if self.lo.slack > 0.0 { t_lo * self.lo.inv_denom } else { 0.0 })
    }
    #[inline(always)]
    fn direction_pair(
        &mut self,
        d: f64,
        t_lo: f64,
        t_hi: f64,
        frac: f64,
        step: &mut [f64; 2],
        acc_poly: bool,
        poly: &mut [f64; 4],
        cnt: &mut usize,
    ) {
        if self.lo.slack > 0.0 {
            self.lo.direction(-d, t_lo, frac, step);
            if acc_poly {
                poly[0] += self.lo.slack * self.lo.z;
                poly[1] += self.lo.z * self.lo.ds;
                poly[2] += self.lo.slack * self.lo.dz;
                poly[3] += self.lo.ds * self.lo.dz;
                *cnt += 1;
            }
        }
        if self.hi.slack > 0.0 {
            self.hi.direction(d, t_hi, frac, step);
            if acc_poly {
                poly[0] += self.hi.slack * self.hi.z;
                poly[1] += self.hi.z * self.hi.ds;
                poly[2] += self.hi.slack * self.hi.dz;
                poly[3] += self.hi.ds * self.hi.dz;
                *cnt += 1;
            }
        }
    }
    #[inline(always)]
    fn mehrotra_tau(&self, tau_base: f64, w_me: f64, tau_cap: f64) -> ([f64; 2], f64) {
        let tl = if self.lo.slack > 0.0 {
            (tau_base - w_me * self.lo.ds * self.lo.dz).clamp(0.0, tau_cap)
        } else {
            0.0
        };
        let th = if self.hi.slack > 0.0 {
            (tau_base - w_me * self.hi.ds * self.hi.dz).clamp(0.0, tau_cap)
        } else {
            0.0
        };
        ([tl, th], self.delta_b(tl, th))
    }
    #[inline(always)]
    fn mcc_dtau(&self, ap_try: f64, ad_try: f64, lo_box: f64, dtau_lim: f64) -> ([f64; 2], f64) {
        let dtl = if self.lo.slack > 0.0 {
            mcc_dt(self.lo.slack + ap_try * self.lo.ds, self.lo.z + ad_try * self.lo.dz, lo_box, dtau_lim)
        } else {
            0.0
        };
        let dth = if self.hi.slack > 0.0 {
            mcc_dt(self.hi.slack + ap_try * self.hi.ds, self.hi.z + ad_try * self.hi.dz, lo_box, dtau_lim)
        } else {
            0.0
        };
        ([dtl, dth], self.delta_b(dtl, dth))
    }
    #[inline(always)]
    fn advance_pair(&mut self, step: [f64; 2]) -> (f64, f64, usize) {
        let mut dual = 0.0;
        let mut prod = 0.0;
        let mut cnt = 0usize;
        if self.hi.slack > 0.0 {
            dual += self.hi.advance(step);
            prod += self.hi.z * self.hi.slack;
            cnt += 1;
        }
        if self.lo.slack > 0.0 {
            dual -= self.lo.advance(step);
            prod += self.lo.z * self.lo.slack;
            cnt += 1;
        }
        (dual, prod, cnt)
    }
}

// ============================================================================
// Elastic 2-Tier Thermal TCRP, Bus P/Q Slacks, Native HVDC & Energy Windows
// ============================================================================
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

/// Per-channel (P or Q) 2-tier convex elastic bus mismatch slack config (cost-scaled pu).
#[derive(Copy, Clone, Default)]
struct BusPqChanSpec {
    w1: f64,
    c1: f64,
    c2: f64,
    enabled: bool,
}

#[derive(Copy, Clone, Default)]
struct BusPqSoftSpec {
    p: BusPqChanSpec,
    q: BusPqChanSpec,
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

#[derive(Copy, Clone, Default)]
struct BusPqChanState {
    pos: BusPqSideState,
    neg: BusPqSideState,
}

#[derive(Copy, Clone, Default)]
struct BusPqSoftState {
    p: BusPqChanState,
    q: BusPqChanState,
}

#[derive(Copy, Clone, Default)]
struct BusPqSideStep {
    h1: f64,
    r1_0: f64,
    h2: f64,
    r2_0: f64,
}

#[derive(Copy, Clone, Default)]
struct BusPqChanStep {
    pos: BusPqSideStep,
    neg: BusPqSideStep,
}

#[derive(Copy, Clone, Default)]
struct BusPqSoftStep {
    p: BusPqChanStep,
    q: BusPqChanStep,
}

/// Per-channel complementarity targets: `[pos_lo, pos_hi, pos_t2, neg_lo, neg_hi, neg_t2]`.
type BusPqChanTau = [f64; 6];

#[inline(always)]
fn linearize_bus_pq_side(
    side: &mut BusPqSideState,
    spec: BusPqChanSpec,
    sigma: f64, // +1.0 for pos (deficit/injection), -1.0 for neg (surplus/withdrawal)
    lam: f64,
    reg: f64,
    push: f64,
    target_init: f64,
    target_rhs: f64,
) -> (BusPqSideStep, f64, f64, f64) {
    let mut err = 0.0f64;
    let mut stat = 0.0f64;
    if push > 0.0 {
        if spec.w1 > 0.0 {
            let p1_cap = push.min(0.25 * spec.w1).max(1e-12);
            let p1_lo = (target_init / spec.c1.max(1.0)).min(p1_cap).max(1e-5_f64.min(p1_cap));
            let p1_hi = p1_cap;
            side.p1.lo.slack = side.s1.max(p1_lo);
            side.p1.hi.slack = (spec.w1 - side.s1).max(p1_hi);
            side.p1.hi.z = (target_init / side.p1.hi.slack).max(1e-12);
            side.p1.lo.z = (spec.c1 + sigma * lam + side.p1.hi.z).max(target_init / side.p1.lo.slack);
            side.m1 = side.p1.hi.z - side.p1.lo.z;
        } else {
            side.s1 = 0.0;
            side.m1 = 0.0;
            side.p1 = Pair::default();
        }
        let p2_cap = push.min(0.1).max(1e-12);
        let p2_lo = (target_init / spec.c2.max(1.0)).min(p2_cap).max(1e-5_f64.min(p2_cap));
        side.p2.slack = side.s2.max(p2_lo);
        side.p2.z = (spec.c2 + sigma * lam).max(target_init / side.p2.slack);
        side.m2 = side.p2.z;
    }

    let (h1, r1_0, r1_rhs) = if spec.w1 > 0.0 {
        let st1 = (spec.c1 + sigma * lam + side.m1).abs();
        err = max_nan(err, max_nan(normal(side.s1, 0.0, spec.w1, side.m1), st1));
        stat = max_nan(stat, st1);
        let b1_0 = side.p1.linearize_soft(side.s1, 0.0, spec.w1, side.m1, target_init, 0.0);
        let h1 = (b1_0.slope + reg).recip();
        let r1_0 = -(spec.c1 + sigma * lam + b1_0.base) * h1;
        let db1_rhs = target_rhs * (side.p1.hi.inv_denom - side.p1.lo.inv_denom);
        (h1, r1_0, r1_0 - h1 * db1_rhs)
    } else {
        (0.0, 0.0, 0.0)
    };

    let st2 = (spec.c2 + sigma * lam - side.m2).abs();
    err = max_nan(err, max_nan(normal(side.s2, 0.0, f64::INFINITY, -side.m2), st2));
    stat = max_nan(stat, st2);
    let prox2 = 1e-15 / side.m2.abs().clamp(1.0, 1e10);
    let a2_0 = side.p2.linearize(side.s2, side.m2, 0.0, target_init, 0.0, prox2, 0.0);
    let h2 = (a2_0.slope + reg).recip();
    let r2_0 = -(spec.c2 + sigma * lam - a2_0.base) * h2;
    let da2_rhs = target_rhs * side.p2.inv_denom;
    let r2_rhs = r2_0 + h2 * da2_rhs;

    (BusPqSideStep { h1, r1_0, h2, r2_0 }, r1_rhs + r2_rhs, err, stat)
}

#[inline(always)]
fn eval_bus_pq_side_dir(
    side: &mut BusPqSideState,
    st: &BusPqSideStep,
    w1: f64,
    sigma: f64,
    d_lam: f64,
    t_lo: f64,
    t_hi: f64,
    t_2: f64,
    frac: f64,
    step: &mut [f64; 2],
    acc_poly: bool,
    q: &mut [f64; 4],
    cnt: &mut usize,
) {
    if w1 > 0.0 {
        let db1 = t_hi * side.p1.hi.inv_denom - t_lo * side.p1.lo.inv_denom;
        let ds1 = st.r1_0 - st.h1 * (db1 + sigma * d_lam);
        side.ds1 = ds1;
        side.p1.lo.direction(-ds1, t_lo, frac, step);
        side.p1.hi.direction(ds1, t_hi, frac, step);
        if acc_poly {
            let lo = &side.p1.lo;
            let hi = &side.p1.hi;
            q[0] += lo.slack * lo.z + hi.slack * hi.z;
            q[1] += lo.z * lo.ds + hi.z * hi.ds;
            q[2] += lo.slack * lo.dz + hi.slack * hi.dz;
            q[3] += lo.ds * lo.dz + hi.ds * hi.dz;
            *cnt += 2;
        }
    } else {
        side.ds1 = 0.0;
    }
    let da2 = t_2 * side.p2.inv_denom;
    let ds2 = st.r2_0 + st.h2 * (da2 - sigma * d_lam);
    side.ds2 = ds2;
    side.p2.direction(-ds2, t_2, frac, step);
    if acc_poly {
        q[0] += side.p2.slack * side.p2.z;
        q[1] += side.p2.z * side.p2.ds;
        q[2] += side.p2.slack * side.p2.dz;
        q[3] += side.p2.ds * side.p2.dz;
        *cnt += 1;
    }
}

#[inline(always)]
fn advance_bus_pq_side(side: &mut BusPqSideState, w1: f64, step: [f64; 2]) -> (f64, usize) {
    let mut prod = 0.0;
    let mut cnt = 0usize;
    if w1 > 0.0 {
        side.s1 += step[0] * side.ds1;
        side.m1 = side.p1.hi.advance(step) - side.p1.lo.advance(step);
        prod += side.p1.lo.z * side.p1.lo.slack + side.p1.hi.z * side.p1.hi.slack;
        cnt += 2;
    }
    side.s2 += step[0] * side.ds2;
    side.m2 = side.p2.advance(step);
    prod += side.p2.z * side.p2.slack;
    cnt += 1;
    (prod, cnt)
}

#[inline(always)]
fn bus_pq_chan_delta_rhs(
    ch: &BusPqChanState,
    st: &BusPqChanStep,
    w1: f64,
    tau: BusPqChanTau,
) -> f64 {
    let db_p1 = if w1 > 0.0 { tau[1] * ch.pos.p1.hi.inv_denom - tau[0] * ch.pos.p1.lo.inv_denom } else { 0.0 };
    let da_p2 = tau[2] * ch.pos.p2.inv_denom;
    let db_n1 = if w1 > 0.0 { tau[4] * ch.neg.p1.hi.inv_denom - tau[3] * ch.neg.p1.lo.inv_denom } else { 0.0 };
    let da_n2 = tau[5] * ch.neg.p2.inv_denom;
    st.pos.h1 * db_p1 - st.pos.h2 * da_p2 - st.neg.h1 * db_n1 + st.neg.h2 * da_n2
}

/// Native HVDC link specification matching Frozen Shared Contract (`dc_params: [f64; 12]`).
/// Sign convention: `p_fr, q_fr` withdrawn from `f_bus`; `p_to, q_to` withdrawn from `t_bus`.
/// Lossless C3 (`loss0=0, loss1=0`): `p_fr = +p_dc`, `p_to = -p_dc`.
#[derive(Copy, Clone, Default)]
struct HvdcSpec {
    f_bus: usize,
    t_bus: usize,
    p_min: f64,
    p_max: f64,
    q_fr_min: f64,
    q_fr_max: f64,
    q_to_min: f64,
    q_to_max: f64,
    loss0: f64,
    loss1: f64,
    s_fr_max: f64, // +inf if disabled
    s_to_max: f64, // +inf if disabled
    c1: f64,       // cost-scaled per-hour linear cost
    c2: f64,       // cost-scaled per-hour quadratic cost
    has_loss: bool,
    has_s_fr: bool,
    has_s_to: bool,
}

#[derive(Copy, Clone, Default)]
struct HvdcState {
    // Canonical IO: [p_dc, q_fr, q_to, m_p, m_q_fr, m_q_to]
    p_dc: f64,
    q_fr: f64,
    q_to: f64,
    m_p: f64,
    m_q_fr: f64,
    m_q_to: f64,
    // Directional split used only when has_loss (p_dc = p_pos - p_neg)
    p_pos: f64,
    p_neg: f64,
    m_ppos: f64,
    m_pneg: f64,
    // Optional converter MVA circle duals
    mu_sfr: f64,
    mu_sto: f64,
    // Interior pairs
    pair_p: Pair,
    pair_ppos: Pair,
    pair_pneg: Pair,
    pair_qfr: Pair,
    pair_qto: Pair,
    int_sfr: Interior,
    int_sto: Interior,
    // Cached directions for advance
    dp: f64,
    dp_pos: f64,
    dp_neg: f64,
    dq_fr: f64,
    dq_to: f64,
}

#[derive(Copy, Clone, Default)]
struct HvdcStep {
    // For lossless & no MVA circle: pure diagonal inv_p, inv_qfr, inv_qto.
    // For general case (with MVA circle): 3x3 inverse of H over [p_dc, q_fr, q_to] (lossless)
    // or 4x4 diagonal + rank-2 for lossy. We store general 3x3 H^{-1} for lossless [p, q_fr, q_to]
    // and separate inv_ppos, inv_pneg for lossy.
    use_3x3: bool,
    inv3: [[f64; 3]; 3],
    rhs3_0: [f64; 3], // H^{-1} g_0 at target_rhs = 0
    inv_p: f64,
    r_p0: f64,
    bp: Bound,
    inv_ppos: f64,
    r_ppos0: f64,
    b_ppos: Bound,
    inv_pneg: f64,
    r_pneg0: f64,
    b_pneg: Bound,
    inv_qfr: f64,
    r_qfr0: f64,
    b_qfr: Bound,
    inv_qto: f64,
    r_qto0: f64,
    b_qto: Bound,
    // Converter MVA circle linearizations (active when has_s_fr / has_s_to)
    j_sfr: [f64; 2], // [2*p_fr, 2*q_fr]
    j_sto: [f64; 2], // [2*p_to, 2*q_to]
}

/// Complementarity targets for one HVDC link:
/// `[p_lo, p_hi, ppos_lo, ppos_hi, pneg_lo, pneg_hi, qfr_lo, qfr_hi, qto_lo, qto_hi, sfr, sto]`.
type HvdcTau = [f64; 12];

#[inline(always)]
fn invert_3x3_sym(a: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    let c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]);
    let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
    if !(det.abs() > 1e-30 && det.is_finite()) {
        return None;
    }
    let inv_d = det.recip();
    let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
    let c12 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]);
    let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    Some([
        [c00 * inv_d, c01 * inv_d, c02 * inv_d],
        [c01 * inv_d, c11 * inv_d, c12 * inv_d],
        [c02 * inv_d, c12 * inv_d, c22 * inv_d],
    ])
}

/// Multi-interval energy-window constraint/penalty (`sum_{t=t_start..=t_end} dt[t] * pg[t, gen_idx]`).
#[derive(Copy, Clone, Default)]
struct EnergyWindowSpec {
    gen_idx: usize,
    bus: usize,    // ranked bus index of gen_idx
    cbus: usize,   // index in sym.coupled_buses
    t_start: usize,
    t_end: usize,
    e_min: f64,    // -inf disables LB
    e_max: f64,    // +inf disables UB
    c_e_lb: f64,   // +inf = hard LB, finite > 0 = soft linear penalty
    c_e_ub: f64,   // +inf = hard UB, finite > 0 = soft linear penalty
}

#[derive(Copy, Clone, Default)]
struct EnergyWindowSide {
    slack_e: f64, // soft violation slack >= 0 (0 if hard)
    mu_e: f64,    // dual on slack_e >= 0
    psi: f64,     // multiplier on energy bound >= 0
    d_slack_e: f64,
    int_bound: Interior, // margin = e_max + slack_e - E (for UB) or E + slack_e - e_min (for LB)
    int_e: Interior,     // margin = slack_e >= 0 (soft only)
}

#[derive(Copy, Clone, Default)]
struct EnergyWindowState {
    e_actual: f64,
    lb: EnergyWindowSide,
    ub: EnergyWindowSide,
}

#[derive(Copy, Clone, Default)]
struct EnergyWindowStep {
    active: bool,
    omega_ub: f64,
    d_ub: f64,
    h_eub_inv: f64,
    g_eub_0: f64,
    db_ub_0: f64,
    omega_lb: f64,
    d_lb: f64,
    h_elb_inv: f64,
    g_elb_0: f64,
    db_lb_0: f64,
    omega: f64,
    kappa: f64,
    r_e_raw: f64, // -kappa * (db_ub_rhs - db_lb_rhs)
}

/// Complementarity targets for one energy window: `[s_ub, e_ub, s_lb, e_lb]`.
type EnergyWindowTau = [f64; 4];

const THERMAL_PROX: f64 = 1e-3;
const THERMAL_HESS_CAP: f64 = 3e10;
const THERMAL_COUPLE: f64 = 1.0 - 1e-7;

#[inline(always)]
fn thermal_prox(limit: f64, dual: f64) -> f64 { THERMAL_PROX.min(1e-4 * limit) / dual.max(1.0) }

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

#[inline(always)]
fn compute_branch(
    flip: bool,
    va_a: f64, th_a: f64, lp_a: f64, lq_a: f64,
    va_b: f64, th_b: f64, lp_b: f64, lq_b: f64,
    line: &[f64; 9],
    mu_e: [f64; 2],
    angle_row: &mut ([f64; 3], Pair),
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

    let ([lo, hi, mu], pair) = angle_row;
    let delta = th_a - th_b;
    let (sin, cos) = delta.sin_cos();
    let h = pair.linearize_angle(delta, *lo, *hi, *mu, push, target_init, target_rhs);
    err = max_nan(err, normal(delta, *lo, *hi, *mu));
    angle_viol = max_nan(max_nan(angle_viol, *lo - delta), delta - *hi);
    out.stat_a[1] += *mu; out.stat_b[1] -= *mu;
    out.rhs_a[1] -= h.base; out.rhs_b[1] += h.base;
    out.diag_a[2] += h.slope; out.diag_b[2] += h.slope;
    cross[1][1] -= h.slope;

    let limit = line[8];
    let soft_on = soft_spec.enabled && limit.is_finite();
    let (r_base, r_eff, eff_limit) = if soft_on {
        let rb = limit.sqrt();
        let re = rb + soft_state.s1 + soft_state.s2;
        (rb, re, re * re)
    } else {
        (0.0, 0.0, limit)
    };
    let vab = va_a * va_b;
    let va2 = va_a * va_a;
    let vb2 = va_b * va_b;

    let c0 = line[2] * cos + line[3] * sin;
    let d0 = line[2] * sin - line[3] * cos;
    let p0_val = line[0] * va2 + vab * c0;
    let q0_val = -line[1] * va2 + vab * d0;
    let p0_j = [2.0 * line[0] * va_a + va_b * c0, -vab * d0, va_a * c0, vab * d0];
    let q0_j = [-2.0 * line[1] * va_a + va_b * d0, vab * c0, va_a * d0, -vab * c0];

    let pow0 = p0_val * p0_val + q0_val * q0_val;
    let mu0 = mu_e[0];
    err = max_nan(err, normal(pow0, f64::NEG_INFINITY, eff_limit, mu0));
    if pow0 > eff_limit { err = max_nan(err, pow0.sqrt() - eff_limit.sqrt()); }
    let jac0 = [
        2.0 * (p0_val * p0_j[0] + q0_val * q0_j[0]),
        2.0 * (p0_val * p0_j[1] + q0_val * q0_j[1]),
        2.0 * (p0_val * p0_j[2] + q0_val * q0_j[2]),
        2.0 * (p0_val * p0_j[3] + q0_val * q0_j[3]),
    ];

    let wp0 = -lp_a + 2.0 * mu0 * p0_val;
    let wq0 = -lq_a + 2.0 * mu0 * q0_val;
    let wc0 = wp0 * c0 + wq0 * d0;
    let wa0 = -wp0 * d0 + wq0 * c0;
    let mut h00 = 2.0 * (wp0 * line[0] - wq0 * line[1]);
    let mut h01 = va_b * wa0;
    let mut h02 = wc0;
    let mut h03 = -h01;
    let mut h11 = -vab * wc0;
    let mut h12 = va_a * wa0;
    let mut h13 = -h11;
    let mut h22 = 0.0;
    let mut h23 = -h12;
    let mut h33 = h11;

    if mu0 != 0.0 {
        let m2 = 2.0 * mu0;
        h00 += m2 * (p0_j[0] * p0_j[0] + q0_j[0] * q0_j[0]);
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
    let p1_ja = [va_b * c1, vab * d1, 2.0 * line[4] * va_b + va_a * c1, -vab * d1];
    let q1_ja = [va_b * d1, -vab * c1, -2.0 * line[5] * va_b + va_a * d1, vab * c1];

    let pow1 = p1_val * p1_val + q1_val * q1_val;
    let mu1 = mu_e[1];
    err = max_nan(err, normal(pow1, f64::NEG_INFINITY, eff_limit, mu1));
    if pow1 > eff_limit { err = max_nan(err, pow1.sqrt() - eff_limit.sqrt()); }
    let jac1 = [
        2.0 * (p1_val * p1_ja[0] + q1_val * q1_ja[0]),
        2.0 * (p1_val * p1_ja[1] + q1_val * q1_ja[1]),
        2.0 * (p1_val * p1_ja[2] + q1_val * q1_ja[2]),
        2.0 * (p1_val * p1_ja[3] + q1_val * q1_ja[3]),
    ];

    let wp1 = -lp_b + 2.0 * mu1 * p1_val;
    let wq1 = -lq_b + 2.0 * mu1 * q1_val;
    let wc1 = wp1 * c1 + wq1 * d1;
    let wa1 = -wp1 * d1 + wq1 * c1;
    h22 += 2.0 * (wp1 * line[4] - wq1 * line[5]);
    h23 += va_a * wa1;
    h02 += wc1;
    h12 -= va_a * wa1;
    h33 -= vab * wc1;
    h03 += va_b * wa1;
    h13 += vab * wc1;
    h01 -= va_b * wa1;
    h11 -= vab * wc1;

    if mu1 != 0.0 {
        let m2 = 2.0 * mu1;
        h00 += m2 * (p1_ja[0] * p1_ja[0] + q1_ja[0] * q1_ja[0]);
        h01 += m2 * (p1_ja[0] * p1_ja[1] + q1_ja[0] * q1_ja[1]);
        h02 += m2 * (p1_ja[0] * p1_ja[2] + q1_ja[0] * q1_ja[2]);
        h03 += m2 * (p1_ja[0] * p1_ja[3] + q1_ja[0] * q1_ja[3]);
        h11 += m2 * (p1_ja[1] * p1_ja[1] + q1_ja[1] * q1_ja[1]);
        h12 += m2 * (p1_ja[1] * p1_ja[2] + q1_ja[1] * q1_ja[2]);
        h13 += m2 * (p1_ja[1] * p1_ja[3] + q1_ja[1] * q1_ja[3]);
        h22 += m2 * (p1_ja[2] * p1_ja[2] + q1_ja[2] * q1_ja[2]);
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
        let mut m_vec = [0.0; 2]; let mut z_vec = [0.0; 2]; let mut s_vec = [0.0; 2];
        let powers = [pow0, pow1];
        let jac_norms = [dot4(jac0, jac0).sqrt(), dot4(jac1, jac1).sqrt()];
        for side in 0..2 {
            let margin = eff_limit - powers[side];
            let ls = &mut line_int[side];
            if push > 0.0 {
                if push >= 0.19 || soft_on {
                    ls.slack = margin.max(push);
                    ls.z = mu_e[side].max(target_init / ls.slack);
                } else {
                    let s_min = if push >= 0.10 { push } else { (push / mu_e[side].max(1.0)).max(1e-7) };
                    ls.slack = margin.max(s_min);
                    let z_floor = (target_init / (ls.slack * (1.0 + jac_norms[side]))).max(1e-12);
                    ls.z = mu_e[side].max(z_floor);
                }
            }
            ls.margin = margin;
            m_vec[side] = margin; z_vec[side] = ls.z; s_vec[side] = ls.slack;
        }
        let dual_scale = (mu0 + mu1).max(1.0);
        let cap_inv = (thermal_cap * dual_scale).recip();
        let g00 = dot4(jac0, jac0); let g11 = dot4(jac1, jac1); let g01 = dot4(jac0, jac1);
        let e_line = thermal_prox(eff_limit, dual_scale);
        let gprod = (g00 * g11).sqrt();
        let cos_j = if gprod > 0.0 { (g01 / gprod).clamp(-1.0, 1.0) } else { 0.0 };
        let p00 = g00 * cap_inv + e_line;
        let p11 = g11 * cap_inv + e_line;
        let p01_raw = g01 * cap_inv + cos_j * e_line;
        let p01 = THERMAL_COUPLE * p01_raw;
        let d0_t = s_vec[0] + p00 * z_vec[0];
        let d1_t = s_vec[1] + p11 * z_vec[1];
        let c0_t = z_vec[0] / d0_t; let c1_t = z_vec[1] / d1_t;
        let inv_rho = (1.0 - c0_t * c1_t * p01 * p01).recip();
        ts = ThermalStep { jac: [jac0, jac1], denom: [d0_t, d1_t], c: [c0_t, c1_t], p: [p00, p11, p01], inv_rho };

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
            let curv_scale = if pow_max > eff_limit { eff_limit / pow_max } else { 1.0 };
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

// ============================================================================
// Multi-Period BESS & Ramp Specifications and Per-Period State
// ============================================================================
#[derive(Clone, Copy)]
struct BessSpec {
    bus: usize,       // ranked bus index
    pc_max: f64,
    pd_max: f64,
    e_min: f64,
    e_max: f64,
    e_init: f64,
    e_final_min: f64, // cyclic lower bound on E_{T-1}
    eta_c: f64,
    eta_d: f64,
    c2: f64,          // already normalized by cost_scale
    c1: f64,          // already normalized by cost_scale
}

#[derive(Default, Copy, Clone)]
struct BessStep {
    rc: f64, inv_c: f64, bc: Bound,
    rd: f64, inv_d: f64, bd: Bound,
    r_soc: f64,
    alpha: f64,
    beta: f64,
    beta_eff: f64, // equals beta for t < T-1, beta + 1/d_e for t == T-1
    r_eff: f64,    // equals r_soc for t < T-1, r_soc - r_e/d_e for t == T-1
    d_e: f64,
    r_e: f64,
    be: Bound,
}

#[derive(Default, Copy, Clone)]
struct RampStep {
    w: f64,
    sqrt_w: f64,
    q: f64, // b_ramp.base - nu
}

#[inline(always)]
fn assemble_hvdc_link(
    sp: &HvdcSpec,
    dt: f64,
    oe: usize,
    dc_flip: bool,
    lp_fr: f64,
    lq_fr: f64,
    lp_to: f64,
    lq_to: f64,
    st: &mut HvdcState,
    reg: f64,
    push: f64,
    target_init: f64,
    target_rhs: f64,
    pf_diag: &mut [M],
    pf_off: &mut [M],
    pf_rhs: &mut [V],
) -> (HvdcStep, f64, f64) {
    let mut err = 0.0f64;
    let mut stat = 0.0f64;
    let mut hs = HvdcStep::default();
    let fr = sp.f_bus;
    let to = sp.t_bus;

    if !sp.has_loss && !sp.has_s_fr && !sp.has_s_to {
        // Fast exact C3 lossless HVDC path (box bounds on p_dc, q_fr, q_to)
        let bp_0 = st.pair_p.linearize(st.p_dc, sp.p_min, sp.p_max, st.m_p, push, target_init, 0.0);
        let bp_rhs = if target_rhs == 0.0 {
            bp_0
        } else {
            let db = if st.pair_p.hi.slack > 0.0 || st.pair_p.lo.slack > 0.0 {
                let dhi = if st.pair_p.hi.slack > 0.0 { target_rhs * st.pair_p.hi.inv_denom } else { 0.0 };
                let dlo = if st.pair_p.lo.slack > 0.0 { target_rhs * st.pair_p.lo.inv_denom } else { 0.0 };
                dhi - dlo
            } else {
                0.0
            };
            Bound { base: bp_0.base + db, slope: bp_0.slope }
        };
        let bqf_0 = st.pair_qfr.linearize(st.q_fr, sp.q_fr_min, sp.q_fr_max, st.m_q_fr, push, target_init, 0.0);
        let bqf_rhs_base = if target_rhs == 0.0 {
            bqf_0.base
        } else {
            let dhi = if st.pair_qfr.hi.slack > 0.0 { target_rhs * st.pair_qfr.hi.inv_denom } else { 0.0 };
            let dlo = if st.pair_qfr.lo.slack > 0.0 { target_rhs * st.pair_qfr.lo.inv_denom } else { 0.0 };
            bqf_0.base + (dhi - dlo)
        };
        let bqt_0 = st.pair_qto.linearize(st.q_to, sp.q_to_min, sp.q_to_max, st.m_q_to, push, target_init, 0.0);
        let bqt_rhs_base = if target_rhs == 0.0 {
            bqt_0.base
        } else {
            let dhi = if st.pair_qto.hi.slack > 0.0 { target_rhs * st.pair_qto.hi.inv_denom } else { 0.0 };
            let dlo = if st.pair_qto.lo.slack > 0.0 { target_rhs * st.pair_qto.lo.inv_denom } else { 0.0 };
            bqt_0.base + (dhi - dlo)
        };

        let c2_eff = 2.0 * sp.c2 * dt;
        let c1_eff = sp.c1 * dt;
        let grad_p = c2_eff * st.p_dc + c1_eff + (lp_to - lp_fr);
        let grad_qfr = -lq_fr;
        let grad_qto = -lq_to;

        let st_p = (grad_p + st.m_p).abs();
        let st_qf = (grad_qfr + st.m_q_fr).abs();
        let st_qt = (grad_qto + st.m_q_to).abs();
        err = max_nan(err, max_nan(normal(st.p_dc, sp.p_min, sp.p_max, st.m_p), st_p));
        err = max_nan(err, max_nan(normal(st.q_fr, sp.q_fr_min, sp.q_fr_max, st.m_q_fr), st_qf));
        err = max_nan(err, max_nan(normal(st.q_to, sp.q_to_min, sp.q_to_max, st.m_q_to), st_qt));
        stat = max_nan(stat, max_nan(st_p, max_nan(st_qf, st_qt)));

        let inv_p = (c2_eff + reg + bp_0.slope).recip();
        let inv_qfr = (reg + bqf_0.slope).recip();
        let inv_qto = (reg + bqt_0.slope).recip();
        let r_p0 = -(grad_p + bp_0.base) * inv_p;
        let r_p_rhs = -(grad_p + bp_rhs.base) * inv_p;
        let r_qfr0 = -(grad_qfr + bqf_0.base) * inv_qfr;
        let r_qfr_rhs = -(grad_qfr + bqf_rhs_base) * inv_qfr;
        let r_qto0 = -(grad_qto + bqt_0.base) * inv_qto;
        let r_qto_rhs = -(grad_qto + bqt_rhs_base) * inv_qto;

        hs.inv_p = inv_p;
        hs.r_p0 = r_p0;
        hs.bp = bp_0;
        hs.inv_qfr = inv_qfr;
        hs.r_qfr0 = r_qfr0;
        hs.b_qfr = bqf_0;
        hs.inv_qto = inv_qto;
        hs.r_qto0 = r_qto0;
        hs.b_qto = bqt_0;

        // Bus injection contributions (before flip: pf_rhs holds net injection; after flip: -net_inj - dr)
        // Here we only update orig_diag/orig_off and store r_rhs into r_p0? No: caller applies rhs before/after flip.
        pf_diag[fr][2][2] -= inv_p;
        pf_diag[to][2][2] -= inv_p;
        pf_off[oe][2][2] += inv_p;
        pf_diag[fr][3][3] -= inv_qfr;
        pf_diag[to][3][3] -= inv_qto;
        // Inject -p_dc at fr, +p_dc at to, -q_fr at fr, -q_to at to (before flip):
        pf_rhs[fr][2] -= st.p_dc;
        pf_rhs[to][2] += st.p_dc;
        pf_rhs[fr][3] -= st.q_fr;
        pf_rhs[to][3] -= st.q_to;
        // Stash r_rhs in rhs3_0 for post-flip application!
        hs.rhs3_0 = [r_p_rhs, r_qfr_rhs, r_qto_rhs];
    } else if !sp.has_loss {
        // Lossless with optional converter MVA circle(s) -> exact 3x3 SPD block over [p_dc, q_fr, q_to]
        let bp_0 = st.pair_p.linearize(st.p_dc, sp.p_min, sp.p_max, st.m_p, push, target_init, 0.0);
        let bqf_0 = st.pair_qfr.linearize(st.q_fr, sp.q_fr_min, sp.q_fr_max, st.m_q_fr, push, target_init, 0.0);
        let bqt_0 = st.pair_qto.linearize(st.q_to, sp.q_to_min, sp.q_to_max, st.m_q_to, push, target_init, 0.0);

        let p = st.p_dc;
        let qf = st.q_fr;
        let qt = st.q_to;
        let mut h = [[0.0; 3]; 3];
        let c2_eff = 2.0 * sp.c2 * dt;
        let c1_eff = sp.c1 * dt;
        h[0][0] = c2_eff + reg + bp_0.slope;
        h[1][1] = reg + bqf_0.slope;
        h[2][2] = reg + bqt_0.slope;

        let mut g_stat = [
            c2_eff * p + c1_eff + (lp_to - lp_fr),
            -lq_fr,
            -lq_to,
        ];
        let mut g0 = [
            -(g_stat[0] + bp_0.base),
            -(g_stat[1] + bqf_0.base),
            -(g_stat[2] + bqt_0.base),
        ];
        let mut g_rhs = g0;
        if target_rhs != 0.0 {
            let db_p = (if st.pair_p.hi.slack > 0.0 { target_rhs * st.pair_p.hi.inv_denom } else { 0.0 })
                - (if st.pair_p.lo.slack > 0.0 { target_rhs * st.pair_p.lo.inv_denom } else { 0.0 });
            let db_qf = (if st.pair_qfr.hi.slack > 0.0 { target_rhs * st.pair_qfr.hi.inv_denom } else { 0.0 })
                - (if st.pair_qfr.lo.slack > 0.0 { target_rhs * st.pair_qfr.lo.inv_denom } else { 0.0 });
            let db_qt = (if st.pair_qto.hi.slack > 0.0 { target_rhs * st.pair_qto.hi.inv_denom } else { 0.0 })
                - (if st.pair_qto.lo.slack > 0.0 { target_rhs * st.pair_qto.lo.inv_denom } else { 0.0 });
            g_rhs[0] -= db_p;
            g_rhs[1] -= db_qf;
            g_rhs[2] -= db_qt;
        }

        if sp.has_s_fr {
            let lim = sp.s_fr_max * sp.s_fr_max;
            let pow = p * p + qf * qf;
            let prox = 1e-6 / st.mu_sfr.abs().clamp(1.0, 1e5);
            let b_sfr = st.int_sfr.linearize(lim - pow, st.mu_sfr, push, target_init, 0.0, prox, 0.0);
            err = max_nan(err, normal(pow, f64::NEG_INFINITY, lim, st.mu_sfr));
            if pow > lim { err = max_nan(err, pow.sqrt() - sp.s_fr_max); }
            let j0 = 2.0 * p;
            let j1 = 2.0 * qf;
            hs.j_sfr = [j0, j1];
            g_stat[0] += st.mu_sfr * j0;
            g_stat[1] += st.mu_sfr * j1;
            let b_sfr_rhs = b_sfr.base + target_rhs * st.int_sfr.inv_denom;
            g0[0] -= b_sfr.base * j0;
            g0[1] -= b_sfr.base * j1;
            g_rhs[0] -= b_sfr_rhs * j0;
            g_rhs[1] -= b_sfr_rhs * j1;
            let w = b_sfr.slope;
            h[0][0] += 2.0 * st.mu_sfr + w * j0 * j0;
            h[1][1] += 2.0 * st.mu_sfr + w * j1 * j1;
            h[0][1] += w * j0 * j1;
            h[1][0] = h[0][1];
        }
        if sp.has_s_to {
            let lim = sp.s_to_max * sp.s_to_max;
            let pow = p * p + qt * qt;
            let prox = 1e-6 / st.mu_sto.abs().clamp(1.0, 1e5);
            let b_sto = st.int_sto.linearize(lim - pow, st.mu_sto, push, target_init, 0.0, prox, 0.0);
            err = max_nan(err, normal(pow, f64::NEG_INFINITY, lim, st.mu_sto));
            if pow > lim { err = max_nan(err, pow.sqrt() - sp.s_to_max); }
            let j0 = 2.0 * p;
            let j2 = 2.0 * qt;
            hs.j_sto = [j0, j2];
            g_stat[0] += st.mu_sto * j0;
            g_stat[2] += st.mu_sto * j2;
            let b_sto_rhs = b_sto.base + target_rhs * st.int_sto.inv_denom;
            g0[0] -= b_sto.base * j0;
            g0[2] -= b_sto.base * j2;
            g_rhs[0] -= b_sto_rhs * j0;
            g_rhs[2] -= b_sto_rhs * j2;
            let w = b_sto.slope;
            h[0][0] += 2.0 * st.mu_sto + w * j0 * j0;
            h[2][2] += 2.0 * st.mu_sto + w * j2 * j2;
            h[0][2] += w * j0 * j2;
            h[2][0] = h[0][2];
        }

        let st_p = (g_stat[0] + st.m_p).abs();
        let st_qf = (g_stat[1] + st.m_q_fr).abs();
        let st_qt = (g_stat[2] + st.m_q_to).abs();
        err = max_nan(err, max_nan(normal(p, sp.p_min, sp.p_max, st.m_p), st_p));
        err = max_nan(err, max_nan(normal(qf, sp.q_fr_min, sp.q_fr_max, st.m_q_fr), st_qf));
        err = max_nan(err, max_nan(normal(qt, sp.q_to_min, sp.q_to_max, st.m_q_to), st_qt));
        stat = max_nan(stat, max_nan(st_p, max_nan(st_qf, st_qt)));

        let inv3 = invert_3x3_sym(h).unwrap_or([
            [h[0][0].recip(), 0.0, 0.0],
            [0.0, h[1][1].recip(), 0.0],
            [0.0, 0.0, h[2][2].recip()],
        ]);
        let mut r0 = [0.0; 3];
        let mut r_rhs = [0.0; 3];
        for i in 0..3 {
            r0[i] = inv3[i][0] * g0[0] + inv3[i][1] * g0[1] + inv3[i][2] * g0[2];
            r_rhs[i] = inv3[i][0] * g_rhs[0] + inv3[i][1] * g_rhs[1] + inv3[i][2] * g_rhs[2];
        }
        hs.use_3x3 = true;
        hs.inv3 = inv3;
        hs.rhs3_0 = r0;
        hs.bp = bp_0;
        hs.b_qfr = bqf_0;
        hs.b_qto = bqt_0;
        // Stash r_rhs in r_p0, r_qfr0, r_qto0 for post-flip application!
        hs.r_p0 = r_rhs[0];
        hs.r_qfr0 = r_rhs[1];
        hs.r_qto0 = r_rhs[2];

        pf_diag[fr][2][2] -= inv3[0][0];
        pf_diag[fr][2][3] -= inv3[0][1];
        pf_diag[fr][3][2] -= inv3[0][1];
        pf_diag[fr][3][3] -= inv3[1][1];
        pf_diag[to][2][2] -= inv3[0][0];
        pf_diag[to][2][3] += inv3[0][2];
        pf_diag[to][3][2] += inv3[0][2];
        pf_diag[to][3][3] -= inv3[2][2];
        if !dc_flip {
            pf_off[oe][2][2] += inv3[0][0];
            pf_off[oe][2][3] += inv3[0][1];
            pf_off[oe][3][2] -= inv3[0][2];
            pf_off[oe][3][3] -= inv3[1][2];
        } else {
            pf_off[oe][2][2] += inv3[0][0];
            pf_off[oe][3][2] += inv3[0][1];
            pf_off[oe][2][3] -= inv3[0][2];
            pf_off[oe][3][3] -= inv3[1][2];
        }
        pf_rhs[fr][2] -= p;
        pf_rhs[to][2] += p;
        pf_rhs[fr][3] -= qf;
        pf_rhs[to][3] -= qt;
    } else {
        // Bidirectional linear loss split: p_dc = p_pos - p_neg, eta = 1 - loss1
        // p_fr = p_pos - eta*p_neg + 0.5*loss0, p_to = p_neg - eta*p_pos + 0.5*loss0
        let eta = 1.0 - sp.loss1;
        let lo_pos = sp.p_min.max(0.0);
        let hi_pos = sp.p_max.max(0.0);
        let lo_neg = (-sp.p_max).max(0.0);
        let hi_neg = (-sp.p_min).max(0.0);
        if push > 0.0 {
            st.p_pos = st.p_dc.max(0.0).clamp(lo_pos, hi_pos);
            st.p_neg = (-st.p_dc).max(0.0).clamp(lo_neg, hi_neg);
        }
        let bpp_0 = st.pair_ppos.linearize(st.p_pos, lo_pos, hi_pos, st.m_ppos, push, target_init, 0.0);
        let bpn_0 = st.pair_pneg.linearize(st.p_neg, lo_neg, hi_neg, st.m_pneg, push, target_init, 0.0);
        let bqf_0 = st.pair_qfr.linearize(st.q_fr, sp.q_fr_min, sp.q_fr_max, st.m_q_fr, push, target_init, 0.0);
        let bqt_0 = st.pair_qto.linearize(st.q_to, sp.q_to_min, sp.q_to_max, st.m_q_to, push, target_init, 0.0);

        let c2_eff = 2.0 * sp.c2 * dt;
        let c1_eff = sp.c1 * dt;
        let grad_pp = c2_eff * st.p_pos + c1_eff + (eta * lp_to - lp_fr);
        let grad_pn = c2_eff * st.p_neg - c1_eff + (eta * lp_fr - lp_to);
        let grad_qfr = -lq_fr;
        let grad_qto = -lq_to;

        let st_pp = (grad_pp + st.m_ppos).abs();
        let st_pn = (grad_pn + st.m_pneg).abs();
        let st_qf = (grad_qfr + st.m_q_fr).abs();
        let st_qt = (grad_qto + st.m_q_to).abs();
        err = max_nan(err, max_nan(normal(st.p_pos, lo_pos, hi_pos, st.m_ppos), st_pp));
        err = max_nan(err, max_nan(normal(st.p_neg, lo_neg, hi_neg, st.m_pneg), st_pn));
        err = max_nan(err, max_nan(normal(st.q_fr, sp.q_fr_min, sp.q_fr_max, st.m_q_fr), st_qf));
        err = max_nan(err, max_nan(normal(st.q_to, sp.q_to_min, sp.q_to_max, st.m_q_to), st_qt));
        stat = max_nan(stat, max_nan(max_nan(st_pp, st_pn), max_nan(st_qf, st_qt)));

        let inv_pp = (c2_eff + reg + bpp_0.slope).recip();
        let inv_pn = (c2_eff + reg + bpn_0.slope).recip();
        let inv_qfr = (reg + bqf_0.slope).recip();
        let inv_qto = (reg + bqt_0.slope).recip();

        let db_pp = if target_rhs == 0.0 { 0.0 } else {
            (if st.pair_ppos.hi.slack > 0.0 { target_rhs * st.pair_ppos.hi.inv_denom } else { 0.0 })
                - (if st.pair_ppos.lo.slack > 0.0 { target_rhs * st.pair_ppos.lo.inv_denom } else { 0.0 })
        };
        let db_pn = if target_rhs == 0.0 { 0.0 } else {
            (if st.pair_pneg.hi.slack > 0.0 { target_rhs * st.pair_pneg.hi.inv_denom } else { 0.0 })
                - (if st.pair_pneg.lo.slack > 0.0 { target_rhs * st.pair_pneg.lo.inv_denom } else { 0.0 })
        };
        let db_qf = if target_rhs == 0.0 { 0.0 } else {
            (if st.pair_qfr.hi.slack > 0.0 { target_rhs * st.pair_qfr.hi.inv_denom } else { 0.0 })
                - (if st.pair_qfr.lo.slack > 0.0 { target_rhs * st.pair_qfr.lo.inv_denom } else { 0.0 })
        };
        let db_qt = if target_rhs == 0.0 { 0.0 } else {
            (if st.pair_qto.hi.slack > 0.0 { target_rhs * st.pair_qto.hi.inv_denom } else { 0.0 })
                - (if st.pair_qto.lo.slack > 0.0 { target_rhs * st.pair_qto.lo.inv_denom } else { 0.0 })
        };

        hs.inv_ppos = inv_pp;
        hs.r_ppos0 = -(grad_pp + bpp_0.base) * inv_pp;
        hs.b_ppos = bpp_0;
        hs.inv_pneg = inv_pn;
        hs.r_pneg0 = -(grad_pn + bpn_0.base) * inv_pn;
        hs.b_pneg = bpn_0;
        hs.inv_qfr = inv_qfr;
        hs.r_qfr0 = -(grad_qfr + bqf_0.base) * inv_qfr;
        hs.b_qfr = bqf_0;
        hs.inv_qto = inv_qto;
        hs.r_qto0 = -(grad_qto + bqt_0.base) * inv_qto;
        hs.b_qto = bqt_0;

        let r_pp_rhs = hs.r_ppos0 - db_pp * inv_pp;
        let r_pn_rhs = hs.r_pneg0 - db_pn * inv_pn;
        let r_qf_rhs = hs.r_qfr0 - db_qf * inv_qfr;
        let r_qt_rhs = hs.r_qto0 - db_qt * inv_qto;
        // Stash net post-flip rhs adjustments: [fr_p, to_p, fr_q], and store to_q in hs.r_p0
        hs.rhs3_0 = [r_pp_rhs - eta * r_pn_rhs, r_pn_rhs - eta * r_pp_rhs, r_qf_rhs];
        hs.r_p0 = r_qt_rhs;

        pf_diag[fr][2][2] -= inv_pp + eta * eta * inv_pn;
        pf_diag[to][2][2] -= eta * eta * inv_pp + inv_pn;
        pf_off[oe][2][2] += eta * (inv_pp + inv_pn);
        pf_diag[fr][3][3] -= inv_qfr;
        pf_diag[to][3][3] -= inv_qto;

        let p_fr = st.p_pos - eta * st.p_neg + 0.5 * sp.loss0;
        let p_to = st.p_neg - eta * st.p_pos + 0.5 * sp.loss0;
        pf_rhs[fr][2] -= p_fr;
        pf_rhs[to][2] -= p_to;
        pf_rhs[fr][3] -= st.q_fr;
        pf_rhs[to][3] -= st.q_to;
    }

    (hs, err, stat)
}

#[inline(always)]
fn linearize_ewin_side(
    side: &mut EnergyWindowSide,
    margin_base: f64,
    c_e: f64,
    reg: f64,
    push: f64,
    target_init: f64,
    target_rhs: f64,
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    // Returns (omega, d_den, h_e_inv, g_e_0, db_0, db_rhs, err, stat)
    let is_soft = c_e.is_finite();
    if !is_soft {
        side.slack_e = 0.0;
        side.mu_e = 0.0;
    }
    let margin = margin_base + side.slack_e;
    let mut err = normal(0.0, f64::NEG_INFINITY, margin, side.psi);
    let mut stat = 0.0f64;
    if push > 0.0 {
        side.int_bound.slack = margin.max(push);
        side.int_bound.z = side.psi.max(target_init / side.int_bound.slack);
        if is_soft {
            let p_cap = push.min(0.1).max(1e-12);
            let p_lo = (target_init / c_e.max(1.0)).min(p_cap).max(1e-5_f64.min(p_cap));
            side.int_e.slack = side.slack_e.max(p_lo);
            side.int_e.z = (c_e - side.int_bound.z).max(target_init / side.int_e.slack);
            side.mu_e = side.int_e.z;
        } else {
            side.int_e = Interior::default();
        }
    }
    let z_b = side.int_bound.z;
    let prox_b = 1e-12 / z_b.abs().clamp(1.0, 1e6);
    side.int_bound.margin = margin;
    side.int_bound.prox = prox_b;
    let d_base = side.int_bound.slack + prox_b * z_b;
    side.int_bound.inv_denom = d_base.recip();

    let (h_e_inv, g_e_0, u_rhs) = if is_soft {
        let st_e = (c_e - side.psi - side.mu_e).abs();
        err = max_nan(err, max_nan(normal(side.slack_e, 0.0, f64::INFINITY, -side.mu_e), st_e));
        stat = max_nan(stat, st_e);
        let prox_e = 1e-15 / side.mu_e.abs().clamp(1.0, 1e10);
        let a_e = side.int_e.linearize(side.slack_e, side.mu_e, 0.0, target_init, 0.0, prox_e, 0.0);
        let h_inv = (a_e.slope + reg).recip();
        let g0 = -(c_e - z_b - a_e.base);
        let u_r = h_inv * (g0 + target_rhs * side.int_e.inv_denom);
        (h_inv, g0, u_r)
    } else {
        (0.0, 0.0, 0.0)
    };

    let d_den = d_base + h_e_inv * z_b;
    let omega = z_b / d_den;
    let db_0 = (-z_b * (margin + h_e_inv * g_e_0)) / d_den;
    let db_rhs = (target_rhs - z_b * (margin + u_rhs)) / d_den;
    (omega, d_den, h_e_inv, g_e_0, db_0, db_rhs, err, stat)
}

#[inline(always)]
fn eval_hvdc_dir(
    sp: &HvdcSpec,
    hs: &HvdcStep,
    st: &mut HvdcState,
    d_lp_fr: f64,
    d_lq_fr: f64,
    d_lp_to: f64,
    d_lq_to: f64,
    tau: HvdcTau,
    frac: f64,
    step: &mut [f64; 2],
    acc_poly: bool,
    poly: &mut [f64; 4],
    cnt: &mut usize,
) {
    if !sp.has_loss && !hs.use_3x3 {
        let db_p = st.pair_p.delta_b(tau[0], tau[1]);
        let db_qf = st.pair_qfr.delta_b(tau[6], tau[7]);
        let db_qt = st.pair_qto.delta_b(tau[8], tau[9]);
        let dp = hs.r_p0 - hs.inv_p * (db_p + (d_lp_to - d_lp_fr));
        let dq_fr = hs.r_qfr0 - hs.inv_qfr * (db_qf - d_lq_fr);
        let dq_to = hs.r_qto0 - hs.inv_qto * (db_qt - d_lq_to);
        st.dp = dp;
        st.dq_fr = dq_fr;
        st.dq_to = dq_to;
        st.pair_p.direction_pair(dp, tau[0], tau[1], frac, step, acc_poly, poly, cnt);
        st.pair_qfr.direction_pair(dq_fr, tau[6], tau[7], frac, step, acc_poly, poly, cnt);
        st.pair_qto.direction_pair(dq_to, tau[8], tau[9], frac, step, acc_poly, poly, cnt);
    } else if !sp.has_loss {
        let db_p = st.pair_p.delta_b(tau[0], tau[1]);
        let db_qf = st.pair_qfr.delta_b(tau[6], tau[7]);
        let db_qt = st.pair_qto.delta_b(tau[8], tau[9]);
        let db_sfr = if sp.has_s_fr { tau[10] * st.int_sfr.inv_denom } else { 0.0 };
        let db_sto = if sp.has_s_to { tau[11] * st.int_sto.inv_denom } else { 0.0 };
        let v = [
            db_p + db_sfr * hs.j_sfr[0] + db_sto * hs.j_sto[0] + (d_lp_to - d_lp_fr),
            db_qf + db_sfr * hs.j_sfr[1] - d_lq_fr,
            db_qt + db_sto * hs.j_sto[1] - d_lq_to,
        ];
        let mut du = [0.0; 3];
        for i in 0..3 {
            du[i] = hs.rhs3_0[i] - (hs.inv3[i][0] * v[0] + hs.inv3[i][1] * v[1] + hs.inv3[i][2] * v[2]);
        }
        st.dp = du[0];
        st.dq_fr = du[1];
        st.dq_to = du[2];
        st.pair_p.direction_pair(du[0], tau[0], tau[1], frac, step, acc_poly, poly, cnt);
        st.pair_qfr.direction_pair(du[1], tau[6], tau[7], frac, step, acc_poly, poly, cnt);
        st.pair_qto.direction_pair(du[2], tau[8], tau[9], frac, step, acc_poly, poly, cnt);
        if sp.has_s_fr {
            let d_pow = hs.j_sfr[0] * du[0] + hs.j_sfr[1] * du[1];
            st.int_sfr.direction(d_pow, tau[10], frac, step);
            if acc_poly {
                poly[0] += st.int_sfr.slack * st.int_sfr.z;
                poly[1] += st.int_sfr.z * st.int_sfr.ds;
                poly[2] += st.int_sfr.slack * st.int_sfr.dz;
                poly[3] += st.int_sfr.ds * st.int_sfr.dz;
                *cnt += 1;
            }
        }
        if sp.has_s_to {
            let d_pow = hs.j_sto[0] * du[0] + hs.j_sto[1] * du[2];
            st.int_sto.direction(d_pow, tau[11], frac, step);
            if acc_poly {
                poly[0] += st.int_sto.slack * st.int_sto.z;
                poly[1] += st.int_sto.z * st.int_sto.ds;
                poly[2] += st.int_sto.slack * st.int_sto.dz;
                poly[3] += st.int_sto.ds * st.int_sto.dz;
                *cnt += 1;
            }
        }
    } else {
        let eta = 1.0 - sp.loss1;
        let db_pp = st.pair_ppos.delta_b(tau[2], tau[3]);
        let db_pn = st.pair_pneg.delta_b(tau[4], tau[5]);
        let db_qf = st.pair_qfr.delta_b(tau[6], tau[7]);
        let db_qt = st.pair_qto.delta_b(tau[8], tau[9]);
        let dp_pos = hs.r_ppos0 - hs.inv_ppos * (db_pp + eta * d_lp_to - d_lp_fr);
        let dp_neg = hs.r_pneg0 - hs.inv_pneg * (db_pn + eta * d_lp_fr - d_lp_to);
        let dq_fr = hs.r_qfr0 - hs.inv_qfr * (db_qf - d_lq_fr);
        let dq_to = hs.r_qto0 - hs.inv_qto * (db_qt - d_lq_to);
        st.dp_pos = dp_pos;
        st.dp_neg = dp_neg;
        st.dp = dp_pos - dp_neg;
        st.dq_fr = dq_fr;
        st.dq_to = dq_to;
        st.pair_ppos.direction_pair(dp_pos, tau[2], tau[3], frac, step, acc_poly, poly, cnt);
        st.pair_pneg.direction_pair(dp_neg, tau[4], tau[5], frac, step, acc_poly, poly, cnt);
        st.pair_qfr.direction_pair(dq_fr, tau[6], tau[7], frac, step, acc_poly, poly, cnt);
        st.pair_qto.direction_pair(dq_to, tau[8], tau[9], frac, step, acc_poly, poly, cnt);
    }
}

#[inline(always)]
fn hvdc_mehrotra_tau(sp: &HvdcSpec, st: &HvdcState, tau_base: f64, w_me: f64, tau_cap: f64) -> HvdcTau {
    let mut tau = [0.0; 12];
    if !sp.has_loss {
        let (tp, _) = st.pair_p.mehrotra_tau(tau_base, w_me, tau_cap);
        tau[0] = tp[0]; tau[1] = tp[1];
        if sp.has_s_fr {
            tau[10] = (tau_base - w_me * st.int_sfr.ds * st.int_sfr.dz).clamp(0.0, tau_cap);
        }
        if sp.has_s_to {
            tau[11] = (tau_base - w_me * st.int_sto.ds * st.int_sto.dz).clamp(0.0, tau_cap);
        }
    } else {
        let (tpp, _) = st.pair_ppos.mehrotra_tau(tau_base, w_me, tau_cap);
        let (tpn, _) = st.pair_pneg.mehrotra_tau(tau_base, w_me, tau_cap);
        tau[2] = tpp[0]; tau[3] = tpp[1];
        tau[4] = tpn[0]; tau[5] = tpn[1];
    }
    let (tqf, _) = st.pair_qfr.mehrotra_tau(tau_base, w_me, tau_cap);
    let (tqt, _) = st.pair_qto.mehrotra_tau(tau_base, w_me, tau_cap);
    tau[6] = tqf[0]; tau[7] = tqf[1];
    tau[8] = tqt[0]; tau[9] = tqt[1];
    tau
}

#[inline(always)]
fn hvdc_mcc_dtau(
    sp: &HvdcSpec,
    st: &HvdcState,
    ap_try: f64,
    ad_try: f64,
    lo_box: f64,
    dtau_lim: f64,
) -> (HvdcTau, bool) {
    let mut dtau = [0.0; 12];
    let mut nz = false;
    if !sp.has_loss {
        let (tp, _) = st.pair_p.mcc_dtau(ap_try, ad_try, lo_box, dtau_lim);
        dtau[0] = tp[0]; dtau[1] = tp[1];
        if tp[0] != 0.0 || tp[1] != 0.0 { nz = true; }
        if sp.has_s_fr {
            let d = mcc_dt(st.int_sfr.slack + ap_try * st.int_sfr.ds, st.int_sfr.z + ad_try * st.int_sfr.dz, lo_box, dtau_lim);
            dtau[10] = d;
            if d != 0.0 { nz = true; }
        }
        if sp.has_s_to {
            let d = mcc_dt(st.int_sto.slack + ap_try * st.int_sto.ds, st.int_sto.z + ad_try * st.int_sto.dz, lo_box, dtau_lim);
            dtau[11] = d;
            if d != 0.0 { nz = true; }
        }
    } else {
        let (tpp, _) = st.pair_ppos.mcc_dtau(ap_try, ad_try, lo_box, dtau_lim);
        let (tpn, _) = st.pair_pneg.mcc_dtau(ap_try, ad_try, lo_box, dtau_lim);
        dtau[2] = tpp[0]; dtau[3] = tpp[1];
        dtau[4] = tpn[0]; dtau[5] = tpn[1];
        if tpp[0] != 0.0 || tpp[1] != 0.0 || tpn[0] != 0.0 || tpn[1] != 0.0 { nz = true; }
    }
    let (tqf, _) = st.pair_qfr.mcc_dtau(ap_try, ad_try, lo_box, dtau_lim);
    let (tqt, _) = st.pair_qto.mcc_dtau(ap_try, ad_try, lo_box, dtau_lim);
    dtau[6] = tqf[0]; dtau[7] = tqf[1];
    dtau[8] = tqt[0]; dtau[9] = tqt[1];
    if tqf[0] != 0.0 || tqf[1] != 0.0 || tqt[0] != 0.0 || tqt[1] != 0.0 { nz = true; }
    (dtau, nz)
}

#[inline(always)]
fn hvdc_apply_delta_rhs(
    sp: &HvdcSpec,
    hs: &HvdcStep,
    st: &HvdcState,
    dtau: HvdcTau,
    rhs_cor: &mut [V],
) {
    let fr = sp.f_bus;
    let to = sp.t_bus;
    if !sp.has_loss && !hs.use_3x3 {
        let db_p = st.pair_p.delta_b(dtau[0], dtau[1]);
        let db_qf = st.pair_qfr.delta_b(dtau[6], dtau[7]);
        let db_qt = st.pair_qto.delta_b(dtau[8], dtau[9]);
        let dr_p = -db_p * hs.inv_p;
        rhs_cor[fr][2] += dr_p;
        rhs_cor[to][2] -= dr_p;
        rhs_cor[fr][3] -= db_qf * hs.inv_qfr;
        rhs_cor[to][3] -= db_qt * hs.inv_qto;
    } else if !sp.has_loss {
        let db_p = st.pair_p.delta_b(dtau[0], dtau[1]);
        let db_qf = st.pair_qfr.delta_b(dtau[6], dtau[7]);
        let db_qt = st.pair_qto.delta_b(dtau[8], dtau[9]);
        let db_sfr = if sp.has_s_fr { dtau[10] * st.int_sfr.inv_denom } else { 0.0 };
        let db_sto = if sp.has_s_to { dtau[11] * st.int_sto.inv_denom } else { 0.0 };
        let ddb = [
            db_p + db_sfr * hs.j_sfr[0] + db_sto * hs.j_sto[0],
            db_qf + db_sfr * hs.j_sfr[1],
            db_qt + db_sto * hs.j_sto[1],
        ];
        let mut dr3 = [0.0; 3];
        for i in 0..3 {
            dr3[i] = -(hs.inv3[i][0] * ddb[0] + hs.inv3[i][1] * ddb[1] + hs.inv3[i][2] * ddb[2]);
        }
        rhs_cor[fr][2] += dr3[0];
        rhs_cor[to][2] -= dr3[0];
        rhs_cor[fr][3] += dr3[1];
        rhs_cor[to][3] += dr3[2];
    } else {
        let eta = 1.0 - sp.loss1;
        let dr_pp = -st.pair_ppos.delta_b(dtau[2], dtau[3]) * hs.inv_ppos;
        let dr_pn = -st.pair_pneg.delta_b(dtau[4], dtau[5]) * hs.inv_pneg;
        let dr_qf = -st.pair_qfr.delta_b(dtau[6], dtau[7]) * hs.inv_qfr;
        let dr_qt = -st.pair_qto.delta_b(dtau[8], dtau[9]) * hs.inv_qto;
        rhs_cor[fr][2] += dr_pp - eta * dr_pn;
        rhs_cor[to][2] += dr_pn - eta * dr_pp;
        rhs_cor[fr][3] += dr_qf;
        rhs_cor[to][3] += dr_qt;
    }
}

#[inline(always)]
fn advance_hvdc(sp: &HvdcSpec, hs: &HvdcStep, st: &mut HvdcState, step: [f64; 2]) -> (f64, usize) {
    let mut prod = 0.0;
    let mut cnt = 0usize;
    if !sp.has_loss {
        st.p_dc += step[0] * st.dp;
        if st.pair_p.is_ineq() {
            let (m, p, c) = st.pair_p.advance_pair(step);
            st.m_p = m; prod += p; cnt += c;
        } else {
            st.m_p += step[1] * (hs.bp.at(st.dp) - st.m_p);
        }
        if sp.has_s_fr {
            st.mu_sfr = st.int_sfr.advance(step);
            prod += st.int_sfr.z * st.int_sfr.slack;
            cnt += 1;
        }
        if sp.has_s_to {
            st.mu_sto = st.int_sto.advance(step);
            prod += st.int_sto.z * st.int_sto.slack;
            cnt += 1;
        }
    } else {
        st.p_pos += step[0] * st.dp_pos;
        st.p_neg += step[0] * st.dp_neg;
        st.p_dc = st.p_pos - st.p_neg;
        if st.pair_ppos.is_ineq() {
            let (m, p, c) = st.pair_ppos.advance_pair(step);
            st.m_ppos = m; prod += p; cnt += c;
        } else {
            st.m_ppos += step[1] * (hs.b_ppos.at(st.dp_pos) - st.m_ppos);
        }
        if st.pair_pneg.is_ineq() {
            let (m, p, c) = st.pair_pneg.advance_pair(step);
            st.m_pneg = m; prod += p; cnt += c;
        } else {
            st.m_pneg += step[1] * (hs.b_pneg.at(st.dp_neg) - st.m_pneg);
        }
        st.m_p = if sp.p_min >= 0.0 {
            st.m_ppos
        } else if sp.p_max <= 0.0 {
            -st.m_pneg
        } else {
            st.pair_ppos.hi.z - st.pair_pneg.hi.z
        };
    }
    st.q_fr += step[0] * st.dq_fr;
    if st.pair_qfr.is_ineq() {
        let (m, p, c) = st.pair_qfr.advance_pair(step);
        st.m_q_fr = m; prod += p; cnt += c;
    } else {
        st.m_q_fr += step[1] * (hs.b_qfr.at(st.dq_fr) - st.m_q_fr);
    }
    st.q_to += step[0] * st.dq_to;
    if st.pair_qto.is_ineq() {
        let (m, p, c) = st.pair_qto.advance_pair(step);
        st.m_q_to = m; prod += p; cnt += c;
    } else {
        st.m_q_to += step[1] * (hs.b_qto.at(st.dq_to) - st.m_q_to);
    }
    (prod, cnt)
}

#[inline(always)]
fn eval_ewin_dir(
    ws: &EnergyWindowSpec,
    es: &EnergyWindowStep,
    st: &mut EnergyWindowState,
    d_e: f64,
    tau: EnergyWindowTau,
    frac: f64,
    step: &mut [f64; 2],
    acc_poly: bool,
    poly: &mut [f64; 4],
    cnt: &mut usize,
) {
    if !es.active { return; }
    if ws.e_max.is_finite() {
        let z_b = st.ub.int_bound.z;
        let soft = ws.c_e_ub.is_finite();
        let ddb = (tau[0] - if soft { z_b * es.h_eub_inv * tau[1] * st.ub.int_e.inv_denom } else { 0.0 }) / es.d_ub;
        let dpsi_ub = es.db_ub_0 + ddb + es.omega_ub * d_e;
        let dse = if soft {
            let v = es.h_eub_inv * (es.g_eub_0 + tau[1] * st.ub.int_e.inv_denom + dpsi_ub);
            st.ub.d_slack_e = v;
            st.ub.int_e.direction(-v, tau[1], frac, step);
            if acc_poly {
                poly[0] += st.ub.int_e.slack * st.ub.int_e.z;
                poly[1] += st.ub.int_e.z * st.ub.int_e.ds;
                poly[2] += st.ub.int_e.slack * st.ub.int_e.dz;
                poly[3] += st.ub.int_e.ds * st.ub.int_e.dz;
                *cnt += 1;
            }
            v
        } else {
            st.ub.d_slack_e = 0.0;
            0.0
        };
        let ds_b = st.ub.int_bound.margin - d_e + dse - st.ub.int_bound.slack + st.ub.int_bound.prox * dpsi_ub;
        st.ub.int_bound.ds = ds_b;
        st.ub.int_bound.dz = dpsi_ub;
        if ds_b < 0.0 { step[0] = step[0].min(-frac * st.ub.int_bound.slack / ds_b); }
        if dpsi_ub < 0.0 { step[1] = step[1].min(-frac * st.ub.int_bound.z / dpsi_ub); }
        if acc_poly {
            poly[0] += st.ub.int_bound.slack * st.ub.int_bound.z;
            poly[1] += st.ub.int_bound.z * ds_b;
            poly[2] += st.ub.int_bound.slack * dpsi_ub;
            poly[3] += ds_b * dpsi_ub;
            *cnt += 1;
        }
    }
    if ws.e_min.is_finite() {
        let z_b = st.lb.int_bound.z;
        let soft = ws.c_e_lb.is_finite();
        let ddb = (tau[2] - if soft { z_b * es.h_elb_inv * tau[3] * st.lb.int_e.inv_denom } else { 0.0 }) / es.d_lb;
        let dpsi_lb = es.db_lb_0 + ddb - es.omega_lb * d_e;
        let dse = if soft {
            let v = es.h_elb_inv * (es.g_elb_0 + tau[3] * st.lb.int_e.inv_denom + dpsi_lb);
            st.lb.d_slack_e = v;
            st.lb.int_e.direction(-v, tau[3], frac, step);
            if acc_poly {
                poly[0] += st.lb.int_e.slack * st.lb.int_e.z;
                poly[1] += st.lb.int_e.z * st.lb.int_e.ds;
                poly[2] += st.lb.int_e.slack * st.lb.int_e.dz;
                poly[3] += st.lb.int_e.ds * st.lb.int_e.dz;
                *cnt += 1;
            }
            v
        } else {
            st.lb.d_slack_e = 0.0;
            0.0
        };
        let ds_b = st.lb.int_bound.margin + d_e + dse - st.lb.int_bound.slack + st.lb.int_bound.prox * dpsi_lb;
        st.lb.int_bound.ds = ds_b;
        st.lb.int_bound.dz = dpsi_lb;
        if ds_b < 0.0 { step[0] = step[0].min(-frac * st.lb.int_bound.slack / ds_b); }
        if dpsi_lb < 0.0 { step[1] = step[1].min(-frac * st.lb.int_bound.z / dpsi_lb); }
        if acc_poly {
            poly[0] += st.lb.int_bound.slack * st.lb.int_bound.z;
            poly[1] += st.lb.int_bound.z * ds_b;
            poly[2] += st.lb.int_bound.slack * dpsi_lb;
            poly[3] += ds_b * dpsi_lb;
            *cnt += 1;
        }
    }
}

#[inline(always)]
fn ewin_delta_r_raw(ws: &EnergyWindowSpec, es: &EnergyWindowStep, st: &EnergyWindowState, dtau: EnergyWindowTau) -> f64 {
    if !es.active { return 0.0; }
    let ddb_ub = if ws.e_max.is_finite() {
        let soft_term = if ws.c_e_ub.is_finite() {
            st.ub.int_bound.z * es.h_eub_inv * dtau[1] * st.ub.int_e.inv_denom
        } else { 0.0 };
        (dtau[0] - soft_term) / es.d_ub
    } else { 0.0 };
    let ddb_lb = if ws.e_min.is_finite() {
        let soft_term = if ws.c_e_lb.is_finite() {
            st.lb.int_bound.z * es.h_elb_inv * dtau[3] * st.lb.int_e.inv_denom
        } else { 0.0 };
        (dtau[2] - soft_term) / es.d_lb
    } else { 0.0 };
    -es.kappa * (ddb_ub - ddb_lb)
}

#[inline(always)]
fn advance_ewin(ws: &EnergyWindowSpec, es: &EnergyWindowStep, st: &mut EnergyWindowState, step: [f64; 2]) -> (f64, usize) {
    if !es.active { return (0.0, 0); }
    let mut prod = 0.0;
    let mut cnt = 0usize;
    if ws.e_max.is_finite() {
        st.ub.psi = st.ub.int_bound.advance(step);
        prod += st.ub.int_bound.z * st.ub.int_bound.slack;
        cnt += 1;
        if ws.c_e_ub.is_finite() {
            st.ub.slack_e += step[0] * st.ub.d_slack_e;
            st.ub.mu_e = st.ub.int_e.advance(step);
            prod += st.ub.int_e.z * st.ub.int_e.slack;
            cnt += 1;
        }
    }
    if ws.e_min.is_finite() {
        st.lb.psi = st.lb.int_bound.advance(step);
        prod += st.lb.int_bound.z * st.lb.int_bound.slack;
        cnt += 1;
        if ws.c_e_lb.is_finite() {
            st.lb.slack_e += step[0] * st.lb.d_slack_e;
            st.lb.mu_e = st.lb.int_e.advance(step);
            prod += st.lb.int_e.z * st.lb.int_e.slack;
            cnt += 1;
        }
    }
    (prod, cnt)
}

#[inline(always)]
fn hvdc_default_state(sp: &HvdcSpec) -> HvdcState {
    let mid = |lo: f64, hi: f64| -> f64 {
        if lo.is_finite() && hi.is_finite() {
            0.5 * (lo + hi)
        } else if lo.is_finite() {
            lo.max(0.0)
        } else if hi.is_finite() {
            hi.min(0.0)
        } else {
            0.0
        }
    };
    let p_dc = mid(sp.p_min, sp.p_max);
    HvdcState {
        p_dc,
        q_fr: mid(sp.q_fr_min, sp.q_fr_max),
        q_to: mid(sp.q_to_min, sp.q_to_max),
        p_pos: p_dc.max(0.0),
        p_neg: (-p_dc).max(0.0),
        ..HvdcState::default()
    }
}

struct PeriodState {
    pf: PeriodFactor,
    // Spatial primal/dual arrays (per period)
    boxes: Vec<[Pair; 2]>,
    generators: Vec<[Pair; 2]>,
    lines: Vec<[Interior; 2]>,
    line_soft: Vec<ThermalSoftState>,
    angles: Vec<([f64; 3], Pair)>,
    thermal_sorted: Vec<[f64; 2]>,
    box_step: Vec<[Bound; 2]>,
    gen_step: Vec<[GeneratorStep; 2]>,
    thermal_step: Vec<ThermalStep>,
    thermal_soft_step: Vec<ThermalSoftStep>,
    stationarity: Vec<[f64; 2]>,
    // Elastic bus P/Q mismatch slack states & steps (len n when active, else empty)
    bus_pq_soft: Vec<BusPqSoftState>,
    bus_pq_step: Vec<BusPqSoftStep>,
    // Native HVDC link states & steps (len n_dc)
    hvdc: Vec<HvdcState>,
    hvdc_step: Vec<HvdcStep>,
    // BESS per-period interior pairs & steps
    bess_pc_pair: Vec<Pair>,
    bess_pd_pair: Vec<Pair>,
    bess_e_pair: Vec<Pair>,
    bess_step: Vec<BessStep>,
    // Mehrotra / MCC buffers
    dx_cur: Vec<V>,
    rhs_cor: Vec<V>,
    rhs_total: Vec<V>,
    dx_try: Vec<V>,
    tau_box: Vec<[[f64; 2]; 2]>,
    tau_gen: Vec<[[f64; 2]; 2]>,
    tau_line: Vec<[f64; 2]>,
    tau_tsoft: Vec<[f64; 3]>,
    tau_ang: Vec<[f64; 2]>,
    gen_db: Vec<[f64; 2]>,
    tau_bpq_p: Vec<BusPqChanTau>,
    tau_bpq_q: Vec<BusPqChanTau>,
    tau_hvdc: Vec<HvdcTau>,
    tau_pc: Vec<[f64; 2]>,
    tau_pd: Vec<[f64; 2]>,
    tau_e: Vec<[f64; 2]>,
    bess_db: Vec<[f64; 3]>, // [db_c, db_d, db_e]
    // MCC try buffers
    tau_box_try: Vec<[[f64; 2]; 2]>,
    tau_gen_try: Vec<[[f64; 2]; 2]>,
    tau_line_try: Vec<[f64; 2]>,
    tau_tsoft_try: Vec<[f64; 3]>,
    tau_ang_try: Vec<[f64; 2]>,
    gen_db_try: Vec<[f64; 2]>,
    tau_bpq_p_try: Vec<BusPqChanTau>,
    tau_bpq_q_try: Vec<BusPqChanTau>,
    tau_hvdc_try: Vec<HvdcTau>,
    tau_pc_try: Vec<[f64; 2]>,
    tau_pd_try: Vec<[f64; 2]>,
    tau_e_try: Vec<[f64; 2]>,
    bess_db_try: Vec<[f64; 3]>,
}

impl PeriodState {
    fn new(sym: &SpatialSymbol, ne: usize, ng: usize, ns: usize, n_dc: usize, has_soft_pq: bool, has_soft_th: bool) -> Self {
        let n = sym.n;
        let npq = if has_soft_pq { n } else { 0 };
        let nth = if has_soft_th { ne } else { 0 };
        Self {
            pf: PeriodFactor::new(sym),
            boxes: vec![[Pair::default(); 2]; n],
            generators: vec![[Pair::default(); 2]; ng],
            lines: vec![[Interior::default(); 2]; ne],
            line_soft: vec![ThermalSoftState::default(); nth],
            angles: Vec::new(),
            thermal_sorted: vec![[0.0; 2]; ne],
            box_step: vec![[Bound::default(); 2]; n],
            gen_step: vec![[GeneratorStep::default(); 2]; ng],
            thermal_step: vec![ThermalStep::default(); ne],
            thermal_soft_step: vec![ThermalSoftStep::default(); nth],
            stationarity: vec![[0.0; 2]; n],
            bus_pq_soft: vec![BusPqSoftState::default(); npq],
            bus_pq_step: vec![BusPqSoftStep::default(); npq],
            hvdc: vec![HvdcState::default(); n_dc],
            hvdc_step: vec![HvdcStep::default(); n_dc],
            bess_pc_pair: vec![Pair::default(); ns],
            bess_pd_pair: vec![Pair::default(); ns],
            bess_e_pair: vec![Pair::default(); ns],
            bess_step: vec![BessStep::default(); ns],
            dx_cur: vec![[0.0; 4]; n],
            rhs_cor: vec![[0.0; 4]; n],
            rhs_total: vec![[0.0; 4]; n],
            dx_try: vec![[0.0; 4]; n],
            tau_box: vec![[[0.0; 2]; 2]; n],
            tau_gen: vec![[[0.0; 2]; 2]; ng],
            tau_line: vec![[0.0; 2]; ne],
            tau_tsoft: vec![[0.0; 3]; nth],
            tau_ang: vec![[0.0; 2]; ne],
            gen_db: vec![[0.0; 2]; ng],
            tau_bpq_p: vec![[0.0; 6]; npq],
            tau_bpq_q: vec![[0.0; 6]; npq],
            tau_hvdc: vec![[0.0; 12]; n_dc],
            tau_pc: vec![[0.0; 2]; ns],
            tau_pd: vec![[0.0; 2]; ns],
            tau_e: vec![[0.0; 2]; ns],
            bess_db: vec![[0.0; 3]; ns],
            // Lazily allocated on first Gondzio MCC trigger to save RAM on 20k-bus grids
            tau_box_try: Vec::new(),
            tau_gen_try: Vec::new(),
            tau_line_try: Vec::new(),
            tau_tsoft_try: Vec::new(),
            tau_ang_try: Vec::new(),
            gen_db_try: Vec::new(),
            tau_bpq_p_try: Vec::new(),
            tau_bpq_q_try: Vec::new(),
            tau_hvdc_try: Vec::new(),
            tau_pc_try: Vec::new(),
            tau_pd_try: Vec::new(),
            tau_e_try: Vec::new(),
            bess_db_try: Vec::new(),
        }
    }

    fn ensure_mcc_buffers(&mut self, n: usize, ne: usize, ng: usize, ns: usize, n_dc: usize, has_soft_pq: bool, has_soft_th: bool) {
        let npq = if has_soft_pq { n } else { 0 };
        let nth = if has_soft_th { ne } else { 0 };
        if self.tau_box_try.len() != n { self.tau_box_try.resize(n, [[0.0; 2]; 2]); }
        if self.tau_gen_try.len() != ng { self.tau_gen_try.resize(ng, [[0.0; 2]; 2]); }
        if self.tau_line_try.len() != ne { self.tau_line_try.resize(ne, [0.0; 2]); }
        if self.tau_tsoft_try.len() != nth { self.tau_tsoft_try.resize(nth, [0.0; 3]); }
        if self.tau_ang_try.len() != ne { self.tau_ang_try.resize(ne, [0.0; 2]); }
        if self.gen_db_try.len() != ng { self.gen_db_try.resize(ng, [0.0; 2]); }
        if self.tau_bpq_p_try.len() != npq { self.tau_bpq_p_try.resize(npq, [0.0; 6]); }
        if self.tau_bpq_q_try.len() != npq { self.tau_bpq_q_try.resize(npq, [0.0; 6]); }
        if self.tau_hvdc_try.len() != n_dc { self.tau_hvdc_try.resize(n_dc, [0.0; 12]); }
        if self.tau_pc_try.len() != ns { self.tau_pc_try.resize(ns, [0.0; 2]); }
        if self.tau_pd_try.len() != ns { self.tau_pd_try.resize(ns, [0.0; 2]); }
        if self.tau_e_try.len() != ns { self.tau_e_try.resize(ns, [0.0; 2]); }
        if self.bess_db_try.len() != ns { self.bess_db_try.resize(ns, [0.0; 3]); }
    }

    fn ensure_soft_pq(&mut self, n: usize, enabled: bool) {
        let len = if enabled { n } else { 0 };
        self.bus_pq_soft.resize(len, BusPqSoftState::default());
        self.bus_pq_step.resize(len, BusPqSoftStep::default());
        self.tau_bpq_p.resize(len, [0.0; 6]);
        self.tau_bpq_q.resize(len, [0.0; 6]);
        if !self.tau_bpq_p_try.is_empty() || !enabled {
            self.tau_bpq_p_try.resize(len, [0.0; 6]);
            self.tau_bpq_q_try.resize(len, [0.0; 6]);
        }
    }

    fn ensure_soft_thermal(&mut self, ne: usize, enabled: bool) {
        let len = if enabled { ne } else { 0 };
        self.line_soft.resize(len, ThermalSoftState::default());
        self.thermal_soft_step.resize(len, ThermalSoftStep::default());
        self.tau_tsoft.resize(len, [0.0; 3]);
        if !self.tau_tsoft_try.is_empty() || !enabled {
            self.tau_tsoft_try.resize(len, [0.0; 3]);
        }
    }

    fn mem_bytes(&self) -> usize {
        self.pf.mem_bytes()
            + self.boxes.capacity() * std::mem::size_of::<[Pair; 2]>()
            + self.generators.capacity() * std::mem::size_of::<[Pair; 2]>()
            + self.lines.capacity() * std::mem::size_of::<[Interior; 2]>()
            + self.line_soft.capacity() * std::mem::size_of::<ThermalSoftState>()
            + self.angles.capacity() * std::mem::size_of::<([f64; 3], Pair)>()
            + self.thermal_sorted.capacity() * std::mem::size_of::<[f64; 2]>()
            + self.box_step.capacity() * std::mem::size_of::<[Bound; 2]>()
            + self.gen_step.capacity() * std::mem::size_of::<[GeneratorStep; 2]>()
            + self.thermal_step.capacity() * std::mem::size_of::<ThermalStep>()
            + self.thermal_soft_step.capacity() * std::mem::size_of::<ThermalSoftStep>()
            + self.stationarity.capacity() * std::mem::size_of::<[f64; 2]>()
            + self.bus_pq_soft.capacity() * std::mem::size_of::<BusPqSoftState>()
            + self.bus_pq_step.capacity() * std::mem::size_of::<BusPqSoftStep>()
            + self.hvdc.capacity() * std::mem::size_of::<HvdcState>()
            + self.hvdc_step.capacity() * std::mem::size_of::<HvdcStep>()
            + (self.bess_pc_pair.capacity() + self.bess_pd_pair.capacity() + self.bess_e_pair.capacity())
                * std::mem::size_of::<Pair>()
            + self.bess_step.capacity() * std::mem::size_of::<BessStep>()
            + (self.dx_cur.capacity() + self.rhs_cor.capacity() + self.rhs_total.capacity() + self.dx_try.capacity())
                * std::mem::size_of::<V>()
            + (self.tau_box.capacity() + self.tau_box_try.capacity() + self.tau_gen.capacity() + self.tau_gen_try.capacity())
                * std::mem::size_of::<[[f64; 2]; 2]>()
            + (self.tau_line.capacity() + self.tau_line_try.capacity() + self.tau_ang.capacity() + self.tau_ang_try.capacity()
                + self.gen_db.capacity() + self.gen_db_try.capacity()
                + self.tau_pc.capacity() + self.tau_pc_try.capacity()
                + self.tau_pd.capacity() + self.tau_pd_try.capacity()
                + self.tau_e.capacity() + self.tau_e_try.capacity())
                * std::mem::size_of::<[f64; 2]>()
            + (self.tau_tsoft.capacity() + self.tau_tsoft_try.capacity() + self.bess_db.capacity() + self.bess_db_try.capacity())
                * std::mem::size_of::<[f64; 3]>()
            + (self.tau_bpq_p.capacity() + self.tau_bpq_p_try.capacity() + self.tau_bpq_q.capacity() + self.tau_bpq_q_try.capacity())
                * std::mem::size_of::<BusPqChanTau>()
            + (self.tau_hvdc.capacity() + self.tau_hvdc_try.capacity()) * std::mem::size_of::<HvdcTau>()
    }
}

// ============================================================================
// Multi-Period Model Struct
// ============================================================================
pub struct MpGrid {
    t_len: usize,
    dt: f64,
    dt_t: Vec<f64>,
    n_threads: usize,
    sym: SpatialSymbol,
    branch_perm: Vec<usize>,
    ends: Vec<[usize; 2]>,
    buses: Vec<[f64; 6]>,
    lines: Vec<[f64; 9]>,
    gen: Vec<[f64; 7]>,       // [bus_ranked, pmin, pmax, qmin, qmax, c2_norm, c1_norm]
    base_ramp_limits: Vec<f64>, // static per-gen ramp limit from mp_create (len ng)
    ramp_gens: Vec<usize>,    // generator indices that have finite ramp limits
    ramp_limits: Vec<f64>,    // R_g for each entry in ramp_gens
    gen_to_ramp: Vec<Option<usize>>,
    bess: Vec<BessSpec>,
    // Optional time-varying overrides (C3 extensions; None = legacy static behavior)
    gen_period_bounds: Option<Vec<[f64; 6]>>, // [T * ng]: [pmin, pmax, qmin, qmax, c2_n, c1_n]
    ramp_dn_up: Option<Vec<[f64; 2]>>,        // [(T-1) * ng]: [rd_max, ru_max]
    bus_period_shunts: Option<Vec<[f64; 2]>>, // [T * nb] ranked: [gs, bs]
    lines_period: Option<Vec<[f64; 9]>>,      // [T * ne] sorted branch order
    // Elastic bus P/Q mismatch slacks & thermal TCRP
    bus_pq_soft_spec: Vec<BusPqSoftSpec>,     // [T * nb] ranked when has_soft_pq
    has_soft_pq: bool,
    thermal_soft_spec: Vec<ThermalSoftSpec>,  // [T * ne] sorted branch order when has_soft_thermal
    has_soft_thermal: bool,
    // Native HVDC links
    dc_ends: Vec<[usize; 2]>,
    hvdc_specs: Vec<HvdcSpec>,
    hvdc_init_state: Option<Vec<[f64; 6]>>,   // [T * n_dc] optional warm-start
    n_dc: usize,
    // Bordered multi-interval energy windows
    energy_windows: Vec<EnergyWindowSpec>,
    n_win: usize,
    ewin_states: Vec<EnergyWindowState>,
    ewin_steps: Vec<EnergyWindowStep>,
    // CSR mapping (t * ng + g) -> list of active window indices
    gt_win_ptr: Vec<usize>,
    gt_win_idx: Vec<usize>,
    // CSR mapping g -> list of window indices on generator g
    gen_win_ptr: Vec<usize>,
    gen_win_idx: Vec<usize>,
    // CSR mapping t -> list of active window indices at period t
    t_win_ptr: Vec<usize>,
    t_win_idx: Vec<usize>,
    // CSR mapping interface t -> list of window indices active at t or t+1
    iface_win_ptr: Vec<usize>,
    iface_win_idx: Vec<usize>,
    // Bordered Schur workspaces (empty when n_win == 0)
    d_psi: Vec<f64>,          // n_win * n_win
    u_z_tilde: Vec<f64>,      // (M * m_c) * n_win (row-major per interface block [t][m_c][n_win])
    w_z: Vec<f64>,            // (M * m_c) * n_win (solution of S * W_z = U_z_tilde)
    n_e_mat: Vec<f64>,        // n_win * n_win (strictly SPD outer Schur complement)
    n_e_fac: Option<DenseFactor>,
    dpsi_cur: Vec<f64>,       // n_win
    dpsi_try: Vec<f64>,       // n_win
    r_e_rhs: Vec<f64>,        // n_win
    r_e_cor: Vec<f64>,        // n_win
    r_e_total: Vec<f64>,      // n_win
    tau_ewin: Vec<EnergyWindowTau>,
    tau_ewin_try: Vec<EnergyWindowTau>,
    // Interface metadata (m_c = n_ramp + n_bess)
    n_ramp: usize,
    #[allow(dead_code)]
    n_bess: usize,
    m_c: usize,
    iface_bus: Vec<usize>,    // ranked bus index for j in 0..m_c
    iface_cbus: Vec<usize>,   // index in sym.coupled_buses for j in 0..m_c
    // Per-period states & per-worker shared spatial scratch pool (O(n_threads) instead of O(T)!)
    periods: Vec<PeriodState>,
    worker_scratches: Vec<PeriodScratch>,
    symbol_dirty: bool,
    // Temporal interface states (length M = T - 1)
    ramp_pairs: Vec<Vec<Pair>>,      // [M][n_ramp]
    ramp_steps: Vec<Vec<RampStep>>,  // [M][n_ramp]
    u_coeff: Vec<Vec<f64>>,          // [M][m_c]: coupling into period t
    v_coeff: Vec<Vec<f64>>,          // [M][m_c]: coupling into period t+1
    d_diag: Vec<Vec<f64>>,           // [M][m_c]: diagonal of D_t
    e_diag: Vec<Vec<f64>>,           // [M-1][m_c]: diagonal of E_{t+1} (row t+1, col t)
    h_rhs: Vec<Vec<f64>>,            // [M][m_c]: raw temporal RHS
    sigma_blocks: Vec<Vec<f64>>,     // [M][m_c * m_c]
    gamma_blocks: Vec<Vec<f64>>,     // [M-1][m_c * m_c]
    dz_cur: Vec<f64>,                // M * m_c
    dz_try: Vec<f64>,                // M * m_c
    h_cor: Vec<f64>,                 // M * m_c
    h_total: Vec<f64>,               // M * m_c
    tau_ramp: Vec<Vec<[f64; 2]>>,    // [M][n_ramp]
    tau_ramp_try: Vec<Vec<[f64; 2]>>,// [M][n_ramp]
    ramp_db: Vec<Vec<f64>>,          // [M][n_ramp]
    ramp_db_try: Vec<Vec<f64>>,      // [M][n_ramp]
    temp_factors: TemporalFactors,
    temp_sqd_ok: bool,
    // Global IPM path scalars
    path_push: f64,
    path_target: f64,
    deadline: Option<std::time::Instant>,
    poisoned: bool,
}

impl MpGrid {
    fn rebuild_ramp_list(&mut self) {
        let ng = self.gen.len();
        let t_len = self.t_len;
        let m_iface = t_len.saturating_sub(1);
        self.ramp_gens.clear();
        self.ramp_limits.clear();
        self.gen_to_ramp = vec![None; ng];
        for gi in 0..ng {
            let mut active = false;
            if let Some(ref rdu) = self.ramp_dn_up {
                for t in 0..m_iface {
                    let [rd, ru] = rdu[t * ng + gi];
                    if rd.is_finite() || ru.is_finite() {
                        active = true;
                        break;
                    }
                }
            } else {
                let rlim = self.base_ramp_limits[gi];
                if rlim.is_finite() && rlim > 0.0 {
                    if let Some(ref gb) = self.gen_period_bounds {
                        for t in 0..t_len {
                            if gb[t * ng + gi][1] > gb[t * ng + gi][0] {
                                active = true;
                                break;
                            }
                        }
                    } else if self.gen[gi][2] > self.gen[gi][1] {
                        active = true;
                    }
                }
            }
            if active {
                self.gen_to_ramp[gi] = Some(self.ramp_gens.len());
                self.ramp_gens.push(gi);
                self.ramp_limits.push(self.base_ramp_limits[gi]);
            }
        }
    }

    pub(crate) fn ensure_symbol_ready(&mut self) {
        if self.symbol_dirty || self.periods.len() != self.t_len || self.worker_scratches.is_empty() {
            self.rebuild_symbol_and_coupling();
        }
    }

    fn apply_hvdc_init_to_periods(&mut self) {
        if self.n_dc == 0 || self.periods.len() != self.t_len { return; }
        for t in 0..self.t_len {
            let ps = &mut self.periods[t];
            if ps.hvdc.len() != self.n_dc { continue; }
            for d in 0..self.n_dc {
                let mut st = hvdc_default_state(&self.hvdc_specs[d]);
                if let Some(ref init) = self.hvdc_init_state {
                    let r = init[t * self.n_dc + d];
                    st.p_dc = r[0];
                    st.q_fr = r[1];
                    st.q_to = r[2];
                    st.m_p = r[3];
                    st.m_q_fr = r[4];
                    st.m_q_to = r[5];
                    st.p_pos = r[0].max(0.0);
                    st.p_neg = (-r[0]).max(0.0);
                }
                ps.hvdc[d] = st;
            }
        }
    }

    fn rebuild_symbol_and_coupling(&mut self) {
        let nb = self.buses.len();
        let ne = self.ends.len();
        let ng = self.gen.len();
        let ns = self.bess.len();
        let t_len = self.t_len;
        let m_iface = t_len.saturating_sub(1);

        // Free old large buffers BEFORE allocating new ones to prevent 2x peak RAM spike!
        self.periods.clear();
        self.periods.shrink_to_fit();
        self.worker_scratches.clear();
        self.worker_scratches.shrink_to_fit();
        self.sigma_blocks.clear();
        self.gamma_blocks.clear();
        self.u_z_tilde.clear();
        self.u_z_tilde.shrink_to_fit();
        self.w_z.clear();
        self.w_z.shrink_to_fit();
        self.temp_factors = TemporalFactors::Empty;
        self.n_e_fac = None;

        let mut coupled_raw = Vec::new();
        for &gi in &self.ramp_gens {
            coupled_raw.push(self.gen[gi][0] as usize);
        }
        for sp in &self.bess {
            coupled_raw.push(sp.bus);
        }
        for w in &self.energy_windows {
            coupled_raw.push(w.bus);
        }

        self.sym = SpatialSymbol::new_with_dc(nb, &self.ends, &self.dc_ends, &coupled_raw);
        self.n_ramp = self.ramp_gens.len();
        self.n_bess = ns;
        self.m_c = self.n_ramp + ns;
        let nr = self.n_ramp;
        let mc = self.m_c;

        self.iface_bus.clear();
        self.iface_cbus.clear();
        self.iface_bus.reserve(mc);
        self.iface_cbus.reserve(mc);
        for &gi in &self.ramp_gens {
            let bi = self.gen[gi][0] as usize;
            self.iface_bus.push(bi);
            self.iface_cbus.push(self.sym.coupled_buses.binary_search(&(bi as u32)).unwrap());
        }
        for sp in &self.bess {
            self.iface_bus.push(sp.bus);
            self.iface_cbus.push(self.sym.coupled_buses.binary_search(&(sp.bus as u32)).unwrap());
        }
        for w in &mut self.energy_windows {
            w.cbus = self.sym.coupled_buses.binary_search(&(w.bus as u32)).unwrap();
        }

        // Allocate per-period states & O(n_threads) worker scratches
        let n_scratches = self.n_threads.min(t_len).max(1);
        self.worker_scratches = (0..n_scratches).map(|_| PeriodScratch::new(&self.sym)).collect();
        self.periods = (0..t_len)
            .map(|_| PeriodState::new(&self.sym, ne, ng, ns, self.n_dc, self.has_soft_pq, self.has_soft_thermal))
            .collect();
        self.apply_hvdc_init_to_periods();

        self.ramp_pairs = vec![vec![Pair::default(); nr]; m_iface];
        self.ramp_steps = vec![vec![RampStep::default(); nr]; m_iface];
        self.u_coeff = vec![vec![0.0; mc]; m_iface];
        self.v_coeff = vec![vec![0.0; mc]; m_iface];
        self.d_diag = vec![vec![0.0; mc]; m_iface];
        self.e_diag = vec![vec![0.0; mc]; m_iface.saturating_sub(1)];
        self.h_rhs = vec![vec![0.0; mc]; m_iface];
        self.sigma_blocks = vec![vec![0.0; mc * mc]; m_iface];
        self.gamma_blocks = vec![vec![0.0; mc * mc]; m_iface.saturating_sub(1)];
        self.dz_cur = vec![0.0; m_iface * mc];
        self.dz_try = vec![0.0; m_iface * mc];
        self.h_cor = vec![0.0; m_iface * mc];
        self.h_total = vec![0.0; m_iface * mc];
        self.tau_ramp = vec![vec![[0.0; 2]; nr]; m_iface];
        self.tau_ramp_try = vec![vec![[0.0; 2]; nr]; m_iface];
        self.ramp_db = vec![vec![0.0; nr]; m_iface];
        self.ramp_db_try = vec![vec![0.0; nr]; m_iface];
        self.temp_factors = TemporalFactors::Empty;
        self.temp_sqd_ok = true;

        // Resize bordered energy-window workspaces
        let nw = self.n_win;
        self.ewin_states = vec![EnergyWindowState::default(); nw];
        self.ewin_steps = vec![EnergyWindowStep::default(); nw];
        self.d_psi = vec![0.0; nw * nw];
        self.u_z_tilde = vec![0.0; m_iface * mc * nw];
        self.w_z = vec![0.0; m_iface * mc * nw];
        self.n_e_mat = vec![0.0; nw * nw];
        self.n_e_fac = None;
        self.dpsi_cur = vec![0.0; nw];
        self.dpsi_try = vec![0.0; nw];
        self.r_e_rhs = vec![0.0; nw];
        self.r_e_cor = vec![0.0; nw];
        self.r_e_total = vec![0.0; nw];
        self.tau_ewin = vec![[0.0; 4]; nw];
        self.tau_ewin_try = vec![[0.0; 4]; nw];

        // Build CSR (t * ng + g) -> windows, g -> windows, t -> windows, iface t -> windows
        let total_gt = t_len * ng;
        let mut counts = vec![0usize; total_gt];
        let mut g_counts = vec![0usize; ng];
        let mut t_counts = vec![0usize; t_len];
        let mut if_counts = vec![0usize; m_iface];
        for w in &self.energy_windows {
            g_counts[w.gen_idx] += 1;
            for t in w.t_start..=w.t_end {
                counts[t * ng + w.gen_idx] += 1;
                t_counts[t] += 1;
            }
            if m_iface > 0 {
                let if0 = w.t_start.saturating_sub(1);
                let if1 = w.t_end.min(m_iface - 1);
                for t in if0..=if1 {
                    if_counts[t] += 1;
                }
            }
        }
        self.gt_win_ptr = vec![0usize; total_gt + 1];
        for i in 0..total_gt { self.gt_win_ptr[i + 1] = self.gt_win_ptr[i] + counts[i]; }
        self.gt_win_idx = vec![0usize; self.gt_win_ptr[total_gt]];
        let mut pos = self.gt_win_ptr[..total_gt].to_vec();

        self.gen_win_ptr = vec![0usize; ng + 1];
        for g in 0..ng { self.gen_win_ptr[g + 1] = self.gen_win_ptr[g] + g_counts[g]; }
        self.gen_win_idx = vec![0usize; self.gen_win_ptr[ng]];
        let mut g_pos = self.gen_win_ptr[..ng].to_vec();

        self.t_win_ptr = vec![0usize; t_len + 1];
        for t in 0..t_len { self.t_win_ptr[t + 1] = self.t_win_ptr[t] + t_counts[t]; }
        self.t_win_idx = vec![0usize; self.t_win_ptr[t_len]];
        let mut t_pos = self.t_win_ptr[..t_len].to_vec();

        self.iface_win_ptr = vec![0usize; m_iface + 1];
        for t in 0..m_iface { self.iface_win_ptr[t + 1] = self.iface_win_ptr[t] + if_counts[t]; }
        self.iface_win_idx = vec![0usize; self.iface_win_ptr[m_iface]];
        let mut if_pos = self.iface_win_ptr[..m_iface].to_vec();

        for (wi, w) in self.energy_windows.iter().enumerate() {
            self.gen_win_idx[g_pos[w.gen_idx]] = wi;
            g_pos[w.gen_idx] += 1;
            for t in w.t_start..=w.t_end {
                let slot = t * ng + w.gen_idx;
                self.gt_win_idx[pos[slot]] = wi;
                pos[slot] += 1;
                self.t_win_idx[t_pos[t]] = wi;
                t_pos[t] += 1;
            }
            if m_iface > 0 {
                let if0 = w.t_start.saturating_sub(1);
                let if1 = w.t_end.min(m_iface - 1);
                for t in if0..=if1 {
                    self.iface_win_idx[if_pos[t]] = wi;
                    if_pos[t] += 1;
                }
            }
        }
        self.symbol_dirty = false;
    }

    #[allow(dead_code)]
    pub(crate) fn mem_bytes(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>();
        for ps in &self.periods { bytes += ps.mem_bytes(); }
        for sc in &self.worker_scratches { bytes += sc.mem_bytes(); }
        bytes += (self.d_psi.capacity() + self.u_z_tilde.capacity() + self.w_z.capacity()
            + self.n_e_mat.capacity() + self.dz_cur.capacity() + self.dz_try.capacity()
            + self.h_cor.capacity() + self.h_total.capacity()) * 8;
        for v in &self.sigma_blocks { bytes += v.capacity() * 8; }
        for v in &self.gamma_blocks { bytes += v.capacity() * 8; }
        if let TemporalFactors::Packed(f) = &self.temp_factors { bytes += f.mem_bytes(); }
        bytes += (self.sym.col_diag.capacity() + self.sym.col_row_ptr.capacity()
            + self.sym.row_idx.capacity() + self.sym.sn_rows.capacity() + self.sym.sn_upd.capacity()
            + self.sym.orig_u.capacity() + self.sym.orig_v.capacity() + self.sym.orig_edge_blk.capacity()
            + self.sym.c_path_nodes.capacity() + self.sym.c_path_slot.capacity() + self.sym.k_active_c.capacity()) * 4;
        bytes
    }

    #[allow(dead_code)]
    pub(crate) fn scratch_mem_bytes(&self) -> usize {
        self.worker_scratches.iter().map(|s| s.mem_bytes()).sum()
    }

    #[allow(dead_code)]
    pub(crate) fn total_blocks(&self) -> usize {
        self.sym.total_blocks
    }

    #[allow(dead_code)]
    pub(crate) fn n_coupled_buses(&self) -> usize {
        self.sym.coupled_buses.len()
    }

    fn assemble_period(
        t: usize,
        t_len: usize,
        dt: f64,
        sym: &SpatialSymbol,
        ends: &[[usize; 2]],
        buses_spec: &[[f64; 6]],
        bus_shunts_t: Option<&[[f64; 2]]>,
        lines_spec: &[[f64; 9]],
        gen_spec: &[[f64; 7]],
        gen_bounds_t: Option<&[[f64; 6]]>,
        gen_to_ramp: &[Option<usize>],
        bess_spec: &[BessSpec],
        bus_pq_spec_t: Option<&[BusPqSoftSpec]>,
        thermal_soft_t: Option<&[ThermalSoftSpec]>,
        hvdc_specs: &[HvdcSpec],
        ewin_specs: &[EnergyWindowSpec],
        ewin_states: &[EnergyWindowState],
        gt_win_ptr: &[usize],
        gt_win_idx: &[usize],
        ps: &mut PeriodState,
        load_t: &[[f64; 2]],
        bus_t: &[[f64; 6]],
        gen_t: &[V],
        bess_t: &[[f64; 7]], // [pc, pd, e, gamma, mu_pc, mu_pd, mu_e]
        bess_prev_e: &[f64], // E_{s, t-1} (or e_init for t == 0)
        bess_next_gamma: &[f64], // gamma_{s, t+1} (or 0.0 for t == T-1)
        nu_prev: &[f64],     // nu_{g, t-1} (empty for t == 0)
        nu_cur: &[f64],      // nu_{g, t} (empty for t == T-1)
        ramp_prev: &[RampStep], // RampStep at t-1 (empty for t == 0)
        ramp_cur: &[RampStep],  // RampStep at t (empty for t == T-1)
        reg: f64,
        thermal_cap: f64,
        push: f64,
        target_init: f64,
        target_rhs: f64,
    ) -> (f64, f64, f64) {
        let n = buses_spec.len();
        let m = ends.len();
        let ng = gen_spec.len();
        let ns = bess_spec.len();
        let n_dc = hvdc_specs.len();
        let pf = &mut ps.pf;
        pf.orig_off.fill(ZERO);

        let mut err = 0.0f64;
        let mut angle_viol = 0.0f64;
        let mut eq_stat_res = 0.0f64;

        for i in 0..n {
            let [v, theta, lp, lq, mv, mt] = bus_t[i];
            let [gs0, bs0, vmin, vmax, amin, amax] = buses_spec[i];
            let (gs, bs) = match bus_shunts_t {
                Some(sh) => (sh[i][0], sh[i][1]),
                None => (gs0, bs0),
            };
            let bv = ps.boxes[i][0].linearize(v, vmin, vmax, mv, push, target_init, target_rhs);
            let ba = ps.boxes[i][1].linearize(theta, amin, amax, mt, push, target_init, target_rhs);
            ps.box_step[i] = [bv, ba];
            let dv = 2.0 * (bs * lq - gs * lp);
            let mut diag = ZERO;
            diag[0][0] = reg + bv.slope + dv; diag[1][1] = reg + ba.slope;
            diag[2][2] = -1e-11; diag[3][3] = -1e-11;
            diag[0][2] = -2.0 * gs * v; diag[2][0] = diag[0][2];
            diag[0][3] = 2.0 * bs * v;  diag[3][0] = diag[0][3];
            pf.orig_diag[i] = diag;
            pf.rhs[i] = [-dv * v - bv.base, -ba.base, load_t[i][0] + gs * v * v, load_t[i][1] - bs * v * v];
            ps.stationarity[i] = [dv * v + mv, mt];
            err = max_nan(err, max_nan(normal(v, vmin, vmax, mv), normal(theta, amin, amax, mt)));
        }

        let mut dummy_tsoft = ThermalSoftState::default();
        for e in 0..m {
            let [a, b] = ends[e];
            let ba = bus_t[a]; let bb = bus_t[b];
            let oe = sym.branch_orig[e] as usize;
            let (tspec, tstate) = match thermal_soft_t {
                Some(ts_arr) => (ts_arr[e], &mut ps.line_soft[e]),
                None => (ThermalSoftSpec::default(), &mut dummy_tsoft),
            };
            let (bo, ts, tss) = compute_branch(
                sym.branch_flip[e] != 0,
                ba[0], ba[1], ba[2], ba[3], bb[0], bb[1], bb[2], bb[3],
                &lines_spec[e], ps.thermal_sorted[e], &mut ps.angles[e],
                &mut ps.lines[e], tspec, tstate, reg, push, target_init, target_rhs, thermal_cap,
                &mut pf.orig_off[oe],
            );
            ps.thermal_step[e] = ts;
            if thermal_soft_t.is_some() {
                ps.thermal_soft_step[e] = tss;
            }
            err = max_nan(err, bo.err);
            angle_viol = max_nan(angle_viol, bo.angle_viol);
            eq_stat_res = max_nan(eq_stat_res, bo.soft_stat);
            ps.stationarity[a][0] += bo.stat_a[0]; ps.stationarity[a][1] += bo.stat_a[1];
            ps.stationarity[b][0] += bo.stat_b[0]; ps.stationarity[b][1] += bo.stat_b[1];
            for u in 0..4 { pf.rhs[a][u] += bo.rhs_a[u]; pf.rhs[b][u] += bo.rhs_b[u]; }
            let da = &mut pf.orig_diag[a];
            da[0][0] += bo.diag_a[0]; da[0][1] += bo.diag_a[1]; da[1][0] += bo.diag_a[1]; da[1][1] += bo.diag_a[2];
            da[0][2] += bo.diag_a[3]; da[2][0] += bo.diag_a[3]; da[1][2] += bo.diag_a[4]; da[2][1] += bo.diag_a[4];
            da[0][3] += bo.diag_a[5]; da[3][0] += bo.diag_a[5]; da[1][3] += bo.diag_a[6]; da[3][1] += bo.diag_a[6];
            let db = &mut pf.orig_diag[b];
            db[0][0] += bo.diag_b[0]; db[0][1] += bo.diag_b[1]; db[1][0] += bo.diag_b[1]; db[1][1] += bo.diag_b[2];
            db[0][2] += bo.diag_b[3]; db[2][0] += bo.diag_b[3]; db[1][2] += bo.diag_b[4]; db[2][1] += bo.diag_b[4];
            db[0][3] += bo.diag_b[5]; db[3][0] += bo.diag_b[5]; db[1][3] += bo.diag_b[6]; db[3][1] += bo.diag_b[6];
        }

        for (i, stat) in ps.stationarity.iter().enumerate() {
            let st_max = max_nan(stat[0].abs(), stat[1].abs());
            err = max_nan(err, st_max);
            eq_stat_res = max_nan(eq_stat_res, st_max);
            pf.rhs[i][2] = -pf.rhs[i][2];
            pf.rhs[i][3] = -pf.rhs[i][3];
        }

        // Generators (with exact zero-cancellation +2w ramp split & optional energy-window shadow price)
        for (g, x) in gen_t.iter().enumerate() {
            let spec = gen_spec[g];
            let i = spec[0] as usize;
            let (pmin, pmax, qmin, qmax, c2_raw, c1_raw) = match gen_bounds_t {
                Some(gb) => {
                    let r = gb[g];
                    (r[0], r[1], r[2], r[3], r[4], r[5])
                }
                None => (spec[1], spec[2], spec[3], spec[4], spec[5], spec[6]),
            };
            let (ramp_term, w_local, q_diff) = match gen_to_ramp[g] {
                Some(rg) => {
                    let prev_nu = if t > 0 { nu_prev[rg] } else { 0.0 };
                    let cur_nu = if t + 1 < t_len { nu_cur[rg] } else { 0.0 };
                    let wp = if t > 0 && rg < ramp_prev.len() { ramp_prev[rg].w } else { 0.0 };
                    let wc = if t + 1 < t_len && rg < ramp_cur.len() { ramp_cur[rg].w } else { 0.0 };
                    let qp = if t > 0 && rg < ramp_prev.len() { ramp_prev[rg].q } else { 0.0 };
                    let qc = if t + 1 < t_len && rg < ramp_cur.len() { ramp_cur[rg].q } else { 0.0 };
                    (prev_nu - cur_nu, 2.0 * (wc + wp), qc - qp)
                }
                None => (0.0, 0.0, 0.0),
            };
            let mut ewin_psi_sum = 0.0;
            if !ewin_specs.is_empty() && !gt_win_ptr.is_empty() {
                let slot = t * ng + g;
                for &wi in &gt_win_idx[gt_win_ptr[slot]..gt_win_ptr[slot + 1]] {
                    let es = &ewin_states[wi];
                    ewin_psi_sum += dt * (es.ub.psi - es.lb.psi);
                }
            }
            for u in 0..2 {
                let (lo, hi) = if u == 0 { (pmin, pmax) } else { (qmin, qmax) };
                let bound = ps.generators[g][u].linearize(x[u], lo, hi, x[u + 2], push, target_init, target_rhs);
                let (c2, c1) = if u == 0 { (2.0 * c2_raw * dt, c1_raw * dt) } else { (0.0, 0.0) };
                let grad = c2 * x[u] + c1 + bus_t[i][2 + u] + if u == 0 { ramp_term + ewin_psi_sum } else { 0.0 };
                let gstat = (grad + x[u + 2]).abs();
                err = max_nan(err, max_nan(normal(x[u], lo, hi, x[u + 2]), gstat));
                eq_stat_res = max_nan(eq_stat_res, gstat);
                let d_base = c2 + reg + bound.slope;
                let inv = (d_base + if u == 0 { w_local } else { 0.0 }).recip();
                let r = (-(grad + bound.base) + if u == 0 { q_diff } else { 0.0 }) * inv;
                ps.gen_step[g][u] = GeneratorStep { r, inv, d_base, bound };
                pf.rhs[i][u + 2] += x[u];
                pf.orig_diag[i][u + 2][u + 2] -= inv;
            }
        }

        // Elastic bus P/Q mismatch slacks (eliminated locally into orig_diag[i][2..4, 2..4])
        let mut bpq_r_rhs: Vec<[f64; 2]> = Vec::new();
        if let Some(bpq_arr) = bus_pq_spec_t {
            bpq_r_rhs.resize(n, [0.0; 2]);
            for i in 0..n {
                let sp = bpq_arr[i];
                let st = &mut ps.bus_pq_soft[i];
                let mut step_i = BusPqSoftStep::default();
                if sp.p.enabled {
                    let lp = bus_t[i][2];
                    let (ps_pos, rp_pos, ep, sp_st) = linearize_bus_pq_side(
                        &mut st.p.pos, sp.p, 1.0, lp, reg, push, target_init, target_rhs,
                    );
                    let (ps_neg, rp_neg, en, sn_st) = linearize_bus_pq_side(
                        &mut st.p.neg, sp.p, -1.0, lp, reg, push, target_init, target_rhs,
                    );
                    err = max_nan(err, max_nan(ep, en));
                    eq_stat_res = max_nan(eq_stat_res, max_nan(sp_st, sn_st));
                    step_i.p = BusPqChanStep { pos: ps_pos, neg: ps_neg };
                    pf.rhs[i][2] += (st.p.pos.s1 + st.p.pos.s2) - (st.p.neg.s1 + st.p.neg.s2);
                    pf.orig_diag[i][2][2] -= ps_pos.h1 + ps_pos.h2 + ps_neg.h1 + ps_neg.h2;
                    bpq_r_rhs[i][0] = rp_pos - rp_neg;
                }
                if sp.q.enabled {
                    let lq = bus_t[i][3];
                    let (qs_pos, rq_pos, ep, sp_st) = linearize_bus_pq_side(
                        &mut st.q.pos, sp.q, 1.0, lq, reg, push, target_init, target_rhs,
                    );
                    let (qs_neg, rq_neg, en, sn_st) = linearize_bus_pq_side(
                        &mut st.q.neg, sp.q, -1.0, lq, reg, push, target_init, target_rhs,
                    );
                    err = max_nan(err, max_nan(ep, en));
                    eq_stat_res = max_nan(eq_stat_res, max_nan(sp_st, sn_st));
                    step_i.q = BusPqChanStep { pos: qs_pos, neg: qs_neg };
                    pf.rhs[i][3] += (st.q.pos.s1 + st.q.pos.s2) - (st.q.neg.s1 + st.q.neg.s2);
                    pf.orig_diag[i][3][3] -= qs_pos.h1 + qs_pos.h2 + qs_neg.h1 + qs_neg.h2;
                    bpq_r_rhs[i][1] = rq_pos - rq_neg;
                }
                ps.bus_pq_step[i] = step_i;
            }
        }

        // Native HVDC links at period t
        for d in 0..n_dc {
            let sp = &hvdc_specs[d];
            let fr = sp.f_bus;
            let to = sp.t_bus;
            let oe = sym.dc_orig[d] as usize;
            let dc_flip = sym.dc_flip[d] != 0;
            let (hs, e_dc, st_dc) = assemble_hvdc_link(
                sp, dt, oe, dc_flip,
                bus_t[fr][2], bus_t[fr][3], bus_t[to][2], bus_t[to][3],
                &mut ps.hvdc[d], reg, push, target_init, target_rhs,
                &mut pf.orig_diag, &mut pf.orig_off, &mut pf.rhs,
            );
            ps.hvdc_step[d] = hs;
            err = max_nan(err, e_dc);
            eq_stat_res = max_nan(eq_stat_res, st_dc);
        }

        // BESS storage units at period t
        for s in 0..ns {
            let sp = bess_spec[s];
            let i = sp.bus;
            let [pc, pd, e_soc, gamma, mu_pc, mu_pd, mu_e] = bess_t[s];
            let e_prev = bess_prev_e[s];
            let gamma_next = if t + 1 < t_len { bess_next_gamma[s] } else { 0.0 };
            let e_lo = if t + 1 == t_len { sp.e_final_min } else { sp.e_min };
            let e_hi = sp.e_max;

            let bc = ps.bess_pc_pair[s].linearize(pc, 0.0, sp.pc_max, mu_pc, push, target_init, target_rhs);
            let bd = ps.bess_pd_pair[s].linearize(pd, 0.0, sp.pd_max, mu_pd, push, target_init, target_rhs);
            let be = ps.bess_e_pair[s].linearize(e_soc, e_lo, e_hi, mu_e, push, target_init, target_rhs);

            let lp = bus_t[i][2];
            let grad_c = dt * (2.0 * sp.c2 * pc + sp.c1) - lp - dt * sp.eta_c * gamma;
            let grad_d = dt * (2.0 * sp.c2 * pd + sp.c1) + lp + (dt / sp.eta_d) * gamma;
            let grad_e = gamma - gamma_next;
            let g_soc = e_soc - e_prev - dt * (sp.eta_c * pc - pd / sp.eta_d);

            let st_c = (grad_c + mu_pc).abs();
            let st_d = (grad_d + mu_pd).abs();
            let st_e = (grad_e + mu_e).abs();
            let soc_res = g_soc.abs();
            err = max_nan(err, max_nan(normal(pc, 0.0, sp.pc_max, mu_pc), st_c));
            err = max_nan(err, max_nan(normal(pd, 0.0, sp.pd_max, mu_pd), st_d));
            err = max_nan(err, max_nan(normal(e_soc, e_lo, e_hi, mu_e), st_e));
            err = max_nan(err, soc_res);
            eq_stat_res = max_nan(eq_stat_res, max_nan(max_nan(st_c, st_d), max_nan(st_e, soc_res)));

            let dc = 2.0 * sp.c2 * dt + reg + bc.slope;
            let dd = 2.0 * sp.c2 * dt + reg + bd.slope;
            let d_e = reg + be.slope;
            let inv_c = dc.recip();
            let inv_d = dd.recip();
            let rc = -(grad_c + bc.base) * inv_c;
            let rd = -(grad_d + bd.base) * inv_d;
            let r_e = -(grad_e + be.base);
            let r_soc = -g_soc + dt * sp.eta_c * rc - (dt / sp.eta_d) * rd;

            let alpha = dt * (sp.eta_c * inv_c + inv_d / sp.eta_d);
            let beta = dt * dt * (sp.eta_c * sp.eta_c * inv_c + inv_d / (sp.eta_d * sp.eta_d)) + 1e-11;

            let (beta_eff, r_eff) = if t + 1 == t_len {
                let inv_de = d_e.recip();
                (beta + inv_de, r_soc - r_e * inv_de)
            } else {
                (beta, r_soc)
            };

            ps.bess_step[s] = BessStep {
                rc, inv_c, bc,
                rd, inv_d, bd,
                r_soc, alpha, beta, beta_eff, r_eff,
                d_e, r_e, be,
            };

            // Bus active power balance gets net injection +(pd - pc)
            pf.rhs[i][2] += pd - pc;
            // Diagonal contribution to K_t[i][2][2]
            let diag_add = (inv_d + inv_c) - (alpha * alpha) / beta_eff;
            pf.orig_diag[i][2][2] -= diag_add;
        }

        for row in &mut pf.rhs {
            let pb_max = max_nan(row[2].abs(), row[3].abs());
            err = max_nan(err, pb_max);
            eq_stat_res = max_nan(eq_stat_res, pb_max);
            row[2] = -row[2];
            row[3] = -row[3];
        }
        for (g, step) in ps.gen_step.iter().enumerate() {
            let i = gen_spec[g][0] as usize;
            for u in 0..2 { pf.rhs[i][u + 2] -= step[u].r; }
        }
        if !bpq_r_rhs.is_empty() {
            for i in 0..n {
                pf.rhs[i][2] -= bpq_r_rhs[i][0];
                pf.rhs[i][3] -= bpq_r_rhs[i][1];
            }
        }
        for d in 0..n_dc {
            let sp = &hvdc_specs[d];
            let hs = ps.hvdc_step[d];
            if !sp.has_loss && !sp.has_s_fr && !sp.has_s_to {
                pf.rhs[sp.f_bus][2] += hs.rhs3_0[0];
                pf.rhs[sp.t_bus][2] -= hs.rhs3_0[0];
                pf.rhs[sp.f_bus][3] += hs.rhs3_0[1];
                pf.rhs[sp.t_bus][3] += hs.rhs3_0[2];
            } else if !sp.has_loss {
                pf.rhs[sp.f_bus][2] += hs.r_p0;
                pf.rhs[sp.t_bus][2] -= hs.r_p0;
                pf.rhs[sp.f_bus][3] += hs.r_qfr0;
                pf.rhs[sp.t_bus][3] += hs.r_qto0;
            } else {
                pf.rhs[sp.f_bus][2] += hs.rhs3_0[0];
                pf.rhs[sp.t_bus][2] += hs.rhs3_0[1];
                pf.rhs[sp.f_bus][3] += hs.rhs3_0[2];
                pf.rhs[sp.t_bus][3] += hs.r_p0;
            }
        }
        for s in 0..ns {
            let i = bess_spec[s].bus;
            let bs = ps.bess_step[s];
            pf.rhs[i][2] -= (bs.rd - bs.rc) + (bs.alpha / bs.beta_eff) * bs.r_eff;
        }
        (err, angle_viol, eq_stat_res)
    }

    fn assemble_all(
        &mut self,
        load: &[[f64; 2]],
        bus: &[[f64; 6]],
        gen: &[V],
        bess_state: &[[f64; 7]],
        nu_ramp: &[f64],
        reg: f64,
        thermal_cap: f64,
        target_rhs: f64,
    ) -> (f64, f64, f64) {
        let t_len = self.t_len;
        let nb = self.buses.len();
        let ne = self.ends.len();
        let ng = self.gen.len();
        let ns = self.bess.len();
        let nr = self.n_ramp;
        let nw = self.n_win;
        let push = self.path_push;
        let target_init = self.path_target;

        let m_iface = t_len.saturating_sub(1);
        let mut err = 0.0f64;
        let mut angle_viol = 0.0f64;
        let mut eq_stat_res = 0.0f64;

        // 0. Linearize ramp barriers first so exact +2w_t split enters local generator diagonals
        for t in 0..m_iface {
            for rg in 0..nr {
                let g = self.ramp_gens[rg];
                let (rd_lim, ru_lim) = match &self.ramp_dn_up {
                    Some(rdu) => {
                        let r = rdu[t * ng + g];
                        (r[0], r[1])
                    }
                    None => {
                        let rlim = self.ramp_limits[rg];
                        (rlim, rlim)
                    }
                };
                let lo_r = if rd_lim.is_finite() { -rd_lim } else { f64::NEG_INFINITY };
                let hi_r = if ru_lim.is_finite() { ru_lim } else { f64::INFINITY };
                let dp_cur = gen[(t + 1) * ng + g][0] - gen[t * ng + g][0];
                let nu = nu_ramp[t * nr + rg];
                let b_ramp = self.ramp_pairs[t][rg].linearize(dp_cur, lo_r, hi_r, nu, push, target_init, target_rhs);
                err = max_nan(err, normal(dp_cur, lo_r, hi_r, nu));
                let w = b_ramp.slope.max(1e-30);
                self.ramp_steps[t][rg] = RampStep { w, sqrt_w: w.sqrt(), q: b_ramp.base - nu };
            }
        }

        // 0b. Linearize multi-interval energy windows before parallel period assembly
        for wi in 0..nw {
            let ws = self.energy_windows[wi];
            let mut e_act = 0.0;
            for t in ws.t_start..=ws.t_end {
                e_act += self.dt_t[t] * gen[t * ng + ws.gen_idx][0];
            }
            let st = &mut self.ewin_states[wi];
            st.e_actual = e_act;
            let mut step = EnergyWindowStep::default();
            let mut db_ub_rhs = 0.0;
            let mut db_lb_rhs = 0.0;
            if ws.e_max.is_finite() {
                let (om, den, hinv, g0, db0, dbr, e_u, s_u) = linearize_ewin_side(
                    &mut st.ub, ws.e_max - e_act, ws.c_e_ub, reg, push, target_init, target_rhs,
                );
                step.omega_ub = om; step.d_ub = den; step.h_eub_inv = hinv; step.g_eub_0 = g0; step.db_ub_0 = db0;
                db_ub_rhs = dbr;
                err = max_nan(err, e_u);
                eq_stat_res = max_nan(eq_stat_res, s_u);
                if push > 0.0 { st.ub.psi = st.ub.int_bound.z; }
            }
            if ws.e_min.is_finite() {
                let (om, den, hinv, g0, db0, dbr, e_l, s_l) = linearize_ewin_side(
                    &mut st.lb, e_act - ws.e_min, ws.c_e_lb, reg, push, target_init, target_rhs,
                );
                step.omega_lb = om; step.d_lb = den; step.h_elb_inv = hinv; step.g_elb_0 = g0; step.db_lb_0 = db0;
                db_lb_rhs = dbr;
                err = max_nan(err, e_l);
                eq_stat_res = max_nan(eq_stat_res, s_l);
                if push > 0.0 { st.lb.psi = st.lb.int_bound.z; }
            }
            let omega = step.omega_ub + step.omega_lb;
            if omega > 0.0 {
                step.active = true;
                step.omega = omega;
                step.kappa = omega.recip();
                step.r_e_raw = -step.kappa * (db_ub_rhs - db_lb_rhs);
            } else {
                step.active = false;
                step.omega = 1.0;
                step.kappa = 1.0;
                step.r_e_raw = 0.0;
            }
            self.ewin_steps[wi] = step;
        }

        // 1. Parallel spatial + local BESS/BusPQ/ThermalSoft/HVDC assembly across all T periods
        let mut per_err = vec![(0.0f64, 0.0f64, 0.0f64); t_len];
        let periods_ptr = self.periods.as_mut_ptr() as usize;
        let per_err_ptr = per_err.as_mut_ptr() as usize;
        let sym = &self.sym;
        let ends = &self.ends;
        let buses_spec = &self.buses;
        let lines_spec_all = &self.lines;
        let lines_period_ref = self.lines_period.as_deref();
        let bus_shunts_ref = self.bus_period_shunts.as_deref();
        let gen_spec = &self.gen;
        let gen_bounds_ref = self.gen_period_bounds.as_deref();
        let gen_to_ramp = &self.gen_to_ramp;
        let bess_spec = &self.bess;
        let dt_t_ref = &self.dt_t;
        let bus_pq_all = if self.has_soft_pq { Some(self.bus_pq_soft_spec.as_slice()) } else { None };
        let th_soft_all = if self.has_soft_thermal { Some(self.thermal_soft_spec.as_slice()) } else { None };
        let hvdc_specs_ref = &self.hvdc_specs;
        let ewin_specs_ref = &self.energy_windows;
        let ewin_states_ref = &self.ewin_states;
        let gt_win_ptr_ref = &self.gt_win_ptr;
        let gt_win_idx_ref = &self.gt_win_idx;
        let ramp_steps_ref = &self.ramp_steps;

        let run_one = |t: usize| {
            let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
            let load_t = &load[t * nb..(t + 1) * nb];
            let bus_t = &bus[t * nb..(t + 1) * nb];
            let gen_t = &gen[t * ng..(t + 1) * ng];
            let bess_t = &bess_state[t * ns..(t + 1) * ns];
            let mut prev_e = vec![0.0; ns];
            let mut next_g = vec![0.0; ns];
            for s in 0..ns {
                prev_e[s] = if t == 0 { bess_spec[s].e_init } else { bess_state[(t - 1) * ns + s][2] };
                next_g[s] = if t + 1 < t_len { bess_state[(t + 1) * ns + s][3] } else { 0.0 };
            }
            let nu_prev = if t > 0 { &nu_ramp[(t - 1) * nr..t * nr] } else { &[] };
            let nu_cur = if t + 1 < t_len { &nu_ramp[t * nr..(t + 1) * nr] } else { &[] };
            let r_prev = if t > 0 { ramp_steps_ref[t - 1].as_slice() } else { &[] };
            let r_cur = if t + 1 < t_len { ramp_steps_ref[t].as_slice() } else { &[] };
            let lines_t = match lines_period_ref {
                Some(lp) => &lp[t * ne..(t + 1) * ne],
                None => lines_spec_all.as_slice(),
            };
            let sh_t = bus_shunts_ref.map(|s| &s[t * nb..(t + 1) * nb]);
            let gb_t = gen_bounds_ref.map(|gb| &gb[t * ng..(t + 1) * ng]);
            let bpq_t = bus_pq_all.map(|a| &a[t * nb..(t + 1) * nb]);
            let ths_t = th_soft_all.map(|a| &a[t * ne..(t + 1) * ne]);
            let res = Self::assemble_period(
                t, t_len, dt_t_ref[t], sym, ends, buses_spec, sh_t, lines_t, gen_spec, gb_t,
                gen_to_ramp, bess_spec, bpq_t, ths_t, hvdc_specs_ref,
                ewin_specs_ref, ewin_states_ref, gt_win_ptr_ref, gt_win_idx_ref,
                ps, load_t, bus_t, gen_t, bess_t, &prev_e, &next_g, nu_prev, nu_cur, r_prev, r_cur,
                reg, thermal_cap, push, target_init, target_rhs,
            );
            unsafe { *(per_err_ptr as *mut (f64, f64, f64)).add(t) = res; }
        };

        if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 2_000 { get_pool(self.n_threads) } else { None } {
            pool.run_chunks(t_len, self.n_threads, run_one);
        } else {
            for t in 0..t_len { run_one(t); }
        }

        for &(e, a, r) in &per_err {
            err = max_nan(err, e);
            angle_viol = max_nan(angle_viol, a);
            eq_stat_res = max_nan(eq_stat_res, r);
        }

        // 2. Assemble zero-cancellation SPD inter-temporal interface coefficients (ramps + BESS)
        for t in 0..m_iface {
            for rg in 0..nr {
                let g = self.ramp_gens[rg];
                let rs = self.ramp_steps[t][rg];
                let gs_t = self.periods[t].gen_step[g][0];
                let gs_tp1 = self.periods[t + 1].gen_step[g][0];
                let w_prev_t = if t > 0 { self.ramp_steps[t - 1][rg].w } else { 0.0 };
                let w_next_tp1 = if t + 1 < m_iface { self.ramp_steps[t + 1][rg].w } else { 0.0 };

                self.u_coeff[t][rg] = rs.sqrt_w * gs_t.inv;
                self.v_coeff[t][rg] = rs.sqrt_w * gs_tp1.inv;
                // Exact cancellation-free 1 - w_t*(inv_t + inv_{t+1}) > 0:
                self.d_diag[t][rg] = 0.5 * (gs_t.d_base + 2.0 * w_prev_t) * gs_t.inv
                    + 0.5 * (gs_tp1.d_base + 2.0 * w_next_tp1) * gs_tp1.inv;
                self.h_rhs[t][rg] = rs.sqrt_w * (gs_t.r + gs_tp1.r);
            }
            for s in 0..ns {
                let j = nr + s;
                let bs_t = self.periods[t].bess_step[s];
                let bs_tp1 = self.periods[t + 1].bess_step[s];
                let inv_bt = bs_t.beta.recip();
                let inv_btp1 = bs_tp1.beta_eff.recip();

                self.u_coeff[t][j] = -bs_t.alpha * inv_bt;
                self.v_coeff[t][j] = bs_tp1.alpha * inv_btp1;
                self.d_diag[t][j] = bs_t.d_e + inv_bt + inv_btp1;
                self.h_rhs[t][j] = bs_t.r_e + inv_bt * bs_t.r_soc - inv_btp1 * bs_tp1.r_eff;
            }
        }

        // Off-diagonal temporal coupling E_{t} (row t, col t-1, for t = 1..M-1)
        for t in 1..m_iface {
            for rg in 0..nr {
                let g = self.ramp_gens[rg];
                let inv_t = self.periods[t].gen_step[g][0].inv;
                self.e_diag[t - 1][rg] = -self.ramp_steps[t][rg].sqrt_w * self.ramp_steps[t - 1][rg].sqrt_w * inv_t;
            }
            for s in 0..ns {
                let j = nr + s;
                self.e_diag[t - 1][j] = -self.periods[t].bess_step[s].beta.recip();
            }
        }

        // 3. Assemble bordered energy-window D_psi and raw RHS r_e_rhs in O(nw) via gen_win CSR
        if nw > 0 {
            self.d_psi.fill(0.0);
            for wi in 0..nw {
                let ws = self.energy_windows[wi];
                let st = self.ewin_steps[wi];
                let mut r_sum = 0.0;
                for t in ws.t_start..=ws.t_end {
                    let dt = self.dt_t[t];
                    r_sum += dt * self.periods[t].gen_step[ws.gen_idx][0].r;
                }
                self.r_e_rhs[wi] = st.r_e_raw - r_sum;
                self.d_psi[wi * nw + wi] = st.kappa;
                let gs = self.gen_win_ptr[ws.gen_idx];
                let ge = self.gen_win_ptr[ws.gen_idx + 1];
                for &wj in &self.gen_win_idx[gs..ge] {
                    if wj > wi { break; }
                    let wsj = self.energy_windows[wj];
                    let t0 = ws.t_start.max(wsj.t_start);
                    let t1 = ws.t_end.min(wsj.t_end);
                    if t0 <= t1 {
                        let mut acc = 0.0;
                        for t in t0..=t1 {
                            let dt = self.dt_t[t];
                            acc += self.periods[t].gen_step[ws.gen_idx][0].inv * dt * dt;
                        }
                        self.d_psi[wi * nw + wj] += acc;
                        if wj < wi {
                            self.d_psi[wj * nw + wi] = self.d_psi[wi * nw + wj];
                        }
                    }
                }
            }
        }

        (err, angle_viol, eq_stat_res)
    }

    /// Factor all T spatial 4x4 LDL^T matrices in parallel, extract exact active-bus Schur G_t,
    /// assemble and factor the exact block-tridiagonal temporal Schur complement S (and optional
    /// bordered energy-window SPD Schur complement N_E), and solve for (dx_cur, dz_cur, dpsi_cur).
    fn factor_and_solve_coupled<const INERTIA_MODE: u8>(
        &mut self,
        check_res: bool,
        require_inertia: bool,
        t_sp_fac: &mut f64,
        t_schur_g: &mut f64,
        t_tmp_fac: &mut f64,
        prof: bool,
    ) -> Option<(usize, usize)> {
        let t_len = self.t_len;
        let nb = self.buses.len();
        let m_iface = t_len.saturating_sub(1);
        let mc = self.m_c;
        let nw = self.n_win;
        let nc = self.sym.coupled_buses.len();
        let has_tridiag = mc > 0 && m_iface > 0;
        let has_ewin = nw > 0;

        // 1. Parallel spatial LDL^T + fused y_t^(0) across all T periods using per-worker scratch
        let ts_a = if prof { Some(std::time::Instant::now()) } else { None };
        let failed = AtomicBool::new(false);
        let periods_ptr = self.periods.as_mut_ptr() as usize;
        let scratches_ptr = self.worker_scratches.as_mut_ptr() as usize;
        let n_sc = self.worker_scratches.len();
        let sym = &self.sym;
        let fac_one = |tid: usize, t: usize| {
            if failed.load(Ordering::Relaxed) { return; }
            debug_assert!(tid < n_sc);
            let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
            let sc = unsafe { &mut *(scratches_ptr as *mut PeriodScratch).add(tid) };
            if ps.pf.factor_and_solve_spatial::<INERTIA_MODE>(sym, sc, check_res).is_none() {
                failed.store(true, Ordering::Release);
            }
        };
        if let Some(pool) = if self.n_threads > 1 && t_len >= 2 { get_pool(self.n_threads) } else { None } {
            pool.run_chunks_tid(t_len, n_sc, fac_one);
        } else {
            for t in 0..t_len { fac_one(0, t); }
        }
        if let Some(t) = ts_a { *t_sp_fac += t.elapsed().as_secs_f64() * 1000.0; }
        if failed.load(Ordering::Acquire) { return None; }

        let mut total_neg = 0usize;
        let mut total_shifts = 0usize;
        for ps in &self.periods {
            total_neg += ps.pf.negative;
            total_shifts += ps.pf.local_shifts;
        }
        // A rejected spatial inertia cannot be repaired by an SPD temporal
        // Schur complement. Skip both Schur phases on a regularization retry.
        if require_inertia && total_neg != 2 * nb * t_len {
            self.temp_sqd_ok = false;
            return Some((total_neg, total_shifts));
        }
        let ts_g = if prof { Some(std::time::Instant::now()) } else { None };
        if has_tridiag || has_ewin {
            let sg_one = |tid: usize, t: usize| {
                debug_assert!(tid < n_sc);
                let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
                let sc = unsafe { &mut *(scratches_ptr as *mut PeriodScratch).add(tid) };
                ps.pf.compute_schur_g(sym, sc);
            };
            if let Some(pool) = if self.n_threads > 1 && t_len >= 2 { get_pool(self.n_threads) } else { None } {
                pool.run_chunks_tid(t_len, n_sc, sg_one);
            } else {
                for t in 0..t_len { sg_one(0, t); }
            }
        }
        if let Some(t) = ts_g { *t_schur_g += t.elapsed().as_secs_f64() * 1000.0; }

        if !has_tridiag && !has_ewin {
            for ps in &mut self.periods {
                ps.dx_cur.copy_from_slice(&ps.pf.rhs);
            }
            self.temp_factors = TemporalFactors::Empty;
            self.n_e_fac = None;
            self.temp_sqd_ok = true;
            return Some((total_neg, total_shifts));
        }

        let ts_t = if prof { Some(std::time::Instant::now()) } else { None };
        let mut sqd_all_ok = true;

        if has_tridiag {
            // 2. Parallel assembly of block-tridiagonal Schur complement Sigma_t and Gamma_t
            let sig_ptr = self.sigma_blocks.as_mut_ptr() as usize;
            let gam_ptr = self.gamma_blocks.as_mut_ptr() as usize;
            let periods_ref = &self.periods;
            let u_ref = &self.u_coeff;
            let v_ref = &self.v_coeff;
            let d_ref = &self.d_diag;
            let e_ref = &self.e_diag;
            let icb = &self.iface_cbus;

            let build_sigma = |t: usize| {
                let sig = unsafe { &mut *(sig_ptr as *mut Vec<f64>).add(t) };
                let gt = &periods_ref[t].pf.g_mat;
                let gtp1 = &periods_ref[t + 1].pf.g_mat;
                let ut = &u_ref[t];
                let vtp1 = &v_ref[t];
                let dt_diag = &d_ref[t];
                for j in 0..mc {
                    let cbj = icb[j] * nc;
                    let uj = ut[j];
                    let vj = vtp1[j];
                    let row_off = j * mc;
                    for k in 0..=j {
                        let cbk = icb[k];
                        let mut val = -(uj * ut[k] * gt[cbj + cbk] + vj * vtp1[k] * gtp1[cbj + cbk]);
                        if j == k { val += dt_diag[j]; }
                        sig[row_off + k] = val;
                        sig[k * mc + j] = val;
                    }
                }
                if t >= 1 {
                    let gam = unsafe { &mut *(gam_ptr as *mut Vec<f64>).add(t - 1) };
                    let vt = &v_ref[t - 1];
                    let et_diag = &e_ref[t - 1];
                    for j in 0..mc {
                        let cbj = icb[j] * nc;
                        let uj = ut[j];
                        let row_off = j * mc;
                        for k in 0..mc {
                            let cbk = icb[k];
                            let mut val = -(uj * vt[k] * gt[cbj + cbk]);
                            if j == k { val += et_diag[j]; }
                            gam[row_off + k] = val;
                        }
                    }
                }
            };
            if let Some(pool) = if self.n_threads > 1 && m_iface >= 4 && mc >= 32 { get_pool(self.n_threads) } else { None } {
                pool.run_chunks(m_iface, self.n_threads, build_sigma);
            } else {
                for t in 0..m_iface { build_sigma(t); }
            }

            // 3. Factor block-tridiagonal SPD S
            let sqd_ok = self.temp_factors.refactor_spd(
                mc, &self.sigma_blocks, &self.gamma_blocks, self.n_threads, require_inertia, nw,
            )?;
            if !sqd_ok && require_inertia {
                self.temp_sqd_ok = false;
                if let Some(t) = ts_t { *t_tmp_fac += t.elapsed().as_secs_f64() * 1000.0; }
                return Some((total_neg, total_shifts));
            }
            sqd_all_ok &= sqd_ok;

            // 4a. Solve unbordered S dz0 = h_tilde
            for t in 0..m_iface {
                let y_t = &self.periods[t].pf.rhs;
                let y_tp1 = &self.periods[t + 1].pf.rhs;
                let base = t * mc;
                for j in 0..mc {
                    let b = self.iface_bus[j];
                    self.dz_cur[base + j] = self.h_rhs[t][j]
                        - self.u_coeff[t][j] * y_t[b][2]
                        - self.v_coeff[t][j] * y_tp1[b][2];
                }
            }
            self.temp_factors.solve(&mut self.dz_cur, self.n_threads);
        } else {
            self.temp_factors = TemporalFactors::Empty;
        }

        // 4b. Bordered energy-window SPD Schur complement N_E (zero extra spatial backsolves!)
        if has_ewin {
            self.n_e_mat.copy_from_slice(&self.d_psi);
            // Add spatial part U_y^T A^{-1} U_y directly from G_t in parallel across rows wi
            {
                let ne_ptr = self.n_e_mat.as_mut_ptr() as usize;
                let periods_ref = &self.periods;
                let ewin_ref = &self.energy_windows;
                let dt_ref = &self.dt_t;
                let t_wptr = &self.t_win_ptr;
                let t_widx = &self.t_win_idx;
                let row_fn = |_tid: usize, wi: usize| {
                    let wsi = ewin_ref[wi];
                    let row = unsafe { slice::from_raw_parts_mut((ne_ptr as *mut f64).add(wi * nw), wi + 1) };
                    let cbi = wsi.cbus * nc;
                    for t in wsi.t_start..=wsi.t_end {
                        let gt = &periods_ref[t].pf.g_mat;
                        let dt = dt_ref[t];
                        let ci = periods_ref[t].gen_step[wsi.gen_idx][0].inv * dt;
                        let ps_t = &periods_ref[t];
                        for &wj in &t_widx[t_wptr[t]..t_wptr[t + 1]] {
                            if wj > wi { break; }
                            let wsj = ewin_ref[wj];
                            let cj = ps_t.gen_step[wsj.gen_idx][0].inv * dt;
                            row[wj] += ci * cj * gt[cbi + wsj.cbus];
                        }
                    }
                };
                if let Some(pool) = if self.n_threads > 1 && nw >= 16 { get_pool(self.n_threads) } else { None } {
                    pool.run_dynamic_tid(nw, self.n_threads, row_fn);
                } else {
                    for wi in 0..nw { row_fn(0, wi); }
                }
            }
            for wi in 0..nw {
                for wj in 0..wi {
                    self.n_e_mat[wj * nw + wi] = self.n_e_mat[wi * nw + wj];
                }
            }

            if has_tridiag {
                // Parallel build U_z_tilde = U_z - B^T A^{-1} U_y into self.u_z_tilde ([m_iface][mc][nw])
                // iterating ONLY over windows active at t or t+1 (via iface_win CSR)
                self.u_z_tilde.fill(0.0);
                let blk = mc * nw;
                {
                    let uz_ptr = self.u_z_tilde.as_mut_ptr() as usize;
                    let periods_ref = &self.periods;
                    let dt_ref = &self.dt_t;
                    let icb = &self.iface_cbus;
                    let u_ref = &self.u_coeff;
                    let v_ref = &self.v_coeff;
                    let ewin_ref = &self.energy_windows;
                    let ramp_gens_ref = &self.ramp_gens;
                    let ramp_steps_ref = &self.ramp_steps;
                    let if_wptr = &self.iface_win_ptr;
                    let if_widx = &self.iface_win_idx;
                    let nr = self.n_ramp;
                    let build_uz = |t: usize| {
                        let gt = &periods_ref[t].pf.g_mat;
                        let gtp1 = &periods_ref[t + 1].pf.g_mat;
                        let dt_t = dt_ref[t];
                        let dt_tp1 = dt_ref[t + 1];
                        let active_w = &if_widx[if_wptr[t]..if_wptr[t + 1]];
                        if active_w.is_empty() { return; }
                        let uz_t = unsafe { slice::from_raw_parts_mut((uz_ptr as *mut f64).add(t * blk), blk) };
                        for j in 0..mc {
                            let cbj = icb[j] * nc;
                            let uj = u_ref[t][j];
                            let vj = v_ref[t][j];
                            let row_off = j * nw;
                            let g_j = if j < nr { Some((ramp_gens_ref[j], ramp_steps_ref[t][j].sqrt_w)) } else { None };
                            for &w in active_w {
                                let ws = ewin_ref[w];
                                let in_t = t >= ws.t_start && t <= ws.t_end;
                                let in_tp1 = t + 1 >= ws.t_start && t + 1 <= ws.t_end;
                                let mut val = 0.0;
                                if in_t {
                                    let coeff_t = periods_ref[t].gen_step[ws.gen_idx][0].inv * dt_t;
                                    val += uj * coeff_t * gt[cbj + ws.cbus];
                                    if let Some((rg_g, sw)) = g_j {
                                        if rg_g == ws.gen_idx { val += sw * coeff_t; }
                                    }
                                }
                                if in_tp1 {
                                    let coeff_tp1 = periods_ref[t + 1].gen_step[ws.gen_idx][0].inv * dt_tp1;
                                    val += vj * coeff_tp1 * gtp1[cbj + ws.cbus];
                                    if let Some((rg_g, sw)) = g_j {
                                        if rg_g == ws.gen_idx { val += sw * coeff_tp1; }
                                    }
                                }
                                uz_t[row_off + w] = val;
                            }
                        }
                    };
                    if let Some(pool) = if self.n_threads > 1 && m_iface >= 2 && mc * nw >= 1024 { get_pool(self.n_threads) } else { None } {
                        pool.run_chunks(m_iface, self.n_threads, build_uz);
                    } else {
                        for t in 0..m_iface { build_uz(t); }
                    }
                }
                self.w_z.copy_from_slice(&self.u_z_tilde);
                self.temp_factors.solve_mat(nw, &mut self.w_z, self.n_threads);
                // N_E += U_z_tilde^T * W_z (strictly PSD symmetric, parallelized)
                gemm_at_b_sym_par(nw, m_iface * mc, 1.0, &self.u_z_tilde, &self.w_z, &mut self.n_e_mat, self.n_threads);
            }

            let (n_fac, ne_sqd) = DenseFactor::factor_par(nw, 0, &self.n_e_mat, self.n_threads)?;
            sqd_all_ok &= ne_sqd;

            // Solve N_E dpsi = -(r_e_rhs - U_y^T y0 - U_z_tilde^T dz0)
            {
                let dpsi_ptr = self.dpsi_cur.as_mut_ptr() as usize;
                let ewin_ref = &self.energy_windows;
                let periods_ref = &self.periods;
                let dt_ref = &self.dt_t;
                let uz_ref = &self.u_z_tilde;
                let dz_ref = &self.dz_cur;
                let re_ref = &self.r_e_rhs;
                let tot_z = m_iface * mc;
                let rhs_w = |w: usize| {
                    let ws = ewin_ref[w];
                    let mut uy_y0 = 0.0;
                    for t in ws.t_start..=ws.t_end {
                        let coeff = -periods_ref[t].gen_step[ws.gen_idx][0].inv * dt_ref[t];
                        uy_y0 += coeff * periods_ref[t].pf.rhs[ws.bus][2];
                    }
                    let mut uzt_dz0 = 0.0;
                    if has_tridiag {
                        for r in 0..tot_z {
                            uzt_dz0 += uz_ref[r * nw + w] * dz_ref[r];
                        }
                    }
                    unsafe { *(dpsi_ptr as *mut f64).add(w) = -(re_ref[w] - uy_y0 - uzt_dz0); }
                };
                if let Some(pool) = if self.n_threads > 1 && nw >= 32 && tot_z >= 64 { get_pool(self.n_threads) } else { None } {
                    pool.run_chunks(nw, self.n_threads, rhs_w);
                } else {
                    for w in 0..nw { rhs_w(w); }
                }
            }
            n_fac.solve_vec(&mut self.dpsi_cur);
            self.n_e_fac = Some(n_fac);

            // Update dz_cur = dz0 - W_z * dpsi_cur
            if has_tridiag {
                let tot_z = m_iface * mc;
                if self.n_threads > 1 && tot_z * nw >= 16384 {
                    if let Some(pool) = get_pool(self.n_threads) {
                        let dz_ptr = self.dz_cur.as_mut_ptr() as usize;
                        let wz_ref = &self.w_z;
                        let dpsi_ref = &self.dpsi_cur;
                        pool.run_chunks(tot_z, self.n_threads, |r| {
                            let s = dot_slice(&wz_ref[r * nw..(r + 1) * nw], dpsi_ref);
                            unsafe { *(dz_ptr as *mut f64).add(r) -= s; }
                        });
                    } else {
                        for r in 0..tot_z {
                            self.dz_cur[r] -= dot_slice(&self.w_z[r * nw..(r + 1) * nw], &self.dpsi_cur);
                        }
                    }
                } else {
                    for r in 0..tot_z {
                        self.dz_cur[r] -= dot_slice(&self.w_z[r * nw..(r + 1) * nw], &self.dpsi_cur);
                    }
                }
            }
        } else {
            self.n_e_fac = None;
        }
        self.temp_sqd_ok = sqd_all_ok;

        // 5. Fused single parallel spatial back-substitution including both dz_cur and dpsi_cur
        let dz_ref = &self.dz_cur;
        let ib_ref = &self.iface_bus;
        let u_ref2 = &self.u_coeff;
        let v_ref2 = &self.v_coeff;
        let dpsi_ref = &self.dpsi_cur;
        let ewin_ref = &self.energy_windows;
        let dt_ref = &self.dt_t;
        let t_wptr = &self.t_win_ptr;
        let t_widx = &self.t_win_idx;
        let back_one = |tid: usize, t: usize| {
            debug_assert!(tid < n_sc);
            let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
            let sc = unsafe { &mut *(scratches_ptr as *mut PeriodScratch).add(tid) };
            ps.dx_cur.copy_from_slice(&ps.pf.rhs);
            let corr = &mut sc.work;
            for i in 0..nb { corr[i] = [0.0; 4]; }
            if has_tridiag {
                if t < m_iface {
                    let zt = &dz_ref[t * mc..(t + 1) * mc];
                    let ut = &u_ref2[t];
                    for j in 0..mc { corr[ib_ref[j]][2] -= ut[j] * zt[j]; }
                }
                if t > 0 {
                    let ztm1 = &dz_ref[(t - 1) * mc..t * mc];
                    let vt = &v_ref2[t - 1];
                    for j in 0..mc { corr[ib_ref[j]][2] -= vt[j] * ztm1[j]; }
                }
            }
            if has_ewin {
                let dt = dt_ref[t];
                for &w in &t_widx[t_wptr[t]..t_wptr[t + 1]] {
                    let ws = ewin_ref[w];
                    corr[ws.bus][2] += ps.gen_step[ws.gen_idx][0].inv * dt * dpsi_ref[w];
                }
            }
            ps.pf.backsolve(sym, corr);
            for i in 0..nb {
                for c in 0..4 { ps.dx_cur[i][c] += corr[i][c]; }
            }
        };
        if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 16_000 { get_pool(self.n_threads) } else { None } {
            pool.run_chunks_tid(t_len, n_sc, back_one);
        } else {
            for t in 0..t_len { back_one(0, t); }
        }
        if let Some(t) = ts_t { *t_tmp_fac += t.elapsed().as_secs_f64() * 1000.0; }
        Some((total_neg, total_shifts))
    }

    /// Solve the coupled system with STORED spatial + temporal (+ energy border) factors for a delta RHS:
    /// spatial RHS in `periods[t].rhs_cor` (overwritten with solution `dy_cor`),
    /// temporal RHS in `self.h_cor` (overwritten with solution `dz_cor`),
    /// energy RHS in `self.r_e_cor` (overwritten with solution `dpsi_cor`).
    fn solve_coupled_with_factors(&mut self) {
        let t_len = self.t_len;
        let nb = self.buses.len();
        let m_iface = t_len.saturating_sub(1);
        let mc = self.m_c;
        let nw = self.n_win;
        let has_tridiag = mc > 0 && m_iface > 0;
        let has_ewin = nw > 0;
        let periods_ptr = self.periods.as_mut_ptr() as usize;
        let sym = &self.sym;

        // 1. Parallel spatial backsolve y_t^(0) = A_t^{-1} rhs_cor[t]
        let solve_y0 = |t: usize| {
            let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
            ps.pf.backsolve(sym, &mut ps.rhs_cor);
        };
        if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 16_000 { get_pool(self.n_threads) } else { None } {
            pool.run_chunks(t_len, self.n_threads, solve_y0);
        } else {
            for t in 0..t_len { solve_y0(t); }
        }

        if !has_tridiag && !has_ewin { return; }

        // 2. Reduced temporal RHS & solve S dz0 = h_tilde
        if has_tridiag {
            for t in 0..m_iface {
                let y_t = &self.periods[t].rhs_cor;
                let y_tp1 = &self.periods[t + 1].rhs_cor;
                let base = t * mc;
                for j in 0..mc {
                    let b = self.iface_bus[j];
                    self.h_cor[base + j] -= self.u_coeff[t][j] * y_t[b][2] + self.v_coeff[t][j] * y_tp1[b][2];
                }
            }
            self.temp_factors.solve(&mut self.h_cor, self.n_threads);
        }

        // 2b. Bordered energy-window solve using exact identity U^T K_MP^{-1} f = U_y^T y0 + U_z_tilde^T dz0
        if has_ewin {
            if let Some(n_fac) = &self.n_e_fac {
                {
                    let re_ptr = self.r_e_cor.as_mut_ptr() as usize;
                    let ewin_ref = &self.energy_windows;
                    let periods_ref = &self.periods;
                    let dt_ref = &self.dt_t;
                    let uz_ref = &self.u_z_tilde;
                    let hc_ref = &self.h_cor;
                    let tot_z = m_iface * mc;
                    let rhs_w = |w: usize| {
                        let ws = ewin_ref[w];
                        let mut uy_y0 = 0.0;
                        for t in ws.t_start..=ws.t_end {
                            let coeff = -periods_ref[t].gen_step[ws.gen_idx][0].inv * dt_ref[t];
                            uy_y0 += coeff * periods_ref[t].rhs_cor[ws.bus][2];
                        }
                        let mut uzt_dz0 = 0.0;
                        if has_tridiag {
                            for r in 0..tot_z {
                                uzt_dz0 += uz_ref[r * nw + w] * hc_ref[r];
                            }
                        }
                        unsafe {
                            let p = (re_ptr as *mut f64).add(w);
                            *p = -(*p - uy_y0 - uzt_dz0);
                        }
                    };
                    if let Some(pool) = if self.n_threads > 1 && nw >= 32 && tot_z >= 64 { get_pool(self.n_threads) } else { None } {
                        pool.run_chunks(nw, self.n_threads, rhs_w);
                    } else {
                        for w in 0..nw { rhs_w(w); }
                    }
                }
                n_fac.solve_vec(&mut self.r_e_cor);
                if has_tridiag {
                    let tot_z = m_iface * mc;
                    if self.n_threads > 1 && tot_z * nw >= 16384 {
                        if let Some(pool) = get_pool(self.n_threads) {
                            let hc_ptr = self.h_cor.as_mut_ptr() as usize;
                            let wz_ref = &self.w_z;
                            let re_ref = &self.r_e_cor;
                            pool.run_chunks(tot_z, self.n_threads, |r| {
                                let s = dot_slice(&wz_ref[r * nw..(r + 1) * nw], re_ref);
                                unsafe { *(hc_ptr as *mut f64).add(r) -= s; }
                            });
                        } else {
                            for r in 0..tot_z {
                                self.h_cor[r] -= dot_slice(&self.w_z[r * nw..(r + 1) * nw], &self.r_e_cor);
                            }
                        }
                    } else {
                        for r in 0..tot_z {
                            self.h_cor[r] -= dot_slice(&self.w_z[r * nw..(r + 1) * nw], &self.r_e_cor);
                        }
                    }
                }
            }
        }

        // 3. Fused parallel spatial update dy_cor[t] += A_t^{-1} (-B_t dz_t - C_t dz_{t-1} - U_{y,t} dpsi)
        let scratches_ptr = self.worker_scratches.as_mut_ptr() as usize;
        let n_sc = self.worker_scratches.len();
        let dz_ref = &self.h_cor;
        let ib_ref = &self.iface_bus;
        let u_ref = &self.u_coeff;
        let v_ref = &self.v_coeff;
        let dpsi_ref = &self.r_e_cor;
        let ewin_ref = &self.energy_windows;
        let dt_ref = &self.dt_t;
        let t_wptr = &self.t_win_ptr;
        let t_widx = &self.t_win_idx;
        let upd_y = |tid: usize, t: usize| {
            debug_assert!(tid < n_sc);
            let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
            let sc = unsafe { &mut *(scratches_ptr as *mut PeriodScratch).add(tid) };
            let corr = &mut sc.work;
            for i in 0..nb { corr[i] = [0.0; 4]; }
            if has_tridiag {
                if t < m_iface {
                    let zt = &dz_ref[t * mc..(t + 1) * mc];
                    let ut = &u_ref[t];
                    for j in 0..mc { corr[ib_ref[j]][2] -= ut[j] * zt[j]; }
                }
                if t > 0 {
                    let ztm1 = &dz_ref[(t - 1) * mc..t * mc];
                    let vt = &v_ref[t - 1];
                    for j in 0..mc { corr[ib_ref[j]][2] -= vt[j] * ztm1[j]; }
                }
            }
            if has_ewin {
                let dt = dt_ref[t];
                for &w in &t_widx[t_wptr[t]..t_wptr[t + 1]] {
                    let ws = ewin_ref[w];
                    corr[ws.bus][2] += ps.gen_step[ws.gen_idx][0].inv * dt * dpsi_ref[w];
                }
            }
            ps.pf.backsolve(sym, corr);
            for i in 0..nb {
                for c in 0..4 { ps.rhs_cor[i][c] += corr[i][c]; }
            }
        };
        if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 16_000 { get_pool(self.n_threads) } else { None } {
            pool.run_chunks_tid(t_len, n_sc, upd_y);
        } else {
            for t in 0..t_len { upd_y(0, t); }
        }
    }

    /// Compute exact full coupled residual into (periods[t].rhs_cor, self.h_cor, self.r_e_cor).
    /// Returns (rmax, bmax). Parallelized across all T periods.
    fn coupled_residual(&mut self) -> (f64, f64) {
        let t_len = self.t_len;
        let nb = self.buses.len();
        let m_iface = t_len.saturating_sub(1);
        let mc = self.m_c;
        let nw = self.n_win;
        let mut per_rb = vec![(0.0f64, 0.0f64); t_len];

        {
            let periods_ptr = self.periods.as_mut_ptr() as usize;
            let rb_ptr = per_rb.as_mut_ptr() as usize;
            let sym = &self.sym;
            let dz_ref = &self.dz_cur;
            let u_ref = &self.u_coeff;
            let v_ref = &self.v_coeff;
            let ib_ref = &self.iface_bus;
            let dpsi_ref = &self.dpsi_cur;
            let ewin_ref = &self.energy_windows;
            let dt_ref = &self.dt_t;
            let t_wptr = &self.t_win_ptr;
            let t_widx = &self.t_win_idx;
            let res_one = |t: usize| {
                let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
                ps.pf.matvec_res(sym, &ps.dx_cur, &ps.rhs_total, &mut ps.rhs_cor);
                if mc > 0 && t < m_iface {
                    let zt = &dz_ref[t * mc..(t + 1) * mc];
                    let ut = &u_ref[t];
                    for j in 0..mc { ps.rhs_cor[ib_ref[j]][2] -= ut[j] * zt[j]; }
                }
                if mc > 0 && t > 0 {
                    let ztm1 = &dz_ref[(t - 1) * mc..t * mc];
                    let vt = &v_ref[t - 1];
                    for j in 0..mc { ps.rhs_cor[ib_ref[j]][2] -= vt[j] * ztm1[j]; }
                }
                if nw > 0 {
                    let dt = dt_ref[t];
                    for &w in &t_widx[t_wptr[t]..t_wptr[t + 1]] {
                        let ws = ewin_ref[w];
                        ps.rhs_cor[ws.bus][2] += ps.gen_step[ws.gen_idx][0].inv * dt * dpsi_ref[w];
                    }
                }
                let mut rm = 0.0f64;
                let mut bm = 0.0f64;
                for i in 0..nb {
                    for c in 0..4 {
                        rm = max_nan(rm, ps.rhs_cor[i][c].abs());
                        bm = max_nan(bm, ps.rhs_total[i][c].abs());
                    }
                }
                unsafe { *(rb_ptr as *mut (f64, f64)).add(t) = (rm, bm); }
            };
            if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 16_000 { get_pool(self.n_threads) } else { None } {
                pool.run_chunks(t_len, self.n_threads, res_one);
            } else {
                for t in 0..t_len { res_one(t); }
            }
        }

        let mut rmax = 0.0f64;
        let mut bmax = 0.0f64;
        for &(rm, bm) in &per_rb {
            rmax = max_nan(rmax, rm);
            bmax = max_nan(bmax, bm);
        }

        for t in 0..m_iface {
            let base = t * mc;
            let yt = &self.periods[t].dx_cur;
            let ytp1 = &self.periods[t + 1].dx_cur;
            for j in 0..mc {
                let b = self.iface_bus[j];
                let mut r = self.h_total[base + j]
                    - self.u_coeff[t][j] * yt[b][2]
                    - self.v_coeff[t][j] * ytp1[b][2]
                    - self.d_diag[t][j] * self.dz_cur[base + j];
                if t > 0 {
                    r -= self.e_diag[t - 1][j] * self.dz_cur[(t - 1) * mc + j];
                }
                if t + 1 < m_iface {
                    r -= self.e_diag[t][j] * self.dz_cur[(t + 1) * mc + j];
                }
                if nw > 0 && j < self.n_ramp {
                    let g = self.ramp_gens[j];
                    let sw = self.ramp_steps[t][j].sqrt_w;
                    let gs = self.gen_win_ptr[g];
                    let ge = self.gen_win_ptr[g + 1];
                    for &w in &self.gen_win_idx[gs..ge] {
                        let ws = self.energy_windows[w];
                        let mut c = 0.0;
                        if t >= ws.t_start && t <= ws.t_end {
                            c += self.periods[t].gen_step[g][0].inv * self.dt_t[t];
                        }
                        if t + 1 >= ws.t_start && t + 1 <= ws.t_end {
                            c += self.periods[t + 1].gen_step[g][0].inv * self.dt_t[t + 1];
                        }
                        if c != 0.0 { r -= sw * c * self.dpsi_cur[w]; }
                    }
                }
                self.h_cor[base + j] = r;
                rmax = max_nan(rmax, r.abs());
                bmax = max_nan(bmax, self.h_total[base + j].abs());
            }
        }
        for wi in 0..nw {
            let ws = self.energy_windows[wi];
            let mut r = self.r_e_total[wi];
            for t in ws.t_start..=ws.t_end {
                let inv_g = self.periods[t].gen_step[ws.gen_idx][0].inv;
                let dt = self.dt_t[t];
                r += inv_g * dt * self.periods[t].dx_cur[ws.bus][2];
                if let Some(rg) = self.gen_to_ramp[ws.gen_idx] {
                    if t < m_iface {
                        r -= self.ramp_steps[t][rg].sqrt_w * inv_g * dt * self.dz_cur[t * mc + rg];
                    }
                    if t > 0 {
                        r -= self.ramp_steps[t - 1][rg].sqrt_w * inv_g * dt * self.dz_cur[(t - 1) * mc + rg];
                    }
                }
            }
            let gs = self.gen_win_ptr[ws.gen_idx];
            let ge = self.gen_win_ptr[ws.gen_idx + 1];
            for &wj in &self.gen_win_idx[gs..ge] {
                r += self.d_psi[wi * nw + wj] * self.dpsi_cur[wj];
            }
            self.r_e_cor[wi] = r;
            rmax = max_nan(rmax, r.abs());
            bmax = max_nan(bmax, self.r_e_total[wi].abs());
        }
        (rmax, bmax)
    }

    /// Up to 3 steps of exact coupled iterative refinement on (dx_cur, dz_cur, dpsi_cur).
    fn refine_coupled(&mut self, err: f64, tol: f64) -> f64 {
        let t_len = self.t_len;
        let nb = self.buses.len();
        let (mut best_r, bmax) = self.coupled_residual();
        let rel_t = if err < 1e-4 { (1e-9_f64).min(0.01 * err.max(tol)) } else { 1e-7 };
        let thresh = rel_t * (1.0 + bmax);
        let max_ref = if err < 1e-4 { 3 } else { 2 };
        for _ in 0..max_ref {
            if best_r <= thresh || !best_r.is_finite() { break; }
            self.solve_coupled_with_factors();
            {
                let periods_ptr = self.periods.as_mut_ptr() as usize;
                let add_one = |t: usize| {
                    let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
                    for i in 0..nb {
                        for c in 0..4 { ps.dx_try[i][c] = ps.dx_cur[i][c] + ps.rhs_cor[i][c]; }
                    }
                    std::mem::swap(&mut ps.dx_cur, &mut ps.dx_try);
                };
                if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 40_000 { get_pool(self.n_threads) } else { None } {
                    pool.run_chunks(t_len, self.n_threads, add_one);
                } else {
                    for t in 0..t_len { add_one(t); }
                }
            }
            for idx in 0..self.dz_cur.len() {
                self.dz_try[idx] = self.dz_cur[idx] + self.h_cor[idx];
            }
            for idx in 0..self.dpsi_cur.len() {
                self.dpsi_try[idx] = self.dpsi_cur[idx] + self.r_e_cor[idx];
            }
            std::mem::swap(&mut self.dz_cur, &mut self.dz_try);
            std::mem::swap(&mut self.dpsi_cur, &mut self.dpsi_try);
            let (new_r, _) = self.coupled_residual();
            if new_r < best_r {
                best_r = new_r;
            } else {
                for t in 0..t_len { let ps = &mut self.periods[t]; std::mem::swap(&mut ps.dx_cur, &mut ps.dx_try); }
                std::mem::swap(&mut self.dz_cur, &mut self.dz_try);
                std::mem::swap(&mut self.dpsi_cur, &mut self.dpsi_try);
                break;
            }
        }
        best_r
    }

    #[inline(always)]
    fn unpack_bess_dir(
        t: usize,
        t_len: usize,
        dt: f64,
        sp: &BessSpec,
        bs: &BessStep,
        d_lp: f64,
        dz_prev_e: f64,
        dz_cur_e: f64,
        db: [f64; 3], // [db_c, db_d, db_e]
    ) -> (f64, f64, f64, f64) {
        let drc = -db[0] * bs.inv_c;
        let drd = -db[1] * bs.inv_d;
        let dr_soc = dt * sp.eta_c * drc - (dt / sp.eta_d) * drd;
        let dr_e = -db[2];
        let (d_e, d_gamma) = if t + 1 == t_len {
            let inv_de = bs.d_e.recip();
            let r_eff_tot = bs.r_eff + (dr_soc - dr_e * inv_de);
            let dg = (-dz_prev_e - bs.alpha * d_lp - r_eff_tot) / bs.beta_eff;
            let de = (bs.r_e + dr_e - dg) * inv_de;
            (de, dg)
        } else {
            let r_soc_tot = bs.r_soc + dr_soc;
            let dg = (dz_cur_e - dz_prev_e - bs.alpha * d_lp - r_soc_tot) / bs.beta;
            (dz_cur_e, dg)
        };
        let d_pc = (bs.rc + drc) + bs.inv_c * (d_lp + dt * sp.eta_c * d_gamma);
        let d_pd = (bs.rd + drd) - bs.inv_d * (d_lp + (dt / sp.eta_d) * d_gamma);
        (d_pc, d_pd, d_e, d_gamma)
    }

    #[inline(always)]
    fn unpack_gen_p_dir(
        t: usize,
        t_len: usize,
        dt: f64,
        ng: usize,
        g: usize,
        gen_to_ramp: &[Option<usize>],
        gs: &GeneratorStep,
        d_lp: f64,
        db_p: f64,
        dz_all: &[f64],
        mc: usize,
        ramp_steps: &[Vec<RampStep>],
        ramp_db_all: &[Vec<f64>],
        dpsi_all: &[f64],
        gt_win_ptr: &[usize],
        gt_win_idx: &[usize],
    ) -> f64 {
        let mut d_zeta_sum = 0.0;
        let mut db_r_diff = 0.0;
        if let Some(rg) = gen_to_ramp[g] {
            if t + 1 < t_len {
                d_zeta_sum += ramp_steps[t][rg].sqrt_w * dz_all[t * mc + rg];
                if !ramp_db_all.is_empty() { db_r_diff += ramp_db_all[t][rg]; }
            }
            if t > 0 {
                d_zeta_sum += ramp_steps[t - 1][rg].sqrt_w * dz_all[(t - 1) * mc + rg];
                if !ramp_db_all.is_empty() { db_r_diff -= ramp_db_all[t - 1][rg]; }
            }
        }
        let mut d_psi_sum = 0.0;
        if !dpsi_all.is_empty() && !gt_win_ptr.is_empty() {
            let slot = t * ng + g;
            for &wi in &gt_win_idx[gt_win_ptr[slot]..gt_win_ptr[slot + 1]] {
                d_psi_sum += dt * dpsi_all[wi];
            }
        }
        (gs.r + gs.inv * (-db_p + db_r_diff)) - gs.inv * d_lp + gs.inv * d_zeta_sum - gs.inv * d_psi_sum
    }

    fn eval_all_directions(
        &mut self,
        use_try: bool,
        const_tau: Option<f64>,
        frac: f64,
    ) -> ([f64; 2], [f64; 4], usize) {
        let t_len = self.t_len;
        let nb = self.buses.len();
        let ng = self.gen.len();
        let ne = self.ends.len();
        let ns = self.bess.len();
        let nr = self.n_ramp;
        let mc = self.m_c;
        let n_dc = self.n_dc;
        let nw = self.n_win;
        let m_iface = t_len.saturating_sub(1);
        let acc_poly = const_tau == Some(0.0);

        let mut step = [1.0f64, 1.0];
        let mut poly = [0.0f64; 4];
        let mut cnt = 0usize;

        let dz_all = if use_try { &self.dz_try } else { &self.dz_cur };
        let dpsi_all = if use_try { &self.dpsi_try } else { &self.dpsi_cur };
        let ramp_db_sl: &[Vec<f64>] = if const_tau.is_some() { &[] } else if use_try { &self.ramp_db_try } else { &self.ramp_db };

        // Parallel per-period direction & fraction-to-boundary evaluation across all T periods
        let mut per_out = vec![([1.0f64, 1.0f64], [0.0f64; 4], 0usize); t_len];
        {
            let periods_ptr = self.periods.as_mut_ptr() as usize;
            let out_ptr = per_out.as_mut_ptr() as usize;
            let dt_ref = &self.dt_t;
            let lines_all = self.lines.as_slice();
            let lines_period_ref = self.lines_period.as_deref();
            let gen_spec = &self.gen;
            let gen_to_ramp = &self.gen_to_ramp;
            let ramp_steps_ref = &self.ramp_steps;
            let gt_win_ptr_ref = &self.gt_win_ptr;
            let gt_win_idx_ref = &self.gt_win_idx;
            let ends_ref = &self.ends;
            let has_soft_th = self.has_soft_thermal;
            let th_soft_spec = &self.thermal_soft_spec;
            let has_soft_pq = self.has_soft_pq;
            let bpq_spec = &self.bus_pq_soft_spec;
            let hvdc_specs_ref = &self.hvdc_specs;
            let bess_spec = &self.bess;

            let eval_one = |t: usize| {
                let dt = dt_ref[t];
                let lines_t = match lines_period_ref {
                    Some(lp) => &lp[t * ne..(t + 1) * ne],
                    None => lines_all,
                };
                let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
                let dx = if use_try { &ps.dx_try } else { &ps.dx_cur };
                let tau_box = if use_try { &ps.tau_box_try } else { &ps.tau_box };
                let tau_gen = if use_try { &ps.tau_gen_try } else { &ps.tau_gen };
                let tau_line = if use_try { &ps.tau_line_try } else { &ps.tau_line };
                let tau_tsoft = if use_try { &ps.tau_tsoft_try } else { &ps.tau_tsoft };
                let tau_ang = if use_try { &ps.tau_ang_try } else { &ps.tau_ang };
                let gen_db = if use_try { &ps.gen_db_try } else { &ps.gen_db };
                let tau_bpq_p = if use_try { &ps.tau_bpq_p_try } else { &ps.tau_bpq_p };
                let tau_bpq_q = if use_try { &ps.tau_bpq_q_try } else { &ps.tau_bpq_q };
                let tau_hvdc = if use_try { &ps.tau_hvdc_try } else { &ps.tau_hvdc };
                let tau_pc = if use_try { &ps.tau_pc_try } else { &ps.tau_pc };
                let tau_pd = if use_try { &ps.tau_pd_try } else { &ps.tau_pd };
                let tau_e = if use_try { &ps.tau_e_try } else { &ps.tau_e };
                let bess_db = if use_try { &ps.bess_db_try } else { &ps.bess_db };

                let mut st_t = [1.0f64, 1.0];
                let mut pl_t = [0.0f64; 4];
                let mut cn_t = 0usize;

                for i in 0..nb {
                    for j in 0..2 {
                        let pair = &mut ps.boxes[i][j];
                        if pair.is_ineq() {
                            let d = dx[i][j];
                            let (t_lo, t_hi) = match const_tau {
                                Some(tb) => (tb, tb),
                                None => (tau_box[i][j][0], tau_box[i][j][1]),
                            };
                            pair.direction_pair(d, t_lo, t_hi, frac, &mut st_t, acc_poly, &mut pl_t, &mut cn_t);
                        }
                    }
                }
                for g in 0..ng {
                    let i = gen_spec[g][0] as usize;
                    for j in 0..2 {
                        let pair = &mut ps.generators[g][j];
                        if pair.is_ineq() {
                            let db = if const_tau.is_some() { 0.0 } else { gen_db[g][j] };
                            let d = if j == 0 {
                                Self::unpack_gen_p_dir(
                                    t, t_len, dt, ng, g, gen_to_ramp, &ps.gen_step[g][0],
                                    dx[i][2], db, dz_all, mc, ramp_steps_ref, ramp_db_sl,
                                    dpsi_all, gt_win_ptr_ref, gt_win_idx_ref,
                                )
                            } else {
                                let s = ps.gen_step[g][1];
                                (s.r - s.inv * db) - s.inv * dx[i][3]
                            };
                            let (t_lo, t_hi) = match const_tau {
                                Some(tb) => (tb, tb),
                                None => (tau_gen[g][j][0], tau_gen[g][j][1]),
                            };
                            pair.direction_pair(d, t_lo, t_hi, frac, &mut st_t, acc_poly, &mut pl_t, &mut cn_t);
                        }
                    }
                }
                for e in 0..ne {
                    if !lines_t[e][8].is_finite() { continue; }
                    let [a, b] = ends_ref[e];
                    let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
                    let ts = ps.thermal_step[e];
                    let (t0, t1) = match const_tau {
                        Some(tb) => (tb, tb),
                        None => (tau_line[e][0], tau_line[e][1]),
                    };
                    if has_soft_th && ps.thermal_soft_step[e].active {
                        let w1 = th_soft_spec[t * ne + e].w1;
                        let t_soft = match const_tau {
                            Some(tb) => [tb, tb, tb],
                            None => tau_tsoft[e],
                        };
                        let (q, c) = ps.thermal_soft_step[e].eval_soft_dir(
                            &ts, dx_ab, &mut ps.lines[e], &mut ps.line_soft[e],
                            w1, [t0, t1], t_soft, frac, &mut st_t,
                        );
                        if acc_poly {
                            for k in 0..4 { pl_t[k] += q[k]; }
                            cn_t += c;
                        }
                    } else {
                        let jdx0 = dot4(ts.jac[0], dx_ab);
                        let jdx1 = dot4(ts.jac[1], dx_ab);
                        let pair = &mut ps.lines[e];
                        let q0 = (t0 - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                        let q1 = (t1 - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                        let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                        let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                        let ds0 = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                        let ds1 = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                        pair[0].ds = ds0; pair[1].ds = ds1;
                        pair[0].dz = dz0; pair[1].dz = dz1;
                        if ds0 < 0.0 { st_t[0] = st_t[0].min(-frac * pair[0].slack / ds0); }
                        if dz0 < 0.0 { st_t[1] = st_t[1].min(-frac * pair[0].z / dz0); }
                        if ds1 < 0.0 { st_t[0] = st_t[0].min(-frac * pair[1].slack / ds1); }
                        if dz1 < 0.0 { st_t[1] = st_t[1].min(-frac * pair[1].z / dz1); }
                        if acc_poly {
                            pl_t[0] += pair[0].slack * pair[0].z + pair[1].slack * pair[1].z;
                            pl_t[1] += pair[0].z * ds0 + pair[1].z * ds1;
                            pl_t[2] += pair[0].slack * dz0 + pair[1].slack * dz1;
                            pl_t[3] += ds0 * dz0 + ds1 * dz1;
                            cn_t += 2;
                        }
                    }
                }
                for e in 0..ne {
                    let (row, pair) = &mut ps.angles[e];
                    if pair.hi.slack > 0.0 {
                        let [a, b] = ends_ref[e];
                        let d = dx[a][1] - dx[b][1];
                        let eps = Pair::angle_eps(row[0], row[1]);
                        let (t_lo, t_hi) = match const_tau {
                            Some(tb) => (
                                if tb > 0.0 { tb.max(eps * pair.lo.z) } else { 0.0 },
                                if tb > 0.0 { tb.max(eps * pair.hi.z) } else { 0.0 },
                            ),
                            None => (tau_ang[e][0], tau_ang[e][1]),
                        };
                        pair.lo.direction(-d, t_lo, frac, &mut st_t);
                        pair.hi.direction(d, t_hi, frac, &mut st_t);
                        if acc_poly {
                            let lo = &pair.lo; let hi = &pair.hi;
                            let s_lo = (lo.slack - eps).max(0.0);
                            let s_hi = (hi.slack - eps).max(0.0);
                            pl_t[0] += s_lo * lo.z + s_hi * hi.z;
                            pl_t[1] += lo.z * lo.ds + hi.z * hi.ds;
                            pl_t[2] += s_lo * lo.dz + s_hi * hi.dz;
                            pl_t[3] += lo.ds * lo.dz + hi.ds * hi.dz;
                            cn_t += 2;
                        }
                    }
                }
                if has_soft_pq {
                    for i in 0..nb {
                        let sp = bpq_spec[t * nb + i];
                        if sp.p.enabled {
                            let tp = match const_tau { Some(tb) => [tb; 6], None => tau_bpq_p[i] };
                            eval_bus_pq_side_dir(
                                &mut ps.bus_pq_soft[i].p.pos, &ps.bus_pq_step[i].p.pos, sp.p.w1, 1.0,
                                dx[i][2], tp[0], tp[1], tp[2], frac, &mut st_t, acc_poly, &mut pl_t, &mut cn_t,
                            );
                            eval_bus_pq_side_dir(
                                &mut ps.bus_pq_soft[i].p.neg, &ps.bus_pq_step[i].p.neg, sp.p.w1, -1.0,
                                dx[i][2], tp[3], tp[4], tp[5], frac, &mut st_t, acc_poly, &mut pl_t, &mut cn_t,
                            );
                        }
                        if sp.q.enabled {
                            let tq = match const_tau { Some(tb) => [tb; 6], None => tau_bpq_q[i] };
                            eval_bus_pq_side_dir(
                                &mut ps.bus_pq_soft[i].q.pos, &ps.bus_pq_step[i].q.pos, sp.q.w1, 1.0,
                                dx[i][3], tq[0], tq[1], tq[2], frac, &mut st_t, acc_poly, &mut pl_t, &mut cn_t,
                            );
                            eval_bus_pq_side_dir(
                                &mut ps.bus_pq_soft[i].q.neg, &ps.bus_pq_step[i].q.neg, sp.q.w1, -1.0,
                                dx[i][3], tq[3], tq[4], tq[5], frac, &mut st_t, acc_poly, &mut pl_t, &mut cn_t,
                            );
                        }
                    }
                }
                for d in 0..n_dc {
                    let sp = &hvdc_specs_ref[d];
                    let tau_d = match const_tau { Some(tb) => [tb; 12], None => tau_hvdc[d] };
                    eval_hvdc_dir(
                        sp, &ps.hvdc_step[d], &mut ps.hvdc[d],
                        dx[sp.f_bus][2], dx[sp.f_bus][3], dx[sp.t_bus][2], dx[sp.t_bus][3],
                        tau_d, frac, &mut st_t, acc_poly, &mut pl_t, &mut cn_t,
                    );
                }
                for s in 0..ns {
                    let sp = &bess_spec[s];
                    let d_lp = dx[sp.bus][2];
                    let dz_prev_e = if t > 0 { dz_all[(t - 1) * mc + nr + s] } else { 0.0 };
                    let dz_cur_e = if t < m_iface { dz_all[t * mc + nr + s] } else { 0.0 };
                    let db = if const_tau.is_some() { [0.0; 3] } else { bess_db[s] };
                    let (d_pc, d_pd, d_e, _d_gamma) = Self::unpack_bess_dir(
                        t, t_len, dt, sp, &ps.bess_step[s], d_lp, dz_prev_e, dz_cur_e, db,
                    );
                    let triples = [
                        (&mut ps.bess_pc_pair[s], d_pc, tau_pc[s]),
                        (&mut ps.bess_pd_pair[s], d_pd, tau_pd[s]),
                        (&mut ps.bess_e_pair[s], d_e, tau_e[s]),
                    ];
                    for (pair, d, tau_pair) in triples {
                        if pair.is_ineq() {
                            let (t_lo, t_hi) = match const_tau {
                                Some(tb) => (tb, tb),
                                None => (tau_pair[0], tau_pair[1]),
                            };
                            pair.direction_pair(d, t_lo, t_hi, frac, &mut st_t, acc_poly, &mut pl_t, &mut cn_t);
                        }
                    }
                }
                unsafe { *(out_ptr as *mut ([f64; 2], [f64; 4], usize)).add(t) = (st_t, pl_t, cn_t); }
            };

            if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 16_000 { get_pool(self.n_threads) } else { None } {
                pool.run_chunks(t_len, self.n_threads, eval_one);
            } else {
                for t in 0..t_len { eval_one(t); }
            }
        }
        for &(st_t, pl_t, cn_t) in &per_out {
            step[0] = step[0].min(st_t[0]);
            step[1] = step[1].min(st_t[1]);
            if acc_poly {
                for k in 0..4 { poly[k] += pl_t[k]; }
                cnt += cn_t;
            }
        }

        // Inter-temporal ramp directions
        let tau_ramp_ref = if use_try { &self.tau_ramp_try } else { &self.tau_ramp };
        let ramp_db_sl: &[Vec<f64>] = if const_tau.is_some() { &[] } else if use_try { &self.ramp_db_try } else { &self.ramp_db };
        for t in 0..m_iface {
            for rg in 0..nr {
                let pair = &mut self.ramp_pairs[t][rg];
                if !pair.is_ineq() { continue; }
                let g = self.ramp_gens[rg];
                let bi = self.gen[g][0] as usize;
                let ps_t = &self.periods[t];
                let ps_tp1 = &self.periods[t + 1];
                let dx_t = if use_try { &ps_t.dx_try } else { &ps_t.dx_cur };
                let dx_tp1 = if use_try { &ps_tp1.dx_try } else { &ps_tp1.dx_cur };
                let db_t = if const_tau.is_some() { 0.0 } else if use_try { ps_t.gen_db_try[g][0] } else { ps_t.gen_db[g][0] };
                let db_tp1 = if const_tau.is_some() { 0.0 } else if use_try { ps_tp1.gen_db_try[g][0] } else { ps_tp1.gen_db[g][0] };
                let dp_t = Self::unpack_gen_p_dir(
                    t, t_len, self.dt_t[t], ng, g, &self.gen_to_ramp, &ps_t.gen_step[g][0],
                    dx_t[bi][2], db_t, dz_all, mc, &self.ramp_steps, ramp_db_sl,
                    dpsi_all, &self.gt_win_ptr, &self.gt_win_idx,
                );
                let dp_tp1 = Self::unpack_gen_p_dir(
                    t + 1, t_len, self.dt_t[t + 1], ng, g, &self.gen_to_ramp, &ps_tp1.gen_step[g][0],
                    dx_tp1[bi][2], db_tp1, dz_all, mc, &self.ramp_steps, ramp_db_sl,
                    dpsi_all, &self.gt_win_ptr, &self.gt_win_idx,
                );
                let d_ramp = dp_tp1 - dp_t;
                let (t_lo, t_hi) = match const_tau {
                    Some(tb) => (tb, tb),
                    None => (tau_ramp_ref[t][rg][0], tau_ramp_ref[t][rg][1]),
                };
                pair.direction_pair(d_ramp, t_lo, t_hi, frac, &mut step, acc_poly, &mut poly, &mut cnt);
            }
        }

        // Bordered multi-interval energy-window directions
        let tau_ewin_ref = if use_try { &self.tau_ewin_try } else { &self.tau_ewin };
        for wi in 0..nw {
            if !self.ewin_steps[wi].active { continue; }
            let ws = self.energy_windows[wi];
            let g = ws.gen_idx;
            let bi = ws.bus;
            let mut d_e = 0.0;
            for t in ws.t_start..=ws.t_end {
                let ps_t = &self.periods[t];
                let dx_t = if use_try { &ps_t.dx_try } else { &ps_t.dx_cur };
                let db_t = if const_tau.is_some() { 0.0 } else if use_try { ps_t.gen_db_try[g][0] } else { ps_t.gen_db[g][0] };
                let dp_t = Self::unpack_gen_p_dir(
                    t, t_len, self.dt_t[t], ng, g, &self.gen_to_ramp, &ps_t.gen_step[g][0],
                    dx_t[bi][2], db_t, dz_all, mc, &self.ramp_steps, ramp_db_sl,
                    dpsi_all, &self.gt_win_ptr, &self.gt_win_idx,
                );
                d_e += self.dt_t[t] * dp_t;
            }
            let tau_w = match const_tau {
                Some(tb) => [tb; 4],
                None => tau_ewin_ref[wi],
            };
            eval_ewin_dir(
                &ws, &self.ewin_steps[wi], &mut self.ewin_states[wi],
                d_e, tau_w, frac, &mut step, acc_poly, &mut poly, &mut cnt,
            );
        }

        (step, poly, cnt)
    }

    fn mehrotra_mcc_step<const RECOVERY: bool>(
        &mut self,
        bus: &mut [[f64; 6]],
        gen: &mut [V],
        bess_state: &mut [[f64; 7]],
        nu_ramp: &mut [f64],
        err: f64,
        res: f64,
        tol: f64,
        check_res: bool,
        last_alpha: f64,
        local_shifts: usize,
    ) -> Option<(f64, f64, bool)> {
        let t_len = self.t_len;
        let nb = self.buses.len();
        let ng = self.gen.len();
        let ne = self.ends.len();
        let ns = self.bess.len();
        let nr = self.n_ramp;
        let mc = self.m_c;
        let n_dc = self.n_dc;
        let nw = self.n_win;
        let m_iface = t_len.saturating_sub(1);

        let tau_floor = (0.1 * tol * tol).clamp(1e-17, 1e-13);
        let mut any_eq = false;
        let mut max_diag_all = 0.0f64;
        for ps in &self.periods {
            any_eq |= ps.pf.equilibrated;
            max_diag_all = max_diag_all.max(ps.pf.max_diag_val);
        }

        let mut recompute_adv = false;
        let mut step: [f64; 2];

        if RECOVERY {
            let mut per_dx = vec![0.0f64; t_len];
            let all_fin = AtomicBool::new(true);
            {
                let periods_ptr = self.periods.as_mut_ptr() as usize;
                let dx_ptr = per_dx.as_mut_ptr() as usize;
                let prep_one = |t: usize| {
                    let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
                    ps.rhs_total.copy_from_slice(&ps.pf.rhs_orig);
                    let mut dm = 0.0f64;
                    for i in 0..nb {
                        for j in 0..4 {
                            if !ps.dx_cur[i][j].is_finite() {
                                all_fin.store(false, Ordering::Relaxed);
                                return;
                            }
                        }
                        dm = dm.max(ps.dx_cur[i][0].abs()).max(ps.dx_cur[i][1].abs());
                    }
                    unsafe { *(dx_ptr as *mut f64).add(t) = dm; }
                };
                if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 40_000 { get_pool(self.n_threads) } else { None } {
                    pool.run_chunks(t_len, self.n_threads, prep_one);
                } else {
                    for t in 0..t_len { prep_one(t); }
                }
            }
            if !all_fin.load(Ordering::Acquire) { return None; }
            let dx_max = per_dx.into_iter().fold(0.0f64, f64::max);
            for t in 0..m_iface {
                self.h_total[t * mc..(t + 1) * mc].copy_from_slice(&self.h_rhs[t]);
            }
            if nw > 0 {
                self.r_e_total.copy_from_slice(&self.r_e_rhs);
                if !self.dpsi_cur.iter().all(|v| v.is_finite()) { return None; }
            }
            if !self.dz_cur.iter().all(|v| v.is_finite()) { return None; }
            let need_refine = check_res
                || (any_eq && (err < 1e-2 || dx_max > 2.5 || last_alpha < 0.10 || max_diag_all > 1e11));
            if need_refine {
                let lin_res = self.refine_coupled(err, tol);
                if !lin_res.is_finite() || lin_res > 0.05 * err.max(tol) {
                    return Some((0.0, 0.0, true));
                }
            }
            let tau_base = self.path_target.max(tau_floor);
            let (st, _, _) = self.eval_all_directions(false, Some(tau_base), 0.995);
            step = st;
        } else {
            // 1. Exact affine predictor & 4-term polynomial mu_aff
            let (aff_step, [p00, p10, p01, p11], count) = self.eval_all_directions(false, Some(0.0), 1.0);
            let (ap_aff, ad_aff) = (aff_step[0], aff_step[1]);
            let prod_aff = (p00 + ap_aff * p10 + ad_aff * p01 + ap_aff * ad_aff * p11).max(0.0);
            let mu = (p00 / (count.max(1) as f64)).max(tau_floor);
            let mu_aff = (prod_aff / (count.max(1) as f64)).max(0.0);
            let ratio = (mu_aff / mu).clamp(0.0, 1.0);
            let mut sigma = ratio * ratio * ratio;
            let nonconvex_step = local_shifts * 200 > (t_len * nb) && err > 5e-2;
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

            // 2. Parallel Mehrotra corrector delta-RHS across all T periods
            self.h_cor.fill(0.0);
            self.r_e_cor.fill(0.0);
            {
                let periods_ptr = self.periods.as_mut_ptr() as usize;
                let dt_ref = &self.dt_t;
                let lines_all = self.lines.as_slice();
                let lines_period_ref = self.lines_period.as_deref();
                let gen_spec = &self.gen;
                let ends_ref = &self.ends;
                let has_soft_th = self.has_soft_thermal;
                let th_soft_spec = &self.thermal_soft_spec;
                let has_soft_pq = self.has_soft_pq;
                let bpq_spec = &self.bus_pq_soft_spec;
                let hvdc_specs_ref = &self.hvdc_specs;
                let bess_spec = &self.bess;

                let cor_one = |t: usize| {
                    let dt = dt_ref[t];
                    let lines_t = match lines_period_ref {
                        Some(lp) => &lp[t * ne..(t + 1) * ne],
                        None => lines_all,
                    };
                    let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
                    ps.rhs_cor.fill([0.0; 4]);
                    ps.gen_db.fill([0.0; 2]);
                    ps.bess_db.fill([0.0; 3]);
                    for i in 0..nb {
                        for j in 0..2 {
                            let pair = &ps.boxes[i][j];
                            if pair.is_ineq() {
                                let (tt, db) = pair.mehrotra_tau(tau_base, w_me, tau_cap);
                                ps.tau_box[i][j] = tt;
                                ps.rhs_cor[i][j] -= db;
                            }
                        }
                    }
                    for g in 0..ng {
                        let i = gen_spec[g][0] as usize;
                        for j in 0..2 {
                            let pair = &ps.generators[g][j];
                            if pair.is_ineq() {
                                let (tt, db) = pair.mehrotra_tau(tau_base, w_me, tau_cap);
                                ps.tau_gen[g][j] = tt;
                                ps.gen_db[g][j] = db;
                                ps.rhs_cor[i][j + 2] += db * ps.gen_step[g][j].inv;
                            }
                        }
                    }
                    for e in 0..ne {
                        if !lines_t[e][8].is_finite() { continue; }
                        let pair = &ps.lines[e];
                        let t0 = (tau_base - w_me * pair[0].ds * pair[0].dz).clamp(0.0, tau_cap);
                        let t1 = (tau_base - w_me * pair[1].ds * pair[1].dz).clamp(0.0, tau_cap);
                        ps.tau_line[e] = [t0, t1];
                        let ts = ps.thermal_step[e];
                        let (db0, db1) = if has_soft_th && ps.thermal_soft_step[e].active {
                            let w1 = th_soft_spec[t * ne + e].w1;
                            let st = &ps.line_soft[e];
                            let (tl1, th1) = if w1 > 0.0 {
                                (
                                    (tau_base - w_me * st.p1.lo.ds * st.p1.lo.dz).clamp(0.0, tau_cap),
                                    (tau_base - w_me * st.p1.hi.ds * st.p1.hi.dz).clamp(0.0, tau_cap),
                                )
                            } else {
                                (0.0, 0.0)
                            };
                            let t2 = (tau_base - w_me * st.p2.ds * st.p2.dz).clamp(0.0, tau_cap);
                            ps.tau_tsoft[e] = [tl1, th1, t2];
                            ps.thermal_soft_step[e].delta_mu_soft(st, w1, [t0, t1], [tl1, th1, t2])
                        } else {
                            let dq0 = t0 / ts.denom[0]; let dq1 = t1 / ts.denom[1];
                            (
                                (dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho,
                                (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho,
                            )
                        };
                        let [a, b] = ends_ref[e];
                        ps.rhs_cor[a][0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                        ps.rhs_cor[a][1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                        ps.rhs_cor[b][0] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                        ps.rhs_cor[b][1] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                    }
                    for e in 0..ne {
                        let (row, pair) = &ps.angles[e];
                        if pair.hi.slack > 0.0 {
                            let eps = Pair::angle_eps(row[0], row[1]);
                            let f_lo = eps * pair.lo.z; let f_hi = eps * pair.hi.z;
                            let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(f_lo, tau_cap.max(f_lo));
                            let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(f_hi, tau_cap.max(f_hi));
                            ps.tau_ang[e] = [t_lo, t_hi];
                            let db = t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                            let [a, b] = ends_ref[e];
                            ps.rhs_cor[a][1] -= db; ps.rhs_cor[b][1] += db;
                        }
                    }
                    if has_soft_pq {
                        let mk_chan_tau = |ch: &BusPqChanState, w1: f64| -> BusPqChanTau {
                            let (pl, ph) = if w1 > 0.0 {
                                (
                                    (tau_base - w_me * ch.pos.p1.lo.ds * ch.pos.p1.lo.dz).clamp(0.0, tau_cap),
                                    (tau_base - w_me * ch.pos.p1.hi.ds * ch.pos.p1.hi.dz).clamp(0.0, tau_cap),
                                )
                            } else { (0.0, 0.0) };
                            let p2 = (tau_base - w_me * ch.pos.p2.ds * ch.pos.p2.dz).clamp(0.0, tau_cap);
                            let (nl, nh) = if w1 > 0.0 {
                                (
                                    (tau_base - w_me * ch.neg.p1.lo.ds * ch.neg.p1.lo.dz).clamp(0.0, tau_cap),
                                    (tau_base - w_me * ch.neg.p1.hi.ds * ch.neg.p1.hi.dz).clamp(0.0, tau_cap),
                                )
                            } else { (0.0, 0.0) };
                            let n2 = (tau_base - w_me * ch.neg.p2.ds * ch.neg.p2.dz).clamp(0.0, tau_cap);
                            [pl, ph, p2, nl, nh, n2]
                        };
                        for i in 0..nb {
                            let sp = bpq_spec[t * nb + i];
                            if sp.p.enabled {
                                let tp = mk_chan_tau(&ps.bus_pq_soft[i].p, sp.p.w1);
                                ps.tau_bpq_p[i] = tp;
                                ps.rhs_cor[i][2] += bus_pq_chan_delta_rhs(&ps.bus_pq_soft[i].p, &ps.bus_pq_step[i].p, sp.p.w1, tp);
                            }
                            if sp.q.enabled {
                                let tq = mk_chan_tau(&ps.bus_pq_soft[i].q, sp.q.w1);
                                ps.tau_bpq_q[i] = tq;
                                ps.rhs_cor[i][3] += bus_pq_chan_delta_rhs(&ps.bus_pq_soft[i].q, &ps.bus_pq_step[i].q, sp.q.w1, tq);
                            }
                        }
                    }
                    for d in 0..n_dc {
                        let sp = &hvdc_specs_ref[d];
                        let tau_d = hvdc_mehrotra_tau(sp, &ps.hvdc[d], tau_base, w_me, tau_cap);
                        ps.tau_hvdc[d] = tau_d;
                        hvdc_apply_delta_rhs(sp, &ps.hvdc_step[d], &ps.hvdc[d], tau_d, &mut ps.rhs_cor);
                    }
                    for s in 0..ns {
                        let sp = bess_spec[s];
                        let bs = ps.bess_step[s];
                        let mut db = [0.0; 3];
                        if ps.bess_pc_pair[s].is_ineq() {
                            let (tt, d) = ps.bess_pc_pair[s].mehrotra_tau(tau_base, w_me, tau_cap);
                            ps.tau_pc[s] = tt; db[0] = d;
                        }
                        if ps.bess_pd_pair[s].is_ineq() {
                            let (tt, d) = ps.bess_pd_pair[s].mehrotra_tau(tau_base, w_me, tau_cap);
                            ps.tau_pd[s] = tt; db[1] = d;
                        }
                        if ps.bess_e_pair[s].is_ineq() {
                            let (tt, d) = ps.bess_e_pair[s].mehrotra_tau(tau_base, w_me, tau_cap);
                            ps.tau_e[s] = tt; db[2] = d;
                        }
                        ps.bess_db[s] = db;
                        let drc = -db[0] * bs.inv_c;
                        let drd = -db[1] * bs.inv_d;
                        let dr_soc = dt * sp.eta_c * drc - (dt / sp.eta_d) * drd;
                        let dr_e = -db[2];
                        let dr_eff = if t + 1 == t_len { dr_soc - dr_e / bs.d_e } else { dr_soc };
                        ps.rhs_cor[sp.bus][2] -= (drd - drc) + (bs.alpha / bs.beta_eff) * dr_eff;
                    }
                };
                if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 16_000 { get_pool(self.n_threads) } else { None } {
                    pool.run_chunks(t_len, self.n_threads, cor_one);
                } else {
                    for t in 0..t_len { cor_one(t); }
                }
            }
            if ns > 0 && m_iface > 0 {
                for t in 0..t_len {
                    let dt = self.dt_t[t];
                    let ps = &self.periods[t];
                    for s in 0..ns {
                        let sp = self.bess[s];
                        let bs = ps.bess_step[s];
                        let db = ps.bess_db[s];
                        let drc = -db[0] * bs.inv_c;
                        let drd = -db[1] * bs.inv_d;
                        let dr_soc = dt * sp.eta_c * drc - (dt / sp.eta_d) * drd;
                        let dr_e = -db[2];
                        let dr_eff = if t + 1 == t_len { dr_soc - dr_e / bs.d_e } else { dr_soc };
                        if t < m_iface {
                            self.h_cor[t * mc + nr + s] += dr_e + dr_soc / bs.beta;
                        }
                        if t > 0 {
                            self.h_cor[(t - 1) * mc + nr + s] -= dr_eff / bs.beta_eff;
                        }
                    }
                }
            }
            for t in 0..m_iface {
                for rg in 0..nr {
                    let pair = &self.ramp_pairs[t][rg];
                    let mut db_r = 0.0;
                    if pair.is_ineq() {
                        let (tt, d) = pair.mehrotra_tau(tau_base, w_me, tau_cap);
                        self.tau_ramp[t][rg] = tt;
                        db_r = d;
                    }
                    self.ramp_db[t][rg] = db_r;
                    if db_r != 0.0 {
                        let g = self.ramp_gens[rg];
                        let bi = self.gen[g][0] as usize;
                        let inv_t = self.periods[t].gen_step[g][0].inv;
                        let inv_tp1 = self.periods[t + 1].gen_step[g][0].inv;
                        self.periods[t].rhs_cor[bi][2] -= db_r * inv_t;
                        self.periods[t + 1].rhs_cor[bi][2] += db_r * inv_tp1;
                    }
                }
            }
            for t in 0..m_iface {
                for rg in 0..nr {
                    let g = self.ramp_gens[rg];
                    let rs = self.ramp_steps[t][rg];
                    let db_r_cur = self.ramp_db[t][rg];
                    let db_r_prev = if t > 0 { self.ramp_db[t - 1][rg] } else { 0.0 };
                    let db_r_next = if t + 1 < m_iface { self.ramp_db[t + 1][rg] } else { 0.0 };
                    let dr_t = (-self.periods[t].gen_db[g][0] + db_r_cur - db_r_prev) * self.periods[t].gen_step[g][0].inv;
                    let dr_tp1 = (-self.periods[t + 1].gen_db[g][0] + db_r_next - db_r_cur) * self.periods[t + 1].gen_step[g][0].inv;
                    self.h_cor[t * mc + rg] += rs.sqrt_w * (dr_t + dr_tp1);
                }
            }
            for wi in 0..nw {
                let ws = self.energy_windows[wi];
                let es = self.ewin_steps[wi];
                let st = &self.ewin_states[wi];
                let mut tw = [0.0; 4];
                if es.active {
                    if ws.e_max.is_finite() {
                        tw[0] = (tau_base - w_me * st.ub.int_bound.ds * st.ub.int_bound.dz).clamp(0.0, tau_cap);
                        if ws.c_e_ub.is_finite() {
                            tw[1] = (tau_base - w_me * st.ub.int_e.ds * st.ub.int_e.dz).clamp(0.0, tau_cap);
                        }
                    }
                    if ws.e_min.is_finite() {
                        tw[2] = (tau_base - w_me * st.lb.int_bound.ds * st.lb.int_bound.dz).clamp(0.0, tau_cap);
                        if ws.c_e_lb.is_finite() {
                            tw[3] = (tau_base - w_me * st.lb.int_e.ds * st.lb.int_e.dz).clamp(0.0, tau_cap);
                        }
                    }
                }
                self.tau_ewin[wi] = tw;
                let mut dr_sum = 0.0;
                let g = ws.gen_idx;
                for t in ws.t_start..=ws.t_end {
                    let mut db_r_diff = 0.0;
                    if let Some(rg) = self.gen_to_ramp[g] {
                        if t < m_iface { db_r_diff += self.ramp_db[t][rg]; }
                        if t > 0 { db_r_diff -= self.ramp_db[t - 1][rg]; }
                    }
                    let dr_g = (-self.periods[t].gen_db[g][0] + db_r_diff) * self.periods[t].gen_step[g][0].inv;
                    dr_sum += self.dt_t[t] * dr_g;
                }
                self.r_e_cor[wi] = ewin_delta_r_raw(&ws, &es, st, tw) - dr_sum;
            }

            // Save total RHS before solve_coupled_with_factors overwrites rhs_cor/h_cor/r_e_cor
            {
                let periods_ptr = self.periods.as_mut_ptr() as usize;
                let sum_one = |t: usize| {
                    let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
                    for i in 0..nb {
                        for j in 0..4 { ps.rhs_total[i][j] = ps.pf.rhs_orig[i][j] + ps.rhs_cor[i][j]; }
                    }
                };
                if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 40_000 { get_pool(self.n_threads) } else { None } {
                    pool.run_chunks(t_len, self.n_threads, sum_one);
                } else {
                    for t in 0..t_len { sum_one(t); }
                }
            }
            for t in 0..m_iface {
                for j in 0..mc { self.h_total[t * mc + j] = self.h_rhs[t][j] + self.h_cor[t * mc + j]; }
            }
            for wi in 0..nw {
                self.r_e_total[wi] = self.r_e_rhs[wi] + self.r_e_cor[wi];
            }

            // 3. Solve coupled corrector using stored spatial + temporal (+ energy border) factors
            self.solve_coupled_with_factors();
            let mut per_dx = vec![0.0f64; t_len];
            let all_fin_cor = AtomicBool::new(true);
            {
                let periods_ptr = self.periods.as_mut_ptr() as usize;
                let dx_ptr = per_dx.as_mut_ptr() as usize;
                let add_one = |t: usize| {
                    let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
                    let mut dm = 0.0f64;
                    for i in 0..nb {
                        for j in 0..4 {
                            let v = ps.dx_cur[i][j] + ps.rhs_cor[i][j];
                            if !v.is_finite() {
                                all_fin_cor.store(false, Ordering::Relaxed);
                                return;
                            }
                            ps.dx_cur[i][j] = v;
                        }
                        dm = dm.max(ps.dx_cur[i][0].abs()).max(ps.dx_cur[i][1].abs());
                    }
                    unsafe { *(dx_ptr as *mut f64).add(t) = dm; }
                };
                if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 40_000 { get_pool(self.n_threads) } else { None } {
                    pool.run_chunks(t_len, self.n_threads, add_one);
                } else {
                    for t in 0..t_len { add_one(t); }
                }
            }
            if !all_fin_cor.load(Ordering::Acquire) { return None; }
            let dx_max = per_dx.into_iter().fold(0.0f64, f64::max);
            for idx in 0..self.dz_cur.len() {
                let v = self.dz_cur[idx] + self.h_cor[idx];
                if !v.is_finite() { return None; }
                self.dz_cur[idx] = v;
            }
            for idx in 0..nw {
                let v = self.dpsi_cur[idx] + self.r_e_cor[idx];
                if !v.is_finite() { return None; }
                self.dpsi_cur[idx] = v;
            }
            let need_refine = check_res
                || (any_eq && (err < 1e-2 || dx_max > 2.5 || last_alpha < 0.10 || max_diag_all > 1e12));
            if need_refine {
                let lin_res = self.refine_coupled(err, tol);
                if !lin_res.is_finite() || lin_res > 0.05 * err.max(tol) {
                    return Some((0.0, 0.0, true));
                }
            }

            let (st, _, _) = self.eval_all_directions(false, None, 0.995);
            step = st;

            // 4. Lower-only Gondzio MCC when step is pinched (parallelized across T periods)
            let alpha_min = step[0].min(step[1]);
            if alpha_min > 0.02 && alpha_min < 0.80 {
                let delta_a = (0.10_f64).max(0.25 * (1.0 - alpha_min));
                let ap_try = (step[0] + delta_a).min(1.0);
                let ad_try = (step[1] + delta_a).min(1.0);
                let lo_box = 0.1 * tau_base;
                let dtau_lim = 5.0 * tau_base.max(1e-12);
                self.h_cor.fill(0.0);
                self.r_e_cor.fill(0.0);
                let any_nz_atom = AtomicBool::new(false);
                let has_soft_th = self.has_soft_thermal;
                let has_soft_pq = self.has_soft_pq;
                for ps in &mut self.periods {
                    ps.ensure_mcc_buffers(nb, ne, ng, ns, n_dc, has_soft_pq, has_soft_th);
                }

                {
                    let periods_ptr = self.periods.as_mut_ptr() as usize;
                    let dt_ref = &self.dt_t;
                    let lines_all = self.lines.as_slice();
                    let lines_period_ref = self.lines_period.as_deref();
                    let gen_spec = &self.gen;
                    let ends_ref = &self.ends;
                    let th_soft_spec = &self.thermal_soft_spec;
                    let bpq_spec = &self.bus_pq_soft_spec;
                    let hvdc_specs_ref = &self.hvdc_specs;
                    let bess_spec = &self.bess;

                    let mcc_one = |t: usize| {
                        let dt = dt_ref[t];
                        let lines_t = match lines_period_ref {
                            Some(lp) => &lp[t * ne..(t + 1) * ne],
                            None => lines_all,
                        };
                        let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
                        ps.rhs_cor.fill([0.0; 4]);
                        let mut nz_t = false;
                        for i in 0..nb {
                            for j in 0..2 {
                                let pair = &ps.boxes[i][j];
                                if pair.is_ineq() {
                                    let (dt_p, ddb) = pair.mcc_dtau(ap_try, ad_try, lo_box, dtau_lim);
                                    ps.tau_box_try[i][j] = [ps.tau_box[i][j][0] + dt_p[0], ps.tau_box[i][j][1] + dt_p[1]];
                                    if dt_p[0] != 0.0 || dt_p[1] != 0.0 {
                                        nz_t = true;
                                        ps.rhs_cor[i][j] -= ddb;
                                    }
                                }
                            }
                        }
                        for g in 0..ng {
                            let i = gen_spec[g][0] as usize;
                            for j in 0..2 {
                                let pair = &ps.generators[g][j];
                                if pair.is_ineq() {
                                    let (dt_p, ddb) = pair.mcc_dtau(ap_try, ad_try, lo_box, dtau_lim);
                                    ps.tau_gen_try[g][j] = [ps.tau_gen[g][j][0] + dt_p[0], ps.tau_gen[g][j][1] + dt_p[1]];
                                    if dt_p[0] != 0.0 || dt_p[1] != 0.0 {
                                        nz_t = true;
                                        ps.gen_db_try[g][j] = ps.gen_db[g][j] + ddb;
                                        ps.rhs_cor[i][j + 2] += ddb * ps.gen_step[g][j].inv;
                                    } else {
                                        ps.gen_db_try[g][j] = ps.gen_db[g][j];
                                    }
                                } else {
                                    ps.gen_db_try[g][j] = ps.gen_db[g][j];
                                }
                            }
                        }
                        for e in 0..ne {
                            if !lines_t[e][8].is_finite() { continue; }
                            let pair = &ps.lines[e];
                            let dt0 = mcc_dt(pair[0].slack + ap_try * pair[0].ds, pair[0].z + ad_try * pair[0].dz, lo_box, dtau_lim);
                            let dt1 = mcc_dt(pair[1].slack + ap_try * pair[1].ds, pair[1].z + ad_try * pair[1].dz, lo_box, dtau_lim);
                            ps.tau_line_try[e] = [ps.tau_line[e][0] + dt0, ps.tau_line[e][1] + dt1];
                            if has_soft_th && ps.thermal_soft_step[e].active {
                                let w1 = th_soft_spec[t * ne + e].w1;
                                let st = &ps.line_soft[e];
                                let (dtl1, dth1) = if w1 > 0.0 {
                                    (
                                        mcc_dt(st.p1.lo.slack + ap_try * st.p1.lo.ds, st.p1.lo.z + ad_try * st.p1.lo.dz, lo_box, dtau_lim),
                                        mcc_dt(st.p1.hi.slack + ap_try * st.p1.hi.ds, st.p1.hi.z + ad_try * st.p1.hi.dz, lo_box, dtau_lim),
                                    )
                                } else { (0.0, 0.0) };
                                let dt2 = mcc_dt(st.p2.slack + ap_try * st.p2.ds, st.p2.z + ad_try * st.p2.dz, lo_box, dtau_lim);
                                ps.tau_tsoft_try[e] = [
                                    ps.tau_tsoft[e][0] + dtl1,
                                    ps.tau_tsoft[e][1] + dth1,
                                    ps.tau_tsoft[e][2] + dt2,
                                ];
                                if dt0 != 0.0 || dt1 != 0.0 || dtl1 != 0.0 || dth1 != 0.0 || dt2 != 0.0 {
                                    nz_t = true;
                                    let ts = ps.thermal_step[e];
                                    let (db0, db1) = ps.thermal_soft_step[e].delta_mu_soft(st, w1, [dt0, dt1], [dtl1, dth1, dt2]);
                                    let [a, b] = ends_ref[e];
                                    ps.rhs_cor[a][0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                                    ps.rhs_cor[a][1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                                    ps.rhs_cor[b][0] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                                    ps.rhs_cor[b][1] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                                }
                            } else if dt0 != 0.0 || dt1 != 0.0 {
                                nz_t = true;
                                let ts = ps.thermal_step[e];
                                let dq0 = dt0 / ts.denom[0]; let dq1 = dt1 / ts.denom[1];
                                let db0 = (dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho;
                                let db1 = (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho;
                                let [a, b] = ends_ref[e];
                                ps.rhs_cor[a][0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                                ps.rhs_cor[a][1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                                ps.rhs_cor[b][0] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                                ps.rhs_cor[b][1] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                            }
                        }
                        for e in 0..ne {
                            let (row, pair) = &ps.angles[e];
                            if pair.hi.slack > 0.0 {
                                let eps = Pair::angle_eps(row[0], row[1]);
                                let lo_a0 = lo_box.max(eps * pair.lo.z);
                                let lo_a1 = lo_box.max(eps * pair.hi.z);
                                let dtl = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_a0, dtau_lim);
                                let dth = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_a1, dtau_lim);
                                ps.tau_ang_try[e] = [ps.tau_ang[e][0] + dtl, ps.tau_ang[e][1] + dth];
                                if dtl != 0.0 || dth != 0.0 {
                                    nz_t = true;
                                    let db = dth * pair.hi.inv_denom - dtl * pair.lo.inv_denom;
                                    let [a, b] = ends_ref[e];
                                    ps.rhs_cor[a][1] -= db; ps.rhs_cor[b][1] += db;
                                }
                            }
                        }
                        if has_soft_pq {
                            let mk_dtau = |ch: &BusPqChanState, w1: f64| -> (BusPqChanTau, bool) {
                                let (pl, ph) = if w1 > 0.0 {
                                    (
                                        mcc_dt(ch.pos.p1.lo.slack + ap_try * ch.pos.p1.lo.ds, ch.pos.p1.lo.z + ad_try * ch.pos.p1.lo.dz, lo_box, dtau_lim),
                                        mcc_dt(ch.pos.p1.hi.slack + ap_try * ch.pos.p1.hi.ds, ch.pos.p1.hi.z + ad_try * ch.pos.p1.hi.dz, lo_box, dtau_lim),
                                    )
                                } else { (0.0, 0.0) };
                                let p2 = mcc_dt(ch.pos.p2.slack + ap_try * ch.pos.p2.ds, ch.pos.p2.z + ad_try * ch.pos.p2.dz, lo_box, dtau_lim);
                                let (nl, nh) = if w1 > 0.0 {
                                    (
                                        mcc_dt(ch.neg.p1.lo.slack + ap_try * ch.neg.p1.lo.ds, ch.neg.p1.lo.z + ad_try * ch.neg.p1.lo.dz, lo_box, dtau_lim),
                                        mcc_dt(ch.neg.p1.hi.slack + ap_try * ch.neg.p1.hi.ds, ch.neg.p1.hi.z + ad_try * ch.neg.p1.hi.dz, lo_box, dtau_lim),
                                    )
                                } else { (0.0, 0.0) };
                                let n2 = mcc_dt(ch.neg.p2.slack + ap_try * ch.neg.p2.ds, ch.neg.p2.z + ad_try * ch.neg.p2.dz, lo_box, dtau_lim);
                                let nz = pl != 0.0 || ph != 0.0 || p2 != 0.0 || nl != 0.0 || nh != 0.0 || n2 != 0.0;
                                ([pl, ph, p2, nl, nh, n2], nz)
                            };
                            for i in 0..nb {
                                let sp = bpq_spec[t * nb + i];
                                if sp.p.enabled {
                                    let (dtp, nz) = mk_dtau(&ps.bus_pq_soft[i].p, sp.p.w1);
                                    for k in 0..6 { ps.tau_bpq_p_try[i][k] = ps.tau_bpq_p[i][k] + dtp[k]; }
                                    if nz {
                                        nz_t = true;
                                        ps.rhs_cor[i][2] += bus_pq_chan_delta_rhs(&ps.bus_pq_soft[i].p, &ps.bus_pq_step[i].p, sp.p.w1, dtp);
                                    }
                                }
                                if sp.q.enabled {
                                    let (dtq, nz) = mk_dtau(&ps.bus_pq_soft[i].q, sp.q.w1);
                                    for k in 0..6 { ps.tau_bpq_q_try[i][k] = ps.tau_bpq_q[i][k] + dtq[k]; }
                                    if nz {
                                        nz_t = true;
                                        ps.rhs_cor[i][3] += bus_pq_chan_delta_rhs(&ps.bus_pq_soft[i].q, &ps.bus_pq_step[i].q, sp.q.w1, dtq);
                                    }
                                }
                            }
                        }
                        for d in 0..n_dc {
                            let sp = &hvdc_specs_ref[d];
                            let (dtau, nz) = hvdc_mcc_dtau(sp, &ps.hvdc[d], ap_try, ad_try, lo_box, dtau_lim);
                            for k in 0..12 { ps.tau_hvdc_try[d][k] = ps.tau_hvdc[d][k] + dtau[k]; }
                            if nz {
                                nz_t = true;
                                hvdc_apply_delta_rhs(sp, &ps.hvdc_step[d], &ps.hvdc[d], dtau, &mut ps.rhs_cor);
                            }
                        }
                        for s in 0..ns {
                            let sp = bess_spec[s];
                            let bs = ps.bess_step[s];
                            let mut ddb = [0.0; 3];
                            if ps.bess_pc_pair[s].is_ineq() {
                                let (dt_p, d) = ps.bess_pc_pair[s].mcc_dtau(ap_try, ad_try, lo_box, dtau_lim);
                                ps.tau_pc_try[s] = [ps.tau_pc[s][0] + dt_p[0], ps.tau_pc[s][1] + dt_p[1]];
                                if dt_p[0] != 0.0 || dt_p[1] != 0.0 { nz_t = true; ddb[0] = d; }
                            }
                            if ps.bess_pd_pair[s].is_ineq() {
                                let (dt_p, d) = ps.bess_pd_pair[s].mcc_dtau(ap_try, ad_try, lo_box, dtau_lim);
                                ps.tau_pd_try[s] = [ps.tau_pd[s][0] + dt_p[0], ps.tau_pd[s][1] + dt_p[1]];
                                if dt_p[0] != 0.0 || dt_p[1] != 0.0 { nz_t = true; ddb[1] = d; }
                            }
                            if ps.bess_e_pair[s].is_ineq() {
                                let (dt_p, d) = ps.bess_e_pair[s].mcc_dtau(ap_try, ad_try, lo_box, dtau_lim);
                                ps.tau_e_try[s] = [ps.tau_e[s][0] + dt_p[0], ps.tau_e[s][1] + dt_p[1]];
                                if dt_p[0] != 0.0 || dt_p[1] != 0.0 { nz_t = true; ddb[2] = d; }
                            }
                            for c in 0..3 { ps.bess_db_try[s][c] = ps.bess_db[s][c] + ddb[c]; }
                            if ddb[0] != 0.0 || ddb[1] != 0.0 || ddb[2] != 0.0 {
                                let drc = -ddb[0] * bs.inv_c;
                                let drd = -ddb[1] * bs.inv_d;
                                let dr_soc = dt * sp.eta_c * drc - (dt / sp.eta_d) * drd;
                                let dr_e = -ddb[2];
                                let dr_eff = if t + 1 == t_len { dr_soc - dr_e / bs.d_e } else { dr_soc };
                                ps.rhs_cor[sp.bus][2] -= (drd - drc) + (bs.alpha / bs.beta_eff) * dr_eff;
                            }
                        }
                        if nz_t { any_nz_atom.store(true, Ordering::Relaxed); }
                    };
                    if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 16_000 { get_pool(self.n_threads) } else { None } {
                        pool.run_chunks(t_len, self.n_threads, mcc_one);
                    } else {
                        for t in 0..t_len { mcc_one(t); }
                    }
                }
                let mut any_nz = any_nz_atom.load(Ordering::Acquire);
                if ns > 0 && m_iface > 0 {
                    for t in 0..t_len {
                        let dt = self.dt_t[t];
                        let ps = &self.periods[t];
                        for s in 0..ns {
                            let ddb = [
                                ps.bess_db_try[s][0] - ps.bess_db[s][0],
                                ps.bess_db_try[s][1] - ps.bess_db[s][1],
                                ps.bess_db_try[s][2] - ps.bess_db[s][2],
                            ];
                            if ddb[0] != 0.0 || ddb[1] != 0.0 || ddb[2] != 0.0 {
                                let sp = self.bess[s];
                                let bs = ps.bess_step[s];
                                let drc = -ddb[0] * bs.inv_c;
                                let drd = -ddb[1] * bs.inv_d;
                                let dr_soc = dt * sp.eta_c * drc - (dt / sp.eta_d) * drd;
                                let dr_e = -ddb[2];
                                let dr_eff = if t + 1 == t_len { dr_soc - dr_e / bs.d_e } else { dr_soc };
                                if t < m_iface {
                                    self.h_cor[t * mc + nr + s] += dr_e + dr_soc / bs.beta;
                                }
                                if t > 0 {
                                    self.h_cor[(t - 1) * mc + nr + s] -= dr_eff / bs.beta_eff;
                                }
                            }
                        }
                    }
                }
                for t in 0..m_iface {
                    for rg in 0..nr {
                        let pair = &self.ramp_pairs[t][rg];
                        let mut ddb_r = 0.0;
                        if pair.is_ineq() {
                            let (dt_p, d) = pair.mcc_dtau(ap_try, ad_try, lo_box, dtau_lim);
                            self.tau_ramp_try[t][rg] = [self.tau_ramp[t][rg][0] + dt_p[0], self.tau_ramp[t][rg][1] + dt_p[1]];
                            if dt_p[0] != 0.0 || dt_p[1] != 0.0 {
                                any_nz = true;
                                ddb_r = d;
                            }
                        }
                        self.ramp_db_try[t][rg] = self.ramp_db[t][rg] + ddb_r;
                        if ddb_r != 0.0 {
                            let g = self.ramp_gens[rg];
                            let bi = self.gen[g][0] as usize;
                            let inv_t = self.periods[t].gen_step[g][0].inv;
                            let inv_tp1 = self.periods[t + 1].gen_step[g][0].inv;
                            self.periods[t].rhs_cor[bi][2] -= ddb_r * inv_t;
                            self.periods[t + 1].rhs_cor[bi][2] += ddb_r * inv_tp1;
                        }
                    }
                }
                for t in 0..m_iface {
                    for rg in 0..nr {
                        let g = self.ramp_gens[rg];
                        let rs = self.ramp_steps[t][rg];
                        let ddb_r_cur = self.ramp_db_try[t][rg] - self.ramp_db[t][rg];
                        let ddb_r_prev = if t > 0 { self.ramp_db_try[t - 1][rg] - self.ramp_db[t - 1][rg] } else { 0.0 };
                        let ddb_r_next = if t + 1 < m_iface { self.ramp_db_try[t + 1][rg] - self.ramp_db[t + 1][rg] } else { 0.0 };
                        let ddb_gt = self.periods[t].gen_db_try[g][0] - self.periods[t].gen_db[g][0];
                        let ddb_gtp1 = self.periods[t + 1].gen_db_try[g][0] - self.periods[t + 1].gen_db[g][0];
                        let ddr_t = (-ddb_gt + ddb_r_cur - ddb_r_prev) * self.periods[t].gen_step[g][0].inv;
                        let ddr_tp1 = (-ddb_gtp1 + ddb_r_next - ddb_r_cur) * self.periods[t + 1].gen_step[g][0].inv;
                        if ddr_t != 0.0 || ddr_tp1 != 0.0 {
                            self.h_cor[t * mc + rg] += rs.sqrt_w * (ddr_t + ddr_tp1);
                        }
                    }
                }
                for wi in 0..nw {
                    let ws = self.energy_windows[wi];
                    let es = self.ewin_steps[wi];
                    let st = &self.ewin_states[wi];
                    let mut dtw = [0.0; 4];
                    if es.active {
                        if ws.e_max.is_finite() {
                            dtw[0] = mcc_dt(st.ub.int_bound.slack + ap_try * st.ub.int_bound.ds, st.ub.int_bound.z + ad_try * st.ub.int_bound.dz, lo_box, dtau_lim);
                            if ws.c_e_ub.is_finite() {
                                dtw[1] = mcc_dt(st.ub.int_e.slack + ap_try * st.ub.int_e.ds, st.ub.int_e.z + ad_try * st.ub.int_e.dz, lo_box, dtau_lim);
                            }
                        }
                        if ws.e_min.is_finite() {
                            dtw[2] = mcc_dt(st.lb.int_bound.slack + ap_try * st.lb.int_bound.ds, st.lb.int_bound.z + ad_try * st.lb.int_bound.dz, lo_box, dtau_lim);
                            if ws.c_e_lb.is_finite() {
                                dtw[3] = mcc_dt(st.lb.int_e.slack + ap_try * st.lb.int_e.ds, st.lb.int_e.z + ad_try * st.lb.int_e.dz, lo_box, dtau_lim);
                            }
                        }
                    }
                    for k in 0..4 {
                        self.tau_ewin_try[wi][k] = self.tau_ewin[wi][k] + dtw[k];
                        if dtw[k] != 0.0 { any_nz = true; }
                    }
                    let mut ddr_sum = 0.0;
                    let g = ws.gen_idx;
                    for t in ws.t_start..=ws.t_end {
                        let ddb_g = self.periods[t].gen_db_try[g][0] - self.periods[t].gen_db[g][0];
                        let mut ddb_r_diff = 0.0;
                        if let Some(rg) = self.gen_to_ramp[g] {
                            if t < m_iface { ddb_r_diff += self.ramp_db_try[t][rg] - self.ramp_db[t][rg]; }
                            if t > 0 { ddb_r_diff -= self.ramp_db_try[t - 1][rg] - self.ramp_db[t - 1][rg]; }
                        }
                        let ddr_g = (-ddb_g + ddb_r_diff) * self.periods[t].gen_step[g][0].inv;
                        ddr_sum += self.dt_t[t] * ddr_g;
                    }
                    self.r_e_cor[wi] = ewin_delta_r_raw(&ws, &es, st, dtw) - ddr_sum;
                }

                if any_nz {
                    self.solve_coupled_with_factors();
                    let all_fin_try = AtomicBool::new(true);
                    {
                        let periods_ptr = self.periods.as_mut_ptr() as usize;
                        let try_one = |t: usize| {
                            let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
                            for i in 0..nb {
                                for j in 0..4 {
                                    let v = ps.dx_cur[i][j] + ps.rhs_cor[i][j];
                                    if !v.is_finite() { all_fin_try.store(false, Ordering::Relaxed); }
                                    ps.dx_try[i][j] = v;
                                }
                            }
                        };
                        if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 40_000 { get_pool(self.n_threads) } else { None } {
                            pool.run_chunks(t_len, self.n_threads, try_one);
                        } else {
                            for t in 0..t_len { try_one(t); }
                        }
                    }
                    let mut all_fin = all_fin_try.load(Ordering::Acquire);
                    for idx in 0..self.dz_cur.len() {
                        let v = self.dz_cur[idx] + self.h_cor[idx];
                        if !v.is_finite() { all_fin = false; }
                        self.dz_try[idx] = v;
                    }
                    for idx in 0..nw {
                        let v = self.dpsi_cur[idx] + self.r_e_cor[idx];
                        if !v.is_finite() { all_fin = false; }
                        self.dpsi_try[idx] = v;
                    }
                    if all_fin {
                        let (step_try, _, _) = self.eval_all_directions(true, None, 0.995);
                        if step_try[0].min(step_try[1]) > alpha_min + 0.025 {
                            for t in 0..t_len {
                                let ps = &mut self.periods[t];
                                std::mem::swap(&mut ps.dx_cur, &mut ps.dx_try);
                                std::mem::swap(&mut ps.tau_box, &mut ps.tau_box_try);
                                std::mem::swap(&mut ps.tau_gen, &mut ps.tau_gen_try);
                                std::mem::swap(&mut ps.tau_line, &mut ps.tau_line_try);
                                std::mem::swap(&mut ps.tau_tsoft, &mut ps.tau_tsoft_try);
                                std::mem::swap(&mut ps.tau_ang, &mut ps.tau_ang_try);
                                std::mem::swap(&mut ps.gen_db, &mut ps.gen_db_try);
                                std::mem::swap(&mut ps.tau_bpq_p, &mut ps.tau_bpq_p_try);
                                std::mem::swap(&mut ps.tau_bpq_q, &mut ps.tau_bpq_q_try);
                                std::mem::swap(&mut ps.tau_hvdc, &mut ps.tau_hvdc_try);
                                std::mem::swap(&mut ps.tau_pc, &mut ps.tau_pc_try);
                                std::mem::swap(&mut ps.tau_pd, &mut ps.tau_pd_try);
                                std::mem::swap(&mut ps.tau_e, &mut ps.tau_e_try);
                                std::mem::swap(&mut ps.bess_db, &mut ps.bess_db_try);
                            }
                            std::mem::swap(&mut self.dz_cur, &mut self.dz_try);
                            std::mem::swap(&mut self.dpsi_cur, &mut self.dpsi_try);
                            std::mem::swap(&mut self.tau_ramp, &mut self.tau_ramp_try);
                            std::mem::swap(&mut self.ramp_db, &mut self.ramp_db_try);
                            std::mem::swap(&mut self.tau_ewin, &mut self.tau_ewin_try);
                            step = step_try;
                        } else {
                            recompute_adv = true;
                        }
                    }
                }
            }
        }

        // 5. Physical primal step trust guard (parallelized across T periods)
        let mut per_m = vec![(0.0f64, 0.0f64); t_len];
        {
            let periods_ref = &self.periods;
            let m_ptr = per_m.as_mut_ptr() as usize;
            let scan_one = |t: usize| {
                let mut mdv = 0.0f64;
                let mut mda = 0.0f64;
                for r in &periods_ref[t].dx_cur {
                    mdv = mdv.max(r[0].abs());
                    mda = mda.max(r[1].abs());
                }
                unsafe { *(m_ptr as *mut (f64, f64)).add(t) = (mdv, mda); }
            };
            if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 40_000 { get_pool(self.n_threads) } else { None } {
                pool.run_chunks(t_len, self.n_threads, scan_one);
            } else {
                for t in 0..t_len { scan_one(t); }
            }
        }
        let mut max_dv = 0.0f64; let mut max_da = 0.0f64;
        for &(mdv, mda) in &per_m {
            max_dv = max_dv.max(mdv);
            max_da = max_da.max(mda);
        }
        let max_dx = max_dv.max(max_da);
        if std::env::var_os("MP_DEBUG").is_some() && self.path_push > 0.0 {
            let max_dz = self.dz_cur.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            let (cr, cb) = self.coupled_residual();
            eprintln!("  INIT_STEP step=[{:.3e},{:.3e}] mdv={:.3e} mda={:.3e} mdz={:.3e} lin_res={:.3e}/{:.3e} sqd={}", step[0], step[1], max_dv, max_da, max_dz, cr, cb, self.temp_sqd_ok);
        }
        if !RECOVERY {
            if step[0] * max_dv > 0.30 { step[0] = (0.30 / max_dv).min(step[0]); }
            if step[0] * max_da > 0.65 { step[0] = (0.65 / max_da).min(step[0]); }
        }

        // If MCC was rejected, restore exact (ds, dz) for dx_cur before advancing
        if recompute_adv {
            let _ = self.eval_all_directions(false, None, 0.995);
        }

        // 6. Parallel advance of all primal, dual, and slack variables across all T periods
        let mut per_pc = vec![(0.0f64, 0usize); t_len];
        {
            let periods_ptr = self.periods.as_mut_ptr() as usize;
            let bus_ptr = bus.as_mut_ptr() as usize;
            let gen_ptr = gen.as_mut_ptr() as usize;
            let bess_ptr = bess_state.as_mut_ptr() as usize;
            let pc_ptr = per_pc.as_mut_ptr() as usize;
            let dt_ref = &self.dt_t;
            let lines_all = self.lines.as_slice();
            let lines_period_ref = self.lines_period.as_deref();
            let gen_spec = &self.gen;
            let gen_to_ramp = &self.gen_to_ramp;
            let dz_cur_ref = &self.dz_cur;
            let ramp_steps_ref = &self.ramp_steps;
            let ramp_db_sl: &[Vec<f64>] = if RECOVERY { &[] } else { &self.ramp_db };
            let dpsi_cur_ref = &self.dpsi_cur;
            let gt_win_ptr_ref = &self.gt_win_ptr;
            let gt_win_idx_ref = &self.gt_win_idx;
            let has_soft_th = self.has_soft_thermal;
            let th_soft_spec = &self.thermal_soft_spec;
            let has_soft_pq = self.has_soft_pq;
            let bpq_spec = &self.bus_pq_soft_spec;
            let hvdc_specs_ref = &self.hvdc_specs;
            let bess_spec = &self.bess;

            let adv_one = |t: usize| {
                let dt = dt_ref[t];
                let lines_t = match lines_period_ref {
                    Some(lp) => &lp[t * ne..(t + 1) * ne],
                    None => lines_all,
                };
                let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
                let bus_t = unsafe { slice::from_raw_parts_mut((bus_ptr as *mut [f64; 6]).add(t * nb), nb) };
                let gen_t = unsafe { slice::from_raw_parts_mut((gen_ptr as *mut V).add(t * ng), ng) };
                let bess_t = if ns > 0 {
                    unsafe { slice::from_raw_parts_mut((bess_ptr as *mut [f64; 7]).add(t * ns), ns) }
                } else {
                    &mut []
                };
                let mut prod_t = 0.0f64;
                let mut cnt_t = 0usize;

                for (row, pair) in &mut ps.angles {
                    if pair.hi.slack > 0.0 {
                        row[2] = pair.hi.advance(step) - pair.lo.advance(step);
                        let eps = Pair::angle_eps(row[0], row[1]);
                        prod_t += pair.lo.z * (pair.lo.slack - eps).max(0.0) + pair.hi.z * (pair.hi.slack - eps).max(0.0);
                        cnt_t += 2;
                    } else {
                        row[2] = 0.0;
                    }
                }
                for i in 0..nb {
                    let x = &mut bus_t[i];
                    for j in 0..2 {
                        x[j] += step[0] * ps.dx_cur[i][j];
                        x[j + 2] += step[1] * ps.dx_cur[i][j + 2];
                        let pair = &mut ps.boxes[i][j];
                        if pair.is_ineq() {
                            let (m, p, c) = pair.advance_pair(step);
                            x[j + 4] = m;
                            prod_t += p;
                            cnt_t += c;
                        } else {
                            let proposed = ps.box_step[i][j].at(ps.dx_cur[i][j]);
                            x[j + 4] += step[1] * (proposed - x[j + 4]);
                        }
                    }
                }
                for g in 0..ng {
                    let i = gen_spec[g][0] as usize;
                    let x = &mut gen_t[g];
                    for j in 0..2 {
                        let db = if RECOVERY { 0.0 } else { ps.gen_db[g][j] };
                        let delta = if j == 0 {
                            Self::unpack_gen_p_dir(
                                t, t_len, dt, ng, g, gen_to_ramp, &ps.gen_step[g][0],
                                ps.dx_cur[i][2], db, dz_cur_ref, mc, ramp_steps_ref, ramp_db_sl,
                                dpsi_cur_ref, gt_win_ptr_ref, gt_win_idx_ref,
                            )
                        } else {
                            let s = ps.gen_step[g][1];
                            (s.r - s.inv * db) - s.inv * ps.dx_cur[i][3]
                        };
                        x[j] += step[0] * delta;
                        let pair = &mut ps.generators[g][j];
                        if pair.is_ineq() {
                            let (m, p, c) = pair.advance_pair(step);
                            x[j + 2] = m;
                            prod_t += p;
                            cnt_t += c;
                        } else {
                            x[j + 2] += step[1] * (ps.gen_step[g][j].bound.at(delta) - x[j + 2]);
                        }
                    }
                }
                for e in 0..ne {
                    if !lines_t[e][8].is_finite() { continue; }
                    for j in 0..2 {
                        let s = &mut ps.lines[e][j];
                        ps.thermal_sorted[e][j] = s.advance(step);
                        prod_t += s.z * s.slack;
                        cnt_t += 1;
                    }
                    if has_soft_th && ps.thermal_soft_step[e].active {
                        let w1 = th_soft_spec[t * ne + e].w1;
                        let (p, c) = ps.line_soft[e].advance(step, w1);
                        prod_t += p;
                        cnt_t += c;
                    }
                }
                if has_soft_pq {
                    for i in 0..nb {
                        let sp = bpq_spec[t * nb + i];
                        if sp.p.enabled {
                            let (p1, c1) = advance_bus_pq_side(&mut ps.bus_pq_soft[i].p.pos, sp.p.w1, step);
                            let (p2, c2) = advance_bus_pq_side(&mut ps.bus_pq_soft[i].p.neg, sp.p.w1, step);
                            prod_t += p1 + p2;
                            cnt_t += c1 + c2;
                        }
                        if sp.q.enabled {
                            let (p1, c1) = advance_bus_pq_side(&mut ps.bus_pq_soft[i].q.pos, sp.q.w1, step);
                            let (p2, c2) = advance_bus_pq_side(&mut ps.bus_pq_soft[i].q.neg, sp.q.w1, step);
                            prod_t += p1 + p2;
                            cnt_t += c1 + c2;
                        }
                    }
                }
                for d in 0..n_dc {
                    let (p, c) = advance_hvdc(&hvdc_specs_ref[d], &ps.hvdc_step[d], &mut ps.hvdc[d], step);
                    prod_t += p;
                    cnt_t += c;
                }
                for s in 0..ns {
                    let sp = &bess_spec[s];
                    let d_lp = ps.dx_cur[sp.bus][2];
                    let dz_prev_e = if t > 0 { dz_cur_ref[(t - 1) * mc + nr + s] } else { 0.0 };
                    let dz_cur_e = if t < m_iface { dz_cur_ref[t * mc + nr + s] } else { 0.0 };
                    let db = if RECOVERY { [0.0; 3] } else { ps.bess_db[s] };
                    let (d_pc, d_pd, d_e, d_gamma) = Self::unpack_bess_dir(
                        t, t_len, dt, sp, &ps.bess_step[s], d_lp, dz_prev_e, dz_cur_e, db,
                    );
                    let bt = &mut bess_t[s];
                    bt[0] += step[0] * d_pc;
                    bt[1] += step[0] * d_pd;
                    bt[2] += step[0] * d_e;
                    bt[3] += step[1] * d_gamma;
                    let mut upd_pair = |pair: &mut Pair, bound: Bound, delta: f64, cur_mu: f64| -> f64 {
                        if pair.is_ineq() {
                            let (m_new, p, c) = pair.advance_pair(step);
                            prod_t += p;
                            cnt_t += c;
                            m_new
                        } else {
                            cur_mu + step[1] * (bound.at(delta) - cur_mu)
                        }
                    };
                    bt[4] = upd_pair(&mut ps.bess_pc_pair[s], ps.bess_step[s].bc, d_pc, bt[4]);
                    bt[5] = upd_pair(&mut ps.bess_pd_pair[s], ps.bess_step[s].bd, d_pd, bt[5]);
                    bt[6] = upd_pair(&mut ps.bess_e_pair[s], ps.bess_step[s].be, d_e, bt[6]);
                }
                unsafe { *(pc_ptr as *mut (f64, usize)).add(t) = (prod_t, cnt_t); }
            };
            if let Some(pool) = if self.n_threads > 1 && t_len >= 2 && t_len * nb >= 16_000 { get_pool(self.n_threads) } else { None } {
                pool.run_chunks(t_len, self.n_threads, adv_one);
            } else {
                for t in 0..t_len { adv_one(t); }
            }
        }
        let mut new_prod = 0.0f64;
        let mut new_cnt = 0usize;
        for &(p, c) in &per_pc {
            new_prod += p;
            new_cnt += c;
        }

        for t in 0..m_iface {
            for rg in 0..nr {
                let pair = &mut self.ramp_pairs[t][rg];
                if pair.is_ineq() {
                    let (m, p, c) = pair.advance_pair(step);
                    nu_ramp[t * nr + rg] = m;
                    new_prod += p;
                    new_cnt += c;
                } else {
                    nu_ramp[t * nr + rg] = 0.0;
                }
            }
        }

        for wi in 0..nw {
            let (p, c) = advance_ewin(&self.energy_windows[wi], &self.ewin_steps[wi], &mut self.ewin_states[wi], step);
            new_prod += p;
            new_cnt += c;
        }

        let old_target = self.path_target;
        let center_mult = if RECOVERY { 0.45 } else { 0.15 };
        self.path_target = (center_mult * new_prod / (new_cnt.max(1) as f64)).max(tau_floor);
        if RECOVERY && res > 1e-3 && res > 10.0 * old_target {
            self.path_target = self.path_target.max(old_target);
        }
        self.path_push = 0.0;
        Some((step[0].min(step[1]), max_dx, false))
    }

    fn run_ipm_loop<const RECOVERY: bool>(
        &mut self,
        load: &[[f64; 2]],
        bus: &mut [[f64; 6]],
        gen: &mut [V],
        bess_state: &mut [[f64; 7]],
        nu_ramp: &mut [f64],
        steps: usize,
        damping: f64,
        tol: f64,
        push: f64,
        trace: &mut [f64],
        force_inertia: bool,
    ) -> i32 {
        let nb = self.buses.len();
        let t_len = self.t_len;
        let tau_floor = (0.1 * tol * tol).clamp(1e-17, 1e-13);
        self.path_push = push;
        self.path_target = push * push;
        let mut reg = damping;
        let mut last_reg = 0.0;
        let mut thermal_cap = THERMAL_HESS_CAP;
        let mut last_alpha = 0.0f64;
        let mut last_max_dx = f64::INFINITY;
        let mut prev_err = f64::INFINITY;
        let mut rec_polish = false;
        let mut inertia_active = RECOVERY || force_inertia;
        let mut inertia_age = 0usize;
        let mut err_hist: Vec<f64> = Vec::with_capacity(steps + 1);
        let mut stall_streak = 0usize;
        let mut was_retry = false;

        let prof = std::env::var_os("MP_PROFILE").is_some();
        let mut t_assem = 0.0f64;
        let mut t_sp_fac = 0.0f64;
        let mut t_schur_g = 0.0f64;
        let mut t_tmp_fac = 0.0f64;
        let mut t_meh = 0.0f64;

        for k in 0..=steps {
            if let Some(dl) = self.deadline {
                if std::time::Instant::now() >= dl {
                    return -(k as i32) - 1;
                }
            }
            let target_rhs = if RECOVERY && !rec_polish { self.path_target.max(tau_floor) } else { 0.0 };
            let ts0 = if prof { Some(std::time::Instant::now()) } else { None };
            let (err, angle_viol, res) = self.assemble_all(
                load, bus, gen, bess_state, nu_ramp, reg, thermal_cap, target_rhs,
            );
            if let Some(t) = ts0 { t_assem += t.elapsed().as_secs_f64() * 1000.0; }
            trace[k] = err;
            if !err.is_finite() || !angle_viol.is_finite() || !res.is_finite() {
                if prof { eprintln!("MP_PROF NAN it={} assem={:.1} sp={:.1} sg={:.1} tmp={:.1} meh={:.1}", k, t_assem, t_sp_fac, t_schur_g, t_tmp_fac, t_meh); }
                return -(k as i32) - 1;
            }
            if !was_retry { err_hist.push(err); }
            if err < tol && angle_viol == 0.0 {
                if prof { eprintln!("MP_PROF OK it={} assem={:.1} sp={:.1} sg={:.1} tmp={:.1} meh={:.1} (total_kc={} mc={} nc={})", k, t_assem, t_sp_fac, t_schur_g, t_tmp_fac, t_meh, self.sym.total_kc, self.m_c, self.sym.coupled_buses.len()); }
                return k as i32;
            }
            if k == steps || err > 1e8 {
                if prof { eprintln!("MP_PROF FAIL it={} err={:.2e} assem={:.1} sp={:.1} sg={:.1} tmp={:.1} meh={:.1} (total_kc={} mc={} nc={})", k, err, t_assem, t_sp_fac, t_schur_g, t_tmp_fac, t_meh, self.sym.total_kc, self.m_c, self.sym.coupled_buses.len()); }
                return -(k as i32) - 1;
            }
            if RECOVERY && !rec_polish && (self.has_soft_thermal || self.has_soft_pq)
                && err < 0.5 && last_alpha >= 0.90 && last_max_dx < 1e-3
            {
                rec_polish = true;
                was_retry = true;
                continue;
            }

            if !RECOVERY && !force_inertia && !was_retry {
                let eh_len = err_hist.len();
                if !inertia_active {
                    if eh_len >= 2 && eh_len <= 4 && err > 200.0 * err_hist[0] {
                        inertia_active = true; inertia_age = 0; stall_streak = 0;
                    } else if eh_len >= 15 {
                        if err > 0.65 * err_hist[eh_len - 15] {
                            stall_streak += 1;
                            if stall_streak >= 7 {
                                inertia_active = true; inertia_age = 0; stall_streak = 0;
                            }
                        } else {
                            stall_streak = 0;
                        }
                    }
                } else {
                    inertia_age += 1;
                    if err <= 1e-2 && (last_alpha >= 0.20 || inertia_age >= 20) {
                        inertia_active = false; inertia_age = 0; stall_streak = 0;
                    } else if inertia_age >= 50 && eh_len >= 91 && err > 0.85 * err_hist[eh_len - 41] {
                        return -(k as i32) - 1;
                    }
                }
            }
            was_retry = false;
            let check_res = thermal_cap < THERMAL_HESS_CAP;
            let ts1 = if prof { Some(std::time::Instant::now()) } else { None };
            let require_inertia = (RECOVERY || force_inertia) && !rec_polish;
            let fac_res = if inertia_active {
                self.factor_and_solve_coupled::<1>(check_res, require_inertia, &mut t_sp_fac, &mut t_schur_g, &mut t_tmp_fac, prof)
            } else {
                self.factor_and_solve_coupled::<0>(check_res, require_inertia, &mut t_sp_fac, &mut t_schur_g, &mut t_tmp_fac, prof)
            };
            let _ = ts1;
            let Some((total_neg, local_shifts)) = fac_res else {
                if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                return -(k as i32) - 1;
            };
            if require_inertia && (total_neg != 2 * nb * t_len || !self.temp_sqd_ok) {
                reg = if reg == damping { if last_reg == 0.0 { 1e-4 } else { last_reg * 2.0 } } else { reg * 10.0 };
                if reg > 1e7 { return -(k as i32) - 1; }
                was_retry = true;
                continue;
            }
            let all_fin = self.dz_cur.iter().all(|v| v.is_finite())
                && self.dpsi_cur.iter().all(|v| v.is_finite())
                && self.periods.iter().all(|ps| ps.dx_cur.iter().flatten().all(|v| v.is_finite()));
            if !all_fin {
                if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                return -(k as i32) - 1;
            }
            let ts2 = if prof { Some(std::time::Instant::now()) } else { None };
            let step_res = if RECOVERY && !rec_polish {
                self.mehrotra_mcc_step::<true>(
                    bus, gen, bess_state, nu_ramp, err, res, tol, check_res, last_alpha, local_shifts,
                )
            } else {
                self.mehrotra_mcc_step::<false>(
                    bus, gen, bess_state, nu_ramp, err, res, tol, check_res, last_alpha, local_shifts,
                )
            };
            let Some((alpha, max_dx, backoff)) = step_res else {
                if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                return -(k as i32) - 1;
            };
            if let Some(t) = ts2 { t_meh += t.elapsed().as_secs_f64() * 1000.0; }
            if std::env::var_os("MP_DEBUG").is_some() && (k < 8 || k % 15 == 0) {
                eprintln!("  it={k} rec={RECOVERY} err={err:.3e} res={res:.3e} tgt={:.2e} alpha={alpha:.4e} max_dx={max_dx:.3e} backoff={backoff} neg={total_neg}/{} sh={local_shifts} reg={reg:.1e} tcap={thermal_cap:.1e} sqd={}", self.path_target, 2 * nb * t_len, self.temp_sqd_ok);
            }
            if backoff {
                if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                return -(k as i32) - 1;
            }
            let large_step = max_dx > 50.0 * err.max(tol);
            let large_reg = 1e-3;
            let reg_cap = if err < 1e-4 { 2e-5 } else if err < 1e-2 { 2e-4 } else { large_reg };
            last_alpha = alpha;
            last_max_dx = max_dx;
            let step_reg = reg;
            if RECOVERY || force_inertia {
                if reg > damping { last_reg = reg; }
                reg = (reg * 0.25).max(damping);
            }
            if (alpha < 0.05 && max_dx > 5.0 * err)
                || (err < 1e-2 && alpha < 0.25 && large_step)
            {
                reg = (reg * 2.0).min(reg_cap);
            } else if alpha > 0.35 && (!large_step || err < 1e-5 || reg > reg_cap) {
                reg = (reg * 0.5).max(damping);
            } else if alpha > 0.2 && !large_step && err <= prev_err {
                reg = (reg * 0.5).max(damping);
            }
            // After a strongly regularized, shortened recovery step the
            // quartering and step-size rules can compound to an 8x cut,
            // immediately losing positive definiteness on the next solve.
            // Decay at most twofold until the step is close to full length.
            if RECOVERY && !rec_polish && reg > damping && step_reg >= large_reg && alpha < 0.7 {
                reg = reg.max(0.5 * step_reg);
            }
            prev_err = err;
        }
        unreachable!()
    }
    fn run_single_period_decoupled<const RECOVERY: bool>(
        sym: &SpatialSymbol,
        ends: &[[usize; 2]],
        buses_spec: &[[f64; 6]],
        bus_shunts_t: Option<&[[f64; 2]]>,
        lines_spec: &[[f64; 9]],
        gen_spec: &[[f64; 7]],
        gen_bounds_t: Option<&[[f64; 6]]>,
        bus_pq_t: Option<&[BusPqSoftSpec]>,
        thermal_soft_t: Option<&[ThermalSoftSpec]>,
        hvdc_specs: &[HvdcSpec],
        dt: f64,
        ps: &mut PeriodState,
        scratch: &mut PeriodScratch,
        load_t: &[[f64; 2]],
        bus_t: &mut [[f64; 6]],
        gen_t: &mut [V],
        steps: usize,
        damping: f64,
        tol: f64,
        push_init: f64,
    ) -> i32 {
        let nb = buses_spec.len();
        let ng = gen_spec.len();
        let ne = ends.len();
        let n_dc = hvdc_specs.len();
        let has_soft_pq = bus_pq_t.is_some();
        let has_soft_th = thermal_soft_t.is_some();
        let tau_floor = (0.1 * tol * tol).clamp(1e-17, 1e-13);
        let no_ramp: Vec<Option<usize>> = vec![None; ng];
        let mut path_push = push_init;
        let mut path_target = push_init * push_init;
        let mut reg = damping;
        let mut last_reg = 0.0;
        let mut thermal_cap = THERMAL_HESS_CAP;
        let mut last_alpha = 0.0f64;
        let mut prev_err = f64::INFINITY;
        let mut inertia_active = RECOVERY;
        let mut inertia_age = 0usize;
        let mut err_hist: Vec<f64> = Vec::with_capacity(steps + 1);
        let mut stall_streak = 0usize;
        let mut was_retry = false;

        for k in 0..=steps {
            let target_rhs = if RECOVERY { path_target.max(tau_floor) } else { 0.0 };
            let (err, angle_viol, res) = Self::assemble_period(
                0, 1, dt, sym, ends, buses_spec, bus_shunts_t, lines_spec, gen_spec, gen_bounds_t,
                &no_ramp, &[], bus_pq_t, thermal_soft_t, hvdc_specs, &[], &[], &[], &[],
                ps, load_t, bus_t, gen_t, &[], &[], &[], &[], &[], &[], &[],
                reg, thermal_cap, path_push, path_target, target_rhs,
            );
            if !err.is_finite() || !angle_viol.is_finite() || !res.is_finite() { return -(k as i32) - 1; }
            if !was_retry { err_hist.push(err); }
            if err < tol && angle_viol == 0.0 { return k as i32; }
            if k == steps || err > 1e8 { return -(k as i32) - 1; }

            if !RECOVERY && !was_retry {
                let eh_len = err_hist.len();
                if !inertia_active {
                    if eh_len >= 2 && eh_len <= 4 && err > 200.0 * err_hist[0] {
                        inertia_active = true; inertia_age = 0; stall_streak = 0;
                    } else if eh_len >= 15 {
                        if err > 0.65 * err_hist[eh_len - 15] {
                            stall_streak += 1;
                            if stall_streak >= 7 { inertia_active = true; inertia_age = 0; stall_streak = 0; }
                        } else { stall_streak = 0; }
                    }
                } else {
                    inertia_age += 1;
                    if err <= 1e-2 && (last_alpha >= 0.20 || inertia_age >= 20) {
                        inertia_active = false; inertia_age = 0; stall_streak = 0;
                    } else if inertia_age >= 40 && eh_len >= 81 && err > 0.85 * err_hist[eh_len - 41] {
                        return -(k as i32) - 1;
                    }
                }
            }
            was_retry = false;
            let check_res = thermal_cap < THERMAL_HESS_CAP;
            let ok_fac = if inertia_active {
                ps.pf.factor_and_solve_spatial::<1>(sym, scratch, check_res)
            } else {
                ps.pf.factor_and_solve_spatial::<0>(sym, scratch, check_res)
            };
            if ok_fac.is_none() || !ps.pf.rhs.iter().flatten().all(|v| v.is_finite()) {
                if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                return -(k as i32) - 1;
            }
            if RECOVERY && ps.pf.negative != 2 * nb {
                reg = if reg == damping { if last_reg == 0.0 { 1e-4 } else { last_reg * 2.0 } } else { reg * 10.0 };
                if reg > 1e7 { return -(k as i32) - 1; }
                was_retry = true;
                continue;
            }

            ps.dx_cur.copy_from_slice(&ps.pf.rhs);
            let mut step: [f64; 2];
            let eval_decoupled_dirs = |ps: &mut PeriodState, const_tau: Option<f64>, frac: f64| -> ([f64; 2], [f64; 4], usize) {
                let mut st = [1.0f64, 1.0];
                let mut poly = [0.0f64; 4];
                let mut cnt = 0usize;
                let acc = const_tau == Some(0.0);
                for i in 0..nb {
                    for j in 0..2 {
                        let p = &mut ps.boxes[i][j];
                        if p.is_ineq() {
                            let (tl, th) = match const_tau { Some(tb) => (tb, tb), None => (ps.tau_box[i][j][0], ps.tau_box[i][j][1]) };
                            p.direction_pair(ps.dx_cur[i][j], tl, th, frac, &mut st, acc, &mut poly, &mut cnt);
                        }
                    }
                }
                for g in 0..ng {
                    let bi = gen_spec[g][0] as usize;
                    for j in 0..2 {
                        let p = &mut ps.generators[g][j];
                        if p.is_ineq() {
                            let s = ps.gen_step[g][j];
                            let db = if const_tau.is_some() { 0.0 } else { ps.gen_db[g][j] };
                            let d = (s.r - s.inv * db) - s.inv * ps.dx_cur[bi][j + 2];
                            let (tl, th) = match const_tau { Some(tb) => (tb, tb), None => (ps.tau_gen[g][j][0], ps.tau_gen[g][j][1]) };
                            p.direction_pair(d, tl, th, frac, &mut st, acc, &mut poly, &mut cnt);
                        }
                    }
                }
                for e in 0..ne {
                    if lines_spec[e][8].is_finite() {
                        let [a, b] = ends[e];
                        let dx_ab = [ps.dx_cur[a][0], ps.dx_cur[a][1], ps.dx_cur[b][0], ps.dx_cur[b][1]];
                        let ts = ps.thermal_step[e];
                        let (t0, t1) = match const_tau { Some(tb) => (tb, tb), None => (ps.tau_line[e][0], ps.tau_line[e][1]) };
                        if has_soft_th && ps.thermal_soft_step[e].active {
                            let w1 = thermal_soft_t.unwrap()[e].w1;
                            let tsoft = match const_tau { Some(tb) => [tb, tb, tb], None => ps.tau_tsoft[e] };
                            let (q, c) = ps.thermal_soft_step[e].eval_soft_dir(
                                &ts, dx_ab, &mut ps.lines[e], &mut ps.line_soft[e],
                                w1, [t0, t1], tsoft, frac, &mut st,
                            );
                            if acc { for u in 0..4 { poly[u] += q[u]; } cnt += c; }
                        } else {
                            let j0 = dot4(ts.jac[0], dx_ab); let j1 = dot4(ts.jac[1], dx_ab);
                            let p = &mut ps.lines[e];
                            let q0 = (t0 - p[0].z * (p[0].margin - j0)) / ts.denom[0];
                            let q1 = (t1 - p[1].z * (p[1].margin - j1)) / ts.denom[1];
                            let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                            let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                            let ds0 = p[0].margin - j0 - p[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                            let ds1 = p[1].margin - j1 - p[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                            p[0].ds = ds0; p[1].ds = ds1; p[0].dz = dz0; p[1].dz = dz1;
                            for j in 0..2 {
                                if p[j].ds < 0.0 { st[0] = st[0].min(-frac * p[j].slack / p[j].ds); }
                                if p[j].dz < 0.0 { st[1] = st[1].min(-frac * p[j].z / p[j].dz); }
                            }
                            if acc {
                                poly[0] += p[0].slack * p[0].z + p[1].slack * p[1].z;
                                poly[1] += p[0].z * ds0 + p[1].z * ds1;
                                poly[2] += p[0].slack * dz0 + p[1].slack * dz1;
                                poly[3] += ds0 * dz0 + ds1 * dz1;
                                cnt += 2;
                            }
                        }
                    }
                    let (row, pair) = &mut ps.angles[e];
                    if pair.hi.slack > 0.0 {
                        let [a, b] = ends[e]; let d = ps.dx_cur[a][1] - ps.dx_cur[b][1];
                        let eps = Pair::angle_eps(row[0], row[1]);
                        let (tl, th) = match const_tau {
                            Some(tb) => (
                                if tb > 0.0 { tb.max(eps * pair.lo.z) } else { 0.0 },
                                if tb > 0.0 { tb.max(eps * pair.hi.z) } else { 0.0 },
                            ),
                            None => (ps.tau_ang[e][0], ps.tau_ang[e][1]),
                        };
                        pair.lo.direction(-d, tl, frac, &mut st);
                        pair.hi.direction(d, th, frac, &mut st);
                        if acc {
                            let slo = (pair.lo.slack - eps).max(0.0); let shi = (pair.hi.slack - eps).max(0.0);
                            poly[0] += slo * pair.lo.z + shi * pair.hi.z;
                            poly[1] += pair.lo.z * pair.lo.ds + pair.hi.z * pair.hi.ds;
                            poly[2] += slo * pair.lo.dz + shi * pair.hi.dz;
                            poly[3] += pair.lo.ds * pair.lo.dz + pair.hi.ds * pair.hi.dz;
                            cnt += 2;
                        }
                    }
                }
                if let Some(bpq_arr) = bus_pq_t {
                    for i in 0..nb {
                        let sp = bpq_arr[i];
                        if sp.p.enabled {
                            let tp = match const_tau { Some(tb) => [tb; 6], None => ps.tau_bpq_p[i] };
                            eval_bus_pq_side_dir(&mut ps.bus_pq_soft[i].p.pos, &ps.bus_pq_step[i].p.pos, sp.p.w1, 1.0, ps.dx_cur[i][2], tp[0], tp[1], tp[2], frac, &mut st, acc, &mut poly, &mut cnt);
                            eval_bus_pq_side_dir(&mut ps.bus_pq_soft[i].p.neg, &ps.bus_pq_step[i].p.neg, sp.p.w1, -1.0, ps.dx_cur[i][2], tp[3], tp[4], tp[5], frac, &mut st, acc, &mut poly, &mut cnt);
                        }
                        if sp.q.enabled {
                            let tq = match const_tau { Some(tb) => [tb; 6], None => ps.tau_bpq_q[i] };
                            eval_bus_pq_side_dir(&mut ps.bus_pq_soft[i].q.pos, &ps.bus_pq_step[i].q.pos, sp.q.w1, 1.0, ps.dx_cur[i][3], tq[0], tq[1], tq[2], frac, &mut st, acc, &mut poly, &mut cnt);
                            eval_bus_pq_side_dir(&mut ps.bus_pq_soft[i].q.neg, &ps.bus_pq_step[i].q.neg, sp.q.w1, -1.0, ps.dx_cur[i][3], tq[3], tq[4], tq[5], frac, &mut st, acc, &mut poly, &mut cnt);
                        }
                    }
                }
                for d in 0..n_dc {
                    let sp = &hvdc_specs[d];
                    let td = match const_tau { Some(tb) => [tb; 12], None => ps.tau_hvdc[d] };
                    eval_hvdc_dir(
                        sp, &ps.hvdc_step[d], &mut ps.hvdc[d],
                        ps.dx_cur[sp.f_bus][2], ps.dx_cur[sp.f_bus][3],
                        ps.dx_cur[sp.t_bus][2], ps.dx_cur[sp.t_bus][3],
                        td, frac, &mut st, acc, &mut poly, &mut cnt,
                    );
                }
                (st, poly, cnt)
            };

            if RECOVERY {
                let mut dx_max = 0.0f64;
                for i in 0..nb { dx_max = dx_max.max(ps.dx_cur[i][0].abs()).max(ps.dx_cur[i][1].abs()); }
                let need_ref = check_res || (ps.pf.equilibrated && (err < 1e-2 || dx_max > 2.5 || last_alpha < 0.10 || ps.pf.max_diag_val > 1e11));
                if need_ref {
                    ps.rhs_total.copy_from_slice(&ps.pf.rhs_orig);
                    let mut best_r = {
                        ps.pf.matvec_res(sym, &ps.dx_cur, &ps.rhs_total, &mut ps.rhs_cor);
                        let mut rm = 0.0f64;
                        for r in &ps.rhs_cor { for &v in r { rm = max_nan(rm, v.abs()); } }
                        rm
                    };
                    for _ in 0..2 {
                        if best_r <= 1e-7 || !best_r.is_finite() { break; }
                        ps.pf.backsolve(sym, &mut ps.rhs_cor);
                        for i in 0..nb { for c in 0..4 { ps.dx_try[i][c] = ps.dx_cur[i][c] + ps.rhs_cor[i][c]; } }
                        ps.pf.matvec_res(sym, &ps.dx_try, &ps.rhs_total, &mut ps.rhs_cor);
                        let mut nr = 0.0f64;
                        for r in &ps.rhs_cor { for &v in r { nr = max_nan(nr, v.abs()); } }
                        if nr < best_r { ps.dx_cur.copy_from_slice(&ps.dx_try); best_r = nr; } else { break; }
                    }
                    if !best_r.is_finite() || best_r > 0.05 * err.max(tol) {
                        if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                        return -(k as i32) - 1;
                    }
                }
                let (st, _, _) = eval_decoupled_dirs(ps, Some(path_target.max(tau_floor)), 0.995);
                step = st;
            } else {
                let (aff, [p00, p10, p01, p11], cnt) = eval_decoupled_dirs(ps, Some(0.0), 1.0);
                let mu = (p00 / (cnt.max(1) as f64)).max(tau_floor);
                let mu_aff = ((p00 + aff[0] * p10 + aff[1] * p01 + aff[0] * aff[1] * p11).max(0.0) / (cnt.max(1) as f64)).max(0.0);
                let ratio = (mu_aff / mu).clamp(0.0, 1.0);
                let nonconvex = ps.pf.local_shifts * 200 > nb && err > 5e-2;
                let bfloor = err > 5e-2 && mu < 1e-4 * err.min(10.0);
                let smin = if bfloor { 0.25 } else if nonconvex { 0.15 } else if err > 5e-2 && mu < 1e-2 { 0.05 } else { 1e-4 };
                let smax = if bfloor || nonconvex { 0.85 } else { 0.70 };
                let sigma = (ratio * ratio * ratio).clamp(smin, smax);
                let tb = (sigma * mu).max(tau_floor);
                let w_me = if bfloor || nonconvex { (aff[0] * aff[1] * 1.5).min(0.8) } else { (aff[0] * aff[1] * 2.5).min(1.0) };
                let tcap = 8.0 * tb.max(mu);

                ps.rhs_cor.fill([0.0; 4]); ps.gen_db.fill([0.0; 2]);
                for i in 0..nb {
                    for j in 0..2 {
                        let p = &ps.boxes[i][j];
                        if p.is_ineq() {
                            let (tt, db) = p.mehrotra_tau(tb, w_me, tcap);
                            ps.tau_box[i][j] = tt;
                            ps.rhs_cor[i][j] -= db;
                        }
                    }
                }
                for g in 0..ng {
                    let bi = gen_spec[g][0] as usize;
                    for j in 0..2 {
                        let p = &ps.generators[g][j];
                        if p.is_ineq() {
                            let (tt, db) = p.mehrotra_tau(tb, w_me, tcap);
                            ps.tau_gen[g][j] = tt;
                            ps.gen_db[g][j] = db;
                            ps.rhs_cor[bi][j + 2] += db * ps.gen_step[g][j].inv;
                        }
                    }
                }
                for e in 0..ne {
                    if lines_spec[e][8].is_finite() {
                        let p = &ps.lines[e];
                        let t0 = (tb - w_me * p[0].ds * p[0].dz).clamp(0.0, tcap);
                        let t1 = (tb - w_me * p[1].ds * p[1].dz).clamp(0.0, tcap);
                        ps.tau_line[e] = [t0, t1];
                        let ts = ps.thermal_step[e];
                        let (db0, db1) = if has_soft_th && ps.thermal_soft_step[e].active {
                            let w1 = thermal_soft_t.unwrap()[e].w1;
                            let st = &ps.line_soft[e];
                            let (tl1, th1) = if w1 > 0.0 {
                                (
                                    (tb - w_me * st.p1.lo.ds * st.p1.lo.dz).clamp(0.0, tcap),
                                    (tb - w_me * st.p1.hi.ds * st.p1.hi.dz).clamp(0.0, tcap),
                                )
                            } else { (0.0, 0.0) };
                            let t2 = (tb - w_me * st.p2.ds * st.p2.dz).clamp(0.0, tcap);
                            ps.tau_tsoft[e] = [tl1, th1, t2];
                            ps.thermal_soft_step[e].delta_mu_soft(st, w1, [t0, t1], [tl1, th1, t2])
                        } else {
                            let dq0 = t0 / ts.denom[0]; let dq1 = t1 / ts.denom[1];
                            (
                                (dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho,
                                (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho,
                            )
                        };
                        let [a, b] = ends[e];
                        ps.rhs_cor[a][0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                        ps.rhs_cor[a][1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                        ps.rhs_cor[b][0] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                        ps.rhs_cor[b][1] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                    }
                    let (row, p) = &ps.angles[e];
                    if p.hi.slack > 0.0 {
                        let eps = Pair::angle_eps(row[0], row[1]); let fl = eps * p.lo.z; let fh = eps * p.hi.z;
                        let tl = (tb - w_me * p.lo.ds * p.lo.dz).clamp(fl, tcap.max(fl));
                        let th = (tb - w_me * p.hi.ds * p.hi.dz).clamp(fh, tcap.max(fh));
                        ps.tau_ang[e] = [tl, th]; let db = th * p.hi.inv_denom - tl * p.lo.inv_denom;
                        let [a, b] = ends[e]; ps.rhs_cor[a][1] -= db; ps.rhs_cor[b][1] += db;
                    }
                }
                if let Some(bpq_arr) = bus_pq_t {
                    let mk_chan_tau = |ch: &BusPqChanState, w1: f64| -> BusPqChanTau {
                        let (pl, ph) = if w1 > 0.0 {
                            (
                                (tb - w_me * ch.pos.p1.lo.ds * ch.pos.p1.lo.dz).clamp(0.0, tcap),
                                (tb - w_me * ch.pos.p1.hi.ds * ch.pos.p1.hi.dz).clamp(0.0, tcap),
                            )
                        } else { (0.0, 0.0) };
                        let p2 = (tb - w_me * ch.pos.p2.ds * ch.pos.p2.dz).clamp(0.0, tcap);
                        let (nl, nh) = if w1 > 0.0 {
                            (
                                (tb - w_me * ch.neg.p1.lo.ds * ch.neg.p1.lo.dz).clamp(0.0, tcap),
                                (tb - w_me * ch.neg.p1.hi.ds * ch.neg.p1.hi.dz).clamp(0.0, tcap),
                            )
                        } else { (0.0, 0.0) };
                        let n2 = (tb - w_me * ch.neg.p2.ds * ch.neg.p2.dz).clamp(0.0, tcap);
                        [pl, ph, p2, nl, nh, n2]
                    };
                    for i in 0..nb {
                        let sp = bpq_arr[i];
                        if sp.p.enabled {
                            let tp = mk_chan_tau(&ps.bus_pq_soft[i].p, sp.p.w1);
                            ps.tau_bpq_p[i] = tp;
                            ps.rhs_cor[i][2] += bus_pq_chan_delta_rhs(&ps.bus_pq_soft[i].p, &ps.bus_pq_step[i].p, sp.p.w1, tp);
                        }
                        if sp.q.enabled {
                            let tq = mk_chan_tau(&ps.bus_pq_soft[i].q, sp.q.w1);
                            ps.tau_bpq_q[i] = tq;
                            ps.rhs_cor[i][3] += bus_pq_chan_delta_rhs(&ps.bus_pq_soft[i].q, &ps.bus_pq_step[i].q, sp.q.w1, tq);
                        }
                    }
                }
                for d in 0..n_dc {
                    let sp = &hvdc_specs[d];
                    let td = hvdc_mehrotra_tau(sp, &ps.hvdc[d], tb, w_me, tcap);
                    ps.tau_hvdc[d] = td;
                    hvdc_apply_delta_rhs(sp, &ps.hvdc_step[d], &ps.hvdc[d], td, &mut ps.rhs_cor);
                }
                for i in 0..nb { for j in 0..4 { ps.rhs_total[i][j] = ps.pf.rhs_orig[i][j] + ps.rhs_cor[i][j]; } }
                ps.pf.backsolve(sym, &mut ps.rhs_cor);
                let mut dx_max = 0.0f64;
                for i in 0..nb { for j in 0..4 { ps.dx_cur[i][j] += ps.rhs_cor[i][j]; if !ps.dx_cur[i][j].is_finite() { return -(k as i32) - 1; } } dx_max = dx_max.max(ps.dx_cur[i][0].abs()).max(ps.dx_cur[i][1].abs()); }
                let need_ref = check_res || (ps.pf.equilibrated && (err < 1e-2 || dx_max > 2.5 || last_alpha < 0.10 || ps.pf.max_diag_val > 1e12));
                if need_ref {
                    let mut best_r = {
                        ps.pf.matvec_res(sym, &ps.dx_cur, &ps.rhs_total, &mut ps.rhs_cor);
                        let mut rm = 0.0f64;
                        for r in &ps.rhs_cor { for &v in r { rm = max_nan(rm, v.abs()); } }
                        rm
                    };
                    for _ in 0..2 {
                        if best_r <= 1e-7 || !best_r.is_finite() { break; }
                        ps.pf.backsolve(sym, &mut ps.rhs_cor);
                        for i in 0..nb { for c in 0..4 { ps.dx_try[i][c] = ps.dx_cur[i][c] + ps.rhs_cor[i][c]; } }
                        ps.pf.matvec_res(sym, &ps.dx_try, &ps.rhs_total, &mut ps.rhs_cor);
                        let mut nr = 0.0f64;
                        for r in &ps.rhs_cor { for &v in r { nr = max_nan(nr, v.abs()); } }
                        if nr < best_r { ps.dx_cur.copy_from_slice(&ps.dx_try); best_r = nr; } else { break; }
                    }
                    if !best_r.is_finite() || best_r > 0.05 * err.max(tol) {
                        if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                        return -(k as i32) - 1;
                    }
                }
                let (st, _, _) = eval_decoupled_dirs(ps, None, 0.995);
                step = st;
            }

            let (mut mdv, mut mda, mut mdx) = (0.0f64, 0.0f64, 0.0f64);
            for r in &ps.dx_cur { mdv = mdv.max(r[0].abs()); mda = mda.max(r[1].abs()); mdx = mdx.max(r[0].abs().max(r[1].abs())); }
            if !RECOVERY {
                if step[0] * mdv > 0.30 { step[0] = (0.30 / mdv).min(step[0]); }
                if step[0] * mda > 0.65 { step[0] = (0.65 / mda).min(step[0]); }
            }
            let (mut np, mut nc_a) = (0.0f64, 0usize);
            for (row, p) in &mut ps.angles {
                if p.hi.slack > 0.0 {
                    row[2] = p.hi.advance(step) - p.lo.advance(step);
                    let eps = Pair::angle_eps(row[0], row[1]);
                    np += p.lo.z * (p.lo.slack - eps).max(0.0) + p.hi.z * (p.hi.slack - eps).max(0.0);
                    nc_a += 2;
                } else { row[2] = 0.0; }
            }
            for i in 0..nb {
                for j in 0..2 {
                    bus_t[i][j] += step[0] * ps.dx_cur[i][j];
                    bus_t[i][j + 2] += step[1] * ps.dx_cur[i][j + 2];
                    let p = &mut ps.boxes[i][j];
                    if p.is_ineq() { let (m, pr, c) = p.advance_pair(step); bus_t[i][j + 4] = m; np += pr; nc_a += c; }
                    else { bus_t[i][j + 4] += step[1] * (ps.box_step[i][j].at(ps.dx_cur[i][j]) - bus_t[i][j + 4]); }
                }
            }
            for g in 0..ng {
                let bi = gen_spec[g][0] as usize;
                for j in 0..2 {
                    let s = ps.gen_step[g][j];
                    let d = if RECOVERY { s.r - s.inv * ps.dx_cur[bi][2 + j] } else { (s.r - s.inv * ps.gen_db[g][j]) - s.inv * ps.dx_cur[bi][2 + j] };
                    gen_t[g][j] += step[0] * d;
                    let p = &mut ps.generators[g][j];
                    if p.is_ineq() { let (m, pr, c) = p.advance_pair(step); gen_t[g][j + 2] = m; np += pr; nc_a += c; }
                    else { gen_t[g][j + 2] += step[1] * (s.bound.at(d) - gen_t[g][j + 2]); }
                }
            }
            for e in 0..ne {
                if !lines_spec[e][8].is_finite() { continue; }
                for j in 0..2 { let s = &mut ps.lines[e][j]; ps.thermal_sorted[e][j] = s.advance(step); np += s.z * s.slack; nc_a += 1; }
                if has_soft_th && ps.thermal_soft_step[e].active {
                    let w1 = thermal_soft_t.unwrap()[e].w1;
                    let (pr, c) = ps.line_soft[e].advance(step, w1);
                    np += pr; nc_a += c;
                }
            }
            if has_soft_pq {
                let bpq_arr = bus_pq_t.unwrap();
                for i in 0..nb {
                    let sp = bpq_arr[i];
                    if sp.p.enabled {
                        let (p1, c1) = advance_bus_pq_side(&mut ps.bus_pq_soft[i].p.pos, sp.p.w1, step);
                        let (p2, c2) = advance_bus_pq_side(&mut ps.bus_pq_soft[i].p.neg, sp.p.w1, step);
                        np += p1 + p2; nc_a += c1 + c2;
                    }
                    if sp.q.enabled {
                        let (p1, c1) = advance_bus_pq_side(&mut ps.bus_pq_soft[i].q.pos, sp.q.w1, step);
                        let (p2, c2) = advance_bus_pq_side(&mut ps.bus_pq_soft[i].q.neg, sp.q.w1, step);
                        np += p1 + p2; nc_a += c1 + c2;
                    }
                }
            }
            for d in 0..n_dc {
                let (pr, c) = advance_hvdc(&hvdc_specs[d], &ps.hvdc_step[d], &mut ps.hvdc[d], step);
                np += pr; nc_a += c;
            }
            let old_t = path_target;
            path_target = ((if RECOVERY { 0.45 } else { 0.15 }) * np / (nc_a.max(1) as f64)).max(tau_floor);
            if RECOVERY && res > 1e-3 && res > 10.0 * old_t { path_target = path_target.max(old_t); }
            path_push = 0.0;
            last_alpha = step[0].min(step[1]);
            let large_step = mdx > 50.0 * err.max(tol);
            let reg_cap = if err < 1e-4 { 2e-5 } else if err < 1e-2 { 2e-4 } else { 1e-3 };
            if RECOVERY {
                if reg > damping { last_reg = reg; }
                reg = (reg * 0.25).max(damping);
            }
            if (last_alpha < 0.05 && mdx > 5.0 * err)
                || (err < 1e-2 && last_alpha < 0.25 && large_step)
            {
                reg = (reg * 2.0).min(reg_cap);
            } else if last_alpha > 0.35 && (!large_step || err < 1e-5 || reg > reg_cap) {
                reg = (reg * 0.5).max(damping);
            } else if last_alpha > 0.2 && !large_step && err <= prev_err {
                reg = (reg * 0.5).max(damping);
            }
            prev_err = err;
        }
        unreachable!()
    }
}

/// Solve a single canonical anchor period `t_anchor` (pure Rust, zero external deps)
/// and broadcast its converged AC primal/dual manifold to all T periods.
/// Returns 1 on success, 0 on failure.
pub unsafe fn mp_solve_anchor(
    grid: *mut MpGrid,
    t_anchor: usize,
    load: *const [f64; 2],
    bus: *mut [f64; 6],
    gen: *mut V,
    thermal: *mut [f64; 2],
    angle_limits: *mut [f64; 3],
    tol_anchor: f64,
    steps: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() || load.is_null() || bus.is_null() || gen.is_null() || thermal.is_null() || angle_limits.is_null() {
            return -1;
        }
        let model = &mut *grid;
        let t_len = model.t_len;
        if t_anchor >= t_len { return -1; }
        model.ensure_symbol_ready();
        let nb = model.buses.len();
        let ne = model.lines.len();
        let ng = model.gen.len();
        let dt = model.dt_t[t_anchor];
        let load_sl = slice::from_raw_parts(load, t_len * nb);
        let bus_sl = slice::from_raw_parts_mut(bus, t_len * nb);
        let gen_sl = slice::from_raw_parts_mut(gen, t_len * ng);
        let th_sl = slice::from_raw_parts_mut(thermal, t_len * ne);
        let ang_sl = slice::from_raw_parts_mut(angle_limits, t_len * ne);

        let load_t = &load_sl[t_anchor * nb..(t_anchor + 1) * nb];
        let mut bus_a = bus_sl[t_anchor * nb..(t_anchor + 1) * nb].to_vec();
        let mut gen_a = gen_sl[t_anchor * ng..(t_anchor + 1) * ng].to_vec();
        let th_init = th_sl[t_anchor * ne..(t_anchor + 1) * ne].to_vec();
        let ang_init = ang_sl[t_anchor * ne..(t_anchor + 1) * ne].to_vec();
        let bus_init = bus_a.clone();
        let gen_init = gen_a.clone();

        let sh_t = model.bus_period_shunts.as_deref().map(|s| &s[t_anchor * nb..(t_anchor + 1) * nb]);
        let lines_t = match model.lines_period.as_deref() {
            Some(lp) => &lp[t_anchor * ne..(t_anchor + 1) * ne],
            None => model.lines.as_slice(),
        };
        let gb_t = model.gen_period_bounds.as_deref().map(|g| &g[t_anchor * ng..(t_anchor + 1) * ng]);
        let bpq_t = if model.has_soft_pq { Some(&model.bus_pq_soft_spec[t_anchor * nb..(t_anchor + 1) * nb]) } else { None };
        let ths_t = if model.has_soft_thermal { Some(&model.thermal_soft_spec[t_anchor * ne..(t_anchor + 1) * ne]) } else { None };

        let ps = &mut model.periods[t_anchor];
        let scratch = &mut model.worker_scratches[0];
        let hvdc_init = ps.hvdc.clone();
        let reset_soft_and_load = |ps: &mut PeriodState, th_src: &[[f64; 2]], ang_src: &[[f64; 3]], hv_src: &[HvdcState]| {
            ps.angles.clear();
            ps.angles.reserve(ne);
            for e in 0..ne {
                let oe = model.branch_perm[e];
                ps.thermal_sorted[e] = th_src[oe];
                ps.angles.push((ang_src[oe], Pair::default()));
            }
            for s in &mut ps.line_soft { *s = ThermalSoftState::default(); }
            for s in &mut ps.bus_pq_soft { *s = BusPqSoftState::default(); }
            ps.hvdc.copy_from_slice(hv_src);
        };
        reset_soft_and_load(ps, &th_init, &ang_init, &hvdc_init);
        let mut k = MpGrid::run_single_period_decoupled::<false>(
            &model.sym, &model.ends, &model.buses, sh_t, lines_t, &model.gen, gb_t,
            bpq_t, ths_t, &model.hvdc_specs, dt, ps, scratch, load_t, &mut bus_a, &mut gen_a, steps, 1e-6, tol_anchor, 0.2,
        );
        if k < 0 {
            bus_a.copy_from_slice(&bus_init);
            gen_a.copy_from_slice(&gen_init);
            reset_soft_and_load(ps, &th_init, &ang_init, &hvdc_init);
            k = MpGrid::run_single_period_decoupled::<true>(
                &model.sym, &model.ends, &model.buses, sh_t, lines_t, &model.gen, gb_t,
                bpq_t, ths_t, &model.hvdc_specs, dt, ps, scratch, load_t, &mut bus_a, &mut gen_a, steps, 1e-6, tol_anchor, 0.2,
            );
        }
        if k < 0 {
            ps.hvdc.copy_from_slice(&hvdc_init);
            return 0;
        }
        let mut th_a = vec![[0.0; 2]; ne];
        let mut ang_a = ang_init;
        for e in 0..ne {
            let oe = model.branch_perm[e];
            th_a[oe] = ps.thermal_sorted[e];
            ang_a[oe][2] = ps.angles[e].0[2];
        }
        let hvdc_a: Vec<[f64; 6]> = ps.hvdc.iter().map(|h| [h.p_dc, h.q_fr, h.q_to, h.m_p, h.m_q_fr, h.m_q_to]).collect();
        for t in 0..t_len {
            bus_sl[t * nb..(t + 1) * nb].copy_from_slice(&bus_a);
            gen_sl[t * ng..(t + 1) * ng].copy_from_slice(&gen_a);
            th_sl[t * ne..(t + 1) * ne].copy_from_slice(&th_a);
            ang_sl[t * ne..(t + 1) * ne].copy_from_slice(&ang_a);
        }
        if model.n_dc > 0 {
            let mut init_all = vec![[0.0; 6]; t_len * model.n_dc];
            for t in 0..t_len {
                init_all[t * model.n_dc..(t + 1) * model.n_dc].copy_from_slice(&hvdc_a);
            }
            model.hvdc_init_state = Some(init_all);
            model.apply_hvdc_init_to_periods();
        }
        1
    })).unwrap_or(-1)
}

pub unsafe fn mp_warmstart_decoupled(
    grid: *mut MpGrid,
    load: *const [f64; 2],
    bus: *mut [f64; 6],
    gen: *mut V,
    thermal: *mut [f64; 2],
    angle_limits: *mut [f64; 3],
    tol_pre: f64,
    steps: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() || load.is_null() || bus.is_null() || gen.is_null() || thermal.is_null() || angle_limits.is_null() {
            return -1;
        }
        let model = &mut *grid;
        model.ensure_symbol_ready();
        let t_len = model.t_len;
        let nb = model.buses.len();
        let ne = model.lines.len();
        let ng = model.gen.len();
        let load_sl = slice::from_raw_parts(load, t_len * nb);
        let bus_ptr = bus as usize;
        let gen_ptr = gen as usize;
        let th_ptr = thermal as usize;
        let ang_ptr = angle_limits as usize;
        let periods_ptr = model.periods.as_mut_ptr() as usize;
        let scratches_ptr = model.worker_scratches.as_mut_ptr() as usize;
        let n_sc = model.worker_scratches.len();
        let sym = &model.sym;
        let ends = &model.ends;
        let buses_spec = &model.buses;
        let shunts_ref = model.bus_period_shunts.as_deref();
        let lines_spec_all = &model.lines;
        let lines_period_ref = model.lines_period.as_deref();
        let gen_spec = &model.gen;
        let gen_bounds_ref = model.gen_period_bounds.as_deref();
        let bus_pq_all = if model.has_soft_pq { Some(model.bus_pq_soft_spec.as_slice()) } else { None };
        let th_soft_all = if model.has_soft_thermal { Some(model.thermal_soft_spec.as_slice()) } else { None };
        let hvdc_specs = &model.hvdc_specs;
        let dt_t = &model.dt_t;
        let branch_perm = &model.branch_perm;
        let ok_cnt = AtomicUsize::new(0);

        let solve_one = |tid: usize, t: usize| {
            debug_assert!(tid < n_sc);
            let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
            let sc = unsafe { &mut *(scratches_ptr as *mut PeriodScratch).add(tid) };
            let load_t = &load_sl[t * nb..(t + 1) * nb];
            let bus_t = unsafe { slice::from_raw_parts_mut((bus_ptr as *mut [f64; 6]).add(t * nb), nb) };
            let gen_t = unsafe { slice::from_raw_parts_mut((gen_ptr as *mut V).add(t * ng), ng) };
            let th_t = unsafe { slice::from_raw_parts_mut((th_ptr as *mut [f64; 2]).add(t * ne), ne) };
            let ang_t = unsafe { slice::from_raw_parts_mut((ang_ptr as *mut [f64; 3]).add(t * ne), ne) };

            let bus_init = bus_t.to_vec();
            let gen_init = gen_t.to_vec();
            let th_init = th_t.to_vec();
            let ang_init = ang_t.to_vec();
            let hvdc_init = ps.hvdc.clone();

            let sh_t = shunts_ref.map(|s| &s[t * nb..(t + 1) * nb]);
            let lines_t = match lines_period_ref {
                Some(lp) => &lp[t * ne..(t + 1) * ne],
                None => lines_spec_all.as_slice(),
            };
            let gb_t = gen_bounds_ref.map(|g| &g[t * ng..(t + 1) * ng]);
            let bpq_t = bus_pq_all.map(|a| &a[t * nb..(t + 1) * nb]);
            let ths_t = th_soft_all.map(|a| &a[t * ne..(t + 1) * ne]);

            let reset_soft_and_load = |ps: &mut PeriodState, th_src: &[[f64; 2]], ang_src: &[[f64; 3]], hv_src: &[HvdcState]| {
                ps.angles.clear();
                ps.angles.reserve(ne);
                for e in 0..ne {
                    let oe = branch_perm[e];
                    ps.thermal_sorted[e] = th_src[oe];
                    ps.angles.push((ang_src[oe], Pair::default()));
                }
                for s in &mut ps.line_soft { *s = ThermalSoftState::default(); }
                for s in &mut ps.bus_pq_soft { *s = BusPqSoftState::default(); }
                ps.hvdc.copy_from_slice(hv_src);
            };
            reset_soft_and_load(ps, &th_init, &ang_init, &hvdc_init);
            let mut k = MpGrid::run_single_period_decoupled::<false>(
                sym, ends, buses_spec, sh_t, lines_t, gen_spec, gb_t, bpq_t, ths_t, hvdc_specs,
                dt_t[t], ps, sc, load_t, bus_t, gen_t, steps, 1e-6, tol_pre, 0.2,
            );
            if k < 0 {
                bus_t.copy_from_slice(&bus_init);
                gen_t.copy_from_slice(&gen_init);
                reset_soft_and_load(ps, &th_init, &ang_init, &hvdc_init);
                k = MpGrid::run_single_period_decoupled::<true>(
                    sym, ends, buses_spec, sh_t, lines_t, gen_spec, gb_t, bpq_t, ths_t, hvdc_specs,
                    dt_t[t], ps, sc, load_t, bus_t, gen_t, steps, 1e-6, tol_pre, 0.2,
                );
            }
            if k >= 0 {
                for e in 0..ne {
                    let oe = branch_perm[e];
                    th_t[oe] = ps.thermal_sorted[e];
                    ang_t[oe][2] = ps.angles[e].0[2];
                }
                ok_cnt.fetch_add(1, Ordering::Relaxed);
            } else {
                bus_t.copy_from_slice(&bus_init);
                gen_t.copy_from_slice(&gen_init);
                ps.hvdc.copy_from_slice(&hvdc_init);
            }
        };

        if let Some(pool) = if model.n_threads > 1 && t_len >= 2 { get_pool(model.n_threads) } else { None } {
            pool.run_chunks_tid(t_len, n_sc, solve_one);
        } else {
            for t in 0..t_len { solve_one(0, t); }
        }
        if model.n_dc > 0 {
            let mut init_all = vec![[0.0; 6]; t_len * model.n_dc];
            for t in 0..t_len {
                for d in 0..model.n_dc {
                    let h = &model.periods[t].hvdc[d];
                    init_all[t * model.n_dc + d] = [h.p_dc, h.q_fr, h.q_to, h.m_p, h.m_q_fr, h.m_q_to];
                }
            }
            model.hvdc_init_state = Some(init_all);
        }
        ok_cnt.load(Ordering::Acquire) as i32
    })).unwrap_or(-1)
}

// ============================================================================
// C FFI Exports
// ============================================================================
pub unsafe fn mp_order(n: usize, m: usize, edges: *const [usize; 2], out: *mut usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if n == 0 || out.is_null() { return; }
        let out_sl = slice::from_raw_parts_mut(out, n);
        if m == 0 || edges.is_null() {
            for i in 0..n { out_sl[i] = i; }
            return;
        }
        let edge_sl = slice::from_raw_parts(edges, m);
        let rank = fast_min_fill_and_postorder(n, edge_sl);
        out_sl.copy_from_slice(&rank);
    }));
}

pub unsafe fn mp_create(
    t_len: usize,
    dt: f64,
    n: usize,
    m: usize,
    g: usize,
    ns: usize,
    ends_in: *const [usize; 2],
    buses: *const [f64; 6],
    lines_in: *const [f64; 9],
    gen_in: *const [f64; 8], // [bus_ranked, pmin, pmax, qmin, qmax, c2_n, c1_n, ramp_limit (inf if none)]
    bess_in: *const [f64; 11], // [bus_ranked, pc_max, pd_max, e_min, e_max, e_init, e_final_min, eta_c, eta_d, c2_n, c1_n]
) -> *mut MpGrid {
    catch_unwind(AssertUnwindSafe(|| {
        if t_len < 1 || !(dt > 0.0 && dt.is_finite()) || n == 0 || m == 0 || g == 0 {
            return std::ptr::null_mut();
        }
        if ends_in.is_null() || buses.is_null() || lines_in.is_null() || gen_in.is_null() || (ns > 0 && bess_in.is_null()) {
            return std::ptr::null_mut();
        }
        let raw_ends = slice::from_raw_parts(ends_in, m);
        let raw_buses = slice::from_raw_parts(buses, n);
        let raw_lines = slice::from_raw_parts(lines_in, m);
        let raw_gen = slice::from_raw_parts(gen_in, g);
        let raw_bess = if ns > 0 { slice::from_raw_parts(bess_in, ns) } else { &[] };

        let mut perm: Vec<usize> = (0..m).collect();
        perm.sort_unstable_by_key(|&e| {
            let [a, b] = raw_ends[e];
            (a.min(b), a.max(b), e)
        });
        let ends: Vec<[usize; 2]> = perm.iter().map(|&e| raw_ends[e]).collect();
        let lines: Vec<[f64; 9]> = perm.iter().map(|&e| raw_lines[e]).collect();

        let mut gen_vec = Vec::with_capacity(g);
        let mut base_ramp_limits = Vec::with_capacity(g);
        let mut ramp_gens = Vec::new();
        let mut ramp_limits = Vec::new();
        let mut gen_to_ramp = vec![None; g];
        let mut coupled_raw = Vec::new();

        for (gi, row) in raw_gen.iter().enumerate() {
            let bi = row[0] as usize;
            if bi >= n { return std::ptr::null_mut(); }
            gen_vec.push([row[0], row[1], row[2], row[3], row[4], row[5], row[6]]);
            let rlim = row[7];
            base_ramp_limits.push(rlim);
            if rlim.is_finite() && rlim > 0.0 && row[2] > row[1] {
                gen_to_ramp[gi] = Some(ramp_gens.len());
                ramp_gens.push(gi);
                ramp_limits.push(rlim);
                coupled_raw.push(bi);
            }
        }

        let mut bess_vec = Vec::with_capacity(ns);
        for row in raw_bess {
            let bi = row[0] as usize;
            if bi >= n { return std::ptr::null_mut(); }
            bess_vec.push(BessSpec {
                bus: bi,
                pc_max: row[1],
                pd_max: row[2],
                e_min: row[3],
                e_max: row[4],
                e_init: row[5],
                e_final_min: row[6],
                eta_c: row[7],
                eta_d: row[8],
                c2: row[9],
                c1: row[10],
            });
            coupled_raw.push(bi);
        }

        let sym = SpatialSymbol::new(n, &ends, &coupled_raw);
        let n_ramp = ramp_gens.len();
        let n_bess = bess_vec.len();
        let m_c = n_ramp + n_bess;
        let n_threads = configured_threads();

        // Defer T-period state & temporal allocation until first solve (lazy ensure_symbol_ready),
        // so consecutive mp_set_* calls during model construction avoid 3-5x redundant rebuilds.
        Box::into_raw(Box::new(MpGrid {
            t_len,
            dt,
            dt_t: vec![dt; t_len],
            n_threads,
            sym,
            branch_perm: perm,
            ends,
            buses: raw_buses.to_vec(),
            lines,
            gen: gen_vec,
            base_ramp_limits,
            ramp_gens,
            ramp_limits,
            gen_to_ramp,
            bess: bess_vec,
            gen_period_bounds: None,
            ramp_dn_up: None,
            bus_period_shunts: None,
            lines_period: None,
            bus_pq_soft_spec: Vec::new(),
            has_soft_pq: false,
            thermal_soft_spec: Vec::new(),
            has_soft_thermal: false,
            dc_ends: Vec::new(),
            hvdc_specs: Vec::new(),
            hvdc_init_state: None,
            n_dc: 0,
            energy_windows: Vec::new(),
            n_win: 0,
            ewin_states: Vec::new(),
            ewin_steps: Vec::new(),
            gt_win_ptr: Vec::new(),
            gt_win_idx: Vec::new(),
            gen_win_ptr: Vec::new(),
            gen_win_idx: Vec::new(),
            t_win_ptr: Vec::new(),
            t_win_idx: Vec::new(),
            iface_win_ptr: Vec::new(),
            iface_win_idx: Vec::new(),
            d_psi: Vec::new(),
            u_z_tilde: Vec::new(),
            w_z: Vec::new(),
            n_e_mat: Vec::new(),
            n_e_fac: None,
            dpsi_cur: Vec::new(),
            dpsi_try: Vec::new(),
            r_e_rhs: Vec::new(),
            r_e_cor: Vec::new(),
            r_e_total: Vec::new(),
            tau_ewin: Vec::new(),
            tau_ewin_try: Vec::new(),
            n_ramp,
            n_bess,
            m_c,
            iface_bus: Vec::new(),
            iface_cbus: Vec::new(),
            periods: Vec::new(),
            worker_scratches: Vec::new(),
            symbol_dirty: true,
            ramp_pairs: Vec::new(),
            ramp_steps: Vec::new(),
            u_coeff: Vec::new(),
            v_coeff: Vec::new(),
            d_diag: Vec::new(),
            e_diag: Vec::new(),
            h_rhs: Vec::new(),
            sigma_blocks: Vec::new(),
            gamma_blocks: Vec::new(),
            dz_cur: Vec::new(),
            dz_try: Vec::new(),
            h_cor: Vec::new(),
            h_total: Vec::new(),
            tau_ramp: Vec::new(),
            tau_ramp_try: Vec::new(),
            ramp_db: Vec::new(),
            ramp_db_try: Vec::new(),
            temp_factors: TemporalFactors::Empty,
            temp_sqd_ok: true,
            path_push: 0.0,
            path_target: 0.0,
            deadline: None,
            poisoned: false,
        }))
    })).unwrap_or(std::ptr::null_mut())
}

pub unsafe fn mp_destroy(grid: *mut MpGrid) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !grid.is_null() { drop(Box::from_raw(grid)); }
    }));
}

#[inline]
fn wrap_shift_rad(s: f64) -> f64 {
    let pi = std::f64::consts::PI;
    pi - (pi - s).rem_euclid(2.0 * pi)
}

pub unsafe fn mp_transformer_start(
    grid: *const MpGrid,
    log_tap: *const f64,
    shift_rad: *const f64,
    slack_ranked: usize,
    vm_out: *mut f64,
    va_out: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() || log_tap.is_null() || shift_rad.is_null() || vm_out.is_null() || va_out.is_null() {
            return -1;
        }
        let model = &*grid;
        let n = model.buses.len();
        let m = model.lines.len();
        if slack_ranked >= n { return -1; }
        let lt = slice::from_raw_parts(log_tap, m);
        let sh = slice::from_raw_parts(shift_rad, m);
        let mut weights = Vec::with_capacity(m);
        let mut rhs0 = vec![0.0f64; n];
        let mut rhs1 = vec![0.0f64; n];
        for e in 0..m {
            let orig_e = model.branch_perm[e];
            let lte = lt[orig_e];
            let she = wrap_shift_rad(sh[orig_e]);
            let gft = model.lines[e][2];
            let bft = model.lines[e][3];
            let w = gft * gft + bft * bft;
            weights.push(w);
            let [a, b] = model.ends[e];
            rhs0[a] += w * lte; rhs0[b] -= w * lte;
            rhs1[a] += w * she; rhs1[b] -= w * she;
        }
        if !model.sym.solve_spd_2rhs(&weights, &mut rhs0, &mut rhs1) { return -1; }
        let vm = slice::from_raw_parts_mut(vm_out, n);
        let va = slice::from_raw_parts_mut(va_out, n);
        let va_slack = rhs1[slack_ranked];
        for i in 0..n {
            vm[i] = rhs0[i].exp();
            va[i] = rhs1[i] - va_slack;
        }
        0
    })).unwrap_or(-1)
}

pub unsafe fn mp_solve(
    grid: *mut MpGrid,
    load: *const [f64; 2],      // [T * nb][2]
    bus: *mut [f64; 6],         // [T * nb][6]
    gen: *mut V,                // [T * ng][4]
    thermal: *mut [f64; 2],     // [T * ne][2]
    angle_limits: *mut [f64; 3],// [T * ne][3]
    bess_state: *mut [f64; 7],  // [T * ns][7] = [pc, pd, e, gamma, mu_pc, mu_pd, mu_e]
    nu_ramp: *mut f64,          // [(T-1) * n_ramp]
    steps: usize,
    damping: f64,
    tol: f64,
    push: f64,
    trace: *mut f64,
    recovery: u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() || load.is_null() || bus.is_null() || gen.is_null()
            || thermal.is_null() || angle_limits.is_null() || trace.is_null()
        {
            return -1;
        }
        let model = &mut *grid;
        if model.poisoned { return -1; }
        model.poisoned = true;
        model.ensure_symbol_ready();
        let t_len = model.t_len;
        let nb = model.buses.len();
        let ne = model.lines.len();
        let ng = model.gen.len();
        let ns = model.bess.len();
        let nr = model.n_ramp;
        let m_iface = t_len.saturating_sub(1);

        let load_sl = slice::from_raw_parts(load, t_len * nb);
        let bus_sl = slice::from_raw_parts_mut(bus, t_len * nb);
        let gen_sl = slice::from_raw_parts_mut(gen, t_len * ng);
        let th_sl = slice::from_raw_parts_mut(thermal, t_len * ne);
        let ang_sl = slice::from_raw_parts_mut(angle_limits, t_len * ne);
        let bess_sl = if ns > 0 {
            if bess_state.is_null() { model.poisoned = false; return -1; }
            slice::from_raw_parts_mut(bess_state, t_len * ns)
        } else {
            &mut []
        };
        let mut local_nu: Vec<f64> = Vec::new();
        let nu_sl: &mut [f64] = if nr > 0 && m_iface > 0 {
            if nu_ramp.is_null() {
                local_nu.resize(m_iface * nr, 0.0);
                &mut local_nu
            } else {
                slice::from_raw_parts_mut(nu_ramp, m_iface * nr)
            }
        } else {
            &mut []
        };
        let trace_sl = slice::from_raw_parts_mut(trace, steps + 1);

        {
            let periods_ptr = model.periods.as_mut_ptr() as usize;
            let bp = &model.branch_perm;
            let init_one = |t: usize| {
                let ps = unsafe { &mut *(periods_ptr as *mut PeriodState).add(t) };
                ps.angles.clear();
                ps.angles.reserve(ne);
                for e in 0..ne {
                    let orig_e = bp[e];
                    ps.thermal_sorted[e] = th_sl[t * ne + orig_e];
                    ps.angles.push((ang_sl[t * ne + orig_e], Pair::default()));
                }
                for s in &mut ps.line_soft { *s = ThermalSoftState::default(); }
                for s in &mut ps.bus_pq_soft { *s = BusPqSoftState::default(); }
            };
            if let Some(pool) = if model.n_threads > 1 && t_len >= 2 && t_len * ne >= 40_000 { get_pool(model.n_threads) } else { None } {
                pool.run_chunks(t_len, model.n_threads, init_one);
            } else {
                for t in 0..t_len { init_one(t); }
            }
        }
        for es in &mut model.ewin_states { *es = EnergyWindowState::default(); }

        let rc = if recovery == 1 {
            model.run_ipm_loop::<true>(load_sl, bus_sl, gen_sl, bess_sl, nu_sl, steps, damping, tol, push, trace_sl, true)
        } else {
            model.run_ipm_loop::<false>(load_sl, bus_sl, gen_sl, bess_sl, nu_sl, steps, damping, tol, push, trace_sl, recovery == 2)
        };
        model.deadline = None;

        {
            let periods_ref = &model.periods;
            let bp = &model.branch_perm;
            let th_ptr = th_sl.as_mut_ptr() as usize;
            let ang_ptr = ang_sl.as_mut_ptr() as usize;
            let wb_one = |t: usize| {
                let ps = &periods_ref[t];
                let th_t = unsafe { slice::from_raw_parts_mut((th_ptr as *mut [f64; 2]).add(t * ne), ne) };
                let ang_t = unsafe { slice::from_raw_parts_mut((ang_ptr as *mut [f64; 3]).add(t * ne), ne) };
                for e in 0..ne {
                    let orig_e = bp[e];
                    th_t[orig_e] = ps.thermal_sorted[e];
                    ang_t[orig_e][2] = ps.angles[e].0[2];
                }
            };
            if let Some(pool) = if model.n_threads > 1 && t_len >= 2 && t_len * ne >= 40_000 { get_pool(model.n_threads) } else { None } {
                pool.run_chunks(t_len, model.n_threads, wb_one);
            } else {
                for t in 0..t_len { wb_one(t); }
            }
        }
        model.poisoned = false;
        rc
    })).unwrap_or(-1)
}

/// Set an optional wall-clock deadline (`deadline_s > 0.0`) checked inside every `mp_solve` iteration.
/// Passing `<= 0.0` clears the deadline.
pub unsafe fn mp_set_deadline_s(grid: *mut MpGrid, deadline_s: f64) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() { return -1; }
        let model = &mut *grid;
        if model.poisoned { return -1; }
        if deadline_s > 0.0 && deadline_s.is_finite() {
            model.deadline = Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(deadline_s));
        } else {
            model.deadline = None;
        }
        0
    })).unwrap_or(-1)
}

/// Return the current number of active ramp-coupled generators (`n_ramp`).
pub unsafe fn mp_num_ramps(grid: *const MpGrid) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() { return 0; }
        (*grid).n_ramp
    })).unwrap_or(0)
}

/// Set per-period durations `dt_t[T]` (hours). `NULL` resets to scalar `grid.dt`.
pub unsafe fn mp_set_dt_periods(grid: *mut MpGrid, dt_t: *const f64) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() { return -1; }
        let model = &mut *grid;
        if model.poisoned { return -1; }
        if dt_t.is_null() {
            model.dt_t = vec![model.dt; model.t_len];
            return 0;
        }
        let sl = slice::from_raw_parts(dt_t, model.t_len);
        for &v in sl {
            if !(v.is_finite() && v > 0.0) { return -1; }
        }
        model.dt_t.copy_from_slice(sl);
        0
    })).unwrap_or(-1)
}

/// Set time-varying generator bounds & costs `[T * g][6]` = `[pmin, pmax, qmin, qmax, c2_n, c1_n]`.
/// `NULL` resets to static bounds from `mp_create`.
pub unsafe fn mp_set_gen_period_bounds(grid: *mut MpGrid, bounds: *const [f64; 6]) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() { return -1; }
        let model = &mut *grid;
        if model.poisoned { return -1; }
        if bounds.is_null() {
            model.gen_period_bounds = None;
            let old_gens = model.ramp_gens.clone();
            model.rebuild_ramp_list();
            model.n_ramp = model.ramp_gens.len();
            model.m_c = model.n_ramp + model.bess.len();
            if model.ramp_gens != old_gens { model.symbol_dirty = true; }
            return 0;
        }
        let ng = model.gen.len();
        let sl = slice::from_raw_parts(bounds, model.t_len * ng);
        for r in sl {
            if r[0].is_nan() || r[1].is_nan() || r[2].is_nan() || r[3].is_nan() { return -1; }
            if r[0] > r[1] || r[2] > r[3] { return -1; }
            if !(r[4].is_finite() && r[4] >= 0.0 && r[5].is_finite()) { return -1; }
        }
        model.gen_period_bounds = Some(sl.to_vec());
        let old_gens = model.ramp_gens.clone();
        model.rebuild_ramp_list();
        model.n_ramp = model.ramp_gens.len();
        model.m_c = model.n_ramp + model.bess.len();
        if model.ramp_gens != old_gens {
            model.symbol_dirty = true;
        }
        0
    })).unwrap_or(-1)
}

/// Set time-varying asymmetric ramp limits `[(T - 1) * g][2]` = `[rd_max, ru_max]` (`+inf` disables).
/// `NULL` resets to static symmetric ramps from `mp_create`.
pub unsafe fn mp_set_ramp_asymmetric(grid: *mut MpGrid, ramps: *const [f64; 2]) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() { return -1; }
        let model = &mut *grid;
        if model.poisoned { return -1; }
        let m_iface = model.t_len.saturating_sub(1);
        if ramps.is_null() || m_iface == 0 {
            model.ramp_dn_up = None;
            let old_gens = model.ramp_gens.clone();
            model.rebuild_ramp_list();
            model.n_ramp = model.ramp_gens.len();
            model.m_c = model.n_ramp + model.bess.len();
            if model.ramp_gens != old_gens { model.symbol_dirty = true; }
            return 0;
        }
        let ng = model.gen.len();
        let sl = slice::from_raw_parts(ramps, m_iface * ng);
        for &[rd, ru] in sl {
            if rd.is_nan() || ru.is_nan() || rd < 0.0 || ru < 0.0 { return -1; }
        }
        model.ramp_dn_up = Some(sl.to_vec());
        let old_gens = model.ramp_gens.clone();
        model.rebuild_ramp_list();
        model.n_ramp = model.ramp_gens.len();
        model.m_c = model.n_ramp + model.bess.len();
        if model.ramp_gens != old_gens {
            model.symbol_dirty = true;
        }
        0
    })).unwrap_or(-1)
}

/// Set time-varying bus shunts `[T * n][2]` in ranked bus order `[gs, bs]`. `NULL` resets to static.
pub unsafe fn mp_set_bus_period_shunts(grid: *mut MpGrid, shunts: *const [f64; 2]) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() { return -1; }
        let model = &mut *grid;
        if model.poisoned { return -1; }
        if shunts.is_null() {
            model.bus_period_shunts = None;
            return 0;
        }
        let nb = model.buses.len();
        let sl = slice::from_raw_parts(shunts, model.t_len * nb);
        for &[gs, bs] in sl {
            if !gs.is_finite() || !bs.is_finite() { return -1; }
        }
        model.bus_period_shunts = Some(sl.to_vec());
        0
    })).unwrap_or(-1)
}

/// Set time-varying branch parameters `[T * m][9]` in original branch order. `NULL` resets to static.
pub unsafe fn mp_set_lines_period(grid: *mut MpGrid, lines_t: *const [f64; 9]) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() { return -1; }
        let model = &mut *grid;
        if model.poisoned { return -1; }
        if lines_t.is_null() {
            model.lines_period = None;
            return 0;
        }
        let ne = model.lines.len();
        let t_len = model.t_len;
        let sl = slice::from_raw_parts(lines_t, t_len * ne);
        for r in sl {
            for c in 0..8 { if !r[c].is_finite() { return -1; } }
            if r[8].is_nan() || r[8] <= 0.0 { return -1; }
        }
        let mut perm_lines = vec![[0.0; 9]; t_len * ne];
        for t in 0..t_len {
            for e in 0..ne {
                let orig_e = model.branch_perm[e];
                perm_lines[t * ne + e] = sl[t * ne + orig_e];
            }
        }
        model.lines_period = Some(perm_lines);
        0
    })).unwrap_or(-1)
}

#[inline]
fn parse_soft_chan(w1: f64, c1: f64, c2: f64) -> Option<BusPqChanSpec> {
    if w1.is_nan() || c1.is_nan() || c2.is_nan() { return None; }
    if !c1.is_finite() {
        return Some(BusPqChanSpec { w1: 0.0, c1: f64::INFINITY, c2: f64::INFINITY, enabled: false });
    }
    if !(c1 > 0.0 && w1.is_finite() && w1 >= 0.0) { return None; }
    if w1 == 0.0 {
        let c2_eff = if c2.is_finite() {
            if c2 > 0.0 { c2 } else { return None; }
        } else {
            c1
        };
        Some(BusPqChanSpec { w1: 0.0, c1: c2_eff, c2: c2_eff, enabled: true })
    } else {
        if !(c2.is_finite() && c2 > 0.0) { return None; }
        Some(BusPqChanSpec { w1, c1, c2, enabled: true })
    }
}

/// Configure elastic bus P/Q mismatch slacks `[T * n][6]` in ranked bus order:
/// `[w_p1, c_p1, c_p2, w_q1, c_q1, c_q2]`. `c_p1 = +inf` disables P, `c_q1 = +inf` disables Q.
/// `NULL` disables all bus P/Q slacks.
pub unsafe fn mp_set_bus_pq_soft(grid: *mut MpGrid, cfg: *const [f64; 6]) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() { return -1; }
        let model = &mut *grid;
        if model.poisoned { return -1; }
        if cfg.is_null() {
            model.has_soft_pq = false;
            model.bus_pq_soft_spec.clear();
            if !model.symbol_dirty && !model.periods.is_empty() {
                for ps in &mut model.periods { ps.ensure_soft_pq(0, false); }
            }
            return 0;
        }
        let nb = model.buses.len();
        let sl = slice::from_raw_parts(cfg, model.t_len * nb);
        let mut specs = Vec::with_capacity(sl.len());
        let mut any = false;
        for r in sl {
            let Some(p) = parse_soft_chan(r[0], r[1], r[2]) else { return -1; };
            let Some(q) = parse_soft_chan(r[3], r[4], r[5]) else { return -1; };
            any |= p.enabled || q.enabled;
            specs.push(BusPqSoftSpec { p, q });
        }
        model.has_soft_pq = any;
        model.bus_pq_soft_spec = if any { specs } else { Vec::new() };
        if !model.symbol_dirty && !model.periods.is_empty() {
            for ps in &mut model.periods { ps.ensure_soft_pq(nb, any); }
        }
        0
    })).unwrap_or(-1)
}

/// Read converged elastic bus P/Q mismatch slacks `[T * n][16]` in ranked bus order:
/// `[sp_pos1, sp_pos2, sp_neg1, sp_neg2, mp_pos1, mp_pos2, mp_neg1, mp_neg2,
///   sq_pos1, sq_pos2, sq_neg1, sq_neg2, mq_pos1, mq_pos2, mq_neg1, mq_neg2]`.
pub unsafe fn mp_get_bus_pq_slacks(grid: *const MpGrid, out: *mut [f64; 16]) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() || out.is_null() { return -1; }
        let model = &*grid;
        let nb = model.buses.len();
        let out_sl = slice::from_raw_parts_mut(out, model.t_len * nb);
        if !model.has_soft_pq || model.periods.len() != model.t_len {
            for r in out_sl.iter_mut() { *r = [0.0; 16]; }
            return 0;
        }
        for t in 0..model.t_len {
            let ps = &model.periods[t];
            if ps.bus_pq_soft.len() != nb {
                for i in 0..nb { out_sl[t * nb + i] = [0.0; 16]; }
                continue;
            }
            for i in 0..nb {
                let s = &ps.bus_pq_soft[i];
                out_sl[t * nb + i] = [
                    s.p.pos.s1, s.p.pos.s2, s.p.neg.s1, s.p.neg.s2,
                    s.p.pos.m1, s.p.pos.m2, s.p.neg.m1, s.p.neg.m2,
                    s.q.pos.s1, s.q.pos.s2, s.q.neg.s1, s.q.neg.s2,
                    s.q.pos.m1, s.q.pos.m2, s.q.neg.m1, s.q.neg.m2,
                ];
            }
        }
        0
    })).unwrap_or(-1)
}

/// Configure elastic 2-tier thermal TCRP slacks `[T * m][3]` in original branch order:
/// `[w1, c1, c2]`. `c1 = +inf` disables that branch/period. `NULL` disables all.
pub unsafe fn mp_set_thermal_soft(grid: *mut MpGrid, cfg: *const [f64; 3]) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() { return -1; }
        let model = &mut *grid;
        if model.poisoned { return -1; }
        if cfg.is_null() {
            model.has_soft_thermal = false;
            model.thermal_soft_spec.clear();
            if !model.symbol_dirty && !model.periods.is_empty() {
                for ps in &mut model.periods { ps.ensure_soft_thermal(0, false); }
            }
            return 0;
        }
        let ne = model.lines.len();
        let t_len = model.t_len;
        let sl = slice::from_raw_parts(cfg, t_len * ne);
        let mut specs = vec![ThermalSoftSpec::default(); t_len * ne];
        let mut any = false;
        for t in 0..t_len {
            for e in 0..ne {
                let orig_e = model.branch_perm[e];
                let r = sl[t * ne + orig_e];
                let Some(ch) = parse_soft_chan(r[0], r[1], r[2]) else { return -1; };
                any |= ch.enabled;
                specs[t * ne + e] = ThermalSoftSpec { w1: ch.w1, c1: ch.c1, c2: ch.c2, enabled: ch.enabled };
            }
        }
        model.has_soft_thermal = any;
        model.thermal_soft_spec = if any { specs } else { Vec::new() };
        if !model.symbol_dirty && !model.periods.is_empty() {
            for ps in &mut model.periods { ps.ensure_soft_thermal(ne, any); }
        }
        0
    })).unwrap_or(-1)
}

/// Read converged elastic thermal TCRP slacks `[T * m][4]` in original branch order:
/// `[s1, s2, m1, m2]`.
pub unsafe fn mp_get_thermal_slacks(grid: *const MpGrid, out: *mut [f64; 4]) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() || out.is_null() { return -1; }
        let model = &*grid;
        let ne = model.lines.len();
        let out_sl = slice::from_raw_parts_mut(out, model.t_len * ne);
        if !model.has_soft_thermal || model.periods.len() != model.t_len {
            for r in out_sl.iter_mut() { *r = [0.0; 4]; }
            return 0;
        }
        for t in 0..model.t_len {
            let ps = &model.periods[t];
            if ps.line_soft.len() != ne {
                for e in 0..ne { out_sl[t * ne + e] = [0.0; 4]; }
                continue;
            }
            for e in 0..ne {
                let orig_e = model.branch_perm[e];
                let s = &ps.line_soft[e];
                out_sl[t * ne + orig_e] = [s.s1, s.s2, s.m1, s.m2];
            }
        }
        0
    })).unwrap_or(-1)
}

/// Configure native HVDC links across all T periods.
/// `dc_ends`: `[n_dc][2]` ranked `[f_bus, t_bus]`.
/// `dc_params`: `[n_dc][12]` = `[p_min, p_max, q_fr_min, q_fr_max, q_to_min, q_to_max, loss0, loss1, s_fr_max, s_to_max, c1, c2]`.
/// `s_*_max <= 0 || +inf` disables the converter MVA circle. `n_dc == 0` clears HVDC links.
pub unsafe fn mp_set_hvdc(
    grid: *mut MpGrid,
    n_dc: usize,
    dc_ends: *const [usize; 2],
    dc_params: *const [f64; 12],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() { return -1; }
        let model = &mut *grid;
        if model.poisoned { return -1; }
        if n_dc == 0 {
            model.dc_ends.clear();
            model.hvdc_specs.clear();
            model.hvdc_init_state = None;
            model.n_dc = 0;
            model.symbol_dirty = true;
            return 0;
        }
        if dc_ends.is_null() || dc_params.is_null() { return -1; }
        let nb = model.buses.len();
        let ends_sl = slice::from_raw_parts(dc_ends, n_dc);
        let params_sl = slice::from_raw_parts(dc_params, n_dc);
        let mut specs = Vec::with_capacity(n_dc);
        for d in 0..n_dc {
            let [fr, to] = ends_sl[d];
            if fr >= nb || to >= nb || fr == to { return -1; }
            let p = params_sl[d];
            for c in 0..6 { if p[c].is_nan() { return -1; } }
            if p[0] > p[1] || p[2] > p[3] || p[4] > p[5] { return -1; }
            let (loss0, loss1) = (p[6], p[7]);
            if !(loss0.is_finite() && loss0 >= 0.0 && loss1.is_finite() && loss1 >= 0.0 && loss1 < 1.0) { return -1; }
            let (s_fr_max, s_to_max) = (p[8], p[9]);
            if s_fr_max.is_nan() || s_to_max.is_nan() { return -1; }
            let (c1, c2) = (p[10], p[11]);
            if !(c1.is_finite() && c2.is_finite() && c2 >= 0.0) { return -1; }
            let has_loss = loss0 > 0.0 || loss1 > 0.0;
            let has_s_fr = !has_loss && s_fr_max.is_finite() && s_fr_max > 0.0;
            let has_s_to = !has_loss && s_to_max.is_finite() && s_to_max > 0.0;
            specs.push(HvdcSpec {
                f_bus: fr,
                t_bus: to,
                p_min: p[0],
                p_max: p[1],
                q_fr_min: p[2],
                q_fr_max: p[3],
                q_to_min: p[4],
                q_to_max: p[5],
                loss0,
                loss1,
                s_fr_max: if has_s_fr { s_fr_max } else { f64::INFINITY },
                s_to_max: if has_s_to { s_to_max } else { f64::INFINITY },
                c1,
                c2,
                has_loss,
                has_s_fr,
                has_s_to,
            });
        }
        model.dc_ends = ends_sl.to_vec();
        model.hvdc_specs = specs;
        model.hvdc_init_state = None;
        model.n_dc = n_dc;
        model.symbol_dirty = true;
        0
    })).unwrap_or(-1)
}

/// Set HVDC primal/dual warm-start state `[T * n_dc][6]` = `[p_dc, q_fr, q_to, m_p, m_q_fr, m_q_to]`.
pub unsafe fn mp_set_hvdc_state(grid: *mut MpGrid, state: *const [f64; 6]) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() { return -1; }
        let model = &mut *grid;
        if model.poisoned { return -1; }
        if model.n_dc == 0 { return 0; }
        if state.is_null() { return -1; }
        let sl = slice::from_raw_parts(state, model.t_len * model.n_dc);
        for r in sl {
            for &v in r { if !v.is_finite() { return -1; } }
        }
        model.hvdc_init_state = Some(sl.to_vec());
        if !model.symbol_dirty && !model.periods.is_empty() {
            model.apply_hvdc_init_to_periods();
        }
        0
    })).unwrap_or(-1)
}

/// Read converged HVDC primal/dual state `[T * n_dc][6]` = `[p_dc, q_fr, q_to, m_p, m_q_fr, m_q_to]`.
pub unsafe fn mp_get_hvdc_state(grid: *const MpGrid, out: *mut [f64; 6]) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() { return -1; }
        let model = &*grid;
        if model.n_dc == 0 { return 0; }
        if out.is_null() { return -1; }
        let out_sl = slice::from_raw_parts_mut(out, model.t_len * model.n_dc);
        if model.periods.len() != model.t_len {
            if let Some(ref init) = model.hvdc_init_state {
                out_sl.copy_from_slice(init);
            } else {
                for t in 0..model.t_len {
                    for d in 0..model.n_dc {
                        let h = hvdc_default_state(&model.hvdc_specs[d]);
                        out_sl[t * model.n_dc + d] = [h.p_dc, h.q_fr, h.q_to, h.m_p, h.m_q_fr, h.m_q_to];
                    }
                }
            }
            return 0;
        }
        for t in 0..model.t_len {
            let ps = &model.periods[t];
            for d in 0..model.n_dc {
                let h = &ps.hvdc[d];
                out_sl[t * model.n_dc + d] = [h.p_dc, h.q_fr, h.q_to, h.m_p, h.m_q_fr, h.m_q_to];
            }
        }
        0
    })).unwrap_or(-1)
}

/// Configure bordered multi-interval energy windows.
/// `win_meta`: `[n_win][3]` = `[gen_idx, t_start, t_end]` (inclusive `0 <= t_start <= t_end < T`).
/// `win_spec`: `[n_win][4]` = `[e_min, e_max, c_e_lb, c_e_ub]` (`c_e = +inf` hard, finite `> 0` soft linear).
pub unsafe fn mp_set_energy_windows(
    grid: *mut MpGrid,
    n_win: usize,
    win_meta: *const [usize; 3],
    win_spec: *const [f64; 4],
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() { return -1; }
        let model = &mut *grid;
        if model.poisoned { return -1; }
        if n_win == 0 {
            model.energy_windows.clear();
            model.n_win = 0;
            model.symbol_dirty = true;
            return 0;
        }
        if win_meta.is_null() || win_spec.is_null() { return -1; }
        let ng = model.gen.len();
        let t_len = model.t_len;
        let meta_sl = slice::from_raw_parts(win_meta, n_win);
        let spec_sl = slice::from_raw_parts(win_spec, n_win);
        let mut wins = Vec::with_capacity(n_win);
        for w in 0..n_win {
            let [gen_idx, t_start, t_end] = meta_sl[w];
            if gen_idx >= ng || t_start > t_end || t_end >= t_len { return -1; }
            let [e_min, e_max, c_e_lb, c_e_ub] = spec_sl[w];
            if e_min.is_nan() || e_max.is_nan() || e_min > e_max { return -1; }
            if c_e_lb.is_nan() || c_e_ub.is_nan() || c_e_lb <= 0.0 || c_e_ub <= 0.0 { return -1; }
            let bus = model.gen[gen_idx][0] as usize;
            wins.push(EnergyWindowSpec {
                gen_idx,
                bus,
                cbus: 0,
                t_start,
                t_end,
                e_min,
                e_max,
                c_e_lb,
                c_e_ub,
            });
        }
        model.energy_windows = wins;
        model.n_win = n_win;
        model.symbol_dirty = true;
        0
    })).unwrap_or(-1)
}

/// Read converged energy-window states `[n_win][4]` = `[energy_actual, slack_lb, slack_ub, dual_lam]`.
pub unsafe fn mp_get_energy_window_state(grid: *const MpGrid, out: *mut [f64; 4]) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if grid.is_null() { return -1; }
        let model = &*grid;
        if model.n_win == 0 { return 0; }
        if out.is_null() { return -1; }
        let out_sl = slice::from_raw_parts_mut(out, model.n_win);
        if model.ewin_states.len() != model.n_win {
            for r in out_sl.iter_mut() { *r = [0.0; 4]; }
            return 0;
        }
        for w in 0..model.n_win {
            let st = &model.ewin_states[w];
            out_sl[w] = [st.e_actual, st.lb.slack_e, st.ub.slack_e, st.ub.psi - st.lb.psi];
        }
        0
    })).unwrap_or(-1)
}

// ============================================================================
// Unit Tests: Exact Linear Algebra Parity (Monolithic KKT vs Block-Tridiagonal CR)
// ============================================================================
#[cfg(test)]
mod tests {
    use super::*;

    fn dense_solve(n: usize, mut a: Vec<f64>, mut b: Vec<f64>) -> Vec<f64> {
        for k in 0..n {
            let mut p = k;
            let mut best = a[k * n + k].abs();
            for i in (k + 1)..n {
                if a[i * n + k].abs() > best { best = a[i * n + k].abs(); p = i; }
            }
            assert!(best > 1e-14);
            if p != k {
                b.swap(p, k);
                for j in 0..n { a.swap(k * n + j, p * n + j); }
            }
            for i in (k + 1)..n {
                let f = a[i * n + k] / a[k * n + k];
                b[i] -= f * b[k];
                for j in (k + 1)..n { a[i * n + j] -= f * a[k * n + j]; }
            }
        }
        for i in (0..n).rev() {
            let mut s = b[i];
            for j in (i + 1)..n { s -= a[i * n + j] * b[j]; }
            b[i] = s / a[i * n + i];
        }
        b
    }

    #[test]
    fn test_spatial_schur_g_exact() {
        let n = 14;
        let edges = vec![
            [0, 1], [0, 4], [1, 2], [1, 3], [1, 4], [2, 3], [3, 4], [3, 6], [3, 8],
            [4, 5], [5, 10], [5, 11], [5, 12], [6, 7], [6, 8], [8, 9], [8, 13],
            [9, 10], [11, 12], [12, 13],
        ];
        let rank = fast_min_fill_and_postorder(n, &edges);
        let rends: Vec<[usize; 2]> = edges.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let coupled = vec![rank[0], rank[2], rank[5], rank[11], rank[13]];
        let sym = SpatialSymbol::new(n, &rends, &coupled);
        let mut pf = PeriodFactor::new(&sym);

        for k in 0..n {
            let mut d = ZERO;
            d[0][0] = 5.0 + 0.2 * k as f64;
            d[1][1] = 4.0 + 0.1 * k as f64;
            d[2][2] = -1.2 - 0.05 * k as f64;
            d[3][3] = -1.5 - 0.07 * k as f64;
            d[0][2] = 0.7; d[2][0] = 0.7;
            d[1][3] = -0.6; d[3][1] = -0.6;
            pf.orig_diag[k] = d;
            pf.rhs[k] = [0.5, -0.3, 1.1, -0.8];
        }
        for idx in 0..sym.orig_u.len() {
            let mut o = ZERO;
            o[0][0] = -0.25; o[1][1] = -0.18;
            o[0][2] = 0.12; o[2][0] = -0.14;
            o[1][3] = 0.09; o[3][1] = -0.11;
            pf.orig_off[idx] = o;
        }

        // Reference via dense 4n x 4n inversion
        let dim = 4 * n;
        let mut full = vec![0.0; dim * dim];
        for k in 0..n {
            for r in 0..4 {
                for c in 0..4 {
                    full[(4 * k + r) * dim + (4 * k + c)] = pf.orig_diag[k][r][c];
                }
            }
        }
        for idx in 0..sym.orig_u.len() {
            let u = sym.orig_u[idx] as usize;
            let v = sym.orig_v[idx] as usize;
            for r in 0..4 {
                for c in 0..4 {
                    full[(4 * v + r) * dim + (4 * u + c)] = pf.orig_off[idx][r][c];
                    full[(4 * u + c) * dim + (4 * v + r)] = pf.orig_off[idx][r][c];
                }
            }
        }

        let mut scratch = PeriodScratch::new(&sym);
        pf.factor_and_solve_spatial::<1>(&sym, &mut scratch, true).unwrap();
        pf.compute_schur_g(&sym, &mut scratch);

        let nc = sym.coupled_buses.len();
        let mut max_err = 0.0f64;
        for c in 0..nc {
            let mut e_vec = vec![0.0; dim];
            e_vec[4 * (sym.coupled_buses[c] as usize) + 2] = 1.0;
            let col = dense_solve(dim, full.clone(), e_vec);
            for r in 0..nc {
                let ref_val = col[4 * (sym.coupled_buses[r] as usize) + 2];
                max_err = max_err.max((pf.g_mat[r * nc + c] - ref_val).abs());
            }
        }
        assert!(max_err < 1e-12, "G_t mismatch max_err={max_err:e}");
    }

    #[test]
    fn test_block_tridiag_thomas_and_cr_exact() {
        let m = 10;
        let n_neg = 6;
        let nb = 11; // M = 11 interfaces
        let mut seed: u64 = 0x55aa_1234_9876_fedc;
        let mut next_f = || -> f64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };

        let mut diag = vec![vec![0.0; m * m]; nb];
        let mut sub = vec![vec![0.0; m * m]; nb - 1];
        for t in 0..nb {
            for i in 0..m {
                for j in 0..=i {
                    let v = 0.1 * next_f();
                    diag[t][i * m + j] = v;
                    diag[t][j * m + i] = v;
                }
                diag[t][i * m + i] = if i < n_neg { -5.0 - 0.5 * next_f().abs() } else { 5.0 + 0.5 * next_f().abs() };
            }
            if t + 1 < nb {
                for i in 0..m {
                    for j in 0..m {
                        sub[t][i * m + j] = 0.08 * next_f();
                    }
                }
            }
        }

        let dim = nb * m;
        let mut full = vec![0.0; dim * dim];
        for t in 0..nb {
            for i in 0..m {
                for j in 0..m {
                    full[(t * m + i) * dim + (t * m + j)] = diag[t][i * m + j];
                }
            }
            if t + 1 < nb {
                for i in 0..m {
                    for j in 0..m {
                        let v = sub[t][i * m + j];
                        full[((t + 1) * m + i) * dim + (t * m + j)] = v;
                        full[(t * m + j) * dim + ((t + 1) * m + i)] = v;
                    }
                }
            }
        }
        let rhs: Vec<f64> = (0..dim).map(|_| next_f()).collect();
        let x_ref = dense_solve(dim, full, rhs.clone());

        let (tf_th, sqd_th) = TemporalFactors::factor_thomas(m, n_neg, &diag, &sub).unwrap();
        assert!(sqd_th);
        let mut x_th = rhs.clone();
        tf_th.solve(&mut x_th, 1);
        let err_th = x_th.iter().zip(&x_ref).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(err_th < 1e-12, "Thomas err={err_th:e}");

        let (tf_cr, sqd_cr) = TemporalFactors::factor_cr(m, n_neg, &diag, &sub, 4).unwrap();
        assert!(sqd_cr);
        let mut x_cr = rhs.clone();
        tf_cr.solve(&mut x_cr, 4);
        let err_cr = x_cr.iter().zip(&x_ref).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(err_cr < 1e-12, "Cyclic Reduction err={err_cr:e}");
    }

    #[test]
    fn test_spd_halfsolve_blocked_chol_and_cr_exact() {
        // Exercises blocked BK=32 Cholesky, AVX-512 SYRK half-solve, Thomas, and Cyclic Reduction on SPD (n_neg=0).
        let m = 72;
        let nb = 9;
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut next_f = || -> f64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };

        let mut diag = vec![vec![0.0; m * m]; nb];
        let mut sub = vec![vec![0.0; m * m]; nb - 1];
        for t in 0..nb {
            for i in 0..m {
                for j in 0..=i {
                    let v = 0.02 * next_f();
                    diag[t][i * m + j] = v;
                    diag[t][j * m + i] = v;
                }
                diag[t][i * m + i] = 10.0 + next_f().abs();
            }
            if t + 1 < nb {
                for i in 0..m {
                    for j in 0..m {
                        sub[t][i * m + j] = 0.015 * next_f();
                    }
                }
            }
        }
        let rhs: Vec<f64> = (0..nb * m).map(|_| next_f()).collect();
        let (tf_th, spd_th) = TemporalFactors::factor_thomas(m, 0, &diag, &sub).unwrap();
        assert!(spd_th);
        let mut x_th = rhs.clone();
        tf_th.solve(&mut x_th, 1);

        let (tf_cr, spd_cr) = TemporalFactors::factor_cr(m, 0, &diag, &sub, 4).unwrap();
        assert!(spd_cr);
        let mut x_cr = rhs.clone();
        tf_cr.solve(&mut x_cr, 4);

        // Verify exact block-tridiagonal residual ||S x - rhs||_inf < 1e-12 for BOTH Thomas and CR
        for (name, x) in [("SPD-Thomas", &x_th), ("SPD-CR", &x_cr)] {
            let mut max_res = 0.0f64;
            for t in 0..nb {
                for i in 0..m {
                    let mut ax = 0.0;
                    for j in 0..m { ax += diag[t][i * m + j] * x[t * m + j]; }
                    if t > 0 {
                        for j in 0..m { ax += sub[t - 1][i * m + j] * x[(t - 1) * m + j]; }
                    }
                    if t + 1 < nb {
                        for j in 0..m { ax += sub[t][j * m + i] * x[(t + 1) * m + j]; }
                    }
                    max_res = max_res.max((ax - rhs[t * m + i]).abs());
                }
            }
            assert!(max_res < 1e-12, "{name} residual={max_res:e}");
        }
    }

    #[test]
    fn packed_thomas_reuses_workspace_and_recovers_from_indefinite_pivots() {
        let m = 131;
        let mut packed = TemporalFactors::Empty;
        for (nb, threads) in [(5, 2), (4, 1), (6, 2)] {
            let mut diag = vec![vec![0.0; m*m]; nb];
            let mut sub = vec![vec![0.0; m*m]; nb-1];
            for t in 0..nb {
                for i in 0..m {
                    diag[t][i*m+i] = 4.0 + (i+t) as f64 / m as f64;
                    for j in 0..i {
                        let v = ((i + j + t) as f64).cos() * 0.002;
                        diag[t][i*m+j] = v;
                        diag[t][j*m+i] = v;
                    }
                    if t > 0 {
                        for j in 0..m { sub[t-1][i*m+j] = ((2*i+j+t) as f64).sin() * 0.003; }
                    }
                }
            }
            assert_eq!(packed.refactor_spd(m, &diag, &sub, threads, true, 0), Some(true));
            let (reference, _) = TemporalFactors::factor_thomas(m, 0, &diag, &sub).unwrap();
            let mut x: Vec<_> = (0..nb*m*2).map(|i| (i as f64).cos()).collect();
            let mut expected = x.clone();
            packed.solve_mat(2, &mut x, threads);
            reference.solve_mat(2, &mut expected, 1);
            assert!(x.iter().zip(&expected).all(|(a,b)| (a-b).abs() < 1e-12));
            diag[nb/2][0] = -1.;
            assert_eq!(packed.refactor_spd(m, &diag, &sub, threads, true, 0), Some(false));
            if nb == 6 {
                assert_eq!(packed.refactor_spd(m, &diag, &sub, threads, false, 0), Some(false));
                let (reference, _) = TemporalFactors::factor_thomas(m, 0, &diag, &sub).unwrap();
                let mut x = vec![1.; nb*m];
                let mut expected = x.clone();
                packed.solve(&mut x, threads);
                reference.solve(&mut expected, 1);
                assert!(x.iter().zip(&expected).all(|(a,b)| (a-b).abs() < 1e-12));
            }
        }
    }

    #[test]
    fn test_bordered_energy_windows_linear_parity_exact() {
        use native_grid_core::BranchAdmittance;

        // Test both (a) m_c > 0 (ramps + BESS + overlapping energy windows) and (b) m_c == 0 (energy windows only).
        for with_tridiag in [true, false] {
            let t_len = 5usize;
            let n = 4usize;
            let m = 4usize;
            let g = 2usize;
            let ns = if with_tridiag { 1 } else { 0 };

            let raw_ends = vec![[0usize, 1], [1, 2], [2, 3], [0, 3]];
            let mut rank = vec![0usize; n];
            unsafe { mp_order(n, m, raw_ends.as_ptr(), rank.as_mut_ptr()) };
            let mut order = vec![0usize; n];
            for (o, &r) in rank.iter().enumerate() { order[r] = o; }
            let ends_r: Vec<[usize; 2]> = raw_ends.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
            let y = BranchAdmittance::from_pi_model(0.02, 0.10, 0.02, 1.0, 0.0);
            let lines = vec![y.to_line_row(2.5); m];
            let raw_buses = vec![
                [0.0, 0.0, 0.95, 1.05, 0.0, 0.0],
                [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
                [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
                [0.0, 0.0, 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY],
            ];
            let buses_r: Vec<[f64; 6]> = order.iter().map(|&o| raw_buses[o]).collect();
            let r0 = if with_tridiag { 0.25 } else { f64::INFINITY };
            let gens = vec![
                [rank[0] as f64, 0.0, 2.0, -1.0, 1.0, 0.05, 0.40, r0],
                [rank[2] as f64, 0.0, 2.0, -1.0, 1.0, 0.10, 0.80, f64::INFINITY],
            ];
            let bess = vec![[rank[3] as f64, 0.25, 0.25, 0.1, 0.9, 0.5, 0.5, 0.95, 0.95, 1e-4, 1e-5]];

            let ptr = unsafe {
                mp_create(
                    t_len, 1.0, n, m, g, ns,
                    ends_r.as_ptr(), buses_r.as_ptr(), lines.as_ptr(), gens.as_ptr(),
                    if ns > 0 { bess.as_ptr() } else { std::ptr::null() },
                )
            };
            assert!(!ptr.is_null());

            let dt_t = [0.5, 1.0, 1.25, 0.75, 1.5];
            assert_eq!(unsafe { mp_set_dt_periods(ptr, dt_t.as_ptr()) }, 0);

            // 3 overlapping energy windows: two overlapping on gen 0, one on gen 1
            let win_meta = [[0usize, 0, 3], [0, 2, 4], [1, 1, 4]];
            let win_spec = [
                [0.5, 2.5, f64::INFINITY, f64::INFINITY],
                [0.4, 2.0, 10.0, f64::INFINITY],
                [f64::NEG_INFINITY, 1.5, f64::INFINITY, 12.0],
            ];
            assert_eq!(unsafe { mp_set_energy_windows(ptr, 3, win_meta.as_ptr(), win_spec.as_ptr()) }, 0);

            let model = unsafe { &mut *ptr };
            model.ensure_symbol_ready();
            for t in 0..t_len {
                model.periods[t].angles = vec![([-1.0, 1.0, 0.0], Pair::default()); m];
            }
            let load = vec![[0.3, 0.1]; t_len * n];
            let bus = vec![[1.0, 0.0, -0.5, 0.0, 0.0, 0.0]; t_len * n];
            let gen = vec![[0.6, 0.1, 0.0, 0.0]; t_len * g];
            let bess_st = vec![[0.05, 0.05, 0.5, 0.0, 0.0, 0.0, 0.0]; t_len * ns];
            let nu_ramp = vec![0.0; (t_len - 1) * model.n_ramp];

            model.path_push = 0.2;
            model.path_target = 0.04;
            let _ = model.assemble_all(&load, &bus, &gen, &bess_st, &nu_ramp, 1e-5, THERMAL_HESS_CAP, 0.0);
            let mut a = 0.0; let mut b = 0.0; let mut c = 0.0;
            model.factor_and_solve_coupled::<0>(true, false, &mut a, &mut b, &mut c, false).unwrap();

            // Build exact dense monolithic KKT system over [y_0..y_{T-1}, z_0..z_{M-1}, psi_0..psi_{nw-1}]
            let m_iface = t_len - 1;
            let mc = model.m_c;
            let nw = model.n_win;
            let n_y = t_len * 4 * n;
            let n_z = m_iface * mc;
            let dim = n_y + n_z + nw;
            let mut full = vec![0.0; dim * dim];
            let mut rhs = vec![0.0; dim];

            for t in 0..t_len {
                let pf = &model.periods[t].pf;
                let off_t = t * 4 * n;
                for k in 0..n {
                    for r in 0..4 {
                        rhs[off_t + 4 * k + r] = pf.rhs_orig[k][r];
                        for cc in 0..4 {
                            full[(off_t + 4 * k + r) * dim + (off_t + 4 * k + cc)] = pf.orig_diag[k][r][cc];
                        }
                    }
                }
                for idx in 0..model.sym.orig_u.len() {
                    let u = model.sym.orig_u[idx] as usize;
                    let v = model.sym.orig_v[idx] as usize;
                    for r in 0..4 {
                        for cc in 0..4 {
                            full[(off_t + 4 * v + r) * dim + (off_t + 4 * u + cc)] = pf.orig_off[idx][r][cc];
                            full[(off_t + 4 * u + cc) * dim + (off_t + 4 * v + r)] = pf.orig_off[idx][r][cc];
                        }
                    }
                }
            }
            for t in 0..m_iface {
                let z0 = n_y + t * mc;
                for j in 0..mc {
                    rhs[z0 + j] = model.h_rhs[t][j];
                    full[(z0 + j) * dim + (z0 + j)] = model.d_diag[t][j];
                    if t > 0 {
                        let zp = n_y + (t - 1) * mc + j;
                        full[(z0 + j) * dim + zp] = model.e_diag[t - 1][j];
                        full[zp * dim + (z0 + j)] = model.e_diag[t - 1][j];
                    }
                    let bi = model.iface_bus[j];
                    let yt = t * 4 * n + 4 * bi + 2;
                    let ytp1 = (t + 1) * 4 * n + 4 * bi + 2;
                    full[(z0 + j) * dim + yt] = model.u_coeff[t][j];
                    full[yt * dim + (z0 + j)] = model.u_coeff[t][j];
                    full[(z0 + j) * dim + ytp1] = model.v_coeff[t][j];
                    full[ytp1 * dim + (z0 + j)] = model.v_coeff[t][j];
                }
            }
            for wi in 0..nw {
                let ws = model.energy_windows[wi];
                let rw = n_y + n_z + wi;
                rhs[rw] = model.r_e_rhs[wi];
                for wj in 0..nw {
                    full[rw * dim + (n_y + n_z + wj)] = -model.d_psi[wi * nw + wj];
                }
                for t in ws.t_start..=ws.t_end {
                    let inv_g = model.periods[t].gen_step[ws.gen_idx][0].inv;
                    let dt = model.dt_t[t];
                    let cy = t * 4 * n + 4 * ws.bus + 2;
                    let c_uy = -inv_g * dt;
                    full[rw * dim + cy] += c_uy;
                    full[cy * dim + rw] += c_uy;
                    if let Some(rg) = model.gen_to_ramp[ws.gen_idx] {
                        if t < m_iface {
                            let cz = n_y + t * mc + rg;
                            let c_uz = model.ramp_steps[t][rg].sqrt_w * inv_g * dt;
                            full[rw * dim + cz] += c_uz;
                            full[cz * dim + rw] += c_uz;
                        }
                        if t > 0 {
                            let cz = n_y + (t - 1) * mc + rg;
                            let c_uz = model.ramp_steps[t - 1][rg].sqrt_w * inv_g * dt;
                            full[rw * dim + cz] += c_uz;
                            full[cz * dim + rw] += c_uz;
                        }
                    }
                }
            }

            let x_ref = dense_solve(dim, full.clone(), rhs.clone());
            let mut max_err = 0.0f64;
            for t in 0..t_len {
                for k in 0..n {
                    for c in 0..4 {
                        max_err = max_err.max((model.periods[t].dx_cur[k][c] - x_ref[t * 4 * n + 4 * k + c]).abs());
                    }
                }
            }
            for r in 0..n_z {
                max_err = max_err.max((model.dz_cur[r] - x_ref[n_y + r]).abs());
            }
            for w in 0..nw {
                max_err = max_err.max((model.dpsi_cur[w] - x_ref[n_y + n_z + w]).abs());
            }
            assert!(max_err < 1e-12, "Bordered factor_and_solve_coupled parity failed (with_tridiag={with_tridiag}): max_err={max_err:e}");

            // Check coupled_residual() is also < 1e-12
            for t in 0..t_len { let ps = &mut model.periods[t]; ps.rhs_total.copy_from_slice(&ps.pf.rhs_orig); }
            for t in 0..m_iface { model.h_total[t * mc..(t + 1) * mc].copy_from_slice(&model.h_rhs[t]); }
            model.r_e_total.copy_from_slice(&model.r_e_rhs);
            let (cr, _) = model.coupled_residual();
            assert!(cr < 1e-12, "coupled_residual={cr:e}");

            // Also verify solve_coupled_with_factors on an arbitrary second RHS
            let mut rhs2 = vec![0.0; dim];
            for i in 0..dim { rhs2[i] = ((i as f64) * 0.37).sin(); }
            for t in 0..t_len {
                for k in 0..n {
                    for c in 0..4 {
                        model.periods[t].rhs_cor[k][c] = rhs2[t * 4 * n + 4 * k + c];
                    }
                }
            }
            for r in 0..n_z { model.h_cor[r] = rhs2[n_y + r]; }
            for w in 0..nw { model.r_e_cor[w] = rhs2[n_y + n_z + w]; }
            model.solve_coupled_with_factors();
            let x_ref2 = dense_solve(dim, full, rhs2);
            let mut max_err2 = 0.0f64;
            for t in 0..t_len {
                for k in 0..n {
                    for c in 0..4 {
                        max_err2 = max_err2.max((model.periods[t].rhs_cor[k][c] - x_ref2[t * 4 * n + 4 * k + c]).abs());
                    }
                }
            }
            for r in 0..n_z {
                max_err2 = max_err2.max((model.h_cor[r] - x_ref2[n_y + r]).abs());
            }
            for w in 0..nw {
                max_err2 = max_err2.max((model.r_e_cor[w] - x_ref2[n_y + n_z + w]).abs());
            }
            assert!(max_err2 < 1e-12, "solve_coupled_with_factors parity failed (with_tridiag={with_tridiag}): max_err={max_err2:e}");

            unsafe { mp_destroy(ptr) };
        }
    }
}
