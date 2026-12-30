//! Zero-rebuild Batched SIMD N-1 contingency AC-OPF engine.
#![allow(clippy::all)]

// Copyright (c) 2026 Hugo Polloli
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! SCOPF-08: Batched SIMD Contingency Factorization & Symbolic Reuse Engine (Pure Rust).
//!
//! Architecture:
//! 1. Zero-rebuild N-0 SymbolicPlan reuse for all N-1 single-line outages:
//!    - Removing branch e leaves a strict subgraph G_e <= G_0, so L(G_e) <= L(G_0).
//!    - Ordering (FIFO min-fill + etree postorder) and supernodal symbolic factorization
//!      execute ONCE for N-0 and are shared read-only (&SharedModel) across all workers
//!      and all M line outages (including N-1 sparse SPD transformer starts).
//! 2. Zero-fork native Rust persistent thread pool with per-worker reusable numeric
//!    workspaces (zero per-contingency malloc/free, zero Python fork/pickle overhead,
//!    atomic work-stealing across 8-16 threads).
//! 3. Horizontal W-wide SIMD batched contingency factorization & IPM (W=4 AVX2, W=8 AVX-512):
//!    - SoA 64-byte aligned [f64; W] blocks across W contingencies sharing the same N-0
//!      SymbolicPlan (1/W symbolic index traffic, branchless masked scaled-partial-pivoting
//!      4x4 Gauss-Jordan inverse, zero-shuffle Schur complement updates, wavefront dynamic
//!      lane refill, and automatic scalar fallback for hard/infeasible contingencies).
#![allow(clippy::needless_range_loop)]
#![allow(dead_code)]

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

use native_grid_core::simd::{
    detect_simd_tier, product, sincos_batch8, sub_mm_4x4_atdup_scalar, sub_mtv, sub_mtv_scalar,
    AtDup, PackedL, SIMD_AVX2, SIMD_AVX512, SIMD_SCALAR,
};
#[cfg(target_arch = "x86_64")]
use native_grid_core::simd::{
    mul_left_inv_avx2, sub_mm_4x4_atdup_avx2, sub_mtv_avx2, sub_packed_avx512,
};

type V = [f64; 4];
type M = [V; 4];
const ZERO: M = [[0.0; 4]; 4];

const THERMAL_PROX: f64 = 1e-3;
const THERMAL_HESS_CAP: f64 = 3e10;
const THERMAL_COUPLE: f64 = 1.0 - 1e-7;

#[inline(always)]
fn max_nan(a: f64, b: f64) -> f64 {
    if b.is_nan() || b > a { b } else { a }
}

#[inline(always)]
fn thermal_prox(limit: f64, dual: f64) -> f64 {
    THERMAL_PROX.min(1e-4 * limit) / dual.max(1.0)
}

#[inline(always)]
fn wrap_shift_rad(s: f64) -> f64 {
    let pi = std::f64::consts::PI;
    pi - (pi - s).rem_euclid(2.0 * pi)
}

// ============================================================================
// Persistent Panic-Safe Native Rust Thread Pool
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
            let _g = slot.mu.lock().unwrap_or_else(|e| e.into_inner());
            slot.cv.notify_one();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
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
                    for _ in 0..4000 {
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
        let wait_guard = WaitGuard {
            inner: &self.inner,
            target: workers - 1,
        };
        for tid in 1..workers {
            let slot = &self.inner.slots[tid - 1];
            let g = slot.gen.load(Ordering::Relaxed) + 1;
            slot.gen.store(g, Ordering::SeqCst);
            if slot.parked.load(Ordering::SeqCst) {
                let _g = slot.mu.lock().unwrap_or_else(|e| e.into_inner());
                slot.cv.notify_one();
            }
        }
        f(0, workers);
        drop(wait_guard);
        if self.inner.panicked.load(Ordering::Acquire) {
            panic!("worker thread panicked during batch solve");
        }
    }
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
            let max_t = avail.min(32);
            if max_t > 1 {
                Some(ThreadPool::new(max_t))
            } else {
                None
            }
        })
        .as_ref()?;
    if std::process::id() != pool.pid {
        return None;
    }
    Some(pool)
}

// ============================================================================
// Scalar & Single-Contingency AVX-512 / AVX2 Kernels
// ============================================================================
#[inline(always)]
fn dot4(u: V, v: V) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2] + u[3] * v[3]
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
fn syrk_lower_rm(m_rows: usize, kw: usize, ld: usize, l_cm: &[f64], a_cm: &[f64], u_rm: &mut [f64], u_ld: usize) {
    native_grid_core::simd::syrk_lower_rm(m_rows, kw, ld, l_cm, a_cm, u_rm, u_ld, 0, m_rows);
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
// Ordering & Connected Components (Executed ONCE for N-0)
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

    // Etree Postorder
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

fn count_connected_components(n: usize, edges: &[[usize; 2]]) -> usize {
    if n == 0 { return 0; }
    let mut parent: Vec<usize> = (0..n).collect();
    let mut rank = vec![0u8; n];
    let mut comps = n;
    for &[a, b] in edges {
        if a >= n || b >= n { return usize::MAX; }
        let mut ra = a;
        while parent[ra] != ra { parent[ra] = parent[parent[ra]]; ra = parent[ra]; }
        let mut rb = b;
        while parent[rb] != rb { parent[rb] = parent[parent[rb]]; rb = parent[rb]; }
        if ra != rb {
            if rank[ra] < rank[rb] { parent[ra] = rb; }
            else if rank[ra] > rank[rb] { parent[rb] = ra; }
            else { parent[rb] = ra; rank[ra] += 1; }
            comps -= 1;
        }
    }
    comps
}

// ============================================================================
// Immutable Shared N-0 SymbolicPlan (reused from native-grid-core via Arc) & SharedModel
// ============================================================================
use native_grid_core::plan::SymbolicPlan;

pub struct SharedModel {
    pub sym: Arc<SymbolicPlan>,
    branch_perm: Vec<usize>,
    inv_branch_perm: Vec<usize>,
    ends: Vec<[usize; 2]>,
    buses: Vec<[f64; 6]>,
    lines: Vec<[f64; 9]>,
    line_has_rate: Vec<u8>,
    gen: Vec<[f64; 7]>,
    gen_bus: Vec<u32>,
    angle_bounds: Vec<[f64; 2]>,
    log_tap: Vec<f64>,
    shift_rad: Vec<f64>,
    slack_ranked: usize,
    shifted: bool,
    pg_min_sum: f64,
    pg_cap_sum: f64,
}

unsafe impl Send for SharedModel {}
unsafe impl Sync for SharedModel {}

// ============================================================================
// Interior-Point Primitives (Exact Parity with native-opf 1.0.0)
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
struct GeneratorStep { r: f64, inv: f64, bound: Bound }

#[derive(Default, Copy, Clone)]
struct ThermalStep { jac: [V; 2], denom: [f64; 2], c: [f64; 2], p: [f64; 3], inv_rho: f64 }

#[derive(Clone, Copy, Default)]
struct Interior { slack: f64, z: f64, margin: f64, ds: f64, dz: f64, prox: f64, inv_denom: f64 }
impl Interior {
    #[inline(always)]
    fn linearize(&mut self, margin: f64, z: f64, push: f64, target_init: f64, target_rhs: f64, prox: f64, min_rhs_z_mul: f64) -> Bound {
        if push > 0.0 {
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
        if ds < 0.0 { step[0] = step[0].min(-frac * self.slack / ds); }
        if dz < 0.0 { step[1] = step[1].min(-frac * self.z / dz); }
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
        let prox = 1e-6 / dual.abs().clamp(1.0, 1e5);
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
}

#[inline(always)]
fn compute_branch(
    flip: bool,
    va_a: f64, th_a: f64, lp_a: f64, lq_a: f64,
    va_b: f64, th_b: f64, lp_b: f64, lq_b: f64,
    sin: f64, cos: f64,
    line: &[f64; 9],
    mu_e: [f64; 2],
    angle_row: &mut ([f64; 3], Pair),
    line_int: &mut [Interior; 2],
    push: f64,
    target_init: f64,
    target_rhs: f64,
    thermal_cap: f64,
    cross: &mut M,
) -> (BranchBusOut, ThermalStep) {
    let mut out = BranchBusOut::default();
    let mut err = 0.0f64;
    let mut angle_viol = 0.0f64;

    {
        let ([lo, hi, mu], pair) = angle_row;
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
    err = max_nan(err, normal(pow0, f64::NEG_INFINITY, limit, mu0));
    if pow0 > limit { err = max_nan(err, pow0.sqrt() - limit.sqrt()); }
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
    err = max_nan(err, normal(pow1, f64::NEG_INFINITY, limit, mu1));
    if pow1 > limit { err = max_nan(err, pow1.sqrt() - limit.sqrt()); }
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
    if limit.is_finite() {
        let mut m_vec = [0.0; 2]; let mut z_vec = [0.0; 2]; let mut s_vec = [0.0; 2];
        let powers = [pow0, pow1];
        for side in 0..2 {
            let margin = limit - powers[side];
            let ls = &mut line_int[side];
            if push > 0.0 {
                ls.slack = margin.max(push);
                ls.z = mu_e[side].max(target_init / ls.slack);
            }
            ls.margin = margin;
            m_vec[side] = margin; z_vec[side] = ls.z; s_vec[side] = ls.slack;
        }
        let dual_scale = (mu0 + mu1).max(1.0);
        let cap_inv = (thermal_cap * dual_scale).recip();
        let g00 = dot4(jac0, jac0); let g11 = dot4(jac1, jac1); let g01 = dot4(jac0, jac1);
        let e_line = thermal_prox(limit, dual_scale);
        let gprod = (g00 * g11).sqrt();
        let cos_j = if gprod > 0.0 { (g01 / gprod).clamp(-1.0, 1.0) } else { 0.0 };
        let p00 = g00 * cap_inv + e_line;
        let p11 = g11 * cap_inv + e_line;
        let p01 = THERMAL_COUPLE * (g01 * cap_inv + cos_j * e_line);
        let d0_t = s_vec[0] + p00 * z_vec[0];
        let d1_t = s_vec[1] + p11 * z_vec[1];
        let c0_t = z_vec[0] / d0_t; let c1_t = z_vec[1] / d1_t;
        let inv_rho = (1.0 - c0_t * c1_t * p01 * p01).recip();
        ts = ThermalStep { jac: [jac0, jac1], denom: [d0_t, d1_t], c: [c0_t, c1_t], p: [p00, p11, p01], inv_rho };
        let q0_t = (target_rhs - z_vec[0] * m_vec[0]) / d0_t;
        let q1_t = (target_rhs - z_vec[1] * m_vec[1]) / d1_t;
        let base0 = z_vec[0] + (q0_t - c0_t * p01 * q1_t) * inv_rho;
        let base1 = z_vec[1] + (q1_t - c1_t * p01 * q0_t) * inv_rho;
        let w00 = c0_t * inv_rho; let w11 = c1_t * inv_rho; let w01 = -(c0_t * c1_t * p01) * inv_rho;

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
    out.err = err; out.angle_viol = angle_viol;
    (out, ts)
}

// ============================================================================
// Per-Worker Reusable Scalar Numeric Workspace (Zero Allocation Per Contingency)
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

struct WorkerCtx {
    #[cfg(feature = "native-hsl")]
    pivoted: Option<Box<crate::fallback::PivotedBus>>,
    // Linear solver buffers (reused across every contingency!)
    negative: usize,
    local_shifts: usize,
    equilibrated: bool,
    max_diag_val: f64,
    orig_diag: Vec<M>,
    orig_off: Vec<M>,
    blocks: Vec<M>,
    rhs: Vec<V>,
    rhs_orig: Vec<V>,
    scale: Vec<V>,
    work: Vec<V>,
    cand: Vec<V>,
    scratch: FactorScratch,
    // SPD transformer-start scratch (zero alloc!)
    spd_val: Vec<f64>,
    spd_rhs0: Vec<f64>,
    spd_rhs1: Vec<f64>,
    spd_l_tmp: Vec<f64>,
    spd_a_tmp: Vec<f64>,
    // IPM state buffers
    bus: Vec<[f64; 6]>,
    gen: Vec<V>,
    thermal_sorted: Vec<[f64; 2]>,
    angles: Vec<([f64; 3], Pair)>,
    box_step: Vec<[Bound; 2]>,
    gen_step: Vec<[GeneratorStep; 2]>,
    thermal_step: Vec<ThermalStep>,
    stationarity: Vec<[f64; 2]>,
    tau_box: Vec<[[f64; 2]; 2]>,
    tau_gen: Vec<[[f64; 2]; 2]>,
    tau_line: Vec<[f64; 2]>,
    tau_ang: Vec<[f64; 2]>,
    gen_db: Vec<[f64; 2]>,
    dx_cur: Vec<V>,
    rhs_cor: Vec<V>,
    rhs_total: Vec<V>,
    dx_try: Vec<V>,
    tau_box_try: Vec<[[f64; 2]; 2]>,
    tau_gen_try: Vec<[[f64; 2]; 2]>,
    tau_line_try: Vec<[f64; 2]>,
    tau_ang_try: Vec<[f64; 2]>,
    gen_db_try: Vec<[f64; 2]>,
    path_boxes: Vec<[Pair; 2]>,
    path_gens: Vec<[Pair; 2]>,
    path_lines: Vec<[Interior; 2]>,
    path_push: f64,
    path_target: f64,
    // Reusable snapshots (zero alloc across solves!)
    snap_bus: Vec<[f64; 6]>,
    snap_gen: Vec<V>,
    snap_th: Vec<[f64; 2]>,
    snap_ang: Vec<[f64; 3]>,
    conv_bus: Vec<[f64; 6]>,
    conv_gen: Vec<V>,
    conv_th: Vec<[f64; 2]>,
    conv_ang: Vec<[f64; 3]>,
    rec_bus: Vec<[f64; 6]>,
    rec_gen: Vec<V>,
    rec_th: Vec<[f64; 2]>,
    rec_ang: Vec<[f64; 3]>,
    err_hist: Vec<f64>,
    lp_scratch: Vec<f64>,
    // Cached N-1 cold start vectors
    cold_vm: Vec<f64>,
    cold_va: Vec<f64>,
}

impl WorkerCtx {
    fn new(model: &SharedModel) -> Self {
        let sym = &model.sym;
        let n = sym.n;
        let m = model.ends.len();
        let g = model.gen.len();
        let m_uniq = sym.orig_u.len();
        Self {
            #[cfg(feature = "native-hsl")]
            pivoted: None,
            negative: 0,
            local_shifts: 0,
            equilibrated: false,
            max_diag_val: 0.0,
            orig_diag: vec![ZERO; n],
            orig_off: vec![ZERO; m_uniq],
            blocks: vec![ZERO; sym.total_blocks],
            rhs: vec![[0.0; 4]; n],
            rhs_orig: vec![[0.0; 4]; n],
            scale: vec![[1.0; 4]; n],
            work: vec![[0.0; 4]; n],
            cand: vec![[0.0; 4]; n],
            scratch: FactorScratch::new(sym.max_deg, sym.max_sn_w),
            spd_val: vec![0.0; sym.total_blocks],
            spd_rhs0: vec![0.0; n],
            spd_rhs1: vec![0.0; n],
            spd_l_tmp: vec![0.0; sym.max_deg + sym.max_sn_w + 4],
            spd_a_tmp: vec![0.0; sym.max_deg + sym.max_sn_w + 4],
            bus: vec![[0.0; 6]; n],
            gen: vec![[0.0; 4]; g],
            thermal_sorted: vec![[0.0; 2]; m],
            angles: vec![([0.0; 3], Pair::default()); m],
            box_step: vec![[Bound::default(); 2]; n],
            gen_step: vec![[GeneratorStep::default(); 2]; g],
            thermal_step: vec![ThermalStep::default(); m],
            stationarity: vec![[0.0; 2]; n],
            tau_box: vec![[[0.0; 2]; 2]; n],
            tau_gen: vec![[[0.0; 2]; 2]; g],
            tau_line: vec![[0.0; 2]; m],
            tau_ang: vec![[0.0; 2]; m],
            gen_db: vec![[0.0; 2]; g],
            dx_cur: vec![[0.0; 4]; n],
            rhs_cor: vec![[0.0; 4]; n],
            rhs_total: vec![[0.0; 4]; n],
            dx_try: vec![[0.0; 4]; n],
            tau_box_try: vec![[[0.0; 2]; 2]; n],
            tau_gen_try: vec![[[0.0; 2]; 2]; g],
            tau_line_try: vec![[0.0; 2]; m],
            tau_ang_try: vec![[0.0; 2]; m],
            gen_db_try: vec![[0.0; 2]; g],
            path_boxes: vec![[Pair::default(); 2]; n],
            path_gens: vec![[Pair::default(); 2]; g],
            path_lines: vec![[Interior::default(); 2]; m],
            path_push: 0.0,
            path_target: 0.0,
            snap_bus: vec![[0.0; 6]; n],
            snap_gen: vec![[0.0; 4]; g],
            snap_th: vec![[0.0; 2]; m],
            snap_ang: vec![[0.0; 3]; m],
            conv_bus: vec![[0.0; 6]; n],
            conv_gen: vec![[0.0; 4]; g],
            conv_th: vec![[0.0; 2]; m],
            conv_ang: vec![[0.0; 3]; m],
            rec_bus: vec![[0.0; 6]; n],
            rec_gen: vec![[0.0; 4]; g],
            rec_th: vec![[0.0; 2]; m],
            rec_ang: vec![[0.0; 3]; m],
            err_hist: Vec::with_capacity(256),
            lp_scratch: vec![0.0; n],
            cold_vm: vec![1.0; n],
            cold_va: vec![0.0; n],
        }
    }

    /// Zero-rebuild N-1 sparse SPD transformer start reusing N-0 SymbolicPlan!
    fn compute_transformer_start(&mut self, model: &SharedModel, outage: usize) -> bool {
        let sym = &model.sym;
        let n = sym.n;
        let m = model.lines.len();
        let mut max_w = 0.0f64;
        for e in 0..m {
            if e == outage { continue; }
            let gft = model.lines[e][2];
            let bft = model.lines[e][3];
            let w = gft * gft + bft * bft;
            if !(w >= 0.0 && w.is_finite()) { return false; }
            if w > max_w { max_w = w; }
        }
        let w_scale = if max_w > 1e10 { 1e10 / max_w } else { 1.0 };

        self.spd_val.fill(0.0);
        self.spd_rhs0.fill(0.0);
        self.spd_rhs1.fill(0.0);
        for i in 0..n { self.spd_val[sym.col_diag[i] as usize] = 1.0; }

        for e in 0..m {
            if e == outage { continue; }
            let gft = model.lines[e][2];
            let bft = model.lines[e][3];
            let w = (gft * gft + bft * bft) * w_scale;
            let [a, b] = model.ends[e];
            let w0 = w * model.log_tap[e];
            let w1 = w * model.shift_rad[e];
            self.spd_rhs0[a] += w0; self.spd_rhs0[b] -= w0;
            self.spd_rhs1[a] += w1; self.spd_rhs1[b] -= w1;
            let oe = sym.branch_orig[e] as usize;
            let u = sym.orig_u[oe] as usize;
            let v = sym.orig_v[oe] as usize;
            self.spd_val[sym.col_diag[u] as usize] += w;
            self.spd_val[sym.col_diag[v] as usize] += w;
            self.spd_val[sym.orig_edge_blk[oe] as usize] -= w;
        }

        for sn in &sym.supernodes {
            let k0 = sn.k0 as usize; let w = sn.width as usize; let r = sn.row_len as usize;
            let r_start = sn.row_start as usize; let u_start = sn.upd_start as usize;
            for j_sn in 0..w {
                let k = k0 + j_sn;
                let diag = sym.col_diag[k] as usize;
                let dk = self.spd_val[diag];
                if !(dk > 0.0 && dk.is_finite()) { return false; }
                let inv_d = dk.recip();
                self.spd_val[diag] = inv_d;
                let x0 = self.spd_rhs0[k] * inv_d;
                let x1 = self.spd_rhs1[k] * inv_d;
                self.spd_rhs0[k] = x0; self.spd_rhs1[k] = x1;
                let rem_in = w - 1 - j_sn;
                let td = rem_in + r;
                if td == 0 { continue; }
                for p in 0..rem_in {
                    let a = self.spd_val[diag + 1 + p]; let l = a * inv_d;
                    self.spd_a_tmp[p] = a; self.spd_l_tmp[p] = l;
                    self.spd_val[diag + 1 + p] = l;
                    let row = k + 1 + p;
                    self.spd_rhs0[row] -= a * x0; self.spd_rhs1[row] -= a * x1;
                }
                for p in 0..r {
                    let a = self.spd_val[diag + 1 + rem_in + p]; let l = a * inv_d;
                    self.spd_a_tmp[rem_in + p] = a; self.spd_l_tmp[rem_in + p] = l;
                    self.spd_val[diag + 1 + rem_in + p] = l;
                    let row = sym.sn_rows[r_start + p] as usize;
                    self.spd_rhs0[row] -= a * x0; self.spd_rhs1[row] -= a * x1;
                }
                for q in 0..rem_in {
                    let td_col = sym.col_diag[k + 1 + q] as usize;
                    let aq = self.spd_a_tmp[q];
                    self.spd_val[td_col] -= self.spd_l_tmp[q] * aq;
                    for p in (q + 1)..td {
                        self.spd_val[td_col + (p - q)] -= self.spd_l_tmp[p] * aq;
                    }
                }
                let mut pos = u_start;
                for p in 0..r {
                    let lp = self.spd_l_tmp[rem_in + p];
                    for q in 0..=p {
                        self.spd_val[sym.sn_upd[pos] as usize] -= lp * self.spd_a_tmp[rem_in + q];
                        pos += 1;
                    }
                }
            }
        }
        for k in (0..n).rev() {
            let diag = sym.col_diag[k] as usize;
            let rs = sym.col_row_ptr[k] as usize;
            let re = sym.col_row_ptr[k + 1] as usize;
            let mut v0 = self.spd_rhs0[k]; let mut v1 = self.spd_rhs1[k];
            for p in 0..(re - rs) {
                let row = sym.row_idx[rs + p] as usize;
                let l = self.spd_val[diag + 1 + p];
                v0 -= l * self.spd_rhs0[row]; v1 -= l * self.spd_rhs1[row];
            }
            if !v0.is_finite() || !v1.is_finite() { return false; }
            self.spd_rhs0[k] = v0; self.spd_rhs1[k] = v1;
        }
        let va_slack = self.spd_rhs1[model.slack_ranked];
        if !va_slack.is_finite() { return false; }
        for i in 0..n {
            let vmi = self.spd_rhs0[i].exp();
            let vai = self.spd_rhs1[i] - va_slack;
            if !(vmi > 0.0 && vmi.is_finite() && vai.is_finite()) { return false; }
            self.cold_vm[i] = vmi;
            self.cold_va[i] = vai;
        }
        true
    }

    fn init_from_cold(&mut self, model: &SharedModel, load: &[[f64; 2]]) {
        let n = model.sym.n;
        let g = model.gen.len();
        let m = model.lines.len();
        let pd_sum: f64 = load.iter().map(|r| r[0]).sum();
        let alpha = (1.02 * pd_sum - model.pg_min_sum) / model.pg_cap_sum;
        for i in 0..n {
            self.bus[i] = [self.cold_vm[i], self.cold_va[i], -0.3, 0.0, 0.0, 0.0];
        }
        for gi in 0..g {
            let spec = model.gen[gi];
            let p = spec[1] + (spec[2] - spec[1]) * alpha;
            let q = 0.0f64.clamp(spec[3], spec[4]);
            self.gen[gi] = [p, q, 0.0, 0.0];
        }
        self.thermal_sorted.fill([0.0; 2]);
        for e in 0..m {
            let b = model.angle_bounds[e];
            self.angles[e] = ([b[0], b[1], 0.0], Pair::default());
        }
    }

    fn init_from_anchor(
        &mut self,
        model: &SharedModel,
        anchor_bus: &[[f64; 6]],
        anchor_gen: &[V],
        anchor_th_orig: &[[f64; 2]],
        anchor_ang_orig: &[f64],
        outage: usize,
    ) {
        self.bus.copy_from_slice(anchor_bus);
        self.gen.copy_from_slice(anchor_gen);
        let m = model.lines.len();
        for e in 0..m {
            let orig_e = model.branch_perm[e];
            let b = model.angle_bounds[e];
            if e == outage {
                self.thermal_sorted[e] = [0.0, 0.0];
                self.angles[e] = ([b[0], b[1], 0.0], Pair::default());
            } else {
                self.thermal_sorted[e] = anchor_th_orig[orig_e];
                self.angles[e] = ([b[0], b[1], anchor_ang_orig[orig_e]], Pair::default());
            }
        }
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
                        let t = delta * scale[k][i] * scale[k][i];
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

    fn factor_and_solve<const INERTIA_MODE: u8, const SCALED: bool>(&mut self, sym: &SymbolicPlan) -> Option<()> {
        #[cfg(target_arch = "x86_64")]
        match detect_simd_tier() {
            SIMD_AVX512 => return unsafe { self.factor_and_solve_avx512::<INERTIA_MODE, SCALED>(sym) },
            SIMD_AVX2 => return unsafe { self.factor_and_solve_avx2::<INERTIA_MODE, SCALED>(sym) },
            _ => {}
        }
        self.factor_and_solve_impl::<INERTIA_MODE, SCALED, SIMD_SCALAR>(sym)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
    unsafe fn factor_and_solve_avx512<const INERTIA_MODE: u8, const SCALED: bool>(&mut self, sym: &SymbolicPlan) -> Option<()> {
        self.factor_and_solve_impl::<INERTIA_MODE, SCALED, SIMD_AVX512>(sym)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn factor_and_solve_avx2<const INERTIA_MODE: u8, const SCALED: bool>(&mut self, sym: &SymbolicPlan) -> Option<()> {
        self.factor_and_solve_impl::<INERTIA_MODE, SCALED, SIMD_AVX2>(sym)
    }

    #[inline(always)]
    fn factor_and_solve_impl<const INERTIA_MODE: u8, const SCALED: bool, const TIER: u8>(&mut self, sym: &SymbolicPlan) -> Option<()> {
        let mut neg = 0usize;
        let mut shifts = 0usize;
        for sn in &sym.supernodes {
            let k0 = sn.k0 as usize; let w = sn.width as usize; let r = sn.row_len as usize;
            let r_start = sn.row_start as usize; let u_start = sn.upd_start as usize;
            if w == 1 {
                let k = k0;
                let diag = sym.col_diag[k] as usize;
                let inv = Self::factor_pivot::<INERTIA_MODE>(
                    k, self.blocks[diag], &self.scale, &mut self.orig_diag[k], &mut neg, &mut shifts,
                )?;
                self.blocks[diag] = inv;
                let xk = mul_mv(&inv, self.rhs[k]);
                self.rhs[k] = xk;
                if r == 0 { continue; }
                for p in 0..r {
                    let a = self.blocks[diag + 1 + p];
                    let row = sym.sn_rows[r_start + p] as usize;
                    sub_mv(&mut self.rhs[row], &a, xk);
                    let l = {
                        #[cfg(target_arch = "x86_64")]
                        {
                            if TIER >= SIMD_AVX2 { unsafe { mul_left_inv_avx2(&inv, &a) } }
                            else { product(a, inv) }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        { product(a, inv) }
                    };
                    self.scratch.l_buf[p] = l;
                    self.scratch.at_dup[p] = AtDup::from_a(&a);
                    self.blocks[diag + 1 + p] = l;
                }
                if r < 14 {
                    let mut pos = u_start;
                    for p in 0..r {
                        #[cfg(target_arch = "x86_64")]
                        let pl = if TIER == SIMD_AVX512 { Some(PackedL::from_l(&self.scratch.l_buf[p])) } else { None };
                        for q in 0..=p {
                            let dst_i = sym.sn_upd[pos] as usize; pos += 1;
                            #[cfg(target_arch = "x86_64")]
                            {
                                if let Some(ref lp) = pl {
                                    unsafe { sub_packed_avx512(&mut self.blocks[dst_i], lp, &self.scratch.at_dup[q]); }
                                } else if TIER == SIMD_AVX2 {
                                    unsafe { sub_mm_4x4_atdup_avx2(&mut self.blocks[dst_i], &self.scratch.l_buf[p], &self.scratch.at_dup[q]); }
                                } else {
                                    sub_mm_4x4_atdup_scalar(&mut self.blocks[dst_i], &self.scratch.l_buf[p], &self.scratch.at_dup[q]);
                                }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            sub_mm_4x4_atdup_scalar(&mut self.blocks[dst_i], &self.scratch.l_buf[p], &self.scratch.at_dup[q]);
                        }
                    }
                } else {
                    let m_rows = 4 * r;
                    let ld = (m_rows + 7) & !7;
                    for p in 0..r {
                        let lp = &self.scratch.l_buf[p]; let atp = &self.scratch.at_dup[p]; let base = 4 * p;
                        for c in 0..4 {
                            let col_off = c * ld + base;
                            for rr in 0..4 {
                                self.scratch.l_cm[col_off + rr] = lp[rr][c];
                                self.scratch.a_cm[col_off + rr] = atp.rows[c][rr];
                            }
                        }
                    }
                    syrk_lower_rm(m_rows, 4, ld, &self.scratch.l_cm, &self.scratch.a_cm, &mut self.scratch.u_rm, ld);
                    self.scatter_u_rm::<TIER>(r, u_start, ld, &sym.sn_upd);
                }
                continue;
            }

            let use_syrk = r >= 6;
            let m_rows = 4 * r;
            let ld = (m_rows + 7) & !7;
            let kw = 4 * w;

            for j_sn in 0..w {
                let k = k0 + j_sn;
                let diag = sym.col_diag[k] as usize;
                let inv = Self::factor_pivot::<INERTIA_MODE>(
                    k, self.blocks[diag], &self.scale, &mut self.orig_diag[k], &mut neg, &mut shifts,
                )?;
                self.blocks[diag] = inv;
                let xk = mul_mv(&inv, self.rhs[k]);
                self.rhs[k] = xk;
                let rem_in = w - 1 - j_sn;
                let total_d = rem_in + r;
                if total_d == 0 { continue; }
                for p in 0..rem_in {
                    let a = self.blocks[diag + 1 + p];
                    sub_mv(&mut self.rhs[k + 1 + p], &a, xk);
                    let l = {
                        #[cfg(target_arch = "x86_64")]
                        {
                            if TIER >= SIMD_AVX2 { unsafe { mul_left_inv_avx2(&inv, &a) } }
                            else { product(a, inv) }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        { product(a, inv) }
                    };
                    self.scratch.l_buf[p] = l;
                    self.scratch.at_dup[p] = AtDup::from_a(&a);
                    self.blocks[diag + 1 + p] = l;
                }
                for p in 0..r {
                    let a = self.blocks[diag + 1 + rem_in + p];
                    let row = sym.sn_rows[r_start + p] as usize;
                    sub_mv(&mut self.rhs[row], &a, xk);
                    let l = {
                        #[cfg(target_arch = "x86_64")]
                        {
                            if TIER >= SIMD_AVX2 { unsafe { mul_left_inv_avx2(&inv, &a) } }
                            else { product(a, inv) }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        { product(a, inv) }
                    };
                    self.scratch.l_buf[rem_in + p] = l;
                    self.blocks[diag + 1 + rem_in + p] = l;
                    if use_syrk {
                        let base_r = 4 * p;
                        for c in 0..4 {
                            let col_off = (4 * j_sn + c) * ld + base_r;
                            for rr in 0..4 {
                                self.scratch.l_cm[col_off + rr] = l[rr][c];
                                self.scratch.a_cm[col_off + rr] = a[rr][c];
                            }
                        }
                    } else {
                        self.scratch.at_dup[rem_in + p] = AtDup::from_a(&a);
                    }
                }
                if rem_in > 0 {
                    if TIER == SIMD_AVX512 {
                        for p in 0..total_d {
                            self.scratch.l_pack[p] = PackedL::from_l(&self.scratch.l_buf[p]);
                        }
                    }
                    for q in 0..rem_in {
                        let t_diag = sym.col_diag[k + 1 + q] as usize;
                        let at_q = self.scratch.at_dup[q];
                        #[cfg(target_arch = "x86_64")]
                        {
                            if TIER == SIMD_AVX512 {
                                unsafe {
                                    sub_packed_avx512(&mut self.blocks[t_diag], &self.scratch.l_pack[q], &at_q);
                                    let mut dst_blk = t_diag + 1;
                                    for p in (q + 1)..total_d {
                                        sub_packed_avx512(&mut self.blocks[dst_blk], &self.scratch.l_pack[p], &at_q);
                                        dst_blk += 1;
                                    }
                                }
                            } else if TIER == SIMD_AVX2 {
                                unsafe {
                                    sub_mm_4x4_atdup_avx2(&mut self.blocks[t_diag], &self.scratch.l_buf[q], &at_q);
                                    let mut dst_blk = t_diag + 1;
                                    for p in (q + 1)..total_d {
                                        sub_mm_4x4_atdup_avx2(&mut self.blocks[dst_blk], &self.scratch.l_buf[p], &at_q);
                                        dst_blk += 1;
                                    }
                                }
                            } else {
                                sub_mm_4x4_atdup_scalar(&mut self.blocks[t_diag], &self.scratch.l_buf[q], &at_q);
                                let mut dst_blk = t_diag + 1;
                                for p in (q + 1)..total_d {
                                    sub_mm_4x4_atdup_scalar(&mut self.blocks[dst_blk], &self.scratch.l_buf[p], &at_q);
                                    dst_blk += 1;
                                }
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            sub_mm_4x4_atdup_scalar(&mut self.blocks[t_diag], &self.scratch.l_buf[q], &at_q);
                            let mut dst_blk = t_diag + 1;
                            for p in (q + 1)..total_d {
                                sub_mm_4x4_atdup_scalar(&mut self.blocks[dst_blk], &self.scratch.l_buf[p], &at_q);
                                dst_blk += 1;
                            }
                        }
                    }
                }
                if !use_syrk && r > 0 {
                    let mut pos = u_start;
                    for p in 0..r {
                        #[cfg(target_arch = "x86_64")]
                        let pl = if TIER == SIMD_AVX512 { Some(PackedL::from_l(&self.scratch.l_buf[rem_in + p])) } else { None };
                        for q in 0..=p {
                            let dst_i = sym.sn_upd[pos] as usize; pos += 1;
                            #[cfg(target_arch = "x86_64")]
                            {
                                if let Some(ref lp) = pl {
                                    unsafe { sub_packed_avx512(&mut self.blocks[dst_i], lp, &self.scratch.at_dup[rem_in + q]); }
                                } else if TIER == SIMD_AVX2 {
                                    unsafe { sub_mm_4x4_atdup_avx2(&mut self.blocks[dst_i], &self.scratch.l_buf[rem_in + p], &self.scratch.at_dup[rem_in + q]); }
                                } else {
                                    sub_mm_4x4_atdup_scalar(&mut self.blocks[dst_i], &self.scratch.l_buf[rem_in + p], &self.scratch.at_dup[rem_in + q]);
                                }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            sub_mm_4x4_atdup_scalar(&mut self.blocks[dst_i], &self.scratch.l_buf[rem_in + p], &self.scratch.at_dup[rem_in + q]);
                        }
                    }
                }
            }

            if r > 0 && use_syrk {
                syrk_lower_rm(m_rows, kw, ld, &self.scratch.l_cm, &self.scratch.a_cm, &mut self.scratch.u_rm, ld);
                self.scatter_u_rm::<TIER>(r, u_start, ld, &sym.sn_upd);
            }
        }
        self.negative = neg;
        self.local_shifts = shifts;

        if INERTIA_MODE != 2 {
            let n = sym.n;
            for k in (0..n).rev() {
                let diag = sym.col_diag[k] as usize;
                let rs = sym.col_row_ptr[k] as usize;
                let re = sym.col_row_ptr[k + 1] as usize;
                let mut v = self.rhs[k];
                for p in 0..(re - rs) {
                    let row = sym.row_idx[rs + p] as usize;
                    #[cfg(target_arch = "x86_64")]
                    {
                        if TIER >= SIMD_AVX2 {
                            unsafe { sub_mtv_avx2(&mut v, &self.blocks[diag + 1 + p], self.rhs[row]); }
                        } else {
                            sub_mtv_scalar(&mut v, &self.blocks[diag + 1 + p], self.rhs[row]);
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    sub_mtv_scalar(&mut v, &self.blocks[diag + 1 + p], self.rhs[row]);
                }
                self.rhs[k] = v;
            }
            if SCALED {
                for k in 0..n {
                    for j in 0..4 { self.rhs[k][j] *= self.scale[k][j]; }
                }
            }
        }
        Some(())
    }

    #[inline(always)]
    fn scatter_u_rm<const TIER: u8>(&mut self, r: usize, u_start: usize, u_ld: usize, sn_upd: &[u32]) {
        let mut pos = u_start;
        for p in 0..r {
            let r0 = (4 * p) * u_ld; let r1 = r0 + u_ld; let r2 = r1 + u_ld; let r3 = r2 + u_ld;
            for q in 0..=p {
                let jb = 4 * q;
                let dst = &mut self.blocks[sn_upd[pos] as usize]; pos += 1;
                #[cfg(target_arch = "x86_64")]
                if TIER >= SIMD_AVX2 {
                    unsafe {
                        let dp = dst.as_mut_ptr() as *mut f64;
                        let up = self.scratch.u_rm.as_ptr();
                        _mm256_storeu_pd(dp,         _mm256_sub_pd(_mm256_loadu_pd(dp),         _mm256_loadu_pd(up.add(r0 + jb))));
                        _mm256_storeu_pd(dp.add(4),  _mm256_sub_pd(_mm256_loadu_pd(dp.add(4)),  _mm256_loadu_pd(up.add(r1 + jb))));
                        _mm256_storeu_pd(dp.add(8),  _mm256_sub_pd(_mm256_loadu_pd(dp.add(8)),  _mm256_loadu_pd(up.add(r2 + jb))));
                        _mm256_storeu_pd(dp.add(12), _mm256_sub_pd(_mm256_loadu_pd(dp.add(12)), _mm256_loadu_pd(up.add(r3 + jb))));
                    }
                    continue;
                }
                for c in 0..4 {
                    dst[0][c] -= self.scratch.u_rm[r0 + jb + c]; dst[1][c] -= self.scratch.u_rm[r1 + jb + c];
                    dst[2][c] -= self.scratch.u_rm[r2 + jb + c]; dst[3][c] -= self.scratch.u_rm[r3 + jb + c];
                }
            }
        }
    }

    fn solve_with_factors(&mut self, sym: &SymbolicPlan, y: &mut [V]) {
        #[cfg(feature = "native-hsl")]
        if let Some(factor) = &mut self.pivoted {
            if factor.solve(y).is_none() {
                y.fill([f64::NAN; 4]);
            }
            return;
        }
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

    fn residual(&self, sym: &SymbolicPlan, x: &[V], b: &[V], out: &mut [V]) -> (f64, f64) {
        let n = sym.n;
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

    fn refine_solution(&mut self, sym: &SymbolicPlan, x: &mut [V], b_full: &[V], err: f64) -> f64 {
        let n = sym.n;
        let mut work = std::mem::take(&mut self.work);
        let (mut best_r, bmax) = self.residual(sym, x, b_full, &mut work);
        let thresh = (if err < 1e-4 { 1e-9 } else { 1e-7 }) * (1.0 + bmax);
        for _ in 0..2 {
            if best_r <= thresh || !best_r.is_finite() { break; }
            self.solve_with_factors(sym, &mut work);
            for i in 0..n {
                for j in 0..4 { self.cand[i][j] = x[i][j] + work[i][j]; }
            }
            let (new_r, _) = self.residual(sym, &self.cand, b_full, &mut work);
            if new_r < best_r {
                x.copy_from_slice(&self.cand);
                best_r = new_r;
            } else { break; }
        }
        self.work = work;
        best_r
    }

    fn factor_and_solve_affine<const INERTIA_MODE: u8>(&mut self, sym: &SymbolicPlan, check_res: bool) -> Option<()> {
        let n = sym.n;
        let m_uniq = sym.orig_u.len();
        let mut md = 0.0_f64;
        for d in &self.orig_diag {
            md = md.max(d[0][0].abs()).max(d[1][1].abs()).max(d[2][2].abs()).max(d[3][3].abs());
        }
        self.max_diag_val = md;
        if INERTIA_MODE != 2 {
            self.rhs_orig.copy_from_slice(&self.rhs);
        }
        #[cfg(feature = "native-hsl")]
        if let Some(factor) = &mut self.pivoted {
            self.equilibrated = true;
            self.local_shifts = 0;
            self.negative = factor.factor(sym, &self.orig_diag, &self.orig_off)?;
            // The recovery loop increases its own damping and reassembles
            // on an inertia mismatch. Only solve an accepted Newton system.
            if INERTIA_MODE != 2 && self.negative == 2 * n {
                factor.solve(&mut self.rhs)?;
            }
            return Some(());
        }
        self.blocks.fill(ZERO);
        if md <= 1e7 && !check_res {
            self.equilibrated = false;
            self.scale.fill([1.0; 4]);
            for k in 0..n { self.blocks[sym.col_diag[k] as usize] = self.orig_diag[k]; }
            for idx in 0..m_uniq { self.blocks[sym.orig_edge_blk[idx] as usize] = self.orig_off[idx]; }
            self.factor_and_solve::<INERTIA_MODE, false>(sym)?;
            return Some(());
        }
        self.equilibrated = true;
        for k in 0..n {
            let d = &self.orig_diag[k];
            let mut w = [0.0f64; 4];
            for r in 0..4 { w[r] = d[r][0].abs().max(d[r][1].abs()).max(d[r][2].abs()).max(d[r][3].abs()); }
            self.work[k] = w;
        }
        for idx in 0..m_uniq {
            let u = sym.orig_u[idx] as usize; let v = sym.orig_v[idx] as usize;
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
        self.factor_and_solve::<INERTIA_MODE, true>(sym)?;
        Some(())
    }

    fn assemble_affine(
        &mut self,
        model: &SharedModel,
        load: &[[f64; 2]],
        reg: f64,
        thermal_cap: f64,
        target_rhs: f64,
        outage: usize,
    ) -> (f64, f64, f64) {
        let sym = &model.sym;
        let n = sym.n;
        let m = model.ends.len();
        let target_init = self.path_target;
        let push = self.path_push;

        self.orig_off.fill(ZERO);
        let mut err = 0.0_f64;
        let mut angle_viol = 0.0_f64;
        let mut eq_stat_res = 0.0_f64;

        for i in 0..n {
            let [v, theta, lp, lq, mv, mt] = self.bus[i];
            let [gs, bs, vmin, vmax, amin, amax] = model.buses[i];
            let bv = self.path_boxes[i][0].linearize(v, vmin, vmax, mv, push, target_init, target_rhs);
            let ba = self.path_boxes[i][1].linearize(theta, amin, amax, mt, push, target_init, target_rhs);
            self.box_step[i] = [bv, ba];
            let dv = 2.0 * (bs * lq - gs * lp);
            let mut diag = ZERO;
            diag[0][0] = reg + bv.slope + dv; diag[1][1] = reg + ba.slope;
            diag[2][2] = -1e-11; diag[3][3] = -1e-11;
            diag[0][2] = -2.0 * gs * v; diag[2][0] = diag[0][2];
            diag[0][3] = 2.0 * bs * v;  diag[3][0] = diag[0][3];
            self.orig_diag[i] = diag;
            self.rhs[i] = [-dv * v - bv.base, -ba.base, load[i][0] + gs * v * v, load[i][1] - bs * v * v];
            self.stationarity[i] = [dv * v + mv, mt];
            err = max_nan(err, max_nan(normal(v, vmin, vmax, mv), normal(theta, amin, amax, mt)));
        }

        let mut e = 0usize;
        while e < m {
            let chunk = (m - e).min(8);
            let mut dx = [0.0f64; 8];
            for j in 0..chunk { let [a, b] = model.ends[e + j]; dx[j] = self.bus[a][1] - self.bus[b][1]; }
            let (sv, cv) = sincos_batch8(dx);
            for j in 0..chunk {
                let idx = e + j;
                if idx == outage { continue; }
                let [a, b] = model.ends[idx];
                let ba = self.bus[a]; let bb = self.bus[b];
                let oe = sym.branch_orig[idx] as usize;
                let (bo, ts) = compute_branch(
                    sym.branch_flip[idx] != 0,
                    ba[0], ba[1], ba[2], ba[3], bb[0], bb[1], bb[2], bb[3],
                    sv[j], cv[j], &model.lines[idx], self.thermal_sorted[idx],
                    &mut self.angles[idx], &mut self.path_lines[idx],
                    push, target_init, target_rhs, thermal_cap, &mut self.orig_off[oe],
                );
                self.thermal_step[idx] = ts;
                err = max_nan(err, bo.err);
                angle_viol = max_nan(angle_viol, bo.angle_viol);
                self.stationarity[a][0] += bo.stat_a[0]; self.stationarity[a][1] += bo.stat_a[1];
                self.stationarity[b][0] += bo.stat_b[0]; self.stationarity[b][1] += bo.stat_b[1];
                for u in 0..4 { self.rhs[a][u] += bo.rhs_a[u]; self.rhs[b][u] += bo.rhs_b[u]; }
                let da = &mut self.orig_diag[a];
                da[0][0] += bo.diag_a[0]; da[0][1] += bo.diag_a[1]; da[1][0] += bo.diag_a[1]; da[1][1] += bo.diag_a[2];
                da[0][2] += bo.diag_a[3]; da[2][0] += bo.diag_a[3]; da[1][2] += bo.diag_a[4]; da[2][1] += bo.diag_a[4];
                da[0][3] += bo.diag_a[5]; da[3][0] += bo.diag_a[5]; da[1][3] += bo.diag_a[6]; da[3][1] += bo.diag_a[6];
                let db = &mut self.orig_diag[b];
                db[0][0] += bo.diag_b[0]; db[0][1] += bo.diag_b[1]; db[1][0] += bo.diag_b[1]; db[1][1] += bo.diag_b[2];
                db[0][2] += bo.diag_b[3]; db[2][0] += bo.diag_b[3]; db[1][2] += bo.diag_b[4]; db[2][1] += bo.diag_b[4];
                db[0][3] += bo.diag_b[5]; db[3][0] += bo.diag_b[5]; db[1][3] += bo.diag_b[6]; db[3][1] += bo.diag_b[6];
            }
            e += chunk;
        }

        for i in 0..n {
            let st_max = max_nan(self.stationarity[i][0].abs(), self.stationarity[i][1].abs());
            err = max_nan(err, st_max);
            eq_stat_res = max_nan(eq_stat_res, st_max);
            self.rhs[i][2] = -self.rhs[i][2];
            self.rhs[i][3] = -self.rhs[i][3];
        }
        for g in 0..model.gen.len() {
            let spec = model.gen[g];
            let i = spec[0] as usize;
            let x = self.gen[g];
            for u in 0..2 {
                let lo = spec[1 + 2 * u]; let hi = spec[2 + 2 * u];
                let bound = self.path_gens[g][u].linearize(x[u], lo, hi, x[u + 2], push, target_init, target_rhs);
                let (c2, c1) = if u == 0 { (2.0 * spec[5], spec[6]) } else { (0.0, 0.0) };
                let grad = c2 * x[u] + c1 + self.bus[i][2 + u];
                let gstat = (grad + x[u + 2]).abs();
                err = max_nan(err, max_nan(normal(x[u], lo, hi, x[u + 2]), gstat));
                eq_stat_res = max_nan(eq_stat_res, gstat);
                let inv = (c2 + reg + bound.slope).recip();
                let r = -(grad + bound.base) * inv;
                self.gen_step[g][u] = GeneratorStep { r, inv, bound };
                self.rhs[i][u + 2] += x[u];
                self.orig_diag[i][u + 2][u + 2] -= inv;
            }
        }
        for row in &mut self.rhs {
            let pb_max = max_nan(row[2].abs(), row[3].abs());
            err = max_nan(err, pb_max);
            eq_stat_res = max_nan(eq_stat_res, pb_max);
            row[2] = -row[2]; row[3] = -row[3];
        }
        for g in 0..model.gen.len() {
            let i = model.gen[g][0] as usize;
            for u in 0..2 { self.rhs[i][u + 2] -= self.gen_step[g][u].r; }
        }
        (err, angle_viol, eq_stat_res)
    }

    fn eval_directions_const_tau(&mut self, model: &SharedModel, dx: &[V], tau_base: f64, frac: f64, outage: usize) -> [f64; 2] {
        let mut step = [1.0, 1.0];
        for (i, pairs) in self.path_boxes.iter_mut().enumerate() {
            for j in 0..2 {
                if pairs[j].hi.slack > 0.0 {
                    let d = dx[i][j];
                    pairs[j].lo.direction(-d, tau_base, frac, &mut step);
                    pairs[j].hi.direction(d, tau_base, frac, &mut step);
                }
            }
        }
        for (g, pairs) in self.path_gens.iter_mut().enumerate() {
            let i = model.gen_bus[g] as usize;
            for j in 0..2 {
                if pairs[j].hi.slack > 0.0 {
                    let s = self.gen_step[g][j];
                    let d = s.r - s.inv * dx[i][j + 2];
                    pairs[j].lo.direction(-d, tau_base, frac, &mut step);
                    pairs[j].hi.direction(d, tau_base, frac, &mut step);
                }
            }
        }
        for (e, pair) in self.path_lines.iter_mut().enumerate() {
            if e == outage || model.line_has_rate[e] == 0 { continue; }
            let [a, b] = model.ends[e];
            let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
            let ts = self.thermal_step[e];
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
                if pair[j].ds < 0.0 { step[0] = step[0].min(-frac * pair[j].slack / pair[j].ds); }
                if pair[j].dz < 0.0 { step[1] = step[1].min(-frac * pair[j].z / pair[j].dz); }
            }
        }
        for (e, (row, pair)) in self.angles.iter_mut().enumerate() {
            if e == outage { continue; }
            if pair.hi.slack > 0.0 {
                let [a, b] = model.ends[e];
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
        model: &SharedModel,
        dx: &[V],
        tau_box: &[[[f64; 2]; 2]],
        tau_gen: &[[[f64; 2]; 2]],
        tau_line: &[[f64; 2]],
        tau_ang: &[[f64; 2]],
        gen_db: &[[f64; 2]],
        frac: f64,
        outage: usize,
    ) -> [f64; 2] {
        let mut step = [1.0, 1.0];
        for (i, pairs) in self.path_boxes.iter_mut().enumerate() {
            for j in 0..2 {
                if pairs[j].hi.slack > 0.0 {
                    let d = dx[i][j];
                    pairs[j].lo.direction(-d, tau_box[i][j][0], frac, &mut step);
                    pairs[j].hi.direction(d, tau_box[i][j][1], frac, &mut step);
                }
            }
        }
        for (g, pairs) in self.path_gens.iter_mut().enumerate() {
            let i = model.gen_bus[g] as usize;
            for j in 0..2 {
                if pairs[j].hi.slack > 0.0 {
                    let s = self.gen_step[g][j];
                    let d = (s.r - s.inv * gen_db[g][j]) - s.inv * dx[i][j + 2];
                    pairs[j].lo.direction(-d, tau_gen[g][j][0], frac, &mut step);
                    pairs[j].hi.direction(d, tau_gen[g][j][1], frac, &mut step);
                }
            }
        }
        for (e, pair) in self.path_lines.iter_mut().enumerate() {
            if e == outage || model.line_has_rate[e] == 0 { continue; }
            let [a, b] = model.ends[e];
            let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
            let ts = self.thermal_step[e];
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
                if pair[j].ds < 0.0 { step[0] = step[0].min(-frac * pair[j].slack / pair[j].ds); }
                if pair[j].dz < 0.0 { step[1] = step[1].min(-frac * pair[j].z / pair[j].dz); }
            }
        }
        for (e, (_row, pair)) in self.angles.iter_mut().enumerate() {
            if e == outage { continue; }
            if pair.hi.slack > 0.0 {
                let [a, b] = model.ends[e];
                let d = dx[a][1] - dx[b][1];
                pair.lo.direction(-d, tau_ang[e][0], frac, &mut step);
                pair.hi.direction(d, tau_ang[e][1], frac, &mut step);
            }
        }
        step
    }

    fn mehrotra_mcc_step<const RECOVERY: bool>(
        &mut self,
        model: &SharedModel,
        err: f64,
        res: f64,
        tol: f64,
        check_res: bool,
        last_alpha: f64,
        outage: usize,
    ) -> Option<(f64, f64, bool)> {
        let sym = &model.sym;
        let n = sym.n;
        let ng = model.gen.len();
        let m = model.ends.len();
        self.dx_cur.copy_from_slice(&self.rhs);

        let mut recompute_adv = false;
        let mut step: [f64; 2];

        if RECOVERY {
            let tau_base = self.path_target.max(1e-13);
            let mut dx_max = 0.0f64;
            for i in 0..n {
                for j in 0..4 {
                    if !self.dx_cur[i][j].is_finite() { return None; }
                }
                dx_max = dx_max.max(self.dx_cur[i][0].abs()).max(self.dx_cur[i][1].abs());
            }
            let need_refine = check_res
                || (self.equilibrated
                    && (err < 1e-2 || dx_max > 2.5 || last_alpha < 0.10 || self.max_diag_val > 1e11));
            if need_refine {
                let mut dx_tmp = std::mem::take(&mut self.dx_cur);
                let rhs_tot = std::mem::take(&mut self.rhs_orig);
                let lin_res = self.refine_solution(sym, &mut dx_tmp, &rhs_tot, err);
                self.dx_cur = dx_tmp;
                self.rhs_orig = rhs_tot;
                if !lin_res.is_finite() || (lin_res > 0.05 * err.max(tol)) {
                    return Some((0.0, 0.0, true));
                }
            }
            let dx_cur = std::mem::take(&mut self.dx_cur);
            step = self.eval_directions_const_tau(model, &dx_cur, tau_base, 0.995, outage);
            self.dx_cur = dx_cur;
        } else {
            let mut aff_step = [1.0f64, 1.0];
            let mut p00 = 0.0f64; let mut p10 = 0.0f64;
            let mut p01 = 0.0f64; let mut p11 = 0.0f64;
            let mut count = 0usize;
            {
                let dx = &self.dx_cur;
                for (i, pairs) in self.path_boxes.iter_mut().enumerate() {
                    for j in 0..2 {
                        if pairs[j].hi.slack > 0.0 {
                            let d = dx[i][j];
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
                for (g, pairs) in self.path_gens.iter_mut().enumerate() {
                    let i = model.gen_bus[g] as usize;
                    for j in 0..2 {
                        if pairs[j].hi.slack > 0.0 {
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
                for (e, pair) in self.path_lines.iter_mut().enumerate() {
                    if e == outage || model.line_has_rate[e] == 0 { continue; }
                    let [a, b] = model.ends[e];
                    let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
                    let ts = self.thermal_step[e];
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
                    if ds0 < 0.0 { aff_step[0] = aff_step[0].min(-pair[0].slack / ds0); }
                    if dz0 < 0.0 { aff_step[1] = aff_step[1].min(-pair[0].z / dz0); }
                    if ds1 < 0.0 { aff_step[0] = aff_step[0].min(-pair[1].slack / ds1); }
                    if dz1 < 0.0 { aff_step[1] = aff_step[1].min(-pair[1].z / dz1); }
                    p00 += pair[0].slack * pair[0].z + pair[1].slack * pair[1].z;
                    p10 += pair[0].z * ds0 + pair[1].z * ds1;
                    p01 += pair[0].slack * dz0 + pair[1].slack * dz1;
                    p11 += ds0 * dz0 + ds1 * dz1;
                    count += 2;
                }
                for (e, (row, pair)) in self.angles.iter_mut().enumerate() {
                    if e == outage { continue; }
                    if pair.hi.slack > 0.0 {
                        let [a, b] = model.ends[e];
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

            let (ap_aff, ad_aff) = (aff_step[0], aff_step[1]);
            let prod_aff = (p00 + ap_aff * p10 + ad_aff * p01 + ap_aff * ad_aff * p11).max(0.0);
            let mu = (p00 / (count.max(1) as f64)).max(1e-13);
            let mu_aff = (prod_aff / (count.max(1) as f64)).max(0.0);
            let ratio = (mu_aff / mu).clamp(0.0, 1.0);
            let mut sigma = ratio * ratio * ratio;
            let nonconvex_step = self.local_shifts * 200 > n && err > 5e-2;
            let barrier_floor = err > 5e-2 && mu < 1e-4 * err.min(10.0);
            let sigma_min = if barrier_floor { 0.25 } else if nonconvex_step { 0.15 } else if err > 5e-2 && mu < 1e-2 { 0.05 } else { 1e-4 };
            let sigma_max = if barrier_floor || nonconvex_step { 0.85 } else { 0.70 };
            sigma = sigma.clamp(sigma_min, sigma_max);
            let tau_base = (sigma * mu).max(1e-13);
            let aff_prod = ap_aff * ad_aff;
            let w_me = if barrier_floor || nonconvex_step { (aff_prod * 1.5).min(0.8) } else { (aff_prod * 2.5).min(1.0) };
            let tau_cap = 8.0 * tau_base.max(mu);

            self.rhs_cor.fill([0.0; 4]);
            self.gen_db.fill([0.0; 2]);
            for i in 0..n {
                for j in 0..2 {
                    let pair = &self.path_boxes[i][j];
                    if pair.hi.slack > 0.0 {
                        let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(0.0, tau_cap);
                        let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(0.0, tau_cap);
                        self.tau_box[i][j] = [t_lo, t_hi];
                        self.rhs_cor[i][j] -= t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                    }
                }
            }
            for g in 0..ng {
                let i = model.gen_bus[g] as usize;
                for j in 0..2 {
                    let pair = &self.path_gens[g][j];
                    if pair.hi.slack > 0.0 {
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
                if e == outage || model.line_has_rate[e] == 0 { continue; }
                let pair = &self.path_lines[e];
                let t0 = (tau_base - w_me * pair[0].ds * pair[0].dz).clamp(0.0, tau_cap);
                let t1 = (tau_base - w_me * pair[1].ds * pair[1].dz).clamp(0.0, tau_cap);
                self.tau_line[e] = [t0, t1];
                let ts = self.thermal_step[e];
                let dq0 = t0 / ts.denom[0]; let dq1 = t1 / ts.denom[1];
                let db0 = (dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho;
                let db1 = (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho;
                let [a, b] = model.ends[e];
                self.rhs_cor[a][0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                self.rhs_cor[a][1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                self.rhs_cor[b][0] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                self.rhs_cor[b][1] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
            }
            for e in 0..m {
                if e == outage { continue; }
                let (row, pair) = &self.angles[e];
                if pair.hi.slack > 0.0 {
                    let eps = Pair::angle_eps(row[0], row[1]);
                    let f_lo = eps * pair.lo.z; let f_hi = eps * pair.hi.z;
                    let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(f_lo, tau_cap.max(f_lo));
                    let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(f_hi, tau_cap.max(f_hi));
                    self.tau_ang[e] = [t_lo, t_hi];
                    let db = t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                    let [a, b] = model.ends[e];
                    self.rhs_cor[a][1] -= db; self.rhs_cor[b][1] += db;
                }
            }
            for i in 0..n {
                for j in 0..4 { self.rhs_total[i][j] = self.rhs_orig[i][j] + self.rhs_cor[i][j]; }
            }

            let mut rc_tmp = std::mem::take(&mut self.rhs_cor);
            self.solve_with_factors(sym, &mut rc_tmp);
            self.rhs_cor = rc_tmp;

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
                || (self.equilibrated
                    && (err < 1e-2 || dx_max > 2.5 || last_alpha < 0.10 || self.max_diag_val > 1e12));
            if need_refine {
                let mut dx_tmp = std::mem::take(&mut self.dx_cur);
                let rhs_tot = std::mem::take(&mut self.rhs_total);
                let lin_res = self.refine_solution(sym, &mut dx_tmp, &rhs_tot, err);
                self.dx_cur = dx_tmp;
                self.rhs_total = rhs_tot;
                if !lin_res.is_finite() || (lin_res > 0.05 * err.max(tol)) {
                    return Some((0.0, 0.0, true));
                }
            }

            let dx_cur = std::mem::take(&mut self.dx_cur);
            let tau_box = std::mem::take(&mut self.tau_box);
            let tau_gen = std::mem::take(&mut self.tau_gen);
            let tau_line = std::mem::take(&mut self.tau_line);
            let tau_ang = std::mem::take(&mut self.tau_ang);
            let gen_db = std::mem::take(&mut self.gen_db);
            step = self.eval_directions(model, &dx_cur, &tau_box, &tau_gen, &tau_line, &tau_ang, &gen_db, 0.995, outage);
            self.dx_cur = dx_cur; self.tau_box = tau_box; self.tau_gen = tau_gen;
            self.tau_line = tau_line; self.tau_ang = tau_ang; self.gen_db = gen_db;

            let alpha_min = step[0].min(step[1]);
            if alpha_min > 0.02 && alpha_min < 0.80 {
                let delta_a = (0.10_f64).max(0.25 * (1.0 - alpha_min));
                let ap_try = (step[0] + delta_a).min(1.0);
                let ad_try = (step[1] + delta_a).min(1.0);
                let lo_box = 0.1 * tau_base;
                let dtau_lim = 5.0 * tau_base.max(1e-12);

                self.rhs_cor.fill([0.0; 4]);
                let mut nz = false;
                for i in 0..n {
                    for j in 0..2 {
                        let pair = &self.path_boxes[i][j];
                        if pair.hi.slack > 0.0 {
                            let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                            let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                            let base = self.tau_box[i][j];
                            self.tau_box_try[i][j] = [base[0] + dt_lo, base[1] + dt_hi];
                            if dt_lo != 0.0 || dt_hi != 0.0 {
                                nz = true;
                                self.rhs_cor[i][j] -= dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                            }
                        }
                    }
                }
                for g in 0..ng {
                    let i = model.gen_bus[g] as usize;
                    for j in 0..2 {
                        let pair = &self.path_gens[g][j];
                        if pair.hi.slack > 0.0 {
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
                    if e == outage || model.line_has_rate[e] == 0 { continue; }
                    let pair = &self.path_lines[e];
                    let dt0 = mcc_dt(pair[0].slack + ap_try * pair[0].ds, pair[0].z + ad_try * pair[0].dz, lo_box, dtau_lim);
                    let dt1 = mcc_dt(pair[1].slack + ap_try * pair[1].ds, pair[1].z + ad_try * pair[1].dz, lo_box, dtau_lim);
                    let base = self.tau_line[e];
                    self.tau_line_try[e] = [base[0] + dt0, base[1] + dt1];
                    if dt0 != 0.0 || dt1 != 0.0 {
                        nz = true;
                        let ts = self.thermal_step[e];
                        let dq0 = dt0 / ts.denom[0]; let dq1 = dt1 / ts.denom[1];
                        let db0 = (dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho;
                        let db1 = (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho;
                        let [a, b] = model.ends[e];
                        self.rhs_cor[a][0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                        self.rhs_cor[a][1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                        self.rhs_cor[b][0] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                        self.rhs_cor[b][1] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                    }
                }
                for e in 0..m {
                    if e == outage { continue; }
                    let (row, pair) = &self.angles[e];
                    if pair.hi.slack > 0.0 {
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
                            let [a, b] = model.ends[e];
                            self.rhs_cor[a][1] -= db; self.rhs_cor[b][1] += db;
                        }
                    }
                }
                if nz {
                    if need_refine {
                        for i in 0..n { for j in 0..4 { self.rhs_total[i][j] += self.rhs_cor[i][j]; } }
                    }
                    let mut rc_tmp = std::mem::take(&mut self.rhs_cor);
                    self.solve_with_factors(sym, &mut rc_tmp);
                    self.rhs_cor = rc_tmp;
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
                            let lin_res = self.refine_solution(sym, &mut dx_tmp, &rhs_tot, err);
                            self.dx_try = dx_tmp;
                            self.rhs_total = rhs_tot;
                            if !lin_res.is_finite() || (lin_res > 0.05 * err.max(tol)) { mcc_ok = false; }
                        }
                        if mcc_ok {
                            let dx_try = std::mem::take(&mut self.dx_try);
                            let tb_try = std::mem::take(&mut self.tau_box_try);
                            let tg_try = std::mem::take(&mut self.tau_gen_try);
                            let tl_try = std::mem::take(&mut self.tau_line_try);
                            let ta_try = std::mem::take(&mut self.tau_ang_try);
                            let gdb_try = std::mem::take(&mut self.gen_db_try);
                            let step_try = self.eval_directions(
                                model, &dx_try, &tb_try, &tg_try, &tl_try, &ta_try, &gdb_try, 0.995, outage,
                            );
                            self.dx_try = dx_try; self.tau_box_try = tb_try; self.tau_gen_try = tg_try;
                            self.tau_line_try = tl_try; self.tau_ang_try = ta_try; self.gen_db_try = gdb_try;
                            if step_try[0].min(step_try[1]) > alpha_min + 0.025 {
                                std::mem::swap(&mut self.dx_cur, &mut self.dx_try);
                                std::mem::swap(&mut self.tau_box, &mut self.tau_box_try);
                                std::mem::swap(&mut self.tau_gen, &mut self.tau_gen_try);
                                std::mem::swap(&mut self.tau_line, &mut self.tau_line_try);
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

        let mut max_dv = 0.0f64; let mut max_da = 0.0f64; let mut max_dx = 0.0f64;
        for r in &self.dx_cur {
            max_dv = max_dv.max(r[0].abs()); max_da = max_da.max(r[1].abs());
            max_dx = max_dx.max(r[0].abs().max(r[1].abs()));
        }
        if !RECOVERY {
            if step[0] * max_dv > 0.30 { step[0] = (0.30 / max_dv).min(step[0]); }
            if step[0] * max_da > 0.65 { step[0] = (0.65 / max_da).min(step[0]); }
        }

        let mut new_prod = 0.0f64;
        let mut new_cnt = 0usize;
        if recompute_adv {
            for (e, (row, pair)) in self.angles.iter_mut().enumerate() {
                if e == outage { continue; }
                if pair.hi.slack > 0.0 {
                    let [a, b] = model.ends[e];
                    let d = self.dx_cur[a][1] - self.dx_cur[b][1];
                    let (ds_lo, dz_lo) = pair.lo.eval_dir(-d, self.tau_ang[e][0]);
                    let (ds_hi, dz_hi) = pair.hi.eval_dir(d, self.tau_ang[e][1]);
                    row[2] = pair.hi.advance_with(ds_hi, dz_hi, step) - pair.lo.advance_with(ds_lo, dz_lo, step);
                    let eps = Pair::angle_eps(row[0], row[1]);
                    new_prod += pair.lo.z * (pair.lo.slack - eps).max(0.0) + pair.hi.z * (pair.hi.slack - eps).max(0.0);
                    new_cnt += 2;
                } else { row[2] = 0.0; }
            }
            for (i, x) in self.bus.iter_mut().enumerate() {
                for j in 0..2 {
                    let d = self.dx_cur[i][j];
                    x[j] += step[0] * d;
                    x[j + 2] += step[1] * self.dx_cur[i][j + 2];
                    let pair = &mut self.path_boxes[i][j];
                    if pair.hi.slack > 0.0 {
                        let (ds_lo, dz_lo) = pair.lo.eval_dir(-d, self.tau_box[i][j][0]);
                        let (ds_hi, dz_hi) = pair.hi.eval_dir(d, self.tau_box[i][j][1]);
                        x[j + 4] = pair.hi.advance_with(ds_hi, dz_hi, step) - pair.lo.advance_with(ds_lo, dz_lo, step);
                        new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                        new_cnt += 2;
                    } else {
                        x[j + 4] += step[1] * (self.box_step[i][j].at(d) - x[j + 4]);
                    }
                }
            }
            for (g, x) in self.gen.iter_mut().enumerate() {
                let i = model.gen_bus[g] as usize;
                for j in 0..2 {
                    let s = self.gen_step[g][j];
                    let delta = (s.r - s.inv * self.gen_db[g][j]) - s.inv * self.dx_cur[i][2 + j];
                    x[j] += step[0] * delta;
                    let pair = &mut self.path_gens[g][j];
                    if pair.hi.slack > 0.0 {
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
                if e == outage || model.line_has_rate[e] == 0 { continue; }
                let [a, b] = model.ends[e];
                let dx_ab = [self.dx_cur[a][0], self.dx_cur[a][1], self.dx_cur[b][0], self.dx_cur[b][1]];
                let ts = self.thermal_step[e];
                let jdx0 = dot4(ts.jac[0], dx_ab);
                let jdx1 = dot4(ts.jac[1], dx_ab);
                let pair = &mut self.path_lines[e];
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
        } else {
            for (e, (row, pair)) in self.angles.iter_mut().enumerate() {
                if e == outage { continue; }
                if pair.hi.slack > 0.0 {
                    row[2] = pair.hi.advance(step) - pair.lo.advance(step);
                    let eps = Pair::angle_eps(row[0], row[1]);
                    new_prod += pair.lo.z * (pair.lo.slack - eps).max(0.0) + pair.hi.z * (pair.hi.slack - eps).max(0.0);
                    new_cnt += 2;
                } else { row[2] = 0.0; }
            }
            for (i, x) in self.bus.iter_mut().enumerate() {
                for j in 0..2 {
                    x[j] += step[0] * self.dx_cur[i][j];
                    x[j + 2] += step[1] * self.dx_cur[i][j + 2];
                    let pair = &mut self.path_boxes[i][j];
                    if pair.hi.slack > 0.0 {
                        x[j + 4] = pair.hi.advance(step) - pair.lo.advance(step);
                        new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                        new_cnt += 2;
                    } else {
                        x[j + 4] += step[1] * (self.box_step[i][j].at(self.dx_cur[i][j]) - x[j + 4]);
                    }
                }
            }
            for (g, x) in self.gen.iter_mut().enumerate() {
                let i = model.gen_bus[g] as usize;
                for j in 0..2 {
                    let s = self.gen_step[g][j];
                    let delta = if RECOVERY {
                        s.r - s.inv * self.dx_cur[i][2 + j]
                    } else {
                        (s.r - s.inv * self.gen_db[g][j]) - s.inv * self.dx_cur[i][2 + j]
                    };
                    x[j] += step[0] * delta;
                    let pair = &mut self.path_gens[g][j];
                    if pair.hi.slack > 0.0 {
                        x[j + 2] = pair.hi.advance(step) - pair.lo.advance(step);
                        new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                        new_cnt += 2;
                    } else {
                        x[j + 2] += step[1] * (s.bound.at(delta) - x[j + 2]);
                    }
                }
            }
            for (e, mu_e) in self.thermal_sorted.iter_mut().enumerate() {
                if e == outage || model.line_has_rate[e] == 0 { continue; }
                for j in 0..2 {
                    let s = &mut self.path_lines[e][j];
                    mu_e[j] = s.advance(step);
                    new_prod += s.z * s.slack;
                    new_cnt += 1;
                }
            }
        }
        let old_target = self.path_target;
        let center_mult = if RECOVERY { 0.45 } else { 0.15 };
        self.path_target = (center_mult * new_prod / (new_cnt.max(1) as f64)).max(1e-13);
        if RECOVERY && res > 1e-3 && res > 10.0 * old_target {
            self.path_target = self.path_target.max(old_target);
        }
        self.path_push = 0.0;
        Some((step[0].min(step[1]), max_dx, false))
    }

    fn scaled_cost_delta(&self, model: &SharedModel, gen_a: &[V], gen_b: &[V]) -> f64 {
        let mut delta = 0.0f64;
        for g in 0..model.gen.len() {
            let pa = gen_a[g][0]; let pb = gen_b[g][0];
            delta += (pb - pa) * (model.gen[g][6] + model.gen[g][5] * (pa + pb));
        }
        delta
    }

    fn run_ipm_loop<const RECOVERY: bool>(
        &mut self,
        model: &SharedModel,
        load: &[[f64; 2]],
        steps: usize,
        damping: f64,
        tol: f64,
        push: f64,
        outage: usize,
    ) -> (i32, f64) {
        let n = model.sym.n;
        self.path_push = push;
        self.path_target = push * push;
        let mut reg = damping;
        let mut last_reg = 0.0;
        let mut thermal_cap = THERMAL_HESS_CAP;
        let mut last_alpha = 0.0f64;
        let mut inertia_active = RECOVERY;
        let mut inertia_age = 0usize;
        self.err_hist.clear();
        let mut stall_streak = 0usize;
        let mut was_retry = false;

        for k in 0..=steps {
            let target_rhs = if RECOVERY { self.path_target.max(1e-13) } else { 0.0 };
            let (err, angle_viol, res) = self.assemble_affine(model, load, reg, thermal_cap, target_rhs, outage);
            if !err.is_finite() || !angle_viol.is_finite() || !res.is_finite() {
                return (-(k as i32) - 1, err);
            }
            if !was_retry { self.err_hist.push(err); }
            if err < tol && angle_viol == 0.0 {
                return (k as i32, err);
            }
            if k == steps || err > 1e8 {
                return (-(k as i32) - 1, err);
            }
            if !RECOVERY && !was_retry {
                let eh_len = self.err_hist.len();
                if !inertia_active {
                    if eh_len >= 2 && eh_len <= 4 && err > 200.0 * self.err_hist[0] {
                        inertia_active = true; inertia_age = 0; stall_streak = 0;
                    } else if eh_len >= 15 {
                        if err > 0.65 * self.err_hist[eh_len - 15] {
                            stall_streak += 1;
                            if stall_streak >= 7 { inertia_active = true; inertia_age = 0; stall_streak = 0; }
                        } else { stall_streak = 0; }
                    }
                } else {
                    inertia_age += 1;
                    if err <= 1e-2 && (last_alpha >= 0.20 || inertia_age >= 20) {
                        inertia_active = false; inertia_age = 0; stall_streak = 0;
                    } else if inertia_age >= 50 && eh_len >= 91 && err > 0.85 * self.err_hist[eh_len - 41] {
                        return (-(k as i32) - 1, err);
                    }
                }
            }
            was_retry = false;
            let check_res = thermal_cap < THERMAL_HESS_CAP;
            let ok_fac = if inertia_active {
                self.factor_and_solve_affine::<1>(&model.sym, check_res)
            } else {
                self.factor_and_solve_affine::<0>(&model.sym, check_res)
            };
            if ok_fac.is_none() || !self.rhs.iter().flatten().all(|v| v.is_finite()) {
                if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                return (-(k as i32) - 1, err);
            }
            if RECOVERY && self.negative != 2 * n {
                reg = if reg == damping { if last_reg == 0.0 { 1e-4 } else { last_reg * 2.0 } } else { reg * 10.0 };
                if reg > 1e7 { return (-(k as i32) - 1, err); }
                was_retry = true;
                continue;
            }
            let Some((alpha, max_dx, backoff)) = self.mehrotra_mcc_step::<RECOVERY>(model, err, res, tol, check_res, last_alpha, outage) else {
                if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                return (-(k as i32) - 1, err);
            };
            if backoff {
                if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                return (-(k as i32) - 1, err);
            }
            last_alpha = alpha;
            if RECOVERY {
                if reg > damping { last_reg = reg; }
                reg = (reg * 0.25).max(damping);
            }
            if alpha < 0.05 && max_dx > 5.0 * err {
                reg = (reg * 4.0).min(1e-3);
            } else if alpha > 0.2 {
                reg = (reg * 0.25).max(damping);
            }
        }
        unreachable!()
    }

    fn post_saddle_check(
        &mut self,
        model: &SharedModel,
        load: &[[f64; 2]],
        steps: usize,
        damping: f64,
        tol: f64,
        push: f64,
        outage: usize,
        mut k_final: i32,
        mut err_final: f64,
    ) -> (i32, f64) {
        let n = model.sym.n;
        let m = model.lines.len();
        self.path_push = 1e-10;
        self.path_target = 1e-12;
        let _ = self.assemble_affine(model, load, 5e-4, THERMAL_HESS_CAP, 0.0, outage);
        let check_ok = self.factor_and_solve_affine::<2>(&model.sym, false).is_some();
        let neg_excess = if check_ok { self.negative.saturating_sub(2 * n) } else { 0 };
        if neg_excess > 0 {
            self.conv_bus.copy_from_slice(&self.bus);
            self.conv_gen.copy_from_slice(&self.gen);
            self.conv_th.copy_from_slice(&self.thermal_sorted);
            for e in 0..m { self.conv_ang[e] = self.angles[e].0; }

            self.bus.copy_from_slice(&self.snap_bus);
            self.gen.copy_from_slice(&self.snap_gen);
            self.thermal_sorted.copy_from_slice(&self.snap_th);
            for e in 0..m { self.angles[e] = (self.snap_ang[e], Pair::default()); }

            let esc_steps = steps.max(120);
            let (esc_k, esc_err) = self.run_ipm_loop::<true>(model, load, esc_steps, damping, tol, push.max(0.2), outage);
            let escaped = if esc_k >= 0 {
                let dc = self.scaled_cost_delta(model, &self.conv_gen, &self.gen);
                dc.is_finite() && dc < 0.0
            } else { false };
            if escaped {
                k_final = (k_final + esc_k).min(steps as i32);
                err_final = esc_err;
            } else {
                self.bus.copy_from_slice(&self.conv_bus);
                self.gen.copy_from_slice(&self.conv_gen);
                self.thermal_sorted.copy_from_slice(&self.conv_th);
                for e in 0..m { self.angles[e].0 = self.conv_ang[e]; }
            }
        }
        (k_final, err_final)
    }

    fn post_high_lam_recenter(
        &mut self,
        model: &SharedModel,
        load: &[[f64; 2]],
        outage: usize,
        k_final: i32,
        err_final: f64,
    ) -> (i32, f64, bool) {
        let n = model.sym.n;
        let m = model.lines.len();
        let mut max_lp = 0.0f64;
        for i in 0..n {
            let v = self.bus[i][2].abs();
            self.lp_scratch[i] = v;
            if v > max_lp || v.is_nan() { max_lp = v; }
        }
        let mid = n / 2;
        self.lp_scratch.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let med_lp = if n % 2 == 1 {
            self.lp_scratch[mid]
        } else {
            let lo = self.lp_scratch[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
            0.5 * (lo + self.lp_scratch[mid])
        };
        if !(max_lp.is_finite() && max_lp > 1e3 * med_lp.max(1.0)) {
            return (k_final, err_final, false);
        }
        self.rec_bus.copy_from_slice(&self.bus);
        self.rec_gen.copy_from_slice(&self.gen);
        self.rec_th.copy_from_slice(&self.thermal_sorted);
        for e in 0..m { self.rec_ang[e] = self.angles[e].0; }

        for i in 0..n { self.bus[i][1] *= 0.9; }
        for e in 0..m { self.angles[e].1 = Pair::default(); }
        self.snap_bus.copy_from_slice(&self.bus);
        self.snap_gen.copy_from_slice(&self.gen);
        self.snap_th.copy_from_slice(&self.thermal_sorted);
        for e in 0..m { self.snap_ang[e] = self.angles[e].0; }

        let (rk, rerr) = self.run_ipm_loop::<false>(model, load, 64, 1e-6, 1e-6, 1.0, outage);
        if rk >= 0 {
            let (rk2, rerr2) = self.post_saddle_check(model, load, 64, 1e-6, 1e-6, 1.0, outage, rk, rerr);
            let dc = self.scaled_cost_delta(model, &self.rec_gen, &self.gen);
            if dc.is_finite() && dc < 0.0 {
                return (rk2, rerr2, true);
            }
        }
        self.bus.copy_from_slice(&self.rec_bus);
        self.gen.copy_from_slice(&self.rec_gen);
        self.thermal_sorted.copy_from_slice(&self.rec_th);
        for e in 0..m { self.angles[e].0 = self.rec_ang[e]; }
        (k_final, err_final, false)
    }

    fn iterate_full<const RECOVERY: bool>(
        &mut self,
        model: &SharedModel,
        load: &[[f64; 2]],
        steps: usize,
        push: f64,
        outage: usize,
    ) -> (i32, f64) {
        let m = model.lines.len();
        let save_init = !RECOVERY && steps >= 16;
        if save_init {
            self.snap_bus.copy_from_slice(&self.bus);
            self.snap_gen.copy_from_slice(&self.gen);
            self.snap_th.copy_from_slice(&self.thermal_sorted);
            for e in 0..m { self.snap_ang[e] = self.angles[e].0; }
        }
        let (k_final, err_final) = self.run_ipm_loop::<RECOVERY>(model, load, steps, 1e-6, 1e-6, push, outage);
        if k_final < 0 { return (k_final, err_final); }
        if save_init {
            self.post_saddle_check(model, load, steps, 1e-6, 1e-6, push, outage, k_final, err_final)
        } else {
            (k_final, err_final)
        }
    }

    #[cfg(feature = "native-hsl")]
    fn retry_pivoted(
        &mut self, model: &SharedModel, load: &[[f64; 2]], outage: usize,
    ) -> Option<(i32, f64)> {
        self.init_from_cold(model, load);
        self.pivoted = Some(Box::new(crate::fallback::PivotedBus::new(&model.sym)?));
        let result = self.iterate_full::<true>(model, load, 240, 0.2, outage);
        self.pivoted = None;
        (result.0 >= 0 && result.1.is_finite() && result.1 < 1e-6).then_some(result)
    }

    /// Full N-1 or intact solve. Only failed cuts use the pivoted retry.
    /// Returns (ok, method_code, iters, kkt).
    fn solve_full(
        &mut self,
        model: &SharedModel,
        load: &[[f64; 2]],
        anchor: Option<(&[[f64; 6]], &[V], &[[f64; 2]], &[f64])>,
        outage: usize,
        skip_warm: bool,
    ) -> (bool, u8, i32, f64) {
        let warm_push = if model.shifted { 0.2 } else { 0.01 };
        if !skip_warm {
            if let Some((ab, ag, ath, aang)) = anchor {
                self.init_from_anchor(model, ab, ag, ath, aang, outage);
                let (k, err) = self.iterate_full::<false>(model, load, 64, warm_push, outage);
                if k >= 0 {
                    let (k2, err2, rec) = self.post_high_lam_recenter(model, load, outage, k, err);
                    return (true, if rec { 6 } else { 1 }, k2, err2);
                }
            }
        }
        // Cold start from zero-rebuild N-1 transformer start
        if !self.compute_transformer_start(model, outage) {
            self.cold_vm.fill(1.0);
            self.cold_va.fill(0.0);
        }
        self.init_from_cold(model, load);
        let (k, err) = self.iterate_full::<false>(model, load, 240, 0.2, outage);
        if k >= 0 {
            let (k2, err2, rec) = self.post_high_lam_recenter(model, load, outage, k, err);
            return (true, if rec { 6 } else { 2 }, k2, err2);
        }
        // Recovery start
        self.init_from_cold(model, load);
        let (k, err) = self.iterate_full::<true>(model, load, 240, 0.2, outage);
        if k >= 0 {
            let (k2, err2, rec) = self.post_high_lam_recenter(model, load, outage, k, err);
            return (true, if rec { 6 } else { 3 }, k2, err2);
        }
        #[cfg(feature = "native-hsl")]
        if outage != usize::MAX {
            if let Some((steps, residual)) = self.retry_pivoted(model, load, outage) {
                let (it, kkt, _) = self.post_high_lam_recenter(model, load, outage, steps, residual);
                return (true, 7, it, kkt);
            }
        }
        (false, 0, -k, err)
    }

    fn write_solution_out(
        &self,
        model: &SharedModel,
        outage: usize,
        out_bus: &mut [[f64; 6]],
        out_gen: &mut [V],
        out_th: &mut [[f64; 2]],
        out_ang: &mut [f64],
    ) {
        out_bus.copy_from_slice(&self.bus);
        out_gen.copy_from_slice(&self.gen);
        let m = model.lines.len();
        for e in 0..m {
            let orig_e = model.branch_perm[e];
            if e == outage {
                out_th[orig_e] = [0.0, 0.0];
                out_ang[orig_e] = 0.0;
            } else {
                out_th[orig_e] = self.thermal_sorted[e];
                out_ang[orig_e] = self.angles[e].0[2];
            }
        }
    }
}

// ============================================================================
// Horizontal W-Wide SIMD Batched Factorization & IPM Engine (W=4 AVX2, W=8 AVX-512)
// ============================================================================
#[repr(C, align(64))]
#[derive(Copy, Clone)]
struct Lane<const W: usize>([f64; W]);

impl<const W: usize> Default for Lane<W> {
    #[inline(always)]
    fn default() -> Self { Self([0.0; W]) }
}

impl<const W: usize> Lane<W> {
    #[inline(always)]
    fn splat(v: f64) -> Self { Self([v; W]) }
    #[inline(always)]
    fn zero() -> Self { Self([0.0; W]) }
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
        if W == 8 {
            let mut out = [0.0; W];
            unsafe { _mm512_storeu_pd(out.as_mut_ptr(), _mm512_add_pd(_mm512_load_pd(self.0.as_ptr()), _mm512_load_pd(rhs.0.as_ptr()))); }
            return Self(out);
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if W == 4 {
            let mut out = [0.0; W];
            unsafe { _mm256_storeu_pd(out.as_mut_ptr(), _mm256_add_pd(_mm256_load_pd(self.0.as_ptr()), _mm256_load_pd(rhs.0.as_ptr()))); }
            return Self(out);
        }
        let mut out = [0.0; W];
        for i in 0..W { out[i] = self.0[i] + rhs.0[i]; }
        Self(out)
    }
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
        if W == 8 {
            let mut out = [0.0; W];
            unsafe { _mm512_storeu_pd(out.as_mut_ptr(), _mm512_sub_pd(_mm512_load_pd(self.0.as_ptr()), _mm512_load_pd(rhs.0.as_ptr()))); }
            return Self(out);
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if W == 4 {
            let mut out = [0.0; W];
            unsafe { _mm256_storeu_pd(out.as_mut_ptr(), _mm256_sub_pd(_mm256_load_pd(self.0.as_ptr()), _mm256_load_pd(rhs.0.as_ptr()))); }
            return Self(out);
        }
        let mut out = [0.0; W];
        for i in 0..W { out[i] = self.0[i] - rhs.0[i]; }
        Self(out)
    }
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
        if W == 8 {
            let mut out = [0.0; W];
            unsafe { _mm512_storeu_pd(out.as_mut_ptr(), _mm512_mul_pd(_mm512_load_pd(self.0.as_ptr()), _mm512_load_pd(rhs.0.as_ptr()))); }
            return Self(out);
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if W == 4 {
            let mut out = [0.0; W];
            unsafe { _mm256_storeu_pd(out.as_mut_ptr(), _mm256_mul_pd(_mm256_load_pd(self.0.as_ptr()), _mm256_load_pd(rhs.0.as_ptr()))); }
            return Self(out);
        }
        let mut out = [0.0; W];
        for i in 0..W { out[i] = self.0[i] * rhs.0[i]; }
        Self(out)
    }
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
        if W == 8 {
            let mut out = [0.0; W];
            unsafe { _mm512_storeu_pd(out.as_mut_ptr(), _mm512_div_pd(_mm512_load_pd(self.0.as_ptr()), _mm512_load_pd(rhs.0.as_ptr()))); }
            return Self(out);
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if W == 4 {
            let mut out = [0.0; W];
            unsafe { _mm256_storeu_pd(out.as_mut_ptr(), _mm256_div_pd(_mm256_load_pd(self.0.as_ptr()), _mm256_load_pd(rhs.0.as_ptr()))); }
            return Self(out);
        }
        let mut out = [0.0; W];
        for i in 0..W { out[i] = self.0[i] / rhs.0[i]; }
        Self(out)
    }
    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
        if W == 8 {
            let mut out = [0.0; W];
            unsafe { _mm512_storeu_pd(out.as_mut_ptr(), _mm512_fmadd_pd(_mm512_load_pd(self.0.as_ptr()), _mm512_load_pd(b.0.as_ptr()), _mm512_load_pd(c.0.as_ptr()))); }
            return Self(out);
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if W == 4 {
            let mut out = [0.0; W];
            unsafe { _mm256_storeu_pd(out.as_mut_ptr(), _mm256_fmadd_pd(_mm256_load_pd(self.0.as_ptr()), _mm256_load_pd(b.0.as_ptr()), _mm256_load_pd(c.0.as_ptr()))); }
            return Self(out);
        }
        let mut out = [0.0; W];
        for i in 0..W { out[i] = self.0[i].mul_add(b.0[i], c.0[i]); }
        Self(out)
    }
    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
        if W == 8 {
            let mut out = [0.0; W];
            unsafe { _mm512_storeu_pd(out.as_mut_ptr(), _mm512_fnmadd_pd(_mm512_load_pd(self.0.as_ptr()), _mm512_load_pd(b.0.as_ptr()), _mm512_load_pd(c.0.as_ptr()))); }
            return Self(out);
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if W == 4 {
            let mut out = [0.0; W];
            unsafe { _mm256_storeu_pd(out.as_mut_ptr(), _mm256_fnmadd_pd(_mm256_load_pd(self.0.as_ptr()), _mm256_load_pd(b.0.as_ptr()), _mm256_load_pd(c.0.as_ptr()))); }
            return Self(out);
        }
        let mut out = [0.0; W];
        for i in 0..W { out[i] = (-self.0[i]).mul_add(b.0[i], c.0[i]); }
        Self(out)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
        if W == 8 {
            let mut out = [0.0; W];
            unsafe {
                let mask = _mm512_castsi512_pd(_mm512_set1_epi64(i64::MAX));
                _mm512_storeu_pd(out.as_mut_ptr(), _mm512_and_pd(_mm512_load_pd(self.0.as_ptr()), mask));
            }
            return Self(out);
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if W == 4 {
            let mut out = [0.0; W];
            unsafe {
                let mask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MAX));
                _mm256_storeu_pd(out.as_mut_ptr(), _mm256_and_pd(_mm256_load_pd(self.0.as_ptr()), mask));
            }
            return Self(out);
        }
        let mut out = [0.0; W];
        for i in 0..W { out[i] = self.0[i].abs(); }
        Self(out)
    }
    #[inline(always)]
    fn max_val(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
        if W == 8 {
            let mut out = [0.0; W];
            unsafe { _mm512_storeu_pd(out.as_mut_ptr(), _mm512_max_pd(_mm512_load_pd(self.0.as_ptr()), _mm512_load_pd(rhs.0.as_ptr()))); }
            return Self(out);
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if W == 4 {
            let mut out = [0.0; W];
            unsafe { _mm256_storeu_pd(out.as_mut_ptr(), _mm256_max_pd(_mm256_load_pd(self.0.as_ptr()), _mm256_load_pd(rhs.0.as_ptr()))); }
            return Self(out);
        }
        let mut out = [0.0; W];
        for i in 0..W { out[i] = self.0[i].max(rhs.0[i]); }
        Self(out)
    }
    #[inline(always)]
    fn min_val(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
        if W == 8 {
            let mut out = [0.0; W];
            unsafe { _mm512_storeu_pd(out.as_mut_ptr(), _mm512_min_pd(_mm512_load_pd(self.0.as_ptr()), _mm512_load_pd(rhs.0.as_ptr()))); }
            return Self(out);
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if W == 4 {
            let mut out = [0.0; W];
            unsafe { _mm256_storeu_pd(out.as_mut_ptr(), _mm256_min_pd(_mm256_load_pd(self.0.as_ptr()), _mm256_load_pd(rhs.0.as_ptr()))); }
            return Self(out);
        }
        let mut out = [0.0; W];
        for i in 0..W { out[i] = self.0[i].min(rhs.0[i]); }
        Self(out)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
        if W == 8 {
            let mut out = [0.0; W];
            unsafe { _mm512_storeu_pd(out.as_mut_ptr(), _mm512_sqrt_pd(_mm512_load_pd(self.0.as_ptr()))); }
            return Self(out);
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if W == 4 {
            let mut out = [0.0; W];
            unsafe { _mm256_storeu_pd(out.as_mut_ptr(), _mm256_sqrt_pd(_mm256_load_pd(self.0.as_ptr()))); }
            return Self(out);
        }
        let mut out = [0.0; W];
        for i in 0..W { out[i] = self.0[i].sqrt(); }
        Self(out)
    }
    #[inline(always)]
    fn neg(self) -> Self {
        Self::zero().sub(self)
    }
    #[inline(always)]
    fn maskz(mask: u8, v: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
        if W == 8 {
            let mut out = [0.0; W];
            unsafe { _mm512_storeu_pd(out.as_mut_ptr(), _mm512_maskz_mov_pd(mask, _mm512_load_pd(v.0.as_ptr()))); }
            return Self(out);
        }
        let mut out = [0.0; W];
        for i in 0..W { if (mask & (1u8 << i)) != 0 { out[i] = v.0[i]; } }
        Self(out)
    }
    #[inline(always)]
    fn cmp_gt_mask(self, rhs: Self) -> u8 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
        if W == 8 {
            return unsafe { _mm512_cmp_pd_mask::<_CMP_GT_OQ>(_mm512_load_pd(self.0.as_ptr()), _mm512_load_pd(rhs.0.as_ptr())) };
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if W == 4 {
            return unsafe { _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_load_pd(self.0.as_ptr()), _mm256_load_pd(rhs.0.as_ptr()))) as u8 };
        }
        let mut m = 0u8;
        for i in 0..W { if self.0[i] > rhs.0[i] { m |= 1u8 << i; } }
        m
    }
    #[inline(always)]
    fn blend(mask: u8, if_false: Self, if_true: Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
        if W == 8 {
            let mut out = [0.0; W];
            unsafe {
                _mm512_store_pd(
                    out.as_mut_ptr(),
                    _mm512_mask_blend_pd(mask, _mm512_load_pd(if_false.0.as_ptr()), _mm512_load_pd(if_true.0.as_ptr())),
                );
            }
            return Self(out);
        }
        let mut out = if_false.0;
        for i in 0..W { if (mask & (1u8 << i)) != 0 { out[i] = if_true.0[i]; } }
        Self(out)
    }
    #[inline(always)]
    fn sincos(self) -> (Self, Self) {
        if W == 8 {
            let mut x = [0.0f64; 8];
            x.copy_from_slice(&self.0[..8]);
            let (s, c) = sincos_batch8(x);
            let mut so = [0.0; W]; let mut co = [0.0; W];
            so[..8].copy_from_slice(&s); co[..8].copy_from_slice(&c);
            return (Self(so), Self(co));
        }
        let mut x = [0.0f64; 8];
        for i in 0..W { x[i] = self.0[i]; }
        let (s, c) = sincos_batch8(x);
        let mut so = [0.0; W]; let mut co = [0.0; W];
        for i in 0..W { so[i] = s[i]; co[i] = c[i]; }
        (Self(so), Self(co))
    }
}

type VW<const W: usize> = [Lane<W>; 4];
type MW<const W: usize> = [[Lane<W>; 4]; 4];

#[inline(always)]
fn zero_mw<const W: usize>() -> MW<W> { [[Lane::zero(); 4]; 4] }

#[inline(always)]
fn zero_vw<const W: usize>() -> VW<W> { [Lane::zero(); 4] }

/// Branchless W-wide SIMD scaled-partial-pivoting 4x4 Gauss-Jordan inverse!
/// Exact lane-independent pivoting, zero branches when lanes agree on pivot row.
#[inline(always)]
fn inverse_4x4_w<const W: usize>(mut a: MW<W>) -> (MW<W>, u8) {
    let mut b = zero_mw::<W>();
    let one = Lane::splat(1.0);
    let mut scale = [Lane::zero(); 4];
    let mut ok_mask: u8 = if W == 8 { 0xFF } else { (1u8 << W) - 1 };

    for i in 0..4 {
        b[i][i] = one;
        let s = a[i][0].abs().max_val(a[i][1].abs()).max_val(a[i][2].abs()).max_val(a[i][3].abs());
        let mut safe_s = s.0;
        for l in 0..W {
            if safe_s[l] == 0.0 || !safe_s[l].is_finite() {
                ok_mask &= !(1u8 << l);
                safe_s[l] = 1.0;
            }
        }
        scale[i] = one.div(Lane(safe_s));
    }

    for k in 0..4 {
        for i in (k + 1)..4 {
            let best = a[k][k].abs().mul(scale[k]);
            let cand = a[i][k].abs().mul(scale[i]);
            let sw = cand.cmp_gt_mask(best);
            if sw != 0 {
                for j in k..4 {
                    let tk = a[k][j]; let ti = a[i][j];
                    a[k][j] = Lane::blend(sw, tk, ti);
                    a[i][j] = Lane::blend(sw, ti, tk);
                }
                for j in 0..4 {
                    let tk = b[k][j]; let ti = b[i][j];
                    b[k][j] = Lane::blend(sw, tk, ti);
                    b[i][j] = Lane::blend(sw, ti, tk);
                }
                let sk = scale[k]; let si = scale[i];
                scale[k] = Lane::blend(sw, sk, si);
                scale[i] = Lane::blend(sw, si, sk);
            }
        }
        let mut piv = a[k][k].0;
        for l in 0..W {
            if piv[l] == 0.0 || !piv[l].is_finite() {
                ok_mask &= !(1u8 << l);
                piv[l] = 1.0;
            }
        }
        let r = one.div(Lane(piv));
        for l in 0..W {
            if !r.0[l].is_finite() { ok_mask &= !(1u8 << l); }
        }
        for j in (k + 1)..4 { a[k][j] = a[k][j].mul(r); }
        for j in 0..4 { b[k][j] = b[k][j].mul(r); }
        for i in 0..4 {
            if i == k { continue; }
            let f = a[i][k];
            for j in (k + 1)..4 { a[i][j] = f.fnmadd(a[k][j], a[i][j]); }
            for j in 0..4 { b[i][j] = f.fnmadd(b[k][j], b[i][j]); }
        }
    }
    (b, ok_mask)
}

#[inline(always)]
fn mul_mv_w<const W: usize>(a: &MW<W>, x: VW<W>) -> VW<W> {
    let x0 = x[0]; let x1 = x[1]; let x2 = x[2]; let x3 = x[3];
    [
        a[0][0].fmadd(x0, a[0][1].fmadd(x1, a[0][2].fmadd(x2, a[0][3].mul(x3)))),
        a[1][0].fmadd(x0, a[1][1].fmadd(x1, a[1][2].fmadd(x2, a[1][3].mul(x3)))),
        a[2][0].fmadd(x0, a[2][1].fmadd(x1, a[2][2].fmadd(x2, a[2][3].mul(x3)))),
        a[3][0].fmadd(x0, a[3][1].fmadd(x1, a[3][2].fmadd(x2, a[3][3].mul(x3)))),
    ]
}

#[inline(always)]
fn sub_mv_w<const W: usize>(b: &mut VW<W>, a: &MW<W>, x: VW<W>) {
    let x0 = x[0]; let x1 = x[1]; let x2 = x[2]; let x3 = x[3];
    b[0] = a[0][0].fnmadd(x0, a[0][1].fnmadd(x1, a[0][2].fnmadd(x2, a[0][3].fnmadd(x3, b[0]))));
    b[1] = a[1][0].fnmadd(x0, a[1][1].fnmadd(x1, a[1][2].fnmadd(x2, a[1][3].fnmadd(x3, b[1]))));
    b[2] = a[2][0].fnmadd(x0, a[2][1].fnmadd(x1, a[2][2].fnmadd(x2, a[2][3].fnmadd(x3, b[2]))));
    b[3] = a[3][0].fnmadd(x0, a[3][1].fnmadd(x1, a[3][2].fnmadd(x2, a[3][3].fnmadd(x3, b[3]))));
}

#[inline(always)]
fn sub_mtv_w<const W: usize>(b: &mut VW<W>, a: &MW<W>, x: VW<W>) {
    let x0 = x[0]; let x1 = x[1]; let x2 = x[2]; let x3 = x[3];
    b[0] = a[0][0].fnmadd(x0, a[1][0].fnmadd(x1, a[2][0].fnmadd(x2, a[3][0].fnmadd(x3, b[0]))));
    b[1] = a[0][1].fnmadd(x0, a[1][1].fnmadd(x1, a[2][1].fnmadd(x2, a[3][1].fnmadd(x3, b[1]))));
    b[2] = a[0][2].fnmadd(x0, a[1][2].fnmadd(x1, a[2][2].fnmadd(x2, a[3][2].fnmadd(x3, b[2]))));
    b[3] = a[0][3].fnmadd(x0, a[1][3].fnmadd(x1, a[2][3].fnmadd(x2, a[3][3].fnmadd(x3, b[3]))));
}

#[inline(always)]
fn mul_4x4_w<const W: usize>(a: &MW<W>, inv: &MW<W>) -> MW<W> {
    let mut out = zero_mw::<W>();
    for i in 0..4 {
        let a0 = a[i][0]; let a1 = a[i][1]; let a2 = a[i][2]; let a3 = a[i][3];
        for j in 0..4 {
            out[i][j] = a0.fmadd(inv[0][j], a1.fmadd(inv[1][j], a2.fmadd(inv[2][j], a3.mul(inv[3][j]))));
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
#[inline]
unsafe fn sub_mm_t_w8_avx512(dst: &mut MW<8>, l: &MW<8>, a: &MW<8>) {
    let a00 = _mm512_load_pd(a[0][0].0.as_ptr()); let a01 = _mm512_load_pd(a[0][1].0.as_ptr());
    let a02 = _mm512_load_pd(a[0][2].0.as_ptr()); let a03 = _mm512_load_pd(a[0][3].0.as_ptr());
    let a10 = _mm512_load_pd(a[1][0].0.as_ptr()); let a11 = _mm512_load_pd(a[1][1].0.as_ptr());
    let a12 = _mm512_load_pd(a[1][2].0.as_ptr()); let a13 = _mm512_load_pd(a[1][3].0.as_ptr());
    let a20 = _mm512_load_pd(a[2][0].0.as_ptr()); let a21 = _mm512_load_pd(a[2][1].0.as_ptr());
    let a22 = _mm512_load_pd(a[2][2].0.as_ptr()); let a23 = _mm512_load_pd(a[2][3].0.as_ptr());
    let a30 = _mm512_load_pd(a[3][0].0.as_ptr()); let a31 = _mm512_load_pd(a[3][1].0.as_ptr());
    let a32 = _mm512_load_pd(a[3][2].0.as_ptr()); let a33 = _mm512_load_pd(a[3][3].0.as_ptr());
    for r in 0..4 {
        let l0 = _mm512_load_pd(l[r][0].0.as_ptr());
        let l1 = _mm512_load_pd(l[r][1].0.as_ptr());
        let l2 = _mm512_load_pd(l[r][2].0.as_ptr());
        let l3 = _mm512_load_pd(l[r][3].0.as_ptr());
        let mut d0 = _mm512_load_pd(dst[r][0].0.as_ptr());
        let mut d1 = _mm512_load_pd(dst[r][1].0.as_ptr());
        let mut d2 = _mm512_load_pd(dst[r][2].0.as_ptr());
        let mut d3 = _mm512_load_pd(dst[r][3].0.as_ptr());
        d0 = _mm512_fnmadd_pd(l0, a00, d0); d0 = _mm512_fnmadd_pd(l1, a01, d0);
        d0 = _mm512_fnmadd_pd(l2, a02, d0); d0 = _mm512_fnmadd_pd(l3, a03, d0);
        d1 = _mm512_fnmadd_pd(l0, a10, d1); d1 = _mm512_fnmadd_pd(l1, a11, d1);
        d1 = _mm512_fnmadd_pd(l2, a12, d1); d1 = _mm512_fnmadd_pd(l3, a13, d1);
        d2 = _mm512_fnmadd_pd(l0, a20, d2); d2 = _mm512_fnmadd_pd(l1, a21, d2);
        d2 = _mm512_fnmadd_pd(l2, a22, d2); d2 = _mm512_fnmadd_pd(l3, a23, d2);
        d3 = _mm512_fnmadd_pd(l0, a30, d3); d3 = _mm512_fnmadd_pd(l1, a31, d3);
        d3 = _mm512_fnmadd_pd(l2, a32, d3); d3 = _mm512_fnmadd_pd(l3, a33, d3);
        _mm512_store_pd(dst[r][0].0.as_mut_ptr(), d0);
        _mm512_store_pd(dst[r][1].0.as_mut_ptr(), d1);
        _mm512_store_pd(dst[r][2].0.as_mut_ptr(), d2);
        _mm512_store_pd(dst[r][3].0.as_mut_ptr(), d3);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn sub_mm_t_w4_avx2(dst: &mut MW<4>, l: &MW<4>, a: &MW<4>) {
    for r in 0..4 {
        let l0 = _mm256_load_pd(l[r][0].0.as_ptr());
        let l1 = _mm256_load_pd(l[r][1].0.as_ptr());
        let l2 = _mm256_load_pd(l[r][2].0.as_ptr());
        let l3 = _mm256_load_pd(l[r][3].0.as_ptr());
        for s in 0..4 {
            let mut d = _mm256_load_pd(dst[r][s].0.as_ptr());
            d = _mm256_fnmadd_pd(l0, _mm256_load_pd(a[s][0].0.as_ptr()), d);
            d = _mm256_fnmadd_pd(l1, _mm256_load_pd(a[s][1].0.as_ptr()), d);
            d = _mm256_fnmadd_pd(l2, _mm256_load_pd(a[s][2].0.as_ptr()), d);
            d = _mm256_fnmadd_pd(l3, _mm256_load_pd(a[s][3].0.as_ptr()), d);
            _mm256_store_pd(dst[r][s].0.as_mut_ptr(), d);
        }
    }
}

/// Zero-shuffle, zero-transpose W-wide SIMD Schur complement update: dst -= L * A^T!
#[inline(always)]
fn sub_mm_t_w<const W: usize, const TIER: u8>(dst: &mut MW<W>, l: &MW<W>, a: &MW<W>) {
    #[cfg(target_arch = "x86_64")]
    {
        if W == 8 && TIER == SIMD_AVX512 {
            unsafe {
                sub_mm_t_w8_avx512(
                    &mut *(dst as *mut MW<W> as *mut MW<8>),
                    &*(l as *const MW<W> as *const MW<8>),
                    &*(a as *const MW<W> as *const MW<8>),
                );
            }
            return;
        }
        if W == 4 && TIER >= SIMD_AVX2 {
            unsafe {
                sub_mm_t_w4_avx2(
                    &mut *(dst as *mut MW<W> as *mut MW<4>),
                    &*(l as *const MW<W> as *const MW<4>),
                    &*(a as *const MW<W> as *const MW<4>),
                );
            }
            return;
        }
    }
    for r in 0..4 {
        let l0 = l[r][0]; let l1 = l[r][1]; let l2 = l[r][2]; let l3 = l[r][3];
        for s in 0..4 {
            dst[r][s] = l0.fnmadd(a[s][0], l1.fnmadd(a[s][1], l2.fnmadd(a[s][2], l3.fnmadd(a[s][3], dst[r][s]))));
        }
    }
}

/// Reusable per-worker horizontal W-wide SIMD batched solver context!
/// Every numeric matrix/vector is stored in SoA [f64; W] layout sharing a single N-0 SymbolicPlan.
struct SimdBatchCtx<const W: usize> {
    orig_diag: Vec<MW<W>>,
    orig_off: Vec<MW<W>>,
    blocks: Vec<MW<W>>,
    rhs: Vec<VW<W>>,
    rhs_orig: Vec<VW<W>>,
    rhs_cor: Vec<VW<W>>,
    rhs_total: Vec<VW<W>>,
    dx_cur: Vec<VW<W>>,
    dx_try: Vec<VW<W>>,
    scale: Vec<VW<W>>,
    work: Vec<VW<W>>,
    cand: Vec<VW<W>>,
    l_buf: Vec<MW<W>>,
    a_buf: Vec<MW<W>>,
    // Per-lane IPM state (kept compact per lane for exact parity on nonlinear branch/box ops
    // while linear algebra factor + solve + refine + scatter execute in pure W-wide SIMD!)
    bus: [Vec<[f64; 6]>; W],
    gen: [Vec<V>; W],
    thermal_sorted: [Vec<[f64; 2]>; W],
    angles: [Vec<([f64; 3], Pair)>; W],
    box_step: [Vec<[Bound; 2]>; W],
    gen_step: [Vec<[GeneratorStep; 2]>; W],
    thermal_step: [Vec<ThermalStep>; W],
    stationarity: [Vec<[f64; 2]>; W],
    tau_box: [Vec<[[f64; 2]; 2]>; W],
    tau_gen: [Vec<[[f64; 2]; 2]>; W],
    tau_line: [Vec<[f64; 2]>; W],
    tau_ang: [Vec<[f64; 2]>; W],
    gen_db: [Vec<[f64; 2]>; W],
    tau_box_try: [Vec<[[f64; 2]; 2]>; W],
    tau_gen_try: [Vec<[[f64; 2]; 2]>; W],
    tau_line_try: [Vec<[f64; 2]>; W],
    tau_ang_try: [Vec<[f64; 2]>; W],
    gen_db_try: [Vec<[f64; 2]>; W],
    path_boxes: [Vec<[Pair; 2]>; W],
    path_gens: [Vec<[Pair; 2]>; W],
    path_lines: [Vec<[Interior; 2]>; W],
    // Per-lane scalar control state
    lane_active: [bool; W],
    lane_job: [usize; W],
    lane_outage: [usize; W],
    lane_k: [usize; W],
    lane_push: [f64; W],
    lane_target: [f64; W],
    lane_reg: [f64; W],
    lane_tcap: [f64; W],
    lane_last_alpha: [f64; W],
    lane_equil: [bool; W],
    lane_max_diag: [f64; W],
    lane_err_hist: [Vec<f64>; W],
    lane_stall: [usize; W],
    // Per-lane initial snapshot for exact saddle escape parity
    snap_bus: [Vec<[f64; 6]>; W],
    snap_gen: [Vec<V>; W],
    snap_th: [Vec<[f64; 2]>; W],
    snap_ang: [Vec<[f64; 3]>; W],
}

impl<const W: usize> SimdBatchCtx<W> {
    fn new(model: &SharedModel) -> Self {
        let sym = &model.sym;
        let n = sym.n;
        let m = model.ends.len();
        let g = model.gen.len();
        let m_uniq = sym.orig_u.len();
        let md = (sym.max_deg + sym.max_sn_w).max(16);
        Self {
            orig_diag: vec![zero_mw::<W>(); n],
            orig_off: vec![zero_mw::<W>(); m_uniq],
            blocks: vec![zero_mw::<W>(); sym.total_blocks],
            rhs: vec![zero_vw::<W>(); n],
            rhs_orig: vec![zero_vw::<W>(); n],
            rhs_cor: vec![zero_vw::<W>(); n],
            rhs_total: vec![zero_vw::<W>(); n],
            dx_cur: vec![zero_vw::<W>(); n],
            dx_try: vec![zero_vw::<W>(); n],
            scale: vec![[Lane::splat(1.0); 4]; n],
            work: vec![zero_vw::<W>(); n],
            cand: vec![zero_vw::<W>(); n],
            l_buf: vec![zero_mw::<W>(); md],
            a_buf: vec![zero_mw::<W>(); md],
            bus: std::array::from_fn(|_| vec![[0.0; 6]; n]),
            gen: std::array::from_fn(|_| vec![[0.0; 4]; g]),
            thermal_sorted: std::array::from_fn(|_| vec![[0.0; 2]; m]),
            angles: std::array::from_fn(|_| vec![([0.0; 3], Pair::default()); m]),
            box_step: std::array::from_fn(|_| vec![[Bound::default(); 2]; n]),
            gen_step: std::array::from_fn(|_| vec![[GeneratorStep::default(); 2]; g]),
            thermal_step: std::array::from_fn(|_| vec![ThermalStep::default(); m]),
            stationarity: std::array::from_fn(|_| vec![[0.0; 2]; n]),
            tau_box: std::array::from_fn(|_| vec![[[0.0; 2]; 2]; n]),
            tau_gen: std::array::from_fn(|_| vec![[[0.0; 2]; 2]; g]),
            tau_line: std::array::from_fn(|_| vec![[0.0; 2]; m]),
            tau_ang: std::array::from_fn(|_| vec![[0.0; 2]; m]),
            gen_db: std::array::from_fn(|_| vec![[0.0; 2]; g]),
            tau_box_try: std::array::from_fn(|_| vec![[[0.0; 2]; 2]; n]),
            tau_gen_try: std::array::from_fn(|_| vec![[[0.0; 2]; 2]; g]),
            tau_line_try: std::array::from_fn(|_| vec![[0.0; 2]; m]),
            tau_ang_try: std::array::from_fn(|_| vec![[0.0; 2]; m]),
            gen_db_try: std::array::from_fn(|_| vec![[0.0; 2]; g]),
            path_boxes: std::array::from_fn(|_| vec![[Pair::default(); 2]; n]),
            path_gens: std::array::from_fn(|_| vec![[Pair::default(); 2]; g]),
            path_lines: std::array::from_fn(|_| vec![[Interior::default(); 2]; m]),
            lane_active: [false; W],
            lane_job: [0; W],
            lane_outage: [usize::MAX; W],
            lane_k: [0; W],
            lane_push: [0.0; W],
            lane_target: [0.0; W],
            lane_reg: [1e-6; W],
            lane_tcap: [THERMAL_HESS_CAP; W],
            lane_last_alpha: [0.0; W],
            lane_equil: [false; W],
            lane_max_diag: [0.0; W],
            lane_err_hist: std::array::from_fn(|_| Vec::with_capacity(68)),
            lane_stall: [0; W],
            snap_bus: std::array::from_fn(|_| vec![[0.0; 6]; n]),
            snap_gen: std::array::from_fn(|_| vec![[0.0; 4]; g]),
            snap_th: std::array::from_fn(|_| vec![[0.0; 2]; m]),
            snap_ang: std::array::from_fn(|_| vec![[0.0; 3]; m]),
        }
    }

    fn load_lane_from_anchor(
        &mut self,
        l: usize,
        job_idx: usize,
        outage: usize,
        model: &SharedModel,
        anchor_bus: &[[f64; 6]],
        anchor_gen: &[V],
        anchor_th_orig: &[[f64; 2]],
        anchor_ang_orig: &[f64],
    ) {
        let warm_push = if model.shifted { 0.2 } else { 0.01 };
        self.bus[l].copy_from_slice(anchor_bus);
        self.gen[l].copy_from_slice(anchor_gen);
        let m = model.lines.len();
        for e in 0..m {
            let orig_e = model.branch_perm[e];
            let b = model.angle_bounds[e];
            if e == outage {
                self.thermal_sorted[l][e] = [0.0, 0.0];
                self.angles[l][e] = ([b[0], b[1], 0.0], Pair::default());
            } else {
                self.thermal_sorted[l][e] = anchor_th_orig[orig_e];
                self.angles[l][e] = ([b[0], b[1], anchor_ang_orig[orig_e]], Pair::default());
            }
            self.snap_ang[l][e] = self.angles[l][e].0;
        }
        self.snap_bus[l].copy_from_slice(&self.bus[l]);
        self.snap_gen[l].copy_from_slice(&self.gen[l]);
        self.snap_th[l].copy_from_slice(&self.thermal_sorted[l]);

        self.lane_active[l] = true;
        self.lane_job[l] = job_idx;
        self.lane_outage[l] = outage;
        self.lane_k[l] = 0;
        self.lane_push[l] = warm_push;
        self.lane_target[l] = warm_push * warm_push;
        self.lane_reg[l] = 1e-6;
        self.lane_tcap[l] = THERMAL_HESS_CAP;
        self.lane_last_alpha[l] = 0.0;
        self.lane_err_hist[l].clear();
        self.lane_stall[l] = 0;
    }

    /// Assemble active lanes directly into SoA orig_diag / orig_off / rhs!
    /// Uses full W-wide sincos across contingencies for each branch.
    fn assemble_affine_w(
        &mut self,
        model: &SharedModel,
        load: &[[f64; 2]],
    ) -> ([f64; W], [f64; W], [f64; W]) {
        let sym = &model.sym;
        let n = sym.n;
        let m = model.ends.len();
        let mut err = [0.0f64; W];
        let mut angv = [0.0f64; W];
        let mut res = [0.0f64; W];

        for blk in &mut self.orig_off { *blk = zero_mw::<W>(); }

        for i in 0..n {
            let [gs, bs, vmin, vmax, amin, amax] = model.buses[i];
            let mut od = zero_mw::<W>();
            let mut rv = zero_vw::<W>();
            for l in 0..W {
                if !self.lane_active[l] {
                    // Safe nonsingular identity-like placeholder for inactive lanes
                    od[0][0].0[l] = 1.0; od[1][1].0[l] = 1.0;
                    od[2][2].0[l] = -1.0; od[3][3].0[l] = -1.0;
                    continue;
                }
                let [v, theta, lp, lq, mv, mt] = self.bus[l][i];
                let push = self.lane_push[l];
                let target_init = self.lane_target[l];
                let reg = self.lane_reg[l];
                let bv = self.path_boxes[l][i][0].linearize(v, vmin, vmax, mv, push, target_init, 0.0);
                let ba = self.path_boxes[l][i][1].linearize(theta, amin, amax, mt, push, target_init, 0.0);
                self.box_step[l][i] = [bv, ba];
                let dv = 2.0 * (bs * lq - gs * lp);
                od[0][0].0[l] = reg + bv.slope + dv;
                od[1][1].0[l] = reg + ba.slope;
                od[2][2].0[l] = -1e-11;
                od[3][3].0[l] = -1e-11;
                let g2v = -2.0 * gs * v;
                let b2v = 2.0 * bs * v;
                od[0][2].0[l] = g2v; od[2][0].0[l] = g2v;
                od[0][3].0[l] = b2v; od[3][0].0[l] = b2v;
                rv[0].0[l] = -dv * v - bv.base;
                rv[1].0[l] = -ba.base;
                rv[2].0[l] = load[i][0] + gs * v * v;
                rv[3].0[l] = load[i][1] - bs * v * v;
                self.stationarity[l][i] = [dv * v + mv, mt];
                err[l] = max_nan(err[l], max_nan(normal(v, vmin, vmax, mv), normal(theta, amin, amax, mt)));
            }
            self.orig_diag[i] = od;
            self.rhs[i] = rv;
        }

        // Branch assembly: FULL W-wide SIMD across all W contingencies per branch!
        let full_mask: u8 = if W == 8 { 0xFF } else { (1u8 << W) - 1 };
        let one_v = Lane::<W>::splat(1.0);
        let two_v = Lane::<W>::splat(2.0);
        let neg_one_v = Lane::<W>::splat(-1.0);
        let t_couple = Lane::<W>::splat(THERMAL_COUPLE);
        let t_cap_v = Lane::<W>(self.lane_tcap);

        for e in 0..m {
            let [a, b] = model.ends[e];
            let mut lane_mask = 0u8;
            let mut va_a = Lane::<W>::zero(); let mut th_a = Lane::<W>::zero();
            let mut lp_a = Lane::<W>::zero(); let mut lq_a = Lane::<W>::zero();
            let mut va_b = Lane::<W>::zero(); let mut th_b = Lane::<W>::zero();
            let mut lp_b = Lane::<W>::zero(); let mut lq_b = Lane::<W>::zero();
            let mut mu0 = Lane::<W>::zero(); let mut mu1 = Lane::<W>::zero();
            let mut ang_base = Lane::<W>::zero(); let mut ang_slope = Lane::<W>::zero();
            let mut ang_mu_v = Lane::<W>::zero();

            for l in 0..W {
                if self.lane_active[l] && e != self.lane_outage[l] {
                    lane_mask |= 1u8 << l;
                    let ba = self.bus[l][a];
                    let bb = self.bus[l][b];
                    va_a.0[l] = ba[0]; th_a.0[l] = ba[1]; lp_a.0[l] = ba[2]; lq_a.0[l] = ba[3];
                    va_b.0[l] = bb[0]; th_b.0[l] = bb[1]; lp_b.0[l] = bb[2]; lq_b.0[l] = bb[3];
                    mu0.0[l] = self.thermal_sorted[l][e][0];
                    mu1.0[l] = self.thermal_sorted[l][e][1];

                    let ([lo, hi, mu_a], pair) = &mut self.angles[l][e];
                    let delta = ba[1] - bb[1];
                    let h = pair.linearize_angle(delta, *lo, *hi, *mu_a, self.lane_push[l], self.lane_target[l], 0.0);
                    err[l] = max_nan(err[l], normal(delta, *lo, *hi, *mu_a));
                    angv[l] = max_nan(max_nan(angv[l], *lo - delta), delta - *hi);
                    ang_mu_v.0[l] = *mu_a;
                    ang_base.0[l] = h.base;
                    ang_slope.0[l] = h.slope;
                }
            }
            if lane_mask == 0 { continue; }
            let need_mask = lane_mask != full_mask;

            let (sin, cos) = th_a.sub(th_b).sincos();
            let line = &model.lines[e];
            let l0 = Lane::<W>::splat(line[0]); let l1 = Lane::<W>::splat(line[1]);
            let l2 = Lane::<W>::splat(line[2]); let l3 = Lane::<W>::splat(line[3]);
            let l4 = Lane::<W>::splat(line[4]); let l5 = Lane::<W>::splat(line[5]);
            let l6 = Lane::<W>::splat(line[6]); let l7 = Lane::<W>::splat(line[7]);
            let limit = line[8];

            let vab = va_a.mul(va_b);
            let va2 = va_a.mul(va_a);
            let vb2 = va_b.mul(va_b);

            // From-end flows & Jacobians (100% W-wide SIMD)
            let c0 = l2.fmadd(cos, l3.mul(sin));
            let d0 = l2.fmadd(sin, l3.mul(cos).neg());
            let p0_val = l0.fmadd(va2, vab.mul(c0));
            let q0_val = vab.fmadd(d0, l1.mul(va2).neg());
            let p0_j0 = two_v.mul(l0).fmadd(va_a, va_b.mul(c0));
            let p0_j1 = vab.mul(d0).neg();
            let p0_j2 = va_a.mul(c0);
            let p0_j3 = vab.mul(d0);
            let q0_j0 = va_b.fmadd(d0, two_v.mul(l1).mul(va_a).neg());
            let q0_j1 = vab.mul(c0);
            let q0_j2 = va_a.mul(d0);
            let q0_j3 = q0_j1.neg();

            let pow0 = p0_val.fmadd(p0_val, q0_val.mul(q0_val));
            let jac0_0 = two_v.mul(p0_val.fmadd(p0_j0, q0_val.mul(q0_j0)));
            let jac0_1 = two_v.mul(p0_val.fmadd(p0_j1, q0_val.mul(q0_j1)));
            let jac0_2 = two_v.mul(p0_val.fmadd(p0_j2, q0_val.mul(q0_j2)));
            let jac0_3 = two_v.mul(p0_val.fmadd(p0_j3, q0_val.mul(q0_j3)));

            let wp0 = two_v.mul(mu0).fmadd(p0_val, lp_a.neg());
            let wq0 = two_v.mul(mu0).fmadd(q0_val, lq_a.neg());
            let wc0 = wp0.fmadd(c0, wq0.mul(d0));
            let wa0 = wq0.fmadd(c0, wp0.mul(d0).neg());
            let mut h00 = two_v.mul(wp0.fmadd(l0, wq0.mul(l1).neg()));
            let mut h01 = va_b.mul(wa0);
            let mut h02 = wc0;
            let mut h03 = h01.neg();
            let mut h11 = vab.mul(wc0).neg();
            let mut h12 = va_a.mul(wa0);
            let mut h13 = h11.neg();
            let mut h22 = Lane::<W>::zero();
            let mut h23 = h12.neg();
            let mut h33 = h11;

            let m2_0 = two_v.mul(mu0);
            h00 = m2_0.fmadd(p0_j0.fmadd(p0_j0, q0_j0.mul(q0_j0)), h00);
            h01 = m2_0.fmadd(p0_j0.fmadd(p0_j1, q0_j0.mul(q0_j1)), h01);
            h02 = m2_0.fmadd(p0_j0.fmadd(p0_j2, q0_j0.mul(q0_j2)), h02);
            h03 = m2_0.fmadd(p0_j0.fmadd(p0_j3, q0_j0.mul(q0_j3)), h03);
            h11 = m2_0.fmadd(p0_j1.fmadd(p0_j1, q0_j1.mul(q0_j1)), h11);
            h12 = m2_0.fmadd(p0_j1.fmadd(p0_j2, q0_j1.mul(q0_j2)), h12);
            h13 = m2_0.fmadd(p0_j1.fmadd(p0_j3, q0_j1.mul(q0_j3)), h13);
            h22 = m2_0.fmadd(p0_j2.fmadd(p0_j2, q0_j2.mul(q0_j2)), h22);
            h23 = m2_0.fmadd(p0_j2.fmadd(p0_j3, q0_j2.mul(q0_j3)), h23);
            h33 = m2_0.fmadd(p0_j3.fmadd(p0_j3, q0_j3.mul(q0_j3)), h33);

            let g0_0 = lp_a.fnmadd(p0_j0, lq_a.mul(q0_j0).neg());
            let g0_1 = lp_a.fnmadd(p0_j1, lq_a.mul(q0_j1).neg());
            let g0_2 = lp_a.fnmadd(p0_j2, lq_a.mul(q0_j2).neg());
            let g0_3 = lp_a.fnmadd(p0_j3, lq_a.mul(q0_j3).neg());

            // To-end flows & Jacobians (100% W-wide SIMD)
            let c1 = l6.fmadd(cos, l7.mul(sin).neg());
            let d1 = l6.fnmadd(sin, l7.mul(cos).neg());
            let p1_val = l4.fmadd(vb2, vab.mul(c1));
            let q1_val = vab.fmadd(d1, l5.mul(vb2).neg());
            let p1_j0 = va_b.mul(c1);
            let p1_j1 = vab.mul(d1);
            let p1_j2 = two_v.mul(l4).fmadd(va_b, va_a.mul(c1));
            let p1_j3 = p1_j1.neg();
            let q1_j0 = va_b.mul(d1);
            let q1_j1 = vab.mul(c1).neg();
            let q1_j2 = va_a.fmadd(d1, two_v.mul(l5).mul(va_b).neg());
            let q1_j3 = vab.mul(c1);

            let pow1 = p1_val.fmadd(p1_val, q1_val.mul(q1_val));
            let jac1_0 = two_v.mul(p1_val.fmadd(p1_j0, q1_val.mul(q1_j0)));
            let jac1_1 = two_v.mul(p1_val.fmadd(p1_j1, q1_val.mul(q1_j1)));
            let jac1_2 = two_v.mul(p1_val.fmadd(p1_j2, q1_val.mul(q1_j2)));
            let jac1_3 = two_v.mul(p1_val.fmadd(p1_j3, q1_val.mul(q1_j3)));

            let wp1 = two_v.mul(mu1).fmadd(p1_val, lp_b.neg());
            let wq1 = two_v.mul(mu1).fmadd(q1_val, lq_b.neg());
            let wc1 = wp1.fmadd(c1, wq1.mul(d1));
            let wa1 = wq1.fmadd(c1, wp1.mul(d1).neg());
            h22 = two_v.fmadd(wp1.fmadd(l4, wq1.mul(l5).neg()), h22);
            h23 = va_a.fmadd(wa1, h23);
            h02 = h02.add(wc1);
            h12 = va_a.fnmadd(wa1, h12);
            h33 = vab.fnmadd(wc1, h33);
            h03 = va_b.fmadd(wa1, h03);
            h13 = vab.fmadd(wc1, h13);
            h01 = va_b.fnmadd(wa1, h01);
            h11 = vab.fnmadd(wc1, h11);

            let m2_1 = two_v.mul(mu1);
            h00 = m2_1.fmadd(p1_j0.fmadd(p1_j0, q1_j0.mul(q1_j0)), h00);
            h01 = m2_1.fmadd(p1_j0.fmadd(p1_j1, q1_j0.mul(q1_j1)), h01);
            h02 = m2_1.fmadd(p1_j0.fmadd(p1_j2, q1_j0.mul(q1_j2)), h02);
            h03 = m2_1.fmadd(p1_j0.fmadd(p1_j3, q1_j0.mul(q1_j3)), h03);
            h11 = m2_1.fmadd(p1_j1.fmadd(p1_j1, q1_j1.mul(q1_j1)), h11);
            h12 = m2_1.fmadd(p1_j1.fmadd(p1_j2, q1_j1.mul(q1_j2)), h12);
            h13 = m2_1.fmadd(p1_j1.fmadd(p1_j3, q1_j1.mul(q1_j3)), h13);
            h22 = m2_1.fmadd(p1_j2.fmadd(p1_j2, q1_j2.mul(q1_j2)), h22);
            h23 = m2_1.fmadd(p1_j2.fmadd(p1_j3, q1_j2.mul(q1_j3)), h23);
            h33 = m2_1.fmadd(p1_j3.fmadd(p1_j3, q1_j3.mul(q1_j3)), h33);

            let g1_0 = lp_b.fnmadd(p1_j0, lq_b.mul(q1_j0).neg());
            let g1_1 = lp_b.fnmadd(p1_j1, lq_b.mul(q1_j1).neg());
            let g1_2 = lp_b.fnmadd(p1_j2, lq_b.mul(q1_j2).neg());
            let g1_3 = lp_b.fnmadd(p1_j3, lq_b.mul(q1_j3).neg());

            let stat_a0 = g0_0.add(g1_0).add(mu0.fmadd(jac0_0, mu1.mul(jac1_0)));
            let stat_a1 = g0_1.add(g1_1).add(mu0.fmadd(jac0_1, mu1.mul(jac1_1))).add(ang_mu_v);
            let stat_b0 = g0_2.add(g1_2).add(mu0.fmadd(jac0_2, mu1.mul(jac1_2)));
            let stat_b1 = g0_3.add(g1_3).add(mu0.fmadd(jac0_3, mu1.mul(jac1_3))).sub(ang_mu_v);

            let mut ra0 = g0_0.add(g1_0).neg();
            let mut ra1 = g0_1.add(g1_1).add(ang_base).neg();
            let mut rb0 = g0_2.add(g1_2).neg();
            let mut rb1 = ang_base.sub(g0_3.add(g1_3));

            if limit.is_finite() {
                let lim_v = Lane::<W>::splat(limit);
                let lim_sqrt = limit.sqrt();
                let m0 = lim_v.sub(pow0);
                let m1 = lim_v.sub(pow1);
                let mut s0 = Lane::<W>::zero(); let mut s1 = Lane::<W>::zero();
                let mut z0 = Lane::<W>::zero(); let mut z1 = Lane::<W>::zero();
                for l in 0..W {
                    if (lane_mask & (1u8 << l)) == 0 { continue; }
                    let p0l = pow0.0[l]; let p1l = pow1.0[l];
                    err[l] = max_nan(err[l], normal(p0l, f64::NEG_INFINITY, limit, mu0.0[l]));
                    if p0l > limit { err[l] = max_nan(err[l], p0l.sqrt() - lim_sqrt); }
                    err[l] = max_nan(err[l], normal(p1l, f64::NEG_INFINITY, limit, mu1.0[l]));
                    if p1l > limit { err[l] = max_nan(err[l], p1l.sqrt() - lim_sqrt); }
                    let push = self.lane_push[l];
                    let t_init = self.lane_target[l];
                    let ls = &mut self.path_lines[l][e];
                    if push > 0.0 {
                        ls[0].slack = m0.0[l].max(push);
                        ls[0].z = mu0.0[l].max(t_init / ls[0].slack);
                        ls[1].slack = m1.0[l].max(push);
                        ls[1].z = mu1.0[l].max(t_init / ls[1].slack);
                    }
                    ls[0].margin = m0.0[l]; ls[1].margin = m1.0[l];
                    s0.0[l] = ls[0].slack; s1.0[l] = ls[1].slack;
                    z0.0[l] = ls[0].z; z1.0[l] = ls[1].z;
                }
                let dual_scale = mu0.add(mu1).max_val(one_v);
                let cap_inv = one_v.div(t_cap_v.mul(dual_scale));
                let g00 = jac0_0.fmadd(jac0_0, jac0_1.fmadd(jac0_1, jac0_2.fmadd(jac0_2, jac0_3.mul(jac0_3))));
                let g11 = jac1_0.fmadd(jac1_0, jac1_1.fmadd(jac1_1, jac1_2.fmadd(jac1_2, jac1_3.mul(jac1_3))));
                let g01 = jac0_0.fmadd(jac1_0, jac0_1.fmadd(jac1_1, jac0_2.fmadd(jac1_2, jac0_3.mul(jac1_3))));
                let e_line = Lane::<W>::splat(THERMAL_PROX.min(1e-4 * limit)).div(dual_scale);
                let gprod = g00.mul(g11).sqrt();
                let mut cos_j_arr = [0.0f64; W];
                for l in 0..W {
                    let gp = gprod.0[l];
                    cos_j_arr[l] = if gp > 0.0 { (g01.0[l] / gp).clamp(-1.0, 1.0) } else { 0.0 };
                }
                let cos_j = Lane(cos_j_arr);
                let p00_t = g00.fmadd(cap_inv, e_line);
                let p11_t = g11.fmadd(cap_inv, e_line);
                let p01_t = t_couple.mul(g01.fmadd(cap_inv, cos_j.mul(e_line)));
                let d0_t = p00_t.fmadd(z0, s0);
                let d1_t = p11_t.fmadd(z1, s1);
                // Safe non-zero denominator for inactive lanes
                let d0_safe = Lane::blend(lane_mask, one_v, d0_t);
                let d1_safe = Lane::blend(lane_mask, one_v, d1_t);
                let c0_t = z0.div(d0_safe);
                let c1_t = z1.div(d1_safe);
                let rho_d = c0_t.mul(c1_t).fnmadd(p01_t.mul(p01_t), one_v);
                let inv_rho = one_v.div(Lane::blend(lane_mask, one_v, rho_d));

                for l in 0..W {
                    if (lane_mask & (1u8 << l)) == 0 { continue; }
                    self.thermal_step[l][e] = ThermalStep {
                        jac: [
                            [jac0_0.0[l], jac0_1.0[l], jac0_2.0[l], jac0_3.0[l]],
                            [jac1_0.0[l], jac1_1.0[l], jac1_2.0[l], jac1_3.0[l]],
                        ],
                        denom: [d0_t.0[l], d1_t.0[l]],
                        c: [c0_t.0[l], c1_t.0[l]],
                        p: [p00_t.0[l], p11_t.0[l], p01_t.0[l]],
                        inv_rho: inv_rho.0[l],
                    };
                }

                let q0_t = z0.mul(m0).neg().div(d0_safe);
                let q1_t = z1.mul(m1).neg().div(d1_safe);
                let base0 = c0_t.mul(p01_t).fnmadd(q1_t, q0_t).fmadd(inv_rho, z0);
                let base1 = c1_t.mul(p01_t).fnmadd(q0_t, q1_t).fmadd(inv_rho, z1);
                let w00 = c0_t.mul(inv_rho);
                let w11 = c1_t.mul(inv_rho);
                let w01 = c0_t.mul(c1_t).mul(p01_t).mul(inv_rho).neg();

                ra0 = base0.fnmadd(jac0_0, base1.fnmadd(jac1_0, ra0));
                ra1 = base0.fnmadd(jac0_1, base1.fnmadd(jac1_1, ra1));
                rb0 = base0.fnmadd(jac0_2, base1.fnmadd(jac1_2, rb0));
                rb1 = base0.fnmadd(jac0_3, base1.fnmadd(jac1_3, rb1));

                let wj0_0 = w00.fmadd(jac0_0, w01.mul(jac1_0)); let wj1_0 = w01.fmadd(jac0_0, w11.mul(jac1_0));
                let wj0_1 = w00.fmadd(jac0_1, w01.mul(jac1_1)); let wj1_1 = w01.fmadd(jac0_1, w11.mul(jac1_1));
                let wj0_2 = w00.fmadd(jac0_2, w01.mul(jac1_2)); let wj1_2 = w01.fmadd(jac0_2, w11.mul(jac1_2));
                let wj0_3 = w00.fmadd(jac0_3, w01.mul(jac1_3)); let wj1_3 = w01.fmadd(jac0_3, w11.mul(jac1_3));

                h00 = wj0_0.fmadd(jac0_0, wj1_0.fmadd(jac1_0, h00));
                h01 = wj0_0.fmadd(jac0_1, wj1_0.fmadd(jac1_1, h01));
                h02 = wj0_0.fmadd(jac0_2, wj1_0.fmadd(jac1_2, h02));
                h03 = wj0_0.fmadd(jac0_3, wj1_0.fmadd(jac1_3, h03));
                h11 = wj0_1.fmadd(jac0_1, wj1_1.fmadd(jac1_1, h11));
                h12 = wj0_1.fmadd(jac0_2, wj1_1.fmadd(jac1_2, h12));
                h13 = wj0_1.fmadd(jac0_3, wj1_1.fmadd(jac1_3, h13));
                h22 = wj0_2.fmadd(jac0_2, wj1_2.fmadd(jac1_2, h22));
                h23 = wj0_2.fmadd(jac0_3, wj1_2.fmadd(jac1_3, h23));
                h33 = wj0_3.fmadd(jac0_3, wj1_3.fmadd(jac1_3, h33));
            } else {
                for l in 0..W {
                    if (lane_mask & (1u8 << l)) == 0 { continue; }
                    err[l] = max_nan(err[l], normal(pow0.0[l], f64::NEG_INFINITY, limit, mu0.0[l]));
                    err[l] = max_nan(err[l], normal(pow1.0[l], f64::NEG_INFINITY, limit, mu1.0[l]));
                }
            }

            // Mask out inactive / outaged lanes (branchless!) only on the <= W outaged edges
            let mz = |v: Lane<W>| if need_mask { Lane::maskz(lane_mask, v) } else { v };
            let _ = neg_one_v;

            for l in 0..W {
                if (lane_mask & (1u8 << l)) == 0 { continue; }
                self.stationarity[l][a][0] += stat_a0.0[l];
                self.stationarity[l][a][1] += stat_a1.0[l];
                self.stationarity[l][b][0] += stat_b0.0[l];
                self.stationarity[l][b][1] += stat_b1.0[l];
            }

            self.rhs[a][0] = self.rhs[a][0].add(mz(ra0));
            self.rhs[a][1] = self.rhs[a][1].add(mz(ra1));
            self.rhs[a][2] = self.rhs[a][2].add(mz(p0_val));
            self.rhs[a][3] = self.rhs[a][3].add(mz(q0_val));
            self.rhs[b][0] = self.rhs[b][0].add(mz(rb0));
            self.rhs[b][1] = self.rhs[b][1].add(mz(rb1));
            self.rhs[b][2] = self.rhs[b][2].add(mz(p1_val));
            self.rhs[b][3] = self.rhs[b][3].add(mz(q1_val));

            let da00 = mz(h00); let da01 = mz(h01); let da11 = mz(h11.add(ang_slope));
            let da02 = mz(p0_j0.neg()); let da12 = mz(p0_j1.neg());
            let da03 = mz(q0_j0.neg()); let da13 = mz(q0_j1.neg());
            {
                let da = &mut self.orig_diag[a];
                da[0][0] = da[0][0].add(da00); da[0][1] = da[0][1].add(da01); da[1][0] = da[1][0].add(da01); da[1][1] = da[1][1].add(da11);
                da[0][2] = da[0][2].add(da02); da[2][0] = da[2][0].add(da02); da[1][2] = da[1][2].add(da12); da[2][1] = da[2][1].add(da12);
                da[0][3] = da[0][3].add(da03); da[3][0] = da[3][0].add(da03); da[1][3] = da[1][3].add(da13); da[3][1] = da[3][1].add(da13);
            }
            let db00 = mz(h22); let db01 = mz(h23); let db11 = mz(h33.add(ang_slope));
            let db02 = mz(p1_j2.neg()); let db12 = mz(p1_j3.neg());
            let db03 = mz(q1_j2.neg()); let db13 = mz(q1_j3.neg());
            {
                let db = &mut self.orig_diag[b];
                db[0][0] = db[0][0].add(db00); db[0][1] = db[0][1].add(db01); db[1][0] = db[1][0].add(db01); db[1][1] = db[1][1].add(db11);
                db[0][2] = db[0][2].add(db02); db[2][0] = db[2][0].add(db02); db[1][2] = db[1][2].add(db12); db[2][1] = db[2][1].add(db12);
                db[0][3] = db[0][3].add(db03); db[3][0] = db[3][0].add(db03); db[1][3] = db[1][3].add(db13); db[3][1] = db[3][1].add(db13);
            }

            let oe = sym.branch_orig[e] as usize;
            let dst_c = &mut self.orig_off[oe];
            if sym.branch_flip[e] == 0 {
                dst_c[0][0] = dst_c[0][0].add(mz(h02)); dst_c[0][1] = dst_c[0][1].add(mz(h12));
                dst_c[1][0] = dst_c[1][0].add(mz(h03)); dst_c[1][1] = dst_c[1][1].add(mz(h13.sub(ang_slope)));
                dst_c[0][2] = dst_c[0][2].sub(mz(p0_j2)); dst_c[0][3] = dst_c[0][3].sub(mz(q0_j2));
                dst_c[1][2] = dst_c[1][2].sub(mz(p0_j3)); dst_c[1][3] = dst_c[1][3].sub(mz(q0_j3));
                dst_c[2][0] = dst_c[2][0].sub(mz(p1_j0)); dst_c[2][1] = dst_c[2][1].sub(mz(p1_j1));
                dst_c[3][0] = dst_c[3][0].sub(mz(q1_j0)); dst_c[3][1] = dst_c[3][1].sub(mz(q1_j1));
            } else {
                dst_c[0][0] = dst_c[0][0].add(mz(h02)); dst_c[0][1] = dst_c[0][1].add(mz(h03));
                dst_c[1][0] = dst_c[1][0].add(mz(h12)); dst_c[1][1] = dst_c[1][1].add(mz(h13.sub(ang_slope)));
                dst_c[0][2] = dst_c[0][2].sub(mz(p1_j0)); dst_c[0][3] = dst_c[0][3].sub(mz(q1_j0));
                dst_c[1][2] = dst_c[1][2].sub(mz(p1_j1)); dst_c[1][3] = dst_c[1][3].sub(mz(q1_j1));
                dst_c[2][0] = dst_c[2][0].sub(mz(p0_j2)); dst_c[2][1] = dst_c[2][1].sub(mz(p0_j3));
                dst_c[3][0] = dst_c[3][0].sub(mz(q0_j2)); dst_c[3][1] = dst_c[3][1].sub(mz(q0_j3));
            }
        }

        for i in 0..n {
            for l in 0..W {
                if !self.lane_active[l] { continue; }
                let st_max = max_nan(self.stationarity[l][i][0].abs(), self.stationarity[l][i][1].abs());
                err[l] = max_nan(err[l], st_max);
                res[l] = max_nan(res[l], st_max);
                self.rhs[i][2].0[l] = -self.rhs[i][2].0[l];
                self.rhs[i][3].0[l] = -self.rhs[i][3].0[l];
            }
        }
        for g in 0..model.gen.len() {
            let spec = model.gen[g];
            let i = spec[0] as usize;
            for l in 0..W {
                if !self.lane_active[l] { continue; }
                let x = self.gen[l][g];
                let push = self.lane_push[l];
                let target_init = self.lane_target[l];
                let reg = self.lane_reg[l];
                for u in 0..2 {
                    let lo = spec[1 + 2 * u]; let hi = spec[2 + 2 * u];
                    let bound = self.path_gens[l][g][u].linearize(x[u], lo, hi, x[u + 2], push, target_init, 0.0);
                    let (c2, c1) = if u == 0 { (2.0 * spec[5], spec[6]) } else { (0.0, 0.0) };
                    let grad = c2 * x[u] + c1 + self.bus[l][i][2 + u];
                    let gstat = (grad + x[u + 2]).abs();
                    err[l] = max_nan(err[l], max_nan(normal(x[u], lo, hi, x[u + 2]), gstat));
                    res[l] = max_nan(res[l], gstat);
                    let inv = (c2 + reg + bound.slope).recip();
                    let r = -(grad + bound.base) * inv;
                    self.gen_step[l][g][u] = GeneratorStep { r, inv, bound };
                    self.rhs[i][u + 2].0[l] += x[u];
                    self.orig_diag[i][u + 2][u + 2].0[l] -= inv;
                }
            }
        }
        for i in 0..n {
            for l in 0..W {
                if !self.lane_active[l] { continue; }
                let r2 = self.rhs[i][2].0[l];
                let r3 = self.rhs[i][3].0[l];
                let pb_max = max_nan(r2.abs(), r3.abs());
                err[l] = max_nan(err[l], pb_max);
                res[l] = max_nan(res[l], pb_max);
                self.rhs[i][2].0[l] = -r2;
                self.rhs[i][3].0[l] = -r3;
            }
        }
        for g in 0..model.gen.len() {
            let i = model.gen[g][0] as usize;
            for l in 0..W {
                if !self.lane_active[l] { continue; }
                self.rhs[i][2].0[l] -= self.gen_step[l][g][0].r;
                self.rhs[i][3].0[l] -= self.gen_step[l][g][1].r;
            }
        }
        (err, angv, res)
    }

    /// Pure W-wide SIMD supernodal factorization + forward/backward solve across W contingencies!
    fn factor_and_solve_affine_w(&mut self, sym: &SymbolicPlan) -> u8 {
        #[cfg(target_arch = "x86_64")]
        match detect_simd_tier() {
            SIMD_AVX512 => return unsafe { self.factor_and_solve_affine_w_avx512(sym) },
            SIMD_AVX2 => return unsafe { self.factor_and_solve_affine_w_avx2(sym) },
            _ => {}
        }
        self.factor_and_solve_affine_w_impl::<SIMD_SCALAR>(sym)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
    unsafe fn factor_and_solve_affine_w_avx512(&mut self, sym: &SymbolicPlan) -> u8 {
        self.factor_and_solve_affine_w_impl::<SIMD_AVX512>(sym)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn factor_and_solve_affine_w_avx2(&mut self, sym: &SymbolicPlan) -> u8 {
        self.factor_and_solve_affine_w_impl::<SIMD_AVX2>(sym)
    }

    #[inline(always)]
    fn factor_and_solve_affine_w_impl<const TIER: u8>(&mut self, sym: &SymbolicPlan) -> u8 {
        let n = sym.n;
        let m_uniq = sym.orig_u.len();
        self.rhs_orig.copy_from_slice(&self.rhs);

        let mut md = Lane::<W>::zero();
        for k in 0..n {
            let d = &self.orig_diag[k];
            md = md
                .max_val(d[0][0].abs())
                .max_val(d[1][1].abs())
                .max_val(d[2][2].abs())
                .max_val(d[3][3].abs());
        }
        let mut any_eq = false;
        for l in 0..W {
            self.lane_max_diag[l] = md.0[l];
            let eq = self.lane_active[l] && (md.0[l] > 1e7 || self.lane_tcap[l] < THERMAL_HESS_CAP);
            self.lane_equil[l] = eq;
            any_eq |= eq;
        }

        for blk in &mut self.blocks { *blk = zero_mw::<W>(); }

        if !any_eq {
            for k in 0..n { self.blocks[sym.col_diag[k] as usize] = self.orig_diag[k]; }
            for idx in 0..m_uniq { self.blocks[sym.orig_edge_blk[idx] as usize] = self.orig_off[idx]; }
        } else {
            for k in 0..n {
                let d = &self.orig_diag[k];
                let mut w = zero_vw::<W>();
                for r in 0..4 {
                    w[r] = d[r][0].abs().max_val(d[r][1].abs()).max_val(d[r][2].abs()).max_val(d[r][3].abs());
                }
                self.work[k] = w;
            }
            for idx in 0..m_uniq {
                let u = sym.orig_u[idx] as usize;
                let v = sym.orig_v[idx] as usize;
                let a = &self.orig_off[idx];
                for r in 0..4 {
                    for s in 0..4 {
                        let av = a[r][s].abs();
                        self.work[v][r] = self.work[v][r].max_val(av);
                        self.work[u][s] = self.work[u][s].max_val(av);
                    }
                }
            }
            for i in 0..n {
                for j in 0..4 {
                    let mut sc = [1.0f64; W];
                    for l in 0..W {
                        if self.lane_equil[l] {
                            let v = self.work[i][j].0[l];
                            if v > 0.0 { sc[l] = v.sqrt().recip(); }
                        }
                    }
                    let sl = Lane(sc);
                    self.scale[i][j] = sl;
                    self.rhs[i][j] = self.rhs[i][j].mul(sl);
                }
            }
            for k in 0..n {
                let dk = self.scale[k]; let d = &self.orig_diag[k];
                let dst = &mut self.blocks[sym.col_diag[k] as usize];
                for r in 0..4 {
                    let dkr = dk[r];
                    for s in 0..4 { dst[r][s] = d[r][s].mul(dkr.mul(dk[s])); }
                }
            }
            for idx in 0..m_uniq {
                let du = self.scale[sym.orig_u[idx] as usize];
                let dv = self.scale[sym.orig_v[idx] as usize];
                let a = &self.orig_off[idx];
                let dst = &mut self.blocks[sym.orig_edge_blk[idx] as usize];
                for r in 0..4 {
                    let dvr = dv[r];
                    for s in 0..4 { dst[r][s] = a[r][s].mul(dvr.mul(du[s])); }
                }
            }
        }

        // Pure W-wide SIMD supernodal LDL^T factorization!
        let mut ok_mask: u8 = if W == 8 { 0xFF } else { (1u8 << W) - 1 };
        for sn in &sym.supernodes {
            let k0 = sn.k0 as usize; let w = sn.width as usize; let r = sn.row_len as usize;
            let r_start = sn.row_start as usize; let u_start = sn.upd_start as usize;
            for j_sn in 0..w {
                let k = k0 + j_sn;
                let diag = sym.col_diag[k] as usize;
                let (inv, ok_k) = inverse_4x4_w(self.blocks[diag]);
                ok_mask &= ok_k;
                self.blocks[diag] = inv;
                let xk = mul_mv_w(&inv, self.rhs[k]);
                self.rhs[k] = xk;
                let rem_in = w - 1 - j_sn;
                let total_d = rem_in + r;
                if total_d == 0 { continue; }
                for p in 0..rem_in {
                    let a = self.blocks[diag + 1 + p];
                    sub_mv_w(&mut self.rhs[k + 1 + p], &a, xk);
                    let l = mul_4x4_w(&a, &inv);
                    self.l_buf[p] = l;
                    self.a_buf[p] = a;
                    self.blocks[diag + 1 + p] = l;
                }
                for p in 0..r {
                    let a = self.blocks[diag + 1 + rem_in + p];
                    let row = sym.sn_rows[r_start + p] as usize;
                    sub_mv_w(&mut self.rhs[row], &a, xk);
                    let l = mul_4x4_w(&a, &inv);
                    self.l_buf[rem_in + p] = l;
                    self.a_buf[rem_in + p] = a;
                    self.blocks[diag + 1 + rem_in + p] = l;
                }
                for q in 0..rem_in {
                    let t_diag = sym.col_diag[k + 1 + q] as usize;
                    let aq = &self.a_buf[q];
                    sub_mm_t_w::<W, TIER>(&mut self.blocks[t_diag], &self.l_buf[q], aq);
                    let mut dst_blk = t_diag + 1;
                    for p in (q + 1)..total_d {
                        sub_mm_t_w::<W, TIER>(&mut self.blocks[dst_blk], &self.l_buf[p], aq);
                        dst_blk += 1;
                    }
                }
                if r > 0 {
                    let mut pos = u_start;
                    for p in 0..r {
                        let lp = &self.l_buf[rem_in + p];
                        for q in 0..=p {
                            let dst_i = sym.sn_upd[pos] as usize; pos += 1;
                            sub_mm_t_w::<W, TIER>(&mut self.blocks[dst_i], lp, &self.a_buf[rem_in + q]);
                        }
                    }
                }
            }
        }

        // Backward substitution L^T x = y
        for k in (0..n).rev() {
            let diag = sym.col_diag[k] as usize;
            let rs = sym.col_row_ptr[k] as usize;
            let re = sym.col_row_ptr[k + 1] as usize;
            let mut v = self.rhs[k];
            for p in 0..(re - rs) {
                let row = sym.row_idx[rs + p] as usize;
                sub_mtv_w(&mut v, &self.blocks[diag + 1 + p], self.rhs[row]);
            }
            self.rhs[k] = v;
        }
        if any_eq {
            for k in 0..n {
                for j in 0..4 { self.rhs[k][j] = self.rhs[k][j].mul(self.scale[k][j]); }
            }
        }
        ok_mask
    }

    fn solve_with_factors_w(&self, sym: &SymbolicPlan, y: &mut [VW<W>], any_eq: bool) {
        #[cfg(target_arch = "x86_64")]
        match detect_simd_tier() {
            SIMD_AVX512 => { unsafe { self.solve_with_factors_w_avx512(sym, y, any_eq); } return; }
            SIMD_AVX2 => { unsafe { self.solve_with_factors_w_avx2(sym, y, any_eq); } return; }
            _ => {}
        }
        self.solve_with_factors_w_impl(sym, y, any_eq);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx2,fma")]
    unsafe fn solve_with_factors_w_avx512(&self, sym: &SymbolicPlan, y: &mut [VW<W>], any_eq: bool) {
        self.solve_with_factors_w_impl(sym, y, any_eq);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn solve_with_factors_w_avx2(&self, sym: &SymbolicPlan, y: &mut [VW<W>], any_eq: bool) {
        self.solve_with_factors_w_impl(sym, y, any_eq);
    }

    #[inline(always)]
    fn solve_with_factors_w_impl(&self, sym: &SymbolicPlan, y: &mut [VW<W>], any_eq: bool) {
        let n = sym.n;
        if any_eq {
            for i in 0..n { for j in 0..4 { y[i][j] = y[i][j].mul(self.scale[i][j]); } }
        }
        for k in 0..n {
            let yk = y[k];
            let diag = sym.col_diag[k] as usize;
            let rs = sym.col_row_ptr[k] as usize;
            let re = sym.col_row_ptr[k + 1] as usize;
            for p in 0..(re - rs) {
                let row = sym.row_idx[rs + p] as usize;
                sub_mv_w(&mut y[row], &self.blocks[diag + 1 + p], yk);
            }
            y[k] = mul_mv_w(&self.blocks[diag], yk);
        }
        for k in (0..n).rev() {
            let diag = sym.col_diag[k] as usize;
            let rs = sym.col_row_ptr[k] as usize;
            let re = sym.col_row_ptr[k + 1] as usize;
            let mut v = y[k];
            for p in 0..(re - rs) {
                let row = sym.row_idx[rs + p] as usize;
                sub_mtv_w(&mut v, &self.blocks[diag + 1 + p], y[row]);
            }
            y[k] = v;
        }
        if any_eq {
            for i in 0..n { for j in 0..4 { y[i][j] = y[i][j].mul(self.scale[i][j]); } }
        }
    }

    fn residual_w(&self, sym: &SymbolicPlan, x: &[VW<W>], b: &[VW<W>], out: &mut [VW<W>]) -> ([f64; W], [f64; W]) {
        let n = sym.n;
        for k in 0..n {
            let mut v = b[k];
            sub_mv_w(&mut v, &self.orig_diag[k], x[k]);
            out[k] = v;
        }
        for idx in 0..sym.orig_u.len() {
            let u = sym.orig_u[idx] as usize;
            let v = sym.orig_v[idx] as usize;
            let a = &self.orig_off[idx];
            sub_mv_w(&mut out[v], a, x[u]);
            sub_mtv_w(&mut out[u], a, x[v]);
        }
        let mut rmax = [0.0f64; W];
        let mut bmax = [0.0f64; W];
        for i in 0..n {
            for j in 0..4 {
                for l in 0..W {
                    rmax[l] = max_nan(rmax[l], out[i][j].0[l].abs());
                    bmax[l] = max_nan(bmax[l], b[i][j].0[l].abs());
                }
            }
        }
        (rmax, bmax)
    }

    fn refine_solution_w(&mut self, sym: &SymbolicPlan, x: &mut [VW<W>], b_full: &[VW<W>], err: &[f64; W], need_mask: u8, any_eq: bool) -> [f64; W] {
        let n = sym.n;
        let mut work = std::mem::take(&mut self.work);
        let (mut best_r, bmax) = self.residual_w(sym, x, b_full, &mut work);
        let mut thresh = [0.0f64; W];
        for l in 0..W {
            thresh[l] = (if err[l] < 1e-4 { 1e-9 } else { 1e-7 }) * (1.0 + bmax[l]);
        }
        for _ in 0..2 {
            let mut active_ref = 0u8;
            for l in 0..W {
                if (need_mask & (1u8 << l)) != 0 && best_r[l] > thresh[l] && best_r[l].is_finite() {
                    active_ref |= 1u8 << l;
                }
            }
            if active_ref == 0 { break; }
            self.solve_with_factors_w(sym, &mut work, any_eq);
            for i in 0..n {
                for j in 0..4 { self.cand[i][j] = x[i][j].add(work[i][j]); }
            }
            let (new_r, _) = self.residual_w(sym, &self.cand, b_full, &mut work);
            let mut improved = 0u8;
            for l in 0..W {
                if (active_ref & (1u8 << l)) != 0 && new_r[l] < best_r[l] {
                    improved |= 1u8 << l;
                    best_r[l] = new_r[l];
                }
            }
            if improved == 0 { break; }
            for i in 0..n {
                for j in 0..4 {
                    x[i][j] = Lane::blend(improved, x[i][j], self.cand[i][j]);
                }
            }
        }
        self.work = work;
        best_r
    }

    fn eval_directions_lane(
        &mut self,
        l: usize,
        model: &SharedModel,
        use_try: bool,
        frac: f64,
    ) -> [f64; 2] {
        let mut step = [1.0, 1.0];
        let outage = self.lane_outage[l];
        let dx_ref = if use_try { &self.dx_try } else { &self.dx_cur };
        let tb = if use_try { &self.tau_box_try[l] } else { &self.tau_box[l] };
        let tg = if use_try { &self.tau_gen_try[l] } else { &self.tau_gen[l] };
        let tl = if use_try { &self.tau_line_try[l] } else { &self.tau_line[l] };
        let ta = if use_try { &self.tau_ang_try[l] } else { &self.tau_ang[l] };
        let gdb = if use_try { &self.gen_db_try[l] } else { &self.gen_db[l] };

        for (i, pairs) in self.path_boxes[l].iter_mut().enumerate() {
            for j in 0..2 {
                if pairs[j].hi.slack > 0.0 {
                    let d = dx_ref[i][j].0[l];
                    pairs[j].lo.direction(-d, tb[i][j][0], frac, &mut step);
                    pairs[j].hi.direction(d, tb[i][j][1], frac, &mut step);
                }
            }
        }
        for (g, pairs) in self.path_gens[l].iter_mut().enumerate() {
            let i = model.gen_bus[g] as usize;
            for j in 0..2 {
                if pairs[j].hi.slack > 0.0 {
                    let s = self.gen_step[l][g][j];
                    let d = (s.r - s.inv * gdb[g][j]) - s.inv * dx_ref[i][j + 2].0[l];
                    pairs[j].lo.direction(-d, tg[g][j][0], frac, &mut step);
                    pairs[j].hi.direction(d, tg[g][j][1], frac, &mut step);
                }
            }
        }
        for (e, pair) in self.path_lines[l].iter_mut().enumerate() {
            if e == outage || model.line_has_rate[e] == 0 { continue; }
            let [a, b] = model.ends[e];
            let dx_ab = [dx_ref[a][0].0[l], dx_ref[a][1].0[l], dx_ref[b][0].0[l], dx_ref[b][1].0[l]];
            let ts = self.thermal_step[l][e];
            let jdx0 = dot4(ts.jac[0], dx_ab);
            let jdx1 = dot4(ts.jac[1], dx_ab);
            let q0 = (tl[e][0] - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
            let q1 = (tl[e][1] - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
            let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
            let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
            pair[0].ds = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
            pair[1].ds = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
            pair[0].dz = dz0; pair[1].dz = dz1;
            for j in 0..2 {
                if pair[j].ds < 0.0 { step[0] = step[0].min(-frac * pair[j].slack / pair[j].ds); }
                if pair[j].dz < 0.0 { step[1] = step[1].min(-frac * pair[j].z / pair[j].dz); }
            }
        }
        for (e, (_row, pair)) in self.angles[l].iter_mut().enumerate() {
            if e == outage { continue; }
            if pair.hi.slack > 0.0 {
                let [a, b] = model.ends[e];
                let d = dx_ref[a][1].0[l] - dx_ref[b][1].0[l];
                pair.lo.direction(-d, ta[e][0], frac, &mut step);
                pair.hi.direction(d, ta[e][1], frac, &mut step);
            }
        }
        step
    }

    /// Wavefront SIMD-W warm-start driver across an atomic queue of contingencies!
    /// Uses early straggler ejection + immediate tail-escape to scalar (no barrier!).
    fn run_wavefront(
        &mut self,
        scalar: &mut WorkerCtx,
        model: &SharedModel,
        load: &[[f64; 2]],
        anchor_bus: &[[f64; 6]],
        anchor_gen: &[V],
        anchor_th_orig: &[[f64; 2]],
        anchor_ang_orig: &[f64],
        cuts: &[usize],
        next_job: &AtomicUsize,
        fallback_queue: &Mutex<VecDeque<(usize, bool)>>,
        method_code_simd: u8,
        out_ok: *mut u8,
        out_method: *mut u8,
        out_iters: *mut i32,
        out_kkt: *mut f64,
        out_bus: *mut [f64; 6],
        out_gen: *mut V,
        out_th: *mut [f64; 2],
        out_ang: *mut f64,
    ) {
        let sym = &model.sym;
        let n = sym.n;
        let ng = model.gen.len();
        let m = model.ends.len();
        let k_total = cuts.len();
        let warm_push = if model.shifted { 0.2 } else { 0.01 };

        self.lane_active = [false; W];

        loop {
            // 1. Refill any empty lanes from the atomic work queue
            for l in 0..W {
                if !self.lane_active[l] {
                    let ji = next_job.fetch_add(1, Ordering::Relaxed);
                    if ji < k_total {
                        let outage = model.inv_branch_perm[cuts[ji]];
                        self.load_lane_from_anchor(
                            l, ji, outage, model, anchor_bus, anchor_gen, anchor_th_orig, anchor_ang_orig,
                        );
                    }
                }
            }
            let active_cnt: usize = self.lane_active.iter().filter(|&&a| a).count();
            if active_cnt == 0 { break; }

            // Immediate tail-escape: when queue is drained and only 1 lane remains on medium/large grids,
            // drop it straight to scalar so no core carries empty SIMD lanes!
            if active_cnt == 1 && next_job.load(Ordering::Relaxed) >= k_total && n >= 400 {
                let mut q = fallback_queue.lock().unwrap();
                for l in 0..W {
                    if self.lane_active[l] {
                        q.push_back((self.lane_job[l], false));
                        self.lane_active[l] = false;
                    }
                }
                break;
            }

            // 2. Assemble all active lanes (100% W-wide SIMD branch kernel!)
            let (err, angv, _res) = self.assemble_affine_w(model, load);

            // 3. Check convergence / failure / straggler ejection per lane
            let mut any_left = false;
            for l in 0..W {
                if !self.lane_active[l] { continue; }
                let ji = self.lane_job[l];
                let outage = self.lane_outage[l];
                if !err[l].is_finite() || !angv[l].is_finite() || err[l] > 1e8 {
                    fallback_queue.lock().unwrap().push_back((ji, true));
                    self.lane_active[l] = false;
                    continue;
                }
                self.lane_err_hist[l].push(err[l]);
                if err[l] < 1e-6 && angv[l] == 0.0 {
                    // Converged! Copy to scalar WorkerCtx for exact post-convergence saddle & high_lam check
                    scalar.bus.copy_from_slice(&self.bus[l]);
                    scalar.gen.copy_from_slice(&self.gen[l]);
                    scalar.thermal_sorted.copy_from_slice(&self.thermal_sorted[l]);
                    for e in 0..m {
                        scalar.angles[e] = (self.angles[l][e].0, Pair::default());
                        scalar.snap_ang[e] = self.snap_ang[l][e];
                    }
                    scalar.snap_bus.copy_from_slice(&self.snap_bus[l]);
                    scalar.snap_gen.copy_from_slice(&self.snap_gen[l]);
                    scalar.snap_th.copy_from_slice(&self.snap_th[l]);

                    let (k2, err2) = scalar.post_saddle_check(
                        model, load, 64, 1e-6, 1e-6, warm_push, outage, self.lane_k[l] as i32, err[l],
                    );
                    let (k3, err3, rec) = scalar.post_high_lam_recenter(model, load, outage, k2, err2);
                    unsafe {
                        *out_ok.add(ji) = 1;
                        *out_method.add(ji) = if rec { 6 } else { method_code_simd };
                        *out_iters.add(ji) = k3;
                        *out_kkt.add(ji) = err3;
                        if !out_bus.is_null() {
                            scalar.write_solution_out(
                                model,
                                outage,
                                slice::from_raw_parts_mut(out_bus.add(ji * n), n),
                                slice::from_raw_parts_mut(out_gen.add(ji * ng), ng),
                                slice::from_raw_parts_mut(out_th.add(ji * m), m),
                                slice::from_raw_parts_mut(out_ang.add(ji * m), m),
                            );
                        }
                    }
                    self.lane_active[l] = false;
                    continue;
                }
                // Early straggler ejection: only eject stalled/diverging lanes (err > 1e-2 after k >= 24),
                // never ejecting a lane that is already in quadratic polish (err <= 1e-2)!
                if self.lane_k[l] >= 64 || (self.lane_k[l] >= 24 && err[l] > 1e-2) {
                    let skip_w = self.lane_k[l] >= 64;
                    fallback_queue.lock().unwrap().push_back((ji, skip_w));
                    self.lane_active[l] = false;
                    continue;
                }
                // Check windowed saddle/inertia trigger: hand off stalled lanes to scalar inertia solver
                let eh_len = self.lane_err_hist[l].len();
                let mut need_inertia = false;
                if eh_len >= 2 && eh_len <= 4 && err[l] > 200.0 * self.lane_err_hist[l][0] {
                    need_inertia = true;
                } else if eh_len >= 15 {
                    if err[l] > 0.65 * self.lane_err_hist[l][eh_len - 15] {
                        self.lane_stall[l] += 1;
                        if self.lane_stall[l] >= 7 { need_inertia = true; }
                    } else { self.lane_stall[l] = 0; }
                }
                if need_inertia {
                    fallback_queue.lock().unwrap().push_back((ji, false));
                    self.lane_active[l] = false;
                    continue;
                }
                any_left = true;
            }
            if !any_left { continue; }

            // 4. Pure W-wide SIMD supernodal factorization + affine solve
            let ok_mask = self.factor_and_solve_affine_w(sym);
            let any_eq = self.lane_equil.iter().any(|&e| e);
            for l in 0..W {
                if !self.lane_active[l] { continue; }
                let mut fin = (ok_mask & (1u8 << l)) != 0;
                if fin {
                    for i in 0..n {
                        for j in 0..4 {
                            if !self.rhs[i][j].0[l].is_finite() { fin = false; break; }
                        }
                        if !fin { break; }
                    }
                }
                if !fin {
                    fallback_queue.lock().unwrap().push_back((self.lane_job[l], false));
                    self.lane_active[l] = false;
                }
            }
            if !self.lane_active.iter().any(|&a| a) { continue; }

            // 5. Mehrotra predictor + corrector + Gondzio MCC (batched SIMD backsolves!)
            self.dx_cur.copy_from_slice(&self.rhs);

            let mut tau_base = [1e-13f64; W];
            let mut w_me = [0.0f64; W];
            let mut tau_cap = [0.0f64; W];

            for blk in &mut self.rhs_cor { *blk = zero_vw::<W>(); }

            for l in 0..W {
                if !self.lane_active[l] { continue; }
                let outage = self.lane_outage[l];
                let mut aff_step = [1.0f64, 1.0];
                let mut p00 = 0.0f64; let mut p10 = 0.0f64;
                let mut p01 = 0.0f64; let mut p11 = 0.0f64;
                let mut count = 0usize;
                for (i, pairs) in self.path_boxes[l].iter_mut().enumerate() {
                    for j in 0..2 {
                        if pairs[j].hi.slack > 0.0 {
                            let d = self.dx_cur[i][j].0[l];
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
                for (g, pairs) in self.path_gens[l].iter_mut().enumerate() {
                    let i = model.gen_bus[g] as usize;
                    for j in 0..2 {
                        if pairs[j].hi.slack > 0.0 {
                            let s = self.gen_step[l][g][j];
                            let d = s.r - s.inv * self.dx_cur[i][j + 2].0[l];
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
                for (e, pair) in self.path_lines[l].iter_mut().enumerate() {
                    if e == outage || model.line_has_rate[e] == 0 { continue; }
                    let [a, b] = model.ends[e];
                    let dx_ab = [self.dx_cur[a][0].0[l], self.dx_cur[a][1].0[l], self.dx_cur[b][0].0[l], self.dx_cur[b][1].0[l]];
                    let ts = self.thermal_step[l][e];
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
                    if ds0 < 0.0 { aff_step[0] = aff_step[0].min(-pair[0].slack / ds0); }
                    if dz0 < 0.0 { aff_step[1] = aff_step[1].min(-pair[0].z / dz0); }
                    if ds1 < 0.0 { aff_step[0] = aff_step[0].min(-pair[1].slack / ds1); }
                    if dz1 < 0.0 { aff_step[1] = aff_step[1].min(-pair[1].z / dz1); }
                    p00 += pair[0].slack * pair[0].z + pair[1].slack * pair[1].z;
                    p10 += pair[0].z * ds0 + pair[1].z * ds1;
                    p01 += pair[0].slack * dz0 + pair[1].slack * dz1;
                    p11 += ds0 * dz0 + ds1 * dz1;
                    count += 2;
                }
                for (e, (row, pair)) in self.angles[l].iter_mut().enumerate() {
                    if e == outage { continue; }
                    if pair.hi.slack > 0.0 {
                        let [a, b] = model.ends[e];
                        let d = self.dx_cur[a][1].0[l] - self.dx_cur[b][1].0[l];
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
                let (ap_aff, ad_aff) = (aff_step[0], aff_step[1]);
                let prod_aff = (p00 + ap_aff * p10 + ad_aff * p01 + ap_aff * ad_aff * p11).max(0.0);
                let mu = (p00 / (count.max(1) as f64)).max(1e-13);
                let mu_aff = (prod_aff / (count.max(1) as f64)).max(0.0);
                let ratio = (mu_aff / mu).clamp(0.0, 1.0);
                let barrier_floor = err[l] > 5e-2 && mu < 1e-4 * err[l].min(10.0);
                let sigma_min = if barrier_floor { 0.25 } else if err[l] > 5e-2 && mu < 1e-2 { 0.05 } else { 1e-4 };
                let sigma_max = if barrier_floor { 0.85 } else { 0.70 };
                let sigma = (ratio * ratio * ratio).clamp(sigma_min, sigma_max);
                let tb = (sigma * mu).max(1e-13);
                let aff_prod = ap_aff * ad_aff;
                let wm = if barrier_floor { (aff_prod * 1.5).min(0.8) } else { (aff_prod * 2.5).min(1.0) };
                let tc = 8.0 * tb.max(mu);
                tau_base[l] = tb; w_me[l] = wm; tau_cap[l] = tc;

                self.gen_db[l].fill([0.0; 2]);
                for i in 0..n {
                    for j in 0..2 {
                        let pair = &self.path_boxes[l][i][j];
                        if pair.hi.slack > 0.0 {
                            let t_lo = (tb - wm * pair.lo.ds * pair.lo.dz).clamp(0.0, tc);
                            let t_hi = (tb - wm * pair.hi.ds * pair.hi.dz).clamp(0.0, tc);
                            self.tau_box[l][i][j] = [t_lo, t_hi];
                            self.rhs_cor[i][j].0[l] -= t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                        }
                    }
                }
                for g in 0..ng {
                    let i = model.gen_bus[g] as usize;
                    for j in 0..2 {
                        let pair = &self.path_gens[l][g][j];
                        if pair.hi.slack > 0.0 {
                            let t_lo = (tb - wm * pair.lo.ds * pair.lo.dz).clamp(0.0, tc);
                            let t_hi = (tb - wm * pair.hi.ds * pair.hi.dz).clamp(0.0, tc);
                            self.tau_gen[l][g][j] = [t_lo, t_hi];
                            let db = t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                            self.gen_db[l][g][j] = db;
                            self.rhs_cor[i][j + 2].0[l] += db * self.gen_step[l][g][j].inv;
                        }
                    }
                }
                for e in 0..m {
                    if e == outage || model.line_has_rate[e] == 0 { continue; }
                    let pair = &self.path_lines[l][e];
                    let t0 = (tb - wm * pair[0].ds * pair[0].dz).clamp(0.0, tc);
                    let t1 = (tb - wm * pair[1].ds * pair[1].dz).clamp(0.0, tc);
                    self.tau_line[l][e] = [t0, t1];
                    let ts = self.thermal_step[l][e];
                    let dq0 = t0 / ts.denom[0]; let dq1 = t1 / ts.denom[1];
                    let db0 = (dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho;
                    let db1 = (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho;
                    let [a, b] = model.ends[e];
                    self.rhs_cor[a][0].0[l] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                    self.rhs_cor[a][1].0[l] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                    self.rhs_cor[b][0].0[l] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                    self.rhs_cor[b][1].0[l] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                }
                for e in 0..m {
                    if e == outage { continue; }
                    let (row, pair) = &self.angles[l][e];
                    if pair.hi.slack > 0.0 {
                        let eps = Pair::angle_eps(row[0], row[1]);
                        let f_lo = eps * pair.lo.z; let f_hi = eps * pair.hi.z;
                        let t_lo = (tb - wm * pair.lo.ds * pair.lo.dz).clamp(f_lo, tc.max(f_lo));
                        let t_hi = (tb - wm * pair.hi.ds * pair.hi.dz).clamp(f_hi, tc.max(f_hi));
                        self.tau_ang[l][e] = [t_lo, t_hi];
                        let db = t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                        let [a, b] = model.ends[e];
                        self.rhs_cor[a][1].0[l] -= db; self.rhs_cor[b][1].0[l] += db;
                    }
                }
            }

            for i in 0..n {
                for j in 0..4 { self.rhs_total[i][j] = self.rhs_orig[i][j].add(self.rhs_cor[i][j]); }
            }
            let mut rc_tmp = std::mem::take(&mut self.rhs_cor);
            self.solve_with_factors_w(sym, &mut rc_tmp, any_eq);
            self.rhs_cor = rc_tmp;

            let mut dx_max = [0.0f64; W];
            for i in 0..n {
                for j in 0..4 {
                    self.dx_cur[i][j] = self.dx_cur[i][j].add(self.rhs_cor[i][j]);
                }
                for l in 0..W {
                    if self.lane_active[l] {
                        dx_max[l] = dx_max[l].max(self.dx_cur[i][0].0[l].abs()).max(self.dx_cur[i][1].0[l].abs());
                    }
                }
            }

            let mut need_refine_mask = 0u8;
            for l in 0..W {
                if !self.lane_active[l] { continue; }
                let mut fin = true;
                for i in 0..n {
                    for j in 0..4 {
                        if !self.dx_cur[i][j].0[l].is_finite() { fin = false; break; }
                    }
                    if !fin { break; }
                }
                if !fin {
                    fallback_queue.lock().unwrap().push_back((self.lane_job[l], false));
                    self.lane_active[l] = false;
                    continue;
                }
                let check_res = self.lane_tcap[l] < THERMAL_HESS_CAP;
                let nr = check_res
                    || (self.lane_equil[l]
                        && (err[l] < 1e-2 || dx_max[l] > 2.5 || self.lane_last_alpha[l] < 0.10 || self.lane_max_diag[l] > 1e12));
                if nr { need_refine_mask |= 1u8 << l; }
            }

            if need_refine_mask != 0 {
                let mut dx_tmp = std::mem::take(&mut self.dx_cur);
                let rhs_tot = std::mem::take(&mut self.rhs_total);
                let lin_res = self.refine_solution_w(sym, &mut dx_tmp, &rhs_tot, &err, need_refine_mask, any_eq);
                self.dx_cur = dx_tmp;
                self.rhs_total = rhs_tot;
                for l in 0..W {
                    if (need_refine_mask & (1u8 << l)) != 0 {
                        if !lin_res[l].is_finite() || lin_res[l] > 0.05 * err[l].max(1e-6) {
                            fallback_queue.lock().unwrap().push_back((self.lane_job[l], false));
                            self.lane_active[l] = false;
                        }
                    }
                }
            }

            // Evaluate corrector step per active lane
            let mut step = [[1.0f64; 2]; W];
            let mut mcc_mask = 0u8;
            for l in 0..W {
                if !self.lane_active[l] { continue; }
                step[l] = self.eval_directions_lane(l, model, false, 0.995);
                let amin = step[l][0].min(step[l][1]);
                if amin > 0.02 && amin < 0.80 { mcc_mask |= 1u8 << l; }
            }

            // Batched Gondzio MCC if any active lane wants it!
            let mut recompute_adv = [false; W];
            if mcc_mask != 0 {
                for blk in &mut self.rhs_cor { *blk = zero_vw::<W>(); }
                let mut nz_mask = 0u8;
                for l in 0..W {
                    if (mcc_mask & (1u8 << l)) == 0 { continue; }
                    let outage = self.lane_outage[l];
                    let alpha_min = step[l][0].min(step[l][1]);
                    let delta_a = (0.10_f64).max(0.25 * (1.0 - alpha_min));
                    let ap_try = (step[l][0] + delta_a).min(1.0);
                    let ad_try = (step[l][1] + delta_a).min(1.0);
                    let lo_box = 0.1 * tau_base[l];
                    let dtau_lim = 5.0 * tau_base[l].max(1e-12);
                    let mut nz = false;
                    for i in 0..n {
                        for j in 0..2 {
                            let pair = &self.path_boxes[l][i][j];
                            if pair.hi.slack > 0.0 {
                                let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                                let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                                let base = self.tau_box[l][i][j];
                                self.tau_box_try[l][i][j] = [base[0] + dt_lo, base[1] + dt_hi];
                                if dt_lo != 0.0 || dt_hi != 0.0 {
                                    nz = true;
                                    self.rhs_cor[i][j].0[l] -= dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                }
                            }
                        }
                    }
                    for g in 0..ng {
                        let i = model.gen_bus[g] as usize;
                        for j in 0..2 {
                            let pair = &self.path_gens[l][g][j];
                            if pair.hi.slack > 0.0 {
                                let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                                let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                                let base = self.tau_gen[l][g][j];
                                self.tau_gen_try[l][g][j] = [base[0] + dt_lo, base[1] + dt_hi];
                                if dt_lo != 0.0 || dt_hi != 0.0 {
                                    nz = true;
                                    let ddb = dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                    self.gen_db_try[l][g][j] = self.gen_db[l][g][j] + ddb;
                                    self.rhs_cor[i][j + 2].0[l] += ddb * self.gen_step[l][g][j].inv;
                                } else { self.gen_db_try[l][g][j] = self.gen_db[l][g][j]; }
                            } else { self.gen_db_try[l][g][j] = self.gen_db[l][g][j]; }
                        }
                    }
                    for e in 0..m {
                        if e == outage || model.line_has_rate[e] == 0 { continue; }
                        let pair = &self.path_lines[l][e];
                        let dt0 = mcc_dt(pair[0].slack + ap_try * pair[0].ds, pair[0].z + ad_try * pair[0].dz, lo_box, dtau_lim);
                        let dt1 = mcc_dt(pair[1].slack + ap_try * pair[1].ds, pair[1].z + ad_try * pair[1].dz, lo_box, dtau_lim);
                        let base = self.tau_line[l][e];
                        self.tau_line_try[l][e] = [base[0] + dt0, base[1] + dt1];
                        if dt0 != 0.0 || dt1 != 0.0 {
                            nz = true;
                            let ts = self.thermal_step[l][e];
                            let dq0 = dt0 / ts.denom[0]; let dq1 = dt1 / ts.denom[1];
                            let db0 = (dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho;
                            let db1 = (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho;
                            let [a, b] = model.ends[e];
                            self.rhs_cor[a][0].0[l] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                            self.rhs_cor[a][1].0[l] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                            self.rhs_cor[b][0].0[l] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                            self.rhs_cor[b][1].0[l] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                        }
                    }
                    for e in 0..m {
                        if e == outage { continue; }
                        let (row, pair) = &self.angles[l][e];
                        if pair.hi.slack > 0.0 {
                            let eps = Pair::angle_eps(row[0], row[1]);
                            let lo_a0 = lo_box.max(eps * pair.lo.z);
                            let lo_a1 = lo_box.max(eps * pair.hi.z);
                            let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_a0, dtau_lim);
                            let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_a1, dtau_lim);
                            let base = self.tau_ang[l][e];
                            self.tau_ang_try[l][e] = [base[0] + dt_lo, base[1] + dt_hi];
                            if dt_lo != 0.0 || dt_hi != 0.0 {
                                nz = true;
                                let db = dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                let [a, b] = model.ends[e];
                                self.rhs_cor[a][1].0[l] -= db; self.rhs_cor[b][1].0[l] += db;
                            }
                        }
                    }
                    if nz { nz_mask |= 1u8 << l; }
                }
                if nz_mask != 0 {
                    if (need_refine_mask & nz_mask) != 0 {
                        for i in 0..n {
                            for j in 0..4 { self.rhs_total[i][j] = self.rhs_total[i][j].add(self.rhs_cor[i][j]); }
                        }
                    }
                    let mut rc_tmp = std::mem::take(&mut self.rhs_cor);
                    self.solve_with_factors_w(sym, &mut rc_tmp, any_eq);
                    self.rhs_cor = rc_tmp;
                    for i in 0..n {
                        for j in 0..4 { self.dx_try[i][j] = self.dx_cur[i][j].add(self.rhs_cor[i][j]); }
                    }
                    let mut mcc_ref_mask = need_refine_mask & nz_mask;
                    let mut mcc_ok_mask = nz_mask;
                    for l in 0..W {
                        if (nz_mask & (1u8 << l)) == 0 { continue; }
                        for i in 0..n {
                            for j in 0..4 {
                                if !self.dx_try[i][j].0[l].is_finite() {
                                    mcc_ok_mask &= !(1u8 << l);
                                    mcc_ref_mask &= !(1u8 << l);
                                    break;
                                }
                            }
                        }
                    }
                    if mcc_ref_mask != 0 {
                        let mut dx_tmp = std::mem::take(&mut self.dx_try);
                        let rhs_tot = std::mem::take(&mut self.rhs_total);
                        let lin_res = self.refine_solution_w(sym, &mut dx_tmp, &rhs_tot, &err, mcc_ref_mask, any_eq);
                        self.dx_try = dx_tmp;
                        self.rhs_total = rhs_tot;
                        for l in 0..W {
                            if (mcc_ref_mask & (1u8 << l)) != 0 {
                                if !lin_res[l].is_finite() || lin_res[l] > 0.05 * err[l].max(1e-6) {
                                    mcc_ok_mask &= !(1u8 << l);
                                }
                            }
                        }
                    }
                    let mut accept_mask = 0u8;
                    for l in 0..W {
                        if (mcc_ok_mask & (1u8 << l)) == 0 { continue; }
                        let alpha_min = step[l][0].min(step[l][1]);
                        let step_try = self.eval_directions_lane(l, model, true, 0.995);
                        if step_try[0].min(step_try[1]) > alpha_min + 0.025 {
                            accept_mask |= 1u8 << l;
                            std::mem::swap(&mut self.tau_box[l], &mut self.tau_box_try[l]);
                            std::mem::swap(&mut self.tau_gen[l], &mut self.tau_gen_try[l]);
                            std::mem::swap(&mut self.tau_line[l], &mut self.tau_line_try[l]);
                            std::mem::swap(&mut self.tau_ang[l], &mut self.tau_ang_try[l]);
                            std::mem::swap(&mut self.gen_db[l], &mut self.gen_db_try[l]);
                            step[l] = step_try;
                        } else {
                            recompute_adv[l] = true;
                        }
                    }
                    if accept_mask != 0 {
                        for i in 0..n {
                            for j in 0..4 {
                                self.dx_cur[i][j] = Lane::blend(accept_mask, self.dx_cur[i][j], self.dx_try[i][j]);
                            }
                        }
                    }
                }
            }

            // 6. Physical trust guard + advance each active lane
            for l in 0..W {
                if !self.lane_active[l] { continue; }
                let outage = self.lane_outage[l];
                let mut max_dv = 0.0f64; let mut max_da = 0.0f64; let mut max_dx = 0.0f64;
                for i in 0..n {
                    let dv = self.dx_cur[i][0].0[l].abs();
                    let da = self.dx_cur[i][1].0[l].abs();
                    max_dv = max_dv.max(dv); max_da = max_da.max(da); max_dx = max_dx.max(dv.max(da));
                }
                if step[l][0] * max_dv > 0.30 { step[l][0] = (0.30 / max_dv).min(step[l][0]); }
                if step[l][0] * max_da > 0.65 { step[l][0] = (0.65 / max_da).min(step[l][0]); }
                let st = step[l];
                let mut new_prod = 0.0f64;
                let mut new_cnt = 0usize;

                if recompute_adv[l] {
                    for (e, (row, pair)) in self.angles[l].iter_mut().enumerate() {
                        if e == outage { continue; }
                        if pair.hi.slack > 0.0 {
                            let [a, b] = model.ends[e];
                            let d = self.dx_cur[a][1].0[l] - self.dx_cur[b][1].0[l];
                            let (ds_lo, dz_lo) = pair.lo.eval_dir(-d, self.tau_ang[l][e][0]);
                            let (ds_hi, dz_hi) = pair.hi.eval_dir(d, self.tau_ang[l][e][1]);
                            row[2] = pair.hi.advance_with(ds_hi, dz_hi, st) - pair.lo.advance_with(ds_lo, dz_lo, st);
                            let eps = Pair::angle_eps(row[0], row[1]);
                            new_prod += pair.lo.z * (pair.lo.slack - eps).max(0.0) + pair.hi.z * (pair.hi.slack - eps).max(0.0);
                            new_cnt += 2;
                        } else { row[2] = 0.0; }
                    }
                    for (i, x) in self.bus[l].iter_mut().enumerate() {
                        for j in 0..2 {
                            let d = self.dx_cur[i][j].0[l];
                            x[j] += st[0] * d;
                            x[j + 2] += st[1] * self.dx_cur[i][j + 2].0[l];
                            let pair = &mut self.path_boxes[l][i][j];
                            if pair.hi.slack > 0.0 {
                                let (ds_lo, dz_lo) = pair.lo.eval_dir(-d, self.tau_box[l][i][j][0]);
                                let (ds_hi, dz_hi) = pair.hi.eval_dir(d, self.tau_box[l][i][j][1]);
                                x[j + 4] = pair.hi.advance_with(ds_hi, dz_hi, st) - pair.lo.advance_with(ds_lo, dz_lo, st);
                                new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                                new_cnt += 2;
                            } else {
                                x[j + 4] += st[1] * (self.box_step[l][i][j].at(d) - x[j + 4]);
                            }
                        }
                    }
                    for (g, x) in self.gen[l].iter_mut().enumerate() {
                        let i = model.gen_bus[g] as usize;
                        for j in 0..2 {
                            let s = self.gen_step[l][g][j];
                            let delta = (s.r - s.inv * self.gen_db[l][g][j]) - s.inv * self.dx_cur[i][2 + j].0[l];
                            x[j] += st[0] * delta;
                            let pair = &mut self.path_gens[l][g][j];
                            if pair.hi.slack > 0.0 {
                                let (ds_lo, dz_lo) = pair.lo.eval_dir(-delta, self.tau_gen[l][g][j][0]);
                                let (ds_hi, dz_hi) = pair.hi.eval_dir(delta, self.tau_gen[l][g][j][1]);
                                x[j + 2] = pair.hi.advance_with(ds_hi, dz_hi, st) - pair.lo.advance_with(ds_lo, dz_lo, st);
                                new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                                new_cnt += 2;
                            } else {
                                x[j + 2] += st[1] * (s.bound.at(delta) - x[j + 2]);
                            }
                        }
                    }
                    for (e, mu_e) in self.thermal_sorted[l].iter_mut().enumerate() {
                        if e == outage || model.line_has_rate[e] == 0 { continue; }
                        let [a, b] = model.ends[e];
                        let dx_ab = [self.dx_cur[a][0].0[l], self.dx_cur[a][1].0[l], self.dx_cur[b][0].0[l], self.dx_cur[b][1].0[l]];
                        let ts = self.thermal_step[l][e];
                        let jdx0 = dot4(ts.jac[0], dx_ab);
                        let jdx1 = dot4(ts.jac[1], dx_ab);
                        let pair = &mut self.path_lines[l][e];
                        let q0 = (self.tau_line[l][e][0] - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                        let q1 = (self.tau_line[l][e][1] - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                        let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                        let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                        let ds0 = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                        let ds1 = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                        mu_e[0] = pair[0].advance_with(ds0, dz0, st);
                        mu_e[1] = pair[1].advance_with(ds1, dz1, st);
                        new_prod += pair[0].z * pair[0].slack + pair[1].z * pair[1].slack;
                        new_cnt += 2;
                    }
                } else {
                    for (e, (row, pair)) in self.angles[l].iter_mut().enumerate() {
                        if e == outage { continue; }
                        if pair.hi.slack > 0.0 {
                            row[2] = pair.hi.advance(st) - pair.lo.advance(st);
                            let eps = Pair::angle_eps(row[0], row[1]);
                            new_prod += pair.lo.z * (pair.lo.slack - eps).max(0.0) + pair.hi.z * (pair.hi.slack - eps).max(0.0);
                            new_cnt += 2;
                        } else { row[2] = 0.0; }
                    }
                    for (i, x) in self.bus[l].iter_mut().enumerate() {
                        for j in 0..2 {
                            x[j] += st[0] * self.dx_cur[i][j].0[l];
                            x[j + 2] += st[1] * self.dx_cur[i][j + 2].0[l];
                            let pair = &mut self.path_boxes[l][i][j];
                            if pair.hi.slack > 0.0 {
                                x[j + 4] = pair.hi.advance(st) - pair.lo.advance(st);
                                new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                                new_cnt += 2;
                            } else {
                                x[j + 4] += st[1] * (self.box_step[l][i][j].at(self.dx_cur[i][j].0[l]) - x[j + 4]);
                            }
                        }
                    }
                    for (g, x) in self.gen[l].iter_mut().enumerate() {
                        let i = model.gen_bus[g] as usize;
                        for j in 0..2 {
                            let s = self.gen_step[l][g][j];
                            let delta = (s.r - s.inv * self.gen_db[l][g][j]) - s.inv * self.dx_cur[i][2 + j].0[l];
                            x[j] += st[0] * delta;
                            let pair = &mut self.path_gens[l][g][j];
                            if pair.hi.slack > 0.0 {
                                x[j + 2] = pair.hi.advance(st) - pair.lo.advance(st);
                                new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                                new_cnt += 2;
                            } else {
                                x[j + 2] += st[1] * (s.bound.at(delta) - x[j + 2]);
                            }
                        }
                    }
                    for (e, mu_e) in self.thermal_sorted[l].iter_mut().enumerate() {
                        if e == outage || model.line_has_rate[e] == 0 { continue; }
                        for j in 0..2 {
                            let s = &mut self.path_lines[l][e][j];
                            mu_e[j] = s.advance(st);
                            new_prod += s.z * s.slack;
                            new_cnt += 1;
                        }
                    }
                }
                let alpha = st[0].min(st[1]);
                self.lane_last_alpha[l] = alpha;
                self.lane_target[l] = (0.15 * new_prod / (new_cnt.max(1) as f64)).max(1e-13);
                self.lane_push[l] = 0.0;
                if alpha < 0.05 && max_dx > 5.0 * err[l] {
                    self.lane_reg[l] = (self.lane_reg[l] * 4.0).min(1e-3);
                } else if alpha > 0.2 {
                    self.lane_reg[l] = (self.lane_reg[l] * 0.25).max(1e-6);
                }
                self.lane_k[l] += 1;
            }
        }
    }
}

// ============================================================================
// Persistent Pre-Allocated BatchExecutor (Zero Allocation Across N-1 Batches!)
// ============================================================================
struct WorkerBundle {
    scalar: WorkerCtx,
    simd4: Option<SimdBatchCtx<4>>,
    simd8: Option<SimdBatchCtx<8>>,
}

pub struct BatchExecutor {
    n_threads: usize,
    workers: Vec<UnsafeCell<WorkerBundle>>,
}

unsafe impl Send for BatchExecutor {}
unsafe impl Sync for BatchExecutor {}

impl BatchExecutor {
    fn new(model: &SharedModel, n_threads: usize, alloc_simd4: bool, alloc_simd8: bool) -> Self {
        let nt = n_threads.clamp(1, 32);
        let mut workers = Vec::with_capacity(nt);
        for _ in 0..nt {
            workers.push(UnsafeCell::new(WorkerBundle {
                scalar: WorkerCtx::new(model),
                simd4: if alloc_simd4 { Some(SimdBatchCtx::<4>::new(model)) } else { None },
                simd8: if alloc_simd8 { Some(SimdBatchCtx::<8>::new(model)) } else { None },
            }));
        }
        Self { n_threads: nt, workers }
    }
}

// ============================================================================
// C FFI Exports
// ============================================================================
pub unsafe fn batch_connected_components(n: usize, m: usize, edges: *const [usize; 2]) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        if m > 0 && edges.is_null() { return usize::MAX; }
        let sl = if m == 0 { &[] } else { slice::from_raw_parts(edges, m) };
        count_connected_components(n, sl)
    })).unwrap_or(usize::MAX)
}

pub unsafe fn batch_order(n: usize, m: usize, edges: *const [usize; 2], out: *mut usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if n == 0 || out.is_null() { return; }
        let out_sl = slice::from_raw_parts_mut(out, n);
        if m > 0 && edges.is_null() { for i in 0..n { out_sl[i] = i; } return; }
        let sl = if m == 0 { &[] } else { slice::from_raw_parts(edges, m) };
        if sl.iter().any(|&[a, b]| a >= n || b >= n) { for i in 0..n { out_sl[i] = i; } return; }
        out_sl.copy_from_slice(&fast_min_fill_and_postorder(n, sl));
    }));
}

pub unsafe fn batch_create(
    n: usize,
    m: usize,
    g: usize,
    ends_in: *const [usize; 2],
    buses_in: *const [f64; 6],
    lines_in: *const [f64; 9],
    gen_in: *const [f64; 7],
    bounds_in: *const [f64; 2],
    log_tap_in: *const f64,
    shift_rad_in: *const f64,
    slack_ranked: usize,
    shifted: u8,
) -> *mut SharedModel {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0 || m == 0 || g == 0 || slack_ranked >= n { return std::ptr::null_mut(); }
        if ends_in.is_null() || buses_in.is_null() || lines_in.is_null() || gen_in.is_null()
            || bounds_in.is_null() || log_tap_in.is_null() || shift_rad_in.is_null()
        {
            return std::ptr::null_mut();
        }
        let raw_ends = slice::from_raw_parts(ends_in, m);
        let raw_buses = slice::from_raw_parts(buses_in, n);
        let raw_lines = slice::from_raw_parts(lines_in, m);
        let raw_gen = slice::from_raw_parts(gen_in, g);
        let raw_bounds = slice::from_raw_parts(bounds_in, m);
        let raw_lt = slice::from_raw_parts(log_tap_in, m);
        let raw_sh = slice::from_raw_parts(shift_rad_in, m);

        let mut perm: Vec<usize> = (0..m).collect();
        perm.sort_unstable_by_key(|&e| {
            let [a, b] = raw_ends[e];
            (a.min(b), a.max(b), e)
        });
        let mut inv_perm = vec![0usize; m];
        for (sorted_e, &orig_e) in perm.iter().enumerate() { inv_perm[orig_e] = sorted_e; }

        let ends: Vec<[usize; 2]> = perm.iter().map(|&e| raw_ends[e]).collect();
        let lines: Vec<[f64; 9]> = perm.iter().map(|&e| raw_lines[e]).collect();
        let angle_bounds: Vec<[f64; 2]> = perm.iter().map(|&e| raw_bounds[e]).collect();
        let log_tap: Vec<f64> = perm.iter().map(|&e| raw_lt[e]).collect();
        let shift_rad: Vec<f64> = perm.iter().map(|&e| wrap_shift_rad(raw_sh[e])).collect();
        let line_has_rate: Vec<u8> = lines.iter().map(|l| l[8].is_finite() as u8).collect();
        let gen_vec = raw_gen.to_vec();
        let gen_bus: Vec<u32> = gen_vec.iter().map(|r| r[0] as u32).collect();
        let pg_min_sum: f64 = gen_vec.iter().map(|r| r[1]).sum();
        let pg_cap_sum: f64 = gen_vec.iter().map(|r| r[2] - r[1]).sum();

        let sym = SymbolicPlan::build(n, &ends);
        Box::into_raw(Box::new(SharedModel {
            sym,
            branch_perm: perm,
            inv_branch_perm: inv_perm,
            ends,
            buses: raw_buses.to_vec(),
            lines,
            line_has_rate,
            gen: gen_vec,
            gen_bus,
            angle_bounds,
            log_tap,
            shift_rad,
            slack_ranked,
            shifted: shifted != 0,
            pg_min_sum,
            pg_cap_sum,
        }))
    })).unwrap_or(std::ptr::null_mut())
}

pub unsafe fn batch_destroy(model: *mut SharedModel) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !model.is_null() { drop(Box::from_raw(model)); }
    }));
}

pub unsafe fn batch_stats(
    model: *const SharedModel,
    out_total_blocks: *mut usize,
    out_n_supernodes: *mut usize,
    out_max_deg: *mut usize,
    out_max_sn_w: *mut usize,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if model.is_null() { return; }
        let sym = &(*model).sym;
        if !out_total_blocks.is_null() { *out_total_blocks = sym.total_blocks; }
        if !out_n_supernodes.is_null() { *out_n_supernodes = sym.supernodes.len(); }
        if !out_max_deg.is_null() { *out_max_deg = sym.max_deg; }
        if !out_max_sn_w.is_null() { *out_max_sn_w = sym.max_sn_w; }
    }));
}

pub unsafe fn batch_exec_create(
    model: *const SharedModel,
    n_threads: usize,
    alloc_simd4: u8,
    alloc_simd8: u8,
) -> *mut BatchExecutor {
    catch_unwind(AssertUnwindSafe(|| {
        if model.is_null() { return std::ptr::null_mut(); }
        let exec = BatchExecutor::new(&*model, n_threads, alloc_simd4 != 0, alloc_simd8 != 0);
        // Warm up the global thread pool once during setup!
        if let Some(pool) = get_pool(exec.n_threads) {
            pool.run(exec.n_threads, |_, _| {});
        }
        Box::into_raw(Box::new(exec))
    })).unwrap_or(std::ptr::null_mut())
}

pub unsafe fn batch_exec_destroy(exec: *mut BatchExecutor) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !exec.is_null() { drop(Box::from_raw(exec)); }
    }));
}

pub unsafe fn batch_solve_base(
    model: *const SharedModel,
    exec: *mut BatchExecutor,
    load_in: *const [f64; 2],
    out_bus: *mut [f64; 6],
    out_gen: *mut V,
    out_th: *mut [f64; 2],
    out_ang: *mut f64,
    out_iters: *mut i32,
    out_kkt: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if model.is_null() || exec.is_null() || load_in.is_null()
            || out_bus.is_null() || out_gen.is_null() || out_th.is_null() || out_ang.is_null()
        {
            return -1;
        }
        let m_ref = &*model;
        let n = m_ref.sym.n;
        let ng = m_ref.gen.len();
        let m = m_ref.lines.len();
        let load = slice::from_raw_parts(load_in, n);
        let ex_ref = &*exec;
        let w0 = &mut (*ex_ref.workers[0].get()).scalar;
        let (ok, _meth, iters, kkt) = w0.solve_full(m_ref, load, None, usize::MAX, true);
        if !out_iters.is_null() { *out_iters = iters; }
        if !out_kkt.is_null() { *out_kkt = kkt; }
        if ok {
            w0.write_solution_out(
                m_ref,
                usize::MAX,
                slice::from_raw_parts_mut(out_bus, n),
                slice::from_raw_parts_mut(out_gen, ng),
                slice::from_raw_parts_mut(out_th, m),
                slice::from_raw_parts_mut(out_ang, m),
            );
            1
        } else {
            0
        }
    })).unwrap_or(-1)
}

/// Solve K N-1 contingencies in parallel reusing the N-0 SymbolicPlan!
/// mode: 0 = scalar zero-rebuild, 1 = SIMD-4 (AVX2) wavefront, 2 = SIMD-8 (AVX-512) wavefront.
pub unsafe fn batch_solve_n1(
    model: *const SharedModel,
    exec: *mut BatchExecutor,
    load_in: *const [f64; 2],
    anchor_bus_in: *const [f64; 6],
    anchor_gen_in: *const V,
    anchor_th_in: *const [f64; 2],
    anchor_ang_in: *const f64,
    cuts_in: *const usize,
    k_cont: usize,
    n_threads: usize,
    mode: u32,
    out_ok: *mut u8,
    out_method: *mut u8,
    out_iters: *mut i32,
    out_kkt: *mut f64,
    out_bus: *mut [f64; 6],
    out_gen: *mut V,
    out_th: *mut [f64; 2],
    out_ang: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if model.is_null() || exec.is_null() || load_in.is_null()
            || anchor_bus_in.is_null() || anchor_gen_in.is_null()
            || anchor_th_in.is_null() || anchor_ang_in.is_null()
            || out_ok.is_null() || out_method.is_null() || out_iters.is_null() || out_kkt.is_null()
        {
            return -1;
        }
        if k_cont == 0 { return 0; }
        if cuts_in.is_null() { return -1; }

        let m_ref = &*model;
        let ex_ref = &*exec;
        let n = m_ref.sym.n;
        let ng = m_ref.gen.len();
        let m = m_ref.lines.len();
        let load = slice::from_raw_parts(load_in, n);
        let anchor_bus = slice::from_raw_parts(anchor_bus_in, n);
        let anchor_gen = slice::from_raw_parts(anchor_gen_in, ng);
        let anchor_th = slice::from_raw_parts(anchor_th_in, m);
        let anchor_ang = slice::from_raw_parts(anchor_ang_in, m);
        let cuts = slice::from_raw_parts(cuts_in, k_cont);
        if cuts.iter().any(|&c| c >= m) { return -1; }

        // Mode 3 = L2-cache-aware and runtime-SIMD-aware automatic width selection
        let tier = detect_simd_tier();
        let has_s8 = unsafe { (*ex_ref.workers[0].get()).simd8.is_some() };
        let has_s4 = unsafe { (*ex_ref.workers[0].get()).simd4.is_some() };
        let eff_mode = if mode == 3 {
            let blks = m_ref.sym.total_blocks;
            if tier == SIMD_AVX512 && has_s8 && blks * 1024 <= 262_144 { 2 }
            else if tier >= SIMD_AVX2 && has_s4 && blks * 512 <= 262_144 { 1 }
            else { 0 }
        } else if mode == 2 && !has_s8 {
            0
        } else if mode == 1 && !has_s4 {
            0
        } else {
            mode
        };

        let nt = n_threads.clamp(1, ex_ref.n_threads).min(k_cont);
        let next_job = AtomicUsize::new(0);
        let fallback_queue: Mutex<VecDeque<(usize, bool)>> = Mutex::new(VecDeque::new());

        let ok_p = out_ok as usize;
        let meth_p = out_method as usize;
        let it_p = out_iters as usize;
        let kkt_p = out_kkt as usize;
        let bus_p = out_bus as usize;
        let gen_p = out_gen as usize;
        let th_p = out_th as usize;
        let ang_p = out_ang as usize;

        let run_worker = |tid: usize, _nw: usize| {
            let bundle = unsafe { &mut *ex_ref.workers[tid].get() };
            let out_ok_ptr = ok_p as *mut u8;
            let out_meth_ptr = meth_p as *mut u8;
            let out_it_ptr = it_p as *mut i32;
            let out_kkt_ptr = kkt_p as *mut f64;
            let out_bus_ptr = bus_p as *mut [f64; 6];
            let out_gen_ptr = gen_p as *mut V;
            let out_th_ptr = th_p as *mut [f64; 2];
            let out_ang_ptr = ang_p as *mut f64;

            if eff_mode == 1 {
                if let Some(ref mut s4) = bundle.simd4 {
                    s4.run_wavefront(
                        &mut bundle.scalar, m_ref, load,
                        anchor_bus, anchor_gen, anchor_th, anchor_ang,
                        cuts, &next_job, &fallback_queue, 4,
                        out_ok_ptr, out_meth_ptr, out_it_ptr, out_kkt_ptr,
                        out_bus_ptr, out_gen_ptr, out_th_ptr, out_ang_ptr,
                    );
                }
                // Immediately drain fallback jobs with ZERO barrier wait!
                loop {
                    let item = fallback_queue.lock().unwrap().pop_front();
                    let Some((ji, skip_warm)) = item else { break; };
                    let outage = m_ref.inv_branch_perm[cuts[ji]];
                    let (ok, meth, iters, kkt) = bundle.scalar.solve_full(
                        m_ref, load,
                        Some((anchor_bus, anchor_gen, anchor_th, anchor_ang)),
                        outage, skip_warm,
                    );
                    unsafe {
                        *out_ok_ptr.add(ji) = if ok { 1 } else { 0 };
                        *out_meth_ptr.add(ji) = meth;
                        *out_it_ptr.add(ji) = iters;
                        *out_kkt_ptr.add(ji) = kkt;
                        if ok && !out_bus_ptr.is_null() {
                            bundle.scalar.write_solution_out(
                                m_ref, outage,
                                slice::from_raw_parts_mut(out_bus_ptr.add(ji * n), n),
                                slice::from_raw_parts_mut(out_gen_ptr.add(ji * ng), ng),
                                slice::from_raw_parts_mut(out_th_ptr.add(ji * m), m),
                                slice::from_raw_parts_mut(out_ang_ptr.add(ji * m), m),
                            );
                        }
                    }
                }
            } else if eff_mode == 2 {
                if let Some(ref mut s8) = bundle.simd8 {
                    s8.run_wavefront(
                        &mut bundle.scalar, m_ref, load,
                        anchor_bus, anchor_gen, anchor_th, anchor_ang,
                        cuts, &next_job, &fallback_queue, 5,
                        out_ok_ptr, out_meth_ptr, out_it_ptr, out_kkt_ptr,
                        out_bus_ptr, out_gen_ptr, out_th_ptr, out_ang_ptr,
                    );
                }
                // Immediately drain fallback jobs with ZERO barrier wait!
                loop {
                    let item = fallback_queue.lock().unwrap().pop_front();
                    let Some((ji, skip_warm)) = item else { break; };
                    let outage = m_ref.inv_branch_perm[cuts[ji]];
                    let (ok, meth, iters, kkt) = bundle.scalar.solve_full(
                        m_ref, load,
                        Some((anchor_bus, anchor_gen, anchor_th, anchor_ang)),
                        outage, skip_warm,
                    );
                    unsafe {
                        *out_ok_ptr.add(ji) = if ok { 1 } else { 0 };
                        *out_meth_ptr.add(ji) = meth;
                        *out_it_ptr.add(ji) = iters;
                        *out_kkt_ptr.add(ji) = kkt;
                        if ok && !out_bus_ptr.is_null() {
                            bundle.scalar.write_solution_out(
                                m_ref, outage,
                                slice::from_raw_parts_mut(out_bus_ptr.add(ji * n), n),
                                slice::from_raw_parts_mut(out_gen_ptr.add(ji * ng), ng),
                                slice::from_raw_parts_mut(out_th_ptr.add(ji * m), m),
                                slice::from_raw_parts_mut(out_ang_ptr.add(ji * m), m),
                            );
                        }
                    }
                }
            } else {
                // Mode 0: scalar zero-rebuild atomic work-stealing
                loop {
                    let ji = next_job.fetch_add(1, Ordering::Relaxed);
                    if ji >= k_cont { break; }
                    let outage = m_ref.inv_branch_perm[cuts[ji]];
                    let (ok, meth, iters, kkt) = bundle.scalar.solve_full(
                        m_ref,
                        load,
                        Some((anchor_bus, anchor_gen, anchor_th, anchor_ang)),
                        outage,
                        false,
                    );
                    unsafe {
                        *out_ok_ptr.add(ji) = if ok { 1 } else { 0 };
                        *out_meth_ptr.add(ji) = meth;
                        *out_it_ptr.add(ji) = iters;
                        *out_kkt_ptr.add(ji) = kkt;
                        if ok && !out_bus_ptr.is_null() {
                            bundle.scalar.write_solution_out(
                                m_ref,
                                outage,
                                slice::from_raw_parts_mut(out_bus_ptr.add(ji * n), n),
                                slice::from_raw_parts_mut(out_gen_ptr.add(ji * ng), ng),
                                slice::from_raw_parts_mut(out_th_ptr.add(ji * m), m),
                                slice::from_raw_parts_mut(out_ang_ptr.add(ji * m), m),
                            );
                        }
                    }
                }
            }
        };

        if nt > 1 {
            if let Some(pool) = get_pool(nt) {
                pool.run(nt, run_worker);
            } else {
                run_worker(0, 1);
            }
        } else {
            run_worker(0, 1);
        }

        // Catch any rare late-pushed fallback jobs pushed after earlier workers exited
        if eff_mode == 1 || eff_mode == 2 {
            let rem_jobs: Vec<(usize, bool)> = fallback_queue.into_inner().unwrap().into_iter().collect();
            if !rem_jobs.is_empty() {
                let n_fb = rem_jobs.len();
                let fb_next = AtomicUsize::new(0);
                let run_fb = |tid: usize, _nw: usize| {
                    let bundle = unsafe { &mut *ex_ref.workers[tid].get() };
                    let out_ok_ptr = ok_p as *mut u8;
                    let out_meth_ptr = meth_p as *mut u8;
                    let out_it_ptr = it_p as *mut i32;
                    let out_kkt_ptr = kkt_p as *mut f64;
                    let out_bus_ptr = bus_p as *mut [f64; 6];
                    let out_gen_ptr = gen_p as *mut V;
                    let out_th_ptr = th_p as *mut [f64; 2];
                    let out_ang_ptr = ang_p as *mut f64;
                    loop {
                        let idx = fb_next.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_fb { break; }
                        let (ji, skip_warm) = rem_jobs[idx];
                        let outage = m_ref.inv_branch_perm[cuts[ji]];
                        let (ok, meth, iters, kkt) = bundle.scalar.solve_full(
                            m_ref, load,
                            Some((anchor_bus, anchor_gen, anchor_th, anchor_ang)),
                            outage, skip_warm,
                        );
                        unsafe {
                            *out_ok_ptr.add(ji) = if ok { 1 } else { 0 };
                            *out_meth_ptr.add(ji) = meth;
                            *out_it_ptr.add(ji) = iters;
                            *out_kkt_ptr.add(ji) = kkt;
                            if ok && !out_bus_ptr.is_null() {
                                bundle.scalar.write_solution_out(
                                    m_ref, outage,
                                    slice::from_raw_parts_mut(out_bus_ptr.add(ji * n), n),
                                    slice::from_raw_parts_mut(out_gen_ptr.add(ji * ng), ng),
                                    slice::from_raw_parts_mut(out_th_ptr.add(ji * m), m),
                                    slice::from_raw_parts_mut(out_ang_ptr.add(ji * m), m),
                                );
                            }
                        }
                    }
                };
                let fb_nt = nt.min(n_fb);
                if fb_nt > 1 {
                    if let Some(pool) = get_pool(fb_nt) { pool.run(fb_nt, run_fb); }
                    else { run_fb(0, 1); }
                } else { run_fb(0, 1); }
            }
        }

        let mut conv = 0i32;
        for ji in 0..k_cont {
            if *out_ok.add(ji) != 0 { conv += 1; }
        }
        conv
    })).unwrap_or(-1)
}

// ============================================================================
// Unit Tests: SIMD-4 / SIMD-8 Kernel & Supernodal Factorization Exact Parity
// ============================================================================
#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "native-hsl")]
    #[test]
    fn pivoted_retry_solves_a_feasible_outage_and_releases_the_worker() {
        let edges = [[0, 1], [1, 2], [0, 2]];
        let mut buses = [[0., 0., 0.95, 1.05, f64::NEG_INFINITY, f64::INFINITY]; 3];
        buses[0][4..].fill(0.);
        let y = native_grid_core::BranchAdmittance::from_pi_model(0.02, 0.1, 0.02, 1., 0.);
        let lines = [y.to_line_row(2.25); 3];
        let gens = [[0., 0., 2.5, -1.5, 1.5, 0.05, 0.5], [1., 0., 2.5, -1.5, 1.5, 0.1, 1.]];
        let bounds = [[-1., 1.]; 3];
        let load = [[0., 0.], [0.2, 0.05], [0.9, 0.2]];
        let model = unsafe {
            let ptr = batch_create(3, 3, 2, edges.as_ptr(), buses.as_ptr(), lines.as_ptr(), gens.as_ptr(),
                bounds.as_ptr(), [0.; 3].as_ptr(), [0.; 3].as_ptr(), 0, 0);
            assert!(!ptr.is_null());
            Box::from_raw(ptr)
        };
        let mut worker = WorkerCtx::new(&model);
        let outage = model.inv_branch_perm[0];
        assert!(worker.compute_transformer_start(&model, outage));
        let (_, residual) = worker.retry_pivoted(&model, &load, outage).unwrap();
        assert!(residual < 1e-6);
        assert!(worker.pivoted.is_none());
        let dispatch = worker.gen.clone();
        assert!(worker.solve_full(&model, &load, None, outage, true).0);
        for (x, y) in worker.gen.iter().zip(&dispatch) {
            assert!((x[0]-y[0]).abs() < 1e-4);
        }
    }

    fn next_f(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((*seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
    }

    #[test]
    fn test_inverse_4x4_simd4_and_simd8_parity() {
        let mut seed = 0xfeed_face_cafe_beef_u64;
        for _ in 0..200 {
            let mut mats = [ZERO; 8];
            let mut a8 = zero_mw::<8>();
            let mut a4 = zero_mw::<4>();
            for l in 0..8 {
                for r in 0..4 {
                    for c in 0..4 {
                        let v = next_f(&mut seed) * 2.0 + if r == c { if r < 2 { 4.0 } else { -3.0 } } else { 0.0 };
                        mats[l][r][c] = v;
                        a8[r][c].0[l] = v;
                        if l < 4 { a4[r][c].0[l] = v; }
                    }
                }
            }
            let (inv8, ok8) = inverse_4x4_w::<8>(a8);
            let (inv4, ok4) = inverse_4x4_w::<4>(a4);
            assert_eq!(ok8, 0xFF);
            assert_eq!(ok4, 0x0F);
            for l in 0..8 {
                let ref_inv = inverse_4x4(mats[l]).unwrap();
                let mut inv8_m = ZERO;
                let mut inv4_m = ZERO;
                for r in 0..4 {
                    for c in 0..4 {
                        inv8_m[r][c] = inv8[r][c].0[l];
                        if l < 4 { inv4_m[r][c] = inv4[r][c].0[l]; }
                    }
                }
                let p8 = product(mats[l], inv8_m);
                let pr = product(mats[l], ref_inv);
                let mut err8 = 0.0f64;
                let mut errr = 0.0f64;
                for r in 0..4 {
                    for c in 0..4 {
                        let id = if r == c { 1.0 } else { 0.0 };
                        err8 = err8.max((p8[r][c] - id).abs());
                        errr = errr.max((pr[r][c] - id).abs());
                        let diff = (inv8_m[r][c] - ref_inv[r][c]).abs();
                        assert!(
                            diff < 1e-10 * (1.0 + ref_inv[r][c].abs()),
                            "inv8 diff={diff:e} ref={:e} err8={err8:e} errr={errr:e}",
                            ref_inv[r][c]
                        );
                    }
                }
                assert!(err8 < 1e-11 * (1.0 + errr * 1e11), "err8={err8:e} errr={errr:e}");
                if l < 4 {
                    let p4 = product(mats[l], inv4_m);
                    for r in 0..4 {
                        for c in 0..4 {
                            let id = if r == c { 1.0 } else { 0.0 };
                            assert!((p4[r][c] - id).abs() < 1e-11 * (1.0 + errr * 1e11));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_simd8_supernodal_factor_n1_parity() {
        let n = 24;
        let mut edges = Vec::new();
        for i in 0..n {
            edges.push([i, (i + 1) % n]);
            if i + 3 < n { edges.push([i, i + 3]); }
            if i + 7 < n { edges.push([i, i + 7]); }
        }
        let rank = fast_min_fill_and_postorder(n, &edges);
        let ranked_edges: Vec<[usize; 2]> = edges.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let sym = SymbolicPlan::new(n, &ranked_edges);
        let m_uniq = sym.orig_u.len();

        // Build 8 distinct N-1 linear systems (each zeroing a different off-diagonal edge!)
        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut orig_diag_base = vec![ZERO; n];
        let mut orig_off_base = vec![ZERO; m_uniq];
        let mut rhs_base = vec![[0.0; 4]; n];
        for k in 0..n {
            let mut d = ZERO;
            d[0][0] = 5.0 + k as f64 * 0.1; d[1][1] = 4.0 + k as f64 * 0.05;
            d[2][2] = -2.0; d[3][3] = -2.5;
            d[0][2] = 0.8; d[2][0] = 0.8; d[1][3] = -0.7; d[3][1] = -0.7;
            orig_diag_base[k] = d;
            rhs_base[k] = [next_f(&mut seed), next_f(&mut seed), next_f(&mut seed), next_f(&mut seed)];
        }
        for idx in 0..m_uniq {
            let mut o = ZERO;
            o[0][0] = -0.3; o[1][1] = -0.2; o[0][2] = 0.1; o[2][0] = -0.15;
            o[1][3] = 0.12; o[3][1] = -0.11;
            orig_off_base[idx] = o;
        }

        // Compare SIMD-8 batched factor+solve against 8 independent scalar solves
        let dummy_model = SharedModel {
            sym: SymbolicPlan::build(n, &ranked_edges),
            branch_perm: (0..ranked_edges.len()).collect(),
            inv_branch_perm: (0..ranked_edges.len()).collect(),
            ends: ranked_edges.clone(),
            buses: vec![[0.0; 6]; n],
            lines: vec![[0.0; 9]; ranked_edges.len()],
            line_has_rate: vec![1; ranked_edges.len()],
            gen: vec![[0.0; 7]; 1],
            gen_bus: vec![0; 1],
            angle_bounds: vec![[-1.0, 1.0]; ranked_edges.len()],
            log_tap: vec![0.0; ranked_edges.len()],
            shift_rad: vec![0.0; ranked_edges.len()],
            slack_ranked: 0,
            shifted: false,
            pg_min_sum: 0.0,
            pg_cap_sum: 1.0,
        };
        let mut s8 = SimdBatchCtx::<8>::new(&dummy_model);
        let mut sc = WorkerCtx::new(&dummy_model);

        for l in 0..8 {
            s8.lane_active[l] = true;
            s8.lane_tcap[l] = THERMAL_HESS_CAP;
        }
        for k in 0..n {
            for l in 0..8 {
                let boost = 1.0 + 0.05 * l as f64;
                for r in 0..4 {
                    s8.rhs[k][r].0[l] = rhs_base[k][r] * boost;
                    for c in 0..4 {
                        s8.orig_diag[k][r][c].0[l] = orig_diag_base[k][r][c] * boost;
                    }
                }
            }
        }
        for idx in 0..m_uniq {
            for l in 0..8 {
                // Zero out edge `l` in lane `l` (simulating 8 distinct N-1 outages!)
                let keep = if idx == l { 0.0 } else { 1.0 };
                for r in 0..4 {
                    for c in 0..4 {
                        s8.orig_off[idx][r][c].0[l] = orig_off_base[idx][r][c] * keep;
                    }
                }
            }
        }
        let ok8 = s8.factor_and_solve_affine_w(&sym);
        assert_eq!(ok8, 0xFF);

        for l in 0..8 {
            let boost = 1.0 + 0.05 * l as f64;
            for k in 0..n {
                for r in 0..4 {
                    sc.rhs[k][r] = rhs_base[k][r] * boost;
                    for c in 0..4 { sc.orig_diag[k][r][c] = orig_diag_base[k][r][c] * boost; }
                }
            }
            for idx in 0..m_uniq {
                sc.orig_off[idx] = if idx == l { ZERO } else { orig_off_base[idx] };
            }
            sc.factor_and_solve_affine::<0>(&sym, false).unwrap();
            for k in 0..n {
                for r in 0..4 {
                    assert!((s8.rhs[k][r].0[l] - sc.rhs[k][r]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn test_batch_n1_runtime_simd_parity() {
        let n = 16;
        let mut edges = Vec::new();
        for i in 0..n {
            edges.push([i, (i + 1) % n]);
            if i + 4 < n { edges.push([i, i + 4]); }
        }
        let rank = fast_min_fill_and_postorder(n, &edges);
        let ranked_edges: Vec<[usize; 2]> = edges.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let sym = SymbolicPlan::new(n, &ranked_edges);
        let dummy_model = SharedModel {
            sym: SymbolicPlan::build(n, &ranked_edges),
            branch_perm: (0..ranked_edges.len()).collect(),
            inv_branch_perm: (0..ranked_edges.len()).collect(),
            ends: ranked_edges.clone(),
            buses: vec![[0.0; 6]; n],
            lines: vec![[0.0; 9]; ranked_edges.len()],
            line_has_rate: vec![1; ranked_edges.len()],
            gen: vec![[0.0; 7]; 1],
            gen_bus: vec![0; 1],
            angle_bounds: vec![[-1.0, 1.0]; ranked_edges.len()],
            log_tap: vec![0.0; ranked_edges.len()],
            shift_rad: vec![0.0; ranked_edges.len()],
            slack_ranked: 0,
            shifted: false,
            pg_min_sum: 0.0,
            pg_cap_sum: 1.0,
        };
        check_width::<4>(&dummy_model, &sym, n);
        check_width::<8>(&dummy_model, &sym, n);
    }

    fn check_width<const W: usize>(model: &SharedModel, sym: &SymbolicPlan, n: usize) {
        let make_ctx = || {
            let mut ctx = SimdBatchCtx::<W>::new(model);
            let mut s = 0x7777;
            for l in 0..W { ctx.lane_active[l] = true; ctx.lane_tcap[l] = THERMAL_HESS_CAP; }
            for k in 0..n {
                for l in 0..W {
                    let boost = 1.0 + 0.03 * l as f64;
                    for r in 0..4 {
                        ctx.rhs[k][r].0[l] = next_f(&mut s) * boost;
                        for c in 0..4 {
                            let base = if r == c { if r < 2 { 5.0 } else { -2.5 } } else if (r + c) == 2 { 0.4 } else { 0.0 };
                            ctx.orig_diag[k][r][c].0[l] = base * boost;
                        }
                    }
                }
            }
            for idx in 0..sym.orig_u.len() {
                for l in 0..W {
                    let keep = if idx == l { 0.0 } else { 1.0 };
                    for r in 0..4 {
                        for c in 0..4 {
                            let base = if r == c { -0.2 } else { 0.05 * ((r + c) as f64 - 2.0) };
                            ctx.orig_off[idx][r][c].0[l] = base * keep;
                        }
                    }
                }
            }
            ctx
        };
        let full = ((1u16 << W) - 1) as u8;
        let mut baseline = make_ctx();
        assert_eq!(baseline.factor_and_solve_affine_w_impl::<SIMD_SCALAR>(sym), full);
        let compare = |ctx: SimdBatchCtx<W>, mask| {
            assert_eq!(mask, full);
            for k in 0..n {
                for r in 0..4 {
                    for lane in 0..W {
                        let error = ctx.rhs[k][r].0[lane] - baseline.rhs[k][r].0[lane];
                        assert!(error.abs() < 1e-12, "width={W}, lane={lane}, error={error}");
                    }
                }
            }
        };
        let mut auto = make_ctx();
        let mask = auto.factor_and_solve_affine_w(sym);
        compare(auto, mask);
        #[cfg(target_arch = "x86_64")]
        if detect_simd_tier() >= SIMD_AVX2 {
            let mut ctx = make_ctx();
            let mask = unsafe { ctx.factor_and_solve_affine_w_avx2(sym) };
            compare(ctx, mask);
        }
        #[cfg(target_arch = "x86_64")]
        if detect_simd_tier() == SIMD_AVX512 {
            let mut ctx = make_ctx();
            let mask = unsafe { ctx.factor_and_solve_affine_w_avx512(sym) };
            compare(ctx, mask);
        }
    }
}
