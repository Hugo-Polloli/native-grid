//! Bidirectional block Thomas for the SPD temporal Schur complement.
//! Each arm eliminates towards the middle. Store R = chol(D) and
//! V = R^{-T} B, where B couples the current block to its successor.
//! The only shared update is at the middle block. Failed SPD pivots
//! leave the original diagonal and off-diagonal blocks untouched.
use super::{axpy_slice, dot_slice, gemm_acc, get_pool, matvec_t_sub, Mutex};

const PANEL: usize = 16;

#[derive(Default)]
pub(super) struct PackedThomas {
    m: usize,
    ld: usize,
    arms: [Arm; 2],
    middle: Vec<f64>,
}

#[derive(Default)]
struct Arm {
    blocks: Vec<Block>,
    // The negative Schur update on the middle block.
    update: Vec<f64>,
    work: Vec<f64>,
}

struct Block {
    r: Vec<f64>,
    v: Vec<f64>,
}

fn copy_diag(m: usize, ld: usize, d: &[f64], dst: &mut [f64]) {
    dst.fill(0.0);
    for (a, b) in d.chunks_exact(m).zip(dst.chunks_exact_mut(ld)) {
        b[..m].copy_from_slice(a);
    }
    for i in m..ld {
        dst[i * ld + i] = 1.0;
    }
}

// Left-looking Cholesky and the associated triangular solve. All panel
// products are rectangular packed GEMMs with no scalar remainder columns.
// The unused lower triangle of R is scratch.
fn factor_block(n: usize, r: &mut [f64], mut v: Option<&mut [f64]>, work: &mut [f64]) -> bool {
    for k in (0..n).step_by(PANEL) {
        let end = k + PANEL;
        let (top, bot) = r.split_at_mut(k * n);
        if k != 0 {
            for j in 0..PANEL {
                for p in 0..k {
                    work[j * k + p] = top[p * n + k + j];
                }
            }
            super::gemm_acc_from(
                PANEL,
                n,
                k,
                k,
                -1.0,
                &work[..PANEL * k],
                top,
                &mut bot[..PANEL * n],
            );
            if let Some(b) = v.as_deref_mut() {
                let (top, bot) = b.split_at_mut(k * n);
                gemm_acc(
                    PANEL,
                    n,
                    k,
                    -1.0,
                    &work[..PANEL * k],
                    top,
                    &mut bot[..PANEL * n],
                );
            }
        }
        for i in k..end {
            let d = r[i * n + i];
            if !(d > 1e-30 && d.is_finite()) {
                return false;
            }
            let root = d.sqrt();
            let inv = root.recip();
            r[i * n + i] = root;
            let (top, bot) = r.split_at_mut((i + 1) * n);
            let ri = &mut top[i * n..];
            for x in &mut ri[i + 1..] {
                *x *= inv;
            }
            if let Some(b) = v.as_deref_mut() {
                let (top, bot) = b.split_at_mut((i + 1) * n);
                let vi = &mut top[i * n..];
                for x in vi.iter_mut() {
                    *x *= inv;
                }
                for (j, row) in (i + 1..end).zip(bot.chunks_exact_mut(n)) {
                    axpy_slice(-ri[j], vi, row);
                }
            }
            for (j, row) in (i + 1..end).zip(bot.chunks_exact_mut(n)) {
                axpy_slice(-ri[j], &ri[j..], &mut row[j..]);
            }
        }
    }
    true
}

impl Arm {
    fn factor(
        &mut self,
        m: usize,
        n: usize,
        diag: &[Vec<f64>],
        sub: &[Vec<f64>],
        reverse: bool,
    ) -> bool {
        let mid = diag.len() / 2;
        let count = if reverse { diag.len() - 1 - mid } else { mid };
        let index = |i: usize| if reverse { diag.len() - 1 - i } else { i };
        self.blocks.resize_with(count, || Block {
            r: vec![0.0; n * n],
            v: vec![0.0; n * n],
        });
        self.work.resize(n * n, 0.0);
        self.update.resize(n * n, 0.0);
        self.update.fill(0.0);
        if count == 0 {
            return true;
        }
        copy_diag(m, n, &diag[index(0)], &mut self.blocks[0].r);
        for i in 0..count {
            let (prev, rest) = self.blocks.split_at_mut(i + 1);
            let Block { r, v } = &mut prev[i];
            let j = index(i);
            let link = &sub[if reverse { j - 1 } else { j }];
            v.fill(0.0);
            for (a, row) in link.chunks_exact(m).enumerate() {
                if reverse {
                    v[a * n..a * n + m].copy_from_slice(row);
                } else {
                    for (b, &value) in row.iter().enumerate() {
                        v[b * n + a] = value;
                    }
                }
            }
            if !factor_block(n, r, Some(v), &mut self.work) {
                return false;
            }
            let next = if let Some(block) = rest.first_mut() {
                copy_diag(m, n, &diag[index(i + 1)], &mut block.r);
                &mut block.r
            } else {
                &mut self.update
            };
            super::transpose_sq(n, v, &mut self.work);
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
                // All operands are complete n x n matrices in distinct buffers.
                unsafe {
                    super::syrk_at_a_acc_avx512(n, n, -1., &self.work, v, next);
                }
                continue;
            }
            gemm_acc(n, n, n, -1., &self.work, v, next);
        }
        true
    }
}

fn forward(n: usize, r: &[f64], x: &mut [f64]) {
    for i in 0..n {
        x[i] /= r[i * n + i];
        axpy_slice(-x[i], &r[i * n + i + 1..(i + 1) * n], &mut x[i + 1..]);
    }
}

fn backward(n: usize, r: &[f64], x: &mut [f64]) {
    for i in (0..n).rev() {
        x[i] = (x[i] - dot_slice(&r[i * n + i + 1..(i + 1) * n], &x[i + 1..])) / r[i * n + i];
    }
}

impl PackedThomas {
    pub(super) fn mem_bytes(&self) -> usize {
        let mut len = self.middle.capacity();
        for arm in &self.arms {
            len += arm.work.capacity() + arm.update.capacity();
            for block in &arm.blocks {
                len += block.r.capacity() + block.v.capacity();
            }
        }
        len * std::mem::size_of::<f64>()
    }

    pub(super) fn factor(
        &mut self,
        m: usize,
        diag: &[Vec<f64>],
        sub: &[Vec<f64>],
        threads: usize,
    ) -> bool {
        let n = m.next_multiple_of(PANEL);
        if self.ld != n {
            self.arms = Default::default();
        }
        self.ld = n;
        self.m = m;
        let [left, right] = &mut self.arms;
        if let Some(pool) = (threads > 1).then(|| get_pool(threads)).flatten() {
            // One distinct arm per task. The two locks are never contended.
            let jobs = [Mutex::new(left), Mutex::new(right)];
            let ok = std::sync::atomic::AtomicBool::new(true);
            pool.run_chunks(2, 2, |i| {
                if !jobs[i].lock().unwrap().factor(m, n, diag, sub, i == 1) {
                    ok.store(false, std::sync::atomic::Ordering::Relaxed);
                }
            });
            if !ok.into_inner() {
                return false;
            }
        } else if !left.factor(m, n, diag, sub, false) || !right.factor(m, n, diag, sub, true) {
            return false;
        }
        self.middle.resize(n * n, 0.0);
        copy_diag(m, n, &diag[diag.len() / 2], &mut self.middle);
        for arm in &self.arms {
            axpy_slice(1.0, &arm.update, &mut self.middle);
        }
        factor_block(n, &mut self.middle, None, &mut self.arms[0].work)
    }

    pub(super) fn solve(&self, nrhs: usize, rhs: &mut [f64]) {
        let (m, n) = (self.m, self.ld);
        let mid = self.arms[0].blocks.len();
        let count = mid + 1 + self.arms[1].blocks.len();
        let mut x = vec![0.; count * n];
        for col in 0..nrhs {
            for (src, dst) in rhs.chunks_exact(m * nrhs).zip(x.chunks_exact_mut(n)) {
                for j in 0..m {
                    dst[j] = src[j * nrhs + col];
                }
                dst[m..].fill(0.0);
            }
            for (side, arm) in self.arms.iter().enumerate() {
                for (i, b) in arm.blocks.iter().enumerate() {
                    let (cur, next) = neighbours(&mut x, n, i, side != 0);
                    forward(n, &b.r, cur);
                    matvec_t_sub(n, n, &b.v, cur, next);
                }
            }
            let center = &mut x[mid * n..(mid + 1) * n];
            forward(n, &self.middle, center);
            backward(n, &self.middle, center);
            for (side, arm) in self.arms.iter().enumerate() {
                for (i, b) in arm.blocks.iter().enumerate().rev() {
                    let (cur, next) = neighbours(&mut x, n, i, side != 0);
                    for (dst, row) in cur.iter_mut().zip(b.v.chunks_exact(n)) {
                        *dst -= dot_slice(row, next);
                    }
                    backward(n, &b.r, cur);
                }
            }
            for (dst, src) in rhs.chunks_exact_mut(m * nrhs).zip(x.chunks_exact(n)) {
                for j in 0..m {
                    dst[j * nrhs + col] = src[j];
                }
            }
        }
    }
}

fn neighbours(x: &mut [f64], n: usize, i: usize, reverse: bool) -> (&mut [f64], &mut [f64]) {
    if reverse {
        let (a, b) = x.split_at_mut(x.len() - (i + 1) * n);
        let len = a.len();
        (&mut b[..n], &mut a[len - n..])
    } else {
        let (a, b) = x.split_at_mut((i + 1) * n);
        (&mut a[i * n..], &mut b[..n])
    }
}
