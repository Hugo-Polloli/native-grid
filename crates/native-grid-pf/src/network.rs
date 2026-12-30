use super::{Complex as C, Error};
use native_grid_core::{connected_components, find_bridges, BranchAdmittance};
use native_lu::ComplexCscMatrix;

/// A series impedance and total line charging with an ideal from-side tap.
#[derive(Clone, Copy, Debug)]
pub struct Branch {
    pub from: usize,
    pub to: usize,
    pub r: f64,
    pub x: f64,
    pub charging: f64,
    pub tap: f64,
    pub shift: f64,
}

impl Branch {
    pub fn admittance(&self, order: f64) -> [C; 4] {
        self.frequency_stamp(order, false)
    }

    pub(crate) fn frequency_stamp(&self, order: f64, capacitor: bool) -> [C; 4] {
        let y = BranchAdmittance::from_pi_model(
            self.r,
            if capacitor {
                self.x / order
            } else {
                self.x * order
            },
            if self.charging < 0. {
                self.charging / order
            } else {
                self.charging * order
            },
            self.tap,
            self.shift,
        );
        [
            C::new(y.gff, y.bff),
            C::new(y.gft, y.bft),
            C::new(y.gtt, y.btt),
            C::new(y.gtf, y.btf),
        ]
    }
}

/// One CSC slot per ordered bus pair, including parallel lines. The pattern
/// persists through outages and changes in frequency.
pub struct Network {
    pub(crate) shunt: Vec<C>,
    pub(crate) branches: Vec<Branch>,
    pub(crate) branch_y: Vec<[C; 4]>,
    pub(crate) slots: Vec<[usize; 4]>,
    pub(crate) diag: Vec<usize>,
    pub(crate) bridges: Vec<bool>,
    pub(crate) base: ComplexCscMatrix,
    pub(crate) csr_row_ptr: Vec<usize>,
    pub(crate) csr_col_idx: Vec<u32>,
    pub(crate) csr_values: Vec<C>,
    pub(crate) csr_slots: Vec<[usize; 4]>,
    /// Directly reconstructed post-outage endpoint admittances `[Y_ff, Y_ft, Y_tt, Y_tf]`
    /// for branches whose removal suffers cancellation when subtracted from `Y_base`.
    pub(crate) outage_exact: Vec<Option<[C; 4]>>,
}

impl Network {
    pub fn new(shunt: Vec<C>, branches: Vec<Branch>) -> Result<Self, Error> {
        let n = shunt.len();
        if n < 2 || shunt.iter().any(|z| !z.is_finite()) {
            return Err(Error::Invalid("invalid bus shunts"));
        }
        let mut cols: Vec<_> = (0..n).map(|i| vec![i]).collect();
        let mut ends = Vec::with_capacity(branches.len());
        let mut branch_y = Vec::with_capacity(branches.len());
        for b in &branches {
            let (i, j) = (b.from, b.to);
            let stamp = b.admittance(1.);
            if i >= n
                || j >= n
                || i == j
                || (b.r == 0. && b.x == 0.)
                || !b.r.hypot(b.x).is_finite()
                || b.tap <= 0.
                || [b.r, b.x, b.charging, b.tap, b.shift]
                    .iter()
                    .any(|x| !x.is_finite())
                || stamp.iter().any(|z| !z.is_finite())
            {
                return Err(Error::Invalid("invalid branch"));
            }
            cols[i].push(j);
            cols[j].push(i);
            ends.push([i, j]);
            branch_y.push(stamp);
        }
        if connected_components(n, &ends) != 1 {
            return Err(Error::Invalid("disconnected network"));
        }
        let bridges = find_bridges(n, &ends, None);
        let mut ptr = vec![0];
        let mut row = Vec::with_capacity(2 * branches.len() + n);
        for col in &mut cols {
            col.sort_unstable();
            col.dedup();
            row.extend_from_slice(col);
            ptr.push(row.len());
        }
        let slot = |i, j: usize| ptr[j] + row[ptr[j]..ptr[j + 1]].binary_search(&i).unwrap();
        let diag: Vec<_> = (0..n).map(|i| slot(i, i)).collect();
        let mut slots = Vec::with_capacity(branches.len());
        let mut values = vec![C::ZERO; row.len()];
        let mut slot_count = vec![0u32; row.len()];
        for (i, &z) in shunt.iter().enumerate() {
            values[diag[i]] = z;
            if z != C::ZERO {
                slot_count[diag[i]] += 1;
            }
        }
        for (b, &stamp) in branches.iter().zip(&branch_y) {
            let (i, j) = (b.from, b.to);
            let ix = [diag[i], slot(i, j), diag[j], slot(j, i)];
            for (p, z) in ix.into_iter().zip(stamp) {
                values[p] += z;
                slot_count[p] += 1;
            }
            slots.push(ix);
        }
        if values.iter().any(|z| !z.is_finite()) {
            return Err(Error::NonFinite);
        }
        // Detect branches whose removal loses precision when subtracting from Y_base
        // (e.g. a very low-impedance branch in parallel with a normal branch), and
        // reconstruct their surviving endpoint admittances directly from shunt + neighbors.
        let mut outage_exact: Vec<Option<[C; 4]>> = vec![None; branches.len()];
        let mut needs_exact = Vec::new();
        for (k, (ix, &stamp)) in slots.iter().zip(&branch_y).enumerate() {
            let mut cancel = false;
            for s in 0..4 {
                if slot_count[ix[s]] > 1 {
                    let rem = values[ix[s]] - stamp[s];
                    if stamp[s].norm() > 16.0 * rem.norm() {
                        cancel = true;
                        break;
                    }
                }
            }
            if cancel {
                needs_exact.push(k);
            }
        }
        if !needs_exact.is_empty() {
            let mut incident: Vec<Vec<usize>> = vec![Vec::new(); n];
            for (j, b) in branches.iter().enumerate() {
                incident[b.from].push(j);
                incident[b.to].push(j);
            }
            for k in needs_exact {
                let bk = branches[k];
                let (f, t) = (bk.from, bk.to);
                let mut y_ff = shunt[f];
                let mut y_ft = C::ZERO;
                let mut y_tt = shunt[t];
                let mut y_tf = C::ZERO;
                for &j in &incident[f] {
                    if j == k {
                        continue;
                    }
                    let bj = branches[j];
                    let st = branch_y[j];
                    if bj.from == f {
                        y_ff += st[0];
                        if bj.to == t {
                            y_ft += st[1];
                        }
                    } else {
                        y_ff += st[2];
                        if bj.from == t {
                            y_ft += st[3];
                        }
                    }
                }
                for &j in &incident[t] {
                    if j == k {
                        continue;
                    }
                    let bj = branches[j];
                    let st = branch_y[j];
                    if bj.from == t {
                        y_tt += st[0];
                        if bj.to == f {
                            y_tf += st[1];
                        }
                    } else {
                        y_tt += st[2];
                        if bj.from == f {
                            y_tf += st[3];
                        }
                    }
                }
                outage_exact[k] = Some([y_ff, y_ft, y_tt, y_tf]);
            }
        }
        // Build CSR view of Y_base (pattern is structurally symmetric, values
        // can differ across phase shifters: CSR row i, col j stores Y_ij).
        let csr_row_ptr = ptr.clone();
        let csr_col_idx: Vec<u32> = row.iter().map(|&r| r as u32).collect();
        let mut csr_values = vec![C::ZERO; row.len()];
        for j in 0..n {
            for p in ptr[j]..ptr[j + 1] {
                let i = row[p];
                let q = csr_row_ptr[i]
                    + csr_col_idx[csr_row_ptr[i]..csr_row_ptr[i + 1]]
                        .binary_search(&(j as u32))
                        .unwrap();
                csr_values[q] = values[p];
            }
        }
        let csr_slot = |i, j: usize| {
            csr_row_ptr[i]
                + csr_col_idx[csr_row_ptr[i]..csr_row_ptr[i + 1]]
                    .binary_search(&(j as u32))
                    .unwrap()
        };
        let csr_slots: Vec<[usize; 4]> = branches
            .iter()
            .map(|b| {
                [
                    csr_slot(b.from, b.from),
                    csr_slot(b.from, b.to),
                    csr_slot(b.to, b.to),
                    csr_slot(b.to, b.from),
                ]
            })
            .collect();
        let base = ComplexCscMatrix::new(n, n, ptr, row, values)?;
        Ok(Self {
            shunt,
            branches,
            branch_y,
            slots,
            diag,
            bridges,
            base,
            csr_row_ptr,
            csr_col_idx,
            csr_values,
            csr_slots,
            outage_exact,
        })
    }

    pub fn buses(&self) -> usize {
        self.shunt.len()
    }
    pub fn branches(&self) -> &[Branch] {
        &self.branches
    }
    pub fn bridges(&self) -> &[bool] {
        &self.bridges
    }
    pub fn y_bus(&self) -> &ComplexCscMatrix {
        &self.base
    }

    pub(crate) fn admittance(
        &self,
        outage: Option<usize>,
    ) -> Result<std::borrow::Cow<'_, [C]>, Error> {
        let Some(k) = outage else {
            return Ok(std::borrow::Cow::Borrowed(&self.base.values));
        };
        if k >= self.branches.len() {
            return Err(Error::Invalid("outage index out of range"));
        }
        if self.bridges[k] {
            return Err(Error::Island(k));
        }
        let mut values = self.base.values.clone();
        if let Some(exact) = self.outage_exact[k] {
            for (p, z) in self.slots[k].into_iter().zip(exact) {
                values[p] = z;
            }
        } else {
            for (p, z) in self.slots[k]
                .into_iter()
                .zip(self.branches[k].admittance(1.))
            {
                values[p] -= z;
            }
        }
        Ok(std::borrow::Cow::Owned(values))
    }

    /// Complex injection into the network, including fixed shunts and line charging.
    pub fn injections(&self, voltage: &[C], outage: Option<usize>) -> Result<Vec<C>, Error> {
        if voltage.len() != self.buses() {
            return Err(Error::Invalid("voltage dimension"));
        }
        if let Some(k) = outage {
            if k >= self.branches.len() {
                return Err(Error::Invalid("outage index out of range"));
            }
            if self.bridges[k] {
                return Err(Error::Island(k));
            }
        }
        let mut s = vec![C::ZERO; self.buses()];
        self.evaluate_opt(outage, voltage, &mut s)?;
        Ok(s)
    }

    #[inline]
    fn eval_csr_range(&self, start: usize, end: usize, v: &[C], s: &mut [C]) -> Result<(), Error> {
        let n = self.buses();
        assert!(end <= n && v.len() == n && s.len() == n);
        let row_ptr = &self.csr_row_ptr;
        let col_idx = &self.csr_col_idx;
        let vals = &self.csr_values;
        // Safety: Network::new guarantees every csr_col_idx[p] < n and row_ptr[n] == vals.len().
        unsafe {
            for i in start..end {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                let p0 = *row_ptr.get_unchecked(i);
                let p1 = *row_ptr.get_unchecked(i + 1);
                for p in p0..p1 {
                    let y = *vals.get_unchecked(p);
                    let vj = *v.get_unchecked(*col_idx.get_unchecked(p) as usize);
                    re += y.re * vj.re - y.im * vj.im;
                    im += y.re * vj.im + y.im * vj.re;
                }
                let vi = *v.get_unchecked(i);
                let sr = vi.re * re + vi.im * im;
                let si = vi.im * re - vi.re * im;
                if !(sr.is_finite() && si.is_finite()) {
                    return Err(Error::NonFinite);
                }
                *s.get_unchecked_mut(i) = C::new(sr, si);
            }
        }
        Ok(())
    }

    #[inline]
    fn eval_csr_row_sub(
        &self,
        i: usize,
        p_a: usize,
        dy_a: C,
        p_b: usize,
        dy_b: C,
        exact: Option<(C, C)>,
        v: &[C],
        s: &mut [C],
    ) -> Result<(), Error> {
        let p0 = self.csr_row_ptr[i];
        let p1 = self.csr_row_ptr[i + 1];
        let col_idx = &self.csr_col_idx;
        let vals = &self.csr_values;
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for p in p0..p1 {
            let y = if p == p_a {
                exact.map_or(vals[p] - dy_a, |(ea, _)| ea)
            } else if p == p_b {
                exact.map_or(vals[p] - dy_b, |(_, eb)| eb)
            } else {
                vals[p]
            };
            let vj = v[col_idx[p] as usize];
            re += y.re * vj.re - y.im * vj.im;
            im += y.re * vj.im + y.im * vj.re;
        }
        let vi = v[i];
        let sr = vi.re * re + vi.im * im;
        let si = vi.im * re - vi.re * im;
        if !(sr.is_finite() && si.is_finite()) {
            return Err(Error::NonFinite);
        }
        s[i] = C::new(sr, si);
        Ok(())
    }

    pub(crate) fn evaluate_csr(&self, v: &[C], s: &mut [C]) -> Result<(), Error> {
        self.eval_csr_range(0, self.buses(), v, s)
    }

    /// Evaluate post-outage complex bus injections without cloning Y_base,
    /// subtracting branch `outage`'s admittance before multiplying on the two
    /// endpoint rows (or using directly reconstructed surviving stamps when
    /// subtraction would suffer cancellation).
    pub(crate) fn evaluate_outage(
        &self,
        outage: usize,
        v: &[C],
        s: &mut [C],
    ) -> Result<(), Error> {
        let b = self.branches[outage];
        let (f, t) = (b.from, b.to);
        let [p_ff, p_ft, p_tt, p_tf] = self.csr_slots[outage];
        let [y_ff, y_ft, y_tt, y_tf] = self.branch_y[outage];
        let exact = self.outage_exact[outage];
        let (lo, hi) = if f < t { (f, t) } else { (t, f) };
        self.eval_csr_range(0, lo, v, s)?;
        self.eval_csr_range(lo + 1, hi, v, s)?;
        self.eval_csr_range(hi + 1, self.buses(), v, s)?;
        self.eval_csr_row_sub(
            f,
            p_ff,
            y_ff,
            p_ft,
            y_ft,
            exact.map(|e| (e[0], e[1])),
            v,
            s,
        )?;
        self.eval_csr_row_sub(
            t,
            p_tt,
            y_tt,
            p_tf,
            y_tf,
            exact.map(|e| (e[2], e[3])),
            v,
            s,
        )?;
        Ok(())
    }

    pub(crate) fn evaluate_opt(
        &self,
        outage: Option<usize>,
        v: &[C],
        s: &mut [C],
    ) -> Result<(), Error> {
        match outage {
            Some(k) => self.evaluate_outage(k, v, s),
            None => self.evaluate_csr(v, s),
        }
    }

    pub(crate) fn evaluate(&self, y: &[C], v: &[C], s: &mut [C]) -> Result<(), Error> {
        s.fill(C::ZERO);
        for (j, &vj) in v.iter().enumerate() {
            for p in self.base.col_ptr[j]..self.base.col_ptr[j + 1] {
                s[self.base.row_idx[p]] += y[p] * vj;
            }
        }
        for (si, &vi) in s.iter_mut().zip(v) {
            *si = vi * si.conj();
            if !si.is_finite() {
                return Err(Error::NonFinite);
            }
        }
        Ok(())
    }
}
