use super::{options, Complex as C, Error, Network};
use native_lu::{ComplexCscMatrix, ComplexLuSolver};

/// Positive-sequence source impedance at the fundamental, on the grid base.
/// The internal source voltage is held fixed for the incremental solve.
#[derive(Clone, Copy, Debug)]
pub struct Source {
    pub bus: usize,
    pub impedance: C,
}

#[derive(Clone, Copy, Debug)]
pub struct Impedance {
    pub bus: usize,
    pub order: f64,
    pub value: C,
    pub backward_error: f64,
}

#[derive(Clone, Debug)]
pub struct Fault {
    pub driving_point: Impedance,
    pub current: C,
    pub voltage: Vec<C>,
}

/// All-bus balanced three-phase fault currents and driving-point impedances.
#[derive(Clone, Debug)]
pub struct AllBusFaults {
    /// Driving-point impedance `Z_ii = (Y_bus^-1)_ii` at every bus (per unit).
    pub driving_point: Vec<C>,
    /// Balanced fault current `I_fault,i = V_i / (Z_ii + Z_f)` at every bus (per unit).
    pub current: Vec<C>,
}

impl Network {
    // Frequency is a multiple of the fundamental. Resistances and tap
    // phasors stay fixed. Negative shunt susceptances model reactors.
    // A negative series leg can belong to a transformer equivalent.
    // Only branches explicitly marked as capacitors use X/h.
    fn admittance_at(
        &self,
        sources: &[Source],
        order: f64,
        capacitors: &[bool],
        a: &mut ComplexCscMatrix,
    ) -> Result<(), Error> {
        if sources.is_empty() || !order.is_finite() || order <= 0. {
            return Err(Error::Invalid(
                "supply impedances and a positive harmonic order are required",
            ));
        }
        a.values.fill(C::ZERO);
        for (&p, &z) in self.diag.iter().zip(&self.shunt) {
            a.values[p] = C::new(
                z.re,
                if z.im < 0. {
                    z.im / order
                } else {
                    z.im * order
                },
            );
        }
        for (k, (b, ix)) in self.branches.iter().zip(&self.slots).enumerate() {
            let cap = !capacitors.is_empty() && capacitors[k];
            let x = if cap { b.x / order } else { b.x * order };
            if !b.r.hypot(x).is_finite() || (b.x != 0. && x == 0.) {
                return Err(Error::NonFinite);
            }
            for (&p, z) in ix.iter().zip(b.frequency_stamp(order, cap)) {
                a.values[p] += z;
            }
        }
        for &Source { bus, impedance: z } in sources {
            if bus >= self.buses() || !z.is_finite() || z == C::ZERO {
                return Err(Error::Invalid("invalid source bus or impedance"));
            }
            let impedance = C::new(
                z.re,
                if z.im < 0. {
                    z.im / order
                } else {
                    z.im * order
                },
            );
            if !impedance.is_finite() || impedance == C::ZERO {
                return Err(Error::NonFinite);
            }
            a.values[self.diag[bus]] += impedance.recip();
        }
        if !a.values.iter().all(|z| z.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(())
    }

    /// Solve Y(h) Z(:,k) = e_k without assuming reciprocal off-diagonals.
    /// Each frequency reuses the symbolic factorization. Output order is
    /// frequency first, then the requested bus order.
    pub fn impedance_sweep(
        &self,
        sources: &[Source],
        orders: &[f64],
        buses: &[usize],
    ) -> Result<Vec<Impedance>, Error> {
        self.impedance_sweep_with_caps(sources, orders, buses, &[])
    }

    /// Scale specified series capacitors as X/h. Other branch reactances
    /// follow X*h, including negative transformer equivalent legs.
    pub fn impedance_sweep_with_caps(
        &self,
        sources: &[Source],
        orders: &[f64],
        buses: &[usize],
        series_capacitors: &[usize],
    ) -> Result<Vec<Impedance>, Error> {
        let mut out = Vec::new();
        self.sweep(sources, orders, buses, series_capacitors, Some(&mut out))?;
        Ok(out)
    }

    /// Driving-point values in frequency-major, then requested bus order.
    /// Unlike `impedance_sweep_with_caps`, this does not request full-column
    /// residuals. Broad sweeps can therefore use guarded selected inversion.
    pub fn impedance_values_with_caps(
        &self,
        sources: &[Source],
        orders: &[f64],
        buses: &[usize],
        series_capacitors: &[usize],
    ) -> Result<Vec<C>, Error> {
        self.sweep(sources, orders, buses, series_capacitors, None)
    }

    fn capacitor_mask(&self, series_capacitors: &[usize]) -> Result<Vec<bool>, Error> {
        let mut caps = vec![false; self.branches.len()];
        for &k in series_capacitors {
            if k >= caps.len() || self.branches[k].x >= 0. {
                return Err(Error::Invalid(
                    "a series capacitor needs negative reactance",
                ));
            }
            caps[k] = true;
        }
        Ok(caps)
    }

    fn sweep(
        &self,
        sources: &[Source],
        orders: &[f64],
        buses: &[usize],
        series_capacitors: &[usize],
        mut checked: Option<&mut Vec<Impedance>>,
    ) -> Result<Vec<C>, Error> {
        if orders.is_empty() || buses.is_empty() || buses.iter().any(|&i| i >= self.buses()) {
            return Err(Error::Invalid("invalid impedance sweep"));
        }
        let caps = self.capacitor_mask(series_capacitors)?;
        let n = self.buses();
        let mut a = self.base.clone();
        let mut lu: Option<ComplexLuSolver> = None;
        #[cfg(feature = "native-hsl")]
        let mut hsl = None;
        let mut rhs = Vec::new();
        let mut col = Vec::new();
        let mut out = Vec::new();
        for &order in orders {
            self.admittance_at(sources, order, &caps, &mut a)?;
            #[cfg(feature = "native-hsl")]
            if checked.is_none() && buses.len() >= 32 {
                if let Some(diag) = solve_diagonal_hsl(&a, &mut hsl) {
                    out.extend(buses.iter().map(|&i| diag[i]));
                    continue;
                }
            }
            // A change of frequency can invalidate the original pivots.
            // Reanalyze on failure, including when HSL handled earlier orders.
            if !lu
                .as_mut()
                .is_some_and(|s| s.refactor_values(&a.values).is_ok())
            {
                lu = Some(ComplexLuSolver::analyze_and_factor(&a, options())?);
            }
            let solver = lu.as_mut().unwrap();
            for batch in buses.chunks(8) {
                rhs.resize(batch.len() * n, C::ZERO);
                col.resize(rhs.len(), C::ZERO);
                for (b, &bus) in rhs.chunks_exact_mut(n).zip(batch) {
                    b[bus] = C::ONE;
                }
                solver.solve_multi_rhs_into(&rhs, batch.len(), &mut col)?;
                for ((x, b), &bus) in col.chunks_exact(n).zip(rhs.chunks_exact_mut(n)).zip(batch) {
                    if !x.iter().all(|z| z.is_finite()) {
                        return Err(Error::NonFinite);
                    }
                    if let Some(entries) = checked.as_mut() {
                        let error = a.backward_error(x, b);
                        if !error.is_finite() {
                            return Err(Error::NonFinite);
                        }
                        entries.push(Impedance {
                            bus,
                            order,
                            value: x[bus],
                            backward_error: error,
                        });
                    } else {
                        out.push(x[bus]);
                    }
                    b[bus] = C::ZERO;
                }
            }
        }
        Ok(out)
    }

    /// Balanced three-phase fault. Constant pre-fault current injections
    /// are held fixed and the fault draws V0[k] / (Zkk + Zfault).
    pub fn three_phase_fault(
        &self,
        sources: &[Source],
        initial: &[C],
        bus: usize,
        fault_z: C,
    ) -> Result<Fault, Error> {
        if bus >= self.buses()
            || initial.len() != self.buses()
            || initial.iter().any(|z| !z.is_finite())
            || !fault_z.is_finite()
        {
            return Err(Error::Invalid("invalid fault data"));
        }
        let mut a = self.base.clone();
        self.admittance_at(sources, 1., &[], &mut a)?;
        let mut lu = ComplexLuSolver::analyze_and_factor(&a, options())?;
        let mut rhs = vec![C::ZERO; self.buses()];
        rhs[bus] = C::ONE;
        let z = lu.solve(&rhs)?;
        let denom = z[bus] + fault_z;
        if denom == C::ZERO || !denom.is_finite() {
            return Err(Error::Invalid("invalid total fault impedance"));
        }
        let current = initial[bus] / denom;
        let voltage: Vec<_> = initial
            .iter()
            .zip(&z)
            .map(|(&v, &d)| v - d * current)
            .collect();
        let backward_error = a.backward_error(&z, &rhs);
        if !current.is_finite()
            || !backward_error.is_finite()
            || voltage.iter().any(|v| !v.is_finite())
        {
            return Err(Error::NonFinite);
        }
        Ok(Fault {
            driving_point: Impedance {
                bus,
                order: 1.,
                value: z[bus],
                backward_error,
            },
            current,
            voltage,
        })
    }

    /// All-bus driving-point impedances `Z_ii = (Y_bus(h)^-1)_ii` at harmonic `order`.
    ///
    /// Uses one-pass complex selected inversion (`native-hsl` `ComplexSolver::inv_diag`)
    /// when `Y_bus` is complex symmetric (plus a low-rank Woodbury update when a small
    /// number of phase-shifting transformers break symmetry), falling back cleanly to
    /// `native-lu` `ComplexLuSolver` otherwise or when compiled without `native-hsl`.
    pub fn driving_point_impedances(
        &self,
        sources: &[Source],
        order: f64,
    ) -> Result<Vec<C>, Error> {
        self.driving_point_impedances_with_caps(sources, order, &[])
    }

    /// All-bus driving-point impedances `Z_ii = (Y_bus(h)^-1)_ii`, scaling the
    /// specified series capacitors as `X / h`.
    pub fn driving_point_impedances_with_caps(
        &self,
        sources: &[Source],
        order: f64,
        series_capacitors: &[usize],
    ) -> Result<Vec<C>, Error> {
        let caps = self.capacitor_mask(series_capacitors)?;
        let mut a = self.base.clone();
        self.admittance_at(sources, order, &caps, &mut a)?;
        solve_diagonal(&a)
    }

    /// Balanced three-phase fault currents `I_fault,i = V_i / (Z_ii + Z_f)` and
    /// driving-point impedances `Z_ii = (Y_bus^-1)_ii` at every bus simultaneously.
    pub fn all_bus_faults(
        &self,
        sources: &[Source],
        initial: &[C],
        fault_z: C,
    ) -> Result<AllBusFaults, Error> {
        let n = self.buses();
        if initial.len() != n
            || initial.iter().any(|z| !z.is_finite())
            || !fault_z.is_finite()
        {
            return Err(Error::Invalid("invalid fault data"));
        }
        let driving_point = self.driving_point_impedances(sources, 1.)?;
        let mut current = Vec::with_capacity(n);
        for (&v, &z) in initial.iter().zip(&driving_point) {
            let denom = z + fault_z;
            if denom == C::ZERO || !denom.is_finite() {
                return Err(Error::Invalid("invalid total fault impedance"));
            }
            let i_fault = v / denom;
            if !i_fault.is_finite() {
                return Err(Error::NonFinite);
            }
            current.push(i_fault);
        }
        Ok(AllBusFaults {
            driving_point,
            current,
        })
    }
}

fn solve_diagonal(a: &ComplexCscMatrix) -> Result<Vec<C>, Error> {
    #[cfg(feature = "native-hsl")]
    if let Some(diag) = solve_diagonal_hsl(a, &mut None) {
        return Ok(diag);
    }
    solve_diagonal_lu(a)
}

fn solve_diagonal_lu(a: &ComplexCscMatrix) -> Result<Vec<C>, Error> {
    let n = a.n_rows;
    let mut lu = ComplexLuSolver::analyze_and_factor(a, options())?;
    let mut rhs = vec![C::ZERO; n];
    let mut col = vec![C::ZERO; n];
    let mut diag = Vec::with_capacity(n);
    for bus in 0..n {
        rhs[bus] = C::ONE;
        lu.solve_into(&rhs, &mut col)?;
        let z = col[bus];
        if !z.is_finite() {
            return Err(Error::NonFinite);
        }
        diag.push(z);
        rhs[bus] = C::ZERO;
    }
    Ok(diag)
}

#[cfg(feature = "native-hsl")]
fn solve_diagonal_hsl(
    a: &ComplexCscMatrix,
    cached: &mut Option<native_hsl::ComplexSolver>,
) -> Option<Vec<C>> {
    use native_hsl::{
        Complex64 as HslC, ComplexCscMatrix as HslCsc, ComplexMatrixType, ComplexSolver,
        SolverOptions,
    };

    const MAX_WOODBURY_RANK: usize = 64;
    const MAX_WOODBURY_COND: f64 = 1e6;
    const MAX_AMP_RATIO: f64 = 1e6;
    const MAX_BACKWARD_ERR: f64 = 1e-12;
    const MAX_DIAG_REL_DIFF: f64 = 1e-10;
    const MAX_AZ_DIAG_ERR: f64 = 1e-10;

    let n = a.n_rows;
    if n == 0 || n != a.n_cols {
        return None;
    }

    // Build lower-triangular symmetric part Y_sym = (Y + Y^T) / 2 and collect any
    // skew-symmetric off-diagonal pairs delta = (Y_ij - Y_ji) / 2 for i > j in O(nnz).
    let mut col_cursor: Vec<usize> = a.col_ptr[..n].to_vec();
    let nnz_lower = (a.values.len() + n) / 2;
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::with_capacity(nnz_lower);
    let mut values = Vec::with_capacity(nnz_lower);
    let mut asym: Vec<(usize, usize, HslC)> = Vec::new();
    col_ptr.push(0);

    for j in 0..n {
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            if i < j {
                continue;
            }
            if i == j {
                let v = a.values[p];
                row_idx.push(i);
                values.push(HslC::new(v.re, v.im));
            } else {
                let q = col_cursor[i];
                if q >= a.col_ptr[i + 1] || a.row_idx[q] != j {
                    return None;
                }
                col_cursor[i] = q + 1;
                let y_lo = a.values[p]; // Y[i, j]
                let y_up = a.values[q]; // Y[j, i]
                row_idx.push(i);
                if y_lo == y_up {
                    values.push(HslC::new(y_lo.re, y_lo.im));
                } else {
                    let sym = HslC::new(
                        0.5 * y_lo.re + 0.5 * y_up.re,
                        0.5 * y_lo.im + 0.5 * y_up.im,
                    );
                    let delta = HslC::new(
                        0.5 * y_lo.re - 0.5 * y_up.re,
                        0.5 * y_lo.im - 0.5 * y_up.im,
                    );
                    values.push(sym);
                    asym.push((i, j, delta));
                }
            }
        }
        col_ptr.push(row_idx.len());
    }

    // Check Woodbury rank before factoring if phase shifters break symmetry.
    let mut touched: Vec<usize> = Vec::new();
    if !asym.is_empty() {
        touched.reserve(asym.len() * 2);
        for &(i, j, _) in &asym {
            touched.push(i);
            touched.push(j);
        }
        touched.sort_unstable();
        touched.dedup();
        let r = touched.len();
        if r > MAX_WOODBURY_RANK || r.saturating_mul(4) >= n {
            return None;
        }
    }

    let mat = HslCsc::from_lower_csc(n, col_ptr, row_idx, values).ok()?;
    let opts = SolverOptions {
        num_threads: 1,
        ..SolverOptions::default()
    };
    // ComplexSolver::factor reuses symbolic analysis on matching CSC patterns.
    if cached.is_none() {
        *cached = Some(ComplexSolver::new(ComplexMatrixType::Symmetric, opts).ok()?);
    }
    let solver = cached.as_mut()?;
    solver.factor(&mat).ok()?;
    let z_sel = solver.selected_inv().ok()?;
    // Extract the diagonal and verify (Y_sym * Z_sym)_ii = 1 across every bus in O(nnz).
    // This catches localized lossless/resonant inaccuracies that a small bus sample could miss.
    let mut diag = vec![HslC::ZERO; n];
    let mut az_diag = vec![HslC::ZERO; n];
    for j in 0..n {
        let z_rows = &z_sel.row_idx[z_sel.col_ptr[j]..z_sel.col_ptr[j + 1]];
        let z_vals = &z_sel.values[z_sel.col_ptr[j]..z_sel.col_ptr[j + 1]];
        for p in mat.col_ptr[j]..mat.col_ptr[j + 1] {
            let i = mat.row_idx[p];
            let q = z_rows.binary_search(&i).ok()?;
            let y_ij = mat.values[p];
            let z_ij = z_vals[q];
            if i == j {
                diag[j] = z_ij;
            }
            let prod = y_ij * z_ij;
            az_diag[i] += prod;
            if i != j {
                az_diag[j] += prod;
            }
        }
    }
    for i in 0..n {
        let z = diag[i];
        let err = (az_diag[i] - HslC::ONE).norm();
        if !z.is_finite() || !err.is_finite() || err > MAX_AZ_DIAG_ERR {
            return None;
        }
    }

    // Keep Woodbury factors around for untouched-bus sampled verification when asymmetric.
    let mut w_saved: Vec<HslC> = Vec::new();
    let mut m_saved: Vec<HslC> = Vec::new();

    if !asym.is_empty() {
        // Y = Y_sym + E_S K E_S^T with Y_sym^T = Y_sym and K^T = -K.
        // By Woodbury: Y^-1 = Y_sym^-1 - W M W^T, where
        //   W = Y_sym^-1 E_S (n x r), C = E_S^T W (r x r), (I_r + K C) M = K,
        //   G = (I_r + K C)^-1, and the corrected touched columns are Y^-1 E_S = W G.
        // Hence (Y^-1)_ii = (Y_sym^-1)_ii - w_i^T M w_i.
        let r = touched.len();
        let mut e_s = vec![HslC::ZERO; n * r];
        for (col, &bus) in touched.iter().enumerate() {
            e_s[col * n + bus] = HslC::ONE;
        }
        let w = solver.solve_batch(&e_s, r).ok()?;
        if w.iter().any(|z| !z.is_finite()) {
            return None;
        }

        let mut k_mat = vec![HslC::ZERO; r * r];
        for &(i, j, delta) in &asym {
            let a_idx = touched.binary_search(&i).ok()?;
            let b_idx = touched.binary_search(&j).ok()?;
            k_mat[a_idx * r + b_idx] += delta;
            k_mat[b_idx * r + a_idx] -= delta;
        }

        let mut c_mat = vec![HslC::ZERO; r * r];
        for a_idx in 0..r {
            let bus_a = touched[a_idx];
            for b_idx in 0..r {
                c_mat[a_idx * r + b_idx] = w[b_idx * n + bus_a];
            }
        }

        let mut a_small = vec![HslC::ZERO; r * r];
        for a_idx in 0..r {
            a_small[a_idx * r + a_idx] = HslC::ONE;
            for p in 0..r {
                let kap = k_mat[a_idx * r + p];
                if kap == HslC::ZERO {
                    continue;
                }
                for b_idx in 0..r {
                    a_small[a_idx * r + b_idx] += kap * c_mat[p * r + b_idx];
                }
            }
        }

        let (m_mat, g_mat, cond_small) = dense_complex_lu_solve_and_inv(&a_small, &k_mat, r)?;
        if !cond_small.is_finite() || cond_small > MAX_WOODBURY_COND {
            return None;
        }

        let mut m_diag = [HslC::ZERO; MAX_WOODBURY_RANK];
        let mut m_sym_off = vec![HslC::ZERO; r * r];
        for a_idx in 0..r {
            m_diag[a_idx] = m_mat[a_idx * r + a_idx];
            for b_idx in (a_idx + 1)..r {
                m_sym_off[a_idx * r + b_idx] =
                    m_mat[a_idx * r + b_idx] + m_mat[b_idx * r + a_idx];
            }
        }

        let mut wi = [HslC::ZERO; MAX_WOODBURY_RANK];
        for i in 0..n {
            for a_idx in 0..r {
                wi[a_idx] = w[a_idx * n + i];
            }
            let mut corr = HslC::ZERO;
            for a_idx in 0..r {
                let wa = wi[a_idx];
                let mut acc = m_diag[a_idx] * wa;
                for b_idx in (a_idx + 1)..r {
                    acc += m_sym_off[a_idx * r + b_idx] * wi[b_idx];
                }
                corr += wa * acc;
            }
            let base = diag[i];
            let updated = base - corr;
            if !updated.is_finite() {
                return None;
            }
            // Fall back to full LU if the Woodbury correction suffers severe cancellation.
            let scale = base.norm() + corr.norm();
            if scale > 0.0 && updated.norm() < 1e-4 * scale {
                return None;
            }
            diag[i] = updated;
        }

        // Verify every corrected touched column Z_S[:, col] = (W * G)[:, col] directly
        // against the original admittance matrix Y_bus (`a`). This catches ill-conditioned
        // Y_sym / Schur complements that pass small-matrix backward error alone.
        let mut z_col = vec![C::ZERO; n];
        let mut rhs_e = vec![C::ZERO; n];
        for (col, &bus) in touched.iter().enumerate() {
            let mut z_norm = 0.0_f64;
            let mut w_norm = 0.0_f64;
            for i in 0..n {
                let mut acc = HslC::ZERO;
                for p in 0..r {
                    acc += w[p * n + i] * g_mat[p * r + col];
                }
                if !acc.is_finite() {
                    return None;
                }
                z_col[i] = C::new(acc.re, acc.im);
                z_norm = z_norm.max(acc.norm());
                w_norm = w_norm.max(w[col * n + i].norm());
            }
            if w_norm > MAX_AMP_RATIO * z_norm.max(1e-30) {
                return None;
            }
            let d = diag[bus];
            let d_diff = (z_col[bus] - C::new(d.re, d.im)).norm();
            if !d_diff.is_finite() || d_diff > MAX_DIAG_REL_DIFF * z_col[bus].norm().max(1.0) {
                return None;
            }
            rhs_e[bus] = C::ONE;
            let berr = a.backward_error(&z_col, &rhs_e);
            rhs_e[bus] = C::ZERO;
            if !berr.is_finite() || berr > MAX_BACKWARD_ERR {
                return None;
            }
        }

        w_saved = w;
        m_saved = m_mat;
    }

    // Sampled bus backward-error verification against the original Y_bus (`a`).
    // Covers both pure-symmetric (e.g. lossless/resonant grids) and untouched buses
    // in asymmetric grids, including the extremal diagonal entries.
    let mut min_bus = 0usize;
    let mut max_bus = 0usize;
    let mut min_norm = diag[0].norm();
    let mut max_norm = min_norm;
    for (i, z) in diag.iter().enumerate().skip(1) {
        let nm = z.norm();
        if nm < min_norm {
            min_norm = nm;
            min_bus = i;
        }
        if nm > max_norm {
            max_norm = nm;
            max_bus = i;
        }
    }
    let mut sample = Vec::with_capacity(5);
    for cand in [0, n / 2, n - 1, min_bus, max_bus] {
        if !sample.contains(&cand) && touched.binary_search(&cand).is_err() {
            sample.push(cand);
        }
    }
    if !sample.is_empty() {
        let k = sample.len();
        let mut e_sample = vec![HslC::ZERO; n * k];
        for (col, &bus) in sample.iter().enumerate() {
            e_sample[col * n + bus] = HslC::ONE;
        }
        let y_sample = solver.solve_batch(&e_sample, k).ok()?;
        let mut z_col = vec![C::ZERO; n];
        let mut rhs_e = vec![C::ZERO; n];
        let r = touched.len();
        let mut m_wu = [HslC::ZERO; MAX_WOODBURY_RANK];
        for (col, &bus) in sample.iter().enumerate() {
            let y_slice = &y_sample[col * n..(col + 1) * n];
            if r > 0 {
                for p in 0..r {
                    let mut acc = HslC::ZERO;
                    for q in 0..r {
                        acc += m_saved[p * r + q] * y_slice[touched[q]];
                    }
                    m_wu[p] = acc;
                }
                let mut z_norm = 0.0_f64;
                let mut y_norm = 0.0_f64;
                for i in 0..n {
                    let mut corr = HslC::ZERO;
                    for p in 0..r {
                        corr += w_saved[p * n + i] * m_wu[p];
                    }
                    let val = y_slice[i] - corr;
                    if !val.is_finite() {
                        return None;
                    }
                    z_col[i] = C::new(val.re, val.im);
                    z_norm = z_norm.max(val.norm());
                    y_norm = y_norm.max(y_slice[i].norm());
                }
                if y_norm > MAX_AMP_RATIO * z_norm.max(1e-30) {
                    return None;
                }
            } else {
                for i in 0..n {
                    let val = y_slice[i];
                    if !val.is_finite() {
                        return None;
                    }
                    z_col[i] = C::new(val.re, val.im);
                }
            }
            let d = diag[bus];
            let d_diff = (z_col[bus] - C::new(d.re, d.im)).norm();
            if !d_diff.is_finite() || d_diff > MAX_DIAG_REL_DIFF * z_col[bus].norm().max(1.0) {
                return None;
            }
            rhs_e[bus] = C::ONE;
            let berr = a.backward_error(&z_col, &rhs_e);
            rhs_e[bus] = C::ZERO;
            if !berr.is_finite() || berr > MAX_BACKWARD_ERR {
                return None;
            }
        }
    }

    let mut out = Vec::with_capacity(n);
    for z in diag {
        if !z.is_finite() {
            return None;
        }
        out.push(C::new(z.re, z.im));
    }
    Some(out)
}

/// Solve `A * X = B` and `A * G = I` for dense row-major `r x r` complex matrices
/// with partial pivoting, one step of iterative refinement, backward-error checks,
/// and infinity-norm condition number `||A||_inf * ||A^-1||_inf`.
#[cfg(feature = "native-hsl")]
fn dense_complex_lu_solve_and_inv(
    a: &[native_hsl::Complex64],
    b: &[native_hsl::Complex64],
    r: usize,
) -> Option<(Vec<native_hsl::Complex64>, Vec<native_hsl::Complex64>, f64)> {
    use native_hsl::Complex64 as HslC;

    let mut lu = a.to_vec();
    let mut piv: Vec<usize> = (0..r).collect();

    for k in 0..r {
        let mut best_row = k;
        let mut best_val = lu[k * r + k].norm();
        for i in (k + 1)..r {
            let v = lu[i * r + k].norm();
            if v > best_val {
                best_val = v;
                best_row = i;
            }
        }
        if best_val == 0.0 || !best_val.is_finite() {
            return None;
        }
        if best_row != k {
            piv.swap(k, best_row);
            for j in 0..r {
                lu.swap(k * r + j, best_row * r + j);
            }
        }
        let diag = lu[k * r + k];
        for i in (k + 1)..r {
            let factor = lu[i * r + k] / diag;
            if !factor.is_finite() {
                return None;
            }
            lu[i * r + k] = factor;
            for j in (k + 1)..r {
                let ukj = lu[k * r + j];
                lu[i * r + j] -= factor * ukj;
            }
        }
    }

    let solve_vec = |rhs: &[HslC], out: &mut [HslC]| -> Option<()> {
        for i in 0..r {
            out[i] = rhs[piv[i]];
        }
        for i in 0..r {
            let mut sum = out[i];
            for k in 0..i {
                sum -= lu[i * r + k] * out[k];
            }
            out[i] = sum;
        }
        for i in (0..r).rev() {
            let mut sum = out[i];
            for k in (i + 1)..r {
                sum -= lu[i * r + k] * out[k];
            }
            let v = sum / lu[i * r + i];
            if !v.is_finite() {
                return None;
            }
            out[i] = v;
        }
        Some(())
    };

    let mut a_inf = 0.0_f64;
    for i in 0..r {
        let row_sum: f64 = (0..r).map(|j| a[i * r + j].norm()).sum();
        if row_sum > a_inf {
            a_inf = row_sum;
        }
    }

    let mut rhs_col = vec![HslC::ZERO; r];
    let mut sol_col = vec![HslC::ZERO; r];
    let mut res_col = vec![HslC::ZERO; r];
    let mut corr_col = vec![HslC::ZERO; r];

    let mut solve_refined = |rhs_col: &[HslC], sol_col: &mut [HslC]| -> Option<()> {
        solve_vec(rhs_col, sol_col)?;
        for i in 0..r {
            let mut ax = HslC::ZERO;
            for j in 0..r {
                ax += a[i * r + j] * sol_col[j];
            }
            res_col[i] = rhs_col[i] - ax;
        }
        solve_vec(&res_col, &mut corr_col)?;
        for i in 0..r {
            sol_col[i] += corr_col[i];
            if !sol_col[i].is_finite() {
                return None;
            }
        }
        let mut res_norm = 0.0_f64;
        let mut x_norm = 0.0_f64;
        let mut b_norm = 0.0_f64;
        for i in 0..r {
            let mut ax = HslC::ZERO;
            for j in 0..r {
                ax += a[i * r + j] * sol_col[j];
            }
            res_norm = res_norm.max((rhs_col[i] - ax).norm());
            x_norm = x_norm.max(sol_col[i].norm());
            b_norm = b_norm.max(rhs_col[i].norm());
        }
        let tol = 1e-10 * (a_inf * x_norm + b_norm);
        if !res_norm.is_finite() || res_norm > tol.max(1e-15) {
            return None;
        }
        Some(())
    };

    let mut x = vec![HslC::ZERO; r * r];
    for col in 0..r {
        for i in 0..r {
            rhs_col[i] = b[i * r + col];
        }
        solve_refined(&rhs_col, &mut sol_col)?;
        for i in 0..r {
            x[i * r + col] = sol_col[i];
        }
    }

    let mut g = vec![HslC::ZERO; r * r];
    for col in 0..r {
        rhs_col.fill(HslC::ZERO);
        rhs_col[col] = HslC::ONE;
        solve_refined(&rhs_col, &mut sol_col)?;
        for i in 0..r {
            g[i * r + col] = sol_col[i];
        }
    }

    let mut g_inf = 0.0_f64;
    for i in 0..r {
        let row_sum: f64 = (0..r).map(|j| g[i * r + j].norm()).sum();
        if row_sum > g_inf {
            g_inf = row_sum;
        }
    }
    let cond_inf = a_inf * g_inf;

    Some((x, g, cond_inf))
}
