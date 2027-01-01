use super::woodbury::{validate_screen_inputs, BaseFactors, WoodburyWorkspace};
use super::{options, Complex as C, Error, Network};
use native_lu::numeric::gp_lu::{
    default_refactor_tol, gp_factor, try_refactor_same_pivots, GpFactors, GpWorkspace,
};
use native_lu::{CscMatrix, LuSolver};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BusType {
    Pq = 1,
    Pv = 2,
    Slack = 3,
}

/// All powers and reactive limits are net injections (generation minus demand).
/// The slack fixes magnitude and angle. PV buses fix P and magnitude unless
/// their aggregate reactive capability binds.
#[derive(Clone, Copy, Debug)]
pub struct Bus {
    pub kind: BusType,
    pub p: f64,
    pub q: f64,
    pub vm: f64,
    pub q_min: f64,
    pub q_max: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub tolerance: f64,
    pub max_steps: usize,
    pub reactive_limits: bool,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            tolerance: 1e-10,
            max_steps: 40,
            reactive_limits: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Solution {
    pub voltage: Vec<C>,
    pub injection: Vec<C>,
    /// -1 at the lower Q limit, +1 at the upper limit and 0 elsewhere.
    pub limited: Vec<i8>,
    pub iterations: usize,
    pub mismatch: f64,
}

/// Borrowed view of a converged power-flow solution inside a reusable worker buffer.
#[derive(Clone, Copy, Debug)]
pub struct SolutionRef<'a> {
    pub voltage: &'a [C],
    pub injection: &'a [C],
    pub limited: &'a [i8],
    pub iterations: usize,
    pub mismatch: f64,
}

impl SolutionRef<'_> {
    pub fn to_owned(&self) -> Solution {
        Solution {
            voltage: self.voltage.to_vec(),
            injection: self.injection.to_vec(),
            limited: self.limited.to_vec(),
            iterations: self.iterations,
            mismatch: self.mismatch,
        }
    }
}

pub(crate) const FIXED: usize = usize::MAX;

#[inline(always)]
pub(crate) fn fast_sin_cos(x: f64) -> (f64, f64) {
    if x.abs() < 1e-3 {
        let x2 = x * x;
        let s = x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0)));
        let c = 1.0 - x2 * (0.5 - x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0)));
        (s, c)
    } else {
        x.sin_cos()
    }
}

pub(crate) fn set_magnitude(z: C, vm: f64) -> C {
    let norm = z.norm();
    let factor = vm / norm;
    if norm.is_normal() && factor.is_normal() {
        return z * factor;
    }
    let m = z.re.abs().max(z.im.abs());
    let unit = C::new(z.re / m, z.im / m);
    unit * (vm / unit.norm())
}

// Outages share a sparse pivot sequence chosen at the intact voltages.
// Each worker only changes the numerical values. A rejected pivot or
// inaccurate solve falls back to fresh pivoting at the current iterate.
struct ScreenFactors {
    factors: GpFactors,
    workspace: GpWorkspace,
    work: Vec<f64>,
}

impl ScreenFactors {
    fn new(a: &CscMatrix) -> Option<Self> {
        let opts = options();
        let order = native_lu::ordering::compute_ordering(a, opts.ordering, 1);
        let mut workspace = GpWorkspace::with_capacity(a.n_cols);
        let factors = gp_factor(a, Some(&order.perm_c), &opts, &mut workspace).ok()?;
        Some(Self {
            factors,
            workspace,
            work: vec![0.; a.n_cols],
        })
    }

    fn solve(&mut self, a: &CscMatrix, rhs: &[f64], dx: &mut [f64]) -> bool {
        let opts = options();
        if !matches!(
            try_refactor_same_pivots(
                a,
                &mut self.factors,
                &opts,
                default_refactor_tol(&opts),
                &mut self.workspace
            ),
            Ok(true)
        ) || self.factors.solve_into(rhs, dx, &mut self.work).is_err()
        {
            return false;
        }
        // The largest entry is a lower bound for the matrix infinity norm.
        // Using it makes this residual check at least as strict and avoids
        // allocating row sums on each Newton step.
        let max_entry = f64::from_bits(
            a.values
                .iter()
                .map(|x| x.abs().to_bits())
                .max()
                .unwrap_or(0),
        );
        native_lu::numeric::solve::compute_backward_error(
            a,
            dx,
            rhs,
            &mut self.work,
            max_entry,
            false,
        ) <= opts.ir_tol
    }
}

struct Jacobian {
    kind: Vec<BusType>,
    index: Vec<[usize; 2]>,
    a: CscMatrix,
    lu: Option<LuSolver>,
    screen: Option<ScreenFactors>,
    rhs: Vec<f64>,
    dx: Vec<f64>,
}

pub(crate) fn build_jacobian_pattern(
    grid: &Network,
    bus: &[Bus],
    switchable: bool,
) -> (Vec<[usize; 2]>, Vec<usize>, Vec<usize>, usize) {
    let mut size = 0;
    let mut free = |yes| {
        if yes {
            size += 1;
            size - 1
        } else {
            FIXED
        }
    };
    let index: Vec<_> = bus
        .iter()
        .map(|b| {
            let k = b.kind;
            [
                free(k != BusType::Slack),
                free(k == BusType::Pq || (switchable && k == BusType::Pv)),
            ]
        })
        .collect();
    let mut col_ptr = vec![0];
    let mut row_idx = Vec::with_capacity(grid.base.nnz() * 4);
    for (j, pair) in index.iter().enumerate() {
        for &col in pair {
            if col == FIXED {
                continue;
            }
            for &i in &grid.base.row_idx[grid.base.col_ptr[j]..grid.base.col_ptr[j + 1]] {
                for row in index[i] {
                    if row != FIXED {
                        row_idx.push(row);
                    }
                }
            }
            col_ptr.push(row_idx.len());
        }
    }
    (index, col_ptr, row_idx, size)
}

pub(crate) fn assemble_csc_outage(
    grid: &Network,
    index: &[[usize; 2]],
    kind: &[BusType],
    outage: Option<usize>,
    v: &[C],
    s: &[C],
    a_mat: &mut CscMatrix,
) {
    let out_info = outage.map(|k| {
        let b = grid.branches[k];
        (b.from, b.to, grid.slots[k], grid.branch_y[k], grid.outage_exact[k])
    });
    for (j, &[angle, magnitude]) in index.iter().enumerate() {
        if angle == FIXED {
            continue;
        }
        let mut a = a_mat.col_ptr[angle];
        let mut m = a_mat.col_ptr[angle + 1];
        let free = kind[j] == BusType::Pq;
        let out_col = out_info.filter(|&(f, t, _, _, _)| j == f || j == t);
        let vj = v[j];
        for k in grid.base.col_ptr[j]..grid.base.col_ptr[j + 1] {
            let i = grid.base.row_idx[k];
            let [r, t] = index[i];
            if r == FIXED {
                continue;
            }
            let mut y_ij = grid.base.values[k];
            if let Some((_, _, slots, dy, exact)) = out_col {
                if k == slots[0] {
                    y_ij = exact.map_or(y_ij - dy[0], |e| e[0]);
                } else if k == slots[1] {
                    y_ij = exact.map_or(y_ij - dy[1], |e| e[1]);
                } else if k == slots[2] {
                    y_ij = exact.map_or(y_ij - dy[2], |e| e[2]);
                } else if k == slots[3] {
                    y_ij = exact.map_or(y_ij - dy[3], |e| e[3]);
                }
            }
            let z = v[i] * (y_ij * vj).conj();
            let own = if i == j { s[i] } else { C::ZERO };
            let da = C::new(z.im - own.im, own.re - z.re);
            let dm = z + own;
            a_mat.values[a] = da.re;
            a += 1;
            if magnitude != FIXED {
                a_mat.values[m] = if free { dm.re } else { 0. };
                m += 1;
            }
            if t != FIXED {
                let pq = kind[i] == BusType::Pq;
                a_mat.values[a] = if pq { da.im } else { 0. };
                a += 1;
                if magnitude != FIXED {
                    a_mat.values[m] = if free && pq {
                        dm.im
                    } else if i == j {
                        1.
                    } else {
                        0.
                    };
                    m += 1;
                }
            }
        }
        debug_assert_eq!(a, a_mat.col_ptr[angle + 1]);
        if magnitude != FIXED {
            debug_assert_eq!(m, a_mat.col_ptr[magnitude + 1]);
        }
    }
}

#[inline]
pub(crate) fn candidate_step(
    index: &[[usize; 2]],
    kind: &[BusType],
    dx: &[f64],
    v: &[C],
    alpha: f64,
    out: &mut [C],
) -> bool {
    for (((z, &x), &[p, q]), &k) in out.iter_mut().zip(v).zip(index).zip(kind) {
        if p == FIXED {
            *z = x;
            continue;
        }
        let scale = if k != BusType::Pq {
            1.
        } else {
            1. + alpha * dx[q]
        };
        if scale <= 0. {
            return false;
        }
        let (sin, cos) = fast_sin_cos(alpha * dx[p]);
        *z = x * C::new(scale * cos, scale * sin);
    }
    true
}

impl Jacobian {
    fn new(grid: &Network, bus: &[Bus], switchable: bool) -> Self {
        let kind: Vec<_> = bus.iter().map(|b| b.kind).collect();
        let (index, col_ptr, row_idx, size) = build_jacobian_pattern(grid, bus, switchable);
        let a = CscMatrix {
            n_rows: size,
            n_cols: size,
            values: vec![0.; row_idx.len()],
            row_idx,
            col_ptr,
        };
        Self {
            kind,
            index,
            a,
            lu: None,
            screen: None,
            rhs: vec![0.; size],
            dx: vec![0.; size],
        }
    }

    fn residual(&mut self, bus: &[Bus], s: &[C]) -> (f64, f64) {
        let mut max = 0.0_f64;
        let mut sum = 0.;
        for ((b, z), &[p, q]) in bus.iter().zip(s).zip(&self.index) {
            let rq = if b.kind == BusType::Pq {
                b.q - z.im
            } else {
                0.
            };
            for (row, r) in [(p, b.p - z.re), (q, rq)] {
                if row != FIXED {
                    self.rhs[row] = r;
                    max = max.max(r.abs());
                    sum += r * r;
                }
            }
        }
        (max, sum)
    }

    // S_i = V_i conj((YV)_i). Each column differentiates with respect
    // to angle or relative magnitude. The diagonal also differentiates
    // the leading V_i. Y_ij and Y_ji can differ across phase shifters.
    fn assemble(&mut self, grid: &Network, y: &[C], v: &[C], s: &[C]) {
        self.fill(grid, |i, j, p| {
            let z = v[i] * (y[p] * v[j]).conj();
            let own = if i == j { s[i] } else { C::ZERO };
            [C::new(z.im - own.im, own.re - z.re), z + own]
        });
    }

    fn fill(&mut self, grid: &Network, entry: impl Fn(usize, usize, usize) -> [C; 2]) {
        for (j, &[angle, magnitude]) in self.index.iter().enumerate() {
            if angle == FIXED {
                continue;
            }
            let mut a = self.a.col_ptr[angle];
            let mut m = self.a.col_ptr[angle + 1];
            let free = self.kind[j] == BusType::Pq;
            for k in grid.base.col_ptr[j]..grid.base.col_ptr[j + 1] {
                let i = grid.base.row_idx[k];
                let [r, t] = self.index[i];
                if r == FIXED {
                    continue;
                }
                let [da, dm] = entry(i, j, k);
                self.a.values[a] = da.re;
                a += 1;
                if magnitude != FIXED {
                    self.a.values[m] = if free { dm.re } else { 0. };
                    m += 1;
                }
                if t != FIXED {
                    // In a screen a PV bus keeps its magnitude slot. Pin
                    // the step to zero until the controller hits a limit.
                    let pq = self.kind[i] == BusType::Pq;
                    self.a.values[a] = if pq { da.im } else { 0. };
                    a += 1;
                    if magnitude != FIXED {
                        self.a.values[m] = if free && pq {
                            dm.im
                        } else if i == j {
                            1.
                        } else {
                            0.
                        };
                        m += 1;
                    }
                }
            }
            debug_assert_eq!(a, self.a.col_ptr[angle + 1]);
            if magnitude != FIXED {
                debug_assert_eq!(m, self.a.col_ptr[magnitude + 1]);
            }
        }
    }

    // Solve once for angles and squared magnitudes. Drop the quadratic
    // series losses and approximate sin(delta) by delta. Retain transformer
    // ratios, fixed phase offsets, line charging and voltage-dependent shunts.
    // The reduced linear model has the same column structure as Newton.
    fn initialize(
        &mut self,
        grid: &Network,
        bus: &[Bus],
        outage: Option<usize>,
        v: &mut [C],
    ) -> Result<(), Error> {
        let mut coeff = vec![[C::ZERO; 2]; grid.base.nnz()];
        let mut rhs: Vec<C> = bus.iter().map(|b| C::new(b.p, b.q)).collect();
        for (i, &k) in grid.diag.iter().enumerate() {
            coeff[k][1] = grid.shunt[i].conj();
        }
        for (k, (b, &[ff, ft, tt, tf])) in grid.branches.iter().zip(&grid.slots).enumerate() {
            if Some(k) == outage {
                continue;
            }
            let d = b.r * b.r + b.x * b.x;
            let series = if d.is_normal() {
                C::new(b.r / d, b.x / d)
            } else {
                C::new(b.r, -b.x).recip()
            };
            let w = C::new(series.im, -series.re);
            let z = series * 0.5;
            let t = 1. / (b.tap * b.tap);
            let own = z - C::new(0., b.charging * 0.5);
            coeff[ff][0] += w;
            coeff[ft][0] -= w;
            coeff[tt][0] += w;
            coeff[tf][0] -= w;
            coeff[ff][1] += own * t;
            coeff[ft][1] -= z;
            coeff[tt][1] += own;
            coeff[tf][1] -= z * t;
            rhs[b.from] += w * b.shift;
            rhs[b.to] -= w * b.shift;
        }
        for (j, b) in bus.iter().enumerate() {
            if b.kind != BusType::Pq {
                for p in grid.base.col_ptr[j]..grid.base.col_ptr[j + 1] {
                    rhs[grid.base.row_idx[p]] -= coeff[p][1] * (b.vm * b.vm);
                }
            }
        }
        for (z, &[p, q]) in rhs.iter().zip(&self.index) {
            if p != FIXED {
                self.rhs[p] = z.re;
            }
            if q != FIXED {
                self.rhs[q] = z.im;
            }
        }
        self.fill(grid, |_, _, p| coeff[p]);
        self.step(false)?;
        for ((z, b), &[p, q]) in v.iter_mut().zip(bus).zip(&self.index) {
            let angle = if p == FIXED { 0. } else { self.dx[p] };
            let vm = if q == FIXED {
                b.vm
            } else {
                self.dx[q].clamp(0.65, 1.55).sqrt()
            };
            let (sin, cos) = angle.sin_cos();
            *z = C::new(cos * vm, sin * vm);
        }
        Ok(())
    }

    fn step(&mut self, fresh_pivots: bool) -> Result<(), Error> {
        if let Some(screen) = &mut self.screen {
            if screen.solve(&self.a, &self.rhs, &mut self.dx) {
                return Ok(());
            }
            self.screen = None;
        }
        if let Some(lu) = &mut self.lu {
            let result = if fresh_pivots {
                lu.factor_values(&self.a.values)
            } else {
                lu.refactor_values(&self.a.values)
            };
            if result.is_err() {
                // A new operating point can require different row pivots.
                self.lu = None;
            }
        }
        if self.lu.is_none() {
            self.lu = Some(LuSolver::analyze_and_factor(&self.a, options())?);
        }
        self.lu
            .as_mut()
            .unwrap()
            .solve_into(&self.rhs, &mut self.dx)?;
        if self.dx.iter().any(|d| !d.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(())
    }

    fn candidate(&self, v: &[C], alpha: f64, out: &mut [C]) -> bool {
        candidate_step(&self.index, &self.kind, &self.dx, v, alpha, out)
    }
}

/// A reusable Newton workspace for one network. The symbolic Jacobian
/// survives a change of injections or an outage with the same bus types.
pub struct PowerFlow<'a> {
    grid: &'a Network,
    jac: Option<Jacobian>,
    screening: bool,
}

impl<'a> PowerFlow<'a> {
    pub fn new(grid: &'a Network) -> Self {
        Self {
            grid,
            jac: None,
            screening: false,
        }
    }

    /// With no starting voltage, estimate angles and squared magnitudes
    /// from a linearized AC model. A supplied slack phasor provides the
    /// reference angle. Its magnitude always comes from the bus.
    /// On an intact cold solve, allow a second seed within the same
    /// step budget when Newton stalls or slack P misses the schedule.
    /// Among converged roots, prefer the closer slack injection.
    pub fn solve(
        &mut self,
        input: &[Bus],
        initial: Option<&[C]>,
        outage: Option<usize>,
        opts: Options,
    ) -> Result<Solution, Error> {
        let mut seed = Vec::new();
        let mut first = self.solve_once(input, initial, outage, opts, &mut seed);
        if initial.is_some() || outage.is_some() || seed.is_empty() {
            return first;
        }
        // The slack injection is free. If several roots exist, a supplied
        // schedule can distinguish them without adding a slack P equation.
        let slack = input.iter().position(|b| b.kind == BusType::Slack).unwrap();
        let deviation = |x: &Solution| (x.injection[slack].re - input[slack].p).abs();
        let (used, backup) = match &first {
            Ok(x) if deviation(x) > opts.tolerance.sqrt() => (x.iterations, false),
            Err(Error::NoConvergence { iterations, .. }) => (*iterations, true),
            _ => return first,
        };
        if used >= opts.max_steps {
            return first;
        }
        // A stalled start can have implausible voltage drops. Use the DC
        // angles at 0.95 pu voltage and restrict only the initial magnitudes.
        let inv_u = if backup { 1. / (0.95 * 0.95) } else { 1. };
        let mut v = self
            .grid
            .dc_angles(input, None, inv_u)
            .unwrap_or_else(|_| vec![C::ONE; input.len()]);
        if backup {
            for (z, w) in v.iter_mut().zip(seed) {
                *z = *z * w.norm().clamp(0.9, 1.1);
            }
        }
        let retry = Options {
            max_steps: opts.max_steps - used,
            ..opts
        };
        self.jac.as_mut().unwrap().lu = None;
        let mut other = self.solve_once(input, Some(&v), None, retry, &mut Vec::new());
        let extra = match &mut other {
            Ok(x) => {
                let extra = x.iterations;
                x.iterations += used;
                extra
            }
            Err(Error::NoConvergence { iterations, .. }) => {
                let extra = *iterations;
                *iterations += used;
                extra
            }
            _ => 0,
        };
        if let Ok(x) = &mut first {
            x.iterations += extra;
            if !matches!(&other,Ok(y) if deviation(y)<deviation(x)) {
                return first;
            }
        }
        other
    }

    fn solve_once(
        &mut self,
        input: &[Bus],
        initial: Option<&[C]>,
        outage: Option<usize>,
        opts: Options,
        seed: &mut Vec<C>,
    ) -> Result<Solution, Error> {
        let n = self.grid.buses();
        if input.len() != n
            || initial.is_some_and(|v| v.len() != n)
            || input.iter().filter(|b| b.kind == BusType::Slack).count() != 1
            || !opts.tolerance.is_finite()
            || opts.tolerance <= 0.
            || opts.max_steps == 0
        {
            return Err(Error::Invalid(
                "invalid power flow dimensions, reference or tolerances",
            ));
        }
        let y = self.grid.admittance(outage)?;
        let mut bus = input.to_vec();
        let mut v = initial.map_or_else(|| vec![C::ONE; n], |x| x.to_vec());
        let mut limited = vec![0; n];
        let mut s = vec![C::ZERO; n];
        // A solved base voltage also tells us which PV controllers are
        // already at a limit. Keep a bound only when both the measured
        // intact Q and the direction of the voltage error agree with it.
        let warm_limits = opts.reactive_limits
            && initial.is_some()
            && outage.is_some()
            && self
                .grid
                .evaluate(&self.grid.base.values, &v, &mut s)
                .is_ok();
        for (i, b) in bus.iter_mut().enumerate() {
            if !b.p.is_finite()
                || !b.q.is_finite()
                || !b.vm.is_finite()
                || (b.kind != BusType::Pq && b.vm <= 0.)
                || b.q_min.is_nan()
                || b.q_max.is_nan()
                || b.q_min > b.q_max
                || b.q_min == f64::INFINITY
                || b.q_max == f64::NEG_INFINITY
                || !v[i].is_finite()
                || v[i] == C::ZERO
            {
                return Err(Error::Invalid("invalid bus data or starting voltage"));
            }
            if opts.reactive_limits && b.kind == BusType::Pv {
                let eps = opts.tolerance;
                let delta = v[i].norm() - b.vm;
                if b.q_min == b.q_max
                    || (warm_limits && delta < -eps && (s[i].im - b.q_max).abs() <= eps)
                {
                    limited[i] = 1;
                    b.q = b.q_max;
                } else if warm_limits && delta > eps && (s[i].im - b.q_min).abs() <= eps {
                    limited[i] = -1;
                    b.q = b.q_min;
                }
                if limited[i] != 0 {
                    b.kind = BusType::Pq;
                }
            }
            if b.kind != BusType::Pq {
                v[i] = set_magnitude(v[i], b.vm);
            }
        }
        let mut trial = vec![C::ZERO; n];
        let mut steps = 0;
        // Screens keep the Q row of every switchable controller. A
        // standalone solve uses only the currently free magnitudes.
        let mut switched = None;
        for round in 0..=2 * n {
            let cache = if round == 0 || self.screening {
                &mut self.jac
            } else {
                &mut switched
            };
            if !cache.as_ref().is_some_and(|j| {
                self.screening || j.kind.iter().zip(&bus).all(|(&k, b)| k == b.kind)
            }) {
                *cache = Some(Jacobian::new(
                    self.grid,
                    &bus,
                    self.screening && opts.reactive_limits,
                ));
            }
            let jac = cache.as_mut().unwrap();
            if self.screening {
                for (k, b) in jac.kind.iter_mut().zip(&bus) {
                    *k = b.kind;
                }
            }
            if round == 0
                && initial.is_none()
                && jac.initialize(self.grid, &bus, outage, &mut v).is_err()
            {
                jac.lu = None;
                if let Ok(angles) = self.grid.dc_start(&bus, outage) {
                    for (z, a) in v.iter_mut().zip(angles) {
                        *z *= a;
                    }
                }
            }
            if round == 0 && initial.is_none() && outage.is_none() {
                seed.clone_from(&v);
            }
            if round == 0
                && initial.is_some()
                && outage.is_some()
                && jac.screen.is_none()
                && (self.screening || jac.lu.is_none())
            {
                // Every worker starts from the same intact Jacobian. A cut
                // must not inherit the scaling or pivots of its predecessor.
                let base = &self.grid.base.values;
                self.grid.evaluate(base, &v, &mut s)?;
                jac.assemble(self.grid, base, &v, &s);
                if self.screening {
                    jac.lu = None;
                    jac.screen = ScreenFactors::new(&jac.a);
                } else {
                    let mut lu = LuSolver::new(options());
                    if lu.analyze(&jac.a).is_ok() {
                        jac.lu = Some(lu);
                    }
                }
            }
            self.grid.evaluate(&y, &v, &mut s)?;
            let (mut mismatch, mut merit) = jac.residual(&bus, &s);
            let mut checkpoint = merit;
            while mismatch > opts.tolerance {
                // Reserve part of the budget for a new cold estimate when
                // several damped steps barely improve a large residual.
                let stalled = if round == 0 && !seed.is_empty() && steps > 0 && steps % 4 == 0 {
                    let slow =
                        steps >= opts.max_steps / 2 && mismatch > 1e-3 && merit > 0.8 * checkpoint;
                    checkpoint = merit;
                    slow
                } else {
                    false
                };
                if steps >= opts.max_steps || !merit.is_finite() || stalled {
                    return Err(Error::NoConvergence {
                        iterations: steps,
                        mismatch,
                    });
                }
                jac.assemble(self.grid, &y, &v, &s);
                jac.step(steps == 0 && outage.is_some())?;
                steps += 1;
                let mut alpha = 1.;
                loop {
                    if jac.candidate(&v, alpha, &mut trial)
                        && self.grid.evaluate(&y, &trial, &mut s).is_ok()
                    {
                        let (err, obj) = jac.residual(&bus, &s);
                        if err <= opts.tolerance || obj < merit * (1. - 1e-4 * alpha) {
                            std::mem::swap(&mut v, &mut trial);
                            mismatch = err;
                            merit = obj;
                            break;
                        }
                    }
                    alpha *= 0.5;
                    if alpha < 1. / 4096. {
                        return Err(Error::NoConvergence {
                            iterations: steps,
                            mismatch,
                        });
                    }
                }
            }
            let mut changed = false;
            if opts.reactive_limits {
                let eps = opts.tolerance;
                for (i, b) in bus.iter_mut().enumerate() {
                    if input[i].kind != BusType::Pv || b.q_min == b.q_max {
                        continue;
                    }
                    let side = limited[i];
                    if side == 0 {
                        if s[i].im > b.q_max + eps {
                            b.q = b.q_max;
                            limited[i] = 1;
                        } else if s[i].im < b.q_min - eps {
                            b.q = b.q_min;
                            limited[i] = -1;
                        } else {
                            continue;
                        }
                        b.kind = BusType::Pq;
                    } else if f64::from(side) * (v[i].norm() - b.vm) > eps {
                        // A bound must release if the voltage error would
                        // drive the controller back into its feasible range.
                        b.kind = BusType::Pv;
                        limited[i] = 0;
                        v[i] = set_magnitude(v[i], b.vm);
                    } else {
                        continue;
                    }
                    changed = true;
                }
            }
            if !changed {
                return Ok(Solution {
                    voltage: v,
                    injection: s,
                    limited,
                    iterations: steps,
                    mismatch,
                });
            }
        }
        Err(Error::ReactiveLimits { iterations: steps })
    }
}

impl Network {
    /// Solve the lossless active-power equations with tap ratios, phase
    /// offsets and fixed shunt conductance. Only angles initialize Newton.
    pub fn dc_start(&self, bus: &[Bus], outage: Option<usize>) -> Result<Vec<C>, Error> {
        self.dc_angles(bus, outage, 1.)
    }

    fn dc_angles(&self, bus: &[Bus], outage: Option<usize>, inv_u: f64) -> Result<Vec<C>, Error> {
        let n = self.buses();
        if bus.len() != n
            || bus.iter().filter(|b| b.kind == BusType::Slack).count() != 1
            || outage.is_some_and(|k| k >= self.branches.len())
        {
            return Err(Error::Invalid("invalid DC initialization"));
        }
        let slack = bus.iter().position(|b| b.kind == BusType::Slack).unwrap();
        let mut a = CscMatrix {
            n_rows: n,
            n_cols: n,
            col_ptr: self.base.col_ptr.clone(),
            row_idx: self.base.row_idx.clone(),
            values: vec![0.; self.base.nnz()],
        };
        let mut rhs: Vec<_> = bus
            .iter()
            .zip(&self.shunt)
            .map(|(b, y)| (b.p - y.re) * inv_u)
            .collect();
        for (k, (line, ix)) in self.branches.iter().zip(&self.slots).enumerate() {
            if outage == Some(k) {
                continue;
            }
            if line.x == 0. {
                return Err(Error::Invalid("zero reactance in DC model"));
            }
            let w = 1. / (line.x * line.tap);
            let (i, j) = (line.from, line.to);
            if i != slack {
                a.values[ix[0]] += w;
                rhs[i] += w * line.shift;
            }
            if j != slack {
                a.values[ix[2]] += w;
                rhs[j] -= w * line.shift;
            }
            if i != slack && j != slack {
                a.values[ix[1]] -= w;
                a.values[ix[3]] -= w;
            }
        }
        a.values[self.diag[slack]] = 1.;
        rhs[slack] = 0.;
        let theta = LuSolver::analyze_and_factor(&a, options())?.solve(&rhs)?;
        Ok(theta
            .into_iter()
            .map(|t| {
                let (sin, cos) = t.sin_cos();
                C::new(cos, sin)
            })
            .collect())
    }

    /// Solve each topology independently from the base phasors. Output
    /// order matches the input cuts, including islands and failed solves.
    pub fn screen(
        &self,
        bus: &[Bus],
        base: &[C],
        cuts: &[usize],
        opts: Options,
        threads: usize,
    ) -> Vec<Result<Solution, Error>> {
        let mut results: Vec<_> = (0..cuts.len()).map(|_| None).collect();
        self.screen_into(
            bus,
            base,
            cuts.iter().copied().zip(&mut results),
            opts,
            threads,
            |slot, result| *slot = Some(result),
        );
        results.into_iter().map(Option::unwrap).collect()
    }

    /// Deliver each result to its own destination as soon as the solve
    /// finishes. This avoids holding a second batch of full bus vectors
    /// when the caller has already allocated the output arrays.
    pub fn screen_into<T: Send>(
        &self,
        bus: &[Bus],
        base: &[C],
        cuts: impl ExactSizeIterator<Item = (usize, T)> + Send,
        opts: Options,
        threads: usize,
        store: impl Fn(T, Result<Solution, Error>) + Sync,
    ) {
        self.screen_into_ref(bus, base, cuts, opts, threads, |slot, res| {
            store(slot, res.map(|r| r.to_owned()));
        });
    }

    /// Zero-allocation variant of [`Self::screen_into`] that borrows each worker's
    /// solution slices directly into `store`.
    pub fn screen_into_ref<T: Send>(
        &self,
        bus: &[Bus],
        base: &[C],
        cuts: impl ExactSizeIterator<Item = (usize, T)> + Send,
        opts: Options,
        threads: usize,
        store: impl Fn(T, Result<SolutionRef<'_>, Error>) + Sync,
    ) {
        self.screen_dispatch_ref(bus, base, cuts, opts, threads, false, store);
    }

    /// Solve each topology independently with exact Newton (bypassing the Woodbury
    /// fast path). Useful as an independent reference for contingency screening.
    pub fn screen_exact(
        &self,
        bus: &[Bus],
        base: &[C],
        cuts: &[usize],
        opts: Options,
        threads: usize,
    ) -> Vec<Result<Solution, Error>> {
        let mut results: Vec<_> = (0..cuts.len()).map(|_| None).collect();
        self.screen_exact_into(
            bus,
            base,
            cuts.iter().copied().zip(&mut results),
            opts,
            threads,
            |slot, result| *slot = Some(result),
        );
        results.into_iter().map(Option::unwrap).collect()
    }

    /// Exact-Newton variant of [`Self::screen_into`].
    pub fn screen_exact_into<T: Send>(
        &self,
        bus: &[Bus],
        base: &[C],
        cuts: impl ExactSizeIterator<Item = (usize, T)> + Send,
        opts: Options,
        threads: usize,
        store: impl Fn(T, Result<Solution, Error>) + Sync,
    ) {
        self.screen_exact_into_ref(bus, base, cuts, opts, threads, |slot, res| {
            store(slot, res.map(|r| r.to_owned()));
        });
    }

    /// Exact-Newton variant of [`Self::screen_into_ref`].
    pub fn screen_exact_into_ref<T: Send>(
        &self,
        bus: &[Bus],
        base: &[C],
        cuts: impl ExactSizeIterator<Item = (usize, T)> + Send,
        opts: Options,
        threads: usize,
        store: impl Fn(T, Result<SolutionRef<'_>, Error>) + Sync,
    ) {
        self.screen_dispatch_ref(bus, base, cuts, opts, threads, true, store);
    }

    fn screen_dispatch_ref<T: Send>(
        &self,
        bus: &[Bus],
        base: &[C],
        cuts: impl ExactSizeIterator<Item = (usize, T)> + Send,
        opts: Options,
        threads: usize,
        exact_only: bool,
        store: impl Fn(T, Result<SolutionRef<'_>, Error>) + Sync,
    ) {
        if cuts.len() == 0 {
            return;
        }
        if let Err(err) = validate_screen_inputs(self, bus, base, opts) {
            let msg = match err {
                Error::Invalid(s) => s,
                _ => "invalid power flow inputs",
            };
            for (_, slot) in cuts {
                store(slot, Err(Error::Invalid(msg)));
            }
            return;
        }
        let count = threads
            .max(1)
            .min(cuts.len())
            .min(std::thread::available_parallelism().map_or(1, usize::from));
        // Factor the intact base-case Jacobian J_0 ONCE and share its pruned
        // read-only factors across all workers for low-rank Woodbury N-1 solves.
        let base_factors = if exact_only {
            None
        } else {
            BaseFactors::new(self, bus, base, opts, cuts.len())
        };
        // Neighboring branches often include whole runs of islands. Give
        // each worker the next cut when it finishes its current solve.
        let jobs = std::sync::Mutex::new(cuts);
        if let Some(ref bf) = base_factors {
            let work = || {
                let mut ws = WoodburyWorkspace::new(self.buses(), bf.size);
                let mut exact = PowerFlow::new(self);
                exact.screening = true;
                loop {
                    let job = jobs.lock().unwrap().next();
                    let Some((cut, slot)) = job else { break };
                    // Retry from the original base and active set with a fresh exact
                    // Newton budget whenever the accelerated path fails, stalls, or
                    // lands on a depressed-voltage root (< 75% of base magnitude).
                    let fast = ws.solve_outage_ref(self, bus, bf, cut, opts);
                    let (redo, fast_failed) = match &fast {
                        Ok(x) => (
                            x.voltage
                                .iter()
                                .zip(&bf.v0)
                                .any(|(a, b)| a.norm() < 0.75 * b.norm()),
                            false,
                        ),
                        Err(
                            Error::NoConvergence { .. }
                            | Error::ReactiveLimits { .. }
                            | Error::NonFinite
                            | Error::Linear(_),
                        ) => (true, true),
                        _ => (false, false),
                    };
                    if redo {
                        match exact.solve(bus, Some(base), Some(cut), opts) {
                            Ok(x) => store(
                                slot,
                                Ok(SolutionRef {
                                    voltage: &x.voltage,
                                    injection: &x.injection,
                                    limited: &x.limited,
                                    iterations: x.iterations,
                                    mismatch: x.mismatch,
                                }),
                            ),
                            Err(e) if fast_failed => store(slot, Err(e)),
                            Err(_) => store(slot, fast),
                        }
                    } else {
                        store(slot, fast);
                    }
                }
            };
            std::thread::scope(|scope| {
                for _ in 1..count {
                    scope.spawn(work);
                }
                work();
            });
        } else {
            let work = || {
                let mut solver = PowerFlow::new(self);
                solver.screening = true;
                loop {
                    let job = jobs.lock().unwrap().next();
                    let Some((cut, slot)) = job else { break };
                    match solver.solve(bus, Some(base), Some(cut), opts) {
                        Ok(sol) => store(
                            slot,
                            Ok(SolutionRef {
                                voltage: &sol.voltage,
                                injection: &sol.injection,
                                limited: &sol.limited,
                                iterations: sol.iterations,
                                mismatch: sol.mismatch,
                            }),
                        ),
                        Err(e) => store(slot, Err(e)),
                    }
                }
            };
            std::thread::scope(|scope| {
                for _ in 1..count {
                    scope.spawn(work);
                }
                work();
            });
        }
    }
}
