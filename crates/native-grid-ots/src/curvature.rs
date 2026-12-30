//! Local sensitivities of a hard AC optimum with a fixed set of binding limits.
//! All powers are in per unit. The objective uses the unscaled polynomial cost.
mod radial;
mod rank;
#[cfg(test)]
mod tests;
use native_grid_core::{
    audit_ac_opf, find_bridges, selected::SelectedInverse, types::terminal_flows,
};
use native_hsl::{OrderingStrategy, SymCscMatrix};
use radial::Radial;

/// Original-order model and converged solution, as for `audit_ac_opf`.
pub struct HardPoint<'a> {
    pub ends: &'a [[usize; 2]],
    pub buses: &'a [[f64; 6]],
    pub lines: &'a [[f64; 9]],
    pub angles: &'a [[f64; 2]],
    /// Bus, Pg and Qg bounds, then the original quadratic, linear and constant cost.
    pub generators: &'a [[f64; 8]],
    pub cost_scale: f64,
    pub load: &'a [[f64; 2]],
    pub bus: &'a [[f64; 6]],
    pub dispatch: &'a [[f64; 4]],
    pub thermal: &'a [[f64; 2]],
    pub angle_dual: &'a [f64],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensitivityError {
    InvalidInput,
    Unconverged,
    AmbiguousLimit,
    Singular,
    MissingEntry,
}

/// Derivatives with respect to local increases in demand. A missing value
/// denotes a nonunique local response or an incompatible perturbation.
#[derive(Clone, Copy, Debug)]
pub struct NodalResponse {
    /// Marginal cost per unit of real demand, differentiated once more in real demand.
    pub d_lmp_d_p: Option<f64>,
    /// Voltage magnitude per unit of reactive demand.
    pub d_vm_d_q: Option<f64>,
}

/// Both derivatives refer to scaling all four complex admittance stamps of
/// a line by z at z=1. The angle limits and MVA rating are held fixed.
#[derive(Clone, Copy, Debug)]
pub struct SwitchResponse {
    pub first: Option<f64>,
    pub second: Option<f64>,
    /// Marginal cost of increasing the common terminal rating in per unit.
    /// Unrated branches and incompatible changes have no derivative.
    pub d_cost_d_rate: Option<f64>,
    pub is_bridge: bool,
}

impl SwitchResponse {
    /// Taylor estimate at z=0. A topology change can change the active set.
    pub fn predicted_delta_cost(self) -> Option<f64> {
        Some(0.5 * self.second? - self.first?)
    }
}

#[derive(Debug)]
pub struct SecondOrderSensitivity {
    pub nodal: Vec<NodalResponse>,
    pub branches: Vec<SwitchResponse>,
    pub kkt: f64,
    pub dimension: usize,
    pub active_thermal: usize,
    pub active_angles: usize,
}

impl SecondOrderSensitivity {
    /// Most negative estimated cost change first, excluding islanding cuts.
    pub fn ranked_openings(&self) -> Vec<usize> {
        let mut order: Vec<_> = (0..self.branches.len())
            .filter(|&e| {
                !self.branches[e].is_bridge && self.branches[e].predicted_delta_cost().is_some()
            })
            .collect();
        order.sort_by(|&a, &b| {
            self.branches[a]
                .predicted_delta_cost()
                .unwrap()
                .total_cmp(&self.branches[b].predicted_delta_cost().unwrap())
        });
        order
    }
}

type Result<T> = std::result::Result<T, SensitivityError>;
const OMIT: usize = usize::MAX;
const WIDTH: usize = 11;
type Local = [f64; WIDTH];

fn active(gap: f64, multiplier: f64, noise: f64) -> Result<bool> {
    if gap <= noise && multiplier <= noise {
        // At a weakly active limit the one-sided derivatives may disagree.
        return Err(SensitivityError::AmbiguousLimit);
    }
    Ok(multiplier > gap.max(0.))
}

fn at_bound(x: f64, lo: f64, hi: f64, dual: f64, noise: f64) -> Result<bool> {
    if lo == hi {
        return Ok(true);
    }
    // At a narrow interval, a strong multiplier identifies the binding
    // side even if the opposite slack is within the residual tolerance.
    let gap = if dual > noise {
        hi - x
    } else if dual < -noise {
        x - lo
    } else {
        (x - lo).min(hi - x)
    };
    active(gap, dual.abs(), noise)
}

fn fixed_box(x: f64, lo: f64, hi: f64, dual: f64, noise: f64) -> Result<bool> {
    // Use the same fixed-variable convention as the AC auditor.
    Ok(hi - lo <= 1e-9 || at_bound(x, lo, hi, dual, noise)?)
}

#[derive(Default)]
struct Matrix {
    n: usize,
    row: Vec<usize>,
    col: Vec<usize>,
    val: Vec<f64>,
}

impl Matrix {
    fn slot(&mut self, keep: bool) -> usize {
        if !keep {
            return OMIT;
        }
        let i = self.n;
        self.n += 1;
        i
    }

    fn add(&mut self, i: usize, j: usize, v: f64) {
        if i != OMIT && j != OMIT {
            self.row.push(i.max(j));
            self.col.push(i.min(j));
            self.val.push(v);
        }
    }

    fn finish(self) -> Result<SymCscMatrix> {
        if self.n == 0 {
            return Err(SensitivityError::Singular);
        }
        SymCscMatrix::from_triplets(self.n, &self.row, &self.col, &self.val)
            .map_err(|_| SensitivityError::InvalidInput)
    }
}

/// Coordinates within a line are [V, angle, lambda_P, lambda_Q] at each end,
/// followed by multipliers for the two MVA limits and the angle difference.
struct Branch {
    ids: [usize; WIDTH],
    mixed: Local,
    first: f64,
    direct: f64,
    rating_dual: f64,
}

struct System {
    radial: Radial,
    matrix: SymCscMatrix,
    slots: Vec<[usize; 4]>,
    branches: Vec<Branch>,
    active_thermal: usize,
    active_angles: usize,
    kkt: f64,
}

impl HardPoint<'_> {
    fn assemble(&self) -> Result<System> {
        let n = self.buses.len();
        if self.ends.is_empty()
            || n == 0
            || self.generators.is_empty()
            || self.ends.iter().any(|&[a, b]| a >= n || b >= n || a == b)
            || self
                .generators
                .iter()
                .any(|r| r[0] < 0. || r[0] >= n as f64 || r[0].fract() != 0. || r[5] < 0.)
        {
            return Err(SensitivityError::InvalidInput);
        }
        let check = audit_ac_opf(
            self.ends,
            self.buses,
            self.lines,
            self.angles,
            self.generators,
            self.cost_scale,
            self.load,
            self.bus,
            self.dispatch,
            self.thermal,
            self.angle_dual,
            None,
            None,
            None,
            None,
            1e-6,
        );
        if !check.ok {
            return Err(SensitivityError::Unconverged);
        }
        let noise = (4. * check.kkt.max(check.ineq)).max(1e-11);
        let mut matrix = Matrix::default();

        // Eliminate free generation exactly. With zero marginal curvature,
        // stationarity fixes the corresponding price derivative to zero.
        // This also removes the arbitrary split between co-located Q sources.
        let mut fixed_price = vec![[false; 2]; n];
        let mut zero_cost = vec![false; n];
        let mut price_diag = vec![0.; n];
        for (g, x) in self.generators.iter().zip(self.dispatch) {
            let b = g[0] as usize;
            if !fixed_box(x[0], g[1], g[2], x[2], noise)? {
                if g[5] == 0. {
                    fixed_price[b][0] = true;
                    zero_cost[b] |= g[6] == 0.;
                } else {
                    price_diag[b] -= self.cost_scale / (2. * g[5]);
                }
            }
            if !fixed_box(x[1], g[3], g[4], x[3], noise)? {
                fixed_price[b][1] = true;
            }
        }
        let mut slots = Vec::with_capacity(n);
        for (i, &[gs, bs, vl, vh, al, ah]) in self.buses.iter().enumerate() {
            let [v, a, lp, lq, mv, ma] = self.bus[i];
            let sv = matrix.slot(!fixed_box(v, vl, vh, mv, noise)?);
            let sa = matrix.slot(!fixed_box(a, al, ah, ma, noise)?);
            let sp = matrix.slot(!fixed_price[i][0]);
            let sq = matrix.slot(!fixed_price[i][1]);
            slots.push([sv, sa, sp, sq]);
            matrix.add(sv, sv, 2. * (bs * lq - gs * lp));
            matrix.add(sv, sp, -2. * v * gs);
            matrix.add(sv, sq, 2. * v * bs);
            matrix.add(sp, sp, price_diag[i]);
        }

        let mut radial = Radial::new(n, self.ends);
        let mut branches = Vec::with_capacity(self.ends.len());
        let mut active_thermal = 0;
        let mut active_angles = 0;
        for (e, &[f, t]) in self.ends.iter().enumerate() {
            let mut jet = Branch {
                ids: [OMIT; WIDTH],
                mixed: [0.; WIDTH],
                first: 0.,
                direct: 0.,
                rating_dual: 0.,
            };
            jet.ids[..4].copy_from_slice(&slots[f]);
            jet.ids[4..8].copy_from_slice(&slots[t]);
            let mut h = [[0.; WIDTH]; WIDTH];
            let line = &self.lines[e];
            let diff = self.bus[f][1] - self.bus[t][1];
            let (sin, cos) = diff.sin_cos();
            for side in 0..2 {
                let (i, j, s, pos) = if side == 0 {
                    (f, t, sin, [0, 1, 4, 5])
                } else {
                    (t, f, -sin, [4, 5, 0, 1])
                };
                let [v, _, lp, lq, _, _] = self.bus[i];
                let [p, q] = terminal_flows(v, self.bus[j][0], line, side, s, cos);
                let power = p.value * p.value + q.value * q.value;
                let bound =
                    line[8].is_finite() && active(line[8] - power, self.thermal[e][side], noise)?;
                let mu = if bound { self.thermal[e][side] } else { 0. };
                let l = 4 * side + 2;
                let a = 8 + side;
                jet.ids[a] = matrix.slot(bound);
                active_thermal += usize::from(bound);
                jet.first += -lp * p.value - lq * q.value + 2. * mu * power;
                jet.direct += 2. * mu * power;
                jet.rating_dual += mu;
                jet.mixed[l] = -p.value;
                jet.mixed[l + 1] = -q.value;
                jet.mixed[a] = 2. * power;
                for (u, &r) in pos.iter().enumerate() {
                    let dp = p.jac[u];
                    let dq = q.jac[u];
                    let ds = 2. * (p.value * dp + q.value * dq);
                    jet.mixed[r] += -lp * dp - lq * dq + 2. * mu * ds;
                    h[l.max(r)][l.min(r)] -= dp;
                    h[(l + 1).max(r)][(l + 1).min(r)] -= dq;
                    h[a][r] = ds;
                    for (w, &c) in pos.iter().enumerate() {
                        if r < c {
                            continue;
                        }
                        let hp = p.hess[u][w];
                        let hq = q.hess[u][w];
                        h[r][c] += -lp * hp - lq * hq
                            + 2. * mu
                                * (dp * p.jac[w] + dq * q.jac[w] + p.value * hp + q.value * hq);
                    }
                }
            }
            let [lo, hi] = self.angles[e];
            let binding = at_bound(diff, lo, hi, self.angle_dual[e], noise)?;
            jet.ids[10] = matrix.slot(binding);
            active_angles += usize::from(binding);
            h[10][1] = 1.;
            h[10][5] = -1.;
            // Structural zeros request every local pair needed by the
            // inverse quadratic form, including pairs of balance multipliers.
            for (r, row) in h.iter().enumerate() {
                for (c, &v) in row[..=r].iter().enumerate() {
                    matrix.add(jet.ids[r], jet.ids[c], v);
                }
            }
            radial.inspect(self, e, &jet, &h, &price_diag, &zero_cost);
            branches.push(jet);
        }
        radial.corridors(self, &slots, &branches);
        radial.parallel(self, &branches);
        radial.identical_pq(self, &slots, &branches, &price_diag);
        radial.reduce(&mut matrix, &mut slots, &mut branches);
        Ok(System {
            radial,
            matrix: matrix.finish()?,
            slots,
            branches,
            active_thermal,
            active_angles,
            kkt: check.kkt,
        })
    }

    /// Differentiate the active-set equations without a barrier, primal
    /// damping, dual damping or static pivot regularization.
    pub fn sensitivities(&self) -> Result<SecondOrderSensitivity> {
        let mut sys = self.assemble()?;
        let z = sys.inverse()?;
        let at = |i: usize, j: usize| -> Result<f64> {
            if i == OMIT || j == OMIT {
                return Ok(0.);
            }
            z.entry(i, j)
                .filter(|v| v.is_finite())
                .ok_or(SensitivityError::MissingEntry)
        };
        let mut nodal = Vec::with_capacity(sys.slots.len());
        for (i, &[v, _, p, q]) in sys.slots.iter().enumerate() {
            // h = generation - demand - injection, so price = -scale * lambda.
            nodal.push(NodalResponse {
                d_lmp_d_p: (!sys.radial.ambiguous_p[i]).then_some(-self.cost_scale * at(p, p)?),
                d_vm_d_q: (!sys.radial.ambiguous_q[i]).then_some(at(v, q)?),
            });
        }

        let bridges = find_bridges(self.buses.len(), self.ends, None);
        let mut branches = Vec::with_capacity(sys.branches.len());
        for (e, jet) in sys.branches.iter().enumerate() {
            // The second envelope derivative is L_zz - L_zx K^-1 L_xz.
            let mut response = 0.;
            for (r, &i) in jet.ids.iter().enumerate() {
                if i == OMIT || jet.mixed[r] == 0. {
                    continue;
                }
                let mut row = 0.;
                for (c, &j) in jet.ids.iter().enumerate() {
                    if j != OMIT && jet.mixed[c] != 0. {
                        row = jet.mixed[c].mul_add(at(i, j)?, row);
                    }
                }
                response = jet.mixed[r].mul_add(row, response);
            }
            // Both terminal constraints have the form S^2 - R^2 <= 0.
            // An inactive rating has zero slope even if another local
            // constraint prevents an admittance perturbation.
            let rate_sq = self.lines[e][8];
            let d_cost_d_rate = if !rate_sq.is_finite() {
                None
            } else if jet.rating_dual == 0. {
                Some(0.)
            } else if sys.radial.ambiguous_rating[e] {
                None
            } else {
                Some(-2. * self.cost_scale * rate_sq.sqrt() * jet.rating_dual)
            };
            branches.push(SwitchResponse {
                first: (!sys.radial.ambiguous_line[e]).then_some(self.cost_scale * jet.first),
                second: (!sys.radial.ambiguous_line[e])
                    .then_some(self.cost_scale * (jet.direct - response)),
                d_cost_d_rate,
                is_bridge: bridges[e],
            });
        }
        if nodal.iter().any(|v| {
            [v.d_lmp_d_p, v.d_vm_d_q]
                .into_iter()
                .flatten()
                .any(|d| !d.is_finite())
        }) || branches.iter().any(|v| {
            [v.first, v.second, v.predicted_delta_cost(), v.d_cost_d_rate]
                .into_iter()
                .flatten()
                .any(|d| !d.is_finite())
        }) {
            return Err(SensitivityError::Singular);
        }
        Ok(SecondOrderSensitivity {
            nodal,
            branches,
            kkt: sys.kkt,
            dimension: sys.matrix.n,
            active_thermal: sys.active_thermal,
            active_angles: sys.active_angles,
        })
    }
}
