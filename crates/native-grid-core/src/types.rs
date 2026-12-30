//! Shared power-grid types, admittance helpers, TCRP configurations, and audit reports.

/// 4-element bus primal/dual vector: `[v, theta, lam_p, lam_q]`.
pub type V = [f64; 4];

/// 4x4 bus block matrix (128 bytes = 2 x86_64 cache lines).
pub type M = [V; 4];

pub const ZERO_V: V = [0.0; 4];
pub const ZERO_M: M = [[0.0; 4]; 4];

/// A real or reactive end flow in local coordinates `[Vi, angle_i, Vj, angle_j]`.
#[derive(Copy, Clone)]
pub struct PolarFlow {
    pub value: f64,
    pub jac: V,
    pub hess: M,
}

#[inline(always)]
fn flow(vi: f64, vj: f64, own: f64, cross: f64, angle: f64) -> PolarFlow {
    let a = vi * vj * angle;
    let d = vi * vj * cross;
    PolarFlow {
        value: own * vi * vi + d,
        jac: [2.0 * own * vi + vj * cross, a, vi * cross, -a],
        hess: [
            [2.0 * own, vj * angle, cross, -vj * angle],
            [vj * angle, -d, vi * angle, d],
            [cross, vi * angle, 0.0, -vi * angle],
            [-vj * angle, d, -vi * angle, -d],
        ],
    }
}

/// Evaluate P and Q at one end. The sine and cosine use angle_i minus angle_j.
#[inline]
pub fn terminal_flows(
    vi: f64, vj: f64, line: &[f64; 9], side: usize, sin: f64, cos: f64,
) -> [PolarFlow; 2] {
    let z = 4 * side;
    let c = line[z + 2] * cos + line[z + 3] * sin;
    let d = line[z + 2] * sin - line[z + 3] * cos;
    [flow(vi, vj, line[z], c, -d), flow(vi, vj, -line[z + 1], d, c)]
}

/// 2x2 complex branch admittance matrix in polar-ready real/imag form.
#[derive(Copy, Clone, Debug, Default)]
pub struct BranchAdmittance {
    pub gff: f64,
    pub bff: f64,
    pub gft: f64,
    pub bft: f64,
    pub gtt: f64,
    pub btt: f64,
    pub gtf: f64,
    pub btf: f64,
}

impl BranchAdmittance {
    /// Compute exact asymmetric 2x2 branch admittance matrix from series `(r, x)`,
    /// total line charging `b`, off-nominal tap ratio `tap > 0`, and phase shift `shift_rad`.
    #[inline]
    pub fn from_pi_model(r: f64, x: f64, b_chg: f64, tap: f64, shift_rad: f64) -> Self {
        let tap_eff = if tap == 0.0 { 1.0 } else { tap };
        let (re, im, denom) = crate::audit::series_factors(r, x);
        let g = re / denom;
        let b = -im / denom;
        let b_diag = b + 0.5 * b_chg;
        let (sin_s, cos_s) = shift_rad.sin_cos();
        let inv_tap = 1.0 / tap_eff;
        let inv_tap2 = inv_tap * inv_tap;

        // y_ff = (g + j b_diag) / tap^2
        let gff = g * inv_tap2;
        let bff = b_diag * inv_tap2;
        // y_tt = g + j b_diag
        let gtt = g;
        let btt = b_diag;
        // y_ft = -(g + j b) / (tap * exp(-j shift)) = -(g + j b) * exp(+j shift) / tap
        let gft = -(g * cos_s - b * sin_s) * inv_tap;
        let bft = -(g * sin_s + b * cos_s) * inv_tap;
        // y_tf = -(g + j b) / (tap * exp(+j shift)) = -(g + j b) * exp(-j shift) / tap
        let gtf = -(g * cos_s + b * sin_s) * inv_tap;
        let btf = -(-g * sin_s + b * cos_s) * inv_tap;

        Self {
            gff,
            bff,
            gft,
            bft,
            gtt,
            btt,
            gtf,
            btf,
        }
    }

    #[inline]
    pub fn to_line_row(self, rate_sq: f64) -> [f64; 9] {
        [
            self.gff, self.bff, self.gft, self.bft, self.gtt, self.btt, self.gtf, self.btf, rate_sq,
        ]
    }
}

/// Per-branch 2-tier elastic thermal TCRP specification (in solver cost-scaled units).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ThermalSoftSpec {
    pub w1: f64,
    pub c1: f64,
    pub c2: f64,
    pub enabled: bool,
}

impl Default for ThermalSoftSpec {
    fn default() -> Self {
        Self {
            w1: 0.0,
            c1: f64::INFINITY,
            c2: f64::INFINITY,
            enabled: false,
        }
    }
}

/// Per-bus 2-tier elastic voltage TCRP specification (in solver cost-scaled units).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct VoltageSoftSpec {
    pub w1: f64,
    pub c1: f64,
    pub c2: f64,
    pub enabled: bool,
}

impl Default for VoltageSoftSpec {
    fn default() -> Self {
        Self {
            w1: 0.0,
            c1: f64::INFINITY,
            c2: f64::INFINITY,
            enabled: false,
        }
    }
}

/// Per-bus, per-channel (P or Q) 2-tier elastic mismatch specification (cost-scaled).
/// Exact C3 single-tier L1 uses `w1 = 0.0, c1 = c2 = c_p * dt / cost_scale`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BusPqChannelSpec {
    pub w1: f64,
    pub c1: f64,
    pub c2: f64,
    pub enabled: bool,
}

impl Default for BusPqChannelSpec {
    fn default() -> Self {
        Self {
            w1: 0.0,
            c1: f64::INFINITY,
            c2: f64::INFINITY,
            enabled: false,
        }
    }
}

/// Native HVDC link specification matching the Frozen Shared Contract:
/// `dc_ends = [fr_bus, to_bus]`,
/// `dc_params = [p_min, p_max, q_fr_min, q_fr_max, q_to_min, q_to_max, loss0, loss1, s_fr_max, s_to_max, c1, c2]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HvdcSpec {
    pub fr_bus: usize,
    pub to_bus: usize,
    pub p_min: f64,
    pub p_max: f64,
    pub q_fr_min: f64,
    pub q_fr_max: f64,
    pub q_to_min: f64,
    pub q_to_max: f64,
    pub loss0: f64,
    pub loss1: f64,
    pub s_fr_max: f64,
    pub s_to_max: f64,
    pub c1: f64,
    pub c2: f64,
}

impl HvdcSpec {
    #[inline]
    pub fn from_raw(ends: [usize; 2], p: [f64; 12]) -> Self {
        Self {
            fr_bus: ends[0],
            to_bus: ends[1],
            p_min: p[0],
            p_max: p[1],
            q_fr_min: p[2],
            q_fr_max: p[3],
            q_to_min: p[4],
            q_to_max: p[5],
            loss0: p[6],
            loss1: p[7],
            s_fr_max: p[8],
            s_to_max: p[9],
            c1: p[10],
            c2: p[11],
        }
    }

    #[inline]
    pub fn to_raw(self) -> ([usize; 2], [f64; 12]) {
        (
            [self.fr_bus, self.to_bus],
            [
                self.p_min,
                self.p_max,
                self.q_fr_min,
                self.q_fr_max,
                self.q_to_min,
                self.q_to_max,
                self.loss0,
                self.loss1,
                self.s_fr_max,
                self.s_to_max,
                self.c1,
                self.c2,
            ],
        )
    }

    /// Construct a lossless ARPA-E C3 HVDC link (`p_dc in [-pdc_ub, +pdc_ub]`, zero losses/cost/MVA circle).
    #[inline]
    pub fn c3_lossless(
        fr_bus: usize,
        to_bus: usize,
        pdc_ub: f64,
        q_fr_min: f64,
        q_fr_max: f64,
        q_to_min: f64,
        q_to_max: f64,
    ) -> Self {
        Self {
            fr_bus,
            to_bus,
            p_min: -pdc_ub,
            p_max: pdc_ub,
            q_fr_min,
            q_fr_max,
            q_to_min,
            q_to_max,
            loss0: 0.0,
            loss1: 0.0,
            s_fr_max: 0.0,
            s_to_max: 0.0,
            c1: 0.0,
            c2: 0.0,
        }
    }
}

/// Unified 2-tier elastic TCRP configuration for single-period AC-OPF.
#[derive(Clone, Debug, Default)]
pub struct SoftTcrpConfig {
    /// Optional per-branch `[w1_pu, c1_scaled, c2_scaled]` in original branch order.
    pub thermal: Option<Vec<[f64; 3]>>,
    /// Optional per-bus `[w1_pu, c1_scaled, c2_scaled]` in original bus order.
    pub voltage: Option<Vec<[f64; 3]>>,
    /// Optional per-bus `[w_p1, c_p1, c_p2, w_q1, c_q1, c_q2]` in original bus order.
    pub bus_pq: Option<Vec<[f64; 6]>>,
}

/// Options for single-period AC-OPF solves.
#[derive(Copy, Clone, Debug)]
pub struct OpfOptions {
    pub max_steps: usize,
    pub damping: f64,
    pub tol: f64,
    pub push: f64,
    pub recovery: bool,
}

impl Default for OpfOptions {
    fn default() -> Self {
        Self {
            max_steps: 240,
            damping: 1e-6,
            tol: 1e-6,
            push: 0.2,
            recovery: false,
        }
    }
}

/// Complete independent float64 KKT audit report for AC-OPF (hard, elastic TCRP, bus P/Q, HVDC).
#[derive(Copy, Clone, Debug, Default)]
pub struct KktAuditReport {
    pub ok: bool,
    pub cost: f64,
    pub thermal_penalty: f64,
    pub voltage_penalty: f64,
    pub bus_p_penalty: f64,
    pub bus_q_penalty: f64,
    pub hvdc_cost: f64,
    pub total_cost: f64,
    pub kkt: f64,
    pub pf: f64,
    pub stationarity: f64,
    pub fb_box: f64,
    pub fb_line: f64,
    pub fb_angle: f64,
    pub fb_hvdc: f64,
    pub ineq: f64,
    pub angle_violation: f64,
    pub dual_negative: f64,
    pub max_thermal_overload_pu: f64,
    pub max_voltage_violation_pu: f64,
    pub max_bus_p_mismatch_pu: f64,
    pub max_bus_q_mismatch_pu: f64,
}

/// Wrap phase-shifter angles into `(-pi, pi]` to avoid 2*pi branch-cut blowups.
#[inline]
pub fn wrap_shift_rad(s: f64) -> f64 {
    let pi = std::f64::consts::PI;
    pi - (pi - s).rem_euclid(2.0 * pi)
}
