//! Exact dependencies in the active AC equations.
use super::{Branch, HardPoint, Local, Matrix, OMIT, WIDTH};
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct BindingPair {
    leaf: usize,
    edge: usize,
    has_p: bool,
    has_q: bool,
    compatible: bool,
}

// With only a series element and an ideal tap, the two terminal
// currents are proportional. Scaling both admittances leaves the
// ratio of MVA magnitudes fixed at a given pair of voltages.
fn series_only(y: &[f64; 9]) -> bool {
    let re = y[0] * y[4] - y[1] * y[5] - (y[2] * y[6] - y[3] * y[7]);
    let im = y[0] * y[5] + y[1] * y[4] - (y[2] * y[7] + y[3] * y[6]);
    let size = y[0].hypot(y[1]) * y[4].hypot(y[5]);
    size.is_normal() && re.hypot(im) <= 16. * f64::EPSILON * size
}

fn lossless(y: &[f64; 9]) -> bool {
    y[0] == 0. && y[4] == 0. && y[2] == -y[6] && y[3] == y[7]
}

#[derive(Clone, Copy)]
struct ReactiveTransfer {
    leaf: usize,
    voltage: usize,
    strength: f64,
    edge: usize,
}

#[derive(Default)]
struct Group {
    free: Option<(usize, [usize; 2], f64)>,
    reactive: Option<ReactiveTransfer>,
    voltage: Option<BindingPair>,
}

pub(super) struct Radial {
    degree: Vec<usize>,
    groups: Vec<Group>,
    drop: Vec<usize>,
    pub ambiguous_p: Vec<bool>,
    pub ambiguous_q: Vec<bool>,
    pub ambiguous_line: Vec<bool>,
    pub ambiguous_rating: Vec<bool>,
}

impl Radial {
    pub fn new(n: usize, ends: &[[usize; 2]]) -> Self {
        let mut degree = vec![0; n];
        for &[a, b] in ends {
            degree[a] += 1;
            degree[b] += 1;
        }
        Self {
            degree,
            groups: (0..n).map(|_| Group::default()).collect(),
            drop: Vec::new(),
            ambiguous_p: vec![false; n],
            ambiguous_q: vec![false; n],
            ambiguous_line: vec![false; ends.len()],
            ambiguous_rating: vec![false; ends.len()],
        }
    }

    pub fn inspect(
        &mut self,
        point: &HardPoint<'_>,
        edge: usize,
        jet: &Branch,
        h: &[Local; WIDTH],
        price_diag: &[f64],
        zero_cost: &[bool],
    ) {
        let at = |i: usize, j: usize| h[i.max(j)][i.min(j)];
        let line = point.lines[edge];
        for side in 0..2 {
            let i = point.ends[edge][side];
            let j = point.ends[edge][1 - side];
            let v = 4 * side;
            let a = v + 1;
            let p = v + 2;
            let q = v + 3;
            let u = 4 - v;
            let ids = &jet.ids;
            if self.degree[i] != 1 || ids[a] == OMIT {
                continue;
            }

            // A free zero-cost unit can supply both P and Q through a
            // lossy stub. The two terminal powers at the parent are local
            // coordinates for the leaf voltage and angle. Only their sum
            // over such leaves is determined by the rest of the network.
            if zero_cost[i]
                && ids[v] != OMIT
                && ids[p] == OMIT
                && ids[q] == OMIT
                && ids[u + 2] != OMIT
                && ids[u + 3] != OMIT
                && ids[8..].iter().all(|&x| x == OMIT)
            {
                let (pv, pa) = (at(u + 2, v), at(u + 2, a));
                let (qv, qa) = (at(u + 3, v), at(u + 3, a));
                let det = (pv * qa - qv * pa).abs();
                if det > 1e-10 * pv.hypot(pa) * qv.hypot(qa) {
                    let best = &mut self.groups[j].free;
                    let current = (i, [ids[v], ids[a]], det);
                    if let Some((other, pair, strength)) = *best {
                        self.ambiguous_q[i] = true;
                        self.ambiguous_q[other] = true;
                        if strength >= det {
                            self.drop.extend(current.1);
                        } else {
                            self.drop.extend(pair);
                            *best = Some(current);
                        }
                    } else {
                        *best = Some(current);
                    }
                    continue;
                }
            }

            // A lossless stub transmits exactly the real power supplied at
            // the leaf. At fixed P, a free V changes the parent's Q. If two
            // such leaves meet, only their total Q enters the remaining grid.
            if ids[v] != OMIT
                && ids[q] == OMIT
                && ids[8..].iter().all(|&x| x == OMIT)
                && point.buses[i][0] == 0.
                && lossless(&line)
            {
                let pa = at(p, a);
                let pv = at(p, v);
                if pa.abs() <= 1e-10 * pv.abs() {
                    continue;
                }
                let transfer = (at(u + 3, v) - at(u + 3, a) * (pv / pa)).abs();
                if !transfer.is_finite() || transfer == 0. {
                    continue;
                }
                if ids[u + 3] == OMIT {
                    self.drop.push(ids[v]);
                    self.ambiguous_q[i] = true;
                } else {
                    let best = &mut self.groups[j].reactive;
                    let current = ReactiveTransfer {
                        leaf: i,
                        voltage: ids[v],
                        strength: transfer,
                        edge,
                    };
                    if let Some(other) = *best {
                        self.ambiguous_q[i] = true;
                        self.ambiguous_q[other.leaf] = true;
                        if other.strength >= transfer {
                            self.drop.push(ids[v]);
                        } else {
                            self.drop.push(other.voltage);
                            *best = Some(current);
                        }
                    } else {
                        *best = Some(current);
                    }
                }
            }

            // At a fixed leaf voltage, two independent equations determine
            // the angle difference and the parent's voltage. Further such
            // pairs at that parent repeat the voltage equation. Perturbing
            // one of the pairs alone need not admit a smooth solution.
            if ids[v] != OMIT || (ids[p] != OMIT && price_diag[i] != 0.) {
                continue;
            }
            let mut rows = [p, q, 8, 9, 10].into_iter().filter(|&r| ids[r] != OMIT);
            let (Some(r), Some(s), None) = (rows.next(), rows.next(), rows.next()) else {
                continue;
            };
            let (a1, a2) = (at(r, a), at(s, a));
            let (u1, u2) = (at(r, u), at(s, u));
            let det = a1 * u2 - a2 * u1;
            if det.abs() <= 1e-10 * a1.hypot(u1) * a2.hypot(u2) {
                continue;
            }
            let pair = BindingPair {
                leaf: i,
                edge,
                has_p: ids[p] != OMIT,
                has_q: ids[q] != OMIT,
                compatible: r == 8 && s == 9 && series_only(&line),
            };
            if ids[u] != OMIT && self.groups[j].voltage.is_none() {
                self.groups[j].voltage = Some(pair);
                continue;
            }
            let remove = if a1.abs() >= a2.abs() { s } else { r };
            self.drop.push(ids[remove]);
            self.mark_pair(pair);
            if let Some(other) = self.groups[j].voltage {
                self.mark_pair(other);
            }
        }
    }

    /// Two lossless branches connect a free reactive source to another
    /// through one unconstrained junction. Holding both active transfers
    /// fixed leaves a single Q balance for the two voltage magnitudes.
    pub fn corridors(&mut self, point: &HardPoint<'_>, slots: &[[usize; 4]], jets: &[Branch]) {
        for (e, &[a, b]) in point.ends.iter().enumerate() {
            for (j, k) in [(a, b), (b, a)] {
                let Some(child) = self.groups[j].reactive else {
                    continue;
                };
                if child.edge == e
                    || self.degree[j] != 2
                    || point.buses[j][0] != 0.
                    || slots[j].contains(&OMIT)
                    || slots[child.leaf][2] == OMIT
                    || slots[k][3] != OMIT
                    || !lossless(&point.lines[e])
                    || jets[e].ids[8..].iter().any(|&v| v != OMIT)
                {
                    continue;
                }
                let [v, angle, ..] = point.bus[j];
                let mut slope = 2. * point.buses[j][1] * v;
                let mut scale = slope.abs();
                for (line, to) in [(child.edge, child.leaf), (e, k)] {
                    let side = usize::from(point.ends[line][1] == j);
                    let (s, c) = (angle - point.bus[to][1]).sin_cos();
                    let [p, q] = native_grid_core::types::terminal_flows(
                        v,
                        point.bus[to][0],
                        &point.lines[line],
                        side,
                        s,
                        c,
                    );
                    if p.jac[1].abs() <= 1e-10 * p.jac[0].abs() {
                        slope = f64::NAN;
                        break;
                    }
                    let adjust = q.jac[1] * (p.jac[0] / p.jac[1]);
                    slope -= q.jac[0] - adjust;
                    scale += q.jac[0].abs() + adjust.abs();
                }
                if slope.abs() > 1e-10 * scale && slope.is_finite() {
                    self.drop.push(slots[j][0]);
                    self.ambiguous_q[child.leaf] = true;
                    self.ambiguous_q[j] = true;
                }
            }
        }
    }

    fn mark_pair(&mut self, pair: BindingPair) {
        self.ambiguous_line[pair.edge] = !pair.compatible;
        self.ambiguous_rating[pair.edge] = !pair.compatible;
        self.ambiguous_p[pair.leaf] = pair.has_p;
        self.ambiguous_q[pair.leaf] = pair.has_q;
    }

    /// Two identical active end ratings on parallel circuits give a
    /// single equality. Changing only one circuit breaks the equality.
    /// Repeated angle limits share a row independent of the line scale.
    pub fn parallel(&mut self, point: &HardPoint<'_>, jets: &[Branch]) {
        let mut thermal = HashMap::new();
        let mut angle = HashMap::new();
        for (e, jet) in jets.iter().enumerate() {
            let ends = point.ends[e];
            let line = point.lines[e];
            for side in 0..2 {
                let id = jet.ids[8 + side];
                if id == OMIT {
                    continue;
                }
                let k = 4 * side;
                let y = [line[k], line[k + 1], line[k + 2], line[k + 3], line[8]];
                let key = (ends[side], ends[1 - side], y.map(f64::to_bits));
                if let Some(other) = thermal.insert(key, e) {
                    self.drop.push(id);
                    self.ambiguous_line[other] = true;
                    self.ambiguous_line[e] = true;
                    self.ambiguous_rating[other] = true;
                    self.ambiguous_rating[e] = true;
                }
            }
            let [a, b] = ends;
            if jet.ids[10] != OMIT && angle.insert((a.min(b), a.max(b)), e).is_some() {
                self.drop.push(jet.ids[10]);
            }
        }
    }

    /// Two fixed-voltage PQ buses with identical phasors and incident
    /// stamps have the same two balance rows up to their own angle column.
    /// Each angle consumes one row. The second row on the neighbours is
    /// common. Compare exact inputs so close, distinct circuits stay apart.
    pub fn identical_pq(
        &mut self,
        point: &HardPoint<'_>,
        slots: &[[usize; 4]],
        jets: &[Branch],
        price_diag: &[f64],
    ) {
        let mut incident: Vec<Vec<usize>> = vec![vec![]; slots.len()];
        for (e, &[a, b]) in point.ends.iter().enumerate() {
            for i in [a, b] {
                if self.degree[i] > 1
                    && slots[i][0] == OMIT
                    && !slots[i][1..].contains(&OMIT)
                    && price_diag[i] == 0.
                {
                    incident[i].push(e);
                }
            }
        }
        let mut seen: HashMap<_, usize> = HashMap::new();
        for (i, edges) in incident.iter().enumerate() {
            if edges.is_empty()
                || edges
                    .iter()
                    .any(|&e| jets[e].ids[8..].iter().any(|&s| s != OMIT))
            {
                continue;
            }
            let [v, a, ..] = point.bus[i];
            let mut rows = Vec::with_capacity(edges.len());
            let mut angle = [0.; 2];
            for &e in edges {
                let side = usize::from(point.ends[e][1] == i);
                let j = point.ends[e][1 - side];
                let k = 4 * side;
                let y = point.lines[e];
                let stamp = [y[k], y[k + 1], y[k + 2], y[k + 3]];
                rows.push((j, stamp.map(f64::to_bits)));
                let (s, c) = (a - point.bus[j][1]).sin_cos();
                let flow =
                    native_grid_core::types::terminal_flows(v, point.bus[j][0], &y, side, s, c);
                angle[0] += flow[0].jac[1];
                angle[1] += flow[1].jac[1];
            }
            if angle == [0., 0.] {
                continue;
            }
            rows.sort_unstable();
            if let Some(other) = seen.insert((v.to_bits(), a.to_bits(), rows), i) {
                let remove = if angle[0].abs() >= angle[1].abs() {
                    3
                } else {
                    2
                };
                self.drop.push(slots[i][remove]);
                for k in [other, i] {
                    self.ambiguous_p[k] = true;
                    self.ambiguous_q[k] = true;
                    for &e in &incident[k] {
                        self.ambiguous_line[e] = true;
                    }
                }
            }
        }
    }

    /// Take a principal submatrix. No shift is added to any retained pivot.
    pub fn reduce(&self, m: &mut Matrix, slots: &mut [[usize; 4]], jets: &mut [Branch]) {
        if self.drop.is_empty() {
            return;
        }
        let mut index = vec![0; m.n];
        for &k in &self.drop {
            index[k] = OMIT;
        }
        m.n = 0;
        for x in &mut index {
            if *x != OMIT {
                *x = m.n;
                m.n += 1;
            }
        }
        for k in slots
            .iter_mut()
            .flatten()
            .chain(jets.iter_mut().flat_map(|x| &mut x.ids))
        {
            if *k != OMIT {
                *k = index[*k];
            }
        }
        let mut written = 0;
        for k in 0..m.val.len() {
            let (r, c) = (index[m.row[k]], index[m.col[k]]);
            if r != OMIT && c != OMIT {
                m.row[written] = r;
                m.col[written] = c;
                m.val[written] = m.val[k];
                written += 1;
            }
        }
        m.row.truncate(written);
        m.col.truncate(written);
        m.val.truncate(written);
    }
}
