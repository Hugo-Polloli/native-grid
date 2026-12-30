//! Literal MATPOWER v2 tables for PGLib AC cases with polynomial costs.
//! Read numeric data only. Statements that modify a table are unsupported.
use crate::{connected_components, BranchAdmittance};
use std::collections::HashMap;
use std::str::FromStr;

#[derive(Debug)]
pub struct PglibCase {
    pub base_mva: f64,
    pub slack: usize,
    /// External numbers, in the order of in-service rows.
    pub bus_numbers: Vec<u32>,
    pub bus_types: Vec<u8>,
    /// Shunt conductance and susceptance, then V and angle bounds.
    pub buses: Vec<[f64; 6]>,
    pub load: Vec<[f64; 2]>,
    /// Internal bus, P and Q bounds, then quadratic, linear and fixed costs.
    pub generators: Vec<[f64; 8]>,
    /// Original generator schedules (P, Q and voltage target) in per unit.
    pub setpoints: Vec<[f64; 3]>,
    pub cost_scale: f64,
    pub ends: Vec<[usize; 2]>,
    /// R, X, total charging, tap, phase shift in degrees, squared pu rating.
    pub pi: Vec<[f64; 6]>,
    /// Branch angle difference limits in radians.
    pub angles: Vec<[f64; 2]>,
}

impl PglibCase {
    pub fn lines(&self) -> Vec<[f64; 9]> {
        self.pi
            .iter()
            .map(|&[r, x, b, tap, deg, limit]| {
                BranchAdmittance::from_pi_model(r, x, b, tap, deg.to_radians()).to_line_row(limit)
            })
            .collect()
    }

    pub fn scaled_generators(&self) -> Vec<[f64; 7]> {
        self.generators
            .iter()
            .map(|&[i, pl, ph, ql, qh, c2, c1, _]| {
                [
                    i,
                    pl,
                    ph,
                    ql,
                    qh,
                    c2 / self.cost_scale,
                    c1 / self.cost_scale,
                ]
            })
            .collect()
    }
}

type Result<T> = std::result::Result<T, String>;

fn number(s: &str) -> Result<f64> {
    s.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("invalid numeric literal {s:?}"))
}

fn bus_number(x: f64) -> Result<u32> {
    if x < 1. || x > u32::MAX as f64 || x.fract() != 0. {
        return Err(format!("invalid bus number {x}"));
    }
    Ok(x as u32)
}

fn fields(source: &str) -> Result<HashMap<&str, &str>> {
    let mut rest = source.trim();
    if let Some(decl) = rest.strip_prefix("function ") {
        let (head, tail) = decl.split_once('\n').ok_or("missing case data")?;
        let (out, name) = head.split_once('=').ok_or("invalid function declaration")?;
        if out.trim() != "mpc"
            || name.trim().is_empty()
            || !name
                .trim()
                .chars()
                .all(|c| c == '_' || c.is_ascii_alphanumeric())
        {
            return Err("expected a literal mpc function".into());
        }
        rest = tail.trim_start();
    }
    let mut data = HashMap::new();
    while !rest.is_empty() && rest != "end" {
        let (lhs, rhs) = rest.split_once('=').ok_or("expected an mpc assignment")?;
        let name = lhs
            .trim()
            .strip_prefix("mpc.")
            .ok_or("unsupported case statement")?;
        let (value, tail) = match name {
            "version" | "baseMVA" => rhs.split_once(';').ok_or("missing scalar terminator")?,
            "bus" | "gen" | "branch" | "gencost" => {
                let body = rhs
                    .trim_start()
                    .strip_prefix('[')
                    .ok_or("expected a literal matrix")?;
                let (body, tail) = body.split_once(']').ok_or("unterminated matrix")?;
                (
                    body,
                    tail.trim_start()
                        .strip_prefix(';')
                        .ok_or("missing matrix terminator")?,
                )
            }
            _ => return Err(format!("unsupported mpc field {name}")),
        };
        if data.insert(name, value.trim()).is_some() {
            return Err(format!("duplicate mpc.{name}"));
        }
        rest = tail.trim_start();
    }
    for key in ["version", "baseMVA", "bus", "gen", "branch", "gencost"] {
        if !data.contains_key(key) {
            return Err(format!("missing mpc.{key}"));
        }
    }
    Ok(data)
}

fn table(body: &str, name: &str, min_cols: usize) -> Result<Vec<Vec<f64>>> {
    let mut rows = Vec::new();
    let mut width = None;
    for row in body
        .split([';', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let values = row
            .split(|c: char| c == ',' || c.is_ascii_whitespace())
            .filter(|s| !s.is_empty())
            .map(number)
            .collect::<Result<Vec<_>>>()?;
        if values.len() < min_cols || *width.get_or_insert(values.len()) != values.len() {
            return Err(format!(
                "invalid mpc.{name} row length at row {}",
                rows.len() + 1
            ));
        }
        rows.push(values);
    }
    Ok(rows)
}

fn angle_bounds(lo: f64, hi: f64) -> Result<[f64; 2]> {
    if lo > hi {
        return Err("inverted angle limits".into());
    }
    let off = (lo == 0. && hi == 0.) || (lo <= -360. && hi >= 360.);
    Ok([
        if off || lo < -360. {
            f64::NEG_INFINITY
        } else {
            lo.to_radians()
        },
        if off || hi > 360. {
            f64::INFINITY
        } else {
            hi.to_radians()
        },
    ])
}

impl FromStr for PglibCase {
    type Err = String;

    fn from_str(source: &str) -> Result<Self> {
        let mut clean = String::with_capacity(source.len());
        for line in source.trim_start_matches('\u{feff}').lines() {
            clean.push_str(line.split_once('%').map_or(line, |x| x.0));
            clean.push('\n');
        }
        let data = fields(&clean)?;
        let base = number(data["baseMVA"])?;
        if data["version"] != "'2'" || base <= 0. {
            return Err("expected MATPOWER v2 with positive baseMVA".into());
        }
        let mut buses = Vec::new();
        let mut load = Vec::new();
        let mut bus_numbers = Vec::new();
        let mut bus_types = Vec::new();
        let mut slack = None;
        let mut indices = HashMap::new();
        for row in table(data["bus"], "bus", 13)? {
            let id = bus_number(row[0])?;
            let k = row[1];
            if !matches!(k, 1. | 2. | 3. | 4.) {
                return Err(format!("invalid type for bus {id}"));
            }
            let index = buses.len();
            if indices.insert(id, (k != 4.).then_some(index)).is_some() {
                return Err(format!("duplicate bus {id}"));
            }
            if k == 4. {
                continue;
            }
            if k == 3. && slack.replace(index).is_some() {
                return Err("multiple active references".into());
            }
            let angle = if k == 3. { 0. } else { f64::INFINITY };
            let b = [
                row[4] / base,
                row[5] / base,
                row[12],
                row[11],
                -angle,
                angle,
            ];
            let demand = [row[2] / base, row[3] / base];
            if row[12] <= 0.
                || !crate::audit::valid_bus(&b)
                || !demand.iter().all(|x| x.is_finite())
            {
                return Err(format!("invalid voltage or injection at bus {id}"));
            }
            buses.push(b);
            load.push(demand);
            bus_numbers.push(id);
            bus_types.push(k as u8);
        }
        let slack = slack.ok_or("no active reference")?;
        let lookup = |x| -> Result<Option<usize>> {
            let id = bus_number(x)?;
            indices
                .get(&id)
                .copied()
                .ok_or_else(|| format!("no bus {id}"))
        };

        let units = table(data["gen"], "gen", 10)?;
        let costs = table(data["gencost"], "gencost", 5)?;
        if units.len() != costs.len() {
            return Err("expected one cost row per generator".into());
        }
        let mut generators = Vec::new();
        let mut setpoints = Vec::new();
        let mut cost_scale: f64 = 1.;
        for (row, cost) in units.iter().zip(costs) {
            let Some(i) = lookup(row[0])? else { continue };
            if row[7] <= 0. {
                continue;
            }
            if row[10..row.len().min(16)].iter().any(|&v| v != 0.) {
                return Err("sloping generator capability curves are unsupported".into());
            }
            if cost[0] != 2.
                || !matches!(cost[3], 1. | 2. | 3.)
                || cost.len() < 4 + cost[3] as usize
            {
                return Err("expected polynomial cost through degree two".into());
            }
            let mut poly = [0.; 3];
            let n = cost[3] as usize;
            poly[3 - n..].copy_from_slice(&cost[4..4 + n]);
            let [c2, c1, c0] = [poly[0] * base * base, poly[1] * base, poly[2]];
            let unit = [
                i as f64,
                row[9] / base,
                row[8] / base,
                row[4] / base,
                row[3] / base,
                c2,
                c1,
                c0,
            ];
            let schedule = [row[1] / base, row[2] / base, row[5]];
            if !unit.iter().chain(&schedule).all(|x| x.is_finite())
                || unit[1] > unit[2]
                || unit[3] > unit[4]
                || c2 < 0.
                || row[5] <= 0.
            {
                return Err(format!("invalid unit or cost at bus {}", row[0]));
            }
            if unit[2] > unit[1] {
                cost_scale = cost_scale.max(c2).max(c1.abs());
            }
            generators.push(unit);
            setpoints.push(schedule);
        }

        let mut ends = Vec::new();
        let mut pi = Vec::new();
        let mut angles = Vec::new();
        for row in table(data["branch"], "branch", 13)? {
            let (f, t) = (lookup(row[0])?, lookup(row[1])?);
            if !matches!(row[10], 0. | 1.) {
                return Err("invalid branch status".into());
            }
            let (Some(f), Some(t)) = (f, t) else { continue };
            if row[10] == 0. {
                continue;
            }
            let rate = if row[5] == 0. {
                f64::INFINITY
            } else {
                row[5] / base
            };
            let tap = if row[8] == 0. { 1. } else { row[8] };
            let line = [row[2], row[3], row[4], tap, row[9], rate * rate];
            if f == t
                || !crate::audit::valid_pi(&line)
                || rate <= 0.
                || (row[5] != 0. && (!line[5].is_normal() || !rate.is_finite()))
            {
                return Err("invalid branch impedance, tap or rating".into());
            }
            ends.push([f, t]);
            pi.push(line);
            angles.push(angle_bounds(row[11], row[12])?);
        }
        if generators.is_empty() || ends.is_empty() || connected_components(buses.len(), &ends) != 1
        {
            return Err("expected a connected grid with generation".into());
        }
        // Give the interior-point angle rows finite slack. A simple path
        // has fewer than n edges, allowing two turns per edge for wrapping.
        let max_angle = angles
            .iter()
            .flatten()
            .filter(|x| x.is_finite())
            .fold(0_f64, |v, x| v.max(x.abs()));
        let span = buses.len() as f64 * (max_angle + 4. * std::f64::consts::PI);
        if !span.is_finite() {
            return Err("angle limits overflow".into());
        }
        for a in angles.iter_mut().flatten() {
            *a = a.clamp(-span, span);
        }
        Ok(Self {
            base_mva: base,
            slack,
            bus_numbers,
            bus_types,
            buses,
            load,
            generators,
            setpoints,
            cost_scale,
            ends,
            pi,
            angles,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DATA: &str = "function mpc = literal
    mpc.version = '2'; mpc.baseMVA = 100;
    mpc.bus = [
      91 3 0 0 0 0 1 1 0 100 1 1.1 .9; % reference
      17 4 0 0 0 0 1 1 0 100 1 1.1 .9;
      11 1 85 -7 2 3 1 1 0 100 1 1.1 .9;
    ];
    mpc.gen = [17 0 0 50 -50 1 100 1 100 0;
               11 0 0 50 -50 1 100 0 100 0;
               91 80 15 50 -50 1.02 100 1 100 5;];
    mpc.gencost = [2 0 0 3 0 2 0; 2 0 0 3 0 3 0; 2 0 0 3 .01 4 7;];
    mpc.branch = [91 17 0 .1 0 70 70 70 0 0 1 -10 10;
                  91 11 .02 .1 .04 80 80 80 1.02 15 1 -15 30;];
    ";

    #[test]
    fn original_rows_and_units_survive_filtering() {
        let c: PglibCase = DATA.parse().unwrap();
        assert_eq!(c.bus_numbers, [91, 11]);
        assert_eq!(c.ends, [[0, 1]]);
        assert_eq!(c.generators, [[0., 0.05, 1., -0.5, 0.5, 100., 400., 7.]]);
        assert_eq!(c.setpoints, [[0.8, 0.15, 1.02]]);
        assert_eq!(c.cost_scale, 400.);
        assert_eq!(c.scaled_generators()[0][5..], [0.25, 1.]);
        assert_eq!(c.load[1], [0.85, -0.07]);
        assert!((c.angles[0][1] - std::f64::consts::PI / 6.).abs() < 1e-14);
        assert!((c.pi[0][5] - 0.64).abs() < 1e-15);
        let y = c.lines()[0];
        assert_ne!(y[2], y[6]);
    }

    #[test]
    fn rejects_partial_or_computed_tables() {
        for bad in [
            DATA.replace("91 11 .02", "91 12 .02"),
            DATA.replace("91 11 .02", "91 11 NaN"),
            DATA.replace("11 1 85", "91 1 85"),
            DATA.replace("1.1 .9", "1.1 -0.1"),
            DATA.replace("85 -7", "80+5 -7"),
            DATA.replace("= 100;", "= 0;"),
            DATA.replace("2 0 0 3 .01", "1 0 0 3 .01"),
            format!("{DATA} mpc.bus(1,3) = 5;"),
            format!("{DATA} mpc.baseMVA = 20;"),
        ] {
            assert!(bad.parse::<PglibCase>().is_err(), "{bad}");
        }
    }
}
