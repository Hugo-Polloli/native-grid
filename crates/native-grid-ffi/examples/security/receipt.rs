//! Optional numerical output for replay. Rows follow case order with the
//! open line omitted in each contingency. No solver state is reloaded.
use super::{Dispatch, Preventive, Result, Schedule};
use native_grid_ots::curvature::SecondOrderSensitivity;
use native_grid_pf::{Error, Fault, Impedance, Solution};
use native_grid_scopf::{BranchLeverage, ContingencyStatus};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

pub struct Receipt<'a>(pub &'a Path);

impl Receipt<'_> {
    fn table<const N: usize>(
        &self,
        name: &str,
        rows: impl IntoIterator<Item = [f64; N]>,
    ) -> Result<()> {
        let file = File::create_new(self.0.join(format!("{name}.csv")))?;
        let mut out = BufWriter::new(file);
        for row in rows {
            for (i, x) in row.iter().enumerate() {
                if i != 0 {
                    write!(out, ",")?;
                }
                write!(out, "{x}")?;
            }
            writeln!(out)?;
        }
        out.flush()?;
        Ok(())
    }

    pub fn flows(
        &self,
        plan: &Schedule,
        base: &Solution,
        cuts: &[usize],
        screen: &[std::result::Result<Solution, Error>],
    ) -> Result<()> {
        fs::create_dir(self.0)?;
        self.table(
            "schedule",
            plan.buses
                .iter()
                .map(|b| [b.kind as u8 as f64, b.p, b.q, b.vm, b.q_min, b.q_max]),
        )?;
        self.table("cuts", cuts.iter().map(|&e| [e as f64]))?;
        let mut solutions = vec![base];
        for result in screen {
            solutions.push(result.as_ref().map_err(|why| why.to_string())?);
        }
        self.table(
            "flow",
            solutions.into_iter().flat_map(|x| {
                x.voltage
                    .iter()
                    .zip(&x.limited)
                    .map(|(v, &side)| [v.re, v.im, f64::from(side)])
            }),
        )
    }

    pub fn network(
        &self,
        dc: &[BranchLeverage],
        sensitivity: &SecondOrderSensitivity,
    ) -> Result<()> {
        self.table(
            "leverage",
            dc.iter().map(|z| {
                [
                    z.x_kk,
                    z.leverage,
                    z.denominator,
                    match z.status {
                        ContingencyStatus::Active => 0.,
                        ContingencyStatus::Islanding => 1.,
                        ContingencyStatus::Offline => 2.,
                    },
                ]
            }),
        )?;
        self.table(
            "nodal",
            sensitivity.nodal.iter().map(|z| {
                [
                    z.d_lmp_d_p.unwrap_or(f64::NAN),
                    z.d_vm_d_q.unwrap_or(f64::NAN),
                ]
            }),
        )?;
        self.table(
            "opening",
            sensitivity.branches.iter().map(|z| {
                [
                    z.first.unwrap_or(f64::NAN),
                    z.second.unwrap_or(f64::NAN),
                    z.predicted_delta_cost().unwrap_or(f64::NAN),
                    u8::from(z.is_bridge) as f64,
                ]
            }),
        )
    }

    pub fn dispatch(&self, opf: &Dispatch, preventive: &Preventive) -> Result<()> {
        self.table("opf_bus", opf.buses.iter().copied())?;
        self.table("opf_gen", opf.units.iter().copied())?;
        self.table(
            "opf_line",
            opf.thermal
                .iter()
                .zip(&opf.angle)
                .map(|(t, &a)| [t[0], t[1], a]),
        )?;
        for k in 0..=preventive.cuts.len() {
            let s = preventive.solver.solution(k).ok_or("missing scenario")?;
            self.table(&format!("sc{k}_bus"), s.bus.iter().copied())?;
            self.table(&format!("sc{k}_gen"), s.generators.iter().copied())?;
            self.table(
                &format!("sc{k}_line"),
                s.thermal.iter().zip(s.angle).map(|(t, &a)| [t[0], t[1], a]),
            )?;
            if k != 0 {
                self.table(
                    &format!("sc{k}_ramp"),
                    preventive
                        .generators
                        .iter()
                        .zip(s.ramp)
                        .map(|(&g, &pi)| [g as f64, pi]),
                )?;
            }
        }
        Ok(())
    }

    pub fn fault(&self, fault: &Fault, sweep: &[Impedance]) -> Result<()> {
        self.table(
            "fault",
            [[
                fault.driving_point.bus as f64,
                fault.current.re,
                fault.current.im,
            ]],
        )?;
        self.table("postfault", fault.voltage.iter().map(|v| [v.re, v.im]))?;
        self.table(
            "impedance",
            sweep.iter().map(|z| {
                [
                    z.order,
                    z.bus as f64,
                    z.value.re,
                    z.value.im,
                    z.backward_error,
                ]
            }),
        )
    }
}
