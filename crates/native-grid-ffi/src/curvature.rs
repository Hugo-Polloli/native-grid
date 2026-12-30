//! Active-set AC derivatives in the original bus and branch order.
use super::buffers::{guard, read, write};
use native_grid_ots::curvature::{HardPoint, SensitivityError};

/// Outputs are two nodal derivatives, four branch values and four summary values.
/// Unavailable derivatives are NaN.
/// All slices are contiguous, nonoverlapping and live for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn ng_ots_second_order(
    nb: usize,
    ne: usize,
    ng: usize,
    ends: *const [usize; 2],
    buses: *const [f64; 6],
    lines: *const [f64; 9],
    angles: *const [f64; 2],
    generators: *const [f64; 8],
    cost_scale: f64,
    load: *const [f64; 2],
    bus: *const [f64; 6],
    dispatch: *const [f64; 4],
    thermal: *const [f64; 2],
    angle_dual: *const f64,
    nodal: *mut [f64; 2],
    branches: *mut [f64; 4],
    summary: *mut f64,
) -> i32 {
    ng_ots_second_order_with_rating(
        nb,
        ne,
        ng,
        ends,
        buses,
        lines,
        angles,
        generators,
        cost_scale,
        load,
        bus,
        dispatch,
        thermal,
        angle_dual,
        nodal,
        branches,
        summary,
        std::ptr::null_mut(),
    )
}

/// Same arrays as ng_ots_second_order. The optional last array has one
/// cost derivative per branch with respect to the common per-unit rating.
#[no_mangle]
pub unsafe extern "C" fn ng_ots_second_order_with_rating(
    nb: usize,
    ne: usize,
    ng: usize,
    ends: *const [usize; 2],
    buses: *const [f64; 6],
    lines: *const [f64; 9],
    angles: *const [f64; 2],
    generators: *const [f64; 8],
    cost_scale: f64,
    load: *const [f64; 2],
    bus: *const [f64; 6],
    dispatch: *const [f64; 4],
    thermal: *const [f64; 2],
    angle_dual: *const f64,
    nodal: *mut [f64; 2],
    branches: *mut [f64; 4],
    summary: *mut f64,
    rating: *mut f64,
) -> i32 {
    guard(|| {
        let input = HardPoint {
            ends: read(ends, ne)?,
            buses: read(buses, nb)?,
            lines: read(lines, ne)?,
            angles: read(angles, ne)?,
            generators: read(generators, ng)?,
            cost_scale,
            load: read(load, nb)?,
            bus: read(bus, nb)?,
            dispatch: read(dispatch, ng)?,
            thermal: read(thermal, ne)?,
            angle_dual: read(angle_dual, ne)?,
        };
        let (nodes, edges, info) = (write(nodal, nb)?, write(branches, ne)?, write(summary, 4)?);
        let result = input.sensitivities().map_err(|e| match e {
            SensitivityError::InvalidInput => -1,
            SensitivityError::Unconverged => -3,
            SensitivityError::AmbiguousLimit => -4,
            SensitivityError::Singular => -5,
            SensitivityError::MissingEntry => -6,
        })?;
        for (row, v) in nodes.iter_mut().zip(result.nodal) {
            *row = [
                v.d_lmp_d_p.unwrap_or(f64::NAN),
                v.d_vm_d_q.unwrap_or(f64::NAN),
            ];
        }
        if !rating.is_null() {
            for (dst, v) in write(rating, ne)?.iter_mut().zip(&result.branches) {
                *dst = v.d_cost_d_rate.unwrap_or(f64::NAN);
            }
        }
        for (row, v) in edges.iter_mut().zip(result.branches) {
            *row = [
                v.first.unwrap_or(f64::NAN),
                v.second.unwrap_or(f64::NAN),
                v.predicted_delta_cost().unwrap_or(f64::NAN),
                u8::from(v.is_bridge) as f64,
            ];
        }
        info.copy_from_slice(&[
            result.kkt,
            result.dimension as f64,
            result.active_thermal as f64,
            result.active_angles as f64,
        ]);
        Ok(())
    })
}
