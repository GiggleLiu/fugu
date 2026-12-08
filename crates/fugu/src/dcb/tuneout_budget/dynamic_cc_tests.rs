//! Fixed CCSD amplitudes with an active TDHF field. The independently evaluated
//! Brueckner increment removes the active response already in the CBS correction.

use std::collections::BTreeMap;

use anyhow::{ensure, Result};

use crate::angular::ck_j;
use crate::dcb::all_order::{
    lccsd_reduced_e1, residual_converged, solve_ccsd_core, solve_ccsd_valence, ActiveOrb,
    CoulombSpace, LccsdConfig,
};
use crate::dcb::bspline::DiracSpinor;
use crate::dcb::rpa4c::{EvenOddSpinorVec, RadialSpinorVec, Rpa4cSolution};
use crate::DiracFockAtom;

#[derive(Debug)]
pub(super) struct DynamicIncrement {
    pub cc_even: [f64; 2],
    pub cc_odd: [f64; 2],
    pub br_even: [f64; 2],
    pub br_odd: [f64; 2],
    pub even_au: [f64; 2],
    pub odd_au: [f64; 2],
}

/// The rank-one response only uses the radial components of the ket.
fn radial_spinor(o: &ActiveOrb) -> DiracSpinor {
    DiracSpinor {
        n: o.n,
        kappa: o.kappa,
        l: o.l,
        j: o.j,
        energy_au: o.energy_au,
        p: o.p.clone(),
        q: o.q.clone(),
        dp_plus: Vec::new(),
        dq_minus: Vec::new(),
        coeffs: Vec::new(),
    }
}

fn project(w: &[f64], p: &[f64], q: &[f64], field: &RadialSpinorVec) -> f64 {
    w.iter().enumerate().map(|(i, w)| w * (p[i] * field.0[i] + q[i] * field.1[i])).sum()
}

fn delta_field(
    df: &DiracFockAtom,
    stat: &Rpa4cSolution,
    dynamic: &Rpa4cSolution,
    l: usize,
    j: f64,
    ket: &DiracSpinor,
) -> EvenOddSpinorVec {
    let ((mut p, mut q), odd) = dynamic.apply_to_spinor_even_odd(df, l, j, ket);
    let ((p0, q0), _) = stat.apply_to_spinor_even_odd(df, l, j, ket);
    for (entry, zero) in p.iter_mut().zip(p0) {
        *entry -= zero;
    }
    for (entry, zero) in q.iter_mut().zip(q0) {
        *entry -= zero;
    }
    ((p, q), odd)
}

fn delta_matrices(
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    stat: &Rpa4cSolution,
    dynamic: &Rpa4cSolution,
) -> [Vec<f64>; 2] {
    // Project both ordered matrix elements explicitly. Their exchange phases
    // differ for the Hermitian and anti-Hermitian components of the response.
    let n = cs.orbs.len();
    let mut even = vec![0.; n * n];
    let mut odd = vec![0.; n * n];
    let mut channels = BTreeMap::<_, Vec<&ActiveOrb>>::new();
    for o in &cs.orbs {
        channels.entry(o.kappa).or_default().push(o);
    }
    for ket in &cs.orbs {
        let sp = radial_spinor(ket);
        for bras in channels.values() {
            let (l, j) = (bras[0].l, bras[0].j);
            if ck_j(l, j, ket.l, ket.j, 1) == 0. {
                continue;
            }
            let (field_even, field_odd) = delta_field(df, stat, dynamic, l, j, &sp);
            for bra in bras {
                let index = n * bra.idx + ket.idx;
                even[index] = project(&df.grid.w, &bra.p, &bra.q, &field_even);
                odd[index] = project(&df.grid.w, &bra.p, &bra.q, &field_odd);
            }
        }
    }
    [even, odd]
}

pub(super) fn dynamic_ccsd_increment(
    df: &DiracFockAtom,
    cs: &mut CoulombSpace,
    cfg: &LccsdConfig,
    active_static: &Rpa4cSolution,
    active_dynamic: &Rpa4cSolution,
    br: [&DiracSpinor; 3],
) -> Result<DynamicIncrement> {
    ensure!(
        [active_static, active_dynamic].iter().all(|r| r.converged && r.rank_l == 1 && !r.is_imag)
            && active_static.omega_au == 0.
            && active_dynamic.omega_au >= 0.
            && active_static.residual_gaunt == active_dynamic.residual_gaunt,
        "expected converged active real E1 fields with a common kernel"
    );
    let core = solve_ccsd_core(cs, cfg);
    ensure!(
        residual_converged(core.core.final_residual, cfg.tol),
        "dynamic test: CCSD core residual {}",
        core.core.final_residual
    );
    let [s, p1, p3] = [-1, 1, -2].map(|k| {
        solve_ccsd_valence(
            cs,
            &core,
            cs.lowest_valence_idx(k).expect("missing D-line channel"),
            cfg,
        )
    });
    ensure!(
        [&s, &p1, &p3].iter().all(|p| residual_converged(p.final_residual, cfg.tol)),
        "dynamic test: unconverged CCSD valence"
    );
    let [even, odd] = delta_matrices(df, cs, active_static, active_dynamic);
    let contract = |space: &CoulombSpace| {
        [&p1, &p3].map(|p| lccsd_reduced_e1(space, &core.core, p, &s).d_sd_au)
    };
    // All amplitudes and linked norms stay fixed. z_e1 is the only one-body
    // operator read by lccsd_reduced_e1. Restore it before returning the space.
    let bare = std::mem::replace(&mut cs.z_e1, even);
    let cc_even = contract(cs);
    cs.z_e1 = odd;
    let cc_odd = contract(cs);
    cs.z_e1 = bare;
    let [br_s, br_p1, br_p3] = br;
    let br_delta = [br_p1, br_p3].map(|p| {
        let (e, o) = delta_field(df, active_static, active_dynamic, p.l, p.j, br_s);
        [project(&df.grid.w, &p.p, &p.q, &e), project(&df.grid.w, &p.p, &p.q, &o)]
    });
    let br_even = br_delta.map(|d| d[0]);
    let br_odd = br_delta.map(|d| d[1]);
    let even_au = std::array::from_fn(|k| cc_even[k] - br_even[k]);
    let odd_au = std::array::from_fn(|k| cc_odd[k] - br_odd[k]);
    ensure!(
        even_au.into_iter().chain(odd_au).all(f64::is_finite),
        "nonfinite dynamic CCSD increment"
    );
    Ok(DynamicIncrement { cc_even, cc_odd, br_even, br_odd, even_au, odd_au })
}

#[test]
fn fixed_amplitude_field_increment() {
    let mut dc = crate::DcbConfig::coulomb_only(11, Some(23), 1);
    dc.n_spans = 20;
    dc.l_max = 1;
    let df = DiracFockAtom::solve(dc);
    let cfg = LccsdConfig { l_max: 1, k_max: 2, n_virt_per_kappa: 4, ..Default::default() };
    let mut cs = CoulombSpace::build(&df, &cfg);
    let stat = Rpa4cSolution::solve_active_e1(&df, &cs, 0., false).unwrap();
    let optical = Rpa4cSolution::solve_active_e1(&df, &cs, 0.075, false).unwrap();
    let legs = [(0, 0.5), (1, 0.5), (1, 1.5)].map(|(l, j)| df.lowest_valence(l, j).unwrap());
    let bare = cs.z_e1.clone();
    let zero = dynamic_ccsd_increment(&df, &mut cs, &cfg, &stat, &stat, legs).unwrap();
    assert_eq!(zero.even_au, [0.; 2]);
    assert_eq!(zero.odd_au, [0.; 2]);
    let finite = dynamic_ccsd_increment(&df, &mut cs, &cfg, &stat, &optical, legs).unwrap();
    for k in 0..2 {
        assert!(finite.cc_even[k].abs() > 1e-10 && finite.cc_odd[k].abs() > 1e-10);
        assert!(finite.even_au[k].abs() > 1e-10 && finite.odd_au[k].abs() > 1e-10);
        let (even, odd) =
            optical.apply_to_spinor_even_odd(&df, legs[k + 1].l, legs[k + 1].j, legs[0]);
        let project = |(p, q): (Vec<f64>, Vec<f64>)| {
            df.grid
                .w
                .iter()
                .enumerate()
                .map(|(i, w)| w * (p[i] * legs[k + 1].p[i] + q[i] * legs[k + 1].q[i]))
                .sum::<f64>()
        };
        let d0 = stat.reduced_matrix_element(&df, legs[k + 1], legs[0]);
        assert!((finite.br_even[k] - (project(even) - d0)).abs() < 1e-12);
        assert!((finite.br_odd[k] - project(odd)).abs() < 1e-12);
        assert_eq!(finite.even_au[k], finite.cc_even[k] - finite.br_even[k]);
        assert_eq!(finite.odd_au[k], finite.cc_odd[k] - finite.br_odd[k]);
    }
    assert_eq!(cs.z_e1, bare);

    // Check the entire contraction under bra-ket exchange. A transpose made
    // using the static Hermitian phase would flip the odd result.
    let core = solve_ccsd_core(&cs, &cfg);
    let [s, p1, p3] = [-1, 1, -2]
        .map(|k| solve_ccsd_valence(&cs, &core, cs.lowest_valence_idx(k).unwrap(), &cfg));
    let deltas = delta_matrices(&df, &cs, &stat, &optical);
    for (component, matrix) in deltas.into_iter().enumerate() {
        cs.z_e1 = matrix;
        let (sign, forward) =
            if component == 0 { (1., finite.cc_even) } else { (-1., finite.cc_odd) };
        for (k, p) in [&p1, &p3].into_iter().enumerate() {
            let reverse = lccsd_reduced_e1(&cs, &core.core, &s, p).d_sd_au;
            let angular_phase = if k == 0 { 1. } else { -1. };
            assert!(
                (reverse - sign * angular_phase * forward[k]).abs() < 1e-11,
                "component={component} line={k} forward={} reverse={reverse}",
                forward[k]
            );
        }
    }
}
