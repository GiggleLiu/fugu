//! Principal-line E1 properties in a single canonical or semi-canonical CC space.

use super::*;
use anyhow::{ensure, Context, Result};

/// Equations used for the amplitudes in the linked SD E1 functional.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrincipalCcMethod {
    Lccsd,
    Sdpt,
    Ccsd,
    /// Perturbative 3p2h source evaluated on the converged EA-CCSD state.
    /// Relax the CCSD equations with this source in the energy and singles rows.
    CcsdTriplesS1,
}

#[derive(Debug, Clone)]
pub struct PrincipalCcDipoles {
    pub method: PrincipalCcMethod,
    /// Signed, static <np_j || D || ns>, in ascending j.
    pub dipoles_au: [f64; 2],
    /// Same functional with energy-scaled valence singles and linked norms.
    pub scaled_dipoles_au: [f64; 2],
    /// Sum of squared unscaled singles in ns, np1/2, np3/2 order.
    pub singles_norms: [f64; 3],
    /// (E_target - E_DF) / delta_E_method, in ns, np1/2, np3/2 order.
    pub singles_scale: [f64; 3],
    pub correlation_energies_au: [f64; 3],
    /// (iterations, residual) for the core and each of the three valence states.
    pub convergence: [(usize, f64); 4],
}

fn singles_norm(state: &LccsdValence) -> f64 {
    state.s1.iter().map(|s| s * s).sum()
}

// Each row or column is homogeneous in its own bra or ket amplitude. Scaling
// row/column 3 gives exactly the functional for the rescaled S1 wavefunctions.
fn scale_line(
    line: &LccsdDipoleResult,
    w: &LccsdValence,
    v: &LccsdValence,
    sw: f64,
    sv: f64,
) -> Result<f64> {
    let norm = |state: &LccsdValence, scale: f64| {
        1. + state.norm_n_v + (scale * scale - 1.) * singles_norm(state)
    };
    let (nw, nv) = (norm(w, sw), norm(v, sv));
    ensure!(nw.is_finite() && nw > 0. && nv.is_finite() && nv > 0., "invalid scaled CC norm");
    let mut numerator = 0.;
    for (i, row) in line.blocks.iter().enumerate() {
        for (j, block) in row.iter().enumerate() {
            numerator += block * if i == 3 { sw } else { 1. } * if j == 3 { sv } else { 1. };
        }
    }
    Ok(numerator / (nw * nv).sqrt())
}

fn check_convergence(label: &str, iterations: usize, residual: f64, tol: f64) -> Result<()> {
    ensure!(
        residual_converged(residual, tol),
        "{label} failed after {iterations} iterations, residual {residual:e}, tolerance {tol:e}"
    );
    Ok(())
}

fn evaluate(
    cs: &CoulombSpace,
    core: &LccsdCore,
    states: &[LccsdValence; 3],
    targets: [f64; 3],
    method: PrincipalCcMethod,
    tol: f64,
) -> Result<PrincipalCcDipoles> {
    check_convergence("core", core.iterations, core.final_residual, tol)?;
    let mut energies = [0.; 3];
    let mut scales = [0.; 3];
    let mut convergence = [(core.iterations, core.final_residual); 4];
    for (i, (v, label)) in states.iter().zip(["s", "p1/2", "p3/2"]).enumerate() {
        check_convergence(label, v.iterations, v.final_residual, tol)?;
        ensure!(v.norm_n_v.is_finite() && v.norm_n_v > -1., "invalid {label} linked norm");
        let e = v.delta_e_au + if method == PrincipalCcMethod::Sdpt { v.delta_e_pt_au } else { 0. };
        energies[i] = e;
        scales[i] = (targets[i] - cs.orbs[v.v_idx].energy_au) / e;
        ensure!(scales[i].is_finite(), "undefined {label} singles scale");
        convergence[i + 1] = (v.iterations, v.final_residual);
    }
    let mut dipoles_au = [0.; 2];
    let mut scaled_dipoles_au = [0.; 2];
    for (i, p) in states[1..].iter().enumerate() {
        let line = lccsd_reduced_e1(cs, core, p, &states[0]);
        dipoles_au[i] = line.d_sd_au;
        scaled_dipoles_au[i] = scale_line(&line, p, &states[0], scales[i + 1], scales[0])?;
        ensure!(dipoles_au[i].is_finite() && scaled_dipoles_au[i].is_finite(), "nonfinite E1");
    }
    Ok(PrincipalCcDipoles {
        method,
        dipoles_au,
        scaled_dipoles_au,
        singles_norms: states.each_ref().map(singles_norm),
        singles_scale: scales,
        correlation_energies_au: energies,
        convergence,
    })
}

fn relax_triples_singles(
    cs: &CoulombSpace,
    cc: &CcsdCore,
    cfg: &LccsdConfig,
    cache: &T4CoreCache,
    state: &LccsdValence,
) -> LccsdValence {
    // R1 includes the reference determinant with coefficient one.
    let active = cs.virt_pos_by_kap[&cs.orbs[state.v_idx].kappa]
        .iter()
        .map(|&(pos, orb)| (orb, if orb == state.v_idx { 1. } else { state.s1[pos] }))
        .collect::<Vec<_>>();
    let fb = eval_ea_ccsdt1b_feedback(
        cs,
        cache,
        state.v_idx,
        cs.orbs[state.v_idx].energy_au + state.delta_e_au,
        &active,
        &state.s2_tilde,
        true,
        true,
        false,
    );
    solve_ccsd_valence_impl(cs, cc, state.v_idx, cfg, false, Some((state, &fb.delta_r1)))
}

/// Compute the complete linked 25-block E1 functional in the supplied CC space.
/// Targets are total valence energies (negative Hartree) for ns, np1/2, np3/2.
/// They enter only the separately reported energy-scaled results.
pub fn principal_cc_dipoles(
    cs: &CoulombSpace,
    cfg: &LccsdConfig,
    target_energies_au: [f64; 3],
    methods: &[PrincipalCcMethod],
) -> Result<Vec<PrincipalCcDipoles>> {
    let mut results = Vec::new();
    visit_principal_cc_dipoles(cs, cfg, target_energies_au, methods, |_, row| results.push(row))?;
    results.into_iter().collect()
}

/// Evaluate each selected method once, in enum declaration order, sharing its
/// closed-core solution. The callback receives each row or convergence error
/// immediately. Invalid input returns an outer error before the first solve.
pub fn visit_principal_cc_dipoles(
    cs: &CoulombSpace,
    cfg: &LccsdConfig,
    targets: [f64; 3],
    methods: &[PrincipalCcMethod],
    mut visit: impl FnMut(PrincipalCcMethod, Result<PrincipalCcDipoles>),
) -> Result<()> {
    use PrincipalCcMethod::*;
    ensure!(cs.k_max >= 1 && !cs.core_indices.is_empty(), "missing E1 rank or active core");
    ensure!(
        cfg.max_iters > 0
            && cfg.tol.is_finite()
            && cfg.tol > 0.
            && cfg.mixing > 0.
            && cfg.mixing <= 1.,
        "invalid CC iteration parameters"
    );
    ensure!(targets.iter().all(|e| e.is_finite() && *e < 0.), "expected bound target energies");
    let idx = |k| cs.lowest_valence_idx(k).with_context(|| format!("missing principal kappa {k}"));
    let indices = [idx(-1)?, idx(1)?, idx(-2)?];

    if methods.contains(&Lccsd) || methods.contains(&Sdpt) {
        let core = solve_lccsd_core(cs, cfg);
        for method in [Lccsd, Sdpt].into_iter().filter(|m| methods.contains(m)) {
            let result =
                check_convergence("linearized core", core.iterations, core.final_residual, cfg.tol)
                    .and_then(|()| {
                        let solve =
                            if method == Lccsd { solve_lccsd_valence } else { solve_sdpt_valence };
                        let states = indices.map(|i| solve(cs, &core, i, cfg));
                        evaluate(cs, &core, &states, targets, method, cfg.tol)
                    });
            visit(method, result);
        }
    }
    if methods.contains(&Ccsd) || methods.contains(&CcsdTriplesS1) {
        let cc = solve_ccsd_core(cs, cfg);
        let base = check_convergence(
            "nonlinear core",
            cc.core.iterations,
            cc.core.final_residual,
            cfg.tol,
        )
        .and_then(|()| {
            let states = indices.map(|i| solve_ccsd_valence(cs, &cc, i, cfg));
            for state in &states {
                check_convergence("EA-CCSD", state.iterations, state.final_residual, cfg.tol)?;
            }
            Ok(states)
        });
        for method in [Ccsd, CcsdTriplesS1].into_iter().filter(|m| methods.contains(m)) {
            let row =
                base.as_ref().map_err(|error| anyhow::anyhow!("{error}")).and_then(|states| {
                    if method == Ccsd {
                        return evaluate(cs, &cc.core, states, targets, method, cfg.tol);
                    }
                    let cache = T4CoreCache::build(cs, &cc.core);
                    let relaxed = states
                        .each_ref()
                        .map(|state| relax_triples_singles(cs, &cc, cfg, &cache, state));
                    evaluate(cs, &cc.core, &relaxed, targets, method, cfg.tol)
                });
            visit(method, row);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcb::dirac_fock::DcbConfig;

    #[test]
    fn scaling_singles_matches_explicit_wavefunctions() {
        let mut df_cfg = DcbConfig::coulomb_only(11, Some(23), 1);
        df_cfg.l_max = 1;
        df_cfg.n_spans = 20;
        let df = DiracFockAtom::solve(df_cfg);
        let cfg = LccsdConfig { l_max: 1, k_max: 2, n_virt_per_kappa: 3, ..Default::default() };
        let cs = CoulombSpace::build(&df, &cfg);
        let core = solve_lccsd_core(&cs, &cfg);
        let [mut s, mut p] = [-1, 1]
            .map(|k| solve_lccsd_valence(&cs, &core, cs.lowest_valence_idx(k).unwrap(), &cfg));
        let raw = lccsd_reduced_e1(&cs, &core, &p, &s);
        let [sw, sv] = [0.86, 1.12];
        let scaled = scale_line(&raw, &p, &s, sw, sv).unwrap();
        for (state, scale) in [(&mut p, sw), (&mut s, sv)] {
            for x in &mut state.s1 {
                state.norm_n_v -= *x * *x;
                *x *= scale;
                state.norm_n_v += *x * *x;
            }
        }
        let expected = lccsd_reduced_e1(&cs, &core, &p, &s).d_sd_au;
        assert!((scaled - expected).abs() < 1e-12, "{scaled} vs {expected}");
    }
}
