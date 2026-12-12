use super::*;
use crate::dcb::dirac_fock::DcbConfig;
use crate::dcb::sigma_inf::SigmaInfConfig;

#[test]
fn test_excited_state_residue_matches_derivative_of_dyson_eigenvalue() {
    let mut cfg = DcbConfig::coulomb_only(3, Some(7), 1);
    cfg.n_spans = 24;
    cfg.l_max = 1;
    let df = DiracFockAtom::solve(cfg);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 1,
            n_virt_per_kappa: 10,
            n_brueckner_orbs: 8,
            n_omega: 10,
            extrapolate_l_max: false,
            ..Default::default()
        },
    );
    let ord = 1;
    let state = eng.solve_brueckner_state(&df, -1, ord).unwrap();
    let ids = &eng.cs.virt_by_kap[&-1][..state.orb_coeffs.len()];
    let fk = eng.compute_state_screening_factors(ids[ord], state.e_dhf_au);
    let eigenvalue = |energy| {
        let mut h = eng.sigma_total_matrix_with_fk(ids, energy, &fk);
        for (i, id) in ids.iter().enumerate() {
            h[(i, i)] += eng.cs.orbs[*id].energy_au;
        }
        crate::linalg::symmetric_eigenvalues(&h)[ord]
    };
    // An independent Hellmann–Feynman check, with full rediagonalization
    // at both displaced energies and a different finite-difference step.
    let h = 1e-4;
    let e = state.e_brueckner_au;
    let slope = (eigenvalue(e + h) - eigenvalue(e - h)) / (2.0 * h);
    let z = quasiparticle_residue(&eng, &state, ord);
    assert!(slope.abs() > 1e-5 && (1.0 - 1.0 / z - slope).abs() < 1e-7, "Z={z}, slope={slope}");
}
