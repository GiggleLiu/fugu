use fugu::constants::{E_CHARGE_SI, HA_TO_J};
use fugu::dcb::bspline::{exact_dirac_hydrogen_energy_au, solve_one_electron_dirac, BSplineGrid};
use fugu::NuclearModel;

const HA_TO_EV: f64 = HA_TO_J / E_CHARGE_SI;

#[test]
fn test_kozhedub_spherical_fermi_u238_finite_size_shifts_match_published_values() {
    // Kozhedub et al. (2008) Table I spherical 238U91+:
    // r_rms = 5.8569 fm, a = 0.50 fm => E_Fermi - E_point = +198.68, +37.740, +4.413 eV
    let nuc = NuclearModel::fermi_with_diffuseness(92, 5.8569, 0.50);
    let grid = BSplineGrid::new_sinh(0.8, 56, 8, 12, 0.25 * nuc.radius_scale_bohr());

    let (_, s_states) = solve_one_electron_dirac(92, nuc, -1, &grid);
    let (_, p1_states) = solve_one_electron_dirac(92, nuc, 1, &grid);

    let d1s_ev = (s_states[0].energy_au - exact_dirac_hydrogen_energy_au(92.0, 1, -1)) * HA_TO_EV;
    let d2s_ev = (s_states[1].energy_au - exact_dirac_hydrogen_energy_au(92.0, 2, -1)) * HA_TO_EV;
    let d2p1_ev = (p1_states[0].energy_au - exact_dirac_hydrogen_energy_au(92.0, 2, 1)) * HA_TO_EV;

    assert!(
        (d1s_ev - 198.68).abs() < 0.08,
        "U91+ 1s Fermi shift = {d1s_ev:.4} eV (Kozhedub: +198.68 eV)"
    );
    assert!(
        (d2s_ev - 37.740).abs() < 0.02,
        "U91+ 2s Fermi shift = {d2s_ev:.4} eV (Kozhedub: +37.740 eV)"
    );
    assert!(
        (d2p1_ev - 4.413).abs() < 0.01,
        "U91+ 2p1/2 Fermi shift = {d2p1_ev:.4} eV (Kozhedub: +4.413 eV)"
    );
}
