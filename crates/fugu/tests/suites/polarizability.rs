use super::rel_err;
use fugu::{clausius_mossotti, compute_ground_c6_au, load_atom, AlkaliAtom};

fn alkali(species: &str) -> AlkaliAtom {
    AlkaliAtom::new(load_atom(species).unwrap()).unwrap()
}

#[test]
fn test_clausius_mossotti_dilute_limit() {
    // Clausius-Mossotti dilute vapor dielectric constant analytical identity
    let cm = clausius_mossotti(318.0, 1.0e18);
    assert!(cm.n_minus_1 > 2.9e-10 && cm.n_minus_1 < 3.0e-10);
    assert!((cm.epsilon_r - (1.0 + 2.0 * cm.n_minus_1)).abs() < 1.0e-15);
}

#[test]
fn test_hydrogen_continuum_c6_and_dipole_uncertainty() {
    // 1. Exact continuum Casimir-Polder H(1S)+H(1S) C6 vs Yan et al. (1996): 6.499026705405839 a.u.
    let h = alkali("1H");
    let c6_h = compute_ground_c6_au(&h, &h);
    let c6_h_ref = 6.499_026_705_405_839;
    let err_h = rel_err(c6_h, c6_h_ref);
    println!("H(1S)+H(1S) C6 = {c6_h:.12} (ref {c6_h_ref:.12}, rel_err = {err_h:.3e})");
    assert!(err_h < 1.0e-11, "H(1S) continuum C6={c6_h:.12}, rel_err={err_h:.3e}");

    // 4. Honest uncertainty bound on hybrid C^1-matched 1H 1S1/2 -> 10P3/2 vs exact Gordon (0.0805377712914)
    let d_h10 = h.reduced_e1(1, 0, 0.5, 10, 1, 1.5).abs();
    let (u_rel_h10, _) = fugu::uncertainty::alkali_e1_rel_unc(&h, 1, 0, 10, 1);
    let err_h10 = rel_err(d_h10, 0.0805377712914);
    assert!(
        err_h10 < u_rel_h10,
        "1H 1S->10P3/2 rel_err={err_h10:.3e} must be bounded by reported rel_unc={u_rel_h10:.3e}"
    );
}
