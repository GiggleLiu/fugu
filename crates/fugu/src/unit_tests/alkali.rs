use super::*;
use crate::atoms::load_atom;

#[test]
fn test_ground_polarizability_static_limit_and_vector_response() {
    // Na is the lightest neutral alkali with occupied p orbitals for the
    // valence-core Pauli-blocking term.
    let data = load_atom("23Na").unwrap();
    let edges = FeDvr::graded_edges(35.0, 8, 4, 0.005, 5.0, 1.4);
    let grid = FeDvr::new(edges, 7, true);
    let g_k = grid.build_poisson_kernels(6);
    let core = load_or_solve_core_znet(11, 1, &grid, &g_k, None).unwrap();
    let mut na = AlkaliAtom {
        data,
        grid,
        g_k,
        core,
        rho_by_lj: BTreeMap::new(),
        low_spec: BTreeMap::new(),
        h_by_lj: BTreeMap::new(),
        h_df_by_lj: BTreeMap::new(),
        rho_dfcp_by_lj: BTreeMap::new(),
        calibrate_brueckner: true,
        cache_dir: None,
    };
    na.calibrate_low_channels();
    let (_, blocking) = na.delta_alpha_vc_au(0.0);
    assert!(blocking < -1e-6, "expected a nonzero Pauli-blocking term, got {blocking}");

    let (a_real0, a_vector0, _) = na.ground_dynamic_pol_full_au(0.0, 0.0);
    let (a_imag0, _) = na.ground_imag_pol_au(0.0);
    assert!(
        (a_real0 - a_imag0).abs() < 1.0e-3,
        "real vs imag static polarizability mismatch: {a_real0:.6} vs {a_imag0:.6}"
    );
    assert_eq!(a_vector0, 0.0);
    let (_, a_vector, _) = na.ground_dynamic_pol_full_au(0.04, 0.0);
    assert!(a_vector.is_finite() && a_vector < 0.0, "vector response below D1 is {a_vector}");
}

#[test]
fn test_catalog_ritz_evaluates_each_series_convention() {
    let mut file: serde_json::Value =
        serde_json::from_str(include_str!("../../../../atoms/1H.json")).unwrap();
    let qd = &mut file["quantum_defects"];
    qd["convention"] = serde_json::json!("fixed_n_minus_delta0");
    qd["series_meta"]["P1/2"]["convention"] = qd["convention"].clone();
    qd["series"]["P1/2"] = serde_json::json!([1.5, 0.25, -0.75, 12.5]);
    let data: AtomData = serde_json::from_value(file.clone()).unwrap();
    let mut atom = AlkaliAtom::new_with_cache(data, None).unwrap();
    let n = 12;
    let x: f64 = 10.5;
    let rmu = atom.data.r_mu_cm.value;
    let nu = n as f64 - (1.5 + 0.25 / x.powi(2) - 0.75 / x.powi(4) + 12.5 / x.powi(6));
    let expected = -rmu / (nu * nu) / HA_TO_CM;
    let energy = atom.level(n, 1, 0.5).energy_au;
    assert_eq!(energy.to_bits(), expected.to_bits(), "{energy:.17} != {expected:.17}");

    file["quantum_defects"]["series"]["P1/2"] = serde_json::json!([1.5, 0.25, -0.75]);
    atom.data = serde_json::from_value(file.clone()).unwrap();
    let legacy = |nu: f64| 1.5 + 0.25 / (nu * nu) + -0.75 / nu.powi(4);
    let fixed = n as f64 - legacy(x);
    assert_eq!(
        atom.level(n, 1, 0.5).energy_au.to_bits(),
        (-rmu / (fixed * fixed) / HA_TO_CM).to_bits(),
    );

    // A series can use a different form from the table default.
    file["quantum_defects"]["series_meta"]["P1/2"]["convention"] =
        serde_json::json!("iterative_n_star");
    atom.data = serde_json::from_value(file).unwrap();
    let mut iterative = x;
    for _ in 0..16 {
        let next = n as f64 - legacy(iterative);
        let converged = (next - iterative).abs() < 1.0e-13;
        iterative = next;
        if converged {
            break;
        }
    }
    assert_eq!(
        atom.level(n, 1, 0.5).energy_au.to_bits(),
        (-rmu / (iterative * iterative) / HA_TO_CM).to_bits(),
    );
}

#[test]
fn test_polarizability_sum_includes_lower_allowed_valence_levels() {
    use std::collections::BTreeSet;

    for data in crate::atoms::list_atoms().unwrap().into_iter().filter(AtomData::is_one_valence) {
        for n in 1..=data.n_base(0) + 3 {
            for l in (0..n).filter(|&l| n >= data.n_base(l)) {
                for j2 in [(2 * l).saturating_sub(1), 2 * l + 1].into_iter().filter(|&j| j > 0) {
                    let included: BTreeSet<_> =
                        polarizability_channels(&data, n, l, j2 as f64 / 2.0)
                            .flat_map(|(lp, jp, levels)| {
                                levels.map(move |np| (np, lp, (2.0 * jp) as usize))
                            })
                            .collect();

                    // Check every allowed bound level up to the upper cutoff, including
                    // same-n and higher-n levels that can lie lower in energy.
                    for lp in (0..=n).filter(|&lp| l.abs_diff(lp) == 1) {
                        for jp2 in [(2 * lp).saturating_sub(1), 2 * lp + 1]
                            .into_iter()
                            .filter(|&jp| jp > 0 && j2.abs_diff(jp) <= 2)
                        {
                            for np in data.n_base(lp)..=n + 14 {
                                assert!(
                                    included.contains(&(np, lp, jp2)),
                                    "{} {n}{}{j2}/2 omitted {np}{}{jp2}/2",
                                    data.species,
                                    l_letter(l),
                                    l_letter(lp),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_tensor_polarizability_weight_matches_stretched_state_response() {
    for j in [1.5, 2.5] {
        let scalar = 1.0 / (3.0 * (2.0 * j + 1.0));
        // q=0 squared angular matrix elements for M=J and J'=J-1, J, J+1.
        let lines = [
            (j - 1.0, 0.0),
            (j, j / ((j + 1.0) * (2.0 * j + 1.0))),
            (j + 1.0, 1.0 / ((j + 1.0) * (2.0 * j + 3.0))),
        ];
        for (jp, stretched) in lines {
            // For a unit gap and reduced dipole, alpha_2 = alpha(J, J) - alpha_0.
            let expected = 2.0 * (stretched - scalar);
            let weight = tensor_polarizability_weight(j, jp);
            assert!(
                (weight - expected).abs() < 1.0e-14,
                "J={j}, J'={jp}: tensor weight {weight:.16e}, expected {expected:.16e}"
            );
        }
    }
}

#[test]
fn test_hybrid_fedvr_matched_hydrogen_e1_matches_exact_gordon_formula() {
    let h = AlkaliAtom::new_with_cache(load_atom("1H").unwrap(), None).unwrap();
    // Exact analytical Gordon radial dipole <1s | r | n p> = sqrt(2^8 n^7 (n-1)^(2n-5) / (n+1)^(2n+5))
    for n in [6usize, 10, 20, 40] {
        let nf = n as f64;
        let exact_rad = (256.0 * nf.powi(7) * (nf - 1.0).powi(2 * (n as i32) - 5)
            / (nf + 1.0).powi(2 * (n as i32) + 5))
        .sqrt();
        let c1 = ck_j(0, 0.5, 1, 1.5, 1).abs();
        let exact_red = c1 * exact_rad;
        let got_red = h.reduced_e1(1, 0, 0.5, n, 1, 1.5).abs();
        let rel = (got_red - exact_red).abs() / exact_red;
        assert!(
            rel < 1.0e-5,
            "1H 1S1/2 -> {n}P3/2 hybrid FE-DVR matched |<||d||>|={got_red:.10} vs exact {exact_red:.10} (rel={rel:.2e})"
        );
    }
    // Also check high-n Rydberg-Rydberg shared-grid Simpson dipole: exact <50S | r | 50P> = 1.5 * 50 * sqrt(50^2 - 1)
    let exact_50_rad = 1.5 * 50.0 * (50.0_f64 * 50.0 - 1.0).sqrt();
    let c1 = ck_j(0, 0.5, 1, 1.5, 1).abs();
    let got_50 = h.reduced_e1(50, 0, 0.5, 50, 1, 1.5).abs();
    let rel_50 = (got_50 - c1 * exact_50_rad).abs() / (c1 * exact_50_rad);
    assert!(
        rel_50 < 1.0e-6,
        "1H 50S -> 50P shared-grid Simpson |<||d||>|={got_50:.8} vs exact {:.8} (rel={rel_50:.2e})",
        c1 * exact_50_rad
    );
}

#[test]
fn test_sturmian_r4_matches_the_closed_form() {
    // 1. Verify exact tridiagonal J^-3 <r^-4> against closed-form hydrogenic formula
    let (n, l) = (15usize, 4usize);
    let nf = n as f64;
    let lf = l as f64;
    let r4_exact = (3.0 * nf * nf - lf * (lf + 1.0))
        / (2.0 * nf.powi(5) * lf * (lf + 0.5) * (lf + 1.0) * (lf + 1.5) * (lf - 0.5));
    let k0 = n - l - 1;
    let a = (2 * l + 1) as f64;
    let m = 300usize;
    let diag: Vec<f64> = (0..m).map(|k| 2.0 * (k as f64) + a + 1.0).collect();
    let off: Vec<f64> = (1..m).map(|k| -((k as f64) * ((k as f64) + a)).sqrt()).collect();
    let mut e_k0 = vec![0.0; m];
    e_k0[k0] = 1.0;
    let y3 = solve_sym_tridiag(
        &diag,
        &off,
        &solve_sym_tridiag(&diag, &off, &solve_sym_tridiag(&diag, &off, &e_k0)),
    );
    let lam = 1.0 / nf;
    let r4_sturm = (lam / nf) * (2.0 * lam).powi(3) * y3[k0];
    assert!(
        (r4_sturm - r4_exact).abs() / r4_exact < 1.0e-7,
        "Sturmian <r^-4>={r4_sturm:.12e} vs exact {r4_exact:.12e}"
    );
}
