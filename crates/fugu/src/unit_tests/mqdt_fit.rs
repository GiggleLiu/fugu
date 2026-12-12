use super::*;
#[test]
fn test_mqdt_fit_recovers_synthetic_perturbed_model_and_refuses_rank_deficient() {
    // Exact synthetic 2-open, 1-pole coupled model (mu_ref = 0.0 matches asymptotic_mu_ref)
    let true_model = PoleSafeMqdtModel {
        kind: MqdtFitKind::CoupledD2,
        n_open: 2,
        ip_cm: 45932.2,
        r_mu_cm: 109736.63,
        mu_ref: 0.0,
        e_scale: 0.02,
        pole_thresholds_cm: vec![60488.09],
        pole_energies_cm: vec![45120.0],
        k_oo_0: [[0.32, 0.12], [0.12, -0.25]],
        k_oo_1: [[0.18, 0.0], [0.0, -0.12]],
        g_poles: vec![[0.24, -0.16]],
        n_params: 8,
    };
    let roots = true_model.solve_bound_levels(8.4, 24.5);
    assert!(roots.len() >= 24);
    // Use the exact asymptotic eigenbasis of true_model.k_oo_0 for physical (s=0, s=1) labeling
    let (_, _, _, vecs_asym) = eval_2x2_eig(true_model.k_oo_0, [[0.0; 2]; 2]);
    let e_s0 =
        if vecs_asym[0][0].abs() >= vecs_asym[1][0].abs() { vecs_asym[0] } else { vecs_asym[1] };
    let mut train = Vec::new();
    let mut query = Vec::new();
    let mut truth = BTreeMap::new();
    // For each integer n, pick the two open-dominated (largest |Z_o|^2) roots in [n - 3.55, n - 2.45]
    for n_cur in 12usize..=24 {
        let lo = (n_cur as f64) - 3.55;
        let hi = (n_cur as f64) - 2.45;
        let mut in_win: Vec<_> = roots.iter().filter(|r| r.nu >= lo && r.nu <= hi).collect();
        assert!(in_win.len() >= 2, "expected >= 2 roots for n={n_cur}");
        in_win.sort_by(|a, b| b.zo2.total_cmp(&a.zo2));
        let (r0, r1) = (in_win[0], in_win[1]);
        let p0 = (r0.vec[0] * e_s0[0] + r0.vec[1] * e_s0[1]).powi(2);
        let p1 = (r1.vec[0] * e_s0[0] + r1.vec[1] * e_s0[1]).powi(2);
        let (e0, e1) =
            if p0 >= p1 { (r0.energy_cm, r1.energy_cm) } else { (r1.energy_cm, r0.energy_cm) };
        if n_cur % 2 == 0 {
            train.push(MqdtLevelPoint {
                id: format!("n{n_cur}_s0"),
                n: n_cur,
                s: 0,
                energy_cm: e0,
                uncertainty_cm: 0.002,
            });
            train.push(MqdtLevelPoint {
                id: format!("n{n_cur}_s1"),
                n: n_cur,
                s: 1,
                energy_cm: e1,
                uncertainty_cm: 0.002,
            });
        } else {
            let id0 = format!("n{n_cur}_s0");
            let id1 = format!("n{n_cur}_s1");
            truth.insert(id0.clone(), e0);
            truth.insert(id1.clone(), e1);
            query.push(MqdtQueryPoint { id: id0, n: n_cur, s: 0 });
            query.push(MqdtQueryPoint { id: id1, n: n_cur, s: 1 });
        }
    }
    let inp = MqdtFitInput {
        species: "Synthetic".to_string(),
        series: "1D2,3D2".to_string(),
        kind: MqdtFitKind::CoupledD2,
        ip_cm: true_model.ip_cm,
        r_mu_cm: true_model.r_mu_cm,
        closed_thresholds_cm: vec![60488.09],
        known_perturber_windows_cm: vec![[44500.0, 45600.0]],
        nu_window: [8.5, 24.5],
        train_levels: train.clone(),
        query_levels: query,
    };
    let res = fit_mqdt_pole_safe(&inp);
    assert_eq!(res.status, "ok");
    assert_eq!(res.stray_poles_detected, 0);
    assert_eq!(res.branch_swaps_detected, 0);
    for (qid, e_true) in &truth {
        let e_pred = res.query_energies_cm[qid];
        assert!(
            (e_pred - e_true).abs() < 0.01,
            "synthetic query {qid}: pred={e_pred:.4} vs true={e_true:.4}"
        );
    }

    // Negative control: rank-deficient 2-level subset must be refused with finite SVD diagnostics
    let mut bad = inp;
    bad.train_levels = train.into_iter().take(4).collect();
    let bad_res = fit_mqdt_pole_safe(&bad);
    assert_eq!(bad_res.status, "refused_ill_conditioned");
    assert!(bad_res.condition_number.is_finite());
    assert!(bad_res.effective_rank.is_finite());
}
