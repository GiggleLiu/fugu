use super::tuneout_support::tuneout_measurements::{measurements, Measurement};
use super::tuneout_support::{
    build_model, ground_options, model_from_df, print_row, resolved_options,
};
use fugu::constants::HA_TO_CM;
use fugu::dcb::tuneout_budget::TuneOutOptions;
use fugu::{load_atom, DcbConfig, DiracFockAtom, Rpa4cWorkspace};

fn species_budget(m: &Measurement) {
    let (df, model) = build_model(m, 38, true);
    let ws = Rpa4cWorkspace::new(&df, 1);
    let base = ground_options(m, m.f);
    let next = Some(m.next_p_cm.map(|x| x / HA_TO_CM));
    let baseline = model.tune_out_budget(&df, &ws, &base).unwrap();
    print_row(m.species, "baseline", &baseline);
    let w = fugu::constants::wavelength_nm_to_omega_au(baseline.wavelength_nm);
    let (independent_sum, _) =
        model.eval_real_frequency(&df, &ws, w, base.ground_shift_au, None).unwrap();
    assert!(independent_sum.alpha_scalar_au.abs() < 1e-5);
    let vertices = model.principal_line_vertices(&df, &ws, &base).unwrap();
    eprintln!("LINES {} coulomb {vertices:?}", m.species);
    for (pair, stored) in vertices.iter().zip([model.d1_rpa_au, model.d2_rpa_au]) {
        assert!((pair[0] - stored).abs() < 1e-9);
    }

    let variants: [(&str, fn(&mut TuneOutOptions)); 3] = [
        ("no-core", |opts| opts.omit_core = true),
        ("no-vc", |opts| opts.omit_valence_core = true),
        ("no-tail", |opts| opts.omit_tail = true),
    ];
    let mut next_opts = base.clone();
    next_opts.next_p_gaps_au = next;
    print_row(m.species, "next-P", &model.tune_out_budget(&df, &ws, &next_opts).unwrap());
    for (label, set_option) in variants {
        let mut opts = base.clone();
        set_option(&mut opts);
        let row = model.tune_out_budget(&df, &ws, &opts).unwrap();
        print_row(m.species, label, &row);
    }
    let ground = (m.nuclear_spin - 0.5) as usize;
    for f in [None, Some(ground), Some(ground + 1)] {
        if f != m.f {
            let opts = ground_options(m, f);
            print_row(
                m.species,
                &format!("ground-{f:?}"),
                &model.tune_out_budget(&df, &ws, &opts).unwrap(),
            );
        }
        if f.is_some() {
            print_row(
                m.species,
                &format!("resolved-{f:?}"),
                &model.tune_out_budget(&df, &ws, &resolved_options(m, f)).unwrap(),
            );
        }
    }
    let tc = std::time::Instant::now();
    let gs = Rpa4cWorkspace::new_with_gaunt(&df, 1);
    let elapsed = tc.elapsed();
    let gaunt = model.tune_out_budget(&df, &gs, &base).unwrap();
    print_row(m.species, "gaunt", &gaunt);
    eprintln!("GAUNT {} build={elapsed:?} root={:?}", m.species, tc.elapsed() - elapsed);
    eprintln!(
        "LINES {} gaunt {:?}",
        m.species,
        model.principal_line_vertices(&df, &gs, &base).unwrap()
    );
    // A nonzero response in both the core and external principal lines.
    assert!((gaunt.alpha_core_au - baseline.alpha_core_au).abs() > 1e-8);
    assert!((gaunt.even_au[0] - baseline.even_au[0]).abs() > 1e-9);
    let measured = model_from_df(m, &df, true, 3);
    let value = measured.tune_out_budget(&df, &ws, &resolved_options(m, m.f)).unwrap();
    print_row(m.species, "precise-resolved", &value);
    eprintln!(
        "EXP {} {} {} difference_pm={:.8}",
        m.species,
        m.wavelength_nm,
        m.sigma_nm,
        (value.wavelength_nm - m.wavelength_nm) * 1000.
    );
}

#[test]
fn test_potassium_budget() {
    species_budget(&measurements()[0]);
}

#[test]
#[ignore = "heavy full 87Rb tune-out diagnostic sweep"]
fn test_rubidium_budget() {
    species_budget(&measurements()[1]);
}

#[test]
#[ignore = "heavy full 133Cs tune-out diagnostic sweep"]
fn test_cesium_budget() {
    species_budget(&measurements()[2]);
}

#[test]
#[ignore = "heavy 3-species l_max=5 Gaunt + resolved HFS sweep"]
fn test_standard_angular_space_and_resolved_spectroscopy() {
    for (m, achieved_goal_pm) in measurements().into_iter().zip([Some(1.0), None, None]) {
        let data = load_atom(m.species).unwrap();
        let mut cfg =
            DcbConfig::standard(data.z.value as u32, Some(data.mass_amu.value.round() as u32), 1);
        cfg.r_max = 45.;
        cfg.n_spans = 38;
        let df = DiracFockAtom::solve(cfg);
        let model = model_from_df(&m, &df, true, df.cfg.l_max);
        let mut opts = resolved_options(&m, m.f);
        opts.next_p_gaps_au = Some(m.next_p_cm.map(|x| x / HA_TO_CM));
        let ws = Rpa4cWorkspace::new_with_gaunt(&df, 1);
        let row = model.tune_out_budget(&df, &ws, &opts).unwrap();
        print_row(m.species, "standard-l-resolved", &row);
        let pm = 1000. * (row.wavelength_nm - m.wavelength_nm);
        eprintln!("STANDARD {} signed residual {pm:+.9} pm", m.species);
        if let Some(goal) = achieved_goal_pm {
            assert!(pm.abs() <= goal, "{} residual {pm} pm exceeds {goal}", m.species);
        }
    }
}
