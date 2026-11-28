//! Roadmap validation benchmark contract and milestone target gates.
//!
//! - Active tests run in `make check` to guarantee that `benchmarks/roadmap.json`
//!   stays complete, literature-grounded, and covers every open milestone (M1-M4)
//!   and issue (#1-#8), and to verify exact analytic building blocks that already
//!   exist in `crates/fugu`.
//! - `#[ignore]` target gates encode the concrete acceptance thresholds for each
//!   upcoming milestone. As each issue is resolved, its gate is un-ignored and
//!   promoted into `tests/benchmarks.rs` and `fugu verify --all`.

use std::collections::BTreeSet;
use std::path::PathBuf;

use fugu::numerov::radial_e2_rydberg;
use serde_json::Value;

fn load_roadmap_json() -> Value {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("../../benchmarks/roadmap.json");
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    serde_json::from_str(&raw).expect("benchmarks/roadmap.json must be valid JSON")
}

#[test]
fn roadmap_benchmark_manifest_is_complete_and_grounded() {
    let doc = load_roadmap_json();
    let guards = &doc["program_goal"]["global_guards"];
    assert!(guards["exact_operator_rel_err_max"].as_f64().unwrap() <= 1.0e-10);
    assert!(guards["gauge_and_trk_residual_max"].as_f64().unwrap() <= 1.0e-11);
    assert!(guards["exp_interaction_chi2_red_max"].as_f64().unwrap() <= 1.5);
    assert_eq!(guards["autoresearch_wall_clock_budget_s"].as_u64().unwrap(), 300);
    assert!(guards["forbidden_runtime_dependencies"].as_array().unwrap().len() >= 5);

    let milestones = doc["milestones"].as_array().expect("milestones array");
    assert_eq!(milestones.len(), 4);
    let m_ids: Vec<&str> = milestones.iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(m_ids, vec!["M1", "M2", "M3", "M4"]);

    let benchmarks = doc["benchmarks"].as_array().expect("benchmarks array");
    assert!(benchmarks.len() >= 24, "expected >= 24 roadmap benchmarks, got {}", benchmarks.len());

    let mut covered_milestones = BTreeSet::new();
    let mut covered_issues = BTreeSet::new();
    let mut seen_ids = BTreeSet::new();

    for b in benchmarks {
        let id = b["id"].as_str().expect("benchmark id");
        assert!(seen_ids.insert(id.to_string()), "duplicate benchmark id: {id}");

        let ms = b["milestone"].as_str().expect("milestone");
        let issue = b["issue"].as_u64().expect("issue");
        let provenance = b["provenance"].as_str().expect("provenance");
        let gate = b["acceptance_gate"].as_str().expect("acceptance_gate");
        let neg = b["negative_control"].as_str().expect("negative_control");
        let unc = b["reference_uncertainty"].as_f64().expect("reference_uncertainty");

        assert!(!provenance.trim().is_empty(), "{id}: missing provenance");
        assert!(!gate.trim().is_empty(), "{id}: missing acceptance_gate");
        assert!(!neg.trim().is_empty(), "{id}: missing negative_control");
        assert!(unc > 0.0 && unc.is_finite(), "{id}: reference_uncertainty must be positive");

        covered_milestones.insert(ms.to_string());
        covered_issues.insert(issue);
    }

    assert_eq!(
        covered_milestones,
        ["M1", "M2", "M3", "M4"].into_iter().map(String::from).collect::<BTreeSet<_>>()
    );
    assert_eq!(covered_issues, (1..=8).collect::<BTreeSet<_>>());
}

#[test]
fn m1_exact_hydrogenic_rydberg_e2_primitive_matches_analytic_formula() {
    // Exact hydrogenic same-n quadrupole integral:
    //   <n, l=0 | r^2 | n, l=2> = (5/2) * n^2 * sqrt((n^2 - 1) * (n^2 - 4))
    // Validates the existing Rydberg Numerov `radial_e2_rydberg` primitive ahead of M1 #3.
    for n in [20usize, 50usize] {
        let nf = n as f64;
        let exact = 2.5 * nf * nf * ((nf * nf - 1.0) * (nf * nf - 4.0)).sqrt();
        let num = radial_e2_rydberg(nf, 0, nf, 2, 0.0).abs();
        let rel_err = (num - exact).abs() / exact;
        assert!(
            rel_err < 1.0e-4,
            "hydrogenic <{n}s|r^2|{n}d> Numerov={num:.6} vs exact={exact:.6} (rel_err={rel_err:.2e})"
        );
    }
}

#[test]
#[ignore = "Milestone M1 #2: external (E, B) fields, heteronuclear pairs, and C5/C8 multipoles in fugu pair"]
fn target_m1_issue_2_external_field_and_heteronuclear_pair_gate() {
    // Acceptance targets (benchmarks/roadmap.json):
    // - 87Rb 59D3/2 Forster resonance electric field E_res = 32 +/- 4 mV/cm (Ravets 2014)
    // - 87Rb 70S1/2 B = 10 G pair asymptotic shift = 2x single-atom Zeeman to < 0.05%
    // - 87Rb + 133Cs interspecies C6 within 5% of Beterov & Saffman (2015) / PairInteraction v2
    unimplemented!("Un-ignore when implementing M1 #2")
}

#[test]
#[ignore = "Milestone M1 #3: fugu forster scanner, microwave drive calculator, and E2 transitions"]
fn target_m1_issue_3_forster_microwave_and_e2_gate() {
    // Acceptance targets (benchmarks/roadmap.json):
    // - fugu forster 87Rb 59D3/2 ranks 61P1/2 + 57F5/2 #1 (Delta ~ +8.5 MHz, C3 ~ 2.54 GHz um^3)
    // - Hydrogenic E2 matrix elements exact to < 1e-6; 87Rb 5S1/2 -> 4D5/2 within 3% of Safronova 2004
    unimplemented!("Un-ignore when implementing M1 #3")
}

#[test]
#[ignore = "Milestone M1 #4: finite-waist Gaussian and bottle-beam ponderomotive tweezer shifts"]
fn target_m1_issue_4_finite_waist_ponderomotive_gate() {
    // Acceptance targets (benchmarks/roadmap.json):
    // - w0 -> infinity converges to Patenotte point-dipole polarizability within 0.01%
    // - 87Rb 70S1/2 at 1064 nm, w0 = 0.8 um matches 2D spatial quadrature to < 1e-4
    unimplemented!("Un-ignore when implementing M1 #4")
}

#[test]
#[ignore = "Milestone M2 #5 and #6: divalent parity and nuclear-spin FJ hyperfine frame transformations"]
fn target_m2_divalent_parity_and_fj_hyperfine_gate() {
    // Acceptance targets (benchmarks/roadmap.json):
    // - 88Sr 61 3S1 lifetime and channel-weighted 1S0/D2 pair curves within 5% of PairInteraction v2
    // - 171Yb |nu=54.28, L=0, F=1/2>^2 C6 = 34.0 +/- 3.0 GHz um^6 (Peper 2025 Fig. 6, chi2_red <= 1.5)
    // - 171Yb |nu=54.56, L=0, F=3/2>^2 zero-field Forster defect = 3.0 +/- 2.0 MHz (Peper 2025 Fig. 7)
    // - 87Sr 5sns hyperfine-mixed energies median error <= 5 MHz (Ding 2018)
    unimplemented!("Un-ignore when implementing M2 #5 and #6")
}

#[test]
#[ignore = "Milestone M3 #1: expanded isotope catalog, Z_net=2 trapped ions, and --ab-initio-z"]
fn target_m3_issue_1_expanded_catalog_and_trapped_ions_gate() {
    // Acceptance targets (benchmarks/roadmap.json):
    // - 1H static polarizability = 4.500000 a0^3 to < 1e-8
    // - 40Ca+ D1/D2 within 0.02 nm and alpha_0 within 2% of 76.1 +/- 0.5 a0^3 (Safronova 2011)
    // - 88Sr+ D1/D2 within 0.02 nm and alpha_0 within 2% of 91.3 +/- 0.9 a0^3 (Safronova 2010)
    unimplemented!("Un-ignore when implementing M3 #1")
}

#[test]
#[ignore = "Milestone M4 #7 and #8: Lab-to-Foundry promoted pole-safe MQDT fitter and two-electron CI+RPA"]
fn target_m4_two_electron_research_frontier_gate() {
    // Acceptance targets (benchmarks/roadmap.json):
    // - 0 stray poles, 0 branch swaps on sparse structural splits of 88Sr and 174Yb
    // - Zero-shot two-electron CI+RPA clock magic wavelengths within 0.5% for 24Mg, 40Ca, 88Sr, 174Yb
    unimplemented!("Un-ignore after Promotion Gate from rydberg-autoresearch")
}
