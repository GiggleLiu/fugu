//! Isotope-resolved validation of the static M1 hyperfine operator. Reference
//! A values are signed magnetic-dipole constants in MHz, not F-level intervals.

use super::{a_mhz, compute_hfs_a_4c, reduced_m1, Rpa4cM1Solution, UniformBall};
use crate::constants::HA_TO_CM;
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};

#[test]
fn lithium_2s_core_response_and_signed_isotope_scaling() {
    // Cheap end-to-end check with the 1s^2 core. Removing the M1 exchange
    // response, the second external Brueckner leg, or the nuclear sign must
    // change these results. Both isotope inputs use the same electronic atom.
    let mut cfg = DcbConfig::coulomb_only(3, Some(7), 1);
    cfg.r_max = 35.0;
    cfg.n_spans = 28;
    cfg.order_k = 7;
    cfg.n_gauss = 9;
    cfg.l_max = 2;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 2,
            n_virt_per_kappa: 14,
            n_omega: 12,
            n_brueckner_orbs: 12,
            extrapolate_l_max: false,
            ..SigmaInfConfig::default()
        },
    );
    let run = |spin, moment| {
        compute_hfs_a_4c(
            &df,
            &eng,
            -1,
            0,
            spin,
            moment,
            UniformBall::from_nuclear_model(&df.cfg.nuclear),
        )
        .unwrap()
    };
    let li = run(1.5, 3.256427);
    let reversed = run(1.5, -3.256427);
    assert!(li.rpa_converged, "Li 2s RPA residual {}", li.rpa_residual);
    // Published Dirac-Fock A for 7Li 2s, Phys. Rev. A 77, 022510 (2008).
    // The 2% window allows for the small radial basis used by this test.
    assert!((li.a_df_mhz / 284.35 - 1.0).abs() < 0.02, "Li 2s DF {} MHz", li.a_df_mhz);
    assert!(li.a_rpa_mhz > li.a_df_mhz);
    assert!(li.bohr_weisskopf_rel_shift < 0.0);
    assert!(li.z_v.is_finite() && li.z_v > 0.0);
    for (positive, negative) in [
        (li.a_df_mhz, reversed.a_df_mhz),
        (li.a_rpa_mhz, reversed.a_rpa_mhz),
        (li.a_brueckner_bare_mhz, reversed.a_brueckner_bare_mhz),
        (li.a_brueckner_rpa_mhz, reversed.a_brueckner_rpa_mhz),
        (li.a_brueckner_rpa_znorm_mhz, reversed.a_brueckner_rpa_znorm_mhz),
    ] {
        assert!((positive + negative).abs() < 1e-8);
    }
    // 40Ca+ and 88Sr+ have I = mu = 0. Their M1 hyperfine splitting vanishes.
    let spinless = run(0.0, 0.0);
    assert_eq!(spinless.a_df_mhz, 0.0);
    assert_eq!(spinless.a_brueckner_rpa_znorm_mhz, 0.0);
    assert_eq!(spinless.bohr_weisskopf_rel_shift, 0.0);
}

struct Isotope {
    species: &'static str,
    z: u32,
    mass: u32,
    net_core_charge: u32,
    spin: f64,
    moment_nm: f64,
    // State label, Dirac kappa, measured A (MHz). All are lowest valence of that kappa.
    levels: &'static [(&'static str, i32, f64)],
}

const ISOTOPES: &[Isotope] = &[
    Isotope {
        species: "7Li",
        z: 3,
        mass: 7,
        net_core_charge: 1,
        spin: 1.5,
        moment_nm: 3.256427,
        levels: &[("2S1/2", -1, 401.752)],
    },
    Isotope {
        species: "23Na",
        z: 11,
        mass: 23,
        net_core_charge: 1,
        spin: 1.5,
        moment_nm: 2.217522,
        levels: &[("3S1/2", -1, 885.813)],
    },
    Isotope {
        species: "87Rb",
        z: 37,
        mass: 87,
        net_core_charge: 1,
        spin: 1.5,
        moment_nm: 2.751818,
        levels: &[("5S1/2", -1, 3417.341), ("5P1/2", 1, 407.25), ("5P3/2", -2, 84.7185)],
    },
    Isotope {
        species: "133Cs",
        z: 55,
        mass: 133,
        net_core_charge: 1,
        spin: 3.5,
        moment_nm: 2.582025,
        levels: &[("6S1/2", -1, 2298.1579), ("6P1/2", 1, 291.920), ("6P3/2", -2, 50.288)],
    },
    Isotope {
        species: "43Ca+",
        z: 20,
        mass: 43,
        net_core_charge: 2,
        spin: 3.5,
        moment_nm: -1.3173,
        levels: &[("4S1/2", -1, -806.402)],
    },
    Isotope {
        species: "87Sr+",
        z: 38,
        mass: 87,
        net_core_charge: 2,
        spin: 4.5,
        moment_nm: -1.093603,
        levels: &[("5S1/2", -1, -1000.474)],
    },
    Isotope {
        species: "171Yb+",
        z: 70,
        mass: 171,
        net_core_charge: 2,
        spin: 0.5,
        moment_nm: 0.49367,
        levels: &[("6S1/2", -1, 12642.812)],
    },
];

#[test]
fn isotope_df_constants_have_the_observed_sign_and_scale() {
    // Correlation supplies a substantial fraction of A for these levels;
    // the signed DF/experiment ratio is only a coarse unit and state check.
    for atom in ISOTOPES {
        let mut cfg = DcbConfig::coulomb_only(atom.z, Some(atom.mass), atom.net_core_charge);
        cfg.r_max = 35.0;
        cfg.n_spans = 28;
        cfg.order_k = 7;
        cfg.n_gauss = 9;
        cfg.l_max = 1; // The solver also builds all occupied core channels.
        let df = DiracFockAtom::solve(cfg);
        assert!(df.scf_converged, "{} SCF residual {}", atom.species, df.scf_final_dv);
        let ball = UniformBall::from_nuclear_model(&df.cfg.nuclear);
        for &(label, kappa, experiment) in atom.levels {
            let v = &df.spectrum[&kappa][df.n_core_by_kappa[&kappa]];
            let predicted = a_mhz(reduced_m1(&df, v, v, ball), v.j, atom.spin, atom.moment_nm);
            let ratio = predicted / experiment;
            assert!(
                (0.35..0.95).contains(&ratio),
                "{} {label}: DF {predicted} MHz, measured {experiment} MHz",
                atom.species
            );
        }
    }
}

#[test]
#[ignore = "multi-atom 4c benchmark; run with --release -- --ignored --nocapture"]
fn isotope_hyperfine_benchmark() {
    let mut failed_levels = Vec::new();
    for atom in ISOTOPES {
        let mut cfg = DcbConfig::standard(atom.z, Some(atom.mass), atom.net_core_charge);
        cfg.r_max = 45.0;
        cfg.n_spans = 36;
        cfg.order_k = 8;
        cfg.n_gauss = 10;
        cfg.l_max = 4;
        let df = DiracFockAtom::solve(cfg);
        assert!(df.scf_converged, "{} SCF residual {:.2e}", atom.species, df.scf_final_dv);
        let eng = SigmaInfEngine::build(
            &df,
            SigmaInfConfig {
                l_max: 4,
                n_virt_per_kappa: 24,
                n_brueckner_orbs: 18,
                n_omega: 16,
                core_min_energy_au: Some(-60.0),
                extrapolate_l_max: false,
                ..SigmaInfConfig::default()
            },
        );
        let ball = UniformBall::from_nuclear_model(&df.cfg.nuclear);
        let mut zero_fit_rpa = Vec::with_capacity(atom.levels.len());
        for &(label, kappa, experiment) in atom.levels {
            let a = compute_hfs_a_4c(&df, &eng, kappa, 0, atom.spin, atom.moment_nm, ball).unwrap();
            eprintln!(
                "zero-fit {} {} exp={experiment:.4} DF={:.5} RPA={:.5} BrBare={:.5} BrRPA={:.5} BrRPAZ={:.5} Z={:.8} BW={:+.6}% err={:+.3}% RPA_converged={} iter={} residual={:.2e}",
                atom.species, label, a.a_df_mhz, a.a_rpa_mhz, a.a_brueckner_bare_mhz,
                a.a_brueckner_rpa_mhz, a.a_brueckner_rpa_znorm_mhz, a.z_v,
                100.0 * a.bohr_weisskopf_rel_shift, 100.0 * (a.a_brueckner_rpa_znorm_mhz / experiment - 1.0),
                a.rpa_converged, a.rpa_iterations, a.rpa_residual,
            );
            let signed_ratio = a.a_brueckner_rpa_znorm_mhz / experiment;
            if !a.rpa_converged || !signed_ratio.is_finite() || signed_ratio <= 0.0 {
                failed_levels.push((atom.species, label));
            }
            zero_fit_rpa.push(a.a_brueckner_rpa_mhz);
        }
        if crate::atoms::HAS_EMBEDDED_DATA && matches!(atom.species, "87Rb" | "133Cs") {
            // Compare both prescriptions at identical Brueckner+RPA level,
            // before operator normalization. Only this diagnostic reads the
            // measured removal energies and their citations from atoms/*.json.
            let measured = crate::atoms::load_atom(atom.species).unwrap().quantum_defects.unwrap();
            let rpa = Rpa4cM1Solution::solve(&df, ball);
            for (&(label, kappa, experiment), raw) in atom.levels.iter().zip(zero_fit_rpa) {
                let (energy_cm, citation) = &measured.low_n_anchors[label];
                let (matched, lambda) = eng
                    .solve_brueckner_state_to_target(&df, kappa, 0, -energy_cm / HA_TO_CM)
                    .unwrap();
                let reduced = rpa.reduced_matrix_element(&df, &matched, &matched);
                let value = a_mhz(reduced, matched.j, atom.spin, atom.moment_nm);
                eprintln!(
                    "energy-target {} {} target={energy_cm:.6}cm^-1 lambda={lambda:.6} zero_BrRPA={raw:.5} matched_BrRPA={value:.5} matched_err={:+.3}% [{}]",
                    atom.species, label, 100.0 * (value / experiment - 1.0), citation,
                );
            }
        }
    }
    assert!(failed_levels.is_empty(), "failed convergence or sign: {failed_levels:?}");
}
