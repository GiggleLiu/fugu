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

pub(in crate::dcb) struct Isotope {
    pub(in crate::dcb) species: &'static str,
    pub(in crate::dcb) z: u32,
    pub(in crate::dcb) mass: u32,
    pub(in crate::dcb) net_core_charge: u32,
    pub(in crate::dcb) spin: f64,
    pub(in crate::dcb) moment_nm: f64,
    // State label, Dirac kappa, measured A (MHz). All are lowest valence of that kappa.
    pub(in crate::dcb) levels: &'static [(&'static str, i32, f64)],
}

// Alkali A values: Allegrini, Arimondo & Orozco, J. Phys. Chem. Ref. Data
// 51, 043102 (2022), doi:10.1063/5.0098061, and Steck's Rb/Cs D-line tables.
// For J=1/2 the interval has magnitude (I+1/2)|A|. The sign follows the
// ordering of F levels. Ca: Arbes et al., Z. Phys. D 31, 27 (1994);
// Sr: Sunaoshi et al., Hyperfine Interact. 78, 241 (1993), 5002.368 MHz;
// Yb: ground-state microwave standard, arXiv:2309.05323, 12642.8121 MHz.
pub(in crate::dcb) const ISOTOPES: &[Isotope] = &[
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

#[test]
fn lithium_composite_hyperfine_uses_the_fno_tail_once() {
    use super::compute_hfs_a_4c_ccsd;
    use crate::dcb::all_order::LccsdConfig;

    let mut cfg = DcbConfig::standard(3, Some(7), 1);
    cfg.r_max = 35.0;
    cfg.n_spans = 30;
    cfg.order_k = 8;
    cfg.n_gauss = 9;
    cfg.l_max = 3;
    let df = DiracFockAtom::solve(cfg);
    let full = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 3,
            n_virt_per_kappa: 19,
            n_brueckner_orbs: 16,
            n_omega: 12,
            extrapolate_l_max: false,
            ..Default::default()
        },
    );
    let cc = LccsdConfig { l_max: 2, n_virt_per_kappa: 9, k_max: 4, ..Default::default() };
    let values = compute_hfs_a_4c_ccsd(
        &df,
        &full,
        &[(-1, 0)],
        &cc,
        1.5,
        3.256427,
        UniformBall::from_nuclear_model(&df.cfg.nuclear),
    )
    .unwrap();
    let a = &values[0];
    let tail = a.full.a_brueckner_rpa_znorm_mhz - a.active.a_brueckner_rpa_znorm_mhz;
    assert_eq!(a.core_shells, 1);
    // A triples correction applied only to the reported energy cannot change
    // the bare-to-valence-single M1 block.
    assert!((a.sdpt.tensor.blocks[0][3] - a.lccsd.tensor.blocks[0][3]).abs() > 1e-12);
    assert!(tail.abs() > 0.01);
    for method in [&a.lccsd, &a.sdpt, &a.ccsd] {
        assert!((method.cbs_mhz - method.fno_mhz - tail).abs() < 1e-10);
    }
    eprintln!(
        "Li compact CCSD: FNO={:.6} tail={tail:+.6} CBS={:.6} MHz",
        a.ccsd.fno_mhz, a.ccsd.cbs_mhz
    );
    assert!((a.ccsd.cbs_mhz / 401.752 - 1.0).abs() < 0.01);
}

fn composite_full_atom(atom: &Isotope) -> (DiracFockAtom, SigmaInfEngine) {
    let mut cfg = DcbConfig::standard(atom.z, Some(atom.mass), atom.net_core_charge);
    cfg.r_max = 45.0;
    cfg.n_spans = 36;
    cfg.order_k = 8;
    cfg.n_gauss = 10;
    cfg.l_max = 5;
    let df = DiracFockAtom::solve(cfg);
    let all_virtuals = df
        .spectrum
        .iter()
        .map(|(k, orbitals)| orbitals.len() - df.n_core_by_kappa.get(k).copied().unwrap_or(0))
        .max()
        .unwrap();
    let full = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 5,
            // Both the self-energy sums and the Dyson external legs span
            // every positive-energy DF virtual in these partial waves.
            n_virt_per_kappa: all_virtuals,
            n_brueckner_orbs: all_virtuals,
            n_omega: 16,
            core_min_energy_au: None,
            extrapolate_l_max: false,
            ..Default::default()
        },
    );
    (df, full)
}

fn run_composite(
    atom: &Isotope,
    df: &DiracFockAtom,
    full: &SigmaInfEngine,
    space: &str,
    states: &[(i32, usize)],
    cfg: &crate::dcb::all_order::LccsdConfig,
) -> anyhow::Result<()> {
    use super::compute_hfs_a_4c_ccsd;
    let results = compute_hfs_a_4c_ccsd(
        df,
        full,
        states,
        cfg,
        atom.spin,
        atom.moment_nm,
        UniformBall::from_nuclear_model(&df.cfg.nuclear),
    )?;
    for level in &results {
        let &(label, _, experiment) =
            atom.levels.iter().find(|&&(_, k, _)| k == level.kappa).unwrap();
        let f = &level.full;
        let a = &level.active;
        eprintln!("HFS {space} {} {label} cores={} virtuals={} cut={:.5} exp={experiment:.5} DF={:.6} full={:.6} active={:.6} full_RPA={:.6} active_RPA={:.6} LCCSD={:.6} SDpT={:.6} CCSD={:.6}",
            atom.species, level.core_shells, level.virtual_shells, cfg.core_min_energy_au.unwrap_or(f64::NEG_INFINITY),
            f.a_df_mhz, f.a_brueckner_rpa_znorm_mhz, a.a_brueckner_rpa_znorm_mhz,
            f.a_rpa_mhz, a.a_rpa_mhz, level.lccsd.cbs_mhz, level.sdpt.cbs_mhz, level.ccsd.cbs_mhz);
        for (method, r) in [("LCCSD", &level.lccsd), ("SDpT", &level.sdpt), ("CCSD", &level.ccsd)] {
            eprintln!("HFSmethod {space} {} {label} {method} fno={:.6} cbs={:.6} err={:+.5} sr={:+.6} Nfac={:.9} core_res={:.3e} val_res={:.3e}", atom.species, r.fno_mhz, r.cbs_mhz,
                100.0*(r.cbs_mhz/experiment - 1.0), r.sr.total_mhz(), r.tensor.norm_factor, r.core_residual, r.valence_residual);
        }
        for (order, sr) in [("V2", &level.sr_second_order), ("CCSD", &level.ccsd.sr)] {
            eprintln!("HFSsr {space} {} {label} {order} S2p={:+.6} S2h={:+.6} T2p={:+.6} T2h={:+.6} sum={:+.6}", atom.species,
                sr.s2_particle_mhz, sr.s2_hole_mhz, sr.t2_particle_mhz, sr.t2_hole_mhz, sr.total_mhz());
        }
    }
    Ok(())
}

#[test]
#[ignore = "heavy 11-level CBS-CCSD hyperfine benchmark"]
fn isotope_cbs_ccsd_hyperfine_benchmark() {
    use crate::dcb::all_order::{outer_core_energy_cutoff, LccsdConfig};
    let mut failures = Vec::new();
    for atom in ISOTOPES {
        let (df, full) = composite_full_atom(atom);
        let states: Vec<_> = atom.levels.iter().map(|&(_, k, _)| (k, 0)).collect();
        let cfg = LccsdConfig {
            l_max: 4,
            k_max: 8,
            n_virt_per_kappa: 12,
            max_iters: 80,
            tol: 1e-7,
            core_min_energy_au: outer_core_energy_cutoff(&df, 5),
            ..Default::default()
        };
        if let Err(err) = run_composite(atom, &df, &full, "main", &states, &cfg) {
            eprintln!("HFS {} failed: {err}", atom.species);
            failures.push(format!("{}: {err}", atom.species));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
#[ignore = "core-shell convergence of sodium and rubidium hyperfine constants"]
fn cbs_hyperfine_core_shell_convergence() {
    use crate::dcb::all_order::{outer_core_energy_cutoff, LccsdConfig};
    for atom in ISOTOPES.iter().filter(|a| a.z == 11 || a.z == 37) {
        let (df, full) = composite_full_atom(atom);
        let states: Vec<_> = atom.levels.iter().map(|&(_, k, _)| (k, 0)).collect();
        // Sodium has only four occupied relativistic subshells; include a
        // three-subshell case to remove its 1s shell explicitly.
        let mut cuts = vec![
            ("five", outer_core_energy_cutoff(&df, 5)),
            ("eight", outer_core_energy_cutoff(&df, 8)),
            ("minus60", Some(-60.0)),
            ("all", None),
        ];
        if atom.z == 11 {
            cuts = vec![("three", outer_core_energy_cutoff(&df, 3)), ("all", None)];
        }
        for (name, cut) in cuts {
            let cfg = LccsdConfig {
                l_max: 3,
                k_max: 6,
                n_virt_per_kappa: 8,
                core_min_energy_au: cut,
                max_iters: 80,
                tol: 1e-7,
                ..Default::default()
            };
            run_composite(atom, &df, &full, name, &states, &cfg).unwrap();
        }
    }
}
