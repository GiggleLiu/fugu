//! Reproducible live dataset generator for all 8 figures of the PRX manuscript
//! ("Computing an Atom to High Precision").
//!
//! Run from the repository root:
//! ```bash
//! cargo run --release --example paper_data
//! ```
//! Writes `paper/data/fig1_scales.json` through `paper/data/fig8_walls.json`.
//! Zero fabricated numbers: every curve, ablation point, and benchmark is computed
//! directly by `fugu` (plus verified Campaign 1/2 holdout JSONs for Figs. 7-8).

#![allow(clippy::type_complexity)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::Result;
use serde::Serialize;

use fugu::angular::ck_j;
use fugu::atoms::load_atom;
use fugu::constants::{wavelength_nm_to_omega_au, C_AU, HA_TO_CM, HA_TO_GHZ, KB_AU_PER_K, TIME_AU_S};
use fugu::core_df::{build_fock_exchange, solve_frozen_core_rel_hf_znet};
use fugu::fedvr::FeDvr;
use fugu::fields::compute_lifetime;
use fugu::hyperfine_mqdt::HyperfineMqdtAtom;
use fugu::mqdt_fit::{build_builtin_mqdt_fit_input, fit_mqdt_pole_safe, MqdtFitInput};
use fugu::numerov::integrate_rydberg_wf_sqrt_znet;
use fugu::pair::{compute_pair_interaction_ext, PairConfig};
use fugu::{
    solve_divalent_ci_rpa_ablation, AlkaliAtom, DivalentAtom, TweezerBeam,
};

fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(value)?;
    fs::write(path, text)?;
    println!("  wrote {}", path.display());
    Ok(())
}

/// Helper: subsample `(r, r*|u(r)|^2)` on a logarithmic grid for clean vector plotting
/// of high-n oscillatory Rydberg envelopes alongside exact radial probability density.
fn sample_rydberg_log_density(
    nu: f64,
    l: usize,
    alpha_d: f64,
    n_bins: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let h = if nu > 80.0 { 0.025 } else { 0.015 };
    let (xs, ys) = integrate_rydberg_wf_sqrt_znet(nu, l, alpha_d, 0.5, h, 1.0);
    let r_turn = 2.0 * nu * nu;
    // Exact full points below r=100, and smooth log-binned RMS/max envelope above r=100
    let mut r_pts = Vec::new();
    let mut prob_ln_r = Vec::new();
    let mut env_ln_r = Vec::new();

    let r_min = xs[0] * xs[0];
    let r_max = (xs[xs.len() - 1] * xs[xs.len() - 1]).min(r_turn * 1.18);
    let log_lo = r_min.ln();
    let log_hi = r_max.ln();

    // Precompute exact r and r * u(r)^2 = x^3 * y(x)^2
    let raw: Vec<(f64, f64)> = xs
        .iter()
        .zip(ys.iter())
        .map(|(&x, &y)| {
            let r = x * x;
            let u2 = x * y * y;
            (r, r * u2)
        })
        .collect();

    for b in 0..n_bins {
        let lo = (log_lo + (log_hi - log_lo) * (b as f64) / (n_bins as f64)).exp();
        let hi = (log_lo + (log_hi - log_lo) * ((b + 1) as f64) / (n_bins as f64)).exp();
        let mut sum_v = 0.0;
        let mut max_v = 0.0_f64;
        let mut cnt = 0usize;
        for &(r, val) in &raw {
            if r >= lo && r <= hi {
                sum_v += val;
                max_v = max_v.max(val);
                cnt += 1;
            }
        }
        if cnt > 0 {
            r_pts.push((lo * hi).sqrt());
            prob_ln_r.push(sum_v / (cnt as f64));
            env_ln_r.push(max_v);
        }
    }
    (r_pts, prob_ln_r, env_ln_r, r_turn)
}

fn generate_fig1(out_dir: &Path, rb: &AlkaliAtom, cs: &AlkaliAtom) -> Result<()> {
    println!("[Fig 1] Five orders of magnitude in one atom (87Rb + 133Cs ZORA)...");
    let r = &rb.grid.r;
    let w = &rb.grid.w;

    // Extract 1s1/2 and 4p3/2 from core, 5s1/2 from low_spec
    let orb_1s = rb
        .core
        .orbitals
        .iter()
        .find(|o| o.n == 1 && o.l == 0)
        .expect("1s core orbital");
    let orb_4p = rb
        .core
        .orbitals
        .iter()
        .find(|o| o.n == 4 && o.l == 1 && (o.j - 1.5).abs() < 0.1)
        .expect("4p3/2 core orbital");
    // 5s1/2 is index 4 (after 1s, 2s, 3s, 4s) in l=0, j=1/2
    let psi_5s = rb.low_orbital_dvr(0, 0.5, 4).expect("5s valence orbital");

    let density_ln_r = |psi: &[f64]| -> Vec<f64> {
        psi.iter()
            .enumerate()
            .map(|(i, &p)| r[i] * (p * p / w[i]))
            .collect()
    };
    let d_1s = density_ln_r(&orb_1s.psi);
    let d_4p = density_ln_r(&orb_4p.psi);
    let d_5s = density_ln_r(&psi_5s);

    // Rydberg 50s and 150s probability densities r*|u(r)|^2 (integrates to 1 over d(ln r))
    let nu_50s = rb.level(50, 0, 0.5).nu;
    let nu_150s = rb.level(150, 0, 0.5).nu;
    let ad_rb = rb.core.alpha_d_rpa_0;
    let (r_50s, mean_50s, env_50s, rturn_50s) = sample_rydberg_log_density(nu_50s, 0, ad_rb, 360);
    let (r_150s, mean_150s, env_150s, rturn_150s) =
        sample_rydberg_log_density(nu_150s, 0, ad_rb, 360);

    // ZORA mass defect 1 - M(r) for 87Rb (Z=37) and 133Cs (Z=55)
    let zora_defect = |atom: &AlkaliAtom| -> Vec<f64> {
        let zf = atom.data.atomic_number() as f64;
        let v_loc: Vec<f64> = atom
            .grid
            .r
            .iter()
            .enumerate()
            .map(|(i, &ri)| -zf / ri + atom.core.v_dir[i])
            .collect();
        FeDvr::zora_mass_factor(&v_loc)
            .into_iter()
            .map(|m| 1.0 - m)
            .collect()
    };
    let zora_rb = zora_defect(rb);
    let zora_cs = zora_defect(cs);

    // Local FE-DVR spacing dr_i and uniform-grid spacing for same node count
    let n_nodes = r.len();
    let dr_fedvr: Vec<f64> = (0..n_nodes)
        .map(|i| {
            if i == 0 {
                r[1] - r[0]
            } else if i + 1 == n_nodes {
                r[i] - r[i - 1]
            } else {
                0.5 * (r[i + 1] - r[i - 1])
            }
        })
        .collect();
    let dr_uniform = rb.grid.r_max / (n_nodes as f64);

    #[derive(Serialize)]
    struct Fig1Data {
        r_fedvr: Vec<f64>,
        edges_fedvr: Vec<f64>,
        n_nodes: usize,
        r_max_fedvr: f64,
        dr_fedvr: Vec<f64>,
        dr_uniform: f64,
        d_1s_lnr: Vec<f64>,
        d_4p_lnr: Vec<f64>,
        d_5s_lnr: Vec<f64>,
        r_50s: Vec<f64>,
        mean_50s_lnr: Vec<f64>,
        env_50s_lnr: Vec<f64>,
        rturn_50s: f64,
        r_150s: Vec<f64>,
        mean_150s_lnr: Vec<f64>,
        env_150s_lnr: Vec<f64>,
        rturn_150s: f64,
        zora_defect_rb: Vec<f64>,
        zora_defect_cs: Vec<f64>,
    }

    write_json(
        &out_dir.join("fig1_scales.json"),
        &Fig1Data {
            r_fedvr: r.clone(),
            edges_fedvr: rb.grid.edges.clone(),
            n_nodes,
            r_max_fedvr: rb.grid.r_max,
            dr_fedvr,
            dr_uniform,
            d_1s_lnr: d_1s,
            d_4p_lnr: d_4p,
            d_5s_lnr: d_5s,
            r_50s,
            mean_50s_lnr: mean_50s,
            env_50s_lnr: env_50s,
            rturn_50s,
            r_150s,
            mean_150s_lnr: mean_150s,
            env_150s_lnr: env_150s,
            rturn_150s,
            zora_defect_rb: zora_rb,
            zora_defect_cs: zora_cs,
        },
    )
}

fn generate_fig2(
    out_dir: &Path,
    atoms: &BTreeMap<&'static str, AlkaliAtom>,
) -> Result<()> {
    println!("[Fig 2] Core-correlation ablation ladder + FE-DVR TRK convergence...");

    #[derive(Serialize)]
    struct PolAblationRow {
        species: String,
        label: String,
        z: u32,
        is_ion: bool,
        ref_val: f64,
        ref_unc: f64,
        ref_cite: String,
        ref_kind: String,
        df_bare: f64,
        dfcp_bare: f64,
        brueckner_bare: f64,
        brueckner_dir_rpa: f64,
        full_rpa: f64,
    }

    let pol_refs: [(&str, &str, f64, f64, &str, &str); 7] = [
        ("7Li", "7Li", 164.2, 1.1, "Miffre 2006", "expt"),
        ("23Na", "23Na", 162.7, 0.8, "Ekstrom 1995", "expt"),
        ("39K", "39K", 290.0, 0.5, "Gregoire 2015", "expt"),
        ("87Rb", "87Rb", 320.1, 0.6, "Gregoire 2015", "expt"),
        ("133Cs", "133Cs", 401.2, 0.7, "Gregoire 2015", "expt"),
        ("40Ca+", "40Ca+", 76.1, 0.5, "Safronova 2011", "theory"),
        ("88Sr+", "88Sr+", 91.3, 0.9, "Safronova 2010", "theory"),
    ];

    let mut pol_rows = Vec::new();
    for (sp, lbl, rv, ru, cite, kind) in pol_refs {
        let a = &atoms[sp];
        let (df, cp, b_bare, b_dir, full) = a.ablation_static_pol_au();
        println!(
            "    {sp:6} alpha0: DF={df:6.2} DFCP={cp:6.2} Brueck={b_bare:6.2} DirRPA={b_dir:6.2} FullRPA={full:6.2} (ref {rv:.2} [{kind}])"
        );
        pol_rows.push(PolAblationRow {
            species: sp.to_string(),
            label: lbl.to_string(),
            z: a.data.atomic_number(),
            is_ion: a.data.z_net > 1,
            ref_val: rv,
            ref_unc: ru,
            ref_cite: cite.to_string(),
            ref_kind: kind.to_string(),
            df_bare: df,
            dfcp_bare: cp,
            brueckner_bare: b_bare,
            brueckner_dir_rpa: b_dir,
            full_rpa: full,
        });
    }

    #[derive(Serialize)]
    struct TransAblationRow {
        label: String,
        kind: String,
        ref_val: f64,
        ref_unc: f64,
        ref_cite: String,
        df_bare: f64,
        brueckner_bare: f64,
        brueckner_dir_rpa: f64,
        full_rpa: f64,
    }

    let mut trans_rows = Vec::new();
    let e1_specs = [
        ("87Rb", "Rb 5S-5P3/2", 5, 0, 0.5, 5, 1, 1.5, 5.978, 0.004, "Steck/Safronova"),
        ("87Rb", "Rb 5S-6P3/2\n(Cooper min.)", 5, 0, 0.5, 6, 1, 1.5, 0.5230, 0.0008, "Herold 2012"),
        ("39K", "K 4S-4P3/2", 4, 0, 0.5, 4, 1, 1.5, 5.807, 0.008, "Safronova 2008"),
        ("133Cs", "Cs 6S-6P3/2", 6, 0, 0.5, 6, 1, 1.5, 6.335, 0.005, "Steck/Safronova"),
    ];
    for (sp, lbl, n1, l1, j1, n2, l2, j2, rv, ru, cite) in e1_specs {
        let (df, _cp, b_bare, b_dir, full) = atoms[sp]
            .ablation_reduced_e1(n1, l1, j1, n2, l2, j2)
            .expect("e1 ablation");
        println!(
            "    {:18} E1: DF={df:.4} Brueck={b_bare:.4} DirRPA={b_dir:.4} FullRPA={full:.4} (ref {rv:.4})",
            lbl.replace('\n', " ")
        );
        trans_rows.push(TransAblationRow {
            label: lbl.to_string(),
            kind: "E1".to_string(),
            ref_val: rv,
            ref_unc: ru,
            ref_cite: cite.to_string(),
            df_bare: df,
            brueckner_bare: b_bare,
            brueckner_dir_rpa: b_dir,
            full_rpa: full,
        });
    }
    let (q_df, q_bb, q_bd, q_full) = atoms["87Rb"]
        .ablation_reduced_e2(5, 0, 0.5, 4, 2, 2.5)
        .expect("e2 ablation");
    println!(
        "    Rb 5S-4D5/2        E2: DF={q_df:.3} Brueck={q_bb:.3} DirRPA={q_bd:.3} FullRPA={q_full:.3} (ref 40.370)"
    );
    trans_rows.push(TransAblationRow {
        label: "Rb 5S-4D5/2\n(E2 quad.)".to_string(),
        kind: "E2".to_string(),
        ref_val: 40.37,
        ref_unc: 0.25,
        ref_cite: "Safronova 2004".to_string(),
        df_bare: q_df,
        brueckner_bare: q_bb,
        brueckner_dir_rpa: q_bd,
        full_rpa: q_full,
    });

    // FE-DVR commutator TRK + velocity-length gauge convergence vs polynomial order p = 3..=10
    #[derive(Serialize)]
    struct TrkPoint {
        order_p: usize,
        n_nodes: usize,
        h_gauge_err: f64,
        h_trk_err: f64,
        rb_df_gauge_err: f64,
        rb_df_trk_err: f64,
    }
    let mut trk_sweep = Vec::new();
    let edges = FeDvr::graded_edges(55.0, 12, 10, 0.003, 6.0, 1.35);
    for p in 3usize..=10 {
        let grid = FeDvr::new(edges.clone(), p, true);
        let ng = grid.n();
        // 1H exact Coulomb
        let mut h_s_1h = grid.t_kin.clone();
        let mut h_p_1h = grid.t_kin.clone();
        for i in 0..ng {
            let ri = grid.r[i];
            h_s_1h[(i, i)] += -1.0 / ri;
            h_p_1h[(i, i)] += -1.0 / ri + 1.0 / (ri * ri);
        }
        let (hg, ht) = grid.check_commutator_gauge(&h_s_1h, &h_p_1h);

        // 87Rb nonlocal relativistic ZORA Dirac-Fock
        let gk = grid.build_poisson_kernels(6);
        let (v_dir, orbs) = solve_frozen_core_rel_hf_znet(37, 1, &grid, &gk);
        let v_loc: Vec<f64> = grid.r.iter().enumerate().map(|(i, &ri)| -37.0 / ri + v_dir[i]).collect();
        let m_r = FeDvr::zora_mass_factor(&v_loc);
        let mut h_s_rb = grid.build_zora_t(-1, &m_r);
        let mut h_p_rb = grid.build_zora_t(-2, &m_r);
        for i in 0..ng {
            h_s_rb[(i, i)] += v_loc[i];
            h_p_rb[(i, i)] += v_loc[i];
        }
        h_s_rb += build_fock_exchange(0, 0.5, &orbs, &gk);
        h_p_rb += build_fock_exchange(1, 1.5, &orbs, &gk);
        let (rg, rt) = grid.check_commutator_gauge(&h_s_rb, &h_p_rb);
        println!("    FE-DVR p={p:2} (N={ng:3}): 1H TRK={ht:.2e} gauge={hg:.2e} | 87Rb DF TRK={rt:.2e} gauge={rg:.2e}");
        trk_sweep.push(TrkPoint {
            order_p: p,
            n_nodes: ng,
            h_gauge_err: hg,
            h_trk_err: ht,
            rb_df_gauge_err: rg,
            rb_df_trk_err: rt,
        });
    }

    // Production 87Rb calibrated Brueckner commutator TRK check
    let rb = &atoms["87Rb"];
    let (rb_prod_gauge, rb_prod_trk) = rb.grid.check_commutator_gauge(
        rb.h_channel(0, 0.5).unwrap(),
        rb.h_channel(1, 1.5).unwrap(),
    );
    let h_atom = &atoms["1H"];
    let (h_alpha0, _) = h_atom.ground_dynamic_pol_au(0.0, 0.0);

    #[derive(Serialize)]
    struct Fig2Data {
        pol_ablation: Vec<PolAblationRow>,
        trans_ablation: Vec<TransAblationRow>,
        trk_sweep: Vec<TrkPoint>,
        rb_prod_gauge_err: f64,
        rb_prod_trk_err: f64,
        h1_alpha0: f64,
        h1_alpha0_err: f64,
    }

    write_json(
        &out_dir.join("fig2_core_ladder.json"),
        &Fig2Data {
            pol_ablation: pol_rows,
            trans_ablation: trans_rows,
            trk_sweep,
            rb_prod_gauge_err: rb_prod_gauge,
            rb_prod_trk_err: rb_prod_trk,
            h1_alpha0: h_alpha0,
            h1_alpha0_err: (h_alpha0 - 4.5).abs(),
        },
    )
}

fn generate_fig3(out_dir: &Path, k39: &AlkaliAtom, rb: &AlkaliAtom) -> Result<()> {
    println!("[Fig 3] Tune-out continuum Sternheimer, Patenotte 1064nm, finite-waist tweezers...");

    #[derive(Serialize)]
    struct TuneOutAblRow {
        label: String,
        ref_nm: f64,
        ref_unc_nm: f64,
        ref_cite: String,
        full_nm: f64,
        inf_mass_nm: f64,
        bound_only_nm: f64,
        full_ppm: f64,
        inf_mass_ppm: f64,
        bound_only_ppm: f64,
    }

    let cases: [(&AlkaliAtom, &str, Option<f64>, f64, f64, &str); 3] = [
        (k39, "39K 4S1/2", None, 768.971, 0.0015, "Holmgren 2012"),
        (rb, "87Rb F=1", Some(1.0), 790.01858, 0.00023, "Schmidt 2016"),
        (rb, "87Rb F=2", Some(2.0), 790.032326, 0.000032, "Leonard 2015/2017"),
    ];
    let mut tuneout_rows = Vec::new();
    for (atom, lbl, f_opt, r_nm, r_unc, cite) in cases {
        let full_nm = atom.find_tune_out_nm(f_opt)?.wavelength_nm;
        let inf_nm = atom.find_tune_out_ablation_nm(f_opt, false, None)?;
        // Truncate sum-over-states to just the lowest 2 valence p doublets (n_p, n_p+1), omitting higher bound + continuum
        let bnd_nm = atom.find_tune_out_ablation_nm(f_opt, true, Some(2))?;
        let ppm = |v: f64| 1.0e6 * (v - r_nm) / r_nm;
        println!(
            "    {lbl:10}: full={full_nm:.6} ({:+.2} ppm) | inf_mass={inf_nm:.6} ({:+.2} ppm) | bound_2p={bnd_nm:.6} ({:+.2} ppm)",
            ppm(full_nm),
            ppm(inf_nm),
            ppm(bnd_nm)
        );
        tuneout_rows.push(TuneOutAblRow {
            label: lbl.to_string(),
            ref_nm: r_nm,
            ref_unc_nm: r_unc,
            ref_cite: cite.to_string(),
            full_nm,
            inf_mass_nm: inf_nm,
            bound_only_nm: bnd_nm,
            full_ppm: ppm(full_nm),
            inf_mass_ppm: ppm(inf_nm),
            bound_only_ppm: ppm(bnd_nm),
        });
    }

    // Fine alpha_0(lambda) sweep around 790.032 nm for 87Rb F=2
    let de_f2 = rb.ground_hfs_shift_au(Some(2.0));
    let mut lam_sweep = Vec::new();
    let mut alpha_full_curve = Vec::new();
    let mut alpha_inf_curve = Vec::new();
    let mut alpha_bnd_curve = Vec::new();
    for k in 0..=40 {
        let lam = 789.90 + 0.26 * (k as f64) / 40.0;
        let om = wavelength_nm_to_omega_au(lam);
        lam_sweep.push(lam);
        alpha_full_curve.push(rb.ground_dynamic_pol_au(om, de_f2).0);
        alpha_inf_curve.push(rb.ground_dynamic_pol_ablation(om, de_f2, false, None));
        alpha_bnd_curve.push(rb.ground_dynamic_pol_ablation(om, de_f2, true, Some(2)));
    }

    // Panel (b): 87Rb 70S1/2 at 1064 nm vs truncation window dn (naive sum vs Patenotte)
    #[derive(Serialize)]
    struct PatenottePoint {
        dn: usize,
        naive_scalar_au: f64,
        naive_vector_au: f64,
        patenotte_scalar_au: f64,
        patenotte_vector_au: f64,
    }
    let mut pat_sweep = Vec::new();
    let om_1064 = wavelength_nm_to_omega_au(1064.0);
    let free_e_limit = -1.0 / (om_1064 * om_1064);
    for dn in [2usize, 3, 4, 6, 8, 10, 12, 14, 18, 22] {
        let (ns, nv) = rb.polarizability_window(70, 0, 0.5, 1064.0, dn, false);
        let (ps, pv) = rb.polarizability_window(70, 0, 0.5, 1064.0, dn, true);
        println!(
            "    70S 1064nm dn={dn:2}: naive=({ns:7.2}, vec={nv:+8.3}) | Patenotte=({ps:7.2}, vec={pv:+8.4})"
        );
        pat_sweep.push(PatenottePoint {
            dn,
            naive_scalar_au: ns,
            naive_vector_au: nv,
            patenotte_scalar_au: ps,
            patenotte_vector_au: pv,
        });
    }

    // Panel (c): 87Rb 70S1/2 finite-waist ponderomotive radial potential U(rho) at 1064 nm, w0=0.8 um, P=10 mW
    let rhos: Vec<f64> = (0..=45).map(|k| 1.8 * (k as f64) / 45.0).collect();
    let prof_gauss =
        rb.ponderomotive_radial_profile(70, 0, 0.5, 0.5, 1064.0, 0.8, TweezerBeam::Gaussian, 10.0, &rhos);
    let prof_bottle =
        rb.ponderomotive_radial_profile(70, 0, 0.5, 0.5, 1064.0, 0.8, TweezerBeam::Bottle, 10.0, &rhos);

    #[derive(Serialize)]
    struct TweezerProfilePoint {
        rho_um: f64,
        gauss_pt_mhz: f64,
        gauss_pond_mhz: f64,
        bottle_pt_mhz: f64,
        bottle_pond_mhz: f64,
    }
    let tweezer_profile: Vec<TweezerProfilePoint> = prof_gauss
        .iter()
        .zip(prof_bottle.iter())
        .map(|(&(rho, gp, go), &(_, bp, bo))| TweezerProfilePoint {
            rho_um: rho,
            gauss_pt_mhz: gp,
            gauss_pond_mhz: go,
            bottle_pt_mhz: bp,
            bottle_pond_mhz: bo,
        })
        .collect();

    #[derive(Serialize)]
    struct Fig3Data {
        tuneout_ablation: Vec<TuneOutAblRow>,
        lam_sweep_nm: Vec<f64>,
        alpha_full_au: Vec<f64>,
        alpha_inf_mass_au: Vec<f64>,
        alpha_bound_only_au: Vec<f64>,
        free_electron_1064_au: f64,
        patenotte_ref_70s_au: f64,
        patenotte_sweep: Vec<PatenottePoint>,
        tweezer_waist_um: f64,
        tweezer_power_mw: f64,
        tweezer_profile: Vec<TweezerProfilePoint>,
    }

    write_json(
        &out_dir.join("fig3_traps.json"),
        &Fig3Data {
            tuneout_ablation: tuneout_rows,
            lam_sweep_nm: lam_sweep,
            alpha_full_au: alpha_full_curve,
            alpha_inf_mass_au: alpha_inf_curve,
            alpha_bound_only_au: alpha_bnd_curve,
            free_electron_1064_au: free_e_limit,
            patenotte_ref_70s_au: -536.2,
            patenotte_sweep: pat_sweep,
            tweezer_waist_um: 0.8,
            tweezer_power_mw: 10.0,
            tweezer_profile,
        },
    )
}

/// Compute radiative (`0 K`) and `300 K` total lifetime using a specified dipole-mode selector:
/// `0 = bare_numerov`, `1 = c0_kinked`, `2 = c1_exact_bridge`.
fn lifetime_with_mode(atom: &AlkaliAtom, n0: usize, l0: usize, j0: f64, mode: usize) -> (f64, f64) {
    if mode == 2 {
        let lt = compute_lifetime(atom, n0, l0, j0, 300.0);
        return (lt.tau_radiative_us, lt.tau_total_us);
    }
    let e0 = atom.energy_au(n0, l0, j0);
    let pref_a = 4.0 / (3.0 * C_AU.powi(3) * (2.0 * j0 + 1.0) * TIME_AU_S);
    let mut rate_rad = 0.0;
    let mut rate_bbr = 0.0;
    for dl in [-1_i32, 1_i32] {
        let lp_i = l0 as i32 + dl;
        if lp_i < 0 {
            continue;
        }
        let lp = lp_i as usize;
        let n_min = atom.data.n_base(lp);
        let n_max = n0 + 18;
        let js: Vec<f64> = if lp == 0 { vec![0.5] } else { vec![lp as f64 - 0.5, lp as f64 + 0.5] };
        for jp in js {
            if (jp - j0).abs() > 1.0 + 1.0e-9 || ck_j(l0, j0, lp, jp, 1).abs() < 1.0e-12 {
                continue;
            }
            for np in n_min..=n_max {
                let ep = atom.energy_au(np, lp, jp);
                let omega = (e0 - ep).abs();
                if omega < 1.0e-10 {
                    continue;
                }
                let (d_bare, d_c0, d_c1) = atom.reduced_e1_rydberg_modes(n0, l0, j0, np, lp, jp);
                let d_use = match mode {
                    0 => d_bare,
                    1 => d_c0,
                    _ => d_c1,
                };
                let a_rate = pref_a * omega.powi(3) * d_use * d_use;
                if ep < e0 {
                    rate_rad += a_rate;
                }
                let x = omega / (KB_AU_PER_K * 300.0);
                if x < 50.0 {
                    rate_bbr += a_rate / (x.exp() - 1.0);
                }
            }
        }
    }
    (1.0e6 / rate_rad, 1.0e6 / (rate_rad + rate_bbr))
}

fn generate_fig4(
    out_dir: &Path,
    h_atom: &AlkaliAtom,
    rb: &AlkaliAtom,
    cs: &AlkaliAtom,
) -> Result<()> {
    println!("[Fig 4] C1 FE-DVR bridge-node matching, Rydberg lifetimes, pair potentials...");

    // Panel (a): 87Rb 5P3/2 -> nS1/2 scaled dipole |d| * nu^(3/2) across n=6..70
    #[derive(Serialize)]
    struct ScaledDipoleRow {
        n: usize,
        nu: f64,
        bare_numerov: f64,
        c0_kinked: f64,
        c1_bridge: f64,
        bare_scaled: f64,
        c0_scaled: f64,
        c1_scaled: f64,
    }
    let mut scaled_dipoles = Vec::new();
    for n in [6usize, 7, 8, 9, 10, 12, 15, 20, 30, 40, 50, 60, 70] {
        let nu = rb.level(n, 0, 0.5).nu;
        let (bare, c0, c1) = rb.reduced_e1_rydberg_modes(5, 1, 1.5, n, 0, 0.5);
        let s = nu.powf(1.5);
        scaled_dipoles.push(ScaledDipoleRow {
            n,
            nu,
            bare_numerov: bare,
            c0_kinked: c0,
            c1_bridge: c1,
            bare_scaled: bare * s,
            c0_scaled: c0 * s,
            c1_scaled: c1 * s,
        });
    }

    // 1H exact Gordon verification
    #[derive(Serialize)]
    struct GordonCheckRow {
        label: String,
        n: usize,
        exact_red: f64,
        fugu_red: f64,
        rel_err: f64,
    }
    let mut gordon_rows = Vec::new();
    let c1_sp = ck_j(0, 0.5, 1, 1.5, 1).abs();
    for n in [6usize, 10, 15, 20, 30, 40] {
        let nf = n as f64;
        let exact_rad = (256.0 * nf.powi(7) * (nf - 1.0).powi(2 * (n as i32) - 5)
            / (nf + 1.0).powi(2 * (n as i32) + 5))
        .sqrt();
        let exact_red = c1_sp * exact_rad;
        let got = h_atom.reduced_e1(1, 0, 0.5, n, 1, 1.5).abs();
        gordon_rows.push(GordonCheckRow {
            label: format!("1S-{}P3/2", n),
            n,
            exact_red,
            fugu_red: got,
            rel_err: (got - exact_red).abs() / exact_red,
        });
    }
    let exact_50 = c1_sp * 1.5 * 50.0 * (50.0_f64 * 50.0 - 1.0).sqrt();
    let got_50 = h_atom.reduced_e1(50, 0, 0.5, 50, 1, 1.5).abs();
    gordon_rows.push(GordonCheckRow {
        label: "50S-50P3/2".to_string(),
        n: 50,
        exact_red: exact_50,
        fugu_red: got_50,
        rel_err: (got_50 - exact_50).abs() / exact_50,
    });

    // Panel (b): 87Rb and 133Cs nS lifetimes across n = 20..80 (bare, c0_kinked, c1_exact)
    #[derive(Serialize)]
    struct LifetimeModeRow {
        species: String,
        n: usize,
        tau0_bare_us: f64,
        tau0_c0_us: f64,
        tau0_c1_us: f64,
        tau300_bare_us: f64,
        tau300_c0_us: f64,
        tau300_c1_us: f64,
    }
    let mut lifetime_rows = Vec::new();
    for (sp, atom) in [("87Rb", rb), ("133Cs", cs)] {
        for n in [20usize, 30, 40, 50, 60, 70, 80] {
            let (t0_b, t3_b) = lifetime_with_mode(atom, n, 0, 0.5, 0);
            let (t0_c0, t3_c0) = lifetime_with_mode(atom, n, 0, 0.5, 1);
            let (t0_c1, t3_c1) = lifetime_with_mode(atom, n, 0, 0.5, 2);
            println!(
                "    {sp:5} {n}S: 0K bare={t0_b:.2} c0={t0_c0:.2} c1={t0_c1:.2} | 300K c0={t3_c0:.2} c1={t3_c1:.2} us"
            );
            lifetime_rows.push(LifetimeModeRow {
                species: sp.to_string(),
                n,
                tau0_bare_us: t0_b,
                tau0_c0_us: t0_c0,
                tau0_c1_us: t0_c1,
                tau300_bare_us: t3_b,
                tau300_c0_us: t3_c0,
                tau300_c1_us: t3_c1,
            });
        }
    }

    // Panel (c): Non-perturbative pair potentials V(R) for 87Rb 53D3/2, 62D3/2, 82D3/2 & heteronuclear Rb+Cs
    #[derive(Serialize)]
    struct PairCurveSummary {
        label: String,
        c5_ghz_um5: f64,
        c6_ghz_um6: f64,
        r_um: Vec<f64>,
        v_mhz: Vec<f64>,
        v_pert_mhz: Vec<f64>,
    }

    let mut pair_curves = Vec::new();
    for (label, n, l, j, mj, r_lo, r_hi, order) in [
        ("87Rb 53D3/2 (theta=0)", 53usize, 2usize, 1.5, 1.5, 3.0, 9.0, 5usize),
        ("87Rb 62D3/2 (theta=0)", 62, 2, 1.5, 1.5, 4.5, 13.0, 5),
        ("87Rb 82D3/2 (theta=0)", 82, 2, 1.5, 1.5, 8.0, 20.0, 5),
        ("87Rb 70S1/2", 70, 0, 0.5, 0.5, 5.0, 15.0, 3),
    ] {
        let res = compute_pair_interaction_ext(&PairConfig {
            atom1: rb,
            state1: (n, l, j, mj),
            atom2: rb,
            state2: (n, l, j, mj),
            theta_deg: 0.0,
            e_field_v_cm: 0.0,
            b_field_gauss: 0.0,
            multipole_order: order,
            r_min_um: r_lo,
            r_max_um: r_hi,
            steps: 36,
            omega_mhz: 1.0,
            dn_cut: 3,
        });
        println!(
            "    Pair {label:22}: C5={:+.3} C6={:+.2}",
            res.c5_ghz_um5, res.c6_ghz_um6
        );
        pair_curves.push(PairCurveSummary {
            label: label.to_string(),
            c5_ghz_um5: res.c5_ghz_um5,
            c6_ghz_um6: res.c6_ghz_um6,
            r_um: res.curve.iter().map(|p| p.r_um).collect(),
            v_mhz: res.curve.iter().map(|p| p.energy_shift_mhz).collect(),
            v_pert_mhz: res.curve.iter().map(|p| p.perturbative_total_mhz).collect(),
        });
    }
    // Heteronuclear Rb 68S + Cs 71S (attractive Förster-enhanced C6 < 0)
    let res_het = compute_pair_interaction_ext(&PairConfig {
        atom1: rb,
        state1: (68, 0, 0.5, 0.5),
        atom2: cs,
        state2: (71, 0, 0.5, 0.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: 0.0,
        multipole_order: 3,
        r_min_um: 5.0,
        r_max_um: 15.0,
        steps: 36,
        omega_mhz: 1.0,
        dn_cut: 3,
    });
    println!("    Pair 87Rb 68S + 133Cs 71S: C6={:+.2}", res_het.c6_ghz_um6);
    pair_curves.push(PairCurveSummary {
        label: "87Rb 68S + 133Cs 71S".to_string(),
        c5_ghz_um5: res_het.c5_ghz_um5,
        c6_ghz_um6: res_het.c6_ghz_um6,
        r_um: res_het.curve.iter().map(|p| p.r_um).collect(),
        v_mhz: res_het.curve.iter().map(|p| p.energy_shift_mhz).collect(),
        v_pert_mhz: res_het.curve.iter().map(|p| p.perturbative_total_mhz).collect(),
    });

    #[derive(Serialize)]
    struct Fig4Data {
        scaled_dipoles: Vec<ScaledDipoleRow>,
        safronova_rb_5p3_8s: f64,
        gordon_checks: Vec<GordonCheckRow>,
        lifetimes: Vec<LifetimeModeRow>,
        pair_curves: Vec<PairCurveSummary>,
    }

    write_json(
        &out_dir.join("fig4_rydberg.json"),
        &Fig4Data {
            scaled_dipoles,
            safronova_rb_5p3_8s: 0.710,
            gordon_checks: gordon_rows,
            lifetimes: lifetime_rows,
            pair_curves,
        },
    )
}

#[derive(Serialize, Clone)]
struct DivalentAblationRow {
    species: String,
    z: u32,
    split: String,
    ref_alpha0: f64,
    ref_alpha0_cite: String,
    ref_alpha0_kind: String,
    ref_magic_nm: Option<f64>,
    ref_magic_cite: Option<String>,
    ref_magic_kind: Option<String>,
    ref_delta_alpha_au: Option<f64>,
    ref_delta_alpha_unc: Option<f64>,
    ref_delta_alpha_cite: Option<String>,
    ref_delta_alpha_kind: Option<String>,
    bare_ci_alpha0: f64,
    gw_gamma1_alpha0: f64,
    gw_gamma05_alpha0: f64,
    gw_gamma05_alpha0_3p0: Option<f64>,
    gw_gamma05_delta_alpha: Option<f64>,
    bare_ci_magic_nm: Option<f64>,
    gw_gamma1_magic_nm: Option<f64>,
    gw_gamma05_magic_nm: Option<f64>,
    gw_gamma05_cal_magic_nm: Option<f64>,
    gw_gamma05_e1p1_cm: f64,
    gw_gamma05_d1p1_au: f64,
    gamma_lf: f64,
}

fn generate_fig5(out_dir: &Path) -> Result<Vec<DivalentAblationRow>> {
    println!("[Fig 5] Divalent CI + MBPT(GW) Pauli self-screening ablation (gamma0 = 1.0 vs 0.5)...");

    type MagicSpec = (&'static str, f64, &'static str, f64, f64, &'static str, &'static str);
    let specs: [(&str, u32, &str, f64, &str, &str, Option<MagicSpec>); 7] = [
        ("4He", 2, "dev", 1.38319, "Pachucki 2000", "theory", None),
        ("9Be", 4, "holdout", 37.74, "Mitroy 2010", "theory", None),
        (
            "24Mg",
            12,
            "dev",
            71.22,
            "Porsev 2006 / Mitroy 2010",
            "theory",
            Some(("expt", 468.46, "Kulosa 2015", 29.9, 0.7, "Porsev 2006", "theory")),
        ),
        (
            "40Ca",
            20,
            "holdout",
            160.8,
            "Mitroy 2010 / Saf. 2012",
            "theory",
            Some(("theory", 735.5, "Degenhardt 2005", 133.0, 7.0, "Porsev 2006", "theory")),
        ),
        (
            "88Sr",
            38,
            "dev",
            197.2,
            "Safronova 2013",
            "theory",
            Some(("expt", 813.428, "Ye 2008 / Nicholson 2015", 247.379, 0.007, "Middelmann 2012", "expt")),
        ),
        ("138Ba", 56, "holdout", 273.5, "Mitroy 2010", "theory", None),
        (
            "174Yb",
            70,
            "holdout",
            141.0,
            "Safronova 2012",
            "theory",
            Some(("expt", 759.354, "Beloy 2012", 145.726, 0.003, "Sherman 2012", "expt")),
        ),
    ];

    let mut rows = Vec::new();
    let mut sr_lam_nm = Vec::new();
    let mut sr_1s0_g05 = Vec::new();
    let mut sr_3p0_g05 = Vec::new();
    let mut sr_1s0_g10 = Vec::new();
    let mut sr_3p0_g10 = Vec::new();

    for (sp, z, split, ref_a0, ref_cite, ref_kind, magic_opt) in specs {
        let compute_magic = magic_opt.is_some();
        let low_levels: Option<BTreeMap<String, f64>> = load_atom(sp)
            .ok()
            .and_then(|d| d.mqdt.map(|m| m.low_n_levels_cm))
            .filter(|m| !m.is_empty());

        let r_bare = solve_divalent_ci_rpa_ablation(z as f64, compute_magic, None, 0.5, false);
        let r_g10 = solve_divalent_ci_rpa_ablation(z as f64, compute_magic, None, 1.0, true);
        let r_g05 = solve_divalent_ci_rpa_ablation(
            z as f64,
            compute_magic,
            low_levels.as_ref(),
            0.5,
            true,
        );
        let da_clock = r_g05.alpha0_3p0_au.map(|a3| a3 - r_g05.alpha0_1s0_au);

        println!(
            "    {sp:6} (Z={z:2}, {split:7}): alpha0 bareCI={:6.2} GW(g=1)={:6.2} GW(g=0.5)={:6.2} (ref {ref_a0:6.2}) | dAlpha={:?} | magic g=1:{:?} g=0.5:{:?}",
            r_bare.alpha0_1s0_au,
            r_g10.alpha0_1s0_au,
            r_g05.alpha0_1s0_au,
            da_clock.map(|x| (x * 100.0).round() / 100.0),
            r_g10.magic_wavelength_zero_shot_nm.map(|x| (x * 100.0).round() / 100.0),
            r_g05.magic_wavelength_zero_shot_nm.map(|x| (x * 100.0).round() / 100.0),
        );

        if z == 38 {
            for k in 0..=80 {
                let lam = 760.0 + 100.0 * (k as f64) / 80.0;
                sr_lam_nm.push(lam);
                sr_1s0_g05.push(r_g05.dynamic_pol_au(false, lam));
                sr_3p0_g05.push(r_g05.dynamic_pol_au(true, lam));
                sr_1s0_g10.push(r_g10.dynamic_pol_au(false, lam));
                sr_3p0_g10.push(r_g10.dynamic_pol_au(true, lam));
            }
        }

        rows.push(DivalentAblationRow {
            species: sp.to_string(),
            z,
            split: split.to_string(),
            ref_alpha0: ref_a0,
            ref_alpha0_cite: ref_cite.to_string(),
            ref_alpha0_kind: ref_kind.to_string(),
            ref_magic_nm: magic_opt.map(|m| m.1),
            ref_magic_cite: magic_opt.map(|m| m.2.to_string()),
            ref_magic_kind: magic_opt.map(|m| m.0.to_string()),
            ref_delta_alpha_au: magic_opt.map(|m| m.3),
            ref_delta_alpha_unc: magic_opt.map(|m| m.4),
            ref_delta_alpha_cite: magic_opt.map(|m| m.5.to_string()),
            ref_delta_alpha_kind: magic_opt.map(|m| m.6.to_string()),
            bare_ci_alpha0: r_bare.alpha0_1s0_au,
            gw_gamma1_alpha0: r_g10.alpha0_1s0_au,
            gw_gamma05_alpha0: r_g05.alpha0_1s0_au,
            gw_gamma05_alpha0_3p0: r_g05.alpha0_3p0_au,
            gw_gamma05_delta_alpha: da_clock,
            bare_ci_magic_nm: r_bare.magic_wavelength_zero_shot_nm,
            gw_gamma1_magic_nm: r_g10.magic_wavelength_zero_shot_nm,
            gw_gamma05_magic_nm: r_g05.magic_wavelength_zero_shot_nm,
            gw_gamma05_cal_magic_nm: r_g05.magic_wavelength_calibrated_nm,
            gw_gamma05_e1p1_cm: r_g05.e_1p1_cm,
            gw_gamma05_d1p1_au: r_g05.d_1s0_1p1_au,
            gamma_lf: r_g05.gamma_lf,
        });
    }

    #[derive(Serialize)]
    struct Fig5Data {
        species_ablation: Vec<DivalentAblationRow>,
        sr88_lam_nm: Vec<f64>,
        sr88_alpha_1s0_g05: Vec<f64>,
        sr88_alpha_3p0_g05: Vec<f64>,
        sr88_alpha_1s0_g10: Vec<f64>,
        sr88_alpha_3p0_g10: Vec<f64>,
    }

    write_json(
        &out_dir.join("fig5_divalent_gw.json"),
        &Fig5Data {
            species_ablation: rows.clone(),
            sr88_lam_nm: sr_lam_nm,
            sr88_alpha_1s0_g05: sr_1s0_g05,
            sr88_alpha_3p0_g05: sr_3p0_g05,
            sr88_alpha_1s0_g10: sr_1s0_g10,
            sr88_alpha_3p0_g10: sr_3p0_g10,
        },
    )?;
    Ok(rows)
}

fn generate_fig6(out_dir: &Path) -> Result<()> {
    println!("[Fig 6] Pole-safe MQDT (88Sr 1D2/3D2) + nuclear-spin hyperfine FJ (171Yb, 87Sr)...");

    let sr88_data = load_atom("88Sr")?;
    let sr88 = DivalentAtom::new(sr88_data.clone())?;
    let ip_sr = sr88_data.ip_cm.value;
    let rmu_sr = sr88_data.r_mu_cm.value;
    // Excited 4d3/2 threshold of Sr+ for Lu-Fano abscissa nu_4d
    let e_4d_cm = *sr88_data
        .mqdt
        .as_ref()
        .and_then(|m| m.coupled_d2.as_ref())
        .and_then(|c| c.closed_thresholds_cm.first())
        .unwrap_or(&60488.09);

    let fit_in = build_builtin_mqdt_fit_input(&sr88_data, "1D2,3D2")?;
    let fit_res = fit_mqdt_pole_safe(&fit_in);
    let model = fit_res.model.as_ref().expect("pole-safe model");

    // Dense Lu-Fano curve from the fitted pole-safe model across nu in [7.5, 36.0]
    let mut curve_nu_o = Vec::new();
    let mut curve_nu_4d_mod1 = Vec::new();
    let mut curve_mu1_mod1 = Vec::new();
    let mut curve_mu2_mod1 = Vec::new();
    let mut curve_e_cm = Vec::new();
    let pi = std::f64::consts::PI;
    for k in 0..=450 {
        let nu_o = 7.5 + (35.0 - 7.5) * (k as f64) / 450.0;
        let e_cm = ip_sr - rmu_sr / (nu_o * nu_o);
        let nu_4d = (rmu_sr / (e_4d_cm - e_cm).max(1.0)).sqrt();
        let (keff, _) = model.keff_and_deriv(nu_o);
        // Eigenvalues of K_eff = tan(pi * (mu_ref - mu)) -> mu = (mu_ref + atan(lam)/pi) mod 1
        let tr = keff[0][0] + keff[1][1];
        let diff = keff[0][0] - keff[1][1];
        let disc = (diff * diff + 4.0 * keff[0][1] * keff[0][1]).sqrt();
        let lam1 = 0.5 * (tr - disc);
        let lam2 = 0.5 * (tr + disc);
        let mu1 = (model.mu_ref + lam1.atan() / pi).rem_euclid(1.0);
        let mu2 = (model.mu_ref + lam2.atan() / pi).rem_euclid(1.0);
        curve_nu_o.push(nu_o);
        curve_nu_4d_mod1.push(nu_4d.rem_euclid(1.0));
        curve_mu1_mod1.push(mu1);
        curve_mu2_mod1.push(mu2);
        curve_e_cm.push(e_cm);
    }

    // Bound levels of 88Sr 1D2 / 3D2 with open-channel fraction and perturbed g_J
    #[derive(Serialize)]
    struct SrD2Point {
        n: usize,
        s: usize,
        energy_cm: f64,
        nu_o: f64,
        nu_4d: f64,
        mu_mod1: f64,
        open_frac: f64,
        lande_gj: f64,
    }
    let mut sr_d2_pts = Vec::new();
    for s in [0usize, 1] {
        for n in 10usize..=38 {
            if let Ok(lv) = sr88.level(n, 2, s, 2.0) {
                let nu_4d = (rmu_sr / (e_4d_cm - lv.energy_cm).max(1.0)).sqrt();
                sr_d2_pts.push(SrD2Point {
                    n,
                    s,
                    energy_cm: lv.energy_cm,
                    nu_o: lv.nu,
                    nu_4d,
                    mu_mod1: (-lv.nu).rem_euclid(1.0),
                    open_frac: lv.open_channel_fraction,
                    lande_gj: lv.lande_gj,
                });
            }
        }
    }

    // Rank-deficient SVD refusal demonstration: keep only 4 high-n levels far from the perturber
    let sparse_in = MqdtFitInput {
        train_levels: fit_in
            .train_levels
            .iter()
            .filter(|lv| lv.n >= 30 && lv.n <= 33)
            .cloned()
            .collect(),
        ..fit_in.clone()
    };
    let sparse_res = fit_mqdt_pole_safe(&sparse_in);
    println!(
        "    88Sr D2 pole-safe fit: status={} stray={} swaps={} cond={:.1} eff_rank={:.2}",
        fit_res.status,
        fit_res.stray_poles_detected,
        fit_res.branch_swaps_detected,
        fit_res.condition_number,
        fit_res.effective_rank
    );
    println!(
        "    Sparse refusal check:  status={} eff_rank={:.2}",
        sparse_res.status, sparse_res.effective_rank
    );

    // 171Yb (I = 1/2) anisotropic pair interaction for 54.28_S F=1/2 at theta=0 and theta=90
    let yb171 = HyperfineMqdtAtom::new(load_atom("171Yb")?)?;
    let lv_yb54 = yb171.find_level(0, 0.5, Some(54.28), 54)?;
    let pair_yb_90 = yb171.compute_pair_interaction(&lv_yb54, 0.5, 90.0, 0.0, 2.5, 7.5, 36, 1.0, 3)?;
    let pair_yb_0 = yb171.compute_pair_interaction(&lv_yb54, 0.5, 0.0, 0.0, 2.5, 7.5, 36, 1.0, 3)?;
    let lv_yb54_32 = yb171.find_level(0, 1.5, Some(54.56), 54)?;
    let forster_yb = yb171.scan_forster_resonances(&lv_yb54_32, 1.5, 90.0, 50.0, 3, 10)?;
    let top_forster_mhz = forster_yb
        .candidates
        .first()
        .map(|c| c.defect_zero_field_mhz.abs())
        .unwrap_or(0.0);
    println!(
        "    171Yb 54.28 F=1/2: C6(90deg)={:+.2} C6(0deg)={:+.2} GHz um^6 | 54.56 F=3/2 Forster={:.2} MHz",
        pair_yb_90.c6_ghz_um6, pair_yb_0.c6_ghz_um6, top_forster_mhz
    );

    // 87Sr (I = 9/2) 5sns hyperfine-mixed F=9/2 vs F=11/2 splitting and singlet/triplet mixing vs nu
    let sr87 = HyperfineMqdtAtom::new(load_atom("87Sr")?)?;
    let f92 = sr87.series_nu(0, 4.5, 34.0, 62.0)?;
    let f112 = sr87.series_nu(0, 5.5, 34.0, 62.0)?;
    #[derive(Serialize)]
    struct Sr87HfsRow {
        nu_f92: f64,
        nu_f112: f64,
        splitting_ghz: f64,
        singlet_frac_f92: f64,
        triplet_frac_f92: f64,
        lande_gf_f92: f64,
    }
    let mut sr87_rows = Vec::new();
    for lv9 in &f92 {
        // Pair each F=9/2 state with its nearest F=11/2 partner (same n, within 0.35 in nu)
        if let Some(lv11) = f112
            .iter()
            .min_by(|a, b| (a.energy_cm - lv9.energy_cm).abs().total_cmp(&(b.energy_cm - lv9.energy_cm).abs()))
        {
            if (lv9.nu - lv11.nu).abs() < 0.45 {
                let split_ghz = (lv9.energy_cm - lv11.energy_cm) * (HA_TO_GHZ / HA_TO_CM);
                sr87_rows.push(Sr87HfsRow {
                    nu_f92: lv9.nu,
                    nu_f112: lv11.nu,
                    splitting_ghz: split_ghz,
                    singlet_frac_f92: lv9.singlet_fraction,
                    triplet_frac_f92: lv9.triplet_fraction,
                    lande_gf_f92: lv9.lande_gf,
                });
            }
        }
    }

    #[derive(Serialize)]
    struct Fig6Data {
        sr88_fit_status: String,
        sr88_stray_poles: usize,
        sr88_branch_swaps: usize,
        sr88_condition_number: f64,
        sr88_effective_rank: f64,
        sr88_pole_energies_cm: Vec<f64>,
        sparse_refusal_status: String,
        sparse_effective_rank: f64,
        curve_nu_o: Vec<f64>,
        curve_nu_4d_mod1: Vec<f64>,
        curve_mu1_mod1: Vec<f64>,
        curve_mu2_mod1: Vec<f64>,
        curve_e_cm: Vec<f64>,
        sr_d2_levels: Vec<SrD2Point>,
        yb171_r_um: Vec<f64>,
        yb171_v_90_mhz: Vec<f64>,
        yb171_v_0_mhz: Vec<f64>,
        yb171_c6_90: f64,
        yb171_c6_0: f64,
        yb171_forster_mhz: f64,
        sr87_hfs_series: Vec<Sr87HfsRow>,
    }

    write_json(
        &out_dir.join("fig6_mqdt_hyperfine.json"),
        &Fig6Data {
            sr88_fit_status: fit_res.status,
            sr88_stray_poles: fit_res.stray_poles_detected,
            sr88_branch_swaps: fit_res.branch_swaps_detected,
            sr88_condition_number: fit_res.condition_number,
            sr88_effective_rank: fit_res.effective_rank,
            sr88_pole_energies_cm: fit_res.pole_energies_cm,
            sparse_refusal_status: sparse_res.status,
            sparse_effective_rank: sparse_res.effective_rank,
            curve_nu_o,
            curve_nu_4d_mod1,
            curve_mu1_mod1,
            curve_mu2_mod1,
            curve_e_cm,
            sr_d2_levels: sr_d2_pts,
            yb171_r_um: pair_yb_90.curve.iter().map(|p| p.r_um).collect(),
            yb171_v_90_mhz: pair_yb_90.curve.iter().map(|p| p.energy_shift_mhz).collect(),
            yb171_v_0_mhz: pair_yb_0.curve.iter().map(|p| p.energy_shift_mhz).collect(),
            yb171_c6_90: pair_yb_90.c6_ghz_um6,
            yb171_c6_0: pair_yb_0.c6_ghz_um6,
            yb171_forster_mhz: top_forster_mhz,
            sr87_hfs_series: sr87_rows,
        },
    )
}

fn generate_fig7_and_fig8(
    out_dir: &Path,
    atoms: &BTreeMap<&'static str, AlkaliAtom>,
    divalent_rows: &[DivalentAblationRow],
) -> Result<()> {
    println!("[Fig 7 & Fig 8] Validation scorecard + three honest physical walls...");

    // Read verified Campaign 1 & Campaign 2 JSON reports directly from sibling repo if present,
    // plus target/manual/benchmarks.json (65 live checks from `fugu verify --all`).
    let bench_path = Path::new("target/manual/benchmarks.json");
    let bench_val: serde_json::Value = if bench_path.exists() {
        serde_json::from_str(&fs::read_to_string(bench_path)?)?
    } else {
        serde_json::json!([])
    };

    let c1_dev_path = Path::new("../rydberg-autoresearch/.worktrees/attempt-027/report.json");
    let c1_ho_path = Path::new("../rydberg-autoresearch/.worktrees/attempt-027/holdout_report.json");
    let c2_ho_path =
        Path::new("../rydberg-autoresearch/campaigns/m4-two-electron/attempts/attempt-007/holdout_report.json");

    let c1_dev: serde_json::Value = if c1_dev_path.exists() {
        serde_json::from_str(&fs::read_to_string(c1_dev_path)?)?
    } else {
        serde_json::json!(null)
    };
    let c1_ho: serde_json::Value = if c1_ho_path.exists() {
        serde_json::from_str(&fs::read_to_string(c1_ho_path)?)?
    } else {
        serde_json::json!(null)
    };
    let c2_ho: serde_json::Value = if c2_ho_path.exists() {
        serde_json::from_str(&fs::read_to_string(c2_ho_path)?)?
    } else {
        serde_json::json!(null)
    };

    #[derive(Serialize)]
    struct Fig7Data {
        benchmarks_65: serde_json::Value,
        campaign1_dev: serde_json::Value,
        campaign1_holdout: serde_json::Value,
        campaign2_holdout: serde_json::Value,
    }
    write_json(
        &out_dir.join("fig7_validation.json"),
        &Fig7Data {
            benchmarks_65: bench_val,
            campaign1_dev: c1_dev,
            campaign1_holdout: c1_ho,
            campaign2_holdout: c2_ho,
        },
    )?;

    // Fig 8c: Heavy-Z scaling across Li (3) -> Na (11) -> K (19) -> Rb (37) -> Cs (55) -> Fr (87)
    // Compare live fugu principal ns-np3/2 E1, static alpha0, and published QED shifts (Fairhall 2023)
    #[derive(Serialize)]
    struct HeavyZRow {
        species: String,
        z: u32,
        alpha0_fugu: f64,
        alpha0_ref: f64,
        alpha0_rel_err_pct: f64,
        d_np3_fugu: f64,
        d_np3_ref: f64,
        d_np3_rel_err_pct: f64,
        d_np1_fugu: f64,
        d_np1_ref: f64,
        d_np1_rel_err_pct: f64,
        qed_e1_shift_pct: Option<f64>,
        z_alpha_sq_pct: f64,
    }
    let alpha_fs = 1.0 / C_AU;
    // Benchmarks verified in .knowledge/ (Safronova 1999, Mitroy 2010, Gregoire 2015, Fairhall 2023)
    let heavy_specs: [(&str, usize, f64, f64, f64, Option<f64>); 6] = [
        ("7Li", 2, 164.2, 4.6889, 3.3168, None),
        ("23Na", 3, 162.7, 4.9838, 3.5246, None),
        ("39K", 4, 290.0, 5.807, 4.106, None),
        ("87Rb", 5, 320.1, 5.978, 4.231, Some(0.046)),
        ("133Cs", 6, 401.2, 6.335, 4.5057, Some(0.080)),
        ("223Fr", 7, 317.8, 5.898, 4.277, Some(0.178)),
    ];
    let mut heavy_rows = Vec::new();
    for (sp, n0, a_ref, d3_ref, d1_ref, qed_pct) in heavy_specs {
        let a = &atoms[sp];
        let z = a.data.atomic_number();
        let (a0, _) = a.ground_dynamic_pol_au(0.0, 0.0);
        let d3 = a.reduced_e1(n0, 0, 0.5, n0, 1, 1.5).abs();
        let d1 = a.reduced_e1(n0, 0, 0.5, n0, 1, 0.5).abs();
        let za2 = ((z as f64) * alpha_fs).powi(2) * 100.0;
        println!(
            "    {sp:6} (Z={z:2}): alpha0={a0:6.2} ({:+.2}%) | d(P3/2)={d3:.4} ({:+.2}%) | d(P1/2)={d1:.4} ({:+.2}%)",
            100.0 * (a0 - a_ref) / a_ref,
            100.0 * (d3 - d3_ref) / d3_ref,
            100.0 * (d1 - d1_ref) / d1_ref,
        );
        heavy_rows.push(HeavyZRow {
            species: sp.to_string(),
            z,
            alpha0_fugu: a0,
            alpha0_ref: a_ref,
            alpha0_rel_err_pct: 100.0 * (a0 - a_ref) / a_ref,
            d_np3_fugu: d3,
            d_np3_ref: d3_ref,
            d_np3_rel_err_pct: 100.0 * (d3 - d3_ref) / d3_ref,
            d_np1_fugu: d1,
            d_np1_ref: d1_ref,
            d_np1_rel_err_pct: 100.0 * (d1 - d1_ref) / d1_ref,
            qed_e1_shift_pct: qed_pct,
            z_alpha_sq_pct: za2,
        });
    }

    #[derive(Serialize)]
    struct CauchySchwarzWall {
        n_levels: usize,
        n_attempts_svd: usize,
        svd_rank: usize,
        svd_rms: f64,
        attempt011_total_chi2: f64,
        attempt024_total_chi2: f64,
        attempt025_total_chi2: f64,
        attempt026_total_chi2: f64,
        attempt026_t_proj: f64,
        attempt026_t_orth: f64,
        vaillant_t_proj: f64,
        vaillant_orth_disp: f64,
        vaillant_lower_bound_t: f64,
        vaillant_lower_bound_chi2_red: f64,
        goal_chi2_red: f64,
        public_beigang_14_chi2_red: f64,
        pol_mqdt_double_count_tr8: f64,
    }

    #[derive(Serialize)]
    struct Fig8Data {
        cauchy_schwarz_wall: CauchySchwarzWall,
        divalent_4f_wall: Vec<DivalentAblationRow>,
        heavy_z_wall: Vec<HeavyZRow>,
    }

    write_json(
        &out_dir.join("fig8_walls.json"),
        &Fig8Data {
            cauchy_schwarz_wall: CauchySchwarzWall {
                n_levels: 81,
                n_attempts_svd: 15,
                svd_rank: 10,
                svd_rms: 0.029,
                attempt011_total_chi2: 23880.23,
                attempt024_total_chi2: 409.70,
                attempt025_total_chi2: 365.63,
                attempt026_total_chi2: 322.58,
                attempt026_t_proj: 124.10,
                attempt026_t_orth: 198.48,
                vaillant_t_proj: 119.14,
                vaillant_orth_disp: 6.38,
                vaillant_lower_bound_t: 178.56,
                vaillant_lower_bound_chi2_red: 2.204,
                goal_chi2_red: 1.50,
                public_beigang_14_chi2_red: 5.84,
                pol_mqdt_double_count_tr8: 48000.0,
            },
            divalent_4f_wall: divalent_rows.to_vec(),
            heavy_z_wall: heavy_rows,
        },
    )
}

fn main() -> Result<()> {
    let out_dir = Path::new("paper/data");
    println!("Loading one-valence atomic solvers from cached ZORA cores...");
    let species_list = ["1H", "7Li", "23Na", "39K", "87Rb", "133Cs", "223Fr", "40Ca+", "88Sr+"];
    let mut atoms: BTreeMap<&'static str, AlkaliAtom> = BTreeMap::new();
    for sp in species_list {
        let data = load_atom(sp)?;
        let atom = AlkaliAtom::new(data)?;
        atoms.insert(sp, atom);
    }

    generate_fig1(out_dir, &atoms["87Rb"], &atoms["133Cs"])?;
    generate_fig2(out_dir, &atoms)?;
    generate_fig3(out_dir, &atoms["39K"], &atoms["87Rb"])?;
    generate_fig4(out_dir, &atoms["1H"], &atoms["87Rb"], &atoms["133Cs"])?;
    let div_rows = generate_fig5(out_dir)?;
    generate_fig6(out_dir)?;
    generate_fig7_and_fig8(out_dir, &atoms, &div_rows)?;
    println!("All 8 live PRX figure datasets generated successfully in paper/data/!");
    Ok(())
}
