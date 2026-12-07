//! Fast (< 5 s) supplementary diagnostics for Figs. 2c, 3a, and 8c:
//! 1. Spectral convergence vs Gauss-Lobatto order p = 3..10 (1H energy & alpha0, 87Rb 1s core)
//! 2. Tune-out ablation omitting core polarizability (alpha_core = 0)
//! 3. Heavy-Z relativistic ZORA + Breit/QED fine-structure & Cooper-minimum wall (Li -> Fr)

#![allow(clippy::type_complexity)]

use std::fs;
use std::path::Path;

use anyhow::Result;
use nalgebra::DVector;
use serde::Serialize;

use fugu::atoms::load_atom;
use fugu::constants::{omega_au_to_wavelength_nm, C_AU, HA_TO_CM};
use fugu::core_df::{apply_rpa_dipole_to_vec, solve_frozen_core_rel_hf_znet};
use fugu::fedvr::FeDvr;
use fugu::fields::compute_lifetime;
use fugu::AlkaliAtom;

fn main() -> Result<()> {
    let out_dir = Path::new("paper/data");

    // 1. Fig 2c: Spectral convergence vs Gauss-Lobatto order p = 3..10 (reference p = 12 for 87Rb 1s)
    #[derive(Serialize)]
    struct SpectralConvRow {
        order_p: usize,
        n_nodes: usize,
        h1_e1s_rel_err: f64,
        h1_alpha0_rel_err: f64,
        rb_e1s_rel_err: f64,
    }
    let edges = FeDvr::graded_edges(55.0, 12, 10, 0.003, 6.0, 1.35);
    let grid_ref = FeDvr::new(edges.clone(), 12, true);
    let gk_ref = grid_ref.build_poisson_kernels(4);
    let (_, orbs_ref) = solve_frozen_core_rel_hf_znet(37, 1, &grid_ref, &gk_ref);
    let rb_e1s_ref = orbs_ref.iter().find(|o| o.n == 1 && o.l == 0).expect("1s ref").energy_au;

    let mut conv_rows = Vec::new();
    for p in 3usize..=10 {
        let grid = FeDvr::new(edges.clone(), p, true);
        let ng = grid.n();
        let mut h_s = grid.t_kin.clone();
        let mut h_p = grid.t_kin.clone();
        for i in 0..ng {
            let ri = grid.r[i];
            h_s[(i, i)] += -1.0 / ri;
            h_p[(i, i)] += -1.0 / ri + 1.0 / (ri * ri);
        }
        let eig = h_s.symmetric_eigen();
        let mut ord: Vec<usize> = (0..ng).collect();
        ord.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
        let e1s = eig.eigenvalues[ord[0]];
        let psi0 = eig.eigenvectors.column(ord[0]).into_owned();
        let rhs = DVector::from_fn(ng, |i, _| grid.r[i] * psi0[i]);
        let mut m_mat = h_p;
        for i in 0..ng {
            m_mat[(i, i)] -= e1s;
        }
        let x = m_mat.lu().solve(&rhs).unwrap();
        let alpha0_1h = (2.0 / 3.0) * rhs.dot(&x);

        let gk = grid.build_poisson_kernels(4);
        let (_, orbs) = solve_frozen_core_rel_hf_znet(37, 1, &grid, &gk);
        let rb_e1s = orbs.iter().find(|o| o.n == 1 && o.l == 0).unwrap().energy_au;

        let h_e_err = (e1s - (-0.5)).abs() / 0.5;
        let h_a_err = (alpha0_1h - 4.5).abs() / 4.5;
        let rb_e_err = (rb_e1s - rb_e1s_ref).abs() / rb_e1s_ref.abs();
        println!(
            "  p={p:2} (N={ng:3}): 1H E_1s err={h_e_err:.2e} alpha0 err={h_a_err:.2e} | 87Rb 1s={rb_e1s:.10} (ref={rb_e1s_ref:.10}, err={rb_e_err:.2e})"
        );
        conv_rows.push(SpectralConvRow {
            order_p: p,
            n_nodes: ng,
            h1_e1s_rel_err: h_e_err,
            h1_alpha0_rel_err: h_a_err,
            rb_e1s_rel_err: rb_e_err,
        });
    }
    fs::write(out_dir.join("fig2_spectral_conv.json"), serde_json::to_string_pretty(&conv_rows)?)?;

    // 2. Fig 3a: Tune-out ablation omitting core polarizability (alpha_core = 0)
    #[derive(Serialize)]
    struct NoCoreTuneOutRow {
        label: String,
        ref_nm: f64,
        full_nm: f64,
        no_core_nm: f64,
        no_core_ppm: f64,
        alpha_core_au: f64,
    }
    let k39 = AlkaliAtom::new(load_atom("39K")?)?;
    let rb87 = AlkaliAtom::new(load_atom("87Rb")?)?;
    let mut nocore_rows = Vec::new();
    for (atom, lbl, f_opt, ref_nm) in [
        (&k39, "39K 4S1/2", None, 768.971_f64),
        (&rb87, "87Rb F=1", Some(1.0), 790.01858),
        (&rb87, "87Rb F=2", Some(2.0), 790.032326),
    ] {
        let n_s = atom.data.n_base(0);
        let n_p = atom.data.n_base(1);
        let de_hfs = atom.ground_hfs_shift_au(f_opt);
        let e_s = atom.energy_au(n_s, 0, 0.5) + de_hfs;
        let w1 = (atom.energy_au(n_p, 1, 0.5) - e_s).abs();
        let w2 = (atom.energy_au(n_p, 1, 1.5) - e_s).abs();
        let (w_lo, w_hi) = if w1 < w2 { (w1, w2) } else { (w2, w1) };
        let mut a = w_lo + 0.03 * (w_hi - w_lo);
        let mut b = w_hi - 0.03 * (w_hi - w_lo);
        let eval_val = |w: f64| {
            let (tot, core) = atom.ground_dynamic_pol_au(w, de_hfs);
            tot - core
        };
        let mut fa = eval_val(a);
        for _ in 0..45 {
            let m = 0.5 * (a + b);
            let fm = eval_val(m);
            if fm.abs() < 1e-10 || (b - a).abs() < 1e-12 {
                a = m;
                b = m;
                break;
            }
            if fa * fm <= 0.0 {
                b = m;
            } else {
                a = m;
                fa = fm;
            }
        }
        let no_core_nm = omega_au_to_wavelength_nm(0.5 * (a + b));
        let full_res = atom.find_tune_out_nm(f_opt)?;
        let ppm = 1e6 * (no_core_nm - ref_nm) / ref_nm;
        println!(
            "  Tune-out {lbl:10}: full={:.6} nm | no_core={no_core_nm:.6} nm ({ppm:+.2} ppm, alpha_core={:.2} a0^3)",
            full_res.wavelength_nm, full_res.alpha_core_at_tuneout_au
        );
        nocore_rows.push(NoCoreTuneOutRow {
            label: lbl.to_string(),
            ref_nm,
            full_nm: full_res.wavelength_nm,
            no_core_nm,
            no_core_ppm: ppm,
            alpha_core_au: full_res.alpha_core_at_tuneout_au,
        });
    }
    fs::write(
        out_dir.join("fig3_nocore_tuneout.json"),
        serde_json::to_string_pretty(&nocore_rows)?,
    )?;

    // 3. Fig 8c: Uncalibrated ZORA Dirac-Fock fine-structure splitting error vs experiment across Li -> Fr
    //    AND Cooper-minimum (n+1)p dipole errors vs Fairhall 2023 / Herold 2012
    #[derive(Serialize)]
    struct ZoraFsRow {
        species: String,
        z: u32,
        n_val: usize,
        exp_fs_cm: f64,
        zora_df_fs_cm: f64,
        zora_df_fs_rel_err_pct: f64,
        cooper_label: Option<String>,
        cooper_fugu: Option<f64>,
        cooper_ref: Option<f64>,
        cooper_rel_err_pct: Option<f64>,
        cooper_qed_pct: Option<f64>,
        z_alpha_sq_pct: f64,
    }
    let alpha_fs = 1.0 / C_AU;
    // Experimental fine structure splittings E(np3/2) - E(np1/2) in cm^-1 (NIST ASD)
    // Cooper-minimum ns - (n+1)p3/2 references from Herold 2012 / Fairhall 2023 Table V
    let fs_specs: [(&str, usize, f64, Option<(&str, f64, f64)>); 6] = [
        ("7Li", 2, 0.3353, None),
        ("23Na", 3, 17.1963, None),
        ("39K", 4, 57.710, None),
        ("87Rb", 5, 237.595, Some(("Rb 5s-6p3/2", 0.5230, 0.29))),
        ("133Cs", 6, 554.039, Some(("Cs 6s-7p3/2", 0.5742, 0.45))),
        ("223Fr", 7, 1686.61, Some(("Fr 7s-8p3/2", 0.89, 0.36))),
    ];
    let mut fs_rows = Vec::new();
    for (sp, n_val, exp_fs, coop) in fs_specs {
        let atom = AlkaliAtom::new(load_atom(sp)?)?;
        let z = atom.data.atomic_number();
        let n_core_p = fugu::constants::core_shells_by_l_znet(z, 1, 1);
        let h_p1 = atom.build_df_channel_hamiltonian(1, 0.5);
        let h_p3 = atom.build_df_channel_hamiltonian(1, 1.5);
        let mut e1: Vec<f64> = h_p1.symmetric_eigen().eigenvalues.iter().copied().collect();
        let mut e3: Vec<f64> = h_p3.symmetric_eigen().eigenvalues.iter().copied().collect();
        e1.sort_by(|a, b| a.total_cmp(b));
        e3.sort_by(|a, b| a.total_cmp(b));
        let zora_fs = (e3[n_core_p] - e1[n_core_p]) * HA_TO_CM;
        let fs_err_pct = 100.0 * (zora_fs - exp_fs) / exp_fs;

        let (c_lbl, c_got, c_ref, c_err, c_qed) = if let Some((lbl, r_val, q_pct)) = coop {
            let d = atom.reduced_e1(n_val, 0, 0.5, n_val + 1, 1, 1.5).abs();
            (
                Some(lbl.to_string()),
                Some(d),
                Some(r_val),
                Some(100.0 * (d - r_val) / r_val),
                Some(q_pct),
            )
        } else {
            (None, None, None, None, None)
        };
        let za2 = ((z as f64) * alpha_fs).powi(2) * 100.0;
        println!(
            "  {sp:6} (Z={z:2}): FS exp={exp_fs:7.2} ZORA-DF={zora_fs:7.2} ({fs_err_pct:+.1}%) | Cooper={c_got:?} vs {c_ref:?} ({c_err:?}%)"
        );
        fs_rows.push(ZoraFsRow {
            species: sp.to_string(),
            z,
            n_val,
            exp_fs_cm: exp_fs,
            zora_df_fs_cm: zora_fs,
            zora_df_fs_rel_err_pct: fs_err_pct,
            cooper_label: c_lbl,
            cooper_fugu: c_got,
            cooper_ref: c_ref,
            cooper_rel_err_pct: c_err,
            cooper_qed_pct: c_qed,
            z_alpha_sq_pct: za2,
        });
    }
    fs::write(out_dir.join("fig8_zora_fs_wall.json"), serde_json::to_string_pretty(&fs_rows)?)?;

    // 4. Fig 2 inset: 87Rb 5S1/2 - 6P3/2 Cooper-minimum radial dipole integrand
    //    (bare Brueckner radial operator vs full exchange TDHF-RPA dressed dipole)
    #[derive(Serialize)]
    struct CooperIntegrandData {
        r_au: Vec<f64>,
        u_5s: Vec<f64>,
        u_6p3: Vec<f64>,
        integrand_bare: Vec<f64>,
        integrand_rpa: Vec<f64>,
        cum_bare: Vec<f64>,
        cum_rpa: Vec<f64>,
        d_brueckner_bare: f64,
        d_full_rpa: f64,
        d_ref: f64,
    }
    let psi_5s = rb87.low_orbital_dvr(0, 0.5, 4).expect("Rb 5s");
    let psi_6p = rb87.low_orbital_dvr(1, 1.5, 4).expect("Rb 6p3/2");
    // Angular reduced factor <1,3/2 || C^(1) || 0,1/2> = -sqrt(4/3) = -1.154700538
    let ang_c1 = -(4.0_f64 / 3.0).sqrt();
    let d_rpa_vec = apply_rpa_dipole_to_vec(
        1,
        1.5,
        0,
        0.5,
        &psi_5s,
        &rb87.grid,
        &rb87.g_k,
        &rb87.core.orbitals,
        &rb87.core.dv_rpa_0,
        &rb87.core.rpa_u_0,
    );
    // Align overall sign so total Brueckner integral is positive (standard convention)
    let raw_bare: f64 =
        (0..rb87.grid.n()).map(|i| psi_6p[i] * ang_c1 * rb87.grid.r[i] * psi_5s[i]).sum();
    let sign = if raw_bare >= 0.0 { 1.0 } else { -1.0 };
    let mut r_au = Vec::new();
    let mut u_5s = Vec::new();
    let mut u_6p3 = Vec::new();
    let mut integrand_bare = Vec::new();
    let mut integrand_rpa = Vec::new();
    let mut cum_bare = Vec::new();
    let mut cum_rpa = Vec::new();
    let mut acc_b = 0.0;
    let mut acc_r = 0.0;
    for i in 0..rb87.grid.n() {
        let ri = rb87.grid.r[i];
        let wi = rb87.grid.w[i];
        let sqw = wi.sqrt();
        let u5 = psi_5s[i] / sqw;
        let u6 = psi_6p[i] / sqw;
        let term_b = sign * psi_6p[i] * ang_c1 * ri * psi_5s[i];
        let term_r = sign * psi_6p[i] * d_rpa_vec[i];
        acc_b += term_b;
        acc_r += term_r;
        if ri <= 35.0 {
            r_au.push(ri);
            u_5s.push(u5);
            u_6p3.push(u6);
            integrand_bare.push(term_b / wi);
            integrand_rpa.push(term_r / wi);
            cum_bare.push(acc_b);
            cum_rpa.push(acc_r);
        }
    }
    println!(
        "  Cooper 87Rb 5S-6P3/2: Brueckner={:.4} vs FullRPA={:.4} (Herold 2012 ref 0.5230(8))",
        acc_b.abs(),
        acc_r.abs()
    );
    let coop_data = CooperIntegrandData {
        r_au,
        u_5s,
        u_6p3,
        integrand_bare,
        integrand_rpa,
        cum_bare,
        cum_rpa,
        d_brueckner_bare: acc_b.abs(),
        d_full_rpa: acc_r.abs(),
        d_ref: 0.5230,
    };
    fs::write(
        out_dir.join("fig2_cooper_integrand.json"),
        serde_json::to_string_pretty(&coop_data)?,
    )?;

    // 5. Fig 4b experimental Rydberg lifetime anchor: Branden et al. (2010, J. Phys. B 43, 015002, Table 2)
    //    All 18 consecutive 85Rb nS_1/2 measurements (n = 28..45) at 300 K using the 85Rb isotope.
    #[derive(Serialize)]
    struct BrandenRow {
        n: usize,
        tau300_expt_us: f64,
        tau300_expt_unc_us: f64,
        tau300_fugu_us: f64,
        tau0_fugu_us: f64,
        rel_err_pct: f64,
        z_score: f64,
    }
    let rb85 = AlkaliAtom::new_with_cache(load_atom("85Rb")?, None)?;
    let branden_specs: [(usize, f64, f64); 18] = [
        (28, 15.2, 0.7),
        (29, 14.9, 0.8),
        (30, 18.9, 0.8),
        (31, 17.9, 0.8),
        (32, 18.1, 0.5),
        (33, 20.1, 0.8),
        (34, 23.8, 1.7),
        (35, 24.4, 1.0),
        (36, 25.7, 1.4),
        (37, 26.8, 1.0),
        (38, 28.6, 1.1),
        (39, 34.3, 1.5),
        (40, 34.2, 0.9),
        (41, 38.1, 2.1),
        (42, 40.9, 1.2),
        (43, 40.1, 1.6),
        (44, 47.0, 1.7),
        (45, 50.8, 2.4),
    ];
    let mut branden_rows = Vec::new();
    for (n, expt, unc) in branden_specs {
        let lt = compute_lifetime(&rb85, n, 0, 0.5, 300.0);
        let t300 = lt.tau_total_us;
        let t0 = lt.tau_radiative_us;
        let rel = 100.0 * (t300 - expt) / expt;
        let z = (t300 - expt) / unc;
        println!(
            "  Branden 2010 85Rb {n}S 300K: fugu={t300:5.2} us vs expt={expt:5.2}({:.1}) us ({rel:+.1}%, z={z:+.2} sigma)",
            unc
        );
        branden_rows.push(BrandenRow {
            n,
            tau300_expt_us: expt,
            tau300_expt_unc_us: unc,
            tau300_fugu_us: t300,
            tau0_fugu_us: t0,
            rel_err_pct: rel,
            z_score: z,
        });
    }
    fs::write(
        out_dir.join("fig4_branden_expt.json"),
        serde_json::to_string_pretty(&branden_rows)?,
    )?;

    println!("Wrote supplementary datasets for Figs. 2c, 2-inset, 3a, 4b-expt, 8c!");
    Ok(())
}
