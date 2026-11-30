//! Production ab initio Tier-1 benchmark (zero empirical `lambda_l` scaling):
//! 4-component Shabaev DKB Dirac-Fock + two-parameter Fermi nucleus + static Breit +
//! Flambaum-Ginges QED radiative potential + 4c TDHF-RPA + all-order LCCSD.
//!
//! Benchmarks:
//! 1. Pure Coulomb LCCSD on Rb, Cs, Fr vs Safronova, Johnson & Derevianko (PRA 60, 4476, 1999) Tables V & IX.
//! 2. Full Tier-1 (Fermi + DCB + QED + LCCSD) on Li, Rb, Cs, Fr, Ca+, Sr+, Ba+, Ra+
//!    vs NIST ASD / Roberts et al. (2022) / CCSD(T) benchmarks.
//!
//! Run with:
//!   cargo run --release --example tier1_dcb_bench [single-species-filter]

use std::time::Instant;

use fugu::constants::HA_TO_CM;
use fugu::{run_tier1_monovalent, DcbConfig, DiracFockAtom, LccsdConfig};

struct SpecCase {
    name: &'static str,
    z: u32,
    mass_a: u32,
    z_net: u32,
    /// Experimental NIST removal energies (positive, cm^-1) for ground ns, np1/2, np3/2.
    expt_i_s: f64,
    expt_i_p1: f64,
    expt_i_p3: f64,
    /// Literature reference D1, D2 (e a0) and static alpha_0 (a0^3).
    ref_d1: f64,
    ref_d2: f64,
    ref_alpha0: f64,
    ref_label: &'static str,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let coulomb_only = args.iter().any(|a| a == "--coulomb");
    let filter = args.iter().find(|a| !a.starts_with("--")).cloned();
    let cases = [
        SpecCase {
            name: "7Li",
            z: 3,
            mass_a: 7,
            z_net: 1,
            expt_i_s: 43487.15,
            expt_i_p1: 28583.49,
            expt_i_p3: 28583.15,
            ref_d1: 3.317,
            ref_d2: 4.691,
            ref_alpha0: 164.11,
            ref_label: "Johnson 2008 / NIST",
        },
        SpecCase {
            name: "40Ca+",
            z: 20,
            mass_a: 40,
            z_net: 2,
            expt_i_s: 95751.87,
            expt_i_p1: 70560.35,
            expt_i_p3: 70337.46,
            ref_d1: 2.896,
            ref_d2: 4.096,
            ref_alpha0: 76.68,
            ref_label: "Roberts 2022 / RCC",
        },
        SpecCase {
            name: "87Rb",
            z: 37,
            mass_a: 87,
            z_net: 1,
            expt_i_s: 33690.81,
            expt_i_p1: 21111.86,
            expt_i_p3: 20874.26,
            ref_d1: 4.221,
            ref_d2: 5.956,
            ref_alpha0: 317.39,
            ref_label: "Safronova 1999 SD",
        },
        SpecCase {
            name: "88Sr+",
            z: 38,
            mass_a: 88,
            z_net: 2,
            expt_i_s: 88965.18,
            expt_i_p1: 65249.28,
            expt_i_p3: 64447.82,
            ref_d1: 3.073,
            ref_d2: 4.343,
            ref_alpha0: 88.29,
            ref_label: "Roberts 2022 / CCSD(T)",
        },
        SpecCase {
            name: "133Cs",
            z: 55,
            mass_a: 133,
            z_net: 1,
            expt_i_s: 31406.47,
            expt_i_p1: 20228.20,
            expt_i_p3: 19674.16,
            ref_d1: 4.478,
            ref_d2: 6.298,
            ref_alpha0: 399.3,
            ref_label: "Safronova 1999 SD",
        },
        SpecCase {
            name: "138Ba+",
            z: 56,
            mass_a: 138,
            z_net: 2,
            expt_i_s: 80686.30,
            expt_i_p1: 60424.74,
            expt_i_p3: 58733.88,
            ref_d1: 3.320,
            ref_d2: 4.687,
            ref_alpha0: 124.26,
            ref_label: "Roberts 2022 / CCSD(T)",
        },
        SpecCase {
            name: "223Fr",
            z: 87,
            mass_a: 223,
            z_net: 1,
            expt_i_s: 32848.87,
            expt_i_p1: 20611.46,
            expt_i_p3: 18924.89,
            ref_d1: 4.256,
            ref_d2: 5.851,
            ref_alpha0: 314.9,
            ref_label: "Safronova 1999 SD",
        },
        SpecCase {
            name: "226Ra+",
            z: 88,
            mass_a: 226,
            z_net: 2,
            expt_i_s: 81842.5,
            expt_i_p1: 60491.2,
            expt_i_p3: 55633.2,
            ref_d1: 3.234,
            ref_d2: 4.491,
            ref_alpha0: 104.54,
            ref_label: "Roberts 2022 / CCSD(T)",
        },
    ];

    println!("=== Tier-1 Ab Initio 4c DCB+QED+LCCSD Benchmark (zero lambda_l scaling) ===");
    println!(
        "{:<7} {:>8} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>6}",
        "Species",
        "I_s(SD)",
        "I_s(Exp)",
        "FS(SD)",
        "FS(Exp)",
        "D1(SD)",
        "D1(Ref)",
        "D2(SD)",
        "D2(Ref)",
        "a0(SD)",
        "a0(Ref)",
        "Time"
    );
    println!("{}", "-".repeat(100));

    for c in &cases {
        if let Some(ref f) = filter {
            if !c.name.eq_ignore_ascii_case(f) {
                continue;
            }
        }
        let t0 = Instant::now();
        let mut df_cfg = if coulomb_only {
            DcbConfig::coulomb_only(c.z, Some(c.mass_a), c.z_net)
        } else {
            DcbConfig::standard(c.z, Some(c.mass_a), c.z_net)
        };
        df_cfg.r_max = 45.0;
        df_cfg.n_spans = 32;
        df_cfg.order_k = 7;
        df_cfg.n_gauss = 9;
        df_cfg.l_max = 4;
        let df = DiracFockAtom::solve(df_cfg);
        let t_df = t0.elapsed().as_secs_f64();

        let lcc_cfg = LccsdConfig {
            l_max: 4,
            // Take the lowest 20 virtual orbitals per kappa (covering E = -0.2..+2e4 Ha,
            // stopping before the ultra-high-energy nuclear-surface splines E > 1e5 Ha).
            n_virt_per_kappa: 20,
            k_max: 8,
            kernel_rank_tol: 1.0e-10,
            max_iters: 30,
            tol: 1.0e-6,
            mixing: 0.65,
            core_min_energy_au: Some(-50.0),
        };
        let t1 = Instant::now();
        let sum = run_tier1_monovalent(&df, &lcc_cfg);
        let t_lcc = t1.elapsed().as_secs_f64();

        let i_s = -sum.e_s_sd_au * HA_TO_CM;
        let i_p1 = -sum.e_p1_sd_au * HA_TO_CM;
        let i_p3 = -sum.e_p3_sd_au * HA_TO_CM;
        let fs_sd = i_p1 - i_p3;
        let fs_expt = c.expt_i_p1 - c.expt_i_p3;
        let d1 = sum.d1.d_sd_au.abs();
        let d2 = sum.d2.d_sd_au.abs();

        println!(
            "{:<7} {:>8.1} {:>8.1} {:>7.2} {:>7.2} {:>7.4} {:>7.3} {:>7.4} {:>7.3} {:>7.2} {:>7.2} {:>5.1}s [DF={:.1}s SD={:.1}s {}]",
            c.name,
            i_s,
            c.expt_i_s,
            fs_sd,
            fs_expt,
            d1,
            c.ref_d1,
            d2,
            c.ref_d2,
            sum.alpha0_sd_au,
            c.ref_alpha0,
            t_df + t_lcc,
            t_df,
            t_lcc,
            c.ref_label,
        );
    }
}
