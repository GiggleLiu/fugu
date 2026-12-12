//! One balanced-FNO isotope and basis per invocation. Set FUGU_RESPONSE_SPECIES
//! and FUGU_RESPONSE_SPACE=l,nfno,all. Every timing includes the preceding stages.
//! Set FUGU_EA_TIMING and build with `--features benchmark-timing` to report
//! individual contraction timings.

#[path = "../tests/data/hyperfine_isotopes.rs"]
mod hyperfine_isotopes;
// The response point reads only the measured zero and its ground F.
#[allow(dead_code)]
#[path = "../tests/data/tuneout_measurements.rs"]
mod tuneout_measurements;

use anyhow::{ensure, Context, Result};
use fugu::dcb::all_order::{
    outer_core_energy_cutoff, residual_converged, solve_ccsd_core, solve_ccsd_valence, LccsdConfig,
};
use fugu::dcb::cc::ea::{EaElectric, EaHamiltonian, EaRankOne};
use fugu::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use fugu::dcb::fno::{build_fno_coulomb_space, FnoConfig};
use fugu::dcb::hyperfine::{a_mhz, reduced_m1_matrix, UniformBall};
use hyperfine_isotopes::{Isotope, ISOTOPES};
use serde_json::{json, Value};
use std::time::Instant;

pub const TARGETS: [(i32, usize); 3] = [(-1, 0), (1, 0), (-2, 0)];
// Potassium's tune-out reference is the unresolved beam centroid. No potassium
// hyperfine A is in the eleven-level validation set.
pub const POTASSIUM: Isotope = Isotope {
    species: "39K",
    z: 19,
    mass: 39,
    net_core_charge: 1,
    spin: 1.5,
    moment_nm: 0.3914662,
    levels: &[],
};

pub struct AlkaliReferences {
    pub core_alpha: f64,
    pub alpha: f64,
    pub d: [f64; 2],
    pub ratio: f64,
}

pub fn alkali_references(atom: &Isotope) -> Option<AlkaliReferences> {
    // D1, D2 and alpha are the fixed monovalent rows in tests/dcb_ccsdpt_and_bloch.rs,
    // tests/phase5_frozen_gate.rs and benchmarks/precision_rows.json. Li/Na ratio
    // references follow Gregoire et al., Atoms 4, 21 (2016), K PRA 95, 052507 (2017),
    // Rb Leonard et al. erratum PRA 95, 059901 (2017), Cs Ratkata PRA 104, 052813 (2021).
    // Li+ 0.1923 is the adopted core value in arXiv:1709.10488, Table SI,
    // also used in atoms/7Li.json. For Na+ see Freeman & Kleppner,
    // PRA 14, 1614 (1976), K Peper et al., PRA 100, 012501 (2019), Table V.
    // Rb 9.076 is Johnson, Kolb & Huang's RRPA value, At. Data Nucl. Data Tables
    // 28, 333 (1983). Berl et al., PRA 102, 062818 (2020) measured 9.116(9).
    // Cs 15.729(18) is Allinson et al., PRA 111, 062802 (2025).
    let (core_alpha, alpha, d, ratio) = match atom.z {
        3 => (0.1923, 164.2, [3.317, 4.691], 2.0000),
        11 => (1.0015, 162.7, [3.5246, 4.9838], 1.9994),
        19 => (5.49, 290.6, [4.106, 5.807], 1.9977),
        37 => (9.076, 319.8, [4.232, 5.978], 1.99217),
        55 => (15.729, 400.8, [4.505, 6.335], 1.9808),
        _ => return None,
    };
    Some(AlkaliReferences { core_alpha, alpha, d, ratio })
}

pub fn radial_config(atom: &Isotope, l: usize) -> DcbConfig {
    let mut cfg = DcbConfig::coulomb_only(atom.z, Some(atom.mass), atom.net_core_charge);
    cfg.r_max = 45.;
    cfg.n_spans = 36;
    cfg.l_max = l;
    cfg.order_k = 8.max(l + 3);
    cfg.n_gauss = cfg.order_k + 2;
    cfg
}

pub fn fno_config(l: usize, nfno: usize, cutoff: Option<f64>) -> FnoConfig {
    FnoConfig {
        n_virt_full_per_kappa: 24.max(nfno),
        compute_fno_mp2_diagnostics: false,
        ..FnoConfig::for_valence_states(&TARGETS, l, nfno, cutoff)
    }
}

fn radial_ea_response_point() -> Result<()> {
    let start = Instant::now();
    let species = std::env::var("FUGU_RESPONSE_SPECIES").unwrap_or_else(|_| "7Li".into());
    let atom = ISOTOPES
        .iter()
        .chain([&POTASSIUM])
        .find(|a| a.species == species)
        .context("unknown isotope")?;
    let space = std::env::var("FUGU_RESPONSE_SPACE").unwrap_or_else(|_| "1,2,all".into());
    let fields: Vec<_> = space.split(',').collect();
    ensure!(fields.len() == 3, "expected l,nfno,outer_core or l,nfno,all");
    let l = fields[0].parse::<usize>()?;
    let nfno = fields[1].parse::<usize>()?;
    let ncore = (fields[2] != "all").then(|| fields[2].parse::<usize>()).transpose()?;
    ensure!(l >= 1 && nfno >= 1 && ncore != Some(0), "invalid FNO parameters");
    let record = |stage: &str, mut row: Value| {
        row["stage"] = json!(stage);
        row["species"] = json!(atom.species);
        row["space"] = json!(space);
        row["seconds"] = json!(start.elapsed().as_secs_f64());
        eprintln!("RADIAL_EA {row}");
    };
    record("start", json!({}));
    let df = DiracFockAtom::solve(radial_config(atom, l));
    ensure!(df.scf_converged, "DF residual {:e}", df.scf_final_dv);
    record("df", json!({"residual":df.scf_final_dv}));
    let cutoff = ncore.and_then(|n| outer_core_energy_cutoff(&df, n));
    let cfg = LccsdConfig {
        l_max: l,
        k_max: 2 * l,
        n_virt_per_kappa: nfno,
        core_min_energy_au: cutoff,
        max_iters: 160,
        tol: 1e-11,
        ..Default::default()
    };
    let fno = build_fno_coulomb_space(&df, &fno_config(l, nfno, cutoff));
    let cs = &fno.cs_fno;
    let subshells: Vec<_> =
        cs.core_indices.iter().map(|&i| (cs.orbs[i].n, cs.orbs[i].kappa)).collect();
    record(
        "fno",
        json!({"active_core":cs.core_indices.len(), "subshells_n_kappa":subshells,"virtual":cs.virt_indices.len()}),
    );
    let cc = solve_ccsd_core(cs, &cfg);
    record("ccsd", json!({"residual":cc.core.final_residual}));
    ensure!(cc.is_converged(), "CCSD residual {:e}", cc.core.final_residual);
    let ground = EaHamiltonian::new(cs, &cc, -1)?;
    record("ea_sector", json!({"kappa":-1,"dimension":ground.dimension()}));
    let mut sectors = vec![ground];
    // The potassium, rubidium and caesium rows include the principal doublet.
    let optics =
        tuneout_measurements::measurements().into_iter().find(|m| m.species == atom.species);
    if optics.is_some() {
        for kappa in [1, -2] {
            let sector = sectors[0].with_symmetry(kappa)?;
            record("ea_sector", json!({"kappa":kappa,"dimension":sector.dimension()}));
            sectors.push(sector);
        }
    }
    let mut roots = Vec::new();
    for sector in &sectors {
        let k = sector.kappa;
        let v = cs.lowest_valence_idx(k).context("missing target orbital")?;
        let val = solve_ccsd_valence(cs, &cc, v, &cfg);
        ensure!(
            residual_converged(val.final_residual, cfg.tol),
            "EA valence residual {:e}",
            val.final_residual
        );
        let left_start = Instant::now();
        let root = sector.root(&val)?;
        let left_seconds = left_start.elapsed().as_secs_f64();
        record(
            "ea_root",
            json!({"kappa":k,"energy_Ha":root.energy,"left_seconds":left_seconds,
            "left_residual":root.residual,"right_residual":root.right_residual}),
        );
        let t = Instant::now();
        std::hint::black_box(sector.apply(&root.right));
        let right_seconds = t.elapsed().as_secs_f64();
        let t = Instant::now();
        std::hint::black_box(sector.apply_transpose(&root.left));
        record(
            "ea_actions",
            json!({"kappa":k,"dimension":sector.dimension(),
            "right_seconds":right_seconds,"transpose_seconds":t.elapsed().as_secs_f64()}),
        );
        roots.push(root);
    }
    let value = |name: &str, computed: f64, reference: f64| {
        record(
            "value",
            json!({"observable":name,"value":computed,"reference":reference,
            "difference":computed-reference,"relative_error":computed/reference-1.}),
        );
    };
    let m1 = reduced_m1_matrix(&df, cs, UniformBall::from_nuclear_model(&df.cfg.nuclear));
    for (sector, root) in sectors.iter().zip(&roots) {
        if let Some(&(label, k, reference)) =
            atom.levels.iter().find(|(_, k, _)| *k == sector.kappa)
        {
            let fixed = EaRankOne::new(sector, sector, &m1)?.moment(&root.left, &root.right);
            let j = fugu::dcb::bspline::j_from_kappa(k);
            value(
                &format!("A_{label}_fixed_MHz"),
                a_mhz(fixed, j, atom.spin, atom.moment_nm),
                reference,
            );
        }
    }
    if optics.is_some() {
        let reference = alkali_references(atom).context("missing principal dipole reference")?;
        let mut strength = [0.; 2];
        for (p, line) in strength.iter_mut().enumerate() {
            let upper = p + 1;
            let up = EaRankOne::new(&sectors[upper], &sectors[0], &cs.z_e1)?
                .moment(&roots[upper].left, &roots[0].right);
            let down = EaRankOne::new(&sectors[0], &sectors[upper], &cs.z_e1)?
                .moment(&roots[0].left, &roots[upper].right);
            *line = (up * down).abs();
            value(&format!("D{}_fixed_ea0", upper), line.sqrt(), reference.d[p]);
        }
        value("R_fixed", strength[1] / strength[0], reference.ratio);
    }
    for (sector, root) in sectors.iter().zip(&roots) {
        if let Some(&(label, k, reference)) =
            atom.levels.iter().find(|(_, k, _)| *k == sector.kappa)
        {
            let moment = sector.relaxed_m1(root, &m1)?;
            let j = fugu::dcb::bspline::j_from_kappa(k);
            value(
                &format!("A_{label}_relaxed_MHz"),
                a_mhz(moment.relaxed, j, atom.spin, atom.moment_nm),
                reference,
            );
        }
    }
    if let Some(m) = optics {
        let reference = alkali_references(atom).context("missing alkali response reference")?;
        let electric = EaElectric::new(&sectors[0], &roots[0])?;
        record("electric", json!({}));
        let alpha = electric.polarizability(0.)?;
        value("alpha0_core_au", alpha.core, reference.core_alpha);
        value("alpha0_total_au", alpha.total, reference.alpha);
        let gaps = [roots[1].energy - roots[0].energy, roots[2].energy - roots[0].energy];
        let zero = electric.tune_out(gaps)?;
        value("tuneout_electronic_nm", zero.wavelength_nm, m.wavelength_nm);
        record(
            "tuneout",
            json!({"principal_gaps_Ha":gaps, "alpha_residual_au":zero.alpha_residual_au,
            "full_response_calls":zero.full_response_calls, "experiment_ground_F":m.f}),
        );
    }
    record("complete", json!({}));
    Ok(())
}

fn radial_ea_hyperfine_point() -> Result<()> {
    use fugu::dcb::bspline::j_from_kappa;
    use fugu::dcb::hyperfine::{b_mhz, reduced_e2_hfs_matrix};

    let start = Instant::now();
    let species = std::env::var("FUGU_RESPONSE_SPECIES").unwrap_or_else(|_| "23Na".into());
    let atom = ISOTOPES
        .iter()
        .chain([&POTASSIUM])
        .find(|a| a.species == species)
        .context("unknown isotope")?;
    // Na: Yei et al., PRA 48, 1909 (1993). K: Falke et al., PRA 74, 032503
    // (2006). Ca+: Silverans et al., Z. Phys. D 18, 351 (1991).
    // Q in barns follows Stone's nuclear moment compilation entries.
    let (kappa, a_reference, quadrupole) = match species.as_str() {
        "23Na" => (-2, 18.534, Some((0.104, 2.724))),
        "39K" => (-2, 6.093, Some((0.0585, 2.786))),
        "43Ca+" => (-2, -31.9, Some((-0.0408, -6.7))),
        "87Sr+" => (-1, -1000.474, None),
        _ => anyhow::bail!("no hyperfine benchmark reference for {species}"),
    };
    let l = 2;
    let nfno = 3;
    // Include the outer p doublet. With the same small active space, each
    // point exercises 4p3h and fits an individual timed invocation.
    eprintln!("EA_HFS {species} start l={l} nfno={nfno} outer_core=2");
    let df = DiracFockAtom::solve(radial_config(atom, l));
    ensure!(df.scf_converged, "DF residual {:e}", df.scf_final_dv);
    let cutoff = outer_core_energy_cutoff(&df, 2);
    let fno = build_fno_coulomb_space(&df, &fno_config(l, nfno, cutoff));
    let cs = &fno.cs_fno;
    let cfg = LccsdConfig {
        l_max: l,
        k_max: 2 * l,
        n_virt_per_kappa: nfno,
        core_min_energy_au: cutoff,
        max_iters: 160,
        tol: 1e-11,
        ..Default::default()
    };
    let cc = solve_ccsd_core(cs, &cfg);
    ensure!(cc.is_converged(), "CCSD residual {:e}", cc.core.final_residual);
    let sector = EaHamiltonian::new(cs, &cc, kappa)?;
    let val =
        solve_ccsd_valence(cs, &cc, cs.lowest_valence_idx(kappa).context("missing target")?, &cfg);
    ensure!(
        residual_converged(val.final_residual, cfg.tol),
        "EA residual {:e}",
        val.final_residual
    );
    let root = sector.root(&val)?;
    let j = j_from_kappa(kappa);
    let m1 = reduced_m1_matrix(&df, cs, UniformBall::from_nuclear_model(&df.cfg.nuclear));
    let a = sector.relaxed_m1(&root, &m1)?;
    let a_value = |x| a_mhz(x, j, atom.spin, atom.moment_nm);
    eprintln!(
        "EA_HFS {species} A_MHz fixed={:.9} relaxed={:.9} experiment={a_reference}",
        a_value(a.fixed),
        a_value(a.relaxed)
    );
    if let Some((q, b_reference)) = quadrupole {
        let e2 = reduced_e2_hfs_matrix(
            &df,
            cs,
            UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear),
        );
        let b = sector.relaxed_e2(&root, &e2)?;
        eprintln!(
            "EA_HFS {species} B_MHz fixed={:.9} relaxed={:.9} experiment={b_reference}",
            b_mhz(j, q, b.fixed),
            b_mhz(j, q, b.relaxed)
        );
    }
    eprintln!("EA_HFS {species} total_seconds={:.6}", start.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> Result<()> {
    match std::env::args().skip(1).find(|arg| arg != "--bench").as_deref() {
        None | Some("radial_ea_response_point") => radial_ea_response_point(),
        Some("radial_ea_hyperfine_point") => radial_ea_hyperfine_point(),
        Some(point) => anyhow::bail!("unknown radial EA benchmark point {point}"),
    }
}
