//! Convergence of stationary Dirac–Coulomb CCSD response in balanced MP2 FNO spaces.
//! Run `cargo test --release -p fugu --lib fno_cc_response -- --ignored --nocapture`.
//! `FUGU_RESPONSE_SPECIES=87Rb` selects one atom. `FUGU_RESPONSE_SPACE=2,3,all`
//! selects one (maximum l, retained radial orbitals per κ, outer core subshells).
//! The default is (1,1,1). Use `FUGU_RESPONSE_SPACE=grid` for the convergence
//! sequence. Set `FUGU_RESPONSE_DIMENSIONS_ONLY=1` to count core and attachment
//! configurations before attempting large active spaces. Set `FUGU_RESPONSE_CORE_ONLY=1`
//! to evaluate the ionic polarizability without allocating attachment matrices. The reported
//! `bytes_one_pair_of_blocks` is the storage for one fully dense core and EA
//! matrix pair. Matrix-free core solves have a different memory cost. Each
//! `CC_RESPONSE` line is an independent JSON record.

use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::{json, Value};

use super::{
    axial_rank_one_coefficient, AxialSpace, CoreResponse, E1Transition, PrincipalE1Doublet,
};
use crate::constants::{HA_TO_CM, HA_TO_GHZ, HA_TO_MHZ};
use crate::dcb::all_order::{
    outer_core_energy_cutoff, residual_converged, solve_ccsd_core, solve_ccsd_valence, LccsdConfig,
};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::fno::{build_fno_coulomb_space, FnoConfig};
use crate::dcb::hyperfine::benchmarks::{Isotope, ISOTOPES};
use crate::dcb::hyperfine::{a_mhz, m1_ccsd_blocks, reduced_m1_matrix, UniformBall};
use crate::dcb::tuneout_budget::measurements::{measurements, Measurement};
use crate::dcb::tuneout_budget::ExcitedHyperfine;

type Calc<T> = Result<T, String>;

pub(super) const TARGETS: [(i32, usize); 3] = [(-1, 0), (1, 0), (-2, 0)];
// Potassium's tune-out reference is the unresolved beam centroid. No potassium
// hyperfine A is in the eleven-level validation set.
pub(super) const POTASSIUM: Isotope = Isotope {
    species: "39K",
    z: 19,
    mass: 39,
    net_core_charge: 1,
    spin: 1.5,
    moment_nm: 0.3914662,
    levels: &[],
};

struct AlkaliReferences {
    core_alpha: f64,
    alpha: f64,
    d: [f64; 2],
    ratio: f64,
}

fn alkali_references(atom: &Isotope) -> Option<AlkaliReferences> {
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

#[derive(Clone, Copy)]
struct Space {
    l: usize,
    nfno: usize,
    core: Option<usize>,
}

impl Space {
    fn options() -> Vec<Self> {
        let spec = std::env::var("FUGU_RESPONSE_SPACE").unwrap_or_else(|_| "1,1,1".into());
        if spec != "grid" {
            let v: Vec<_> = spec.split(',').collect();
            assert_eq!(v.len(), 3, "expected l,nfno,outer_core_count or l,nfno,all");
            let l = v[0].parse().unwrap();
            let nfno = v[1].parse().unwrap();
            let core = (v[2] != "all").then(|| v[2].parse().unwrap());
            assert!(l >= 1 && nfno >= 1 && core != Some(0));
            return vec![Self { l, nfno, core }];
        }
        // The one-parameter steps distinguish angular, radial and core errors.
        [
            (1, 1, Some(1)),
            (1, 2, Some(1)),
            (2, 1, Some(1)),
            (1, 1, Some(2)),
            (1, 1, None),
            (2, 2, None),
            (3, 4, None),
            (4, 8, None),
        ]
        .map(|(l, nfno, core)| Self { l, nfno, core })
        .to_vec()
    }

    fn record(self, atom: &Isotope, row: Value) {
        let mut row = row;
        row["species"] = json!(atom.species);
        row["lmax"] = json!(self.l);
        row["nfno"] = json!(self.nfno);
        row["ncore"] = self.core.map_or_else(|| json!("all"), |c| json!(c));
        eprintln!("CC_RESPONSE {row}");
    }

    fn value(self, atom: &Isotope, name: &str, value: f64, reference: f64) {
        assert!(value.is_finite(), "{} {name} nonfinite", atom.species);
        self.record(
            atom,
            json!({"kind":"value", "observable":name,
            "value":value, "reference":reference, "relative_error":value/reference-1.0}),
        );
    }
}

pub(super) fn positioned_doublet(
    m: &Measurement,
    doublet: &PrincipalE1Doublet,
    a_mhz: [f64; 3],
    measured: bool,
) -> Calc<PrincipalE1Doublet> {
    let mut excitation = doublet.electronic().map(|p| p.gap);
    let mut constants = a_mhz.map(|a| a / HA_TO_MHZ);
    let mut quadrupole = [0.; 2]; // ab initio magnetic-dipole HFS only
    if measured {
        excitation = m.d_cm.map(|e| e / HA_TO_CM);
        constants[0] = m.ground_hfs_ghz / ((m.nuclear_spin + 0.5) * HA_TO_GHZ);
        constants[1..].copy_from_slice(&m.d_hfs_a_ghz.map(|a| a / HA_TO_GHZ));
        quadrupole = m.d_hfs_b_ghz.map(|b| b / HA_TO_GHZ);
    }
    let (shift, excited) = match m.f {
        None => (0., None),
        Some(f) => {
            let i = m.nuclear_spin;
            let f = f as f64;
            let shift = constants[0] * 0.5 * (f * (f + 1.) - i * (i + 1.) - 0.75);
            (
                shift,
                Some(ExcitedHyperfine {
                    nuclear_spin: i,
                    ground_f: f,
                    a_au: [constants[1], constants[2]],
                    b_au: quadrupole,
                }),
            )
        }
    };
    doublet.with_positions(excitation, shift, excited)
}

fn tuneout_rows(
    m: &Measurement,
    doublet: &PrincipalE1Doublet,
    alpha0: f64,
    a_mhz: [f64; 3],
    alpha: impl Fn(f64) -> Calc<f64>,
    grid: Space,
    atom: &Isotope,
) -> Calc<()> {
    for measured in [false, true] {
        let lines = positioned_doublet(m, doublet, a_mhz, measured)?;
        let root = lines.tune_out(alpha0, &alpha)?;
        let method = if measured { "measured_principal_positions" } else { "ab_initio" };
        grid.value(atom, &format!("tuneout_{method}_nm"), root.wavelength_nm, m.wavelength_nm);
        grid.record(
            atom,
            json!({"kind":"tuneout_root","method":method,
            "full_response_calls":root.full_response_calls,"alpha_residual_au":root.alpha_residual_au}),
        );
    }
    Ok(())
}

// Both parities at M=0 (core SD) or M=1/2 (EA 1p+2p1h). Count
// unordered spin-orbital pairs in each twice-M block without building Hbar.
fn dimensions(df: &DiracFockAtom, grid: Space) -> (usize, usize) {
    let cutoff = grid.core.and_then(|n| outer_core_energy_cutoff(df, n));
    let multiplet = |j: f64| {
        let j2 = (2. * j).round() as i32;
        (-j2..=j2).step_by(2)
    };
    let holes = df
        .core_orbitals
        .iter()
        .filter(|o| cutoff.is_none_or(|min| o.energy_au >= min))
        .flat_map(|o| multiplet(o.j))
        .collect::<Vec<_>>();
    let virtuals = df
        .spectrum
        .iter()
        .filter(|(kappa, _)| crate::dcb::bspline::l_from_kappa(**kappa) <= grid.l)
        .flat_map(|(k, spec)| {
            spec.iter().skip(df.n_core_by_kappa.get(k).copied().unwrap_or(0)).take(grid.nfno)
        })
        .flat_map(|o| multiplet(o.j))
        .collect::<Vec<_>>();
    let pairs = |m: &[i32]| {
        let mut counts = BTreeMap::<i32, usize>::new();
        for (i, &a) in m.iter().enumerate() {
            for b in &m[i + 1..] {
                *counts.entry(a + b).or_default() += 1;
            }
        }
        counts
    };
    let vv = pairs(&virtuals);
    let singles = holes.iter().map(|a| virtuals.iter().filter(|v| *v == a).count()).sum::<usize>();
    let doubles =
        pairs(&holes).into_iter().map(|(m, h)| h * vv.get(&m).copied().unwrap_or(0)).sum::<usize>();
    let ea = virtuals.iter().filter(|&&m| m == 1).count()
        + holes.iter().map(|h| vv.get(&(h + 1)).copied().unwrap_or(0)).sum::<usize>();
    (singles + doubles, ea)
}

pub(super) fn radial_config(atom: &Isotope, l: usize) -> DcbConfig {
    let mut cfg = DcbConfig::coulomb_only(atom.z, Some(atom.mass), atom.net_core_charge);
    cfg.r_max = 45.;
    cfg.n_spans = 36;
    cfg.l_max = l;
    cfg.order_k = 8.max(l + 3);
    cfg.n_gauss = cfg.order_k + 2;
    cfg
}

pub(super) fn fno_config(l: usize, nfno: usize, cutoff: Option<f64>) -> FnoConfig {
    FnoConfig {
        n_virt_full_per_kappa: 24.max(nfno),
        compute_fno_mp2_diagnostics: false,
        ..FnoConfig::for_valence_states(&TARGETS, l, nfno, cutoff)
    }
}

fn run(atom: &Isotope, df: &DiracFockAtom, grid: Space) -> Calc<()> {
    let start = Instant::now();
    let cutoff = grid.core.and_then(|n| outer_core_energy_cutoff(df, n));
    let cfg = LccsdConfig {
        l_max: grid.l,
        k_max: 2 * grid.l,
        n_virt_per_kappa: grid.nfno,
        core_min_energy_au: cutoff,
        max_iters: 160,
        tol: 1e-11,
        ..Default::default()
    };
    let fno = build_fno_coulomb_space(df, &fno_config(grid.l, grid.nfno, cutoff));
    let cs = &fno.cs_fno;
    grid.record(atom, json!({"kind":"fno_ready","seconds":start.elapsed().as_secs_f64()}));
    let cc = solve_ccsd_core(cs, &cfg);
    if !residual_converged(cc.core.final_residual, cfg.tol) {
        return Err(format!("closed-shell CCSD residual {:.3e}", cc.core.final_residual));
    }
    grid.record(
        atom,
        json!({"kind":"ccsd_ready","core_residual":cc.core.final_residual,
        "seconds":start.elapsed().as_secs_f64()}),
    );
    let backend = AxialSpace::new(cs, &cc)?;
    grid.record(
        atom,
        json!({"kind":"space","active_core_shells":cs.core_indices.len(),
        "total_core_shells":df.core_orbitals.len(), "virtual_shells":cs.virt_indices.len(),
        "n_core_amplitudes":backend.n_core_amplitudes(),"n_ea":backend.n_ea(),"wick_coefficients":backend.hbar.len(),
        "seconds_to_backend":start.elapsed().as_secs_f64()}),
    );
    let response = CoreResponse::new(&backend)?;
    let alkali = alkali_references(atom);
    let dipole = alkali.as_ref().map(|_| backend.tensor(&cs.z_e1, 1));
    if let (Some(r), Some(d)) = (&alkali, &dipole) {
        grid.value(
            atom,
            "alpha_ion_au",
            response.core_polarizability(&backend, d, 0.)?,
            r.core_alpha,
        );
    }
    if std::env::var("FUGU_RESPONSE_CORE_ONLY").as_deref() == Ok("1") {
        if alkali.is_none() {
            return Err("no ionic reference for this species".into());
        }
        grid.record(atom, json!({"kind":"core_complete","seconds":start.elapsed().as_secs_f64()}));
        return Ok(());
    }
    let m1 = reduced_m1_matrix(df, cs, UniformBall::from_nuclear_model(&df.cfg.nuclear));
    let magnetic = backend.tensor(&m1, 1);
    let mut states = Vec::new();
    let mut hfs = [0.; 3];
    for (i, (kappa, _)) in
        TARGETS.into_iter().enumerate().take(if alkali.is_some() { 3 } else { 1 })
    {
        let v = cs.lowest_valence_idx(kappa).ok_or("missing target orbital")?;
        let val = solve_ccsd_valence(cs, &cc, v, &cfg);
        if !residual_converged(val.final_residual, cfg.tol) {
            return Err(format!("κ={kappa} EA-CCSD residual {:.3e}", val.final_residual));
        }
        let state = backend.attachment(&response, &val)?;
        if let Some(&(level, _, reference)) = atom.levels.iter().find(|(_, k, _)| *k == kappa) {
            let j = cs.orbs[v].j;
            let convert = |reduced| a_mhz(reduced, j, atom.spin, atom.moment_nm);
            let moments = response.diagonal(&state, &magnetic);
            let relaxed = convert(moments.relaxed / axial_rank_one_coefficient(j, j));
            let pure = convert(moments.pure / axial_rank_one_coefficient(j, j));
            let linked = m1_ccsd_blocks(cs, &m1, &cc.core, &val, &val);
            for (name, value) in
                [("relaxed", relaxed), ("fixed_t", pure), ("25block", convert(linked.normalized))]
            {
                grid.value(atom, &format!("A_{level}_{name}_MHz"), value, reference);
            }
            hfs[i] = relaxed;
        }
        states.push(state);
    }
    drop(magnetic);
    if let (Some(r), Some(dipole)) = (alkali, dipole) {
        let mut fixed_t_strength = [0.; 2];
        let g = &states[0];
        let doublet = PrincipalE1Doublet::from_states(
            &backend,
            &response,
            g,
            [&states[1], &states[2]],
            &dipole,
        )?;
        let strength = doublet.reduced_line_strengths();
        for i in [0, 1] {
            let e = &states[i + 1];
            fixed_t_strength[i] =
                E1Transition::from_states(e, 0.5 + i as f64, g, 0.5, &dipole)?.magnitude().powi(2);
            grid.value(atom, &format!("D{}_on_shell_ea0", i + 1), strength[i].sqrt(), r.d[i]);
            grid.value(
                atom,
                &format!("D{}_fixed_t_ea0", i + 1),
                fixed_t_strength[i].sqrt(),
                r.d[i],
            );
        }
        grid.value(atom, "R", strength[1] / strength[0], r.ratio);
        grid.value(atom, "R_fixed_t", fixed_t_strength[1] / fixed_t_strength[0], r.ratio);
        let alpha = |w| response.polarizability(&backend, g, &dipole, w).map(|p| p.total);
        let alpha0 = alpha(0.)?;
        grid.value(atom, "alpha0_au", alpha0, r.alpha);
        let gaps = doublet.electronic().map(|p| p.gap);
        let residue = doublet.electronic().map(|p| p.residue);
        grid.record(atom, json!({"kind":"principal_poles", "gap_au":gaps, "q0_residue":residue}));
        if let Some(m) = measurements().into_iter().find(|m| m.species == atom.species) {
            let matched = doublet.with_positions(m.d_cm.map(|x| x / HA_TO_CM), 0., None)?;
            grid.value(
                atom,
                "alpha0_measured_principal_centroids_au",
                matched.replace_principal(alpha0, 0.),
                r.alpha,
            );
            tuneout_rows(&m, &doublet, alpha0, hfs, alpha, grid, atom)?;
        }
    }
    grid.record(atom, json!({"kind":"complete","seconds":start.elapsed().as_secs_f64()}));
    Ok(())
}

#[test]
#[ignore = "live FNO CCSD response benchmark across atoms, FNO rank, partial waves and core depth"]
fn fno_cc_response() {
    let grids = Space::options();
    let selected = std::env::var("FUGU_RESPONSE_SPECIES").ok();
    let mut atoms = ISOTOPES
        .iter()
        .chain([&POTASSIUM])
        .filter(|a| selected.as_ref().is_none_or(|s| *s == a.species))
        .filter(|a| {
            std::env::var("FUGU_RESPONSE_CORE_ONLY").as_deref() != Ok("1")
                || alkali_references(a).is_some()
        })
        .collect::<Vec<_>>();
    assert!(!atoms.is_empty(), "unknown FUGU_RESPONSE_SPECIES");
    atoms.sort_by_key(|a| a.z);
    let mut failures = Vec::new();
    for atom in atoms {
        let cfg = radial_config(atom, grids.iter().map(|g| g.l).max().unwrap());
        let df = DiracFockAtom::solve(cfg);
        assert!(df.scf_converged, "{} SCF residual {}", atom.species, df.scf_final_dv);
        let mut evaluated = Vec::new();
        for grid in &grids {
            let ncore = grid.core.unwrap_or(df.core_orbitals.len()).min(df.core_orbitals.len());
            let key = (grid.l, grid.nfno, ncore);
            if evaluated.contains(&key) {
                continue;
            }
            evaluated.push(key);
            let (nc, ne) = dimensions(&df, *grid);
            let bytes = 8u128 * ((nc + 1) as u128).pow(2) + 8u128 * (ne as u128).pow(2);
            grid.record(
                atom,
                json!({"kind":"start", "active_core_shells":ncore,
                "total_core_shells":df.core_orbitals.len(), "n_core_amplitudes":nc,
                "n_ea":ne, "bytes_one_pair_of_blocks":u64::try_from(bytes).unwrap_or(u64::MAX)}),
            );
            if std::env::var("FUGU_RESPONSE_DIMENSIONS_ONLY").as_deref() == Ok("1") {
                continue;
            }
            if let Err(err) = run(atom, &df, *grid) {
                grid.record(atom, json!({"kind":"failure","reason":err}));
                failures.push(format!("{} {key:?}: {err}", atom.species));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
