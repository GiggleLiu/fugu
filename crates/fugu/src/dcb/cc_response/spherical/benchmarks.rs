//! One balanced-FNO point per invocation, for timing and convergence studies.
//! Select the isotope with `FUGU_RESPONSE_SPECIES` and its `l,nfno,outer_core`
//! with `FUGU_RESPONSE_SPACE`. Use `all` for every occupied subshell.
//! `FUGU_RESPONSE_CORE_ONLY=1` stops after the ionic polarizability.
//! Example: `FUGU_RESPONSE_SPECIES=87Rb FUGU_RESPONSE_SPACE=2,4,1 cargo test
//! --release -p fugu --lib spherical_cc_response_point -- --ignored --nocapture`.

use std::time::Instant;

use super::{SphericalSpace, TensorJacobian};
use crate::dcb::all_order::{
    outer_core_energy_cutoff, residual_converged, solve_ccsd_core, solve_ccsd_valence, LccsdConfig,
};
use crate::dcb::cc_response::benchmarks::{
    fno_config, positioned_doublet, radial_config, POTASSIUM,
};
use crate::dcb::cc_response::{axial_rank_one_coefficient, E1Transition, PrincipalE1Doublet};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::dcb::fno::build_fno_coulomb_space;
use crate::dcb::hyperfine::benchmarks::{Isotope, ISOTOPES};
use crate::dcb::hyperfine::{a_mhz, reduced_m1_matrix, UniformBall};
use crate::dcb::tuneout_budget::measurements::measurements;
use serde_json::{json, Value};

struct AlkaliReferences {
    core_alpha: f64,
    alpha: f64,
    d: [f64; 2],
    ratio: f64,
}

fn alkali_references(atom: &Isotope) -> Option<AlkaliReferences> {
    // Same reference rows as cc_response/benchmarks.rs. Neutral α and D are
    // from precision_rows.json and the frozen phase5 and dcb_ccsdpt tests.
    // For R the sources are Gregoire (Atoms 4, 21), PRA 95, 052507 and
    // 059901, and PRA 104, 052813. Ionic α sources in sequence: arXiv:1709.10488
    // Table SI, PRA 14, 1614, PRA 100, 012501, ADNDT 28, 333 (RRPA),
    // and PRA 111, 062802.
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

struct Point {
    atom: &'static Isotope,
    l: usize,
    nfno: usize,
    outer_core: Option<usize>,
    start: Instant,
}

impl Point {
    fn selected() -> Result<Self, String> {
        let species = std::env::var("FUGU_RESPONSE_SPECIES").unwrap_or_else(|_| "7Li".into());
        let atom = ISOTOPES
            .iter()
            .chain([&POTASSIUM])
            .find(|a| a.species == species)
            .ok_or_else(|| format!("unknown isotope {species}"))?;
        let space = std::env::var("FUGU_RESPONSE_SPACE").unwrap_or_else(|_| "1,1,1".into());
        let fields: Vec<_> = space.split(',').collect();
        let [l, nfno, core] = fields.as_slice() else {
            return Err("expected exactly one l,nfno,outer_core point".into());
        };
        let positive = |text: &str| {
            text.parse::<usize>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("expected positive integer, got {text}"))
        };
        Ok(Self {
            atom,
            l: positive(l)?,
            nfno: positive(nfno)?,
            outer_core: if *core == "all" { None } else { Some(positive(core)?) },
            start: Instant::now(),
        })
    }

    fn record(&self, mut row: Value) {
        row["species"] = json!(self.atom.species);
        row["lmax"] = json!(self.l);
        row["nfno"] = json!(self.nfno);
        row["ncore"] = self.outer_core.map_or_else(|| json!("all"), |n| json!(n));
        row["seconds"] = json!(self.start.elapsed().as_secs_f64());
        eprintln!("SPHERICAL_CC_RESPONSE {row}");
    }

    fn value(&self, name: &str, value: f64, reference: f64) {
        assert!(value.is_finite(), "{} {name} nonfinite", self.atom.species);
        self.record(json!({"observable":name, "value":value, "reference":reference,
            "difference":value-reference, "relative_error":value/reference-1.}));
    }

    fn run(&self) -> Result<(), String> {
        let atom = self.atom;
        self.record(json!({"stage":"start"}));
        let df = DiracFockAtom::solve(radial_config(atom, self.l));
        if !df.scf_converged {
            return Err(format!("DF residual {}", df.scf_final_dv));
        }
        let cutoff = self.outer_core.and_then(|n| outer_core_energy_cutoff(&df, n));
        let cfg = LccsdConfig {
            l_max: self.l,
            k_max: 2 * self.l,
            n_virt_per_kappa: self.nfno,
            core_min_energy_au: cutoff,
            max_iters: 160,
            tol: 1e-11,
            ..Default::default()
        };
        self.record(json!({"stage":"df_ready"}));
        let fno = build_fno_coulomb_space(&df, &fno_config(self.l, self.nfno, cutoff));
        let cs = &fno.cs_fno;
        self.record(json!({"stage":"fno_ready","active_core_shells":cs.core_indices.len(),
            "total_core_shells":df.core_orbitals.len(),"virtual_shells":cs.virt_indices.len()}));
        let cc = solve_ccsd_core(cs, &cfg);
        if !residual_converged(cc.core.final_residual, cfg.tol) {
            return Err(format!("CCSD residual {}", cc.core.final_residual));
        }
        self.record(json!({"stage":"ccsd_ready","residual":cc.core.final_residual}));
        let references = alkali_references(atom);
        if std::env::var("FUGU_RESPONSE_CORE_ONLY").as_deref() == Ok("1") {
            let reference = references.ok_or("no ionic reference")?;
            let start = Instant::now();
            let core_alpha = SphericalSpace::static_core_polarizability(cs, &cc)?;
            self.value("alpha_ion_au", core_alpha, reference.core_alpha);
            self.record(
                json!({"stage":"ionic_response","response_seconds":start.elapsed().as_secs_f64()}),
            );
            return Ok(());
        }
        let kappas: &[i32] = if references.is_some() { &[-1, 1, -2] } else { &[-1] };
        let space = SphericalSpace::for_roots(cs, &cc, kappas)?;
        self.record(json!({"stage":"space_ready"}));
        let response = space.response()?;
        self.record(json!({"stage":"lambda_ready","core_coordinates":response.lambda().len()}));
        let e1 = references.as_ref().map(|_| space.tensor(&cs.z_e1, 1));
        let electric =
            references.as_ref().map(|_| space.electric_response(&response)).transpose()?;
        if let (Some(reference), Some(d)) = (&references, &electric) {
            self.value("alpha_ion_au", d.core(0.)?, reference.core_alpha);
        }

        let magnetic = reduced_m1_matrix(&df, cs, UniformBall::from_nuclear_model(&df.cfg.nuclear));
        let m1 = space.tensor(&magnetic, 1);
        let magnetic_jacobian = TensorJacobian::new(cs, &cc, 1, 0)?;
        let mut hfs_mhz = [0.; 3];
        let mut states = Vec::new();
        for (index, &kappa) in kappas.iter().enumerate() {
            let v = cs.lowest_valence_idx(kappa).ok_or("missing target orbital")?;
            let val = solve_ccsd_valence(cs, &cc, v, &cfg);
            if !residual_converged(val.final_residual, cfg.tol) {
                return Err(format!("κ={kappa}, EA residual {}", val.final_residual));
            }
            let state = space.attachment(&response, &val)?;
            self.record(json!({"stage":"ea_ready","kappa":kappa,"dimension":state.right().len(),
                "residual":val.final_residual}));
            let j = cs.orbs[v].j;
            let moment = space.m1_diagonal(&magnetic_jacobian, &state, &m1)?;
            let convert =
                |x| a_mhz(x / axial_rank_one_coefficient(j, j), j, atom.spin, atom.moment_nm);
            hfs_mhz[index] = convert(moment.relaxed);
            if let Some(&(level, _, reference)) = atom.levels.iter().find(|(_, k, _)| *k == kappa) {
                self.value(&format!("A_{level}_relaxed_MHz"), hfs_mhz[index], reference);
                self.value(&format!("A_{level}_fixed_t_MHz"), convert(moment.pure), reference);
            }
            states.push(state);
        }
        let (Some(reference), Some(e1), Some(electric)) = (references, e1, electric) else {
            return Ok(());
        };
        let ground = &states[0];
        let lines = PrincipalE1Doublet::from_states(
            &space,
            &response,
            ground,
            [&states[1], &states[2]],
            &e1,
        )?;
        let [s1, s2] = lines.reduced_line_strengths();
        self.value("D1_on_shell_ea0", s1.sqrt(), reference.d[0]);
        self.value("D2_on_shell_ea0", s2.sqrt(), reference.d[1]);
        self.value("R", s2 / s1, reference.ratio);
        let mut fixed = [0.; 2];
        for (index, value) in fixed.iter_mut().enumerate() {
            let line = E1Transition::from_states(
                &states[index + 1],
                0.5 + index as f64,
                ground,
                0.5,
                &e1,
            )?;
            *value = line.magnitude();
            self.value(&format!("D{}_fixed_t_ea0", index + 1), *value, reference.d[index]);
        }
        self.value("R_fixed_t", (fixed[1] / fixed[0]).powi(2), reference.ratio);
        let alpha = |w| electric.polarizability(ground, w).map(|a| a.total);
        let alpha0 = alpha(0.)?;
        self.value("alpha0_au", alpha0, reference.alpha);
        if let Some(m) = measurements().iter().find(|m| m.species == atom.species) {
            let mut errors = Vec::new();
            for (method, measured) in [("ab_initio", false), ("measured_principal_positions", true)]
            {
                let root = positioned_doublet(m, &lines, hfs_mhz, measured)
                    .and_then(|resolved| resolved.tune_out(alpha0, alpha));
                match root {
                    Ok(root) => {
                        self.value(
                            &format!("tuneout_{method}_nm"),
                            root.wavelength_nm,
                            m.wavelength_nm,
                        );
                        self.record(json!({"stage":"tuneout","method":method,"ground_f":m.f,
                            "full_response_calls":root.full_response_calls,
                            "alpha_residual_au":root.alpha_residual_au}));
                    }
                    Err(reason) => {
                        self.record(json!({"stage":"tuneout","method":method,"error":reason}));
                        errors.push(format!("{method} tune-out: {reason}"));
                    }
                }
            }
            if !errors.is_empty() {
                return Err(errors.join(", "));
            }
        }
        Ok(())
    }
}

#[test]
#[ignore = "one isotope and active-space point of the spherical CCSD benchmark"]
fn spherical_cc_response_point() {
    let point = Point::selected().unwrap();
    point.run().unwrap();
    point.record(json!({"stage":"complete"}));
}
