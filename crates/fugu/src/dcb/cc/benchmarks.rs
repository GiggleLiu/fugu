//! One radial CCSD timing or property point per invocation. Select the nuclear
//! charge, FNO rank per κ and virtual angular cutoff with FUGU_CC_Z,
//! FUGU_CC_NV and FUGU_CC_L_MAX. FUGU_CC_SOLVE=0 times one dense-probe
//! matvec, 1 calculates all properties, 2 solves right roots, and 3 calculates
//! only the response. FUGU_CC_J optionally selects one odd Yb sector.

use super::{EeResponse, EeRightRoot, EeSector};
use crate::constants::HA_TO_CM;
use crate::dcb::all_order::{solve_ccsd_core, CoulombSpace, LccsdConfig};
use crate::dcb::bspline::l_from_kappa;
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::fno::{
    build_fno_coulomb_space, build_fno_coulomb_space_with_multipoles, FnoConfig,
};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::time::Instant;

struct Point {
    z: u32,
    mass: u32,
    n: usize,
    l: usize,
    started: Instant,
}

fn setting(name: &str, default: usize) -> Result<usize> {
    match std::env::var(name) {
        Ok(s) => s.parse().with_context(|| format!("invalid {name}")),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(e) => Err(e.into()),
    }
}

impl Point {
    fn record(&self, stage: &str, mut data: Value) {
        data["stage"] = json!(stage);
        data["z"] = json!(self.z);
        data["mass"] = json!(self.mass);
        data["n_fno"] = json!(self.n);
        data["l_max"] = json!(self.l);
        data["elapsed_s"] = json!(self.started.elapsed().as_secs_f64());
        eprintln!("RADIAL_CC {data}");
    }

    fn space(&self) -> Result<(CoulombSpace, LccsdConfig)> {
        let yb = self.z == 70;
        let mut cfg = if yb {
            let mut cfg = DcbConfig::standard(self.z, Some(self.mass), 0);
            cfg.l_max = self.l.max(3);
            cfg.n_spans = 32;
            cfg.r_max = 26.;
            cfg
        } else {
            let mut cfg = DcbConfig::coulomb_only(self.z, Some(self.mass), 1);
            cfg.l_max = self.l;
            cfg.n_spans = 36;
            cfg.r_max = 45.;
            cfg.order_k = 8.max(self.l + 3);
            cfg.n_gauss = cfg.order_k + 2;
            cfg
        };
        // The standard benchmark uses order 8 through l=5; retain valid DKB
        // order for angular extensions requested on this same grid.
        cfg.order_k = cfg.order_k.max(cfg.l_max + 3);
        cfg.n_gauss = cfg.n_gauss.max(cfg.order_k + 2);
        let mut df = DiracFockAtom::solve(cfg);
        ensure!(df.scf_converged, "DF residual {:e}", df.scf_final_dv);
        if yb {
            df.core_orbitals.retain(|o| matches!((o.n, o.l), (6, 0) | (4, 3) | (5, 1) | (5, 0)));
        }
        let active: Vec<_> = df.core_orbitals.iter().map(|o| [o.n as i32, o.kappa]).collect();
        let electrons: usize = df.core_orbitals.iter().map(|o| (2. * o.j + 1.) as usize).sum();
        ensure!(electrons == if yb { 24 } else { self.z as usize - 1 });
        self.record(
            "df",
            json!({"active_n_kappa":active,"electrons":electrons,
            "df_residual":df.scf_final_dv}),
        );

        if yb {
            // Keep all transfer multipoles of the 4f core at low virtual l.
            let cfg = LccsdConfig {
                l_max: self.l,
                k_max: 2 * self.l.max(3),
                n_virt_per_kappa: 24.max(self.n),
                kernel_rank_tol: 1e-12,
                max_iters: 160,
                tol: 1e-10,
                ..Default::default()
            };
            let full = CoulombSpace::build(&df, &cfg);
            let frozen_valence_by_kappa = full
                .virt_by_kap
                .keys()
                .filter(|&&kap| l_from_kappa(kap) <= 2)
                .map(|&kap| (kap, 1))
                .collect();
            let fno = FnoConfig {
                l_max: self.l,
                n_virt_keep_per_kappa: self.n,
                core_weight: 1.,
                valence_weight: 0.,
                compute_fno_mp2_diagnostics: false,
                frozen_valence_by_kappa,
                kernel_rank_tol: cfg.kernel_rank_tol,
                ..Default::default()
            };
            Ok((build_fno_coulomb_space_with_multipoles(&df, &full, &fno, cfg.k_max).cs_fno, cfg))
        } else {
            // The ionic response comparison uses balanced ground/attachment MP2
            // densities and protects the first s and both p fine-structure orbitals.
            let fno = FnoConfig {
                n_virt_full_per_kappa: 24.max(self.n),
                compute_fno_mp2_diagnostics: false,
                ..FnoConfig::for_valence_states(&[(-1, 0), (1, 0), (-2, 0)], self.l, self.n, None)
            };
            let cfg = LccsdConfig {
                l_max: self.l,
                k_max: 2 * self.l,
                n_virt_per_kappa: self.n,
                max_iters: 160,
                tol: 1e-11,
                ..Default::default()
            };
            Ok((build_fno_coulomb_space(&df, &fno).cs_fno, cfg))
        }
    }

    fn root(
        &self,
        cs: &CoulombSpace,
        sector: &EeSector<'_>,
        j: usize,
        index: usize,
        r: &EeRightRoot,
        dipole: Option<f64>,
    ) {
        let mut components = sector.single_weights(r);
        components.sort_by(|a, b| b.2.total_cmp(&a.2));
        let mut ns_np = 0.0;
        let mut f_d = 0.0;
        let mut protected_np = 0.0;
        let mut protected_d = 0.0;
        let weights: Vec<_> = components
            .into_iter()
            .map(|(i, a, w)| {
                let (h, p) = (&cs.orbs[i], &cs.orbs[a]);
                let lowest = cs.virt_by_kap[&p.kappa][0] == a;
                if (h.n, h.l, p.l) == (6, 0, 1) {
                    ns_np += w;
                    if lowest {
                        protected_np += w;
                    }
                }
                if (h.n, h.l, p.l) == (4, 3, 2) {
                    f_d += w;
                    if lowest {
                        protected_d += w;
                    }
                }
                json!({"hole":[h.n,h.kappa],"particle":[p.n,p.kappa],"weight":w})
            })
            .collect();
        self.record(
            "root",
            json!({"j":j,"index":index,"omega_cm":r.omega*HA_TO_CM,
            "singles_weight":r.singles_weight,"doubles_weight":1.-r.singles_weight,
            "six_s_to_p_weight":ns_np,"six_s_six_p_weight":protected_np,
            "four_f_to_d_weight":f_d,"four_f_five_d_weight":protected_d,
            "reduced_e1_au":dipole,"components":weights}),
        );
    }
}

#[test]
#[ignore = "one ionic response or neutral Yb spectroscopy/response point"]
fn radial_clock_point() -> Result<()> {
    let z = u32::try_from(setting("FUGU_CC_Z", 3)?)?;
    let mass = match z {
        3 => 7,
        11 => 23,
        19 => 39,
        37 => 87,
        55 => 133,
        70 => 174,
        _ => bail!("unsupported Z={z}"),
    };
    let p = Point {
        z,
        mass,
        n: setting("FUGU_CC_NV", 3)?,
        l: setting("FUGU_CC_L_MAX", 2)?,
        started: Instant::now(),
    };
    let solve = setting("FUGU_CC_SOLVE", 1)?;
    let only_j = setting("FUGU_CC_J", usize::MAX)?;
    let roots = setting("FUGU_CC_ROOTS", 5)?;
    ensure!(
        p.l >= 1 && p.n >= 1 && roots > 0 && solve <= 3 && (only_j <= 2 || only_j == usize::MAX)
    );
    p.record("start", json!({"solve":solve}));
    let (cs, cfg) = p.space()?;
    p.record(
        "fno",
        json!({"occupied_radials":cs.core_indices.len(),"virtual_radials":cs.virt_indices.len()}),
    );
    let cc = solve_ccsd_core(&cs, &cfg);
    p.record("ccsd", json!({"residual":cc.core.final_residual,"iterations":cc.core.iterations}));
    ensure!(cc.is_converged(), "CCSD residual {:e}", cc.core.final_residual);

    let j = if only_j == usize::MAX { 1 } else { only_j };
    let s = EeSector::new(&cs, &cc, j, 1)?;
    {
        p.record("sector", json!({"j":j,"dimension":s.dimension()}));
        let mut probe: Vec<_> =
            (0..s.dimension()).map(|i| ((31 * (i % 127) + 11) % 127) as f64 - 63.).collect();
        let norm = probe.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut probe {
            *x /= norm;
        }
        let start = Instant::now();
        let image = s.apply(&probe, false);
        let seconds = start.elapsed().as_secs_f64();
        let norm = image.iter().map(|x| x * x).sum::<f64>().sqrt();
        ensure!(norm.is_finite());
        p.record(
            "matvec",
            json!({"j":j,"dimension":s.dimension(),"seconds":seconds,"image_norm":norm}),
        );
    }
    if solve != 0 {
        let right_only;
        let with_response;
        let (base, base_rank, response) = if solve == 2 {
            right_only = s;
            (&right_only, j, None)
        } else {
            let odd = if j == 1 { s } else { s.with_symmetry(1, 1)? };
            with_response = EeResponse::from_dipole_sector(odd)?;
            (with_response.dipole_sector(), 1, Some(&with_response))
        };
        if z == 70 && solve != 3 {
            for j in [1, 0, 2].into_iter().filter(|&j| only_j == usize::MAX || only_j == j) {
                let other;
                let sector = if j == base_rank {
                    base
                } else {
                    other = base.with_symmetry(j, 1)?;
                    &other
                };
                p.record("roots_start", json!({"j":j,"dimension":sector.dimension()}));
                let n = roots.min(sector.dimension());
                if let Some(r) = response.filter(|_| j == 1) {
                    for (i, root) in sector.solve(n, 1e-9)?.iter().enumerate() {
                        p.root(&cs, sector, j, i, root, Some(r.transition(root)?));
                    }
                } else {
                    for (i, root) in sector.solve_right(n, 1e-9)?.iter().enumerate() {
                        p.root(&cs, sector, j, i, root, None);
                    }
                }
            }
        }
        if let Some(r) = response {
            let alpha = r.polarizabilities()?;
            p.record("alpha", json!({"ccsd":alpha.ccsd,"eom":alpha.eom}));
        }
    }
    p.record("done", json!({}));
    Ok(())
}
