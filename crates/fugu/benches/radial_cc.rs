//! One radial CCSD timing or property point per invocation. Select the nuclear
//! charge, FNO rank per κ and virtual angular cutoff with FUGU_CC_Z,
//! FUGU_CC_NV and FUGU_CC_L_MAX. FUGU_CC_SOLVE=0 times one dense-probe
//! matvec, 1 calculates all properties, 2 solves right roots, and 3 calculates
//! only the response. FUGU_CC_J optionally selects one odd Yb sector.
//! Set FUGU_EE_TIMING and build with `--features benchmark-timing` to report
//! Davidson action progress.

// The radial convergence point needs the nuclear inputs only.
#[allow(dead_code)]
#[path = "../tests/data/hyperfine_isotopes.rs"]
mod hyperfine_isotopes;

use anyhow::{bail, ensure, Context, Result};
use fugu::angular::ck_j;
use fugu::constants::{core_config_for_z_net, HA_TO_CM};
use fugu::dcb::all_order::{solve_ccsd_core, CoulombSpace, LccsdConfig};
use fugu::dcb::bspline::l_from_kappa;
use fugu::dcb::cc::{EeResponse, EeRightRoot, EeRoot, EeSector, EeTensor};
use fugu::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use fugu::dcb::fno::{build_fno_coulomb_space, build_fno_coulomb_space_with_multipoles, FnoConfig};
use fugu::dcb::hyperfine::{a_mhz, b_mhz, reduced_e2_hfs_matrix, reduced_m1_matrix, UniformBall};
use fugu::dcb::multipole::{lande_g, reduced_e2_matrix, reduced_magnetic_dipole_matrix};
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

    fn space(&self, neutral: bool) -> Result<(DiracFockAtom, CoulombSpace, LccsdConfig)> {
        let yb = self.z == 70;
        let mut cfg = if neutral {
            let mut cfg = DcbConfig::standard(self.z, Some(self.mass), 0);
            let occupied_l =
                core_config_for_z_net(self.z, 0).into_iter().map(|(_, l)| l).max().unwrap_or(0);
            cfg.l_max = self.l.max(occupied_l);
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
        if neutral && !yb {
            let ns = df.core_orbitals.iter().filter(|o| o.l == 0).map(|o| o.n).max().unwrap();
            df.core_orbitals.retain(|o| o.n + 1 >= ns && o.l <= 2);
        }
        let active: Vec<_> = df.core_orbitals.iter().map(|o| [o.n as i32, o.kappa]).collect();
        let electrons: usize = df.core_orbitals.iter().map(|o| (2. * o.j + 1.) as usize).sum();
        if yb {
            ensure!(electrons == 24);
        } else if !neutral {
            ensure!(electrons == self.z as usize - 1);
        }
        self.record(
            "df",
            json!({"active_n_kappa":active,"electrons":electrons,
            "df_residual":df.scf_final_dv}),
        );

        let (cs, cfg) = if neutral {
            // Keep all transfer multipoles of the correlated core at low virtual l.
            let occupied_l = df.core_orbitals.iter().map(|o| o.l).max().unwrap_or(0);
            let cfg = LccsdConfig {
                l_max: self.l,
                k_max: 2 * self.l.max(occupied_l),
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
            (build_fno_coulomb_space_with_multipoles(&df, &full, &fno, cfg.k_max).cs_fno, cfg)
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
            (build_fno_coulomb_space(&df, &fno).cs_fno, cfg)
        };
        Ok((df, cs, cfg))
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
    let (_, cs, cfg) = p.space(z == 70)?;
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

// Neutral levels in cm^-1 in the order 3P0, 3P1, 3P2, 1P1. These comparison
// values never enter the solve or the root assignment. The Mg, Ca, Sr, Ba
// and Yb rows are the catalog's NIST levels. He, Be and Hg are NIST Basic
// Atomic Spectroscopic Data, neutral levels (heliumtable5.htm,
// berylliumtable5.htm, mercurytable5.htm).
fn clock_reference(z: u32) -> Result<(u32, [f64; 4])> {
    Ok(match z {
        2 => (4, [169087.8309, 169086.8430, 169086.7666, 171134.8970]),
        4 => (9, [21978.28, 21978.925, 21981.27, 42565.35]),
        12 => (24, [21850.405, 21870.464, 21911.178, 35051.264]),
        20 => (40, [15157.901, 15210.063, 15315.943, 23652.304]),
        38 => (88, [14317.507, 14504.334, 14898.545, 21698.452]),
        56 => (138, [12266.024, 12636.623, 13514.745, 18060.261]),
        70 => (174, [17288.439, 17992.007, 19710.388, 25068.222]),
        80 => (200, [37645.080, 39412.300, 44042.977, 54068.781]),
        _ => bail!("unsupported neutral clock Z={z}"),
    })
}

#[derive(Clone, Copy, Default)]
struct ClockCharacter {
    sp: f64,
    singlet: f64,
    fd: f64,
}

fn clock_character(
    cs: &CoulombSpace,
    sector: &EeSector<'_>,
    r: &EeRightRoot,
    j: usize,
) -> ClockCharacter {
    let ns = cs
        .core_indices
        .iter()
        .map(|&i| &cs.orbs[i])
        .filter(|o| o.l == 0)
        .map(|o| o.n)
        .max()
        .unwrap();
    let mut c = ClockCharacter::default();
    let mut bright = 0.;
    for ((i, a, w), amp) in sector.single_weights(r).into_iter().zip(&r.right) {
        let (h, p) = (&cs.orbs[i], &cs.orbs[a]);
        if cs.virt_by_kap[&p.kappa][0] != a {
            continue;
        }
        if (h.n, h.l, p.l) == (ns, 0, 1) {
            c.sp += w;
            if j == 1 {
                // The LS singlet has jj coefficients of magnitude sqrt((2j+1)/6).
                // The dipole sign fixes the otherwise arbitrary radial orbital phases.
                let phase = cs.z_e1[a * cs.orbs.len() + i].signum();
                bright += amp * phase * ((2. * p.j + 1.) / 6.).sqrt();
            }
        }
        if (h.n, h.l, p.l) == (4, 3, 2) {
            c.fd += w;
        }
    }
    c.singlet = bright * bright;
    c
}

// Choose different roots for each configuration by maximizing their joint
// projection. A strongly mixed root may carry both bright and intruder weight.
fn ranked_levels(c: &[ClockCharacter], j: usize, yb: bool) -> Vec<(&'static str, usize)> {
    if j != 1 {
        let i = (0..c.len()).max_by(|&a, &b| c[a].sp.total_cmp(&c[b].sp)).unwrap();
        return vec![(if j == 0 { "3P0" } else { "3P2" }, i)];
    }
    let mut best = Vec::new();
    let mut best_weight = -1.;
    for (i, u) in c.iter().enumerate() {
        for (k, v) in c.iter().enumerate().filter(|(k, _)| *k != i) {
            let mut score = (u.sp - u.singlet).max(0.) + v.singlet;
            let intruder = if yb {
                let candidate = (0..c.len())
                    .filter(|&m| m != i && m != k && c[m].fd > 0.5)
                    .max_by(|&a, &b| c[a].fd.total_cmp(&c[b].fd));
                if let Some(m) = candidate {
                    score += c[m].fd;
                }
                candidate
            } else {
                None
            };
            if score > best_weight {
                best_weight = score;
                best = vec![("3P1", i), ("1P1", k)];
                if let Some(m) = intruder {
                    best.push(("4f13_5d_6s2", m));
                }
            }
        }
    }
    best
}

/// One invocation per timed point. For the compact eight-clock sweep set
/// FUGU_CC_Z to each of 2,4,12,20,38,56,70,80 at FUGU_CC_NV=4 and
/// FUGU_CC_L_MAX=2 or 3. Restrict to the clock level with FUGU_CC_J=0.
/// The Yb four-shell convergence sequence is (l,n)=(2,2),(3,4),(4,6),
/// (4,8),(4,10). FUGU_CC_TRIPLES=0 records only baseline energies.
fn radial_ee_triples_clock_point() -> Result<()> {
    let z = u32::try_from(setting("FUGU_CC_Z", 70)?)?;
    let (mass, references) = clock_reference(z)?;
    let p = Point {
        z,
        mass,
        n: setting("FUGU_CC_NV", if z == 70 { 2 } else { 4 })?,
        l: setting("FUGU_CC_L_MAX", 2)?,
        started: Instant::now(),
    };
    let only_j = setting("FUGU_CC_J", usize::MAX)?;
    let n_roots = setting("FUGU_CC_ROOTS", 5)?;
    let triples = setting("FUGU_CC_TRIPLES", 1)?;
    ensure!(
        p.l >= 1
            && p.n >= 1
            && (only_j <= 2 || only_j == usize::MAX)
            && n_roots > 0
            && triples <= 1
    );
    p.record("clock_start", json!({"root_count":n_roots,"triples":triples}));
    let (_, cs, cfg) = p.space(true)?;
    p.record(
        "clock_fno",
        json!({"occupied_radials":cs.core_indices.len(),
        "virtual_radials":cs.virt_indices.len()}),
    );
    let start = Instant::now();
    let cc = solve_ccsd_core(&cs, &cfg);
    p.record(
        "clock_ccsd",
        json!({"seconds":start.elapsed().as_secs_f64(),
        "residual":cc.core.final_residual,"iterations":cc.core.iterations}),
    );
    ensure!(cc.is_converged(), "CCSD residual {:e}", cc.core.final_residual);
    let mut sectors = Vec::new();
    let mut levels = Vec::new();
    for j in [1, 0, 2].into_iter().filter(|&j| only_j == usize::MAX || only_j == j) {
        let sector = match sectors.first() {
            Some((s, _)) => EeSector::with_symmetry(s, j, 1)?,
            None => EeSector::new(&cs, &cc, j, 1)?,
        };
        let n = n_roots.min(sector.dimension());
        ensure!(
            n >= if j == 1 {
                if z == 70 {
                    3
                } else {
                    2
                }
            } else {
                1
            },
            "too few roots for J={j} assignments"
        );
        p.record("clock_roots_start", json!({"j":j,"dimension":sector.dimension(),"roots":n}));
        let start = Instant::now();
        let roots = sector.solve(n, 1e-9)?;
        p.record("clock_roots", json!({"j":j,"roots":n,"seconds":start.elapsed().as_secs_f64()}));
        let mut characters = Vec::new();
        for (i, r) in roots.iter().enumerate() {
            let c = clock_character(&cs, &sector, r, j);
            p.record(
                "clock_root",
                json!({"j":j,"root":i,"omega_cm":r.omega*HA_TO_CM,
                "singles_weight":r.singles_weight,"ns_np_weight":c.sp,
                "ns_np_singlet_weight":c.singlet,"four_f_five_d_weight":c.fd}),
            );
            characters.push(c);
        }
        for (label, i) in ranked_levels(&characters, j, z == 70) {
            let reference = match label {
                "3P0" => references[0],
                "3P1" => references[1],
                "3P2" => references[2],
                "1P1" => references[3],
                _ => 28857.,
            };
            let c = characters[i];
            let cm = roots[i].omega * HA_TO_CM;
            p.record(
                "clock_baseline",
                json!({"term":label,"j":j,"root":i,"omega_cm":cm,
                "reference_cm":reference,"error_cm":cm-reference,"ns_np_weight":c.sp,
                "ns_np_singlet_weight":c.singlet,"four_f_five_d_weight":c.fd}),
            );
            levels.push((label, sectors.len(), i, reference));
        }
        sectors.push((sector, roots));
    }
    if triples == 1 {
        levels.sort_by_key(|(label, _, _, _)| *label != "4f13_5d_6s2");
        for (label, s, i, reference) in levels {
            let (sector, roots) = &sectors[s];
            p.record("clock_triples_start", json!({"term":label,"root":i}));
            let start = Instant::now();
            let t = sector.triples(&roots[i])?;
            let cm = (roots[i].omega + t.total) * HA_TO_CM;
            p.record(
                "clock_triples",
                json!({"term":label,"root":i,"seconds":start.elapsed().as_secs_f64(),
                "star_cm":t.star*HA_TO_CM,"ground_direct_cm":t.ground_direct*HA_TO_CM,
                "ground_relax_cm":t.ground_relax*HA_TO_CM,"delta_cm":t.total*HA_TO_CM,
                "omega_cm":cm,"reference_cm":reference,"error_cm":cm-reference}),
            );
        }
    }
    p.record("clock_done", json!({"point_seconds":p.started.elapsed().as_secs_f64()}));
    Ok(())
}

fn radial_valence_character(
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    sector: &EeSector<'_>,
    root: &EeRightRoot,
    j: usize,
    l: usize,
) -> (f64, f64) {
    let ns = cs
        .core_indices
        .iter()
        .map(|&i| &cs.orbs[i])
        .filter(|o| o.l == 0)
        .map(|o| o.n)
        .max()
        .unwrap();
    let mut valence = 0.;
    let mut radial_singlet = vec![0.; df.grid.w.len()];
    for ((i, a, weight), &amplitude) in sector.single_weights(root).into_iter().zip(&root.right) {
        let (h, p) = (&cs.orbs[i], &cs.orbs[a]);
        if (h.n, h.l, p.l) != (ns, 0, l) {
            continue;
        }
        valence += weight;
        if j == l {
            // Project the upper spinor component onto the LS singlet before
            // integrating, since the two κ channels have distinct FNOs.
            let angular = ck_j(l, p.j, 0, h.j, l).signum();
            let c = amplitude * angular * ((2. * p.j + 1.) / (4. * l as f64 + 2.)).sqrt();
            for (out, &v) in radial_singlet.iter_mut().zip(&p.p) {
                *out += c * v;
            }
        }
    }
    let singlet = radial_singlet.iter().zip(&df.grid.w).map(|(v, w)| w * v * v).sum();
    (valence, singlet)
}

/// Compact neutral CCSD/FNO point. Select the isotope with `FUGU_EE_SPECIES`.
fn radial_ee_transitions_and_moments_point() -> Result<()> {
    let species = std::env::var("FUGU_EE_SPECIES").unwrap_or_else(|_| "24Mg".into());
    let (z, mass, nuclear_moments) = match species.as_str() {
        "24Mg" => (12, 24, None),
        // (I, μ/μ_N, Q/b). Stone, IAEA INDC(NDS)-0594.
        "25Mg" => (12, 25, Some((2.5, -0.85545, 0.199))),
        // Stone, IAEA INDC(NDS)-0594 (μ) and Phys. Rev. A 73, 062501 (Q).
        "87Sr" => (38, 87, Some((4.5, -1.093603, 0.305))),
        "88Sr" => (38, 88, None),
        "174Yb" => (70, 174, None),
        _ => bail!("unsupported FUGU_EE_SPECIES={species}"),
    };
    let p = Point { z, mass, n: 3, l: 2, started: Instant::now() };
    p.record("ee_tensor_start", json!({"species":species}));
    let (df, cs, cfg) = p.space(true)?;
    p.record(
        "ee_tensor_fno",
        json!({"occupied_radials":cs.core_indices.len(),"virtual_radials":cs.virt_indices.len()}),
    );
    let cc = solve_ccsd_core(&cs, &cfg);
    ensure!(cc.is_converged(), "CCSD residual {:e}", cc.core.final_residual);
    p.record("ee_tensor_ccsd", json!({"iterations":cc.core.iterations}));

    let p1 = EeSector::new(&cs, &cc, 1, 1)?;
    let p2 = p1.with_symmetry(2, 1)?;
    let d2 = p1.with_symmetry(2, 0)?;
    let solve = |sector: &EeSector<'_>, j, parity| -> Result<Vec<EeRoot>> {
        let start = Instant::now();
        let n = 4.min(sector.dimension());
        ensure!(n >= 2, "too few roots for J={j}, parity={parity}");
        let roots = sector.solve(n, 1e-9)?;
        p.record(
            "ee_tensor_roots",
            json!({"j":j,"parity":parity,"dimension":sector.dimension(),"roots":n,
            "seconds":start.elapsed().as_secs_f64()}),
        );
        Ok(roots)
    };
    let p1_roots = solve(&p1, 1, 1)?;
    let p2_roots = solve(&p2, 2, 1)?;
    let d2_roots = solve(&d2, 2, 0)?;

    let e2 = reduced_e2_matrix(&df, &cs);
    let m1 = reduced_magnetic_dipole_matrix(&df, &cs);
    let characters = |sector: &EeSector<'_>, roots: &[EeRoot], j, l| {
        roots
            .iter()
            .map(|r| radial_valence_character(&df, &cs, sector, r, j, l))
            .collect::<Vec<_>>()
    };
    let p1_c = characters(&p1, &p1_roots, 1, 1);
    let p2_c = characters(&p2, &p2_roots, 2, 1);
    let d2_c = characters(&d2, &d2_roots, 2, 2);
    let assign = |c: &[(f64, f64)], term, singlet| -> Result<usize> {
        let i = c
            .iter()
            .position(|&(valence, s)| valence > 0.25 && (s > valence / 2.) == singlet)
            .with_context(|| format!("missing {term} among valence projections {c:?}"))?;
        p.record(
            "ee_tensor_assignment",
            json!({"term":term,"root":i,"valence_weight":c[i].0,"singlet_weight":c[i].1}),
        );
        Ok(i)
    };
    let t_p1 = &p1_roots[assign(&p1_c, "3P1", false)?];
    let s_p1 = &p1_roots[assign(&p1_c, "1P1", true)?];
    let t_p2 = &p2_roots[assign(&p2_c, "3P2", false)?];
    let t_d2 = &d2_roots[assign(&d2_c, "3D2", false)?];
    let s_d2 = &d2_roots[assign(&d2_c, "1D2", true)?];

    let e1_ground = EeResponse::for_operator(&p1, &cs.z_e1)?;
    let e2_ground = EeResponse::for_operator(&d2, &e2)?;
    for (operator, units, to, root, response) in [
        ("E1", "e a0", "1P1", s_p1, &e1_ground),
        ("E1", "e a0", "3P1", t_p1, &e1_ground),
        ("E2", "e a0^2", "1D2", s_d2, &e2_ground),
    ] {
        let (m_0k, m_k0) = response.reduced_transition_vertices(root)?;
        p.record(
            "ee_tensor_transition",
            json!({"operator":operator,"units":units,"from":"1S0","to":to,
            "omega_cm":root.omega*HA_TO_CM,"strength":response.transition(root)?,
            "ground_left":m_0k,"ground_right":m_k0}),
        );
    }

    for (operator, units, from, to, ket, ki, bra, kf, reduced) in [
        ("E1", "e a0", "3P1", "3D2", &p1, t_p1, &d2, t_d2, cs.z_e1.as_slice()),
        ("M1", "mu_B", "3P2", "3P1", &p2, t_p2, &p1, t_p1, m1.as_slice()),
    ] {
        let forward = EeTensor::new(bra, ket, 1, reduced)?;
        let reverse = EeTensor::new(ket, bra, 1, reduced)?;
        p.record(
            "ee_tensor_transition",
            json!({"operator":operator,"units":units,"from":from,"to":to,
            "omega_cm":(kf.omega-ki.omega)*HA_TO_CM,
            "strength":EeTensor::transition_strength(&forward,&reverse,kf,ki)?}),
        );
    }

    let p1_m1 = EeTensor::new(&p1, &p1, 1, &m1)?;
    let p2_m1 = EeTensor::new(&p2, &p2, 1, &m1)?;
    for (term, j, root, tensor) in
        [("3P1", 1., t_p1, &p1_m1), ("1P1", 1., s_p1, &p1_m1), ("3P2", 2., t_p2, &p2_m1)]
    {
        let reduced = tensor.diagonal_moment(root)?;
        p.record(
            "ee_tensor_zeeman",
            json!({"term":term,"omega_cm":root.omega*HA_TO_CM,"m1_mu_b":reduced,
            "g_j":lande_g(j,reduced)}),
        );
    }

    if let Some((spin, mu_nm, q_barn)) = nuclear_moments {
        let nuclear = &df.cfg.nuclear;
        let m1_hfs = reduced_m1_matrix(&df, &cs, UniformBall::from_nuclear_model(nuclear));
        let e2_hfs =
            reduced_e2_hfs_matrix(&df, &cs, UniformBall::quadrupole_from_nuclear_model(nuclear));
        for (term, j, sector, root) in [("3P1", 1., &p1, t_p1), ("3P2", 2., &p2, t_p2)] {
            let m = EeTensor::new(sector, sector, 1, &m1_hfs)?.diagonal_moment(root)?;
            let q = EeTensor::new(sector, sector, 2, &e2_hfs)?.diagonal_moment(root)?;
            p.record(
                "ee_tensor_hyperfine",
                json!({"term":term,"a_mhz":a_mhz(m,j,spin,mu_nm),"b_mhz":b_mhz(j,q_barn,q)}),
            );
        }
    }
    p.record("ee_tensor_done", json!({}));
    Ok(())
}

/// One compact neutral E1 response point. Select 24Mg, 88Sr or 174Yb
/// with FUGU_EE_SPECIES.
fn radial_ee_polarizability_point() -> Result<()> {
    let species = std::env::var("FUGU_EE_SPECIES").unwrap_or_else(|_| "24Mg".into());
    let (z, mass) = match species.as_str() {
        "24Mg" => (12, 24),
        "88Sr" => (38, 88),
        "174Yb" => (70, 174),
        _ => bail!("unsupported FUGU_EE_SPECIES={species}"),
    };
    let p = Point { z, mass, n: 3, l: 2, started: Instant::now() };
    p.record("ee_electric_start", json!({"species":species}));
    let (df, cs, cfg) = p.space(true)?;
    let cc = solve_ccsd_core(&cs, &cfg);
    ensure!(cc.is_converged(), "CCSD residual {:e}", cc.core.final_residual);
    let ground = EeResponse::new(&cs, &cc)?;
    let alpha = ground.polarizabilities()?;
    p.record("ee_electric_static", json!({"state":"1S0","eom":alpha.eom,"ccsd":alpha.ccsd}));

    let mut states = Vec::new();
    for j in 0..=2 {
        let sector = ground.dipole_sector().with_symmetry(j, 1)?;
        let roots = sector.solve(3.min(sector.dimension()), 1e-9)?;
        let root = roots
            .iter()
            .find(|r| {
                let (valence, singlet) = radial_valence_character(&df, &cs, &sector, r, j, 1);
                valence > 0.25 && singlet < 0.5 * valence
            })
            .with_context(|| format!("missing valence 3P{j}"))?;
        let electric = fugu::dcb::cc::EeElectric::new(&sector, root)?;
        let alpha = electric.polarizability(0.0)?;
        p.record(
            "ee_electric_static",
            json!({"state":format!("3P{j}"),
            "omega":root.omega,"scalar":alpha.scalar,"tensor":alpha.tensor}),
        );
        states.push((root.omega, electric));
    }
    let (clock_energy, clock) = &states[0];
    let odd = ground.dipole_sector();
    let even = odd.with_symmetry(1, 0)?;
    let odd_roots = odd.solve_right(3.min(odd.dimension()), 1e-10)?;
    let even_roots = even.solve_right(3.min(even.dimension()), 1e-10)?;
    // The highest calculated pole in each spectrum bounds the search.
    // Split the bracket at every lower pole, including downward lines.
    let limit =
        odd_roots.last().unwrap().omega.min(even_roots.last().unwrap().omega - clock_energy);
    ensure!(limit > 0.0, "no positive clock frequency window");
    let mut poles = vec![0.0, limit];
    poles.extend(odd_roots.iter().map(|r| r.omega).filter(|&w| 0.0 < w && w < limit));
    poles.extend(
        even_roots.iter().map(|r| (r.omega - clock_energy).abs()).filter(|&w| 0.0 < w && w < limit),
    );
    poles.sort_by(f64::total_cmp);
    p.record("ee_electric_poles", json!({"omega":poles}));

    let mut brackets = [None, None];
    for interval in poles.windows(2) {
        let (lo, hi) = (interval[0], interval[1]);
        if hi - lo < 1e-8 {
            continue;
        }
        let mut previous: Option<(f64, [f64; 2])> = None;
        for fraction in [0.02, 0.5, 0.98] {
            let w = lo + fraction * (hi - lo);
            let a = clock.polarizability(w)?.scalar;
            let g = ground.dynamic_polarizabilities(w)?;
            let diff = [a - g.eom, a - g.ccsd];
            if let Some((w_prev, diff_prev)) = previous {
                for k in 0..2 {
                    if brackets[k].is_none() && diff[k].signum() != diff_prev[k].signum() {
                        brackets[k] = Some((w_prev, w));
                    }
                }
            }
            previous = Some((w, diff));
            if brackets.iter().all(Option::is_some) {
                break;
            }
        }
        if brackets.iter().all(Option::is_some) {
            break;
        }
    }
    for (method, bracket) in ["eom", "ccsd"].into_iter().zip(brackets) {
        let Some((lo, hi)) = bracket else {
            p.record(
                "ee_electric_magic",
                json!({"ground":method,"status":"no bracket in search window"}),
            );
            continue;
        };
        let result = if method == "eom" {
            clock.magic_wavelength(&ground, lo, hi, 1e-7)?
        } else {
            clock.magic_wavelength_against(lo, hi, 1e-7, |w| ground.dynamic_polarizability(w))?
        };
        p.record(
            "ee_electric_magic",
            json!({"ground":method,"lambda_nm":result.wavelength_nm,
            "alpha_au":result.alpha_au,"residual_au":result.alpha_residual_au,
            "evaluations":result.evaluations}),
        );
    }
    p.record("ee_electric_done", json!({"species":species}));
    Ok(())
}

/// One uniform CC property calculation for a controlled radial/angular ladder.
fn radial_cc_convergence_point() -> Result<()> {
    use fugu::dcb::cc::{compute_cc_properties, CcConfig, NuclearMoments};
    use hyperfine_isotopes::ISOTOPES;

    let species = std::env::var("FUGU_CC_SPECIES").unwrap_or_else(|_| "23Na".into());
    let (z, mass, ion_charge, nuclear_moments) = match species.as_str() {
        "87Sr" => {
            (38, 87, 0, Some(NuclearMoments { spin_i: 4.5, mu_nm: -1.093603, q_barn: Some(0.305) }))
        }
        "88Sr" => (38, 88, 0, None),
        "174Yb" => (70, 174, 0, None),
        "23Na" | "43Ca+" | "87Sr+" => {
            let isotope =
                ISOTOPES.iter().find(|i| i.species == species).context("missing isotope")?;
            let q_barn = match species.as_str() {
                "23Na" => 0.104,
                "43Ca+" => -0.0408,
                _ => 0.305,
            };
            (
                isotope.z,
                isotope.mass,
                isotope.net_core_charge - 1,
                Some(NuclearMoments {
                    spin_i: isotope.spin,
                    mu_nm: isotope.moment_nm,
                    q_barn: Some(q_barn),
                }),
            )
        }
        _ => bail!("unsupported FUGU_CC_SPECIES={species}"),
    };
    let core_min_energy_au = match std::env::var("FUGU_CC_CORE_MIN") {
        Ok(value) => value.parse().context("invalid FUGU_CC_CORE_MIN")?,
        Err(std::env::VarError::NotPresent) => -5.0,
        Err(error) => return Err(error.into()),
    };
    let triples = setting("FUGU_CC_TRIPLES", 0)?;
    let no_pol = setting("FUGU_CC_NO_POL", 0)?;
    ensure!(triples <= 1 && no_pol <= 1, "expected 0 or 1 for triples and no-pol flags");
    let cfg = CcConfig {
        z,
        mass_number: Some(mass),
        ion_charge,
        nuclear_moments,
        l_max: setting("FUGU_CC_L_MAX", 2)?,
        n_fno: setting("FUGU_CC_NV", 3)?,
        core_min_energy_au,
        include_triples: triples == 1,
        include_polarizability: no_pol == 0,
        ..Default::default()
    };
    eprintln!("CC_CONVERGENCE_START {species} {}", serde_json::to_string(&cfg)?);
    let report = compute_cc_properties(&cfg)?;
    eprintln!("CC_CONVERGENCE {species} {}", serde_json::to_string(&report)?);
    Ok(())
}

// Select one calculation, as each point has independent environment settings.
fn main() -> Result<()> {
    match std::env::args().skip(1).find(|arg| arg != "--bench").as_deref() {
        None | Some("radial_clock_point") => radial_clock_point(),
        Some("radial_ee_triples_clock_point") => radial_ee_triples_clock_point(),
        Some("radial_ee_transitions_and_moments_point") => {
            radial_ee_transitions_and_moments_point()
        }
        Some("radial_ee_polarizability_point") => radial_ee_polarizability_point(),
        Some("radial_cc_convergence_point") => radial_cc_convergence_point(),
        Some(point) => bail!("unknown radial CC benchmark point {point}"),
    }
}
