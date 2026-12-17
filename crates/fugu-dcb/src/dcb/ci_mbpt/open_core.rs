//! Open-core `2v + 3p1h` / `2v + 4p1h` multireference CI+MBPT sector assembly and configs.

use super::*;

/// Configuration for four-component relativistic divalent clock polarizability, magic wavelength,
/// and open-core (`2v + 3p1h`) multireference CI calculations.
#[derive(Debug, Clone)]
pub struct DivalentClock4cConfig {
    /// Underlying two-valence `CI + Sigma_1^(inf) + Sigma_2^(RPA)` configuration.
    pub ci_cfg: DivalentCiConfig,
    /// Shallow closed core subshells `(n, l)` promoted into the explicit `3p1h` multireference
    /// CI space for the dipole-active `J = 1^-` sector (e.g., `vec![(4, 3)]` for open `4f^14`
    /// `174Yb`, `vec![(3, 2)]` for `64Zn`, `vec![(4, 2)]` for `114Cd`, `vec![(5, 2)]` for `200Hg`,
    /// or `vec![]` for standard frozen-core `88Sr`/`40Ca`/`24Mg`).
    pub open_core_shells: Vec<(usize, usize)>,
    /// Include leading scalar valence pairs in the odd open-core sector. Retains the lowest
    /// s, p and d orbital of each kappa and every other diagonal pair with |C_vv| >= 0.01
    /// in the ground-state CI. The default uses only the lowest s orbital.
    pub correlate_open_core_spectator: bool,
    /// Replace the open-core quasihole energies in both dipole sectors with CBS-IP-CCSD.
    /// The default uses the existing core-hole self-energy.
    pub use_ip_ccsd_core_holes: bool,
    /// Apply Brueckner self-energy derivative renormalization `Z = (I - dSigma_1/dE)^{-1/2}`
    /// to single-particle 4c RPA electric-dipole matrix elements (`true` default).
    pub include_brueckner_z_norm: bool,
    /// Solve open-core dipole manifolds (`1^-` `2v+3p1h` and `1^+` `2v+4p1h`) with exact
    /// Multireference RPA (`A` and `B` matrices, including `2p2h` ground-state correlation)
    /// instead of Tamm-Dancoff (`A` only), eliminating TDA polarizability overshoot (`true` default).
    pub use_mr_rpa_open_core: bool,
    /// Include explicit open-core `4p1h` (`|(p c^{-1})_{1^-} (ns np_{1/2})_{0^-}; 1^+>`)
    /// core-excited configurations in the upper clock dipole manifold `^3P_0 -> 1^+`
    /// whenever `open_core_shells` is non-empty (`true` default).
    pub include_4p1h_in_1e: bool,
    /// Compute dynamic clock magic wavelength (`1S0 - 3P0`) via `brentq` (`true` default).
    pub compute_magic: bool,
    /// Optional NIST excitation energies (`cm^-1`) for energy-calibrated clock magic wavelength
    /// alongside pure zero-shot ab initio output (zero empirical dipole parameters).
    pub low_n_levels_cm: Option<BTreeMap<String, f64>>,
}

impl Default for DivalentClock4cConfig {
    fn default() -> Self {
        Self {
            ci_cfg: DivalentCiConfig {
                include_sigma2_exchange: true,
                include_sigma2_hh: true,
                ..DivalentCiConfig::default()
            },
            open_core_shells: Vec::new(),
            correlate_open_core_spectator: false,
            use_ip_ccsd_core_holes: false,
            include_brueckner_z_norm: true,
            use_mr_rpa_open_core: true,
            include_4p1h_in_1e: true,
            compute_magic: true,
            low_n_levels_cm: None,
        }
    }
}

impl DivalentClock4cConfig {
    /// Return the physically motivated default open shallow-core shells `(n, l)` for atomic number `z`:
    /// - `Z = 30 (Zn)`: `3d`
    /// - `Z = 48 (Cd)`: `4d`
    /// - `Z = 70 (Yb)`: `4f`
    /// - `Z = 80 (Hg)`: `5d`
    /// - All other closed-core divalents (`He, Be, Mg, Ca, Sr, Ba, Ra`): frozen core `vec![]`.
    pub fn recommended_open_core_shells(z: u32) -> Vec<(usize, usize)> {
        match z {
            30 => vec![(3, 2)],
            48 => vec![(4, 2)],
            70 => vec![(4, 3)],
            80 => vec![(5, 2)],
            _ => Vec::new(),
        }
    }
}

/// One core-hole particle-hole `3p1h` CSF `|(p c^{-1})_{J=1^-} (v^2)_{J=0^+}; J=1^->`
/// coupled directly into the `J = 1^-` multireference CI sector.
#[derive(Debug, Clone, Copy)]
pub struct OpenCore3p1hCsf {
    /// Index of core hole `c` inside `eng.cs.orbs`.
    pub core_cs_idx: usize,
    /// Index of core hole `c` inside `df.core_orbitals`.
    pub core_df_idx: usize,
    /// Index of active excited particle `p` inside `ci.orbs`.
    pub p_ci_idx: usize,
    /// Paired valence orbital in the odd sector, or the s orbital of the even-sector sp pair.
    pub spec_pair_orb_id: usize,
    pub core_n: usize,
    pub core_l: usize,
    pub core_j: f64,
}

/// Complete four-component relativistic divalent clock spectrum, dipole, polarizability,
/// and magic-wavelength summary (supporting both frozen-core and open-core `2v + 3p1h` CI).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DivalentClock4cResult {
    pub z: u32,
    pub open_core_shells: Vec<(usize, usize)>,
    pub n_csf_2v_1o: usize,
    pub n_csf_3p1h_1o: usize,
    pub n_csf_4p1h_1e: usize,
    pub e_1s0_ha: f64,
    pub ip_cm: f64,
    pub e_3p0_cm: f64,
    pub e_3p1_cm: f64,
    pub e_1p1_cm: f64,
    /// Exact 4c RPA-dressed reduced E1 dipole `|<1S0 || D || 1P1>|` (`e a0`).
    pub d_1s0_1p1_au: f64,
    /// Total `3p1h` core-excited admixture probability `sum_{pc} |C_{pc}|^2` in physical `^1P_1`.
    pub intruder_weight_in_1p1: f64,
    /// Excitation energy (`cm^-1`) of the lowest dominant `3p1h` (`> 40%` core-hole) `J = 1^-`
    /// intruder root (e.g. `4f^13 5d 6s^2` in `174Yb`), if present.
    pub dominant_intruder_cm: Option<f64>,
    pub alpha0_1s0_au: f64,
    pub alpha0_3p0_au: f64,
    pub delta_alpha0_au: f64,
    pub alpha_core_0_au: f64,
    pub delta_alpha_vc_1s0_au: f64,
    pub delta_alpha_vc_3p0_au: f64,
    pub magic_wavelength_zero_shot_nm: Option<f64>,
    pub magic_wavelength_cal_nm: Option<f64>,
}

/// Low-rank bare Coulomb factors in the Brueckner valence + open-core basis, used for exact
/// `2v <-> 3p1h` and `3p1h <-> 3p1h` matrix elements (zero basis mismatch between Brueckner
/// valence orbitals and core holes!).
pub(super) struct OpenCoreCoulombFactors {
    k_coul_max: usize,
    n_val: usize,
    /// `b_vv[k][a * n_val + b]` = bare `B^(k)(val_a, val_b)` in Brueckner basis.
    b_vv: Vec<Vec<Option<Vec<f64>>>>,
    /// `b_cv[k][ic_loc * n_val + v]` = bare `B^(k)(core_c, val_v)` in Brueckner basis.
    b_cv: Vec<Vec<Option<Vec<f64>>>>,
    /// `b_vc[k][v * n_open + ic_loc]` = bare `B^(k)(val_v, core_c)` = `(-1)^{j_v - j_c} b_cv`.
    b_vc: Vec<Vec<Option<Vec<f64>>>>,
    /// `b_cc[k][ic1 * n_open + ic2]` = bare `B^(k)(core_c1, core_c2)`.
    b_cc: Vec<Vec<Option<Vec<f64>>>>,
    /// Map `core_cs_idx -> ic_loc` in `0..n_open`.
    pub(super) core_loc_by_cs: BTreeMap<usize, usize>,
    n_open: usize,
}

impl OpenCoreCoulombFactors {
    pub(super) fn build(
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        open_core_cs_ids: &[usize],
        open_core_shells: &[(usize, usize)],
        n_active_by_kap: &BTreeMap<i32, usize>,
        apply_sigma2: bool,
    ) -> Self {
        let n_val = ci.orbs.len();
        let n_open = open_core_cs_ids.len();
        let k_coul_max = ci.k_coul_max;
        let mut core_loc_by_cs = BTreeMap::new();
        for (loc, &cid) in open_core_cs_ids.iter().enumerate() {
            core_loc_by_cs.insert(cid, loc);
        }

        // Group Brueckner orbitals by kappa for vectorized transformation from DHF virtuals
        struct KapInfo {
            j: f64,
            cs_ids: Vec<usize>,
            ci_ids: Vec<usize>,
            u_mat: Mat<f64>,
        }
        let mut kap_infos = Vec::new();
        for (&kap, ci_ids) in &ci.orbs_by_kap {
            let n_k = ci_ids.len();
            let cs_virt = &eng.cs.virt_by_kap[&kap][..n_k];
            let mut u_mat = Mat::<f64>::zeros(n_k, n_k);
            for (col, &oid) in ci_ids.iter().enumerate() {
                for (row, &c) in ci.orbs[oid].dhf_coeffs.iter().enumerate() {
                    u_mat[(row, col)] = c;
                }
            }
            kap_infos.push(KapInfo {
                j: j_from_kappa(kap),
                cs_ids: cs_virt.to_vec(),
                ci_ids: ci_ids.clone(),
                u_mat,
            });
        }

        let per_k: Vec<_> = (0..=k_coul_max)
            .into_par_iter()
            .map(|k| {
                let rk = eng.cs.rank(k);
                let mut vv: Vec<Option<Vec<f64>>> = vec![None; n_val * n_val];
                let mut cv: Vec<Option<Vec<f64>>> = vec![None; n_open * n_val];
                let mut vc: Vec<Option<Vec<f64>>> = vec![None; n_val * n_open];
                let mut cc: Vec<Option<Vec<f64>>> = vec![None; n_open * n_open];
                if rk == 0 {
                    return (vv, cv, vc, cc);
                }

                // Consistent non-double-counted static RPA screening metric `L_k = (I + M_k)^{-1/2}`
                // across `2v-2v`, `2v-3p1h`, and `3p1h-3p1h` (excluding active `open_core -> active p`
                // from `k = 1` so explicit `3p1h` CI never double-counts dipole core polarization).
                let l_scr: Option<Mat<f64>> = if apply_sigma2 {
                    if ci.cfg.sigma2_no_hp {
                        let ex_sh = if k == 1 { open_core_shells } else { &[] };
                        eng.static_bare_m0_no_hp(k, ex_sh, n_active_by_kap)
                            .map(|m0| screened_metric_sqrt_from_m0(&m0))
                    } else if k == 1 {
                        eng.static_bare_m0_excluding_active(1, open_core_shells, n_active_by_kap)
                            .map(|m0| screened_metric_sqrt_from_m0(&m0))
                    } else {
                        eng.static_bare_m0(k).map(screened_metric_sqrt_from_m0)
                    }
                } else {
                    None
                };

                // 1. `B^(k)(val_a, val_b)` in Brueckner basis (reuse `ci.b_scr[k]` when `k != 1` or `!apply_sigma2`)
                if k != 1 || !apply_sigma2 {
                    vv = ci.b_scr[k].clone();
                } else {
                    for (i1, k1) in kap_infos.iter().enumerate() {
                        let n1 = k1.cs_ids.len();
                        for k2 in kap_infos.iter().skip(i1) {
                            let n2 = k2.cs_ids.len();
                            if eng.cs.b_factor(k, k1.cs_ids[0], k2.cs_ids[0]).is_none() {
                                continue;
                            }
                            let mut slice_buf = Mat::<f64>::zeros(n1, n2);
                            let mut mat_br = Mat::<f64>::zeros(rk, n1 * n2);
                            for alpha in 0..rk {
                                for mu in 0..n1 {
                                    for nu in 0..n2 {
                                        slice_buf[(mu, nu)] = eng
                                            .cs
                                            .b_factor(k, k1.cs_ids[mu], k2.cs_ids[nu])
                                            .unwrap()[alpha];
                                    }
                                }
                                let tmp = crate::linalg::matmul(
                                    &crate::linalg::matmul_tr_a(&k1.u_mat, &slice_buf),
                                    &k2.u_mat,
                                );
                                for p in 0..n1 {
                                    for q in 0..n2 {
                                        mat_br[(alpha, p * n2 + q)] = tmp[(p, q)];
                                    }
                                }
                            }
                            let mat_fin = if let Some(ls) = &l_scr {
                                crate::linalg::matmul(ls, &mat_br)
                            } else {
                                mat_br
                            };
                            let ph = phase_f(k1.j - k2.j);
                            for p in 0..n1 {
                                let gp = k1.ci_ids[p];
                                for q in 0..n2 {
                                    let gq = k2.ci_ids[q];
                                    let mut v = Vec::with_capacity(rk);
                                    for alpha in 0..rk {
                                        v.push(mat_fin[(alpha, p * n2 + q)]);
                                    }
                                    if gp != gq {
                                        let v_tr: Vec<f64> = v.iter().map(|&x| ph * x).collect();
                                        vv[gq * n_val + gp] = Some(v_tr);
                                    }
                                    vv[gp * n_val + gq] = Some(v);
                                }
                            }
                        }
                    }
                }

                // 2. `B^(k)(core_c, val_v)` and `B^(k)(val_v, core_c)` (screened with `L_k`)
                for (loc_c, &cid) in open_core_cs_ids.iter().enumerate() {
                    let jc = eng.cs.orbs[cid].j;
                    for kb in &kap_infos {
                        let nv_k = kb.cs_ids.len();
                        if eng.cs.b_factor(k, cid, kb.cs_ids[0]).is_none() {
                            continue;
                        }
                        let mut raw = Mat::<f64>::zeros(rk, nv_k);
                        for (mu, &oid_cs) in kb.cs_ids.iter().enumerate() {
                            let bf = eng.cs.b_factor(k, cid, oid_cs).unwrap();
                            crate::linalg::mat_col_as_slice_mut(&mut raw, mu).copy_from_slice(bf);
                        }
                        let rot_bare = crate::linalg::matmul(&raw, &kb.u_mat); // rk x nv_k
                        let rot = if let Some(ls) = &l_scr {
                            crate::linalg::matmul(ls, &rot_bare)
                        } else {
                            rot_bare
                        };
                        let ph = phase_f(jc - kb.j);
                        for (q, &gq) in kb.ci_ids.iter().enumerate() {
                            let v = crate::linalg::mat_col_as_slice(&rot, q).to_vec();
                            let v_tr: Vec<f64> = v.iter().map(|&x| ph * x).collect();
                            cv[loc_c * n_val + gq] = Some(v);
                            vc[gq * n_open + loc_c] = Some(v_tr);
                        }
                    }
                }

                // 3. `B^(k)(core_c1, core_c2)` (screened with `L_k`)
                for (loc1, &c1) in open_core_cs_ids.iter().enumerate() {
                    for (loc2, &c2) in open_core_cs_ids.iter().enumerate() {
                        if let Some(bf) = eng.cs.b_factor(k, c1, c2) {
                            let v = if let Some(ls) = &l_scr {
                                let mut out = vec![0.0; rk];
                                for r in 0..rk {
                                    let mut s = 0.0;
                                    for c_idx in 0..rk {
                                        s += ls[(r, c_idx)] * bf[c_idx];
                                    }
                                    out[r] = s;
                                }
                                out
                            } else {
                                bf.to_vec()
                            };
                            cc[loc1 * n_open + loc2] = Some(v);
                        }
                    }
                }

                (vv, cv, vc, cc)
            })
            .collect();

        let mut b_vv = Vec::with_capacity(per_k.len());
        let mut b_cv = Vec::with_capacity(per_k.len());
        let mut b_vc = Vec::with_capacity(per_k.len());
        let mut b_cc = Vec::with_capacity(per_k.len());
        for (vv, cv, vc, cc) in per_k {
            b_vv.push(vv);
            b_cv.push(cv);
            b_vc.push(vc);
            b_cc.push(cc);
        }
        Self { k_coul_max, n_val, b_vv, b_cv, b_vc, b_cc, core_loc_by_cs, n_open }
    }

    #[inline]
    pub(super) fn dot_opt(a: Option<&Vec<f64>>, b: Option<&Vec<f64>>) -> f64 {
        let (Some(va), Some(vb)) = (a, b) else {
            return 0.0;
        };
        va.iter().zip(vb.iter()).map(|(&x, &y)| x * y).sum()
    }

    #[inline]
    pub(super) fn b_vv(&self, k: usize, a: usize, b: usize) -> Option<&Vec<f64>> {
        self.b_vv.get(k)?.get(a * self.n_val + b)?.as_ref()
    }
    #[inline]
    fn b_cv(&self, k: usize, c_loc: usize, v: usize) -> Option<&Vec<f64>> {
        self.b_cv.get(k)?.get(c_loc * self.n_val + v)?.as_ref()
    }
    #[inline]
    pub(super) fn b_vc(&self, k: usize, v: usize, c_loc: usize) -> Option<&Vec<f64>> {
        self.b_vc.get(k)?.get(v * self.n_open + c_loc)?.as_ref()
    }
    #[inline]
    fn b_cc(&self, k: usize, c1: usize, c2: usize) -> Option<&Vec<f64>> {
        self.b_cc.get(k)?.get(c1 * self.n_open + c2)?.as_ref()
    }

    /// Exact particle-hole interaction `<(p' c'^{-1}) J | V | (p c^{-1}) J>` (`3p1h <-> 3p1h`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn v_ph_j(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        p1: usize,
        c1_cs: usize,
        p2: usize,
        c2_cs: usize,
        j_tot: usize,
    ) -> f64 {
        let op1 = &ci.orbs[p1];
        let oc1 = &eng.cs.orbs[c1_cs];
        let op2 = &ci.orbs[p2];
        let oc2 = &eng.cs.orbs[c2_cs];
        let l1 = self.core_loc_by_cs[&c1_cs];
        let l2 = self.core_loc_by_cs[&c2_cs];
        let jf = j_tot as f64;

        // Direct (RPA annihilation) term at k = J: +(1/(2J+1)) * (-1)^{J} * (B_J(p1, c1) . B_J(p2, c2))
        // Wait: check sign `B_J(p1, c1) . B_J(c2, p2)` vs `B_J(p1, c1) . B_J(p2, c2)`:
        // Since `B_J(p2, c2) = (-1)^{j_p2 - j_c2} B_J(c2, p2)`, direct vertex product is
        // `+(1/(2J+1)) * (B_J(p1, c1) . B_J(p2, c2))` (strictly positive on diagonal p1=p2, c1=c2!).
        let dir = if j_tot <= self.k_coul_max {
            Self::dot_opt(self.b_vc(j_tot, p1, l1), self.b_vc(j_tot, p2, l2))
                / ((2 * j_tot + 1) as f64)
        } else {
            0.0
        };

        // Exchange (particle-hole Coulomb attraction) sum over k:
        // `- sum_k (-1)^{k + j_p2 + j_c2 + J} {j_p1 j_c1 J; j_c2 j_p2 k} (B_k(p1, p2) . B_k(c2, c1))`
        let k_lo = op1.l.abs_diff(op2.l).max(oc1.l.abs_diff(oc2.l));
        let k_hi = (op1.l + op2.l).min(oc1.l + oc2.l).min(self.k_coul_max);
        let mut ex = 0.0;
        for k in k_lo..=k_hi {
            if !(op1.l + op2.l + k).is_multiple_of(2) || !(oc1.l + oc2.l + k).is_multiple_of(2) {
                continue;
            }
            let w6 = wigner6j(op1.j, oc1.j, jf, oc2.j, op2.j, k as f64);
            if w6 == 0.0 {
                continue;
            }
            let dot = Self::dot_opt(self.b_vv(k, p1, p2), self.b_cc(k, l2, l1));
            let ph_k = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
            ex -= ph_k * phase_f(op2.j + oc2.j + jf) * w6 * dot;
        }
        dir + ex
    }

    /// Exact coupling `<(a b) J |_A V | (p c^{-1})_J (v^2)_0; J>` (`2v <-> 3p1h`).
    #[allow(clippy::too_many_arguments)]
    fn v_2v_3p1h_j(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        a: usize,
        b: usize,
        p: usize,
        c_cs: usize,
        v: usize,
        j_tot: usize,
    ) -> f64 {
        let oa = &ci.orbs[a];
        let op = &ci.orbs[p];
        let oc = &eng.cs.orbs[c_cs];
        let ov = &ci.orbs[v];
        let c_loc = self.core_loc_by_cs[&c_cs];
        let jf = j_tot as f64;
        let eta_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };

        let mut total = 0.0;

        // Removing one electron from the normalized (v²)₀ pair gives the
        // time-reversed partner with amplitude sqrt(2 / (2j_v + 1)).
        let pair_amplitude = (2.0 / (2.0 * ov.j + 1.0)).sqrt();
        let eval_spec_v = |b_act: usize, sig_vb: f64| -> f64 {
            let ob_act = &ci.orbs[b_act];
            let ph_vb = phase_f(ov.j + ob_act.j - jf);
            let dir = if j_tot <= self.k_coul_max {
                Self::dot_opt(self.b_vv(j_tot, b_act, v), self.b_vc(j_tot, p, c_loc))
                    / ((2 * j_tot + 1) as f64)
            } else {
                0.0
            };
            let k_lo = ob_act.l.abs_diff(op.l).max(oc.l.abs_diff(ov.l));
            let k_hi = (ob_act.l + op.l).min(oc.l + ov.l).min(self.k_coul_max);
            let mut ex = 0.0;
            for k in k_lo..=k_hi {
                if !(ob_act.l + op.l + k).is_multiple_of(2) || !(oc.l + ov.l + k).is_multiple_of(2)
                {
                    continue;
                }
                let w6 = wigner6j(ob_act.j, ov.j, jf, oc.j, op.j, k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let dot = Self::dot_opt(self.b_vv(k, b_act, p), self.b_cv(k, c_loc, v));
                let ph_k = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                ex -= ph_k * phase_f(op.j + oc.j + jf) * w6 * dot;
            }
            -sig_vb * ph_vb * (dir + ex)
        };

        if a == v {
            total += eval_spec_v(b, 1.0);
        }
        if b == v && a != b {
            total += eval_spec_v(a, -phase_f(oa.j + ov.j - jf));
        }

        // With p unchanged, transfer (v²)₀ to (b_act,c)₀. Coupling to
        // zero requires j_b = j_c, and parity requires l_b = l_c.
        let eval_spec_p = |b_act: usize, sig_pb: f64| -> f64 {
            let ob_act = &ci.orbs[b_act];
            if ob_act.kappa != oc.kappa {
                return 0.0;
            }
            let mut transfer = 0.0;
            for k in oc.l.abs_diff(ov.l)..=(oc.l + ov.l).min(self.k_coul_max) {
                if (oc.l + ov.l + k).is_multiple_of(2) {
                    let dot = Self::dot_opt(self.b_vv(k, b_act, v), self.b_cv(k, c_loc, v));
                    transfer += phase_f(k as f64) * dot;
                }
            }
            -sig_pb * transfer / (2.0 * oc.j + 1.0)
        };

        if a == p {
            total += eval_spec_p(b, 1.0);
        }
        if b == p && a != b {
            total += eval_spec_p(a, -phase_f(oa.j + op.j - jf));
        }

        eta_ab * pair_amplitude * total
    }

    /// Mean field of a normalized scalar pair. Each magnetic substate has occupation
    /// 2/(2j_q+1), including partially filled subshells with j_q > 1/2.
    fn v_pair_mean_field_val(&self, ci: &DivalentCiSpace, q_id: usize, u: usize, w: usize) -> f64 {
        let ou = &ci.orbs[u];
        let ow = &ci.orbs[w];
        let oq = &ci.orbs[q_id];
        if ou.kappa != ow.kappa {
            return 0.0;
        }
        let d0 = Self::dot_opt(self.b_vv(0, u, w), self.b_vv(0, q_id, q_id));
        let gq = 2.0 * oq.j + 1.0;
        let gu = 2.0 * ou.j + 1.0;
        let dir = 2.0 * d0 / (gq * gu).sqrt();
        let k_lo = ou.l.abs_diff(oq.l);
        let k_hi = (ou.l + oq.l).min(self.k_coul_max);
        let ph_ex = phase_f(ou.j - oq.j);
        let mut ex = 0.0;
        for k in k_lo..=k_hi {
            if !(ou.l + oq.l + k).is_multiple_of(2) {
                continue;
            }
            let dex = Self::dot_opt(self.b_vv(k, u, q_id), self.b_vv(k, q_id, w));
            ex -= 2.0 * ph_ex * dex / (gq * gu);
        }
        dir + ex
    }

    /// Scalar-pair mean-field potential `<c1 | V_{q^2} | c2>`
    /// between core orbitals `c1, c2` of identical `kappa`.
    fn v_pair_mean_field_core(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        q_id: usize,
        c1_cs: usize,
        c2_cs: usize,
    ) -> f64 {
        let oc1 = &eng.cs.orbs[c1_cs];
        let oc2 = &eng.cs.orbs[c2_cs];
        let oq = &ci.orbs[q_id];
        if oc1.kappa != oc2.kappa {
            return 0.0;
        }
        let l1 = self.core_loc_by_cs[&c1_cs];
        let l2 = self.core_loc_by_cs[&c2_cs];
        let d0 = Self::dot_opt(self.b_cc(0, l1, l2), self.b_vv(0, q_id, q_id));
        let gq = 2.0 * oq.j + 1.0;
        let gu = 2.0 * oc1.j + 1.0;
        let dir = 2.0 * d0 / (gq * gu).sqrt();
        let k_lo = oc1.l.abs_diff(oq.l);
        let k_hi = (oc1.l + oq.l).min(self.k_coul_max);
        let ph_ex = phase_f(oc1.j - oq.j);
        let mut ex = 0.0;
        for k in k_lo..=k_hi {
            if !(oc1.l + oq.l + k).is_multiple_of(2) {
                continue;
            }
            let dex = Self::dot_opt(self.b_cv(k, l1, q_id), self.b_vc(k, q_id, l2));
            ex -= 2.0 * ph_ex * dex / (gq * gu);
        }
        dir + ex
    }

    /// Exact RPA backward (`2p2h` ground-state correlation) matrix element
    /// `B^{(J)}_{(p1 c1), (p2 c2)} = (1/(2J+1)) (B_J(p1,c1) . B_J(p2,c2))
    ///   - sum_k (-1)^{k + J + 1} {j_p1 J j_c1; j_p2 k j_c2} (B_k(p1,c2) . B_k(p2,c1))`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn b_ph_j(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        p1: usize,
        c1_cs: usize,
        p2: usize,
        c2_cs: usize,
        j_tot: usize,
    ) -> f64 {
        let op1 = &ci.orbs[p1];
        let oc1 = &eng.cs.orbs[c1_cs];
        let op2 = &ci.orbs[p2];
        let oc2 = &eng.cs.orbs[c2_cs];
        let l1 = self.core_loc_by_cs[&c1_cs];
        let l2 = self.core_loc_by_cs[&c2_cs];
        let jf = j_tot as f64;

        let dir = if j_tot <= self.k_coul_max {
            Self::dot_opt(self.b_vc(j_tot, p1, l1), self.b_vc(j_tot, p2, l2))
                / ((2 * j_tot + 1) as f64)
        } else {
            0.0
        };

        let k_lo = op1.l.abs_diff(oc2.l).max(op2.l.abs_diff(oc1.l));
        let k_hi = (op1.l + oc2.l).min(op2.l + oc1.l).min(self.k_coul_max);
        let mut ex = 0.0;
        for k in k_lo..=k_hi {
            if !(op1.l + oc2.l + k).is_multiple_of(2) || !(op2.l + oc1.l + k).is_multiple_of(2) {
                continue;
            }
            let w6 = wigner6j(op1.j, jf, oc1.j, op2.j, k as f64, oc2.j);
            if w6 == 0.0 {
                continue;
            }
            let dot = Self::dot_opt(self.b_vc(k, p1, l2), self.b_vc(k, p2, l1));
            let ph = if (k + j_tot + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
            ex -= ph * w6 * dot;
        }
        dir + ex
    }

    /// Exact RPA backward coupling `B_{2v, 3p}` between a `2v` excitation `|(a, b) J>`
    /// (when `a == v` or `b == v`, representing `b_act v^{-1}` out of `(v^2)_{0^+}`) and
    /// a `3p1h` core excitation `|(p c^{-1})_J (v^2)_0; J>`.
    #[allow(clippy::too_many_arguments)]
    fn b_2v_3p1h_j(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        a: usize,
        b: usize,
        p: usize,
        c_cs: usize,
        v: usize,
        j_tot: usize,
    ) -> f64 {
        let oa = &ci.orbs[a];
        let op = &ci.orbs[p];
        let oc = &eng.cs.orbs[c_cs];
        let ov = &ci.orbs[v];
        let c_loc = self.core_loc_by_cs[&c_cs];
        let jf = j_tot as f64;
        let eta_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };

        let eval_spec_v = |b_act: usize, sig_vb: f64| -> f64 {
            let ob_act = &ci.orbs[b_act];
            let ph_vb = phase_f(ov.j + ob_act.j - jf);
            let dir = if j_tot <= self.k_coul_max {
                Self::dot_opt(self.b_vv(j_tot, b_act, v), self.b_vc(j_tot, p, c_loc))
                    / ((2 * j_tot + 1) as f64)
            } else {
                0.0
            };
            let k_lo = ob_act.l.abs_diff(oc.l).max(op.l.abs_diff(ov.l));
            let k_hi = (ob_act.l + oc.l).min(op.l + ov.l).min(self.k_coul_max);
            let mut ex = 0.0;
            for k in k_lo..=k_hi {
                if !(ob_act.l + oc.l + k).is_multiple_of(2) || !(op.l + ov.l + k).is_multiple_of(2)
                {
                    continue;
                }
                let w6 = wigner6j(ob_act.j, jf, ov.j, op.j, k as f64, oc.j);
                if w6 == 0.0 {
                    continue;
                }
                let dot = Self::dot_opt(self.b_vc(k, b_act, c_loc), self.b_vv(k, p, v));
                let ph = if (k + j_tot + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                ex -= ph * w6 * dot;
            }
            -sig_vb * ph_vb * (dir + ex)
        };

        let mut total = 0.0;
        if a == v {
            total += eval_spec_v(b, 1.0);
        }
        if b == v && a != b {
            total += eval_spec_v(a, -phase_f(oa.j + ov.j - jf));
        }
        let pair_amplitude = (2.0 / (2.0 * ov.j + 1.0)).sqrt();
        eta_ab * pair_amplitude * total
    }

    /// Exact `2v <-> 4p1h` coupling `<(a b) J |_A V | (p c^{-1})_J (s p_0)_{0^-}; J>` (`J = 1^+`),
    /// for `p != s` and `p != p_0`.
    #[allow(clippy::too_many_arguments)]
    fn v_2v_4p1h_j(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        a: usize,
        b: usize,
        p: usize,
        c_cs: usize,
        s_id: usize,
        p0_id: usize,
        j_tot: usize,
    ) -> f64 {
        let oa = &ci.orbs[a];
        let op = &ci.orbs[p];
        let oc = &eng.cs.orbs[c_cs];
        let os = &ci.orbs[s_id];
        let op0 = &ci.orbs[p0_id];
        let c_loc = self.core_loc_by_cs[&c_cs];
        let jf = j_tot as f64;
        let eta_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let inv_sq2 = std::f64::consts::FRAC_1_SQRT_2;

        // Spectator `q_spec` (`s` or `p_0`) pulled to left of `(q_spec, q_act)_{0^-}`, leaving
        // `b_act` interacting with `q_act` and `(p c^{-1})_J`.
        let eval_spec_q = |b_act: usize, sig_qb: f64, q_act_id: usize| -> f64 {
            let ob_act = &ci.orbs[b_act];
            let oq = &ci.orbs[q_act_id];
            let ph_qb = phase_f(oq.j + ob_act.j - jf);
            let dir = if j_tot <= self.k_coul_max {
                Self::dot_opt(self.b_vv(j_tot, b_act, q_act_id), self.b_vc(j_tot, p, c_loc))
                    / ((2 * j_tot + 1) as f64)
            } else {
                0.0
            };
            let k_lo = ob_act.l.abs_diff(op.l).max(oc.l.abs_diff(oq.l));
            let k_hi = (ob_act.l + op.l).min(oc.l + oq.l).min(self.k_coul_max);
            let mut ex = 0.0;
            for k in k_lo..=k_hi {
                if !(ob_act.l + op.l + k).is_multiple_of(2) || !(oc.l + oq.l + k).is_multiple_of(2)
                {
                    continue;
                }
                let w6 = wigner6j(ob_act.j, oq.j, jf, oc.j, op.j, k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let dot = Self::dot_opt(self.b_vv(k, b_act, p), self.b_cv(k, c_loc, q_act_id));
                let ph_k = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                ex -= ph_k * phase_f(op.j + oc.j + jf) * w6 * dot;
            }
            -inv_sq2 * sig_qb * ph_qb * (dir + ex)
        };

        let mut total = 0.0;
        // Case 1: spectator `s` -> active `p_0`
        if a == s_id {
            total += eval_spec_q(b, 1.0, p0_id);
        }
        if b == s_id && a != b {
            total += eval_spec_q(a, -phase_f(oa.j + os.j - jf), p0_id);
        }
        // Case 2: spectator `p_0` -> active `s` (`|(p_0, s)_0> = +|(s, p_0)_0>`)
        if a == p0_id {
            total += eval_spec_q(b, 1.0, s_id);
        }
        if b == p0_id && a != b {
            total += eval_spec_q(a, -phase_f(oa.j + op0.j - jf), s_id);
        }

        // Case 3: spectator `p` -> `J = 0^-` pair transfer `<(c, b_act) 0^- | V | (s, p_0) 0^->_A`
        let eval_spec_p = |b_act: usize, sig_pb: f64| -> f64 {
            let ob_act = &ci.orbs[b_act];
            if (ob_act.j - oc.j).abs() > 1.0e-9 || (ob_act.l + oc.l) % 2 != 1 {
                return 0.0;
            }
            let v_dir_0 = |q1_id: usize, q2_id: usize| -> f64 {
                let oq1 = &ci.orbs[q1_id];
                let oq2 = &ci.orbs[q2_id];
                let k_lo = oc.l.abs_diff(oq1.l).max(ob_act.l.abs_diff(oq2.l));
                let k_hi = (oc.l + oq1.l).min(ob_act.l + oq2.l).min(self.k_coul_max);
                if k_lo > k_hi {
                    return 0.0;
                }
                let ph = phase_f(ob_act.j + oq1.j);
                let mut s = 0.0;
                for k in k_lo..=k_hi {
                    if !(oc.l + oq1.l + k).is_multiple_of(2)
                        || !(ob_act.l + oq2.l + k).is_multiple_of(2)
                    {
                        continue;
                    }
                    let w6 = wigner6j(oc.j, ob_act.j, 0.0, oq2.j, oq1.j, k as f64);
                    if w6 == 0.0 {
                        continue;
                    }
                    let dot = Self::dot_opt(self.b_cv(k, c_loc, q1_id), self.b_vv(k, b_act, q2_id));
                    s += w6 * dot;
                }
                ph * s
            };
            // `-(-1)^{j_s + j_p0 - 0} = +1` -> direct and exchange add with `+` sign!
            let v_pair_0 = v_dir_0(s_id, p0_id) + v_dir_0(p0_id, s_id);
            -sig_pb * v_pair_0 / (2.0 * oc.j + 1.0).sqrt()
        };
        if a == p {
            total += eval_spec_p(b, 1.0);
        }
        if b == p && a != b {
            total += eval_spec_p(a, -phase_f(oa.j + op.j - jf));
        }

        eta_ab * total
    }

    /// Exact RPA backward coupling `B_{2v, 4p}` between a `2v` excitation `|(a, b) J>`
    /// (relative to `|(s, p_0)_{0^-}>`) and a `4p1h` core excitation `|(p c^{-1})_J (s p_0)_0; J>`.
    #[allow(clippy::too_many_arguments)]
    fn b_2v_4p1h_j(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        a: usize,
        b: usize,
        p: usize,
        c_cs: usize,
        s_id: usize,
        p0_id: usize,
        j_tot: usize,
    ) -> f64 {
        let oa = &ci.orbs[a];
        let op = &ci.orbs[p];
        let oc = &eng.cs.orbs[c_cs];
        let os = &ci.orbs[s_id];
        let op0 = &ci.orbs[p0_id];
        let c_loc = self.core_loc_by_cs[&c_cs];
        let jf = j_tot as f64;
        let eta_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let inv_sq2 = std::f64::consts::FRAC_1_SQRT_2;

        let eval_spec_q = |b_act: usize, sig_qb: f64, q_act_id: usize| -> f64 {
            let ob_act = &ci.orbs[b_act];
            let oq = &ci.orbs[q_act_id];
            let ph_qb = phase_f(oq.j + ob_act.j - jf);
            let dir = if j_tot <= self.k_coul_max {
                Self::dot_opt(self.b_vv(j_tot, b_act, q_act_id), self.b_vc(j_tot, p, c_loc))
                    / ((2 * j_tot + 1) as f64)
            } else {
                0.0
            };
            let k_lo = ob_act.l.abs_diff(oc.l).max(op.l.abs_diff(oq.l));
            let k_hi = (ob_act.l + oc.l).min(op.l + oq.l).min(self.k_coul_max);
            let mut ex = 0.0;
            for k in k_lo..=k_hi {
                if !(ob_act.l + oc.l + k).is_multiple_of(2) || !(op.l + oq.l + k).is_multiple_of(2)
                {
                    continue;
                }
                let w6 = wigner6j(ob_act.j, jf, oq.j, op.j, k as f64, oc.j);
                if w6 == 0.0 {
                    continue;
                }
                let dot = Self::dot_opt(self.b_vc(k, b_act, c_loc), self.b_vv(k, p, q_act_id));
                let ph = if (k + j_tot + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                ex -= ph * w6 * dot;
            }
            -inv_sq2 * sig_qb * ph_qb * (dir + ex)
        };

        let mut total = 0.0;
        if a == s_id {
            total += eval_spec_q(b, 1.0, p0_id);
        }
        if b == s_id && a != b {
            total += eval_spec_q(a, -phase_f(oa.j + os.j - jf), p0_id);
        }
        if a == p0_id {
            total += eval_spec_q(b, 1.0, s_id);
        }
        if b == p0_id && a != b {
            total += eval_spec_q(a, -phase_f(oa.j + op0.j - jf), s_id);
        }
        eta_ab * total
    }
}

/// Shared open-core intermediates (`OpenCoreCoulombFactors`, correlated core-hole quasiparticle
/// energies, and non-double-counted `Sigma_2^(cp,ex)+hh`) reused across `1^-` (`2v+3p1h`) and
/// `1^+` (`2v+4p1h`) sectors.
pub(super) struct OpenCoreWorkspace {
    pub(super) open_core_cs_ids: Vec<usize>,
    pub(super) open_core_df_map: BTreeMap<usize, usize>,
    pub(super) core_hole_energies: BTreeMap<usize, f64>,
    pub(super) ocf: OpenCoreCoulombFactors,
}

/// Return signed IP quasiholes indexed in the full correlation space. Both spin-orbit
/// partners of each requested closed subshell must be present in the active core.
pub(super) fn clock_ip_core_holes(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    cfg: &DivalentClock4cConfig,
) -> Result<Option<BTreeMap<usize, CbsIpHoleState>>, String> {
    if !cfg.use_ip_ccsd_core_holes || cfg.open_core_shells.is_empty() {
        return Ok(None);
    }
    let ids: Vec<_> = eng
        .cs
        .core_indices
        .iter()
        .copied()
        .filter(|&id| {
            let o = &eng.cs.orbs[id];
            cfg.open_core_shells.contains(&(o.n, o.l))
        })
        .collect();
    for &(n, l) in &cfg.open_core_shells {
        let count = ids
            .iter()
            .filter(|&&id| {
                let o = &eng.cs.orbs[id];
                (o.n, o.l) == (n, l)
            })
            .count();
        let expected = if l == 0 { 1 } else { 2 };
        if count != expected {
            return Err(format!(
                "incomplete CBS-IP-CCSD clock shell n={n} l={l} in the active core"
            ));
        }
    }
    let mut ip = CbsIpHoleConfig::default();
    ip.l_ip = ip.l_ip.min(eng.cfg.l_max);
    ip.n_virt_ip = ip.n_virt_ip.min(eng.cfg.n_virt_per_kappa);
    solve_cbs_ip_ccsd_core_holes(df, eng, &ids, &ip).map(Some)
}

impl OpenCoreWorkspace {
    pub(super) fn build(
        df: &DiracFockAtom,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        open_core_shells: &[(usize, usize)],
        ip_holes: Option<&BTreeMap<usize, CbsIpHoleState>>,
    ) -> Option<Self> {
        Self::try_build(df, eng, ci, open_core_shells, ip_holes)
            .expect("open-core workspace calculation failed")
    }

    pub(super) fn try_build(
        df: &DiracFockAtom,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        open_core_shells: &[(usize, usize)],
        ip_holes: Option<&BTreeMap<usize, CbsIpHoleState>>,
    ) -> Result<Option<Self>, String> {
        if open_core_shells.is_empty() {
            return Ok(None);
        }
        let mut open_core_cs_ids: Vec<usize> = Vec::new();
        let mut open_core_df_map: BTreeMap<usize, usize> = BTreeMap::new();
        for &cid in &eng.cs.core_indices {
            let oc = &eng.cs.orbs[cid];
            if open_core_shells.contains(&(oc.n, oc.l)) {
                if let Some(df_idx) = df
                    .core_orbitals
                    .iter()
                    .position(|o| o.n == oc.n && o.l == oc.l && o.kappa == oc.kappa)
                {
                    open_core_cs_ids.push(cid);
                    open_core_df_map.insert(cid, df_idx);
                }
            }
        }
        if open_core_cs_ids.is_empty() {
            return Ok(None);
        }
        let core_hole_energies: BTreeMap<usize, f64> = if let Some(ip_holes) = ip_holes {
            open_core_cs_ids.iter().map(|&c| (c, ip_holes[&c].e_hole_cbs_au)).collect()
        } else if ci.cfg.include_sigma1 {
            eng.try_solve_core_hole_energies(&open_core_cs_ids)?
        } else {
            open_core_cs_ids.iter().map(|&cid| (cid, eng.cs.orbs[cid].energy_au)).collect()
        };
        let mut n_active_by_kap: BTreeMap<i32, usize> = BTreeMap::new();
        for (&kap, ids) in &ci.orbs_by_kap {
            n_active_by_kap.insert(kap, ids.len());
        }
        let apply_sigma2 = ci.cfg.include_sigma2 && !df.core_orbitals.is_empty();
        let ocf = OpenCoreCoulombFactors::build(
            eng,
            ci,
            &open_core_cs_ids,
            open_core_shells,
            &n_active_by_kap,
            apply_sigma2,
        );
        Ok(Some(Self { open_core_cs_ids, open_core_df_map, core_hole_energies, ocf }))
    }

    /// Different pair parents can share a particle with the other side's pair.
    /// A single shared electron leaves a scalar pair transfer. Two shared electrons
    /// also leave an interacting particle and hole, recoupled over their rank K.
    fn crossed_pair_coupling(
        &self,
        eng: &SigmaInfEngine,
        ci: &DivalentCiSpace,
        left: OpenCore3p1hCsf,
        right: OpenCore3p1hCsf,
    ) -> f64 {
        let (p, c, v) = (left.p_ci_idx, left.core_cs_idx, left.spec_pair_orb_id);
        let (q, d, w) = (right.p_ci_idx, right.core_cs_idx, right.spec_pair_orb_id);
        let ov = &ci.orbs[v];
        let ow = &ci.orbs[w];
        let gv = 2.0 * ov.j + 1.0;
        let gw = 2.0 * ow.j + 1.0;
        let mut val = 0.0;
        if c == d {
            if p == w && ci.orbs[q].kappa == ow.kappa {
                val -= 2.0_f64.sqrt() / gw * ci.v_anti_j(v, v, q, w, 0);
            }
            if q == v && ci.orbs[p].kappa == ov.kappa {
                val -= 2.0_f64.sqrt() / gv * ci.v_anti_j(w, w, p, v, 0);
            }
        }
        if p != w || q != v {
            return val;
        }

        // At M=0 the original unpaired magnetic labels equal their hole labels.
        // Contract those two particles with the opposite pairs. This exchanges the
        // order of the common electrons once. The residual particles have -m2, -m1.
        let jc = eng.cs.orbs[c].j;
        let jd = eng.cs.orbs[d].j;
        let k_lo = (ov.j - jc).abs().max((ow.j - jd).abs()) as usize;
        let k_hi = (ov.j + jc).min(ow.j + jd) as usize;
        for k in k_lo..=k_hi {
            let vph = self.ocf.v_ph_j(eng, ci, v, c, w, d, k);
            if vph == 0.0 {
                continue;
            }
            let rank = k as f64;
            let m1_max = (2.0 * ow.j.min(jc)) as i32;
            let m2_max = (2.0 * ov.j.min(jd)) as i32;
            for m1_2 in (-m1_max..=m1_max).step_by(2) {
                let m1 = 0.5 * f64::from(m1_2);
                let cg1 = clebsch_gordan(ow.j, m1, jc, -m1, 1.0, 0.0);
                for m2_2 in (-m2_max..=m2_max).step_by(2) {
                    let m2 = 0.5 * f64::from(m2_2);
                    let m = -m1 - m2;
                    let cg2 = clebsch_gordan(ov.j, m2, jd, -m2, 1.0, 0.0);
                    let left_k = clebsch_gordan(ov.j, -m2, jc, -m1, rank, m);
                    let right_k = clebsch_gordan(ow.j, -m1, jd, -m2, rank, m);
                    let pair_amplitudes = 2.0 * phase_f(ov.j - m2 + ow.j - m1) / (gv * gw).sqrt();
                    val -= cg1 * cg2 * left_k * right_k * pair_amplitudes * vph;
                }
            }
        }
        val
    }

    fn v_2v_anti_j1(&self, ci: &DivalentCiSpace, a: usize, b: usize, c: usize, d: usize) -> f64 {
        let v_dir = |ia: usize, ib: usize, ic: usize, id: usize| -> f64 {
            let oa = &ci.orbs[ia];
            let ob = &ci.orbs[ib];
            let oc = &ci.orbs[ic];
            let od = &ci.orbs[id];
            let k_lo = oa.l.abs_diff(oc.l).max(ob.l.abs_diff(od.l));
            let k_hi = (oa.l + oc.l).min(ob.l + od.l).min(ci.k_coul_max);
            if k_lo > k_hi {
                return 0.0;
            }
            let ph = phase_f(ob.j + oc.j + 1.0);
            let mut sum = 0.0;
            for k in k_lo..=k_hi {
                if !(oa.l + oc.l + k).is_multiple_of(2) || !(ob.l + od.l + k).is_multiple_of(2) {
                    continue;
                }
                let (Some(bac), Some(bbd)) = (self.ocf.b_vv(k, ia, ic), self.ocf.b_vv(k, ib, id))
                else {
                    continue;
                };
                let w6 = wigner6j(oa.j, ob.j, 1.0, od.j, oc.j, k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let dot: f64 = bac.iter().zip(bbd.iter()).map(|(&x, &y)| x * y).sum();
                sum += w6 * dot;
            }
            ph * sum
        };
        let norm_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let norm_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let v1 = v_dir(a, b, c, d);
        let ex_sign = -phase_f(ci.orbs[c].j + ci.orbs[d].j - 1.0);
        let v2 = v_dir(a, b, d, c);
        let mut total = norm_ab * norm_cd * (v1 + ex_sign * v2);
        if let Some(extra) = &ci.sigma2_extra {
            total += extra.s2_cp_ex_anti_j(&ci.orbs, a, b, c, d, 1);
            total += extra.s2_hh_anti_j(&ci.orbs, a, b, c, d, 1);
        }
        total
    }
}

pub(super) fn open_core_spectator_ids(
    ci: &DivalentCiSpace,
    s0: &CiSectorSolution,
    correlate: bool,
) -> Vec<usize> {
    if !correlate {
        return vec![ci.target_orbital(-1).expect("missing lowest s1/2 orbital").id];
    }
    s0.csfs
        .iter()
        .enumerate()
        .filter_map(|(i, &(v, w))| {
            let o = &ci.orbs[v];
            (v == w && ((o.ord == 0 && o.l <= 2) || s0.eigvecs[(i, 0)].abs() >= 0.01)).then_some(v)
        })
        .collect()
}

/// Assemble the `J = 1^-` multireference `2v + 3p1h` Hamiltonian `H` and MR-RPA backward
/// (`2p2h` ground-state correlation) coupling matrix `B`.
///
/// For a Sigma_1 calculation with a reference energy, evaluate the static Schur
/// correction using the full pair-mixed (A33 ± B33 - E_ref) resolvents. The direct
/// rank-one vertex retains interference between pair parents. Its scalar one-body
/// trace connects equal spectators and equal active kappa.
#[allow(clippy::type_complexity)]
pub(super) fn assemble_sector_1o_open_core_ab(
    eng: &SigmaInfEngine,
    ci: &DivalentCiSpace,
    ws: &OpenCoreWorkspace,
    spectator_ids: &[usize],
    dc_ref_energy_au: Option<f64>,
) -> (Vec<(usize, usize)>, Vec<OpenCore3p1hCsf>, Mat<f64>, Mat<f64>) {
    let csfs_2v = ci.enumerate_csfs(1, 1);
    let n_2v = csfs_2v.len();

    let mut csfs_3p1h: Vec<OpenCore3p1hCsf> = Vec::new();
    for &cid in &ws.open_core_cs_ids {
        let oc = &eng.cs.orbs[cid];
        let df_idx = ws.open_core_df_map[&cid];
        for op in &ci.orbs {
            if (oc.l + op.l) % 2 != 1 {
                continue;
            }
            if (oc.j - op.j).abs() > 1.0 + 1.0e-9 || oc.j + op.j < 1.0 - 1.0e-9 {
                continue;
            }
            for &v in spectator_ids.iter().filter(|&&v| v != op.id) {
                csfs_3p1h.push(OpenCore3p1hCsf {
                    core_cs_idx: cid,
                    core_df_idx: df_idx,
                    p_ci_idx: op.id,
                    spec_pair_orb_id: v,
                    core_n: oc.n,
                    core_l: oc.l,
                    core_j: oc.j,
                });
            }
        }
    }
    let n_3p = csfs_3p1h.len();
    let n_tot = n_2v + n_3p;
    let mut h_mat = Mat::<f64>::zeros(n_tot, n_tot);
    let mut b_mat = Mat::<f64>::zeros(n_tot, n_tot);

    // 1. `2v-2v` block (`H` only; `B_{2v,2v} = 0` since valence-valence `2p2h` is already in `0^+` FCI!)
    let rows_2v: Vec<Vec<f64>> = (0..n_2v)
        .into_par_iter()
        .map(|i| {
            let (a, b) = csfs_2v[i];
            let mut row = vec![0.0; n_2v - i];
            row[0] = ci.orbs[a].energy_au + ci.orbs[b].energy_au + ws.v_2v_anti_j1(ci, a, b, a, b);
            for (off, &(c, d)) in csfs_2v.iter().enumerate().skip(i + 1) {
                row[off - i] = ws.v_2v_anti_j1(ci, a, b, c, d);
            }
            row
        })
        .collect();
    for (i, row) in rows_2v.into_iter().enumerate() {
        h_mat[(i, i)] = row[0];
        for (k, val) in row.into_iter().enumerate().skip(1) {
            h_mat[(i, i + k)] = val;
            h_mat[(i + k, i)] = val;
        }
    }

    // 2. `2v-3p1h` forward (`H`) and backward (`B`) coupling blocks
    let blk_2v_3p: Vec<Vec<(f64, f64)>> = (0..n_2v)
        .into_par_iter()
        .map(|i| {
            let (a, b) = csfs_2v[i];
            csfs_3p1h
                .iter()
                .map(|csf| {
                    let va = ws.ocf.v_2v_3p1h_j(
                        eng,
                        ci,
                        a,
                        b,
                        csf.p_ci_idx,
                        csf.core_cs_idx,
                        csf.spec_pair_orb_id,
                        1,
                    );
                    let vb = ws.ocf.b_2v_3p1h_j(
                        eng,
                        ci,
                        a,
                        b,
                        csf.p_ci_idx,
                        csf.core_cs_idx,
                        csf.spec_pair_orb_id,
                        1,
                    );
                    (va, vb)
                })
                .collect()
        })
        .collect();
    for (i, row) in blk_2v_3p.into_iter().enumerate() {
        for (j, (va, vb)) in row.into_iter().enumerate() {
            h_mat[(i, n_2v + j)] = va;
            h_mat[(n_2v + j, i)] = va;
            b_mat[(i, n_2v + j)] = vb;
            b_mat[(n_2v + j, i)] = vb;
        }
    }

    // 3. `3p1h-3p1h` forward (`H`) and backward (`B`) blocks
    // Pair energies and transfers use the same scalar two-valence Hamiltonian as the ground state.
    let pair_v: BTreeMap<_, _> = spectator_ids
        .iter()
        .flat_map(|&v| spectator_ids.iter().map(move |&w| ((v, w), ci.v_anti_j(v, v, w, w, 0))))
        .collect();
    for (i, &left) in csfs_3p1h.iter().enumerate() {
        let (p, c, v) = (left.p_ci_idx, left.core_cs_idx, left.spec_pair_orb_id);
        for (j, &right) in csfs_3p1h.iter().enumerate().skip(i) {
            let (q, d, w) = (right.p_ci_idx, right.core_cs_idx, right.spec_pair_orb_id);
            let (mut val, mut back) = (0.0, 0.0);
            if v == w {
                val = ws.ocf.v_ph_j(eng, ci, p, c, q, d, 1);
                back = ws.ocf.b_ph_j(eng, ci, p, c, q, d, 1);
                if i == j {
                    val += 2.0 * ci.orbs[v].energy_au + ci.orbs[p].energy_au
                        - ws.core_hole_energies[&c]
                        + pair_v[&(v, v)];
                }
                if c == d {
                    val += ws.ocf.v_pair_mean_field_val(ci, v, p, q);
                }
                if p == q {
                    val -= ws.ocf.v_pair_mean_field_core(eng, ci, v, d, c);
                }
            } else if p == q && c == d {
                val = pair_v[&(v, w)];
            } else if p == w || q == v {
                val = ws.crossed_pair_coupling(eng, ci, left, right);
            }
            h_mat[(n_2v + i, n_2v + j)] = val;
            h_mat[(n_2v + j, n_2v + i)] = val;
            b_mat[(n_2v + i, n_2v + j)] = back;
            b_mat[(n_2v + j, n_2v + i)] = back;
        }
    }

    // 4. With P=A32+B32, M=A32-B32, direct vertex D and resolvents R±, add
    // (PᵀR+P + MᵀR-M - DᵀR+D)/2, then restore the common-spectator one-body trace.
    if let Some(e_ref) = dc_ref_energy_au {
        if ci.cfg.include_sigma1 && n_3p > 0 {
            let mut p33 = Mat::<f64>::zeros(n_3p, n_3p);
            let mut m33 = Mat::<f64>::zeros(n_3p, n_3p);
            for i in 0..n_3p {
                for j in i..n_3p {
                    let aij = h_mat[(n_2v + i, n_2v + j)] - if i == j { e_ref } else { 0.0 };
                    let bij = b_mat[(n_2v + i, n_2v + j)];
                    p33[(i, j)] = aij + bij;
                    p33[(j, i)] = aij + bij;
                    m33[(i, j)] = aij - bij;
                    m33[(j, i)] = aij - bij;
                }
            }
            let mut p_mat = Mat::<f64>::zeros(n_3p, n_2v);
            let mut m_mat = Mat::<f64>::zeros(n_3p, n_2v);
            let mut p_dir = Mat::<f64>::zeros(n_3p, n_2v);
            // Keep the direct vertices separately for tracing the repeated spectator
            // in the scalar one-body part. A two-valence CSF can have either leg in
            // the spectator set. The full direct response includes interference.
            let mut direct_columns = BTreeMap::<(usize, i32), Vec<usize>>::new();
            for (i, &(a, b)) in csfs_2v.iter().enumerate() {
                for (v, active) in [(a, b), (b, a)] {
                    if spectator_ids.contains(&v) {
                        direct_columns.entry((v, ci.orbs[active].kappa)).or_default().push(i);
                    }
                }
                for (q, csf) in csfs_3p1h.iter().enumerate() {
                    let va = h_mat[(i, n_2v + q)];
                    let vb = b_mat[(i, n_2v + q)];
                    p_mat[(q, i)] = va + vb;
                    m_mat[(q, i)] = va - vb;
                    let v = csf.spec_pair_orb_id;
                    let (active, phase) = if a == v {
                        (b, -phase_f(ci.orbs[a].j + ci.orbs[b].j - 1.0))
                    } else if b == v {
                        (a, 1.0)
                    } else {
                        continue;
                    };
                    let c_loc = ws.ocf.core_loc_by_cs[&csf.core_cs_idx];
                    let dot = OpenCoreCoulombFactors::dot_opt(
                        ws.ocf.b_vv(1, active, v),
                        ws.ocf.b_vc(1, csf.p_ci_idx, c_loc),
                    );
                    let pair_norm = (2.0 / (2.0 * ci.orbs[v].j + 1.0)).sqrt();
                    p_dir[(q, i)] = 2.0 * phase * pair_norm * dot / 3.0;
                }
            }
            let lu_p = crate::linalg::LuFactor::new(&p33);
            let lu_m = crate::linalg::LuFactor::new(&m33);
            if let (Some(xp), Some(xd), Some(xm)) =
                (lu_p.solve_mat(&p_mat), lu_p.solve_mat(&p_dir), lu_m.solve_mat(&m_mat))
            {
                let sp = crate::linalg::matmul_tr_a(&p_mat, &xp);
                let sd = crate::linalg::matmul_tr_a(&p_dir, &xd);
                let sm = crate::linalg::matmul_tr_a(&m_mat, &xm);
                for i in 0..n_2v {
                    for j in i..n_2v {
                        let dc = 0.5 * (sp[(i, j)] - sd[(i, j)] + sm[(i, j)]);
                        h_mat[(i, j)] += dc;
                        if i != j {
                            h_mat[(j, i)] += dc;
                        }
                    }
                }
                // Magnetic trace of the J=1 projector over a common spectator
                // gives 3/(2j_active+1) on the active subshell. Project both external
                // vertices onto that spectator, retaining the *full* mixed resolvent.
                for ((v, kappa), cols) in direct_columns {
                    let d = Mat::from_fn(n_3p, cols.len(), |q, j| {
                        if csfs_3p1h[q].spec_pair_orb_id == v {
                            p_dir[(q, cols[j])]
                        } else {
                            0.0
                        }
                    });
                    let x = lu_p.solve_mat(&d).expect("same nonsingular open-core resolvent");
                    let traced = crate::linalg::matmul_tr_a(&d, &x);
                    let factor = 1.5 / (2.0 * j_from_kappa(kappa) + 1.0);
                    for (ii, &i) in cols.iter().enumerate() {
                        for (jj, &j) in cols.iter().enumerate().skip(ii) {
                            let dc = factor * traced[(ii, jj)];
                            h_mat[(i, j)] += dc;
                            if i != j {
                                h_mat[(j, i)] += dc;
                            }
                        }
                    }
                }
            }
        }
    }

    (csfs_2v, csfs_3p1h, h_mat, b_mat)
}

/// Assemble the `J = 1^+` multireference `2v + 4p1h` Hamiltonian `H` and MR-RPA backward
/// (`2p2h` ground-state correlation) coupling matrix `B` on top of `^3P_0` (`|(s, p_0)_{0^-}>`).
#[allow(clippy::type_complexity)]
pub(super) fn assemble_sector_1e_open_core_ab(
    eng: &SigmaInfEngine,
    ci: &DivalentCiSpace,
    ws: &OpenCoreWorkspace,
    dc_ref_energy_au: Option<f64>,
) -> (Vec<(usize, usize)>, Vec<OpenCore3p1hCsf>, Mat<f64>, Mat<f64>) {
    let csfs_2v = ci.enumerate_csfs(1, 0);
    let n_2v = csfs_2v.len();
    let s_id = ci.target_orbital(-1).expect("missing lowest s1/2 valence orbital").id;
    let Some(p0_orb) = ci.target_orbital(1) else {
        let sol = ci.solve_sector(1, 0);
        let h_fallback = Mat::<f64>::zeros(0, 0);
        return (sol.csfs, Vec::new(), h_fallback.clone(), h_fallback);
    };
    let p0_id = p0_orb.id;

    let mut csfs_4p1h: Vec<OpenCore3p1hCsf> = Vec::new();
    for &cid in &ws.open_core_cs_ids {
        let oc = &eng.cs.orbs[cid];
        let df_idx = ws.open_core_df_map[&cid];
        for op in &ci.orbs {
            if op.id == s_id || op.id == p0_id {
                continue;
            }
            if (oc.l + op.l) % 2 != 1 {
                continue;
            }
            if (oc.j - op.j).abs() > 1.0 + 1.0e-9 || oc.j + op.j < 1.0 - 1.0e-9 {
                continue;
            }
            csfs_4p1h.push(OpenCore3p1hCsf {
                spec_pair_orb_id: s_id,
                core_cs_idx: cid,
                core_df_idx: df_idx,
                p_ci_idx: op.id,
                core_n: oc.n,
                core_l: oc.l,
                core_j: oc.j,
            });
        }
    }
    let n_4p = csfs_4p1h.len();
    let n_tot = n_2v + n_4p;
    let mut h_mat = Mat::<f64>::zeros(n_tot, n_tot);
    let mut b_mat = Mat::<f64>::zeros(n_tot, n_tot);

    // 1. `2v-2v` block
    let rows_2v: Vec<Vec<f64>> = (0..n_2v)
        .into_par_iter()
        .map(|i| {
            let (a, b) = csfs_2v[i];
            let mut row = vec![0.0; n_2v - i];
            row[0] = ci.orbs[a].energy_au + ci.orbs[b].energy_au + ws.v_2v_anti_j1(ci, a, b, a, b);
            for (off, &(c, d)) in csfs_2v.iter().enumerate().skip(i + 1) {
                row[off - i] = ws.v_2v_anti_j1(ci, a, b, c, d);
            }
            row
        })
        .collect();
    for (i, row) in rows_2v.into_iter().enumerate() {
        h_mat[(i, i)] = row[0];
        for (k, val) in row.into_iter().enumerate().skip(1) {
            h_mat[(i, i + k)] = val;
            h_mat[(i + k, i)] = val;
        }
    }

    // 2. `2v-4p1h` forward (`H`) and backward (`B`) coupling blocks
    let blk_2v_4p: Vec<Vec<(f64, f64)>> = (0..n_2v)
        .into_par_iter()
        .map(|i| {
            let (a, b) = csfs_2v[i];
            csfs_4p1h
                .iter()
                .map(|csf| {
                    let va = ws.ocf.v_2v_4p1h_j(
                        eng,
                        ci,
                        a,
                        b,
                        csf.p_ci_idx,
                        csf.core_cs_idx,
                        s_id,
                        p0_id,
                        1,
                    );
                    let vb = ws.ocf.b_2v_4p1h_j(
                        eng,
                        ci,
                        a,
                        b,
                        csf.p_ci_idx,
                        csf.core_cs_idx,
                        s_id,
                        p0_id,
                        1,
                    );
                    (va, vb)
                })
                .collect()
        })
        .collect();
    for (i, row) in blk_2v_4p.into_iter().enumerate() {
        for (j, (va, vb)) in row.into_iter().enumerate() {
            h_mat[(i, n_2v + j)] = va;
            h_mat[(n_2v + j, i)] = va;
            b_mat[(i, n_2v + j)] = vb;
            b_mat[(n_2v + j, i)] = vb;
        }
    }

    // 3. `4p1h-4p1h` forward (`H`) and backward (`B`) blocks:
    //    `e_s + e_{p0} + e_p - e_c + V_{sp0}^{J=0} + 0.5*(V_{s^2}+V_{p0^2})(p1, p2)
    //     - 0.5*(V_{s^2}+V_{p0^2})(c2, c1) + V_{ph}^{(1)}`
    let e_s = ci.orbs[s_id].energy_au;
    let e_p0 = ci.orbs[p0_id].energy_au;
    let (s_lo, s_hi) = if s_id < p0_id { (s_id, p0_id) } else { (p0_id, s_id) };
    let v_sp0_0 = ci.v_anti_j(s_lo, s_hi, s_lo, s_hi, 0);
    for i in 0..n_4p {
        let ci_1 = csfs_4p1h[i];
        let p1 = ci_1.p_ci_idx;
        let c1 = ci_1.core_cs_idx;
        for j in i..n_4p {
            let ci_2 = csfs_4p1h[j];
            let p2 = ci_2.p_ci_idx;
            let c2 = ci_2.core_cs_idx;
            let mut val = ws.ocf.v_ph_j(eng, ci, p1, c1, p2, c2, 1);
            if i == j {
                val += e_s + e_p0 + ci.orbs[p1].energy_au - ws.core_hole_energies[&c1] + v_sp0_0;
            }
            if c1 == c2 {
                val += 0.5
                    * (ws.ocf.v_pair_mean_field_val(ci, s_id, p1, p2)
                        + ws.ocf.v_pair_mean_field_val(ci, p0_id, p1, p2));
            }
            if p1 == p2 {
                val -= 0.5
                    * (ws.ocf.v_pair_mean_field_core(eng, ci, s_id, c2, c1)
                        + ws.ocf.v_pair_mean_field_core(eng, ci, p0_id, c2, c1));
            }
            h_mat[(n_2v + i, n_2v + j)] = val;
            h_mat[(n_2v + j, n_2v + i)] = val;

            let bval = ws.ocf.b_ph_j(eng, ci, p1, c1, p2, c2, 1);
            b_mat[(n_2v + i, n_2v + j)] = bval;
            b_mat[(n_2v + j, n_2v + i)] = bval;
        }
    }

    // 4. Exact static `Sigma_1` double-counting counterterm on `2v-2v` of `1^+`:
    //    Because diagonal `k = 1` `Sigma_2` vanishes identically by parity on all even-parity
    //    `(s, s'/d)` and `(p_0, p'/f)` states, the static `(A + B)` and `(A - B)` Schur
    //    complements of `2v <-> 4p1h` double-count the `open_core` part of `Sigma_1^(inf)`.
    //    Adding `+0.5 * (P^T P_{44}^{-1} P + M^T M_{44}^{-1} M)` cancels 100% of static
    //    double-counting cleanly while keeping resonant `4p1h` mixing and full RPA screening!
    if let Some(e_ref) = dc_ref_energy_au {
        if ci.cfg.include_sigma1 && n_4p > 0 {
            let mut p44 = Mat::<f64>::zeros(n_4p, n_4p);
            let mut m44 = Mat::<f64>::zeros(n_4p, n_4p);
            for i in 0..n_4p {
                for j in i..n_4p {
                    let aij = h_mat[(n_2v + i, n_2v + j)] - if i == j { e_ref } else { 0.0 };
                    let bij = b_mat[(n_2v + i, n_2v + j)];
                    p44[(i, j)] = aij + bij;
                    p44[(j, i)] = aij + bij;
                    m44[(i, j)] = aij - bij;
                    m44[(j, i)] = aij - bij;
                }
            }
            let mut p_mat = Mat::<f64>::zeros(n_4p, n_2v);
            let mut m_mat = Mat::<f64>::zeros(n_4p, n_2v);
            for i in 0..n_2v {
                for q in 0..n_4p {
                    let va = h_mat[(i, n_2v + q)];
                    let vb = b_mat[(i, n_2v + q)];
                    p_mat[(q, i)] = va + vb;
                    m_mat[(q, i)] = va - vb;
                }
            }
            if let (Some(xp), Some(xm)) = (
                crate::linalg::lu_solve_mat(&p44, &p_mat),
                crate::linalg::lu_solve_mat(&m44, &m_mat),
            ) {
                let sp = crate::linalg::matmul_tr_a(&p_mat, &xp);
                let sm = crate::linalg::matmul_tr_a(&m_mat, &xm);
                for i in 0..n_2v {
                    for j in i..n_2v {
                        let dc = 0.5 * (sp[(i, j)] + sm[(i, j)]);
                        h_mat[(i, j)] += dc;
                        if i != j {
                            h_mat[(j, i)] += dc;
                        }
                    }
                }
            }
        }
    }

    (csfs_2v, csfs_4p1h, h_mat, b_mat)
}

/// Assemble and diagonalize the `J = 1^-` multireference `2v + 3p1h` Hamiltonian for `DivalentCiSpace`
/// with open shallow-core shells `open_core_shells` (`(n, l)` pairs).
///
/// Returns `(csfs_2v, csfs_3p1h, energies_au, eigvecs)`.
#[allow(clippy::type_complexity)]
pub fn solve_sector_1o_with_open_core(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    ci: &DivalentCiSpace,
    open_core_shells: &[(usize, usize)],
) -> (Vec<(usize, usize)>, Vec<OpenCore3p1hCsf>, Vec<f64>, Mat<f64>) {
    let Some(ws) = OpenCoreWorkspace::build(df, eng, ci, open_core_shells, None) else {
        let sol = ci.solve_sector(1, 1);
        return (sol.csfs, Vec::new(), sol.energies_au, sol.eigvecs);
    };
    let (csfs_2v, csfs_3p1h, h_mat, _b_mat) = assemble_sector_1o_open_core_ab(
        eng,
        ci,
        &ws,
        &[ci.target_orbital(-1).expect("missing lowest s1/2 orbital").id],
        None,
    );
    if csfs_3p1h.is_empty() {
        let sol = ci.solve_sector(1, 1);
        return (sol.csfs, Vec::new(), sol.energies_au, sol.eigvecs);
    }
    let (energies_au, eigvecs) = crate::linalg::symmetric_eigen(&h_mat);
    (csfs_2v, csfs_3p1h, energies_au, eigvecs)
}
