//! `FJ`-coupled hyperfine lifetimes, Stark/Zeeman maps, Forster scans, and pair interactions.

use super::*;

impl HyperfineMqdtAtom {
    /// Project low-`n` divalent `K`-matrix `5snd` bound states (`nu in [nu_lo, nu_hi)`) into the
    /// open-channel `FJ` basis for radiative/BBR decay sums where `Delta E >> A_core`. Preserves
    /// exact closed-channel dilution (`open_channel_fraction <= 1`), `1D2-3D2` perturber mixing,
    /// and distinct spectroscopic labels (`{n}_{2S+1}D{J}_F...`). Rejects incomplete required D
    /// ladders rather than returning a partial decay sum.
    fn low_n_divalent_d_decay_levels(
        &self,
        div: &crate::DivalentAtom,
        fp: f64,
        nu_lo: f64,
        nu_hi: f64,
    ) -> Result<Vec<(HyperfineMqdtLevel, String)>> {
        let i_nuc = self.data.nuclear_spin_i.value;
        let rmu = self.data.r_mu_cm.value;
        let (fj_chans, ls_chans, u_ls) = u_ls_to_fj_matrix(2, i_nuc, fp);
        if fj_chans.is_empty() {
            return Ok(Vec::new());
        }
        let open_channels: Vec<FjOpenChannel> = fj_chans
            .iter()
            .enumerate()
            .map(|(idx, &(fc, jr))| FjOpenChannel { idx, fc, lr: 2, jr })
            .collect();
        let u0_52 = u_ls_to_jj(0.0, 0.5, 0.5, 2.0, 0.5, 2.5, 2.0, 0.0, 2.0);
        let u1_52 = u_ls_to_jj(0.0, 0.5, 0.5, 2.0, 0.5, 2.5, 2.0, 1.0, 2.0);
        let rel_phase = if u0_52 * u1_52 < 0.0 { 1.0 } else { -1.0 };
        let col_1d2 = ls_chans.iter().position(|&(cs, cj)| cs == 0 && (cj - 2.0).abs() < 1.0e-6);
        let col_3d2 = ls_chans.iter().position(|&(cs, cj)| cs == 1 && (cj - 2.0).abs() < 1.0e-6);
        let f_str = if (fp - fp.round()).abs() < 1.0e-6 {
            format!("F{}", fp.round() as i32)
        } else {
            format!("F{}/2", (2.0 * fp).round() as i32)
        };
        let n_min = div.ground_n().saturating_sub(1).max(3);
        let n_max = (nu_hi.ceil() as usize).saturating_add(6).max(n_min);

        let mut out = Vec::new();
        for &(s, j) in &[(0usize, 2.0_f64), (1, 1.0), (1, 2.0), (1, 3.0)] {
            let single_col = if (j - 2.0).abs() < 1.0e-6 {
                if col_1d2.is_none() && col_3d2.is_none() {
                    continue;
                }
                None
            } else {
                let Some(c) =
                    ls_chans.iter().position(|&(cs, cj)| cs == s && (cj - j).abs() < 1.0e-6)
                else {
                    continue;
                };
                Some(c)
            };
            for n in n_min..=n_max {
                let lv_d = div.level(n, 2, s, j).with_context(|| {
                    format!(
                        "incomplete low-n D decay manifold for {} ({}_{}D{})",
                        self.data.species,
                        n,
                        2 * s + 1,
                        j.round() as i32
                    )
                })?;
                if lv_d.energy_cm >= self.i_fc_hi_cm - 1.0e-7 {
                    break;
                }
                let nu_ref = (rmu / (self.i_fc_hi_cm - lv_d.energy_cm)).sqrt();
                if nu_ref >= nu_hi + 1.0 {
                    break;
                }
                if nu_ref < nu_lo || nu_ref >= nu_hi {
                    continue;
                }
                let mut amps = vec![0.0; fj_chans.len()];
                if let Some(col) = single_col {
                    for (r, slot) in amps.iter_mut().enumerate() {
                        *slot = lv_d.ls_triplet_amp * u_ls[(r, col)];
                    }
                } else {
                    let c1 = lv_d.ls_singlet_amp;
                    let c3 = rel_phase * lv_d.ls_triplet_amp;
                    for (r, slot) in amps.iter_mut().enumerate() {
                        if let Some(c) = col_1d2 {
                            *slot += c1 * u_ls[(r, c)];
                        }
                        if let Some(c) = col_3d2 {
                            *slot += c3 * u_ls[(r, c)];
                        }
                    }
                }
                let channel_nus: Vec<f64> = fj_chans
                    .iter()
                    .map(|&(fc, _)| {
                        let th = if fc > i_nuc { self.i_fc_plus_cm } else { self.i_fc_minus_cm };
                        (rmu / (th - lv_d.energy_cm).max(1.0e-9)).sqrt()
                    })
                    .collect();
                let open_frac: f64 = amps.iter().map(|a| a * a).sum();
                let mut methods = lv_d.methods.clone();
                if !methods.contains(&Method::AngularAlgebra) {
                    methods.push(Method::AngularAlgebra);
                }
                let label =
                    format!("{}_{}D{}_{}", lv_d.n, 2 * lv_d.s + 1, lv_d.j.round() as i32, f_str);
                out.push((
                    HyperfineMqdtLevel {
                        methods,
                        species: self.data.species.clone(),
                        l: 2,
                        f: fp,
                        nu: nu_ref,
                        energy_cm: lv_d.energy_cm,
                        binding_energy_cm: self.i_fc_hi_cm - lv_d.energy_cm,
                        open_channel_fraction: open_frac,
                        singlet_fraction: lv_d.ls_singlet_amp * lv_d.ls_singlet_amp,
                        triplet_fraction: lv_d.ls_triplet_amp * lv_d.ls_triplet_amp,
                        lande_gf: 0.0,
                        channel_amps: amps,
                        channel_nus,
                        open_channels: open_channels.clone(),
                    },
                    label,
                ));
            }
        }
        Ok(out)
    }

    /// Hyperfine-resolved multichannel radiative and BBR lifetime (`T >= 0 K`) for an odd-isotope
    /// divalent Rydberg state (`171Yb`, `173Yb`, `87Sr`), summing `FJ` E1 transition strengths
    /// over all dipole-coupled open-channel manifolds (`l' = l +- 1`, `|F' - F| <= 1`).
    pub fn compute_lifetime(
        &self,
        lv0: &HyperfineMqdtLevel,
        temperature_k: f64,
    ) -> Result<crate::fields::LifetimeResult> {
        let e0 = lv0.energy_au();
        let pref_a = 4.0 / (3.0 * C_AU.powi(3) * (2.0 * lv0.f + 1.0) * TIME_AU_S);
        let nu_lo = 2.2_f64;
        let nu_hi = lv0.nu + 12.0;

        let mut rate_rad = 0.0_f64;
        let mut rate_bbr = 0.0_f64;
        let mut channels: Vec<crate::fields::DecayChannel> = Vec::new();
        let mut low_n_div: Option<crate::DivalentAtom> = None;

        for (lp, fp) in self.dipole_manifolds(lv0, 4) {
            let mut cands: Vec<(HyperfineMqdtLevel, String)> = Vec::new();
            if let Some(min_nu) = self.series_min_nu(lp) {
                if nu_lo < min_nu {
                    if lp != 2 {
                        bail!(
                                "{} l={} hyperfine MQDT decay below nu = {:.1} has no low-n divalent bridge",
                                self.data.species,
                                lp,
                                min_nu
                            );
                    }
                    if low_n_div.is_none() {
                        low_n_div = Some(crate::DivalentAtom::new(self.data.clone())?);
                    }
                    if let Some(ref div) = low_n_div {
                        cands.extend(self.low_n_divalent_d_decay_levels(
                            div,
                            fp,
                            0.0,
                            nu_hi.min(min_nu),
                        )?);
                    }
                }
                if nu_hi > min_nu {
                    if let Ok(high_cands) = self.dipole_series(lp, fp, nu_lo.max(min_nu), nu_hi) {
                        cands.extend(high_cands.into_iter().map(|lv| {
                            let lbl = lv.display_label();
                            (lv, lbl)
                        }));
                    }
                }
            } else if let Ok(all_cands) = self.dipole_series(lp, fp, nu_lo, nu_hi) {
                cands = all_cands
                    .into_iter()
                    .map(|lv| {
                        let lbl = lv.display_label();
                        (lv, lbl)
                    })
                    .collect();
            }
            for (lv_p, final_label) in &cands {
                let ep = lv_p.energy_au();
                let omega = (e0 - ep).abs();
                if omega < 1.0e-10 {
                    continue;
                }
                let d = self.reduced_e1_fj(lv0, lv_p);
                if d.abs() < 1.0e-9 {
                    continue;
                }
                let a_rate = pref_a * omega.powi(3) * d * d;
                if ep < e0 {
                    rate_rad += a_rate;
                    if a_rate > 0.0 {
                        channels.push(crate::fields::DecayChannel {
                            energy_methods: lv_p.methods.clone(),
                            matrix_method: Some(Method::CoulombRadial),
                            e1_source: None,
                            final_state: final_label.clone(),
                            frequency_ghz: omega * HA_TO_GHZ,
                            rate_s_inv: a_rate,
                            kind: "spontaneous".to_string(),
                        });
                    }
                }
                if temperature_k > 0.0 {
                    let x = omega / (crate::constants::KB_AU_PER_K * temperature_k);
                    if x < 50.0 {
                        let n_bar = 1.0 / (x.exp() - 1.0);
                        let bbr_r = a_rate * n_bar;
                        rate_bbr += bbr_r;
                        if bbr_r > 0.0 {
                            channels.push(crate::fields::DecayChannel {
                                energy_methods: lv_p.methods.clone(),
                                matrix_method: Some(Method::CoulombRadial),
                                e1_source: None,
                                final_state: final_label.clone(),
                                frequency_ghz: omega * HA_TO_GHZ,
                                rate_s_inv: bbr_r,
                                kind: if ep > e0 {
                                    "bbr_absorb".to_string()
                                } else {
                                    "bbr_stim_emit".to_string()
                                },
                            });
                        }
                    }
                }
            }
        }

        // FJ levels here are excited states of the Rydberg manifolds.
        crate::fields::require_modeled_decay(rate_rad, false)?;
        channels.sort_by(|a, b| b.rate_s_inv.total_cmp(&a.rate_s_inv));

        let rate_tot = rate_rad + rate_bbr;
        let tau_rad_us = if rate_rad > 0.0 { 1.0e6 / rate_rad } else { f64::INFINITY };
        let tau_bbr_us = if rate_bbr > 0.0 { 1.0e6 / rate_bbr } else { f64::INFINITY };
        let tau_tot_us = if rate_tot > 0.0 { 1.0e6 / rate_tot } else { f64::INFINITY };

        Ok(crate::fields::LifetimeResult {
            pi_methods: Vec::new(),
            initial_energy_methods: lv0.methods.clone(),
            species: self.data.species.clone(),
            state: lv0.display_label(),
            temperature_k,
            tau_radiative_us: tau_rad_us,
            tau_bbr_us,
            tau_total_us: tau_tot_us,
            rate_radiative_s_inv: rate_rad,
            rate_bbr_s_inv: rate_bbr,
            rate_bbr_pi_s_inv: (temperature_k == 0.0).then_some(0.0),
            tau_total_with_pi_us: (temperature_k == 0.0).then_some(tau_tot_us),
            top_channels: channels,
        })
    }

    /// Allowed `F'` values from coupling each electronic `J` of this orbital manifold to `I`.
    pub(crate) fn allowed_f_for_l(&self, l: usize) -> Vec<f64> {
        let i2 = (2.0 * self.data.nuclear_spin_i.value).round() as usize;
        let mut allowed = BTreeSet::new();
        for s in [0, 1] {
            for j2 in (l.abs_diff(s)..=l + s).map(|j| 2 * j) {
                allowed.extend((i2.abs_diff(j2)..=i2 + j2).step_by(2));
            }
        }
        allowed.into_iter().map(|f2| 0.5 * f2 as f64).collect()
    }

    /// Apply the E1 selection rules to every open channel. A mixed initial
    /// state can reach both S and G, and a coupled final block occurs only once.
    fn dipole_manifolds(&self, target: &HyperfineMqdtLevel, l_cap: usize) -> Vec<(usize, f64)> {
        let mut orbitals = BTreeSet::new();
        for ch in &target.open_channels {
            if ch.lr > 0 && ch.lr - 1 <= l_cap {
                orbitals.insert(ch.lr - 1);
            }
            if ch.lr < l_cap {
                orbitals.insert(ch.lr + 1);
            }
        }
        let mut coupled = BTreeSet::new();
        let mut manifolds = Vec::new();
        for l in orbitals {
            for f in self.allowed_f_for_l(l) {
                if (f - target.f).abs() > 1.0 + 1.0e-9 || f + target.f < 1.0 - 1.0e-9 {
                    continue;
                }
                if self.has_coupled_odd_pf(l, f) && !coupled.insert((2.0 * f).round() as i32) {
                    continue;
                }
                manifolds.push((l, f));
            }
        }
        manifolds
    }

    fn dipole_series(&self, l: usize, f: f64, lo: f64, hi: f64) -> Result<Vec<HyperfineMqdtLevel>> {
        if self.has_coupled_odd_pf(l, f) {
            self.series_odd_parity_nu(f, lo, hi)
        } else {
            self.series_nu(l, f, lo, hi)
        }
    }

    /// Collect all dipole-coupled opposite-parity levels within `nu in [nu_lo, nu_hi]` and
    /// `|F' - target.f| <= 1`, including `p-f` mixed channels (`S <-> F`) and high-`L` (`D <-> F`,
    /// `F <-> G`, `G <-> H`).
    pub(super) fn collect_dipole_coupled_levels(
        &self,
        target: &HyperfineMqdtLevel,
        nu_lo: f64,
        nu_hi: f64,
        l_cap: usize,
        min_d_red: f64,
        mf_filter: Option<f64>,
    ) -> Result<Vec<(HyperfineMqdtLevel, f64)>> {
        let mut out = Vec::new();
        for (lp, fp) in self.dipole_manifolds(target, l_cap) {
            if mf_filter.is_some_and(|mf| mf.abs() > fp + 1.0e-9) {
                continue;
            }
            self.check_series_domain(lp, nu_lo)?;
            let Ok(levels) = self.dipole_series(lp, fp, nu_lo, nu_hi) else {
                continue;
            };
            for lv in levels {
                let d_red = self.reduced_e1_fj(target, &lv);
                if d_red.abs() > min_d_red {
                    out.push((lv, d_red));
                }
            }
        }
        Ok(out)
    }

    fn reduced_e1_fj_cached(
        lv1: &HyperfineMqdtLevel,
        lv2: &HyperfineMqdtLevel,
        rad_cache: &mut RydbergRadialCache,
    ) -> f64 {
        if (lv1.l + lv2.l).is_multiple_of(2)
            || (lv1.f - lv2.f).abs() > 1.0 + 1.0e-9
            || (lv1.f + lv2.f) < 1.0 - 1.0e-9
        {
            return 0.0;
        }
        let mut tot = 0.0;
        for ch1 in &lv1.open_channels {
            let a1 = lv1.channel_amps[ch1.idx];
            if a1.abs() < 1.0e-10 {
                continue;
            }
            for ch2 in &lv2.open_channels {
                if (ch1.fc - ch2.fc).abs() > 1.0e-9 || ch1.lr.abs_diff(ch2.lr) != 1 {
                    continue;
                }
                let a2 = lv2.channel_amps[ch2.idx];
                if a2.abs() < 1.0e-10 {
                    continue;
                }
                let ang = ck_fj(ch1.fc, ch1.lr, ch1.jr, lv1.f, ch2.fc, ch2.lr, ch2.jr, lv2.f, 1);
                if ang.abs() < 1.0e-12 {
                    continue;
                }
                let rad = rad_cache.radial_rk(
                    lv1.channel_nus[ch1.idx],
                    ch1.lr,
                    lv2.channel_nus[ch2.idx],
                    ch2.lr,
                    1,
                );
                tot += a1 * a2 * ang * rad;
            }
        }
        tot
    }

    /// Compute DC Stark map and static polarizability for an `FJ` hyperfine Rydberg state,
    /// including `F`, `G`, and `H` dipole couplings, `171Yb` `p-f` mixed channels, and 2-hop
    /// same-parity manifolds for non-perturbative finite-field mixing.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_stark_map(
        &self,
        target: &HyperfineMqdtLevel,
        mf: f64,
        e_min_v_cm: f64,
        e_max_v_cm: f64,
        steps: usize,
        dn: usize,
    ) -> Result<StarkResult> {
        if !mf.is_finite()
            || mf.abs() > target.f + 1.0e-9
            || ((target.f - mf) - (target.f - mf).round()).abs() > 1.0e-6
        {
            bail!(
                "invalid magnetic sublevel mf={mf} for {} (|mf| must be <= F={})",
                target.display_label(),
                target.f
            );
        }

        let dnu = (dn.max(2) as f64) + 1.0;
        let nu_lo = (target.nu - dnu).max(10.0);
        let nu_hi = target.nu + dnu;
        let target_max_l = target.open_channels.iter().map(|ch| ch.lr).max().unwrap_or(target.l);
        let l_cap = (target_max_l + 2).max(5);

        let mut basis: Vec<HyperfineMqdtLevel> = vec![target.clone()];
        let target_idx = 0usize;

        let one_hop =
            self.collect_dipole_coupled_levels(target, nu_lo, nu_hi, l_cap, 1.0e-4, Some(mf))?;
        let mut one_hop_d_red = Vec::with_capacity(one_hop.len());
        for (lv, d_red) in one_hop {
            basis.push(lv);
            one_hop_d_red.push(d_red);
        }

        // Include 2-hop same-parity manifolds reachable via `dipole_manifolds` from every actual
        // first-hop state (preserving mixed orbital channels such as `171Yb P_F5/2 -> G -> H`),
        // clamping each series lower bound independently to its valid MQDT domain and avoiding
        // deduplication of distinct near-degenerate roots (e.g. `171Yb G, F=9/2`).
        let mut two_hop_manifolds: BTreeSet<(usize, i32)> = BTreeSet::new();
        let mut visited_odd_pf_f2: BTreeSet<i32> = BTreeSet::new();
        for lv1 in &basis[1..] {
            for (l2, f2) in self.dipole_manifolds(lv1, l_cap) {
                if mf.abs() > f2 + 1.0e-9 {
                    continue;
                }
                let f2_key = (2.0 * f2).round() as i32;
                if self.has_coupled_odd_pf(l2, f2) && !visited_odd_pf_f2.insert(f2_key) {
                    continue;
                }
                two_hop_manifolds.insert((l2, f2_key));
            }
        }
        let target_dup_tol = if target.l >= 4 { 5.0e-7 } else { 5.0e-5 };
        for (l, f2_key) in two_hop_manifolds {
            let fp = 0.5 * (f2_key as f64);
            let series_lo = self.series_min_nu(l).map_or(nu_lo, |min_nu| nu_lo.max(min_nu));
            if series_lo >= nu_hi {
                continue;
            }
            let Ok(levels) = self.dipole_series(l, fp, series_lo, nu_hi) else {
                continue;
            };
            for lv in levels {
                let chan_overlap = if lv.channel_amps.len() == target.channel_amps.len()
                    && !lv.channel_amps.is_empty()
                {
                    lv.channel_amps
                        .iter()
                        .zip(&target.channel_amps)
                        .map(|(a, b)| a * b)
                        .sum::<f64>()
                        .abs()
                } else {
                    1.0
                };
                let is_target = lv.l == target.l
                    && (lv.f - target.f).abs() < 1.0e-9
                    && (lv.nu - target.nu).abs() < target_dup_tol
                    && chan_overlap > 0.9;
                if !is_target {
                    basis.push(lv);
                }
            }
        }

        let dim = basis.len();
        let e0 = target.energy_au();
        let mut z_mat = Mat::<f64>::zeros(dim, dim);
        let p0 = (target.f - mf).round() as i32;
        let sgn0 = if p0.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        for (idx, d_red) in one_hop_d_red.iter().copied().enumerate() {
            let k = idx + 1;
            let val = sgn0 * wigner3j(target.f, 1.0, basis[k].f, -mf, 0.0, mf) * d_red;
            z_mat[(0, k)] = val;
            z_mat[(k, 0)] = val;
        }
        let mut rad_cache = RydbergRadialCache::new(0.0, 1.0);
        for i in 1..dim {
            for k in (i + 1)..dim {
                if !(basis[i].l + basis[k].l).is_multiple_of(2)
                    && (basis[i].f - basis[k].f).abs() <= 1.0 + 1.0e-9
                {
                    let d_red = Self::reduced_e1_fj_cached(&basis[i], &basis[k], &mut rad_cache);
                    if d_red.abs() > 1.0e-9 {
                        let p = (basis[i].f - mf).round() as i32;
                        let sgn = if p.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        let val = sgn * wigner3j(basis[i].f, 1.0, basis[k].f, -mf, 0.0, mf) * d_red;
                        z_mat[(i, k)] = val;
                        z_mat[(k, i)] = val;
                    }
                }
            }
        }

        let mut alpha_au = 0.0;
        for k in 1..dim {
            let d = z_mat[(target_idx, k)];
            let de = basis[k].energy_au() - e0;
            if de.abs() > 1.0e-12 {
                alpha_au += 2.0 * d * d / de;
            }
        }
        let alpha_mhz_vcm2 = alpha_au * POL_AU_TO_MHZ_PER_VCM2;

        let n_pts = steps.max(2);
        let mut points = Vec::with_capacity(n_pts);
        for s in 0..n_pts {
            let t = (s as f64) / ((n_pts - 1) as f64);
            let ef_v_cm = e_min_v_cm + t * (e_max_v_cm - e_min_v_cm);
            let ef_au = ef_v_cm / E_AU_V_PER_CM;
            let mut h = Scale(ef_au) * &z_mat;
            for (i, lv) in basis.iter().enumerate() {
                h[(i, i)] += lv.energy_au() - e0;
            }
            let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&h);
            let mut best_col = 0usize;
            let mut best_ov = -1.0_f64;
            for c in 0..dim {
                let ov = eig_vecs[(target_idx, c)].powi(2);
                if ov > best_ov {
                    best_ov = ov;
                    best_col = c;
                }
            }
            let v = eig_vecs.col(best_col);
            let zv = &z_mat * v;
            let dip_ea0 = -crate::linalg::dot(v, zv.as_ref());
            points.push(StarkPoint {
                e_field_v_cm: ef_v_cm,
                energy_shift_mhz: eig_vals[best_col] * HA_TO_MHZ,
                overlap_sq: best_ov,
                induced_dipole_ea0: dip_ea0,
            });
        }

        let alpha_methods =
            vec![Method::HyperfineMqdt, Method::CoulombRadial, Method::StarkPerturbation];
        Ok(StarkResult {
            methods: vec![
                Method::HyperfineMqdt,
                Method::CoulombRadial,
                Method::FieldDiagonalisation,
            ],
            field_methods: [
                ("alpha_dc_mhz_per_vcm2".into(), alpha_methods.clone()),
                ("alpha_dc_au".into(), alpha_methods),
            ]
            .into(),
            species: self.data.species.clone(),
            state: target.display_label(),
            mj: mf,
            basis_size: dim,
            alpha_dc_mhz_per_vcm2: alpha_mhz_vcm2,
            alpha_dc_au: alpha_au,
            points,
        })
    }

    /// Compute magnetic-field Zeeman + diamagnetic map for an `FJ` hyperfine Rydberg state.
    pub fn compute_zeeman_map(
        &self,
        target: &HyperfineMqdtLevel,
        mf: f64,
        b_min_g: f64,
        b_max_g: f64,
        steps: usize,
    ) -> Result<ZeemanResult> {
        let mut r2_exp = 0.0;
        let mut sin2_r2 = 0.0;
        for ch1 in &target.open_channels {
            let a1 = target.channel_amps[ch1.idx];
            for ch2 in &target.open_channels {
                if (ch1.fc - ch2.fc).abs() > 1.0e-9 {
                    continue;
                }
                let a2 = target.channel_amps[ch2.idx];
                let r2 = radial_e2_rydberg(
                    target.channel_nus[ch1.idx],
                    ch1.lr,
                    target.channel_nus[ch2.idx],
                    ch2.lr,
                    0.0,
                );
                if ch1.idx == ch2.idx {
                    r2_exp += a1 * a1 * r2;
                }
                let ang = angular_sin2_theta_fj(
                    ch1.fc, ch1.lr, ch1.jr, target.f, mf, ch2.fc, ch2.lr, ch2.jr, target.f, mf,
                );
                sin2_r2 += a1 * a2 * ang * r2;
            }
        }

        let n_pts = steps.max(2);
        let mut points = Vec::with_capacity(n_pts);
        for s in 0..n_pts {
            let t = (s as f64) / ((n_pts - 1) as f64);
            let b_g = b_min_g + t * (b_max_g - b_min_g);
            let b_au = b_g / B_AU_GAUSS;
            let lin_mhz = MU_B_MHZ_PER_G * target.lande_gf * mf * b_g;
            let dia_mhz = 0.125 * b_au * b_au * sin2_r2 * HA_TO_MHZ;
            points.push(ZeemanPoint {
                b_field_gauss: b_g,
                linear_shift_mhz: lin_mhz,
                diamagnetic_shift_mhz: dia_mhz,
                total_shift_mhz: lin_mhz + dia_mhz,
                overlap_sq: 1.0,
            });
        }

        Ok(ZeemanResult {
            methods: vec![Method::HyperfineMqdt, Method::CoulombRadial],
            field_methods: [("lande_gj".into(), target.methods.clone())].into(),
            species: self.data.species.clone(),
            state: target.display_label(),
            mj: mf,
            lande_gj: target.lande_gf,
            r2_expectation_a02: r2_exp,
            basis_size: 1,
            points,
        })
    }

    /// Scan zero-field dipole-dipole Forster channels for a homonuclear `FJ` pair `|t, t>`.
    pub fn scan_forster_resonances(
        &self,
        target: &HyperfineMqdtLevel,
        mf: f64,
        theta_deg: f64,
        max_defect_mhz: f64,
        dn: usize,
        top: usize,
    ) -> Result<ForsterScanResult> {
        let dnu = (dn.max(2) as f64) + 0.8;
        let nu_lo = (target.nu - dnu).max(10.0);
        let nu_hi = target.nu + dnu;
        let e0_au = target.energy_au();
        let theta_rad = theta_deg.to_radians();
        let l_cap = (target.l + 2).max(5);

        let p_cands = self.collect_dipole_coupled_levels(target, nu_lo, nu_hi, l_cap, 1.0, None)?;

        let mut candidates: Vec<ForsterCandidate> = Vec::new();
        for (i, (la, da)) in p_cands.iter().enumerate() {
            for (j, (lb, db)) in p_cands.iter().enumerate().skip(i) {
                let defect_au = (la.energy_au() + lb.energy_au()) - 2.0 * e0_au;
                let defect_mhz = defect_au * HA_TO_MHZ;
                if defect_mhz.abs() > max_defect_mhz {
                    continue;
                }
                let mut v2 = 0.0;
                let mut best_ma = 0.0;
                let mut best_mb = 0.0;
                let mut best_v = 0.0;
                let fa2 = (2.0 * la.f).round() as i32;
                let fb2 = (2.0 * lb.f).round() as i32;
                let mut ma2 = -fa2;
                while ma2 <= fa2 {
                    let ma = 0.5 * ma2 as f64;
                    let q1 = (mf - ma).round() as i32;
                    if q1.abs() <= 1 {
                        let pa = (target.f - mf).round() as i32;
                        let sa = if pa.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        let a1 = sa * wigner3j(target.f, 1.0, la.f, -mf, q1 as f64, ma) * da;
                        let mut mb2 = -fb2;
                        while mb2 <= fb2 {
                            let mb = 0.5 * mb2 as f64;
                            let q2 = (mf - mb).round() as i32;
                            if q2.abs() <= 1 {
                                let b1 =
                                    sa * wigner3j(target.f, 1.0, lb.f, -mf, q2 as f64, mb) * db;
                                let w = multipole_angular_weight(1, 1, q1, q2, theta_rad);
                                let v = (w * a1 * b1).abs();
                                if v > best_v {
                                    best_v = v;
                                    best_ma = ma;
                                    best_mb = mb;
                                }
                                v2 += v * v;
                            }
                            mb2 += 2;
                        }
                    }
                    ma2 += 2;
                }
                if v2 < 1.0e-8 {
                    continue;
                }
                let c3_ghz_um3 = v2.sqrt() * C3_AU_TO_GHZ_UM3;
                let mult = if i == j { 1.0 } else { 2.0 };
                let c6_contrib = if defect_au.abs() > 1.0e-12 {
                    -mult * (v2 / defect_au) * C6_AU_TO_GHZ_UM6
                } else {
                    0.0
                };
                let energies = target.methods.clone();
                candidates.push(ForsterCandidate {
                    methods: Method::combine(
                        &energies,
                        &[Method::CoulombRadial, Method::PerturbativePair],
                    ),
                    field_methods: crate::pair::forster_field_methods(energies),
                    state_a: la.display_label(),
                    state_b: lb.display_label(),
                    m_a: best_ma,
                    m_b: best_mb,
                    defect_zero_field_mhz: defect_mhz,
                    c3_ghz_um3,
                    c6_contrib_ghz_um6: c6_contrib,
                    e_res_v_cm: None,
                    e_res_mv_cm: None,
                });
            }
        }

        candidates.sort_by(|a, b| {
            let sa = a.c3_ghz_um3 / a.defect_zero_field_mhz.abs().max(0.5);
            let sb = b.c3_ghz_um3 / b.defect_zero_field_mhz.abs().max(0.5);
            sb.total_cmp(&sa)
        });
        candidates.truncate(top.max(1));

        let lbl = target.display_label();
        Ok(ForsterScanResult {
            species1: self.data.species.clone(),
            state1: lbl.clone(),
            mj1: mf,
            species2: self.data.species.clone(),
            state2: lbl,
            mj2: mf,
            theta_deg,
            max_defect_mhz,
            candidates,
        })
    }

    /// Compute non-perturbative dense multi-multipole `FJ` pair interaction curve `V(R, theta, E, B)`
    /// for a homonuclear or hetero-state hyperfine pair `|target_a, mf_a; target_b, mf_b>`.
    ///
    /// Performs exact single-atom `(E, B)` prediagonalization (Zeeman + Paschen-Back + diamagnetic
    /// `B^2` + DC Stark) per `m_F`, exact pre-truncation asymptotic `C5, C6, C8`, 3-tier short-range
    /// pair basis construction (1-hop `V_dd`/`V_dq`/`V_qq`, near-resonant `|S'>|D'>`/`|S'>|S''>`
    /// intruders, and 2-hop `|P''>|F'>` pushers), and full dense pair-to-pair `R^-3 + R^-4 + R^-5`
    /// diagonalization across the `R` grid.
    pub fn compute_pair_interaction_ext(
        &self,
        cfg: &HyperfinePairConfig<'_>,
    ) -> Result<PairInteractionResult> {
        let order = cfg.multipole_order.clamp(3, 5);
        let dnu = (cfg.dn.max(3) as f64) + 0.6;
        let nu_lo = (cfg.target_a.nu.min(cfg.target_b.nu) - dnu).max(10.0);
        let nu_hi = cfg.target_a.nu.max(cfg.target_b.nu) + dnu;
        let l_max = cfg.l_max.max(cfg.target_a.l.max(cfg.target_b.l) + 1);
        let max_basis = cfg.max_basis.clamp(40, 1200);
        let b_au = cfg.b_field_gauss / B_AU_GAUSS;
        let e_au = cfg.e_field_v_cm / E_AU_V_PER_CM;
        let i_nuc = self.data.nuclear_spin_i.value;
        let small_spin = i_nuc <= 0.6;

        let same_target = cfg.target_a.l == cfg.target_b.l
            && (cfg.target_a.f - cfg.target_b.f).abs() < 1.0e-9
            && (cfg.target_a.nu - cfg.target_b.nu).abs() < 1.0e-5
            && (cfg.mf_a - cfg.mf_b).abs() < 1.0e-9;

        // 1. Collect bare single-atom FJ MQDT levels across l = 0..=l_max (deduplicating coupled odd p-f)
        let f_reach = if small_spin {
            10.0 // I=1/2 has small F (1/2..11/2): keep every allowed F
        } else if order >= 4 {
            3.0
        } else {
            2.0
        };
        let mut bare_levels: Vec<HyperfineMqdtLevel> = Vec::new();
        let mut visited_odd_pf_f2: Vec<i32> = Vec::new();
        for l in 0..=l_max {
            for f in self.allowed_f_for_l(l) {
                if (f - cfg.target_a.f).abs() > f_reach + 1.0e-9
                    && (f - cfg.target_b.f).abs() > f_reach + 1.0e-9
                {
                    continue;
                }
                self.check_series_domain(l, nu_lo)?;
                let f2 = (2.0 * f).round() as i32;
                let lvs = if self.has_coupled_odd_pf(l, f) {
                    if visited_odd_pf_f2.contains(&f2) {
                        continue;
                    }
                    visited_odd_pf_f2.push(f2);
                    self.series_odd_parity_nu(f, nu_lo, nu_hi).unwrap_or_default()
                } else {
                    self.series_nu(l, f, nu_lo, nu_hi).unwrap_or_default()
                };
                bare_levels.extend(lvs);
            }
        }

        let snap_or_insert = |pool: &mut Vec<HyperfineMqdtLevel>, target: &HyperfineMqdtLevel| {
            if let Some((idx, _)) = pool
                .iter()
                .enumerate()
                .filter(|(_, lv)| (lv.f - target.f).abs() < 1.0e-9 && lv.l == target.l)
                .min_by(|(_, a), (_, b)| {
                    (a.nu - target.nu).abs().total_cmp(&(b.nu - target.nu).abs())
                })
                .filter(|(_, lv)| (lv.nu - target.nu).abs() < 1.0e-3)
            {
                idx
            } else {
                let idx = pool.len();
                pool.push(target.clone());
                idx
            }
        };
        let bare_a_idx = snap_or_insert(&mut bare_levels, cfg.target_a);
        let bare_b_idx = snap_or_insert(&mut bare_levels, cfg.target_b);
        let n_bare = bare_levels.len();

        // Single-orbital Numerov wavefunction cache: integrates each unique (nu, l) ONCE
        // instead of re-integrating both orbitals on every (u, v) pair query!
        let mut rad_cache = crate::numerov::RydbergRadialCache::new(0.0, 1.0);
        let mut rad_get = |nu1: f64, l1: usize, nu2: f64, l2: usize, kind: u8| -> f64 {
            rad_cache.radial_rk(nu1, l1, nu2, l2, kind as usize)
        };

        let has_b = cfg.b_field_gauss.abs() >= 1.0e-12;
        let has_e = cfg.e_field_v_cm.abs() >= 1.0e-12;
        let need_d2 = order >= 4 || has_b;

        // Precompute bare reduced E1, E2 (for order >= 4 or diamagnetic B^2), and B-field operators ONCE
        let mut d1_red = vec![0.0_f64; n_bare * n_bare];
        let mut d2_red = if need_d2 { vec![0.0_f64; n_bare * n_bare] } else { Vec::new() };
        let mut mu_red = if has_b { vec![0.0_f64; n_bare * n_bare] } else { Vec::new() };
        let mut r2_iso = if has_b { vec![0.0_f64; n_bare * n_bare] } else { Vec::new() };
        for u in 0..n_bare {
            let lu = &bare_levels[u];
            // Diagonal isotropic <r^2> when has_b
            if has_b {
                let mut iso = 0.0;
                for ch1 in &lu.open_channels {
                    let a1 = lu.channel_amps[ch1.idx];
                    if a1.abs() < 1.0e-10 {
                        continue;
                    }
                    for ch2 in &lu.open_channels {
                        if (ch1.fc - ch2.fc).abs() > 1.0e-9
                            || ch1.lr != ch2.lr
                            || (ch1.jr - ch2.jr).abs() > 1.0e-9
                        {
                            continue;
                        }
                        let a2 = lu.channel_amps[ch2.idx];
                        if a2.abs() < 1.0e-10 {
                            continue;
                        }
                        let r2 = rad_get(
                            lu.channel_nus[ch1.idx],
                            ch1.lr,
                            lu.channel_nus[ch2.idx],
                            ch2.lr,
                            2,
                        );
                        iso += a1 * a2 * r2;
                    }
                }
                r2_iso[u * n_bare + u] = iso;
            }
            // Diagonal E2 when order >= 4 or has_b
            if need_d2 && lu.f >= 1.0 - 1.0e-9 {
                let mut tot2 = 0.0;
                for ch1 in &lu.open_channels {
                    let a1 = lu.channel_amps[ch1.idx];
                    if a1.abs() < 1.0e-10 {
                        continue;
                    }
                    for ch2 in &lu.open_channels {
                        let dl = ch1.lr.abs_diff(ch2.lr);
                        if (ch1.fc - ch2.fc).abs() > 1.0e-9
                            || (dl != 0 && dl != 2)
                            || (ch1.lr + ch2.lr < 2)
                        {
                            continue;
                        }
                        let a2 = lu.channel_amps[ch2.idx];
                        if a2.abs() < 1.0e-10 {
                            continue;
                        }
                        let ang =
                            ck_fj(ch1.fc, ch1.lr, ch1.jr, lu.f, ch2.fc, ch2.lr, ch2.jr, lu.f, 2);
                        if ang.abs() < 1.0e-12 {
                            continue;
                        }
                        let rad = rad_get(
                            lu.channel_nus[ch1.idx],
                            ch1.lr,
                            lu.channel_nus[ch2.idx],
                            ch2.lr,
                            2,
                        );
                        tot2 += a1 * a2 * ang * rad;
                    }
                }
                d2_red[u * n_bare + u] = tot2;
            }
            for v in (u + 1)..n_bare {
                let lv = &bare_levels[v];
                let df = (lu.f - lv.f).abs();
                let odd_parity = !(lu.l + lv.l).is_multiple_of(2);
                if odd_parity && df <= 1.0 + 1.0e-9 {
                    let mut tot1 = 0.0;
                    for ch1 in &lu.open_channels {
                        let a1 = lu.channel_amps[ch1.idx];
                        if a1.abs() < 1.0e-10 {
                            continue;
                        }
                        for ch2 in &lv.open_channels {
                            if (ch1.fc - ch2.fc).abs() > 1.0e-9 || ch1.lr.abs_diff(ch2.lr) != 1 {
                                continue;
                            }
                            let a2 = lv.channel_amps[ch2.idx];
                            if a2.abs() < 1.0e-10 {
                                continue;
                            }
                            let ang = ck_fj(
                                ch1.fc, ch1.lr, ch1.jr, lu.f, ch2.fc, ch2.lr, ch2.jr, lv.f, 1,
                            );
                            if ang.abs() < 1.0e-12 {
                                continue;
                            }
                            let rad = rad_get(
                                lu.channel_nus[ch1.idx],
                                ch1.lr,
                                lv.channel_nus[ch2.idx],
                                ch2.lr,
                                1,
                            );
                            tot1 += a1 * a2 * ang * rad;
                        }
                    }
                    if tot1.abs() > 1.0e-9 {
                        let sgn_uv = if ((lu.f - lv.f).round() as i32).rem_euclid(2) == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        d1_red[u * n_bare + v] = tot1;
                        d1_red[v * n_bare + u] = sgn_uv * tot1;
                    }
                } else if !odd_parity {
                    let dnu_uv = (lu.nu - lv.nu).abs();
                    if has_b && df <= 1.0 + 1.0e-9 && dnu_uv <= 3.0 {
                        let mut m_uv = 0.0;
                        for ch1 in &lu.open_channels {
                            let a1 = lu.channel_amps[ch1.idx];
                            if a1.abs() < 1.0e-10 {
                                continue;
                            }
                            for ch2 in &lv.open_channels {
                                if ch1.lr != ch2.lr {
                                    continue;
                                }
                                let a2 = lv.channel_amps[ch2.idx];
                                if a2.abs() < 1.0e-10 {
                                    continue;
                                }
                                let g_red = mu_red_fj(
                                    i_nuc, 0.5, ch1.lr, ch1.fc, ch1.jr, lu.f, ch2.fc, ch2.jr, lv.f,
                                );
                                if g_red.abs() > 1.0e-12 {
                                    let ov = rad_get(
                                        lu.channel_nus[ch1.idx],
                                        ch1.lr,
                                        lv.channel_nus[ch2.idx],
                                        ch2.lr,
                                        0,
                                    );
                                    m_uv += a1 * a2 * g_red * ov;
                                }
                            }
                        }
                        if m_uv.abs() > 1.0e-12 {
                            let sgn_uv = if ((lu.f - lv.f).round() as i32).rem_euclid(2) == 0 {
                                1.0
                            } else {
                                -1.0
                            };
                            mu_red[u * n_bare + v] = m_uv;
                            mu_red[v * n_bare + u] = sgn_uv * m_uv;
                        }
                    }
                    if has_b && df < 1.0e-9 && dnu_uv <= 3.5 {
                        let mut iso = 0.0;
                        for ch1 in &lu.open_channels {
                            let a1 = lu.channel_amps[ch1.idx];
                            if a1.abs() < 1.0e-10 {
                                continue;
                            }
                            for ch2 in &lv.open_channels {
                                if (ch1.fc - ch2.fc).abs() > 1.0e-9
                                    || ch1.lr != ch2.lr
                                    || (ch1.jr - ch2.jr).abs() > 1.0e-9
                                {
                                    continue;
                                }
                                let a2 = lv.channel_amps[ch2.idx];
                                if a2.abs() < 1.0e-10 {
                                    continue;
                                }
                                let r2 = rad_get(
                                    lu.channel_nus[ch1.idx],
                                    ch1.lr,
                                    lv.channel_nus[ch2.idx],
                                    ch2.lr,
                                    2,
                                );
                                iso += a1 * a2 * r2;
                            }
                        }
                        if iso.abs() > 1.0e-12 {
                            r2_iso[u * n_bare + v] = iso;
                            r2_iso[v * n_bare + u] = iso;
                        }
                    }
                    let want_d2_pair = (order >= 4 || (has_b && dnu_uv <= 3.5))
                        && df <= 2.0 + 1.0e-9
                        && (lu.f + lv.f) >= 2.0 - 1.0e-9;
                    if want_d2_pair {
                        let mut tot2 = 0.0;
                        for ch1 in &lu.open_channels {
                            let a1 = lu.channel_amps[ch1.idx];
                            if a1.abs() < 1.0e-10 {
                                continue;
                            }
                            for ch2 in &lv.open_channels {
                                let dl = ch1.lr.abs_diff(ch2.lr);
                                if (ch1.fc - ch2.fc).abs() > 1.0e-9
                                    || (dl != 0 && dl != 2)
                                    || (ch1.lr + ch2.lr < 2)
                                {
                                    continue;
                                }
                                let a2 = lv.channel_amps[ch2.idx];
                                if a2.abs() < 1.0e-10 {
                                    continue;
                                }
                                let ang = ck_fj(
                                    ch1.fc, ch1.lr, ch1.jr, lu.f, ch2.fc, ch2.lr, ch2.jr, lv.f, 2,
                                );
                                if ang.abs() < 1.0e-12 {
                                    continue;
                                }
                                let rad = rad_get(
                                    lu.channel_nus[ch1.idx],
                                    ch1.lr,
                                    lv.channel_nus[ch2.idx],
                                    ch2.lr,
                                    2,
                                );
                                tot2 += a1 * a2 * ang * rad;
                            }
                        }
                        if tot2.abs() > 1.0e-7 {
                            let sgn_uv = if ((lu.f - lv.f).round() as i32).rem_euclid(2) == 0 {
                                1.0
                            } else {
                                -1.0
                            };
                            d2_red[u * n_bare + v] = tot2;
                            d2_red[v * n_bare + u] = sgn_uv * tot2;
                        }
                    }
                }
            }
        }

        // 2. Single-atom (E, B) prediagonalization and unified collinear pair solve
        let max_f2 = bare_levels.iter().map(|lv| (2.0 * lv.f).round() as i32).max().unwrap_or(1);
        let mf_a2 = (2.0 * cfg.mf_a).round() as i32;
        let mf_b2 = (2.0 * cfg.mf_b).round() as i32;
        let m_reach2 = if small_spin {
            max_f2 * 2 // Keep all m_F for small nuclear spin I=1/2
        } else if order >= 4 {
            6
        } else {
            4
        };

        let mut active_m2: Vec<i32> = Vec::new();
        let mut m2 = -max_f2;
        while m2 <= max_f2 {
            if (m2 - mf_a2).abs() <= m_reach2 || (m2 - mf_b2).abs() <= m_reach2 {
                active_m2.push(m2);
            }
            m2 += 2;
        }
        for m2_req in [mf_a2, mf_b2] {
            if !active_m2.contains(&m2_req) {
                active_m2.push(m2_req);
            }
        }
        active_m2.sort_unstable();

        let col_bare: Vec<crate::pair_collinear::CollinearBareLevel> = bare_levels
            .iter()
            .map(|lv| crate::pair_collinear::CollinearBareLevel {
                energy_au: lv.energy_au(),
                energy_methods: &lv.methods,
                l: lv.l,
                j_or_f: lv.f,
                j2: (2.0 * lv.f).round() as i32,
                open_channel_fraction: lv.open_channel_fraction,
                label: lv.display_label(),
            })
            .collect();

        let dressed_space = crate::pair_collinear::prediagonalize_m2_blocks(
            &col_bare,
            &active_m2,
            bare_a_idx,
            bare_b_idx,
            mf_a2,
            mf_b2,
            has_b || has_e,
            |_m2_val, mf, blk, e_ref_au, h1| {
                let nb = blk.len();
                for p in 0..nb {
                    let u = blk[p];
                    let lu = &bare_levels[u];
                    let sgn_u =
                        if ((lu.f - mf).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                    let mut diag = lu.energy_au() - e_ref_au;
                    if has_b {
                        diag += 0.5 * lu.lande_gf * mf * b_au;
                        let c2_u = sgn_u
                            * wigner3j(lu.f, 2.0, lu.f, -mf, 0.0, mf)
                            * d2_red[u * n_bare + u];
                        let sin2_r2 = (2.0 / 3.0) * (r2_iso[u * n_bare + u] - c2_u);
                        diag += 0.125 * b_au * b_au * sin2_r2;
                    }
                    h1[(p, p)] = diag;

                    let row_u = u * n_bare;
                    for q in (p + 1)..nb {
                        let v = blk[q];
                        let lv = &bare_levels[v];
                        let mut off = 0.0;
                        let same_parity = (lu.l + lv.l).is_multiple_of(2);
                        if has_e && !same_parity && (lu.f - lv.f).abs() <= 1.0 + 1.0e-9 {
                            let d_uv = d1_red[row_u + v];
                            if d_uv.abs() > 1.0e-9 {
                                off +=
                                    e_au * sgn_u * wigner3j(lu.f, 1.0, lv.f, -mf, 0.0, mf) * d_uv;
                            }
                        }
                        if has_b && same_parity {
                            let m_uv = mu_red[row_u + v];
                            if m_uv.abs() > 1.0e-12 {
                                off += 0.5
                                    * b_au
                                    * sgn_u
                                    * wigner3j(lu.f, 1.0, lv.f, -mf, 0.0, mf)
                                    * m_uv;
                            }
                            if (lu.f - lv.f).abs() <= 2.0 + 1.0e-9 && (lu.nu - lv.nu).abs() <= 3.5 {
                                let iso = r2_iso[row_u + v];
                                let d2_uv = d2_red[row_u + v];
                                if iso.abs() > 1.0e-12 || d2_uv.abs() > 1.0e-7 {
                                    let c2_uv = if d2_uv.abs() > 1.0e-7 {
                                        sgn_u * wigner3j(lu.f, 2.0, lv.f, -mf, 0.0, mf) * d2_uv
                                    } else {
                                        0.0
                                    };
                                    off += 0.125 * b_au * b_au * (2.0 / 3.0) * (iso - c2_uv);
                                }
                            }
                        }
                        if off.abs() > 1.0e-16 {
                            h1[(p, q)] = off;
                            h1[(q, p)] = off;
                        }
                    }
                }
            },
        );

        Ok(crate::pair_collinear::solve_collinear_pair(
            &crate::pair_collinear::CollinearPairInput {
                species: &self.data.species,
                bare_levels: &col_bare,
                bare_a_idx,
                bare_b_idx,
                target_a_label: cfg.target_a.display_label(),
                target_b_label: cfg.target_b.display_label(),
                m_a: cfg.mf_a,
                m_b: cfg.mf_b,
                m_half_int: true,
                same_target,
                has_fields: has_b || has_e,
                d1_red: &d1_red,
                d2_red: &d2_red,
                dressed_space: &dressed_space,
                r2_a_a02: cfg.target_a.r2_expectation_a02().max(0.0),
                r2_b_a02: cfg.target_b.r2_expectation_a02().max(0.0),
                theta_deg: cfg.theta_deg,
                e_field_v_cm: cfg.e_field_v_cm,
                b_field_gauss: cfg.b_field_gauss,
                multipole_order: order,
                max_basis,
                pair_window_ghz: cfg.pair_window_ghz,
                tier_b_frac: 0.28,
                r_min_um: cfg.r_min_um,
                r_max_um: cfg.r_max_um,
                steps: cfg.steps,
                omega_mhz: cfg.omega_mhz,
            },
        ))
    }

    /// Compute non-perturbative dense `FJ` pair interaction curve `V(R, theta, B)` and asymptotic `C6`
    /// for a homonuclear pair `|target, m_F; target, m_F>`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_pair_interaction(
        &self,
        target: &HyperfineMqdtLevel,
        mf: f64,
        theta_deg: f64,
        b_field_gauss: f64,
        r_min_um: f64,
        r_max_um: f64,
        steps: usize,
        omega_mhz: f64,
        dn: usize,
    ) -> Result<PairInteractionResult> {
        let mut cfg = HyperfinePairConfig::homonuclear(
            target,
            mf,
            theta_deg,
            b_field_gauss,
            r_min_um,
            r_max_um,
            steps,
            omega_mhz,
        );
        cfg.dn = dn.max(3);
        self.compute_pair_interaction_ext(&cfg)
    }
}

/// Configuration for the dense multi-multipole `FJ` hyperfine short-range pair solver
/// (`HyperfineMqdtAtom::compute_pair_interaction_ext`).
#[derive(Debug, Clone)]
pub struct HyperfinePairConfig<'a> {
    pub target_a: &'a HyperfineMqdtLevel,
    pub mf_a: f64,
    pub target_b: &'a HyperfineMqdtLevel,
    pub mf_b: f64,
    pub theta_deg: f64,
    pub e_field_v_cm: f64,
    pub b_field_gauss: f64,
    /// Multipole expansion order: `3` (`R^-3`), `4` (`+R^-4`), or `5` (`+R^-5`).
    pub multipole_order: usize,
    pub r_min_um: f64,
    pub r_max_um: f64,
    pub steps: usize,
    pub omega_mhz: f64,
    pub dn: usize,
    /// Maximum orbital angular momentum included in the single-atom pool (includes `F`/`G` by default).
    pub l_max: usize,
    /// Maximum pair basis dimension (default `280`).
    pub max_basis: usize,
    /// Energy window in GHz around zero pair detuning for Tier B near-resonant intruders.
    pub pair_window_ghz: f64,
}

impl<'a> HyperfinePairConfig<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn homonuclear(
        target: &'a HyperfineMqdtLevel,
        mf: f64,
        theta_deg: f64,
        b_field_gauss: f64,
        r_min_um: f64,
        r_max_um: f64,
        steps: usize,
        omega_mhz: f64,
    ) -> Self {
        Self {
            target_a: target,
            mf_a: mf,
            target_b: target,
            mf_b: mf,
            theta_deg,
            e_field_v_cm: 0.0,
            b_field_gauss,
            multipole_order: 3,
            r_min_um,
            r_max_um,
            steps,
            omega_mhz,
            dn: 4,
            l_max: (target.l + 3).max(3),
            max_basis: 280,
            pair_window_ghz: 2.0,
        }
    }
}
