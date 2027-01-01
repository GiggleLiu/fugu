//! Divalent radiative/BBR lifetimes, Stark/Zeeman maps, Forster scans, and pair interactions.

use super::*;

impl DivalentAtom {
    /// Compute channel-weighted radiative (`T = 0`) and blackbody-radiation (`T > 0`) lifetime
    /// for a divalent Rydberg or excited state `(n0, l0, s0, j0)`.
    pub fn compute_lifetime(
        &self,
        n0: usize,
        l0: usize,
        s0: usize,
        j0: f64,
        temperature_k: f64,
    ) -> Result<LifetimeResult> {
        let lv0 = self.level(n0, l0, s0, j0)?;
        let e0 = lv0.energy_au();
        let pref_a = e1_rate_prefactor(j0);

        let n_base_min = self.ground_n().saturating_sub(1);
        // Include measured levels below the Rydberg search window.
        let low_levels = self.data.mqdt.as_ref().map(|mqdt| &mqdt.low_n_levels_cm);
        let n_max = n0 + 18;
        let mut rate_rad = 0.0;
        let mut rate_bbr = 0.0;
        let mut channels: Vec<DecayChannel> = Vec::new();

        for dl in [-1i32, 1i32] {
            let lp_i = l0 as i32 + dl;
            if lp_i < 0 {
                continue;
            }
            let lp = lp_i as usize;
            for sp in [0usize, 1usize] {
                let j_lo = lp.abs_diff(sp);
                let j_hi = lp + sp;
                for jp_i in j_lo..=j_hi {
                    let jp = jp_i as f64;
                    if (jp - j0).abs() > 1.0 + 1.0e-9 {
                        continue;
                    }
                    if j0 == 0.0 && jp == 0.0 {
                        continue;
                    }
                    let low_candidates = (1..n_base_min).filter(|n| {
                        low_levels.is_some_and(|levels| {
                            levels.contains_key(&format!(
                                "{n}_{}{}{jp_i}",
                                2 * sp + 1,
                                l_letter(lp)
                            ))
                        })
                    });
                    for np in low_candidates.chain(n_base_min..=n_max) {
                        let Ok(lvp) = self.level(np, lp, sp, jp) else {
                            continue;
                        };
                        let ep = lvp.energy_au();
                        let omega = (e0 - ep).abs();
                        if omega < 1.0e-10 {
                            continue;
                        }
                        let (d_red, source) = self.reduced_e1_with_source(&lv0, &lvp);
                        if d_red.abs() < 1.0e-8 {
                            continue;
                        }
                        let a_rate = pref_a * omega.powi(3) * d_red * d_red;
                        let lbl = lvp.display_label();
                        if ep < e0 {
                            rate_rad += a_rate;
                            if a_rate > 0.0 {
                                channels.push(DecayChannel {
                                    energy_methods: Method::combine(&lv0.methods, &lvp.methods),
                                    matrix_method: Some(source.method()),
                                    e1_source: Some(source),
                                    final_state: lbl.clone(),
                                    frequency_ghz: omega * HA_TO_GHZ,
                                    rate_s_inv: a_rate,
                                    kind: "spontaneous".to_string(),
                                });
                            }
                        }
                        if temperature_k > 0.0 {
                            let x = omega / (KB_AU_PER_K * temperature_k);
                            if x < 50.0 {
                                let n_bar = 1.0 / (x.exp() - 1.0);
                                let bbr_r = a_rate * n_bar;
                                rate_bbr += bbr_r;
                                if bbr_r > 0.0 {
                                    channels.push(DecayChannel {
                                        energy_methods: Method::combine(&lv0.methods, &lvp.methods),
                                        matrix_method: Some(source.method()),
                                        e1_source: Some(source),
                                        final_state: lbl,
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
            }
        }

        self.add_closed_channel_decay(
            &lv0,
            temperature_k,
            &mut rate_rad,
            &mut rate_bbr,
            &mut channels,
        )?;

        // Spontaneous E2 and M1 decay between catalog low-n states (e.g. metastable 40Ca 3_1D2 ->
        // 4_1S0, 88Sr 4_1D2 -> 5_1S0, and 88Sr 5_3P2 -> 5_3P1) from the correlated DEA-EOM-CCSD table.
        #[cfg(feature = "dcb")]
        if self.has_low_n_catalog_level(&lv0) {
            if let Ok(table) = self.low_n_e1_table() {
                let src = match table.method() {
                    Method::DcbCi => E1Source::Ci,
                    _ => E1Source::DeaEomCcsd,
                };
                let src_label = lv0.display_label();
                if !table.e2_amplitudes.is_empty() {
                    for other in &table.states {
                        let Some(dst_label) = other.label.as_deref() else { continue };
                        if dst_label == src_label
                            || other.parity != (l0 % 2)
                            || other.j.abs_diff(j0.round() as usize) > 2
                            || (other.j as f64) + j0 < 2.0 - 1.0e-9
                        {
                            continue;
                        }
                        let Some(q_red) = table.e2_amplitude(&src_label, dst_label) else {
                            continue;
                        };
                        if q_red.abs() < 1.0e-8 {
                            continue;
                        }
                        let Ok(spec) = crate::constants::StateSpec::parse(dst_label) else {
                            continue;
                        };
                        let Ok(lvp) = self.level(spec.n, spec.l, spec.s as usize, spec.j) else {
                            continue;
                        };
                        let ep = lvp.energy_au();
                        if ep >= e0 {
                            continue;
                        }
                        let omega = e0 - ep;
                        let a_e2 = crate::dcb::multipole::einstein_a_e2_s_inv(omega, j0, q_red);
                        if a_e2 > 0.0 && a_e2.is_finite() {
                            rate_rad += a_e2;
                            channels.push(DecayChannel {
                                energy_methods: Method::combine(&lv0.methods, &lvp.methods),
                                matrix_method: Some(table.method()),
                                e1_source: Some(src),
                                final_state: dst_label.to_owned(),
                                frequency_ghz: omega * HA_TO_GHZ,
                                rate_s_inv: a_e2,
                                kind: "spontaneous_e2".to_string(),
                            });
                        }
                    }
                }
                if !table.m1_amplitudes.is_empty() {
                    for other in &table.states {
                        let Some(dst_label) = other.label.as_deref() else { continue };
                        if dst_label == src_label
                            || other.parity != (l0 % 2)
                            || other.j.abs_diff(j0.round() as usize) > 1
                            || (other.j as f64) + j0 < 1.0 - 1.0e-9
                        {
                            continue;
                        }
                        let Some(m1_red) = table.m1_amplitude(&src_label, dst_label) else {
                            continue;
                        };
                        if m1_red.abs() < 1.0e-8 {
                            continue;
                        }
                        let Ok(spec) = crate::constants::StateSpec::parse(dst_label) else {
                            continue;
                        };
                        let Ok(lvp) = self.level(spec.n, spec.l, spec.s as usize, spec.j) else {
                            continue;
                        };
                        let ep = lvp.energy_au();
                        if ep >= e0 {
                            continue;
                        }
                        let omega = e0 - ep;
                        let a_m1 = crate::dcb::multipole::einstein_a_m1_s_inv(omega, j0, m1_red);
                        if a_m1 > 0.0 && a_m1.is_finite() {
                            rate_rad += a_m1;
                            channels.push(DecayChannel {
                                energy_methods: Method::combine(&lv0.methods, &lvp.methods),
                                matrix_method: Some(table.method()),
                                e1_source: Some(src),
                                final_state: dst_label.to_owned(),
                                frequency_ghz: omega * HA_TO_GHZ,
                                rate_s_inv: a_m1,
                                kind: "spontaneous_m1".to_string(),
                            });
                        }
                    }
                }
            }
        }

        // Hyperfine-induced E1 quenching for metastable `n_g s n_g p ^3P_0 -> n_g s^2 ^1S_0`
        // optical clock states of odd isotopes (`I > 0`, Boyd et al., PRA 76, 022510 (2007)).
        #[cfg(feature = "dcb")]
        if n0 == self.ground_n()
            && l0 == 1
            && s0 == 1
            && j0 == 0.0
            && self.data.nuclear_spin_i.value > 0.0
        {
            if let Some(nuc) = self.data.nuclear_record() {
                if let Some(mu_n) = nuc.mu_n.as_ref().map(|m| m.value) {
                    if let Ok(table) = self.low_n_e1_table() {
                        let g_label = format!("{}_1S0", self.ground_n());
                        let c_label = lv0.display_label();
                        if let Some(a_hfs) = table.hyperfine_induced_clock_rate_s_inv(
                            &c_label,
                            &g_label,
                            nuc.spin.value,
                            mu_n,
                        ) {
                            let omega_clk = (lv0.energy_au()
                                - self.level(self.ground_n(), 0, 0, 0.0)?.energy_au())
                            .abs();
                            rate_rad += a_hfs;
                            channels.push(DecayChannel {
                                energy_methods: lv0.methods.clone(),
                                matrix_method: Some(table.method()),
                                e1_source: Some(E1Source::DeaEomCcsd),
                                final_state: g_label,
                                frequency_ghz: omega_clk * HA_TO_GHZ,
                                rate_s_inv: a_hfs,
                                kind: "spontaneous_hfs_e1".to_string(),
                            });
                        }
                    }
                }
            }
        }

        let is_ground = n0 == self.ground_n() && l0 == 0 && s0 == 0 && j0 == 0.0;
        crate::fields::require_modeled_decay(rate_rad, is_ground)?;
        channels.sort_by(|a, b| b.rate_s_inv.total_cmp(&a.rate_s_inv));

        let rate_tot = rate_rad + rate_bbr;
        let tau_rad_us = if rate_rad > 0.0 { 1.0e6 / rate_rad } else { f64::INFINITY };
        let tau_bbr_us = if rate_bbr > 0.0 { 1.0e6 / rate_bbr } else { f64::INFINITY };
        let tau_tot_us = if rate_tot > 0.0 { 1.0e6 / rate_tot } else { f64::INFINITY };

        Ok(LifetimeResult {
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

    /// Compute non-perturbative DC Stark map and weak-field polarizability for a divalent state
    /// using channel-weighted MQDT E1 dipoles across both singlet and triplet manifolds.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_stark_map(
        &self,
        n0: usize,
        l0: usize,
        s0: usize,
        j0: f64,
        mj: f64,
        e_min_v_cm: f64,
        e_max_v_cm: f64,
        steps: usize,
        dn: usize,
        l_max: usize,
    ) -> Result<StarkResult> {
        let lv0 = self.level(n0, l0, s0, j0)?;
        if !mj.is_finite()
            || mj.abs() > j0 + 1.0e-9
            || ((j0 - mj) - (j0 - mj).round()).abs() > 1.0e-6
        {
            bail!(
                "invalid magnetic sublevel mj={mj} for {} (|mj| must be <= j={j0})",
                lv0.display_label()
            );
        }

        // Collect basis states by effective quantum number nu in [nu_lo, nu_hi] so cross-l
        // partners whose integer quantum defect differs by 2-4 from lv0 (e.g. D <-> F, F <-> G)
        // are never truncated at small dn, while always keeping the target state itself.
        let dnu = (dn as f64) + 0.6;
        let nu_lo = (lv0.nu - dnu).max(1.0);
        let nu_hi = lv0.nu + dnu;
        let n_scan_hi = (nu_hi.ceil() as usize).saturating_add(6).max(n0.saturating_add(dn));
        let l_cap = l_max.max(l0).min(n_scan_hi.saturating_sub(1));
        let z_atom = self.data.atomic_number();

        let mut basis: Vec<DivalentLevel> = Vec::new();
        let mut target_idx: Option<usize> = None;

        for l in 0..=l_cap {
            let n_min_l = l + 1 + crate::constants::core_shells_by_l_znet(z_atom, 2, l);
            let n_scan_lo = (nu_lo.floor() as usize).saturating_sub(1).max(n_min_l);
            let n_scan_lo = if l == l0 { n_scan_lo.min(n0) } else { n_scan_lo };
            for s in [0usize, 1usize] {
                let j_lo = l.abs_diff(s);
                let j_hi = l + s;
                for ji in j_lo..=j_hi {
                    let j = ji as f64;
                    if mj.abs() > j + 1.0e-9 {
                        continue;
                    }
                    for n in n_scan_lo..=n_scan_hi {
                        if n <= l {
                            continue;
                        }
                        if n == n0 && l == l0 && s == s0 && (j - j0).abs() < 1.0e-6 {
                            target_idx = Some(basis.len());
                            basis.push(lv0.clone());
                        } else if let Ok(lv) = self.level(n, l, s, j) {
                            if lv.nu >= nu_lo && lv.nu <= nu_hi {
                                basis.push(lv);
                            }
                        }
                    }
                }
            }
        }
        let target_idx = match target_idx {
            Some(idx) => idx,
            None => {
                let idx = basis.len();
                basis.push(lv0.clone());
                idx
            }
        };

        let dim = basis.len();
        let e0 = basis[target_idx].energy_au();
        let mut dipole_methods = vec![None; dim];
        let mut all_dipole_methods = Vec::new();
        let mut rad_cache = RydbergRadialCache::new(0.0, 1.0);
        let mut z_mat = Mat::<f64>::zeros(dim, dim);
        for i in 0..dim {
            for k in (i + 1)..dim {
                if basis[i].l.abs_diff(basis[k].l) == 1
                    && (basis[i].j - basis[k].j).abs() <= 1.0 + 1.0e-9
                {
                    let (d_red, source) =
                        self.reduced_e1_with_source_cached(&basis[i], &basis[k], &mut rad_cache);
                    if d_red.abs() > 1.0e-10 {
                        let exp_p = (basis[i].j - mj).round() as i32;
                        let sgn = if exp_p.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        let val = sgn * wigner3j(basis[i].j, 1.0, basis[k].j, -mj, 0.0, mj) * d_red;
                        if val != 0.0 {
                            Method::extend(&mut all_dipole_methods, [source.method()]);
                            if i == target_idx {
                                dipole_methods[k] = Some(source.method());
                            } else if k == target_idx {
                                dipole_methods[i] = Some(source.method());
                            }
                        }
                        z_mat[(i, k)] = val;
                        z_mat[(k, i)] = val;
                    }
                }
            }
        }

        let mut alpha_methods = basis[target_idx].methods.clone();
        let mut alpha_dipoles = Vec::new();
        let mut alpha_au = 0.0;
        for (k, dipole_method) in dipole_methods.into_iter().enumerate() {
            if k == target_idx {
                continue;
            }
            let d = z_mat[(target_idx, k)];
            let de = basis[k].energy_au() - e0;
            if de.abs() > 1.0e-12 {
                if d != 0.0 {
                    Method::extend(&mut alpha_methods, basis[k].methods.iter().copied());
                    Method::extend(&mut alpha_dipoles, dipole_method);
                }
                alpha_au += 2.0 * d * d / de;
            }
        }
        let alpha_mhz_vcm2 = alpha_au * POL_AU_TO_MHZ_PER_VCM2;

        let n_pts = steps.max(2);
        let mut points = Vec::with_capacity(n_pts);
        for s_idx in 0..n_pts {
            let t = (s_idx as f64) / ((n_pts - 1) as f64);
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

        let mut methods = basis[target_idx].methods.clone();
        for level in &basis {
            Method::extend(&mut methods, level.methods.iter().copied());
        }
        Method::extend(&mut methods, all_dipole_methods);
        Method::extend(&mut methods, [Method::FieldDiagonalisation]);
        Method::extend(&mut alpha_methods, alpha_dipoles);
        Method::extend(&mut alpha_methods, [Method::StarkPerturbation]);
        Ok(StarkResult {
            methods,
            field_methods: [
                ("alpha_dc_mhz_per_vcm2".into(), alpha_methods.clone()),
                ("alpha_dc_au".into(), alpha_methods),
            ]
            .into(),
            species: self.data.species.clone(),
            state: lv0.display_label(),
            mj,
            basis_size: dim,
            alpha_dc_mhz_per_vcm2: alpha_mhz_vcm2,
            alpha_dc_au: alpha_au,
            points,
        })
    }

    /// Compute non-perturbative magnetic-field Zeeman + diamagnetic map for a divalent state
    /// using the perturbed MQDT Lande `g_J` and channel-weighted diamagnetic `r^2 sin^2(theta)` coupling.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_zeeman_map(
        &self,
        n0: usize,
        l0: usize,
        s0: usize,
        j0: f64,
        mj: f64,
        b_min_g: f64,
        b_max_g: f64,
        steps: usize,
        dn: usize,
    ) -> Result<ZeemanResult> {
        let mut lv0 = self.level(n0, l0, s0, j0)?;
        if mj.abs() > j0 + 1.0e-9 {
            bail!(
                "invalid magnetic sublevel mj={mj} for {} (|mj| must be <= j={j0})",
                lv0.display_label()
            );
        }
        let resolve_target_gj = self.has_low_n_catalog_level(&lv0);
        let resolve_basis_gj = mj.abs() > 1.0e-12;
        self.resolve_correlated_gj_native(resolve_target_gj, &mut lv0)?;
        let n_floor = self.ground_n().saturating_sub(1).max(1).min(n0);
        let n_lo = n0.saturating_sub(dn).max(n_floor);
        let n_hi = n0 + dn;
        let l_max = (l0 + 4).min(6);
        let mut basis: Vec<DivalentLevel> = Vec::new();
        let mut target_idx: Option<usize> = None;

        for n in n_lo..=n_hi {
            for l in 0..=l_max.min(n.saturating_sub(1)) {
                if (l as i32 - l0 as i32).rem_euclid(2) != 0 {
                    continue;
                }
                for s in [0usize, 1usize] {
                    let j_lo = l.abs_diff(s);
                    let j_hi = l + s;
                    for ji in j_lo..=j_hi {
                        let j = ji as f64;
                        if mj.abs() > j + 1.0e-9 {
                            continue;
                        }
                        if n == n0 && l == l0 && s == s0 && (j - j0).abs() < 1.0e-6 {
                            target_idx = Some(basis.len());
                            basis.push(lv0.clone());
                        } else if let Ok(mut lv) = self.level(n, l, s, j) {
                            self.resolve_correlated_gj_native(resolve_basis_gj, &mut lv)?;
                            basis.push(lv);
                        }
                    }
                }
            }
        }
        let target_idx = match target_idx {
            Some(idx) => idx,
            None => {
                let idx = basis.len();
                basis.push(lv0.clone());
                idx
            }
        };

        let dim = basis.len();
        let e0 = basis[target_idx].energy_au();
        let mut dia_mat = Mat::<f64>::zeros(dim, dim);
        let mut r2_exp = 0.0;

        for i in 0..dim {
            let l1 = basis[i].l;
            let j1 = basis[i].j;
            for k in i..dim {
                let l2 = basis[k].l;
                let j2 = basis[k].j;
                if l1.abs_diff(l2) == 0 || l1.abs_diff(l2) == 2 {
                    let ang = basis[i].ls_singlet_amp
                        * basis[k].ls_singlet_amp
                        * angular_sin2_theta_lsj(l1, 0.0, j1, mj, l2, j2, mj)
                        + basis[i].ls_triplet_amp
                            * basis[k].ls_triplet_amp
                            * angular_sin2_theta_lsj(l1, 1.0, j1, mj, l2, j2, mj);
                    if ang.abs() > 1.0e-12 {
                        let r2 = radial_e2_rydberg(basis[i].nu, l1, basis[k].nu, l2, 0.0);
                        if i == target_idx && k == target_idx {
                            r2_exp = basis[i].open_channel_fraction * r2;
                        }
                        let val = 0.125 * ang * r2;
                        dia_mat[(i, k)] = val;
                        dia_mat[(k, i)] = val;
                    }
                }
            }
        }

        let gj0 = lv0.lande_gj;
        let n_pts = steps.max(2);
        let mut points = Vec::with_capacity(n_pts);
        for s_idx in 0..n_pts {
            let t = (s_idx as f64) / ((n_pts - 1) as f64);
            let b_g = b_min_g + t * (b_max_g - b_min_g);
            let b_au = b_g / B_AU_GAUSS;
            let mut h = Scale(b_au * b_au) * &dia_mat;
            for (i, lv) in basis.iter().enumerate() {
                let lin_au = 0.5 * lv.lande_gj * mj * b_au;
                h[(i, i)] += (lv.energy_au() - e0) + lin_au;
            }
            let (_, eig_vecs) = crate::linalg::symmetric_eigen(&h);
            let mut best_col = 0usize;
            let mut best_ov = -1.0_f64;
            for c in 0..dim {
                let ov = eig_vecs[(target_idx, c)].powi(2);
                if ov > best_ov {
                    best_ov = ov;
                    best_col = c;
                }
            }
            // The target row of H v = E v gives (E - E_linear) v_t = B² (D v)_t.
            // Evaluate it directly so eigensolver roundoff on the scale of the
            // full spectrum cannot swamp a small diamagnetic shift.
            let v = eig_vecs.col(best_col);
            let dv = (0..dim).map(|i| dia_mat[(target_idx, i)] * v[i]).sum::<f64>();
            let dia_mhz = b_au * b_au * HA_TO_MHZ * dv / v[target_idx];
            let lin_mhz = MU_B_MHZ_PER_G * gj0 * mj * b_g;
            points.push(ZeemanPoint {
                b_field_gauss: b_g,
                linear_shift_mhz: lin_mhz,
                diamagnetic_shift_mhz: dia_mhz,
                total_shift_mhz: lin_mhz + dia_mhz,
                overlap_sq: best_ov,
            });
        }

        let mut methods = lv0.methods.clone();
        for level in &basis {
            Method::extend(&mut methods, level.methods.iter().copied());
            if let Some(gj_methods) = level.field_methods.get("lande_gj") {
                Method::extend(
                    &mut methods,
                    gj_methods
                        .iter()
                        .copied()
                        .filter(|m| matches!(m, Method::DeaEomCcsd | Method::DcbCi)),
                );
            }
        }
        Method::extend(&mut methods, [Method::CoulombRadial, Method::FieldDiagonalisation]);
        Ok(ZeemanResult {
            methods,
            species: self.data.species.clone(),
            state: lv0.display_label(),
            mj,
            lande_gj: gj0,
            field_methods: [(
                "lande_gj".into(),
                lv0.field_methods.get("lande_gj").unwrap_or(&lv0.methods).clone(),
            )]
            .into(),
            r2_expectation_a02: r2_exp,
            basis_size: dim,
            points,
        })
    }

    /// Compute full dense multi-multipole (`R^-3 + R^-4 + R^-5`) divalent pair interaction curve
    /// `V(R, theta, E, B)` for a homonuclear or hetero-state pair `|state_a; state_b>`.
    ///
    /// Performs exact single-atom `(E, B)` prediagonalization (Zeeman + Paschen-Back + diamagnetic
    /// `B^2` + DC Stark) per `m_J`, `nu`-windowed `S..l_max` (`F, G, H`) level collection,
    /// exact pre-truncation asymptotic `C5, C6, C8`, 3-tier short-range pair basis construction,
    /// and full dense pair-to-pair diagonalization across the `R` grid.
    pub fn compute_pair_interaction_ext(
        &self,
        cfg: &DivalentPairConfig,
    ) -> Result<PairInteractionResult> {
        let order = cfg.multipole_order.clamp(3, 5);
        let (na, la, sa, ja, mja) = cfg.state_a;
        let (nb, lb, sb, jb, mjb) = cfg.state_b;
        let mut lva0 = self.level(na, la, sa, ja)?;
        let mut lvb0 = self.level(nb, lb, sb, jb)?;
        let resolve_low_n_gj = cfg.b_field_gauss.abs() >= 1.0e-12;
        self.resolve_correlated_gj_native(resolve_low_n_gj, &mut lva0)?;
        self.resolve_correlated_gj_native(resolve_low_n_gj, &mut lvb0)?;

        let same_target = na == nb
            && la == lb
            && sa == sb
            && (ja - jb).abs() < 1.0e-9
            && (mja - mjb).abs() < 1.0e-9;

        let dnu = (cfg.dn.max(3) as f64) + 0.6;
        let nu_lo = (lva0.nu.min(lvb0.nu) - dnu).max(6.0);
        let nu_hi = lva0.nu.max(lvb0.nu) + dnu;
        let l_max = cfg.l_max.max(la.max(lb) + 1);
        let max_basis = cfg.max_basis.clamp(40, 1200);
        let b_au = cfg.b_field_gauss / B_AU_GAUSS;
        let e_au = cfg.e_field_v_cm / E_AU_V_PER_CM;

        // 1. Collect bare single-atom levels by effective quantum number nu in [nu_lo, nu_hi]
        // (avoids missing F/G/H states whose integer quantum defect differs by 3-5 from S/P/D!).
        let n_scan_lo = (nu_lo.floor() as usize).saturating_sub(1).max(6);
        let n_scan_hi = (nu_hi.ceil() as usize) + 6;
        let mut bare_levels: Vec<DivalentLevel> = Vec::new();
        let mut bare_a_idx: Option<usize> = None;
        let mut bare_b_idx: Option<usize> = None;

        for l in 0..=l_max {
            for s in [0usize, 1usize] {
                let j_lo = l.abs_diff(s);
                let j_hi = l + s;
                for ji in j_lo..=j_hi {
                    let j = ji as f64;
                    for n in n_scan_lo..=n_scan_hi {
                        if n <= l {
                            continue;
                        }
                        if let Ok(mut lv) = self.level(n, l, s, j) {
                            let is_a = n == na && l == la && s == sa && (j - ja).abs() < 1.0e-6;
                            let is_b = n == nb && l == lb && s == sb && (j - jb).abs() < 1.0e-6;
                            if is_a || is_b || (lv.nu >= nu_lo && lv.nu <= nu_hi) {
                                self.resolve_correlated_gj_native(resolve_low_n_gj, &mut lv)?;
                                let idx = bare_levels.len();
                                if is_a {
                                    bare_a_idx = Some(idx);
                                }
                                if is_b {
                                    bare_b_idx = Some(idx);
                                }
                                bare_levels.push(lv);
                            }
                        }
                    }
                }
            }
        }
        let bare_a_idx = bare_a_idx.unwrap_or_else(|| {
            let idx = bare_levels.len();
            bare_levels.push(lva0.clone());
            idx
        });
        let bare_b_idx = bare_b_idx.unwrap_or_else(|| {
            if same_target {
                bare_a_idx
            } else {
                let idx = bare_levels.len();
                bare_levels.push(lvb0.clone());
                idx
            }
        });
        let n_bare = bare_levels.len();

        // Single-orbital Numerov wavefunction cache: integrates each unique (nu, l) ONCE
        let mut rad_cache = crate::numerov::RydbergRadialCache::new(0.0, 1.0);
        let mut rad_get = |nu1: f64, l1: usize, nu2: f64, l2: usize, kind: u8| -> f64 {
            rad_cache.radial_rk(nu1, l1, nu2, l2, kind as usize)
        };

        // Precompute bare reduced E1 (and E2 if order >= 4) matrices
        let mut d1_red = vec![0.0_f64; n_bare * n_bare];
        let mut d2_red = if order >= 4 { vec![0.0_f64; n_bare * n_bare] } else { Vec::new() };
        for u in 0..n_bare {
            let lu = &bare_levels[u];
            if order >= 4 && lu.l > 0 && lu.j >= 1.0 - 1.0e-9 {
                let ang =
                    lu.ls_singlet_amp * lu.ls_singlet_amp * ck_lsj(lu.l, 0.0, lu.j, lu.l, lu.j, 2)
                        + lu.ls_triplet_amp
                            * lu.ls_triplet_amp
                            * ck_lsj(lu.l, 1.0, lu.j, lu.l, lu.j, 2);
                if ang.abs() > 1.0e-12 {
                    let rad = rad_get(lu.nu, lu.l, lu.nu, lu.l, 2);
                    d2_red[u * n_bare + u] = ang * rad;
                }
            }
            for v in (u + 1)..n_bare {
                let lv = &bare_levels[v];
                let dl = lu.l.abs_diff(lv.l);
                let dj = (lu.j - lv.j).abs();
                if dl == 1 && dj <= 1.0 + 1.0e-9 {
                    let ang = lu.ls_singlet_amp
                        * lv.ls_singlet_amp
                        * ck_lsj(lu.l, 0.0, lu.j, lv.l, lv.j, 1)
                        + lu.ls_triplet_amp
                            * lv.ls_triplet_amp
                            * ck_lsj(lu.l, 1.0, lu.j, lv.l, lv.j, 1);
                    if ang.abs() > 1.0e-12 {
                        let rad = rad_get(lu.nu, lu.l, lv.nu, lv.l, 1);
                        let val = self.equiv_electron_factor(lu, lv) * ang * rad;
                        if val.abs() > 1.0e-9 {
                            let sgn_uv = if ((lu.j - lv.j).round() as i32).rem_euclid(2) == 0 {
                                1.0
                            } else {
                                -1.0
                            };
                            d1_red[u * n_bare + v] = val;
                            d1_red[v * n_bare + u] = sgn_uv * val;
                        }
                    }
                } else if order >= 4
                    && (dl == 0 || dl == 2)
                    && (lu.l + lv.l >= 2)
                    && dj <= 2.0 + 1.0e-9
                    && (lu.j + lv.j) >= 2.0 - 1.0e-9
                {
                    let ang = lu.ls_singlet_amp
                        * lv.ls_singlet_amp
                        * ck_lsj(lu.l, 0.0, lu.j, lv.l, lv.j, 2)
                        + lu.ls_triplet_amp
                            * lv.ls_triplet_amp
                            * ck_lsj(lu.l, 1.0, lu.j, lv.l, lv.j, 2);
                    if ang.abs() > 1.0e-12 {
                        let rad = rad_get(lu.nu, lu.l, lv.nu, lv.l, 2);
                        let val = self.equiv_electron_factor(lu, lv) * ang * rad;
                        if val.abs() > 1.0e-7 {
                            let sgn_uv = if ((lu.j - lv.j).round() as i32).rem_euclid(2) == 0 {
                                1.0
                            } else {
                                -1.0
                            };
                            d2_red[u * n_bare + v] = val;
                            d2_red[v * n_bare + u] = sgn_uv * val;
                        }
                    }
                }
            }
        }

        // 2. Single-atom (E, B) prediagonalization and unified collinear pair solve
        let max_ji = bare_levels.iter().map(|lv| lv.j.round() as i32).max().unwrap_or(1);
        let mja_i = mja.round() as i32;
        let mjb_i = mjb.round() as i32;
        let m_reach = if order >= 4 { 3 } else { 2 };
        let mut active_m2: Vec<i32> = (-max_ji..=max_ji)
            .filter(|&m| (m - mja_i).abs() <= m_reach || (m - mjb_i).abs() <= m_reach)
            .map(|m| 2 * m)
            .collect();
        for m2_req in [2 * mja_i, 2 * mjb_i] {
            if !active_m2.contains(&m2_req) {
                active_m2.push(m2_req);
            }
        }
        active_m2.sort_unstable();

        let has_b = cfg.b_field_gauss.abs() >= 1.0e-12;
        let has_e = cfg.e_field_v_cm.abs() >= 1.0e-12;
        let bare_methods: Vec<Vec<Method>> = bare_levels
            .iter()
            .map(|lv| {
                let mut m = lv.methods.clone();
                if has_b {
                    if let Some(gj_methods) = lv.field_methods.get("lande_gj") {
                        Method::extend(
                            &mut m,
                            gj_methods
                                .iter()
                                .copied()
                                .filter(|m| matches!(m, Method::DeaEomCcsd | Method::DcbCi)),
                        );
                    }
                }
                m
            })
            .collect();
        let col_bare: Vec<crate::pair_collinear::CollinearBareLevel> = bare_levels
            .iter()
            .zip(&bare_methods)
            .map(|(lv, methods)| crate::pair_collinear::CollinearBareLevel {
                energy_au: lv.energy_au(),
                energy_methods: methods,
                l: lv.l,
                j_or_f: lv.j,
                j2: (2.0 * lv.j).round() as i32,
                open_channel_fraction: lv.open_channel_fraction,
                label: lv.display_label(),
            })
            .collect();

        let dressed_space = crate::pair_collinear::prediagonalize_m2_blocks(
            &col_bare,
            &active_m2,
            bare_a_idx,
            bare_b_idx,
            2 * mja_i,
            2 * mjb_i,
            has_b || has_e,
            |m2_val, mf, blk, e_ref_au, h1| {
                let mi = m2_val / 2;
                let nb = blk.len();
                for p in 0..nb {
                    let u = blk[p];
                    let lu = &bare_levels[u];
                    let mut diag = lu.energy_au() - e_ref_au;
                    if has_b {
                        diag += 0.5 * lu.lande_gj * mf * b_au;
                        let ang_s2 = lu.ls_singlet_amp
                            * lu.ls_singlet_amp
                            * angular_sin2_theta_lsj(lu.l, 0.0, lu.j, mf, lu.l, lu.j, mf)
                            + lu.ls_triplet_amp
                                * lu.ls_triplet_amp
                                * angular_sin2_theta_lsj(lu.l, 1.0, lu.j, mf, lu.l, lu.j, mf);
                        let r2 = rad_get(lu.nu, lu.l, lu.nu, lu.l, 2);
                        diag += 0.125 * b_au * b_au * ang_s2 * r2;
                    }
                    h1[(p, p)] = diag;
                    for q in (p + 1)..nb {
                        let v = blk[q];
                        let lv = &bare_levels[v];
                        let mut off = 0.0;
                        let dl = lu.l.abs_diff(lv.l);
                        let dj = (lu.j - lv.j).abs();
                        if has_e && dl == 1 && dj <= 1.0 + 1.0e-9 {
                            let d_uv = d1_red[u * n_bare + v];
                            if d_uv.abs() > 1.0e-9 {
                                let sgn = if ((lu.j.round() as i32) - mi).rem_euclid(2) == 0 {
                                    1.0
                                } else {
                                    -1.0
                                };
                                off += e_au * sgn * wigner3j(lu.j, 1.0, lv.j, -mf, 0.0, mf) * d_uv;
                            }
                        }
                        if has_b {
                            if dl == 0 && dj <= 1.0 + 1.0e-9 && (lu.nu - lv.nu).abs() <= 3.0 {
                                let muz_ang = lu.ls_singlet_amp
                                    * lv.ls_singlet_amp
                                    * mu_z_matrix_elem_lsj(lu.l, 0.0, lu.j, lv.j, mf)
                                    + lu.ls_triplet_amp
                                        * lv.ls_triplet_amp
                                        * mu_z_matrix_elem_lsj(lu.l, 1.0, lu.j, lv.j, mf);
                                if muz_ang.abs() > 1.0e-12 {
                                    let ov = rad_get(lu.nu, lu.l, lv.nu, lv.l, 0);
                                    off += 0.5 * b_au * muz_ang * ov;
                                }
                            }
                            if (dl == 0 || dl == 2)
                                && dj <= 2.0 + 1.0e-9
                                && (lu.nu - lv.nu).abs() <= 3.5
                            {
                                let ang_s2 = lu.ls_singlet_amp
                                    * lv.ls_singlet_amp
                                    * angular_sin2_theta_lsj(lu.l, 0.0, lu.j, mf, lv.l, lv.j, mf)
                                    + lu.ls_triplet_amp
                                        * lv.ls_triplet_amp
                                        * angular_sin2_theta_lsj(
                                            lu.l, 1.0, lu.j, mf, lv.l, lv.j, mf,
                                        );
                                if ang_s2.abs() > 1.0e-12 {
                                    let r2 = rad_get(lu.nu, lu.l, lv.nu, lv.l, 2);
                                    off += 0.125 * b_au * b_au * ang_s2 * r2;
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

        let r2_a_a02 = rad_get(lva0.nu, lva0.l, lva0.nu, lva0.l, 2).max(0.0);
        let r2_b_a02 = rad_get(lvb0.nu, lvb0.l, lvb0.nu, lvb0.l, 2).max(0.0);
        Ok(crate::pair_collinear::solve_collinear_pair(
            &crate::pair_collinear::CollinearPairInput {
                species: &self.data.species,
                bare_levels: &col_bare,
                bare_a_idx,
                bare_b_idx,
                target_a_label: lva0.display_label(),
                target_b_label: lvb0.display_label(),
                m_a: mja,
                m_b: mjb,
                m_half_int: false,
                same_target,
                has_fields: has_b || has_e,
                d1_red: &d1_red,
                d2_red: &d2_red,
                dressed_space: &dressed_space,
                r2_a_a02,
                r2_b_a02,
                theta_deg: cfg.theta_deg,
                e_field_v_cm: cfg.e_field_v_cm,
                b_field_gauss: cfg.b_field_gauss,
                multipole_order: order,
                max_basis,
                pair_window_ghz: cfg.pair_window_ghz,
                tier_b_frac: 0.25,
                r_min_um: cfg.r_min_um,
                r_max_um: cfg.r_max_um,
                steps: cfg.steps,
                omega_mhz: cfg.omega_mhz,
            },
        ))
    }

    /// Compute channel-weighted non-perturbative dense divalent pair interaction `V(R, theta, B)`
    /// and asymptotic `C6` across singlet and triplet dipole-coupled channels.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_pair_interaction(
        &self,
        state: (usize, usize, usize, f64, f64),
        theta_deg: f64,
        b_field_gauss: f64,
        r_min_um: f64,
        r_max_um: f64,
        steps: usize,
        omega_mhz: f64,
        dn: usize,
    ) -> Result<PairInteractionResult> {
        let mut cfg = DivalentPairConfig::homonuclear(
            state,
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

    /// Scan near-resonant zero-field Forster pair channels for a homonuclear even divalent state.
    pub fn scan_forster_resonances(
        &self,
        state: (usize, usize, usize, f64, f64),
        theta_deg: f64,
        max_defect_mhz: f64,
        dn: usize,
        top: usize,
    ) -> Result<ForsterScanResult> {
        let (n0, l0, s0, j0, mj0) = state;
        let lv0 = self.level(n0, l0, s0, j0)?;
        if !mj0.is_finite()
            || mj0.abs() > j0 + 1.0e-9
            || ((j0 - mj0) - (j0 - mj0).round()).abs() > 1.0e-6
        {
            bail!(
                "invalid magnetic sublevel mj={mj0} for {} (|mj| must be <= j={j0})",
                lv0.display_label()
            );
        }
        let e0_au = lv0.energy_au();
        let theta_rad = theta_deg.to_radians();
        let dnu = (dn.max(2) as f64) + 0.8;
        let nu_lo = (lv0.nu - dnu).max(1.0);
        let nu_hi = lv0.nu + dnu;
        let n_scan_hi = (nu_hi.ceil() as usize).saturating_add(6).max(n0.saturating_add(dn));
        let z_atom = self.data.atomic_number();
        let mut rad_cache = RydbergRadialCache::new(0.0, 1.0);

        let mut single_cands: Vec<(DivalentLevel, f64)> = Vec::new();
        for dl in [-1i32, 1i32] {
            let lp_i = l0 as i32 + dl;
            if lp_i < 0 {
                continue;
            }
            let lp = lp_i as usize;
            let n_min_lp = lp + 1 + crate::constants::core_shells_by_l_znet(z_atom, 2, lp);
            let n_scan_lo = (nu_lo.floor() as usize).saturating_sub(1).max(n_min_lp);
            for sp in [0usize, 1usize] {
                let j_lo = lp.abs_diff(sp);
                let j_hi = lp + sp;
                for jp_i in j_lo..=j_hi {
                    let jp = jp_i as f64;
                    if (jp - j0).abs() > 1.0 + 1.0e-9 || (j0 == 0.0 && jp == 0.0) {
                        continue;
                    }
                    for np in n_scan_lo..=n_scan_hi {
                        if np <= lp {
                            continue;
                        }
                        if let Ok(lvp) = self.level(np, lp, sp, jp) {
                            if lvp.nu < nu_lo || lvp.nu > nu_hi {
                                continue;
                            }
                            let (d_red, _) =
                                self.reduced_e1_with_source_cached(&lv0, &lvp, &mut rad_cache);
                            if d_red.abs() > 1.0 {
                                single_cands.push((lvp, d_red));
                            }
                        }
                    }
                }
            }
        }

        let p0 = (j0 - mj0).round() as i32;
        let sgn0 = if p0.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let mut candidates = Vec::new();
        for (i, (la, da)) in single_cands.iter().enumerate() {
            let ja_i = la.j.round() as i32;
            for (j, (lb, db)) in single_cands.iter().enumerate().skip(i) {
                let defect_au = (la.energy_au() + lb.energy_au()) - 2.0 * e0_au;
                let defect_mhz = defect_au * HA_TO_MHZ;
                if defect_mhz.abs() > max_defect_mhz {
                    continue;
                }
                let jb_i = lb.j.round() as i32;
                let mut v2 = 0.0;
                let mut best_ma = 0.0;
                let mut best_mb = 0.0;
                let mut best_v = 0.0;
                for ma_i in -ja_i..=ja_i {
                    let ma = ma_i as f64;
                    let q1 = (mj0 - ma).round() as i32;
                    if q1.abs() > 1 {
                        continue;
                    }
                    let a1 = sgn0 * wigner3j(j0, 1.0, la.j, -mj0, q1 as f64, ma) * da;
                    for mb_i in -jb_i..=jb_i {
                        let mb = mb_i as f64;
                        let q2 = (mj0 - mb).round() as i32;
                        if q2.abs() > 1 {
                            continue;
                        }
                        let b1 = sgn0 * wigner3j(j0, 1.0, lb.j, -mj0, q2 as f64, mb) * db;
                        let w = multipole_angular_weight(1, 1, q1, q2, theta_rad);
                        let v = (w * a1 * b1).abs();
                        if v > best_v {
                            best_v = v;
                            best_ma = ma;
                            best_mb = mb;
                        }
                        v2 += v * v;
                    }
                }
                if v2 < 1.0e-8 {
                    continue;
                }
                let mult = if i == j { 1.0 } else { 2.0 };
                let energies =
                    Method::combine(&Method::combine(&lv0.methods, &la.methods), &lb.methods);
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
                    c3_ghz_um3: v2.sqrt() * C3_AU_TO_GHZ_UM3,
                    c6_contrib_ghz_um6: if defect_au.abs() > 1.0e-12 {
                        -mult * (v2 / defect_au) * C6_AU_TO_GHZ_UM6
                    } else {
                        0.0
                    },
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

        let lbl = lv0.display_label();
        Ok(ForsterScanResult {
            species1: self.data.species.clone(),
            state1: lbl.clone(),
            mj1: mj0,
            species2: self.data.species.clone(),
            state2: lbl,
            mj2: mj0,
            theta_deg,
            max_defect_mhz,
            candidates,
        })
    }

    /// Compute asymptotic van der Waals `C6` in `GHz * um^6` for `n 1S0 + n 1S0` divalent pairs
    /// using channel-weighted MQDT dipoles and energy defects.
    pub fn pair_c6_1s0(&self, n: usize) -> Result<f64> {
        let res =
            self.compute_pair_interaction((n, 0, 0, 0.0, 0.0), 0.0, 0.0, 5.0, 12.0, 2, 2.0, 5)?;
        Ok(res.c6_ghz_um6)
    }

    /// Compute closed-shell ground-state `ns^2 1S0 + n's^2 1S0` dispersion via exact
    /// imaginary-frequency Casimir-Polder quadrature using two-electron `CI+MBPT(GW)+TDHF-RPA`.
    pub fn compute_ground_pair_interaction(
        &self,
        other: &DivalentAtom,
        r_min_um: f64,
        r_max_um: f64,
        steps: usize,
        omega_mhz: f64,
    ) -> Result<PairInteractionResult> {
        anyhow::ensure!(
            r_min_um.is_finite() && r_min_um > 0.0,
            "pair separation r_min_um must be finite and positive (got {r_min_um})"
        );
        anyhow::ensure!(
            r_max_um.is_finite() && r_max_um >= r_min_um,
            "pair separation r_max_um must be finite and >= r_min_um (got {r_max_um} < {r_min_um})"
        );
        anyhow::ensure!(
            omega_mhz.is_finite() && omega_mhz > 0.0,
            "Rabi frequency omega_mhz must be finite and positive (got {omega_mhz})"
        );
        let ra = self.ab_initio_ci_rpa(false, false, self.cache_dir.as_deref())?;
        let rb = if (other.data.z.value - self.data.z.value).abs() < 1.0e-6 {
            ra.clone()
        } else {
            other.ab_initio_ci_rpa(false, false, other.cache_dir.as_deref())?
        };
        let c6_disp_au = crate::ci_rpa::compute_divalent_ground_c6_au(&ra, &rb)?;
        let c6_ghz_um6 = -c6_disp_au * C6_AU_TO_GHZ_UM6;
        let omega_ghz = omega_mhz * 1.0e-3;
        let blockade_radius_um = (c6_ghz_um6.abs() / omega_ghz).powf(1.0 / 6.0);
        let ga = self.level(self.ground_n(), 0, 0, 0.0)?;
        let gb = other.level(other.ground_n(), 0, 0, 0.0)?;
        let r2_a = 0.5 * ga.nu * ga.nu * (5.0 * ga.nu * ga.nu + 1.0);
        let r2_b = 0.5 * gb.nu * gb.nu * (5.0 * gb.nu * gb.nu + 1.0);
        let le_roy_radius_um = 2.0 * (r2_a.sqrt() + r2_b.sqrt()) * A0_M * 1.0e6;
        let n_steps = steps.max(2);
        let mut curve = Vec::with_capacity(n_steps);
        for i in 0..n_steps {
            let frac = i as f64 / (n_steps - 1) as f64;
            let r_um = r_min_um + frac * (r_max_um - r_min_um);
            let e_mhz = c6_ghz_um6 * 1000.0 / r_um.powi(6);
            curve.push(crate::pair::PairCurvePoint {
                methods: vec![Method::CiRpa, Method::CasimirPolder],
                field_methods: Default::default(),
                r_um,
                energy_shift_mhz: e_mhz,
                perturbative_c6_mhz: e_mhz,
                perturbative_total_mhz: e_mhz,
                target_overlap_sq: 1.0,
                dominant_admixture: "continuum Casimir-Polder".to_string(),
                open_channel_fraction: 1.0,
                nearest_intruder_mhz: None,
                beyond_le_roy: r_um <= le_roy_radius_um,
            });
        }
        let mut short_range_warnings = Vec::new();
        if r_min_um <= le_roy_radius_um {
            short_range_warnings.push(format!(
                "r_min ({:.3} um) <= Le Roy radius R_LR ({:.3} um): electronic overlap invalidates multipole expansion",
                r_min_um, le_roy_radius_um
            ));
        }
        let methods = vec![Method::CiRpa, Method::CasimirPolder];
        Ok(PairInteractionResult {
            methods: methods.clone(),
            field_methods: crate::pair::pair_field_methods(&methods),
            species: self.data.species.clone(),
            state: ga.display_label(),
            mj: 0.0,
            species2: other.data.species.clone(),
            state2: gb.display_label(),
            mj2: 0.0,
            theta_deg: 0.0,
            phi_deg: None,
            e_field_v_cm: 0.0,
            b_field_gauss: 0.0,
            e_vec_v_cm: None,
            b_vec_gauss: None,
            multipole_order: 3,
            single_atom_shift_a_mhz: 0.0,
            single_atom_shift_b_mhz: 0.0,
            asymptotic_field_shift_mhz: 0.0,
            c5_ghz_um5: 0.0,
            c6_ghz_um6,
            c6_au: Some(c6_disp_au),
            c8_ghz_um8: 0.0,
            forster_cancellation_factor: 1.0,
            blockade_radius_um,
            le_roy_radius_um,
            omega_mhz,
            basis_size: ra.osc_1s0.len(),
            top_forster_channels: Vec::new(),
            curve,
            spaghetti_spectrum: Vec::new(),
            short_range_warnings,
            truncation_est_c6_ghz_um6: None,
            truncation_est_rel: None,
        })
    }
}

/// Configuration for the dense multi-multipole divalent short-range pair solver
/// (`DivalentAtom::compute_pair_interaction_ext`).
#[derive(Debug, Clone)]
pub struct DivalentPairConfig {
    /// Target state of atom A: `(n, l, s, j, m_j)`.
    pub state_a: (usize, usize, usize, f64, f64),
    /// Target state of atom B: `(n, l, s, j, m_j)`.
    pub state_b: (usize, usize, usize, f64, f64),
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

impl DivalentPairConfig {
    #[allow(clippy::too_many_arguments)]
    pub fn homonuclear(
        state: (usize, usize, usize, f64, f64),
        theta_deg: f64,
        b_field_gauss: f64,
        r_min_um: f64,
        r_max_um: f64,
        steps: usize,
        omega_mhz: f64,
    ) -> Self {
        Self {
            state_a: state,
            state_b: state,
            theta_deg,
            e_field_v_cm: 0.0,
            b_field_gauss,
            multipole_order: 3,
            r_min_um,
            r_max_um,
            steps,
            omega_mhz,
            dn: 4,
            l_max: (state.1 + 3).max(3),
            max_basis: 280,
            pair_window_ghz: 2.0,
        }
    }
}
