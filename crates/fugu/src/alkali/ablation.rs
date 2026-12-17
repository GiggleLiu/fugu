//! Diagnostic core-correlation ablations, FE-DVR hydrogenic E2, and Sturmian `r^4` sum rules.

use super::*;

impl AlkaliAtom {
    fn calibrated_dfcp_channel(&self, l: usize, j: f64) -> Mat<f64> {
        let n0 = self.data.n_base(l);
        let h_cm = self.data.hartree_mu_cm();
        let lbl = format!("{}{}{}/2", n0, l_letter(l), (2.0 * j).round() as i32);
        let e_target = self
            .data
            .quantum_defects
            .as_ref()
            .and_then(|qd| qd.low_n_anchors.get(&lbl))
            .map(|(eb_cm, _)| -eb_cm / h_cm);
        let z = self.data.atomic_number();
        let rho0 = if self.data.z_net > 1 { 0.75 * rho_seed_for_z(z) } else { rho_seed_for_z(z) };
        let rho_cal = if let (Some(et), false) = (e_target, self.core.orbitals.is_empty()) {
            let f = |rh: f64| self.lowest_valence_energy(l, j, rh) - et;
            let mut a = 0.25_f64;
            let mut b = 6.0_f64;
            let mut fa = f(a);
            let fb = f(b);
            if fa * fb <= 0.0 {
                for _ in 0..34 {
                    let m = 0.5 * (a + b);
                    let fm = f(m);
                    if fm.abs() < 1.0e-10 || (b - a).abs() < 1.0e-7 {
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
                0.5 * (a + b)
            } else {
                rho0
            }
        } else {
            rho0
        };
        self.build_channel_hamiltonian(l, j, rho_cal)
    }

    fn static_pol_from_hamiltonians(
        &self,
        h_s: &Mat<f64>,
        h_p1: &Mat<f64>,
        h_p3: &Mat<f64>,
        dv_dir: &[f64],
        rpa_u: &[crate::core_df::RpaResponseChannel],
        alpha_core: f64,
    ) -> f64 {
        let n_grid = self.grid.n();
        let n_core_s = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            0,
        );
        let (ev_s, vecs_s) = crate::linalg::symmetric_eigen(h_s);
        let e0 = ev_s[n_core_s];
        let psi0 = crate::linalg::mat_col_as_slice(&vecs_s, n_core_s);

        let mut alpha_val = 0.0;
        for (jp, kap, h_p) in [(0.5_f64, 1_i32, h_p1), (1.5_f64, -2_i32, h_p3)] {
            let mut rhs_proj = apply_rpa_dipole_to_vec(
                1,
                jp,
                0,
                0.5,
                psi0,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                dv_dir,
                rpa_u,
            );
            let mut m_mat = h_p.clone();
            for i in 0..n_grid {
                m_mat[(i, i)] -= e0;
            }
            for oc in self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap) {
                let dot: f64 = oc.psi.iter().zip(rhs_proj.iter()).map(|(&a, &b)| a * b).sum();
                for i in 0..n_grid {
                    rhs_proj[i] -= dot * oc.psi[i];
                }
                for i in 0..n_grid {
                    for j in 0..n_grid {
                        m_mat[(i, j)] += 50.0 * oc.psi[i] * oc.psi[j];
                    }
                }
            }
            let x = crate::linalg::lu_solve_vec(&m_mat, &rhs_proj)
                .unwrap_or_else(|| Col::zeros(n_grid));
            alpha_val += (1.0 / 3.0) * crate::linalg::dot(rhs_proj.as_ref(), x.as_ref());
        }
        alpha_val + alpha_core
    }

    /// Diagnostic five-rung core-correlation ablation for static ground-state polarizability `alpha_0` (`a0^3`):
    /// `(df_bare, dfcp_bare, brueckner_bare, brueckner_direct_rpa, full_nonlocal_rpa)`.
    pub fn ablation_static_pol_au(&self) -> (f64, f64, f64, f64, f64) {
        let n_grid = self.grid.n();
        let zero_dv = vec![0.0; n_grid];
        let h_df_s = &self.h_df_by_lj[&(0, -1)];
        let h_df_p1 = &self.h_df_by_lj[&(1, 1)];
        let h_df_p3 = &self.h_df_by_lj[&(1, -2)];
        let a_df_bare =
            self.static_pol_from_hamiltonians(h_df_s, h_df_p1, h_df_p3, &zero_dv, &[], 0.0);

        let h_cp_s = self.calibrated_dfcp_channel(0, 0.5);
        let h_cp_p1 = self.calibrated_dfcp_channel(1, 0.5);
        let h_cp_p3 = self.calibrated_dfcp_channel(1, 1.5);
        let a_dfcp_bare = self.static_pol_from_hamiltonians(
            &h_cp_s,
            &h_cp_p1,
            &h_cp_p3,
            &zero_dv,
            &[],
            self.core.alpha_d_rpa_0,
        );

        let h_b_s = &self.h_by_lj[&(0, -1)];
        let h_b_p1 = &self.h_by_lj[&(1, 1)];
        let h_b_p3 = &self.h_by_lj[&(1, -2)];
        let a_b_bare = self.static_pol_from_hamiltonians(
            h_b_s,
            h_b_p1,
            h_b_p3,
            &zero_dv,
            &[],
            self.core.alpha_d_rpa_0,
        );
        let a_b_dir = self.static_pol_from_hamiltonians(
            h_b_s,
            h_b_p1,
            h_b_p3,
            &self.core.dv_rpa_0,
            &[],
            self.core.alpha_d_rpa_0,
        );
        let (a_full, _) = self.ground_dynamic_pol_au(0.0, 0.0);
        (a_df_bare, a_dfcp_bare, a_b_bare, a_b_dir, a_full)
    }

    fn eig_state_positive_tail(h: &Mat<f64>, idx: usize) -> Vec<f64> {
        let (_, evecs) = crate::linalg::symmetric_eigen(h);
        let mut v = evecs.col(idx).to_owned();
        let flip = v.iter().rev().find(|&&x| x.abs() > 1.0e-3).is_some_and(|&x| x < 0.0);
        if flip {
            v = -v;
        }
        crate::linalg::col_as_slice(&v).to_vec()
    }

    #[allow(clippy::too_many_arguments)]
    fn ablation_multipole_core(
        &self,
        rank: usize,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
    ) -> Option<(f64, f64, f64, f64)> {
        let k1 = (l1, kappa_for(l1, j1));
        let k2 = (l2, kappa_for(l2, j2));
        let idx1 = n1.checked_sub(l1 + 1)?;
        let idx2 = n2.checked_sub(l2 + 1)?;
        let zero_dv = vec![0.0; self.grid.n()];
        let dv_dir = if rank == 1 { &self.core.dv_rpa_0 } else { &self.core.dv_rpa_q_0 };
        let eval_me = |p1: colmat::ColRef<'_, f64>, p2: &[f64], dv: &[f64]| -> f64 {
            let rhs = if rank == 1 {
                apply_rpa_dipole_to_vec(
                    l1,
                    j1,
                    l2,
                    j2,
                    p2,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    dv,
                    &[],
                )
            } else {
                apply_rpa_quadrupole_to_vec(
                    l1,
                    j1,
                    l2,
                    j2,
                    p2,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    dv,
                    &[],
                )
            };
            crate::linalg::dot(p1, rhs.as_ref()).abs()
        };

        let p1_df = Self::eig_state_positive_tail(self.h_df_by_lj.get(&k1)?, idx1);
        let p2_df = Self::eig_state_positive_tail(self.h_df_by_lj.get(&k2)?, idx2);
        let m_df = eval_me(crate::linalg::col_from_slice(&p1_df).as_ref(), &p2_df, &zero_dv);

        let (_, v1) = self.low_spec.get(&k1)?;
        let (_, v2) = self.low_spec.get(&k2)?;
        let p1 = v1.col(idx1);
        let p2 = crate::linalg::mat_col_as_slice(v2, idx2);
        let m_b_bare = eval_me(p1, p2, &zero_dv);
        let m_b_dir = eval_me(p1, p2, dv_dir);
        let m_full = self.reduced_multipole_with_method(rank, n1, l1, j1, n2, l2, j2).0.abs();
        Some((m_df, m_b_bare, m_b_dir, m_full))
    }

    /// Diagnostic five-rung core-correlation ablation for low-lying reduced E1 matrix element `|<1||d||2>|` (`e a0`):
    /// `(df_bare, dfcp_bare, brueckner_bare, brueckner_direct_rpa, full_nonlocal_rpa)`.
    pub fn ablation_reduced_e1(
        &self,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
    ) -> Option<(f64, f64, f64, f64, f64)> {
        let (d_df, d_b_bare, d_b_dir, d_full) =
            self.ablation_multipole_core(1, n1, l1, j1, n2, l2, j2)?;
        let idx1 = n1.checked_sub(l1 + 1)?;
        let idx2 = n2.checked_sub(l2 + 1)?;
        let zero_dv = vec![0.0; self.grid.n()];
        let p1_cp = Self::eig_state_positive_tail(&self.calibrated_dfcp_channel(l1, j1), idx1);
        let p2_cp = Self::eig_state_positive_tail(&self.calibrated_dfcp_channel(l2, j2), idx2);
        let d_cp = crate::linalg::dot(
            crate::linalg::col_from_slice(&p1_cp).as_ref(),
            apply_rpa_dipole_to_vec(
                l1,
                j1,
                l2,
                j2,
                &p2_cp,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                &zero_dv,
                &[],
            )
            .as_ref(),
        )
        .abs();
        Some((d_df, d_cp, d_b_bare, d_b_dir, d_full))
    }

    /// Diagnostic four-rung core-correlation ablation for low-lying reduced E2 matrix element `|<1||Q||2>|` (`e a0^2`):
    /// `(df_bare, brueckner_bare, brueckner_direct_rpa, full_nonlocal_rpa)`.
    pub fn ablation_reduced_e2(
        &self,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
    ) -> Option<(f64, f64, f64, f64)> {
        self.ablation_multipole_core(2, n1, l1, j1, n2, l2, j2)
    }

    /// Diagnostic ground-state dynamic polarizability ablation testing infinite-mass frequency scaling
    /// (`use_reduced_mass = false`) or truncated bound-state sum (`bound_only_count = Some(k)`).
    pub fn ground_dynamic_pol_ablation(
        &self,
        omega_au: f64,
        de_hfs_au: f64,
        use_reduced_mass: bool,
        bound_only_count: Option<usize>,
    ) -> f64 {
        let n_grid = self.grid.n();
        let n_core_s = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            0,
        );
        let n_core_p = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            1,
        );
        let mass_scale = if use_reduced_mass { HA_TO_CM / self.data.hartree_mu_cm() } else { 1.0 };
        let omega_mu = omega_au * mass_scale;
        let de_hfs_mu = de_hfs_au * mass_scale;

        let (ev_s, v_s) = &self.low_spec[&(0, -1)];
        let e0 = ev_s[n_core_s] + de_hfs_mu;
        let psi0_slice = crate::linalg::mat_col_as_slice(v_s, n_core_s);

        let (alpha_core, _, dv_rpa, rpa_u) = if omega_au.abs() < 1.0e-12 {
            (
                self.core.alpha_d_rpa_0,
                self.core.beta_rpa_0,
                self.core.dv_rpa_0.clone(),
                self.core.rpa_u_0.clone(),
            )
        } else {
            solve_rel_rpa_core_full(
                self.data.atomic_number(),
                &self.grid,
                &self.g_k,
                &self.core.v_dir,
                &self.core.orbitals,
                omega_au,
            )
        };

        let mut alpha_val = 0.0;
        for (jp, kap) in [(0.5_f64, 1_i32), (1.5_f64, -2_i32)] {
            let mut rhs_proj = apply_rpa_dipole_to_vec(
                1,
                jp,
                0,
                0.5,
                psi0_slice,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                &dv_rpa,
                &rpa_u,
            );
            if let Some(k_bound) = bound_only_count {
                let (ev_p, v_p) = &self.low_spec[&(1, kap)];
                let end = (n_core_p + k_bound).min(ev_p.len());
                for (m_idx, &ev_m) in ev_p.iter().enumerate().take(end).skip(n_core_p) {
                    let de = ev_m - e0;
                    let d = crate::linalg::dot(v_p.col(m_idx), rhs_proj.as_ref());
                    alpha_val += (1.0 / 3.0) * (de * d * d) / (de * de - omega_mu * omega_mu);
                }
            } else {
                let h_p = &self.h_by_lj[&(1, kap)];
                let mut m_plus = h_p.clone();
                let mut m_minus = h_p.clone();
                for i in 0..n_grid {
                    m_plus[(i, i)] -= e0 + omega_mu;
                    m_minus[(i, i)] -= e0 - omega_mu;
                }
                for oc in self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap) {
                    let dot: f64 = oc.psi.iter().zip(rhs_proj.iter()).map(|(&a, &b)| a * b).sum();
                    for i in 0..n_grid {
                        rhs_proj[i] -= dot * oc.psi[i];
                    }
                    for i in 0..n_grid {
                        for j in 0..n_grid {
                            let sh = 50.0 * oc.psi[i] * oc.psi[j];
                            m_plus[(i, j)] += sh;
                            m_minus[(i, j)] += sh;
                        }
                    }
                }
                let x_p = crate::linalg::lu_solve_vec(&m_plus, &rhs_proj)
                    .unwrap_or_else(|| Col::zeros(n_grid));
                let x_m = crate::linalg::lu_solve_vec(&m_minus, &rhs_proj)
                    .unwrap_or_else(|| Col::zeros(n_grid));
                alpha_val += (1.0 / 6.0)
                    * (crate::linalg::dot(rhs_proj.as_ref(), x_p.as_ref())
                        + crate::linalg::dot(rhs_proj.as_ref(), x_m.as_ref()));
            }
        }
        alpha_val + alpha_core
    }

    /// Find tune-out wavelength in nm under ablation mode (`use_reduced_mass`, `bound_only_count`).
    pub fn find_tune_out_ablation_nm(
        &self,
        f_opt: Option<f64>,
        use_reduced_mass: bool,
        bound_only_count: Option<usize>,
    ) -> Result<f64> {
        let n_s = self.data.n_base(0);
        let n_p = self.data.n_base(1);
        let de_hfs = self.ground_hfs_shift_au(f_opt);
        let e_s = self.energy_au(n_s, 0, 0.5) + de_hfs;
        let w1 = (self.energy_au(n_p, 1, 0.5) - e_s).abs();
        let w2 = (self.energy_au(n_p, 1, 1.5) - e_s).abs();
        let (w_lo, w_hi) = if w1 < w2 { (w1, w2) } else { (w2, w1) };

        let mut a = w_lo + 0.03 * (w_hi - w_lo);
        let mut b = w_hi - 0.03 * (w_hi - w_lo);
        let mut fa =
            self.ground_dynamic_pol_ablation(a, de_hfs, use_reduced_mass, bound_only_count);
        let fb = self.ground_dynamic_pol_ablation(b, de_hfs, use_reduced_mass, bound_only_count);
        if fa * fb > 0.0 {
            bail!("ablation tune-out failed to bracket for {}", self.data.species);
        }
        for _ in 0..45 {
            let m = 0.5 * (a + b);
            let fm =
                self.ground_dynamic_pol_ablation(m, de_hfs, use_reduced_mass, bound_only_count);
            if fm.abs() < 1.0e-10 || (b - a).abs() < 1.0e-12 {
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
        Ok(omega_au_to_wavelength_nm(0.5 * (a + b)))
    }

    /// Diagnostic Rydberg dynamic polarizability `(alpha_scalar, alpha_vector)` as a function of
    /// principal-quantum-number sum window `dn`, comparing naive truncated sum (`use_patenotte = false`)
    /// against Patenotte `O(omega^-2, omega^-3)` sum-rule subtraction (`use_patenotte = true`).
    pub fn polarizability_window(
        &self,
        n: usize,
        l: usize,
        j: f64,
        wavelength_nm: f64,
        dn: usize,
        use_patenotte: bool,
    ) -> (f64, f64) {
        let omega_au =
            if wavelength_nm > 0.0 { wavelength_nm_to_omega_au(wavelength_nm) } else { 0.0 };
        let use_patenotte = use_patenotte && omega_au > 0.0;
        let e0 = self.energy_au(n, l, j);
        let a_core = self.core.alpha_d_rpa_0;
        let mut s_val = 0.0;
        let mut v_val = 0.0;
        let window = n.saturating_sub(dn)..=n + dn;
        for (lp, jp, levels) in polarizability_channels(&self.data, window, l, j) {
            let vector_weight = vector_polarizability_weight(j, jp);
            for np in levels {
                let de = self.energy_au(np, lp, jp) - e0;
                if de.abs() < 1.0e-11 {
                    continue;
                }
                let d = self.reduced_e1(n, l, j, np, lp, jp);
                let d2 = d * d;
                let denom = de * de - omega_au * omega_au;
                if d2 < 1.0e-14 || denom.abs() < 1.0e-12 {
                    continue;
                }
                let (scalar, vector) =
                    dipole_response(j, vector_weight, de, d2, omega_au, use_patenotte);
                s_val += scalar;
                v_val += vector;
            }
        }
        let alpha_scalar = if use_patenotte {
            -1.0 / (omega_au * omega_au) + s_val + a_core
        } else {
            s_val + a_core
        };
        (alpha_scalar, v_val)
    }

    /// Evaluate the radial trap potential `(rho_um, u_point_mhz, u_pond_mhz)` for a Rydberg state
    /// across transverse offsets `rhos_um` in a Gaussian `TEM00` or hollow bottle `LG01` optical tweezer.
    #[allow(clippy::too_many_arguments)]
    pub fn ponderomotive_radial_profile(
        &self,
        n: usize,
        l: usize,
        j: f64,
        mj: f64,
        wavelength_nm: f64,
        waist_um: f64,
        beam: TweezerBeam,
        power_mw: f64,
        rhos_um: &[f64],
    ) -> Vec<(f64, f64, f64)> {
        let base_pol = self.polarizability(n, l, j, None, wavelength_nm);
        let lv = self.level(n, l, j);
        let ad = self.data.alpha_d_core_au.value;
        let z_net = self.data.z_net_f();
        let lam_um = wavelength_nm * 1.0e-3;
        let z_r_um = std::f64::consts::PI * waist_um * waist_um / lam_um.max(1.0e-9);

        let (xs, ys) =
            integrate_rydberg_wf_sqrt_znet(lv.nu, l, ad, 0.4, 0.02 / z_net.sqrt(), z_net);
        let hx = xs[1] - xs[0];
        let (gl_mu, gl_w) = gauss_legendre_nodes_weights(24);
        let theta_dens: Vec<f64> =
            gl_mu.iter().map(|&mu| spin_orbit_polar_density(l, j, mj, mu)).collect();
        let n_phi = 16usize;
        let cos_phis: Vec<f64> = (0..n_phi)
            .map(|k| (2.0 * std::f64::consts::PI * (k as f64) / (n_phi as f64)).cos())
            .collect();

        let p_w = power_mw * 1.0e-3;
        let w_m = waist_um * 1.0e-6;
        let i0_si = match beam {
            TweezerBeam::Gaussian => 2.0 * p_w / (std::f64::consts::PI * w_m * w_m),
            TweezerBeam::Bottle => {
                2.0 * p_w / (std::f64::consts::E * std::f64::consts::PI * w_m * w_m)
            }
        };
        let au_to_mhz = (POL_AU_TO_SI * i0_si) / (2.0 * C_SI * EPS0_SI * H_SI) * 1.0e-6;
        let alpha_val = base_pol.alpha_scalar_au - base_pol.alpha_core_au;

        rhos_um
            .iter()
            .map(|&rho0| {
                let mut eta = 0.0;
                let mut norm = 0.0;
                for (i, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
                    let p_rad = 2.0 * x * x * y * y;
                    if p_rad < 1.0e-18 {
                        continue;
                    }
                    let wt_r = if i == 0 || i + 1 == xs.len() { 0.5 } else { 1.0 } * hx;
                    let r_um = x * x * A0_UM;
                    norm += wt_r * p_rad;
                    let mut ang = 0.0;
                    for ((&mu, &w_mu), &dens) in
                        gl_mu.iter().zip(gl_w.iter()).zip(theta_dens.iter())
                    {
                        let sin_th = (1.0 - mu * mu).max(0.0).sqrt();
                        let rho_e = r_um * sin_th;
                        let z_e = r_um * mu;
                        let mut phi_avg = 0.0;
                        for &cphi in &cos_phis {
                            let rho_tot = (rho0 * rho0 + rho_e * rho_e + 2.0 * rho0 * rho_e * cphi)
                                .max(0.0)
                                .sqrt();
                            phi_avg += beam_intensity_ratio(rho_tot, z_e, waist_um, z_r_um, beam);
                        }
                        ang += w_mu * dens * (phi_avg / (n_phi as f64));
                    }
                    eta += wt_r * p_rad * ang;
                }
                let eta_val = if norm > 0.0 { eta / norm } else { 0.0 };
                let f_core = beam_intensity_ratio(rho0, 0.0, waist_um, z_r_um, beam);
                let alpha_pt = base_pol.alpha_scalar_au * f_core;
                let alpha_pond = base_pol.alpha_core_au * f_core + alpha_val * eta_val;
                (rho0, -alpha_pt * au_to_mhz, -alpha_pond * au_to_mhz)
            })
            .collect()
    }

    /// Diagnostic C^0-only (derivative-kinked) FE-DVR inner Rydberg matching onto `h_by_lj`
    /// without derivative continuity, for comparison against exact `C^1` bridge-node matching.
    fn matched_rydberg_fedvr_wf_c0_kinked(&self, nu: f64, l: usize, j: f64) -> Option<Col<f64>> {
        let kap = kappa_for(l, j);
        let h_ch = self.h_by_lj.get(&(l, kap))?;
        let n_grid = self.grid.n();
        let z_net = self.data.z_net_f();
        let ad = self.core.alpha_d_rpa_0.max(self.data.alpha_d_core_au.value);
        let h_step = 0.012 / z_net.sqrt();
        let r_in = if ad > 0.0 { 0.5 * ad.cbrt().clamp(0.6, 2.0) } else { 1.0e-5 };
        let (xs, ys) = integrate_rydberg_wf_sqrt_znet(nu, l, ad, r_in, h_step, z_net);
        let x0 = xs[0];

        let eval_u_out = |r: f64| -> f64 {
            let x = r.sqrt();
            let pos = (x - x0) / h_step;
            if pos < 1.0 || pos >= (xs.len() - 2) as f64 {
                let idx = (pos.round() as isize).clamp(0, (xs.len() - 1) as isize) as usize;
                return x.sqrt() * ys[idx];
            }
            let i = pos.floor() as usize;
            let t = pos - (i as f64);
            let c0 = -t * (t - 1.0) * (t - 2.0) / 6.0;
            let c1 = (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0;
            let c2 = -(t + 1.0) * t * (t - 2.0) / 2.0;
            let c3 = (t + 1.0) * t * (t - 1.0) / 6.0;
            x.sqrt() * (c0 * ys[i - 1] + c1 * ys[i] + c2 * ys[i + 1] + c3 * ys[i + 2])
        };

        let p_ord = self.grid.order;
        let r_lo = (20.0 / z_net).min(0.45 * self.grid.r_max);
        let r_hi = (48.0 / z_net).min(0.90 * self.grid.r_max);
        let mut best_bridge: Option<(usize, usize, f64)> = None;
        let mut best_amp = 0.0_f64;
        for e in 0..self.grid.edges.len().saturating_sub(2) {
            let m_idx = (e + 1) * p_ord - 1;
            if m_idx >= n_grid {
                break;
            }
            let r_m = self.grid.r[m_idx];
            if r_m >= r_lo && r_m <= r_hi {
                let amp = eval_u_out(r_m).abs();
                if amp > best_amp {
                    best_amp = amp;
                    best_bridge = Some((e, m_idx, r_m));
                }
            }
        }
        let (e_match, m, r_m) = best_bridge?;
        let e_ryd = -0.5 * z_net * z_net / (nu * nu);
        let u_m = eval_u_out(r_m);
        let u_ext: Vec<f64> = (m..n_grid)
            .map(|j_idx| self.grid.w[j_idx].sqrt() * eval_u_out(self.grid.r[j_idx]))
            .collect();
        let mut rhs = Col::<f64>::zeros(m);
        for i in 0..m {
            let mut acc = 0.0;
            for (j_off, &uj) in u_ext.iter().enumerate() {
                acc += h_ch[(i, m + j_off)] * uj;
            }
            rhs[i] = -acc;
        }
        let mut lhs = h_ch.submatrix(0, 0, m, m).to_owned();
        for i in 0..m {
            lhs[(i, i)] -= e_ryd;
        }
        let u_in = crate::linalg::lu_solve_vec(&lhs, &rhs)?;
        let w_left = (self.grid.edges[e_match + 1] - self.grid.edges[e_match])
            / ((p_ord * (p_ord + 1)) as f64);
        let norm_in_exact = crate::linalg::dot(u_in.as_ref(), u_in.as_ref()) + w_left * u_m * u_m;
        let x_m = r_m.sqrt();
        let idx_m = (((x_m - x0) / h_step).max(0.0).floor() as usize).min(xs.len() - 1);
        let mut norm_in_num = 0.0;
        if idx_m >= 2 {
            let m_even = if idx_m.is_multiple_of(2) { idx_m } else { idx_m - 1 };
            let mut s = 2.0 * xs[0] * xs[0] * ys[0] * ys[0]
                + 2.0 * xs[m_even] * xs[m_even] * ys[m_even] * ys[m_even];
            for i in 1..m_even {
                let wt = if i.is_multiple_of(2) { 2.0 } else { 4.0 };
                s += wt * 2.0 * xs[i] * xs[i] * ys[i] * ys[i];
            }
            norm_in_num = s * (h_step / 3.0);
        }
        let scale = 1.0 / (1.0 - norm_in_num + norm_in_exact).max(1.0e-12).sqrt();
        let mut u_full = Col::<f64>::zeros(n_grid);
        for i in 0..m {
            u_full[i] = u_in[i] * scale;
        }
        for (j_off, &uj) in u_ext.iter().enumerate() {
            u_full[m + j_off] = uj * scale;
        }
        Some(u_full)
    }

    /// Compare hybrid low-`n` <-> Rydberg reduced E1 matrix element `|<1||d||2>|` across three
    /// matching methods: `(bare_numerov, c0_kinked_brueckner, c1_exact_bridge)`.
    pub fn reduced_e1_rydberg_modes(
        &self,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
    ) -> (f64, f64, f64) {
        let c1 = ck_j(l1, j1, l2, j2, 1);
        let lv1 = self.level(n1, l1, j1);
        let lv2 = self.level(n2, l2, j2);
        let bare = (c1
            * radial_e1_rydberg_znet(
                lv1.nu,
                l1,
                lv2.nu,
                l2,
                self.core.alpha_d_rpa_0.max(self.data.alpha_d_core_au.value),
                self.data.z_net_f(),
            ))
        .abs();

        let d_c1 = self.reduced_e1(n1, l1, j1, n2, l2, j2).abs();

        let k1 = (l1, kappa_for(l1, j1));
        let k2 = (l2, kappa_for(l2, j2));
        let is_hyb1 = n1 <= self.data.n_base(l1) + 1 && self.low_spec.contains_key(&k1);
        let is_hyb2 = n2 <= self.data.n_base(l2) + 1 && self.low_spec.contains_key(&k2);
        let d_c0 = if is_hyb1 && n2 > self.data.n_base(l2) + 2 {
            let idx1 = n1 - (l1 + 1);
            let (_, v1) = &self.low_spec[&k1];
            let p1 = crate::linalg::mat_col_as_slice(v1, idx1);
            if let Some(u2) = self.matched_rydberg_fedvr_wf_c0_kinked(lv2.nu, l2, j2) {
                let d_vec = apply_rpa_dipole_to_vec(
                    l2,
                    j2,
                    l1,
                    j1,
                    p1,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    &self.core.dv_rpa_0,
                    &self.core.rpa_u_0,
                );
                crate::linalg::dot(u2.as_ref(), d_vec.as_ref()).abs()
            } else {
                bare
            }
        } else if is_hyb2 && n1 > self.data.n_base(l1) + 2 {
            let idx2 = n2 - (l2 + 1);
            let (_, v2) = &self.low_spec[&k2];
            let p2 = crate::linalg::mat_col_as_slice(v2, idx2);
            if let Some(u1) = self.matched_rydberg_fedvr_wf_c0_kinked(lv1.nu, l1, j1) {
                let d_vec = apply_rpa_dipole_to_vec(
                    l1,
                    j1,
                    l2,
                    j2,
                    p2,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    &self.core.dv_rpa_0,
                    &self.core.rpa_u_0,
                );
                crate::linalg::dot(u1.as_ref(), d_vec.as_ref()).abs()
            } else {
                bare
            }
        } else {
            d_c1
        };
        (bare, d_c0, d_c1)
    }
}

/// Exact cutoff-free FE-DVR hydrogenic `E2` radial and reduced matrix elements
/// `(<n1 l1 | r^2 | n2 l2>, <n1 l1 j1 || r^2 C^(2) || n2 l2 j2>)` for pure `-1/r` Coulomb potential.
pub fn exact_hydrogen_e2_fedvr(
    n1: usize,
    l1: usize,
    j1: f64,
    n2: usize,
    l2: usize,
    j2: f64,
) -> (f64, f64) {
    let c2 = ck_j(l1, j1, l2, j2, 2);
    if c2.abs() < 1.0e-12 {
        return (0.0, 0.0);
    }
    let n_max = n1.max(n2) as f64;
    let r_max = (2.0 * n_max * (n_max + 8.0)).max(55.0);
    let edges = FeDvr::graded_edges(r_max, 12, 12, 0.005, 6.0, 1.3);
    let grid = FeDvr::new(edges, 8, true);
    let ng = grid.n();

    let solve_l = |n: usize, l: usize| -> Col<f64> {
        let mut h = grid.t_kin.clone();
        let ll = (l * (l + 1)) as f64;
        for i in 0..ng {
            let r = grid.r[i];
            h[(i, i)] += -1.0 / r + 0.5 * ll / (r * r);
        }
        let (_, eig_vecs) = crate::linalg::symmetric_eigen(&h);
        let idx = n - (l + 1);
        let mut v = eig_vecs.col(idx).to_owned();
        let flip = v.iter().rev().find(|&&x| x.abs() > 1e-4).is_some_and(|&x| x < 0.0);
        if flip {
            v = -v;
        }
        v
    };

    let p1 = solve_l(n1, l1);
    let p2 = solve_l(n2, l2);
    let mut rad = 0.0;
    for i in 0..ng {
        let r = grid.r[i];
        rad += p1[i] * r * r * p2[i];
    }
    (rad, c2 * rad)
}

/// Solve symmetric tridiagonal system `T x = b` in `O(m)` via Thomas algorithm.
pub(super) fn solve_sym_tridiag(diag: &[f64], off: &[f64], rhs: &[f64]) -> Vec<f64> {
    let m = diag.len();
    if m == 0 {
        return Vec::new();
    }
    let mut c = vec![0.0; m];
    let mut d = vec![0.0; m];
    let mut b0 = diag[0];
    if m > 1 {
        c[0] = off[0] / b0;
    }
    d[0] = rhs[0] / b0;
    for i in 1..m {
        b0 = diag[i] - off[i - 1] * c[i - 1];
        if i + 1 < m {
            c[i] = off[i] / b0;
        }
        d[i] = (rhs[i] - off[i - 1] * d[i - 1]) / b0;
    }
    let mut x = vec![0.0; m];
    x[m - 1] = d[m - 1];
    for i in (0..m - 1).rev() {
        x[i] = d[i] - c[i] * x[i + 1];
    }
    x
}

/// Exact complete-spectrum (bound + continuum) second-order perturbation sum
/// `S_2 = sum_{m != n} |<m l | r^-4 | n l>|^2 / (E_n - E_m)` for a hydrogenic state `(n, l)`
/// (`l >= 3`), evaluated in `O(M)` via the Coulomb-Sturmian tridiagonal representation
/// where `(H_0 - E_n) S_k = (lambda (k - k_0) / r) S_k` and `x = 2 lambda r` is symmetric
/// tridiagonal (`J`), so `<S_j | x^-3 | S_{k_0}> = (J^-3 e_{k_0})_j`.
///
/// The second-order dipole core-polarization shift is `E^(2) = 0.25 * alpha_d^2 * S_2 < 0`
/// (Drake & Swainson, Phys. Rev. A 44, 5448 (1991); Allinson et al., Phys. Rev. A 111, 062802 (2025)).
pub(super) fn sturmian_second_order_r4_sum(n: usize, l: usize, z_net: f64) -> f64 {
    if l < 3 || n <= l {
        return 0.0;
    }
    let nf = n as f64;
    let lam = z_net / nf;
    let k0 = n - l - 1;
    let a = (2 * l + 1) as f64;
    let m = (k0 + 260).max(300);
    let mut diag = Vec::with_capacity(m);
    let mut off = Vec::with_capacity(m - 1);
    for k in 0..m {
        let kf = k as f64;
        diag.push(2.0 * kf + a + 1.0);
        if k + 1 < m {
            let kp1 = (k + 1) as f64;
            off.push(-(kp1 * (kp1 + a)).sqrt());
        }
    }
    let mut e_k0 = vec![0.0; m];
    e_k0[k0] = 1.0;
    let y1 = solve_sym_tridiag(&diag, &off, &e_k0);
    let y2 = solve_sym_tridiag(&diag, &off, &y1);
    let y3 = solve_sym_tridiag(&diag, &off, &y2);

    let scale_r4 = (2.0 * lam).powi(3);
    let r4_num = (lam / nf) * scale_r4 * y3[k0];
    let inv_2lam = 0.5 / lam;
    let norm_u = (lam / nf).sqrt();

    let mut s2 = 0.0;
    for j in 0..m {
        if j == k0 {
            continue;
        }
        let s_j = if j + 1 == k0 {
            off[j] * inv_2lam
        } else if j == k0 + 1 {
            off[k0] * inv_2lam
        } else {
            0.0
        };
        let rhs_j = norm_u * (scale_r4 * y3[j] - r4_num * s_j);
        let denom = lam * ((j as isize - k0 as isize) as f64);
        s2 -= (rhs_j * rhs_j) / denom;
    }
    s2
}
