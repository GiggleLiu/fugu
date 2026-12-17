//! Dynamic/static/imaginary polarizability, tune-out wavelengths, ponderomotive traps, and ground `C_6`.

use super::*;

impl AlkaliAtom {
    /// Whether `build_df_channel_hamiltonian` / `build_channel_hamiltonian` uses the exact
    /// nonrelativistic Coulomb operator (true only for bare-nucleus Z=1 hydrogen isotopes).
    pub(super) fn uses_nonrel_coulomb(&self) -> bool {
        self.data.atomic_number() == 1 && self.core.orbitals.is_empty()
    }

    /// Validate FE-DVR cavity and energy-threshold eligibility for lowest-valence Sternheimer
    /// polarizability, returning `(idx0, e0_mu, omega_mu, mass_scale)`.
    pub(super) fn low_n_sternheimer_state(
        &self,
        n: usize,
        l: usize,
        j: f64,
        omega_au: f64,
        de_hfs_au: f64,
    ) -> Option<(usize, f64, f64, f64)> {
        if l > 2 || n != self.data.n_base(l) {
            return None;
        }
        let kap0 = kappa_for(l, j);
        let (ev0, _) = self.low_spec.get(&(l, kap0))?;
        let idx0 = n.checked_sub(l + 1)?;
        if idx0 >= ev0.len() || ev0[idx0] >= 0.0 {
            return None;
        }
        // Bare-nucleus hydrogenic atoms use exact infinite-mass Hartree units (matching
        // `ground_imag_pol_with_rpa` and the exact Casimir-Polder `1H` C6 limit); multi-electron
        // calibrated FE-DVR Hamiltonians are calibrated in reduced-mass Hartree units (`2 * R_mu`).
        let mass_scale =
            if self.core.orbitals.is_empty() { 1.0 } else { HA_TO_CM / self.data.hartree_mu_cm() };
        let omega_mu = omega_au * mass_scale;
        let de_hfs_mu = de_hfs_au * mass_scale;
        let e0 = ev0[idx0] + de_hfs_mu;
        // For excited states, stay cleanly below the box ionization threshold so real-frequency
        // Sternheimer does not hit discretized positive-energy box pseudostates.
        if l > 0 && e0 + omega_mu >= -5.0e-3 {
            return None;
        }
        Some((idx0, e0, omega_mu, mass_scale))
    }

    /// Calibration and model provenance methods actually used for channel `(l, j)` in low-`n`
    /// Sternheimer polarizability.
    fn sternheimer_channel_methods(&self, l: usize, j: f64) -> Vec<Method> {
        if self.core.orbitals.is_empty() {
            return Vec::new();
        }
        let n0 = self.data.n_base(l);
        if l <= 2 {
            if !self.calibrate_brueckner {
                return Vec::new();
            }
            let lbl = format!("{}{}{}/2", n0, l_letter(l), (2.0 * j).round() as i32);
            let has_anchor = self
                .data
                .quantum_defects
                .as_ref()
                .is_some_and(|qd| qd.low_n_anchors.contains_key(&lbl));
            if has_anchor {
                self.level(n0, l, j).methods
            } else {
                Vec::new()
            }
        } else {
            let mut methods = vec![Method::OneElectronModelPotential];
            if self.calibrate_brueckner {
                Method::extend(&mut methods, self.level(n0, l, j).methods);
            }
            methods
        }
    }

    /// Check that bound intermediate poles in channel `(lp, jp)` are not cavity-shifted across
    /// `e0 +- omega_mu` or materially displaced relative to their exact/spectroscopic detunings.
    #[allow(clippy::too_many_arguments)]
    fn channel_poles_converged(
        &self,
        n0: usize,
        l0: usize,
        j0: f64,
        lp: usize,
        jp: f64,
        e0: f64,
        omega_mu: f64,
        mass_scale: f64,
        evals: &[f64],
    ) -> bool {
        let is_nonrel_coulomb = self.uses_nonrel_coulomb();
        let n_core = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            lp,
        );
        // Compare box transition gaps against `self.level()` (reduced-mass / Dirac-split energies)
        // so excited-state poles stay sign- and detuning-consistent with `level()` and SOS fallback.
        let e0_ref = self.level(n0, l0, j0).energy_au * mass_scale;
        // Reject any pole shifted across omega or whose cavity/model gap shift exceeds tolerance
        // near resonance or for near-degenerate small-gap transitions (including static omega == 0).
        let rel_tol = if self.core.orbitals.is_empty() { 1.0e-3 } else { 2.0e-2 };
        let deg_idx = if is_nonrel_coulomb { n0.checked_sub(lp + 1) } else { None };
        for (m, &em) in evals.iter().enumerate().skip(n_core) {
            if em >= -1.0e-4 {
                break;
            }
            if deg_idx == Some(m) {
                continue;
            }
            let n_m = m + lp + 1;
            let e_ref = self.level(n_m, lp, jp).energy_au * mass_scale;
            let gap_box = em - e0;
            let gap_ref = e_ref - e0_ref;
            let shift = (gap_box - gap_ref).abs();
            let near_degenerate = gap_ref.abs() < 0.05 * e0_ref.abs();
            // High-n states far above e0 + omega form part of the discretized continuum pseudospectrum
            // whose Gauss-quadrature sum converges exponentially with r_max; reject whenever a pole
            // crosses omega (sign flip), is near-degenerate with an inaccurate gap (even at omega=0),
            // or approaches resonance with an unconverged gap shift.
            for sign in [1.0_f64, -1.0_f64] {
                let d_box = gap_box - sign * omega_mu;
                let d_ref = gap_ref - sign * omega_mu;
                if d_box * d_ref <= 0.0 {
                    return false;
                }
                let det = d_ref.abs().min(d_box.abs());
                let near_resonant = omega_mu > 0.0 && det < 0.25 * gap_ref.abs().max(1.0e-6);
                if (near_resonant || near_degenerate) && shift > rel_tol * det {
                    return false;
                }
            }
        }
        true
    }

    /// Continuum-complete low-`n` dynamic scalar, vector, and tensor polarizability
    /// `(alpha_scalar, alpha_vector, alpha_tensor, alpha_core)` in `a0^3`, solved via exact
    /// FE-DVR Sternheimer equations `(H_{l' j'} - E_0 +- omega) psi^(+-) = d_RPA * psi_0`
    /// plus frequency-dependent relativistic RPA core polarizability and the exact real-frequency
    /// valence-core Pauli-blocking counterterm `delta_alpha_vc(omega)`.
    ///
    /// Returns `None` if `(n, l, j)` is not cleanly contained inside the FE-DVR cavity.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn low_n_dynamic_pol_full_with_rpa(
        &self,
        n: usize,
        l: usize,
        j: f64,
        omega_au: f64,
        de_hfs_au: f64,
        alpha_core: f64,
        dv_rpa: &[f64],
        rpa_u: &[crate::core_df::RpaResponseChannel],
    ) -> Option<(f64, f64, f64, f64)> {
        let (idx0, e0, omega_mu, mass_scale) =
            self.low_n_sternheimer_state(n, l, j, omega_au, de_hfs_au)?;
        let kap0 = kappa_for(l, j);
        let (_, v0) = self.low_spec.get(&(l, kap0))?;
        let n_grid = self.grid.n();
        let psi0_slice = crate::linalg::mat_col_as_slice(v0, idx0);
        let is_ground = l == 0;
        let zero_dv = vec![0.0; n_grid];

        let c_scalar = 1.0 / (3.0 * (2.0 * j + 1.0));
        let mut alpha_val = 0.0;
        let mut alpha_vec = 0.0;
        let mut alpha_ten = 0.0;
        let z = self.data.atomic_number();
        let z_net = self.data.z_net.max(1);
        let rho_f_seed = if z_net > 1 { 0.75 * rho_seed_for_z(z) } else { rho_seed_for_z(z) };

        for lp in [l.checked_sub(1), l.checked_add(1)].into_iter().flatten() {
            for jp in [lp as f64 - 0.5, lp as f64 + 0.5] {
                if jp <= 0.0 || (jp - j).abs() > 1.0 + 1.0e-9 {
                    continue;
                }
                let kap = kappa_for(lp, jp);
                let h_owned;
                let h_ch: &Mat<f64> = if let Some(h) = self.h_by_lj.get(&(lp, kap)) {
                    h
                } else {
                    let rho_ch = if self.calibrate_brueckner && !self.core.orbitals.is_empty() {
                        let e_target =
                            self.level(self.data.n_base(lp), lp, jp).energy_au * mass_scale;
                        self.calibrate_dfcp_rho(lp, jp, e_target, rho_f_seed)
                    } else {
                        rho_f_seed
                    };
                    h_owned = self.build_channel_hamiltonian(lp, jp, rho_ch);
                    &h_owned
                };
                // Ground state (`is_ground`) always retains continuum-complete Sternheimer
                // (never falling back to Rydberg sum-rule subtraction whose `-1/omega^2` term
                // has the wrong sign below threshold, e.g. 1H 1S at 105 nm).
                if !is_ground {
                    let evals_owned;
                    let evals_ch: &[f64] = if let Some((ev_p, _)) = self.low_spec.get(&(lp, kap)) {
                        ev_p
                    } else {
                        evals_owned = crate::linalg::symmetric_eigenvalues(h_ch);
                        &evals_owned
                    };
                    if !self.channel_poles_converged(
                        n, l, j, lp, jp, e0, omega_mu, mass_scale, evals_ch,
                    ) {
                        return None;
                    }
                }

                let mut rhs_proj = apply_rpa_dipole_to_vec(
                    lp,
                    jp,
                    l,
                    j,
                    psi0_slice,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    dv_rpa,
                    rpa_u,
                );
                let c_vec = vector_polarizability_weight(j, jp);
                let c_ten = if j >= 1.0 { tensor_polarizability_weight(j, jp) } else { 0.0 };

                let core_ch: Vec<&crate::core_df::CoreOrbital> =
                    self.core.orbitals.iter().filter(|o| o.l == lp && o.kappa == kap).collect();
                let d_bare_vec = if core_ch.is_empty() {
                    None
                } else {
                    Some(apply_rpa_dipole_to_vec(
                        lp,
                        jp,
                        l,
                        j,
                        psi0_slice,
                        &self.grid,
                        &self.g_k,
                        &self.core.orbitals,
                        &zero_dv,
                        &[],
                    ))
                };

                // Project out occupied core orbitals in channel (lp, kap) via level shift +50 Ha
                // AND apply the exact real-frequency valence-core Pauli-blocking counterterm
                // delta_alpha_vc(omega) for scalar, vector, and tensor components.
                let mut m_plus = h_ch.clone();
                let mut m_minus = h_ch.clone();
                for i in 0..n_grid {
                    m_plus[(i, i)] -= e0 + omega_mu;
                    m_minus[(i, i)] -= e0 - omega_mu;
                }
                // Exact nonrelativistic Coulomb Hamiltonians (bare-nucleus Z=1 hydrogen) have
                // analytic l-degeneracy within each principal shell n (E_{n,l'} == E_{n,l}).
                // Identify the degenerate partner by principal quantum number m_deg = n - (lp + 1)
                // rather than numerical energy tolerance so cavity-split manifolds (e.g. 3P-3D)
                // never introduce spurious poles, while preserving the exact Delta = 0 vector
                // response (-w_1 * d^2 / omega). Bare Z >= 2 ions (e.g. He+) use ZORA with real
                // fine-structure splitting and must NOT apply nonrelativistic degeneracy projection.
                if self.uses_nonrel_coulomb() {
                    if let Some(m_deg) = n.checked_sub(lp + 1) {
                        if let Some((ev_p, v_p)) = self.low_spec.get(&(lp, kap)) {
                            if m_deg < ev_p.len() {
                                let pm = crate::linalg::mat_col_as_slice(v_p, m_deg);
                                let dot: f64 =
                                    pm.iter().zip(rhs_proj.iter()).map(|(&a, &b)| a * b).sum();
                                if omega_mu > 0.0 {
                                    alpha_vec -= c_vec * dot * dot / omega_mu;
                                }
                                for i in 0..n_grid {
                                    rhs_proj[i] -= dot * pm[i];
                                }
                                for i in 0..n_grid {
                                    for j_idx in 0..n_grid {
                                        let sh = 50.0 * pm[i] * pm[j_idx];
                                        m_plus[(i, j_idx)] += sh;
                                        m_minus[(i, j_idx)] += sh;
                                    }
                                }
                            }
                        }
                    }
                }
                for oc in &core_ch {
                    let mut dot_rpa = 0.0;
                    for i in 0..n_grid {
                        dot_rpa += oc.psi[i] * rhs_proj[i];
                    }
                    if let Some(ref d_bare) = d_bare_vec {
                        let mut dot_bare = 0.0;
                        for i in 0..n_grid {
                            dot_bare += oc.psi[i] * d_bare[i];
                        }
                        let de = e0 - oc.energy_au;
                        let denom = de * de - omega_mu * omega_mu;
                        if denom.abs() > 1.0e-12 {
                            alpha_val -= 2.0 * c_scalar * de * dot_bare * dot_rpa / denom;
                            if omega_mu > 0.0 {
                                alpha_vec += c_vec * omega_mu * dot_bare * dot_rpa / denom;
                            }
                            if j >= 1.0 {
                                alpha_ten -= c_ten * de * dot_bare * dot_rpa / denom;
                            }
                        }
                    }
                    for i in 0..n_grid {
                        rhs_proj[i] -= dot_rpa * oc.psi[i];
                    }
                    for i in 0..n_grid {
                        for j_idx in 0..n_grid {
                            let sh = 50.0 * oc.psi[i] * oc.psi[j_idx];
                            m_plus[(i, j_idx)] += sh;
                            m_minus[(i, j_idx)] += sh;
                        }
                    }
                }
                let x_p = crate::linalg::lu_solve_vec(&m_plus, &rhs_proj)?;
                let x_m = if omega_mu.abs() < 1.0e-14 {
                    x_p.clone()
                } else {
                    crate::linalg::lu_solve_vec(&m_minus, &rhs_proj)?
                };
                if !is_ground {
                    let r_cut = 0.85 * self.grid.r_max;
                    let edge_tol = if self.core.orbitals.is_empty() { 1.0e-4 } else { 5.0e-3 };
                    for x_vec in [&x_p, &x_m] {
                        let norm_x = crate::linalg::dot(x_vec.as_ref(), x_vec.as_ref());
                        if norm_x > 1.0e-30 {
                            let edge_x: f64 = self
                                .grid
                                .r
                                .iter()
                                .enumerate()
                                .filter(|&(_, &r)| r >= r_cut)
                                .map(|(i, _)| x_vec[i] * x_vec[i])
                                .sum();
                            if edge_x / norm_x > edge_tol {
                                return None;
                            }
                        }
                    }
                }
                let dot_p = crate::linalg::dot(rhs_proj.as_ref(), x_p.as_ref());
                let dot_m = crate::linalg::dot(rhs_proj.as_ref(), x_m.as_ref());
                alpha_val += c_scalar * (dot_p + dot_m);
                if omega_mu > 0.0 {
                    alpha_vec += 0.5 * c_vec * (dot_p - dot_m);
                }
                if j >= 1.0 {
                    alpha_ten += 0.5 * c_ten * (dot_p + dot_m);
                }
            }
        }

        Some((alpha_val + alpha_core, alpha_vec, alpha_ten, alpha_core))
    }

    /// Continuum-complete ground-state dynamic scalar & vector polarizability
    /// `(alpha_scalar, alpha_vector, alpha_core)` in `a0^3`, solved via exact FE-DVR Sternheimer
    /// equations `(H_{Pj} - E_0 +- omega) psi^(1) = d_eff * psi_0` plus frequency-dependent
    /// relativistic RPA core polarizability and the exact real-frequency valence-core Pauli-blocking
    /// counterterm `delta_alpha_vc(omega)`.
    fn ground_dynamic_pol_full_with_rpa(
        &self,
        omega_au: f64,
        de_hfs_au: f64,
        alpha_core: f64,
        dv_rpa: &[f64],
        rpa_u: &[crate::core_df::RpaResponseChannel],
    ) -> (f64, f64, f64) {
        let n_s = self.data.n_base(0);
        if let Some((a0, av, _, a_core)) = self.low_n_dynamic_pol_full_with_rpa(
            n_s, 0, 0.5, omega_au, de_hfs_au, alpha_core, dv_rpa, rpa_u,
        ) {
            (a0, av, a_core)
        } else {
            let (a0, av, _, a_core, _, _) =
                self.sos_polarizability(n_s, 0, 0.5, omega_au, de_hfs_au);
            (a0, av, a_core)
        }
    }

    /// Continuum-complete ground-state dynamic scalar polarizability `(alpha_0(omega), alpha_core)`
    /// using pre-solved core RPA screening `(alpha_core, dv_rpa, rpa_u)`.
    fn ground_dynamic_pol_with_rpa(
        &self,
        omega_au: f64,
        de_hfs_au: f64,
        alpha_core: f64,
        dv_rpa: &[f64],
        rpa_u: &[crate::core_df::RpaResponseChannel],
    ) -> (f64, f64) {
        let (a0, _, a_core) =
            self.ground_dynamic_pol_full_with_rpa(omega_au, de_hfs_au, alpha_core, dv_rpa, rpa_u);
        (a0, a_core)
    }

    /// Continuum-complete ground-state dynamic polarizability at imaginary frequency `alpha_0(i * xi)`
    /// in `a0^3`, summing the complete FE-DVR bound + discretized-continuum eigenspectrum with
    /// pre-solved imaginary-frequency core RPA screening `(alpha_core, dv_rpa, rpa_u)`.
    fn ground_imag_pol_with_rpa(
        &self,
        xi_au: f64,
        alpha_core: f64,
        dv_rpa: &[f64],
        rpa_u: &[crate::core_df::RpaResponseChannel],
    ) -> (f64, f64) {
        let n_grid = self.grid.n();
        let n_core_s = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            0,
        );
        // Bare-nucleus hydrogen uses exact infinite-mass Hartree units; calibrated alkalis use R_mu units.
        let mass_scale =
            if self.core.orbitals.is_empty() { 1.0 } else { HA_TO_CM / self.data.hartree_mu_cm() };
        let xi_mu = xi_au * mass_scale;
        let xi2 = xi_mu * xi_mu;

        let (ev_s, v_s) = &self.low_spec[&(0, -1)];
        let e0 = ev_s[n_core_s];
        let psi0_slice = crate::linalg::mat_col_as_slice(v_s, n_core_s);

        let mut alpha_val = 0.0;
        for (jp, kap) in [(0.5f64, 1i32), (1.5f64, -2i32)] {
            let (ev_p, v_p) = &self.low_spec[&(1, kap)];
            let mut rhs_proj = apply_rpa_dipole_to_vec(
                1,
                jp,
                0,
                0.5,
                psi0_slice,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                dv_rpa,
                rpa_u,
            );
            for oc in self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap) {
                let mut dot = 0.0;
                for i in 0..n_grid {
                    dot += oc.psi[i] * rhs_proj[i];
                }
                for i in 0..n_grid {
                    rhs_proj[i] -= dot * oc.psi[i];
                }
            }
            let n_core_p = self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap).count();
            let proj = crate::linalg::matvec_tr(v_p, &rhs_proj);
            // Exact real part of (1/6) * [1/(de - i xi) + 1/(de + i xi)] = (1/3) * de / (de^2 + xi^2)
            for (m, &em) in ev_p.iter().enumerate().skip(n_core_p) {
                let de = em - e0;
                if de <= 1.0e-12 {
                    continue;
                }
                let dm = proj[m];
                alpha_val += (1.0 / 3.0) * de * (dm * dm) / (de * de + xi2);
            }
            // Subtract exact valence-core Pauli-blocking counterterm delta_alpha_vc(i * xi)
            // for core p -> valence s excitations blocked by the occupied valence s electron.
            if n_core_p > 0 {
                let zero_dv = vec![0.0; n_grid];
                let d_bare_vec = apply_rpa_dipole_to_vec(
                    1,
                    jp,
                    0,
                    0.5,
                    psi0_slice,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    &zero_dv,
                    &[],
                );
                let d_rpa_vec = apply_rpa_dipole_to_vec(
                    1,
                    jp,
                    0,
                    0.5,
                    psi0_slice,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    dv_rpa,
                    rpa_u,
                );
                for oc in self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap) {
                    let de = e0 - oc.energy_au;
                    let denom = de * de + xi2;
                    if denom <= 1.0e-12 {
                        continue;
                    }
                    let oc_v = crate::linalg::col_from_slice(&oc.psi);
                    let db = crate::linalg::dot(oc_v.as_ref(), d_bare_vec.as_ref());
                    let dr = crate::linalg::dot(oc_v.as_ref(), d_rpa_vec.as_ref());
                    alpha_val -= (1.0 / 3.0) * de * db * dr / denom;
                }
            }
        }
        (alpha_val + alpha_core, alpha_core)
    }

    /// Continuum-complete ground-state dynamic polarizability `alpha_0(i * xi)` at imaginary
    /// frequency `i * xi_au` in `a0^3`, including exact relativistic `j`-subshell RPA core response.
    pub fn ground_imag_pol_au(&self, xi_au: f64) -> (f64, f64) {
        if xi_au.abs() < 1.0e-12 {
            self.ground_imag_pol_with_rpa(
                0.0,
                self.core.alpha_d_rpa_0,
                &self.core.dv_rpa_0,
                &self.core.rpa_u_0,
            )
        } else {
            let ws = crate::core_df::RelRpaWorkspace::new(
                self.data.atomic_number(),
                &self.grid,
                &self.g_k,
                &self.core.v_dir,
                &self.core.orbitals,
            );
            let (alpha_core, _, dv_rpa, rpa_u) = ws.solve_imag_freq(xi_au, None);
            self.ground_imag_pol_with_rpa(xi_au, alpha_core, &dv_rpa, &rpa_u)
        }
    }

    /// Continuum-complete low-`n` dynamic scalar, vector, and tensor polarizability
    /// `(alpha_scalar, alpha_vector, alpha_tensor, alpha_core)` in `a0^3`, returning `None`
    /// when `(n, l, j)` or its first-order perturbed response is not cleanly contained inside
    /// the FE-DVR cavity.
    pub(crate) fn low_n_dynamic_pol_full_au(
        &self,
        n: usize,
        l: usize,
        j: f64,
        omega_au: f64,
        de_hfs_au: f64,
    ) -> Option<(f64, f64, f64, f64)> {
        // Check cavity and ionization-threshold eligibility BEFORE solving dynamic core RPA.
        self.low_n_sternheimer_state(n, l, j, omega_au, de_hfs_au)?;
        if omega_au.abs() < 1.0e-12 {
            self.low_n_dynamic_pol_full_with_rpa(
                n,
                l,
                j,
                omega_au,
                de_hfs_au,
                self.core.alpha_d_rpa_0,
                &self.core.dv_rpa_0,
                &self.core.rpa_u_0,
            )
        } else {
            let (alpha_core, _, dv_rpa, rpa_u) = solve_rel_rpa_core_full(
                self.data.atomic_number(),
                &self.grid,
                &self.g_k,
                &self.core.v_dir,
                &self.core.orbitals,
                omega_au,
            );
            self.low_n_dynamic_pol_full_with_rpa(
                n, l, j, omega_au, de_hfs_au, alpha_core, &dv_rpa, &rpa_u,
            )
        }
    }

    /// Continuum-complete ground-state dynamic scalar & vector polarizability
    /// `(alpha_scalar, alpha_vector, alpha_core)` in `a0^3`.
    pub fn ground_dynamic_pol_full_au(&self, omega_au: f64, de_hfs_au: f64) -> (f64, f64, f64) {
        let n_s = self.data.n_base(0);
        if let Some((a0, av, _, a_core)) =
            self.low_n_dynamic_pol_full_au(n_s, 0, 0.5, omega_au, de_hfs_au)
        {
            (a0, av, a_core)
        } else {
            let (a0, av, _, a_core, _, _) =
                self.sos_polarizability(n_s, 0, 0.5, omega_au, de_hfs_au);
            (a0, av, a_core)
        }
    }

    /// Continuum-complete ground-state dynamic polarizability `alpha_0(omega)` in `a0^3`
    /// solved via exact FE-DVR Sternheimer equations `(H_{Pj} - E_0 +- omega) psi^(1) = d_eff * psi_0`
    /// plus frequency-dependent relativistic RPA core polarizability.
    pub fn ground_dynamic_pol_au(&self, omega_au: f64, de_hfs_au: f64) -> (f64, f64) {
        let (a0, _, a_core) = self.ground_dynamic_pol_full_au(omega_au, de_hfs_au);
        (a0, a_core)
    }

    /// Valence-core Pauli-blocking counterterm `delta_alpha_vc(omega)` (`a0^3`) subtracting the
    /// core `c -> v` dipole excitations blocked by the single occupied `ns_{1/2}` valence electron.
    ///
    /// Returns `(delta_vc_bare, delta_vc_rpa)`:
    /// - `delta_vc_bare`: independent-particle counterterm `-(1/3) sum_c (e_v - e_c) |<c||d||v>|^2 / ((e_v - e_c)^2 - w^2)`.
    /// - `delta_vc_rpa`: linear-response TDHF-RPA projection `-(1/3) sum_c (e_v - e_c) <c||d||v><c||d_RPA||v> / ((e_v - e_c)^2 - w^2)`
    ///   using the converged ionic-core RPA field. Identically zero for `Li` (`1s^2` core, no `p` core shells).
    pub fn delta_alpha_vc_au(&self, omega_au: f64) -> (f64, f64) {
        if self.core.orbitals.is_empty() {
            return (0.0, 0.0);
        }
        let n_grid = self.grid.n();
        let n_core_s = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            0,
        );
        let (ev_s, v_s) = &self.low_spec[&(0, -1)];
        let e_v = ev_s[n_core_s];
        let psi_v = crate::linalg::mat_col_as_slice(v_s, n_core_s);
        let zero_dv = vec![0.0; n_grid];

        let (_, _, dv_rpa, rpa_u) = if omega_au.abs() < 1.0e-12 {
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

        let mut dvc_bare = 0.0;
        let mut dvc_rpa = 0.0;
        for (jp, kap) in [(0.5f64, 1i32), (1.5f64, -2i32)] {
            let d_bare_vec = apply_rpa_dipole_to_vec(
                1,
                jp,
                0,
                0.5,
                psi_v,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                &zero_dv,
                &[],
            );
            let d_rpa_vec = apply_rpa_dipole_to_vec(
                1,
                jp,
                0,
                0.5,
                psi_v,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                &dv_rpa,
                &rpa_u,
            );
            for oc in self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap) {
                let de = e_v - oc.energy_au;
                let denom = de * de - omega_au * omega_au;
                if denom.abs() < 1.0e-12 {
                    continue;
                }
                let oc_v = crate::linalg::col_from_slice(&oc.psi);
                let db = crate::linalg::dot(oc_v.as_ref(), d_bare_vec.as_ref());
                let dr = crate::linalg::dot(oc_v.as_ref(), d_rpa_vec.as_ref());
                // 2 / (3 * (2*j_v + 1)) = 1/3 for j_v = 1/2
                dvc_bare -= (1.0 / 3.0) * de * db * db / denom;
                dvc_rpa -= (1.0 / 3.0) * de * db * dr / denom;
            }
        }
        (dvc_bare, dvc_rpa)
    }

    /// Ground-state hyperfine shift `Delta E_F` in atomic units for `F` if specified.
    pub fn ground_hfs_shift_au(&self, f_opt: Option<f64>) -> f64 {
        let Some(fv) = f_opt else { return 0.0 };
        let state =
            StateSpec { n: self.data.n_base(0), l: 0, s: 0.5, j: 0.5, f: f_opt, nu_target: None };
        if let Some(nucleus) = self.data.nuclear_record() {
            if let Some(stored) = stored_hyperfine(&self.data, &state, nucleus) {
                return magnetic_dipole_shift(stored.a_mhz, fv, nucleus.spin.value, state.j)
                    / HA_TO_MHZ;
            }
        }
        let Some(ref hfs) = self.data.ground_hfs_ghz else { return 0.0 };
        let i_nuc = self.data.nuclear_spin_i.value;
        if i_nuc <= 0.0 {
            return 0.0;
        }
        let a_ghz = hfs.value / (i_nuc + 0.5);
        magnetic_dipole_shift(a_ghz, fv, i_nuc, 0.5) / HA_TO_GHZ
    }

    /// Find the primary ground-state tune-out wavelength in nm between the `D1` and `D2` lines.
    pub fn find_tune_out_nm(&self, f_opt: Option<f64>) -> Result<TuneOutResult> {
        let n_s = self.data.n_base(0);
        let n_p = self.data.n_base(1);
        let de_hfs = self.ground_hfs_shift_au(f_opt);
        let ground = self.level(n_s, 0, 0.5);
        let p1 = self.level(n_p, 1, 0.5);
        let p3 = self.level(n_p, 1, 1.5);
        let e_s = ground.energy_au + de_hfs;
        let (e_p1, e_p3) = (p1.energy_au, p3.energy_au);
        let w1 = (e_p1 - e_s).abs();
        let w2 = (e_p3 - e_s).abs();
        let (w_lo, w_hi) = if w1 < w2 { (w1, w2) } else { (w2, w1) };

        let span = (w_hi - w_lo).max(1.0e-15);
        let span2 = span * span;
        let mut a = w_lo + 0.03 * span;
        let mut b = w_hi - 0.03 * span;
        // Build reusable frequency-independent core RPA workspace ONCE for the entire tune-out scan
        // and warm-start each frequency point from the previous solution (exact to < 1e-12).
        let rpa_ws = crate::core_df::RelRpaWorkspace::new(
            self.data.atomic_number(),
            &self.grid,
            &self.g_k,
            &self.core.v_dir,
            &self.core.orbitals,
        );
        let mut last_u: Vec<crate::core_df::RpaResponseChannel> = self.core.rpa_u_0.clone();

        // Multiply by (w - w_lo)*(w_hi - w)/span^2 > 0 to cancel the D1 and D2 poles:
        // the normalized pole-cleared function g(w) is smooth and nearly linear across the
        // bracket, so Illinois regula falsi converges in ~6 evaluations instead of 45.
        let mut eval_g = |w: f64| -> (f64, f64, f64) {
            let (a_core, _, dv_rpa, rpa_u) = rpa_ws.solve_omega(w, Some(&last_u));
            let (alpha, _) = self.ground_dynamic_pol_with_rpa(w, de_hfs, a_core, &dv_rpa, &rpa_u);
            last_u = rpa_u;
            let g = alpha * ((w - w_lo) * (w_hi - w) / span2);
            (alpha, g, a_core)
        };
        let (_, mut ga, _) = eval_g(a);
        let (_, mut gb, _) = eval_g(b);
        if ga * gb > 0.0 {
            bail!(
                "failed to bracket tune-out wavelength for {} between D1 and D2",
                self.data.species
            );
        }
        let mut last_core = 0.0;
        let mut side = 0i32;
        let tol_w = (1.0e-9 * span).min(1.0e-12);
        for _ in 0..35 {
            if (b - a).abs() <= tol_w {
                break;
            }
            let denom = gb - ga;
            let m = if denom.abs() > 1.0e-30 {
                let s = a - ga * (b - a) / denom;
                let margin = 0.05 * (b - a);
                if s > a + margin && s < b - margin {
                    s
                } else {
                    0.5 * (a + b)
                }
            } else {
                0.5 * (a + b)
            };
            let (alpha_m, gm, ac) = eval_g(m);
            last_core = ac;
            if alpha_m.abs() < 1.0e-8 || (b - a).abs() <= tol_w {
                a = m;
                b = m;
                break;
            }
            if ga * gm <= 0.0 {
                b = m;
                gb = gm;
                if side == -1 {
                    ga *= 0.5;
                }
                side = -1;
            } else {
                a = m;
                ga = gm;
                if side == 1 {
                    gb *= 0.5;
                }
                side = 1;
            }
        }
        let w_to = 0.5 * (a + b);
        let a_core =
            if last_core != 0.0 { last_core } else { self.ground_dynamic_pol_au(w_to, de_hfs).1 };
        let f_tag = f_opt.map(|fv| format!("_F{}", fv)).unwrap_or_default();
        let mut ground_methods = ground.methods;
        if de_hfs != 0.0 {
            Method::extend(&mut ground_methods, [Method::StoredCatalog, Method::AngularAlgebra]);
        }
        let d1_methods = Method::combine(&ground_methods, &p1.methods);
        let d2_methods = Method::combine(&ground_methods, &p3.methods);
        let mut methods = Method::combine(&d1_methods, &d2_methods);
        Method::extend(&mut methods, [Method::SternheimerRpa]);
        Ok(TuneOutResult {
            methods,
            field_methods: [
                ("d1_wavelength_nm".into(), d1_methods),
                ("d2_wavelength_nm".into(), d2_methods),
                ("alpha_core_at_tuneout_au".into(), vec![Method::ZoraRpa]),
            ]
            .into(),
            species: self.data.species.clone(),
            state: format!("{}S1/2{f_tag}", n_s),
            wavelength_nm: omega_au_to_wavelength_nm(w_to),
            d1_wavelength_nm: omega_au_to_wavelength_nm(w1),
            d2_wavelength_nm: omega_au_to_wavelength_nm(w2),
            alpha_core_at_tuneout_au: a_core,
        })
    }

    /// Excited / Rydberg / fallback sum-over-states polarizability with Patenotte sum-rule
    /// subtraction at optical frequencies. Shared by `polarizability()` and ground-state APIs
    /// when cavity/pole checks fall back from FE-DVR Sternheimer.
    fn sos_polarizability(
        &self,
        n: usize,
        l: usize,
        j: f64,
        omega_au: f64,
        de_hfs_au: f64,
    ) -> (f64, f64, f64, f64, Vec<Method>, &'static str) {
        let level = self.level(n, l, j);
        let e0 = level.energy_au + de_hfs_au;
        let mut methods = level.methods;
        if de_hfs_au != 0.0 {
            Method::extend(&mut methods, [Method::StoredCatalog, Method::AngularAlgebra]);
        }
        let mut dipole_methods = Vec::new();
        let a_core = self.core.alpha_d_rpa_0;
        let mut s_val = 0.0;
        let mut v_val = 0.0;
        let mut t_val = 0.0;

        let high_freq = omega_au > 0.01; // Optical laser (e.g. 1064 nm -> omega = 0.0428 au)

        for (lp, jp, levels) in polarizability_channels(&self.data, 1..=n + 14, l, j) {
            let vector_weight = vector_polarizability_weight(j, jp);
            let tensor_weight = (j >= 1.0).then(|| tensor_polarizability_weight(j, jp));
            for np in levels {
                let other = self.level(np, lp, jp);
                let ep = other.energy_au;
                let de = ep - e0;
                if de.abs() < 1.0e-11 {
                    continue;
                }
                let (d, dipole_method) = self.reduced_e1_with_method(n, l, j, np, lp, jp);
                let d2 = d * d;
                if d2 < 1.0e-14 {
                    continue;
                }
                let denom = de * de - omega_au * omega_au;
                if denom.abs() < 1.0e-12 {
                    continue;
                }
                Method::extend(&mut methods, other.methods);
                Method::extend(&mut dipole_methods, [dipole_method]);
                let (scalar, vector) =
                    dipole_response(j, vector_weight, de, d2, omega_au, high_freq);
                s_val += scalar;
                v_val += vector;
                if let Some(weight) = tensor_weight {
                    t_val += weight * (de * d2) / denom;
                }
            }
        }

        let alpha_scalar =
            if high_freq { -1.0 / (omega_au * omega_au) + s_val + a_core } else { s_val + a_core };

        Method::extend(&mut methods, dipole_methods);
        Method::extend(
            &mut methods,
            [if high_freq { Method::SumRuleSubtracted } else { Method::SumOverStates }],
        );
        let method =
            if high_freq { "sum_rule_subtracted_rydberg" } else { "sum_over_states_rydberg" };
        (alpha_scalar, v_val, t_val, a_core, methods, method)
    }

    /// Compute dynamic scalar, vector, and tensor polarizabilities at `wavelength_nm`
    /// (`wavelength_nm == 0.0` gives static DC polarizability).
    ///
    /// Uses continuum-complete FE-DVR Sternheimer + relativistic RPA (including exact valence-core
    /// Pauli blocking) for the lowest valence shells `n == n_base(l)` (`l <= 2`) below the box
    /// ionization threshold, and exact Patenotte high-frequency sum-rule subtraction
    /// (`-1 / omega^2` free-electron ponderomotive limit plus exact `omega^-3` vector sum-rule
    /// subtraction) for higher-`n` and Rydberg states.
    pub fn polarizability(
        &self,
        n: usize,
        l: usize,
        j: f64,
        f_opt: Option<f64>,
        wavelength_nm: f64,
    ) -> PolarizabilityResult {
        let omega_au =
            if wavelength_nm > 0.0 { wavelength_nm_to_omega_au(wavelength_nm) } else { 0.0 };
        let j2 = (2.0 * j).round() as i32;
        let lbl = format!("{}{}{}/2", n, l_letter(l), j2);
        let de_hfs =
            if l == 0 && n == self.data.n_base(0) { self.ground_hfs_shift_au(f_opt) } else { 0.0 };

        if l <= 2 && n == self.data.n_base(l) {
            if let Some((a0, av, a2, a_core)) =
                self.low_n_dynamic_pol_full_au(n, l, j, omega_au, de_hfs)
            {
                let mut methods = if l == 0 {
                    if de_hfs != 0.0 {
                        vec![Method::StoredCatalog, Method::AngularAlgebra]
                    } else {
                        Vec::new()
                    }
                } else {
                    let mut m = self.sternheimer_channel_methods(l, j);
                    for lp in [l.checked_sub(1), l.checked_add(1)].into_iter().flatten() {
                        for jp in [lp as f64 - 0.5, lp as f64 + 0.5] {
                            if jp > 0.0 && (jp - j).abs() <= 1.0 + 1.0e-9 {
                                Method::extend(&mut m, self.sternheimer_channel_methods(lp, jp));
                            }
                        }
                    }
                    m
                };
                Method::extend(&mut methods, [Method::SternheimerRpa]);
                let method = if l == 0 {
                    if self.core.orbitals.is_empty() && !self.uses_nonrel_coulomb() {
                        "sternheimer_rpa_continuum_zora"
                    } else {
                        "sternheimer_rpa_continuum"
                    }
                } else if self.uses_nonrel_coulomb() {
                    "sternheimer_rpa_continuum_hydrogenic_excited"
                } else {
                    "sternheimer_rpa_continuum_excited"
                };
                return PolarizabilityResult {
                    species: self.data.species.clone(),
                    state: lbl,
                    wavelength_nm,
                    omega_au,
                    alpha_scalar_au: a0,
                    alpha_vector_au: av,
                    alpha_tensor_au: a2,
                    alpha_core_au: a_core,
                    methods,
                    method: method.to_string(),
                };
            }
        }

        let (alpha_scalar, v_val, t_val, a_core, methods, method) =
            self.sos_polarizability(n, l, j, omega_au, de_hfs);
        PolarizabilityResult {
            species: self.data.species.clone(),
            state: lbl,
            wavelength_nm,
            omega_au,
            alpha_scalar_au: alpha_scalar,
            alpha_vector_au: v_val,
            alpha_tensor_au: t_val,
            alpha_core_au: a_core,
            methods,
            method: method.to_string(),
        }
    }

    /// Compute finite-waist ponderomotive dynamic polarizability and trap depth for a Rydberg state
    /// in a Gaussian (`TEM00`) or hollow bottle (`LG01`) optical tweezer of waist `waist_um`.
    ///
    /// Combines the point-like ionic core AC Stark response at the atom's position with exact 2D
    /// spatial averaging of the Rydberg electron probability density `|psi_{n l j mj}(r)|^2`
    /// over the 3D paraxial beam intensity profile `I(rho, z)`.
    #[allow(clippy::too_many_arguments)]
    pub fn ponderomotive_polarizability(
        &self,
        n: usize,
        l: usize,
        j: f64,
        mj: f64,
        wavelength_nm: f64,
        waist_um: f64,
        beam: TweezerBeam,
        power_mw: Option<f64>,
    ) -> TweezerPolarizabilityResult {
        let base_pol = self.polarizability(n, l, j, None, wavelength_nm);
        let lv = self.level(n, l, j);
        let ad = self.data.alpha_d_core_au.value;
        let lam_um = wavelength_nm * 1.0e-3;
        let z_r_um = std::f64::consts::PI * waist_um * waist_um / lam_um.max(1.0e-9);

        let (eta_center, eta_ring) = ponderomotive_beam_overlaps_znet(
            lv.nu,
            l,
            j,
            mj,
            ad,
            waist_um,
            z_r_um,
            beam,
            self.data.z_net_f(),
        );

        let alpha_val = base_pol.alpha_scalar_au - base_pol.alpha_core_au;
        let f_core_center = match beam {
            TweezerBeam::Gaussian => 1.0,
            TweezerBeam::Bottle => 0.0,
        };
        let f_core_ring = match beam {
            TweezerBeam::Gaussian => (-1.0_f64).exp(), // rho = w0 / sqrt(2) -> exp(-2 rho^2 / w0^2) = e^-1
            TweezerBeam::Bottle => 1.0, // normalized peak intensity at ring rho = w0 / sqrt(2)
        };

        let alpha_eff_center = base_pol.alpha_core_au * f_core_center + alpha_val * eta_center;
        let alpha_eff_ring = base_pol.alpha_core_au * f_core_ring + alpha_val * eta_ring;

        // Energy shift U = -const * alpha_eff * I0, so center is trapped (U_center < U_ring) iff alpha_eff_center > alpha_eff_ring!
        let trap_character = if alpha_eff_center > alpha_eff_ring {
            "attractive".to_string()
        } else {
            "repulsive".to_string()
        };

        let (shift_center_mhz, trap_depth_mhz) = if let Some(p_mw) = power_mw {
            let p_w = p_mw * 1.0e-3;
            let w_m = waist_um * 1.0e-6;
            // Peak intensity I0 = 2 P / (pi w0^2) for Gaussian; for normalized LG01 total power P = pi w0^2 I_peak * e / 2 -> I_peak = 2 P / (e * pi w0^2)
            let i0_si = match beam {
                TweezerBeam::Gaussian => 2.0 * p_w / (std::f64::consts::PI * w_m * w_m),
                TweezerBeam::Bottle => {
                    2.0 * p_w / (std::f64::consts::E * std::f64::consts::PI * w_m * w_m)
                }
            };
            let au_to_mhz = (POL_AU_TO_SI * i0_si) / (2.0 * C_SI * EPS0_SI * H_SI) * 1.0e-6;
            let u_center = -alpha_eff_center * au_to_mhz;
            let u_ring = -alpha_eff_ring * au_to_mhz;
            (Some(u_center), Some(u_ring - u_center))
        } else {
            (None, None)
        };

        TweezerPolarizabilityResult {
            methods: vec![Method::Ponderomotive],
            species: self.data.species.clone(),
            state: base_pol.state,
            mj,
            wavelength_nm,
            waist_um,
            rayleigh_range_um: z_r_um,
            beam,
            point_dipole_alpha_au: base_pol.alpha_scalar_au,
            alpha_core_au: base_pol.alpha_core_au,
            eta_pond_center: eta_center,
            eta_pond_ring: eta_ring,
            alpha_eff_center_au: alpha_eff_center,
            alpha_eff_ring_au: alpha_eff_ring,
            trap_character,
            power_mw,
            shift_center_mhz,
            trap_depth_mhz,
        }
    }
}

/// Normalized optical intensity profile `I(rho, z) / I_peak` for Gaussian (`TEM00`) or bottle (`LG01`) beams.
pub(super) fn beam_intensity_ratio(
    rho_um: f64,
    z_um: f64,
    w0_um: f64,
    z_r_um: f64,
    beam: TweezerBeam,
) -> f64 {
    let wz_sq = w0_um * w0_um * (1.0 + (z_um / z_r_um).powi(2));
    let w_ratio_sq = (w0_um * w0_um) / wz_sq;
    let u = 2.0 * rho_um * rho_um / wz_sq;
    match beam {
        TweezerBeam::Gaussian => w_ratio_sq * (-u).exp(),
        TweezerBeam::Bottle => std::f64::consts::E * w_ratio_sq * u * (-u).exp(),
    }
}

/// Compute exact 2D/3D spatial overlap `eta = <psi | I(r) / I_peak | psi>` at trap center (`rho0 = 0`)
/// and at the reference ring (`rho0 = w0 / sqrt(2)`) for neutral (`z_net = 1`) states.
#[allow(clippy::too_many_arguments)]
pub fn ponderomotive_beam_overlaps(
    nu: f64,
    l: usize,
    j: f64,
    mj: f64,
    alpha_d: f64,
    waist_um: f64,
    z_r_um: f64,
    beam: TweezerBeam,
) -> (f64, f64) {
    ponderomotive_beam_overlaps_znet(nu, l, j, mj, alpha_d, waist_um, z_r_um, beam, 1.0)
}

/// Compute exact 2D/3D spatial overlap `eta = <psi | I(r) / I_peak | psi>` for arbitrary `z_net`.
#[allow(clippy::too_many_arguments)]
pub fn ponderomotive_beam_overlaps_znet(
    nu: f64,
    l: usize,
    j: f64,
    mj: f64,
    alpha_d: f64,
    waist_um: f64,
    z_r_um: f64,
    beam: TweezerBeam,
    z_net: f64,
) -> (f64, f64) {
    let (xs, ys) = integrate_rydberg_wf_sqrt_znet(nu, l, alpha_d, 0.4, 0.02 / z_net.sqrt(), z_net);
    let hx = xs[1] - xs[0];
    let (gl_mu, gl_w) = gauss_legendre_nodes_weights(24);
    let theta_dens: Vec<f64> =
        gl_mu.iter().map(|&mu| spin_orbit_polar_density(l, j, mj, mu)).collect();

    let rho0_ring = waist_um / std::f64::consts::SQRT_2;
    let n_phi = 16usize;
    let cos_phis: Vec<f64> = (0..n_phi)
        .map(|k| (2.0 * std::f64::consts::PI * (k as f64) / (n_phi as f64)).cos())
        .collect();

    let mut eta_center = 0.0;
    let mut eta_ring = 0.0;
    let mut norm_check = 0.0;

    for (i, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
        let p_rad = 2.0 * x * x * y * y;
        if p_rad < 1.0e-18 {
            continue;
        }
        let wt_r = if i == 0 || i + 1 == xs.len() { 0.5 } else { 1.0 } * hx;
        let r_um = x * x * A0_UM;
        norm_check += wt_r * p_rad;

        let mut ang_c = 0.0;
        let mut ang_r = 0.0;
        for ((&mu, &w_mu), &dens) in gl_mu.iter().zip(gl_w.iter()).zip(theta_dens.iter()) {
            let sin_th = (1.0 - mu * mu).max(0.0).sqrt();
            let rho_e = r_um * sin_th;
            let z_e = r_um * mu;
            let w_ang = w_mu * dens;
            ang_c += w_ang * beam_intensity_ratio(rho_e, z_e, waist_um, z_r_um, beam);

            let mut phi_avg = 0.0;
            for &cphi in &cos_phis {
                let rho_tot =
                    (rho0_ring * rho0_ring + rho_e * rho_e + 2.0 * rho0_ring * rho_e * cphi)
                        .max(0.0)
                        .sqrt();
                phi_avg += beam_intensity_ratio(rho_tot, z_e, waist_um, z_r_um, beam);
            }
            ang_r += w_ang * (phi_avg / (n_phi as f64));
        }
        eta_center += wt_r * p_rad * ang_c;
        eta_ring += wt_r * p_rad * ang_r;
    }

    if norm_check > 0.0 {
        (eta_center / norm_check, eta_ring / norm_check)
    } else {
        (0.0, 0.0)
    }
}

/// Continuum-complete ground-state van der Waals dispersion coefficient `C6(A, B)` in atomic units
/// (`E_h * a0^6`) via exact Casimir-Polder quadrature over imaginary frequencies:
///
/// `C6(A, B) = (3 / pi) * int_0^inf alpha_A(i xi) * alpha_B(i xi) d xi`,
///
/// evaluating `alpha(i xi)` on the complete FE-DVR bound + discretized-continuum eigenspectrum
/// coupled to warm-started relativistic `j`-subshell RPA core screening at 64 Gauss-Legendre nodes.
pub fn compute_ground_c6_au(atom_a: &AlkaliAtom, atom_b: &AlkaliAtom) -> f64 {
    let same_atom = std::ptr::eq(atom_a, atom_b)
        || (atom_a.data.species == atom_b.data.species
            && atom_a.calibrate_brueckner == atom_b.calibrate_brueckner);

    // Rational map xi = xi0 * (1 + t) / (1 - t) on t in [-1, 1], dxi/dt = 2 * xi0 / (1 - t)^2.
    let (nodes, weights) = gauss_legendre_nodes_weights(64);
    let xi0 = 0.25_f64;

    let ws_a = crate::core_df::RelRpaWorkspace::new(
        atom_a.data.atomic_number(),
        &atom_a.grid,
        &atom_a.g_k,
        &atom_a.core.v_dir,
        &atom_a.core.orbitals,
    );
    let ws_b = if same_atom {
        None
    } else {
        Some(crate::core_df::RelRpaWorkspace::new(
            atom_b.data.atomic_number(),
            &atom_b.grid,
            &atom_b.g_k,
            &atom_b.core.v_dir,
            &atom_b.core.orbitals,
        ))
    };

    let mut warm_a: Option<Vec<crate::core_df::RpaResponseChannel>> = None;
    let mut warm_b: Option<Vec<crate::core_df::RpaResponseChannel>> = None;
    let mut integral = 0.0;

    for (&t, &wt) in nodes.iter().zip(weights.iter()) {
        let one_m_t = 1.0 - t;
        if one_m_t <= 1.0e-14 {
            continue;
        }
        let xi = xi0 * (1.0 + t) / one_m_t;
        let jac = 2.0 * xi0 / (one_m_t * one_m_t);

        let (ac_a, _, dv_a, ru_a) = ws_a.solve_imag_freq(xi, warm_a.as_deref());
        let (alpha_a, _) = atom_a.ground_imag_pol_with_rpa(xi, ac_a, &dv_a, &ru_a);
        warm_a = Some(ru_a);

        let alpha_b = if same_atom {
            alpha_a
        } else {
            let wb = ws_b.as_ref().unwrap();
            let (ac_b, _, dv_b, ru_b) = wb.solve_imag_freq(xi, warm_b.as_deref());
            let (ab, _) = atom_b.ground_imag_pol_with_rpa(xi, ac_b, &dv_b, &ru_b);
            warm_b = Some(ru_b);
            ab
        };

        integral += wt * jac * alpha_a * alpha_b;
    }

    (3.0 / std::f64::consts::PI) * integral
}
