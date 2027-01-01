//! Dynamic/static/imaginary polarizability, tune-out wavelengths, ponderomotive traps, and ground `C_6`.

use super::*;

/// Compute outer FE-DVR extension element endpoints above `r_max` whenever the initial state's
/// asymptotic dipole-weighted tail `r * P(r)` at `r_max` exceeds `1.5e-8` (i.e. `log(r * P) > -18`),
/// extending the grid until `r * P(r_ext) <= 5e-15` (`log <= -33`) so the exterior dipole source
/// beyond the Bloch matching radius is below machine precision.
pub(super) fn outer_extension_edges(e0: f64, z_net: f64, r_max: f64) -> Vec<f64> {
    let kappa0 = (-2.0 * e0).max(1.0e-12).sqrt();
    let nu0 = z_net / kappa0;
    let x = 2.0 * nu0;
    // Stirling approximation for ln(Gamma(2*nu + 1)) (accurate to < 1e-4 for nu >= 1).
    let ln_gam = x * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI * x).ln() + 1.0 / (12.0 * x);
    let log_pref = nu0 * (2.0 / nu0).ln() - nu0.ln() - 0.5 * ln_gam;
    let log_tail = |r: f64| -> f64 { log_pref + (nu0 + 1.0) * (z_net * r).ln() - kappa0 * r };
    if log_tail(r_max) <= -18.0 {
        return Vec::new();
    }
    let mut r_ext = r_max;
    while r_ext < r_max + 220.0 / z_net && log_tail(r_ext) > -33.0 {
        r_ext += 5.0 / z_net;
    }
    // Choose outer element count so each degree-p element spans <= ~2.2 radians even for E -> 0-.
    let k_max = (2.0 * z_net / r_max).sqrt();
    let n_el = (((r_ext - r_max) * k_max / 2.2).ceil() as usize).clamp(4, 10);
    let dr = (r_ext - r_max) / (n_el as f64);
    (1..=n_el).map(|i| r_max + dr * (i as f64)).collect()
}

/// Refine a localized bound eigenpair `(e_init, psi_init)` onto an open-boundary Bloch-Whittaker
/// FE-DVR Hamiltonian `h_free` on `[0, r_ext]` (`n_ext = n_in + 1`) via symmetric Bloch-operator
/// shifted inverse iteration (`H_eff(E) c = E c`, converging to `< 1e-15 Ha` in <= 4 outer updates).
///
/// Using the exact same Bloch boundary operator for initial states as `apply_bloch` uses for
/// intermediate Sternheimer channels guarantees by R-matrix domain invariance that forward
/// (`A -> B`) and reverse (`B -> A`) transition poles coincide to machine precision regardless
/// of `r_ext`.
#[allow(clippy::too_many_arguments)]
pub(super) fn refine_bloch_bound_state(
    h_free: &Mat<f64>,
    w_b: f64,
    m_b: f64,
    kap_r: f64,
    l: usize,
    r_ext: f64,
    ad_out: f64,
    aq_out: f64,
    z_net_f: f64,
    e_init: f64,
    psi_init: &[f64],
) -> Option<(f64, Vec<f64>)> {
    let n_ext = h_free.nrows();
    let n_in = n_ext - 1;
    let n_seed = psi_init.len().min(n_ext);
    let z2 = z_net_f * z_net_f;
    let mut e_cur = e_init;
    let mut v = Col::<f64>::zeros(n_ext);
    for i in 0..n_seed {
        v[i] = psi_init[i];
    }
    for _outer in 0..4 {
        let (u_b, up_b) = fugu_core::numerov::outer_boundary_uv_numerov_znet(
            e_cur, l, r_ext, ad_out, aq_out, z_net_f,
        );
        if !u_b.is_finite() || !up_b.is_finite() || u_b.abs() < 1.0e-12 {
            return None;
        }
        let bloch_diag = -(0.5 * m_b / w_b) * (up_b / u_b + kap_r);
        let sigma = e_cur - 1.0e-4 * z2;
        let mut a = h_free.clone();
        a[(n_in, n_in)] += bloch_diag;
        for i in 0..n_ext {
            a[(i, i)] -= sigma;
        }
        let lu = crate::linalg::LuFactor::new(&a);
        for _ in 0..6 {
            v = lu.solve_vec(&v)?;
            let nrm = crate::linalg::dot(v.as_ref(), v.as_ref()).sqrt();
            if !nrm.is_finite() || nrm == 0.0 {
                return None;
            }
            let inv = 1.0 / nrm;
            for i in 0..n_ext {
                v[i] *= inv;
            }
        }
        let hv = crate::linalg::matvec(h_free, &v);
        let e_next = crate::linalg::dot(v.as_ref(), hv.as_ref()) + bloch_diag * v[n_in] * v[n_in];
        if !e_next.is_finite() {
            return None;
        }
        let de = (e_next - e_cur).abs();
        e_cur = e_next;
        if de < 1.0e-15 {
            break;
        }
    }
    let mut overlap = 0.0;
    for i in 0..n_seed {
        overlap += v[i] * psi_init[i];
    }
    if overlap < 0.0 {
        for i in 0..n_ext {
            v[i] = -v[i];
        }
    }
    let vec_out = (0..n_ext).map(|i| v[i]).collect();
    Some((e_cur, vec_out))
}

/// Locate the open-boundary Bloch-operator eigenvalue `E_model` of `h_base_ch` near
/// `e_near_mu` inside `[lo_mu, hi_mu]` independently of dipole strength.
/// Return the energy and the line strength in the same reduced-mass coordinates as the solver.
/// For a unit interior eigenvector v the resolvent residue is |vᵀ rhs|² / (1 + alpha_ext).
/// The denominator restores the exterior norm through the derivative of the Bloch operator.
///
/// The symmetric matrix `H_eff(E) = h_base_ch - (m_b / (2 w_b)) * (u'(E)/u(E) + kap_r) |N><N|`
/// satisfies `d(lambda_k)/dE = -alpha(E) <= 0` (`alpha = (m_b/w_b) * (v_N/u)^2 * ext_l2`), so
/// `phi(E) = lambda_nearest(E) - E` is continuously strictly decreasing with slope `-(1 + alpha) <= -1`
/// across every true open-boundary eigenvalue (even across outer-boundary zeros `u(E) = 0`, by
/// Cauchy interlacing of the rank-1 boundary update).
///
/// Runs exact Bloch-Newton first and, if that fails to converge, falls back to bracketed
/// bisection on the continuous `phi(a) >= 0 >= phi(b)` crossing inside `[lo_mu, hi_mu]`.
/// Returns `None` if no verified open-boundary eigenvalue exists within `[lo_mu, hi_mu]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn find_bloch_model_pole_near(
    h_base_ch: &Mat<f64>,
    n_in: usize,
    w_b: f64,
    m_b: f64,
    kap_r: f64,
    lp: usize,
    r_ext: f64,
    ad_out: f64,
    aq_out: f64,
    z_net_f: f64,
    e_near_mu: f64,
    lo_mu: f64,
    hi_mu: f64,
    gap_mu: f64,
    rhs: &Col<f64>,
) -> Option<(f64, f64)> {
    if !(lo_mu.is_finite() && hi_mu.is_finite() && lo_mu < hi_mu && gap_mu > 0.0) {
        return None;
    }

    let eval_phi = |e_val: f64| -> Option<(f64, f64, f64)> {
        let (u_e, up_e, ext_e) = fugu_core::numerov::outer_boundary_uv_norm_numerov_znet(
            e_val, lp, r_ext, ad_out, aq_out, z_net_f,
        );
        if !u_e.is_finite() || !up_e.is_finite() || u_e.abs() < 1.0e-8 {
            return None;
        }
        let mut h_eff = h_base_ch.clone();
        h_eff[(n_in, n_in)] -= (0.5 * m_b / w_b) * (up_e / u_e + kap_r);
        let (ev_e, ec_e) = crate::linalg::symmetric_eigen(&h_eff);
        let (idx_k, &lam_k) = ev_e
            .iter()
            .enumerate()
            .filter(|(_, &ev)| ev < 0.0)
            .min_by(|(_, a), (_, b)| (**a - e_val).abs().total_cmp(&(**b - e_val).abs()))?;
        let v_n = ec_e[(n_in, idx_k)];
        let alpha_ext = (m_b / w_b) * (v_n / u_e).powi(2) * ext_e.max(0.0);
        let dipole = crate::linalg::dot(ec_e.col(idx_k), rhs.as_ref());
        let strength = dipole.powi(2) / (1.0 + alpha_ext);
        (alpha_ext.is_finite() && strength.is_finite()).then_some((
            lam_k - e_val,
            alpha_ext,
            strength,
        ))
    };

    // 1. Fast quadratic symmetric Bloch-Newton from `e_near_mu`.
    let mut e_cur = e_near_mu.clamp(lo_mu, hi_mu);
    for _ in 0..8 {
        let Some((phi, alpha_ext, strength)) = eval_phi(e_cur) else {
            let nudged = (e_cur + 1.0e-5 * gap_mu).clamp(lo_mu, hi_mu);
            if (nudged - e_cur).abs() < 1.0e-13 {
                break;
            }
            e_cur = nudged;
            continue;
        };
        let delta_e = phi / (1.0 + alpha_ext);
        if !delta_e.is_finite() {
            break;
        }
        if phi.abs() < 1.0e-11 || (delta_e.abs() < 1.0e-12 && phi.abs() < 1.0e-8) {
            let root = e_cur + delta_e;
            if root >= lo_mu && root <= hi_mu {
                return Some((root, strength));
            }
            break;
        }
        let e_next = (e_cur + delta_e).clamp(lo_mu, hi_mu);
        if (e_next - e_cur).abs() < 1.0e-13 {
            break;
        }
        e_cur = e_next;
    }

    // 2. Guaranteed bracketed bisection fallback on `phi(a) >= 0 >= phi(b)`.
    // Between consecutive eigenvalues `phi(E)` jumps from `< 0` to `> 0`, never from `> 0` to `< 0`,
    // so every downward crossing `phi(a) >= 0 && phi(b) <= 0` brackets a true open-boundary root.
    const N_SCAN: usize = 8;
    let mut samples: Vec<(f64, f64)> = Vec::with_capacity(N_SCAN + 1);
    for k in 0..=N_SCAN {
        let frac = (k as f64) / (N_SCAN as f64);
        let e_s = lo_mu + frac * (hi_mu - lo_mu);
        if let Some((phi_s, _, strength)) = eval_phi(e_s) {
            if phi_s.abs() < 1.0e-11 {
                return Some((e_s, strength));
            }
            samples.push((e_s, phi_s));
        }
    }
    let mut best_bracket: Option<(f64, f64, f64)> = None;
    for w in samples.windows(2) {
        let (e_a, phi_a) = w[0];
        let (e_b, phi_b) = w[1];
        if phi_a >= 0.0 && phi_b <= 0.0 {
            let mid_dist = (0.5 * (e_a + e_b) - e_near_mu).abs();
            if best_bracket.as_ref().is_none_or(|(_, _, d)| mid_dist < *d) {
                best_bracket = Some((e_a, e_b, mid_dist));
            }
        }
    }
    let (mut a, mut b, _) = best_bracket?;
    let eval_pt = |e_try: f64| eval_phi(e_try).map(|(p, _, s)| (e_try, p, s));
    for _ in 0..48 {
        let mid = 0.5 * (a + b);
        let (e_m, phi_m, strength) = eval_pt(mid)
            .or_else(|| eval_pt(a + 0.37 * (b - a)))
            .or_else(|| eval_pt(a + 0.63 * (b - a)))?;
        if phi_m.abs() < 1.0e-11 {
            return Some((e_m, strength));
        }
        if phi_m > 0.0 {
            a = e_m;
        } else {
            b = e_m;
        }
    }
    None
}

/// Output of the unified continuum-complete low-`n` Bloch-Whittaker FE-DVR Sternheimer + RPA solver.
#[derive(Debug, Clone)]
pub(crate) struct LowNSternheimerOut {
    pub alpha_scalar: f64,
    pub alpha_vector: f64,
    pub alpha_tensor: f64,
    pub alpha_core: f64,
    pub cancel_scale: f64,
    pub min_detuning_au: Option<f64>,
    pub pole_sensitivity_au_per_ha: Option<f64>,
    pub calibration_energy_unc_au: Option<f64>,
    pub model_pole_unc_au: Option<f64>,
    pub calibration_energy_caveat: Option<String>,
    /// True when the wavelength fell in a finite-detuning uncalibrated higher-shell model-vs-catalog
    /// resonance disagreement band (distinct from an exact divergent pole or `nu >= 70` threshold).
    pub is_model_pole_band: bool,
    /// Provenance methods of catalog/Ritz levels actively consumed by the higher-shell pole guard.
    pub guard_methods: Vec<Method>,
    /// Individual analytic calibration-target derivatives `(label, |d alpha_scalar / d e_target_phys|)`
    /// in `a0^3 / Ha`, recorded for direct per-anchor finite-difference verification.
    #[allow(dead_code)]
    pub cal_sensitivities: Vec<(String, f64)>,
}

impl LowNSternheimerOut {
    fn unresolved_threshold(alpha_core: f64) -> Self {
        Self {
            alpha_scalar: f64::NAN,
            alpha_vector: f64::NAN,
            alpha_tensor: f64::NAN,
            alpha_core,
            cancel_scale: f64::NAN,
            min_detuning_au: None,
            pole_sensitivity_au_per_ha: None,
            calibration_energy_unc_au: None,
            model_pole_unc_au: None,
            calibration_energy_caveat: None,
            is_model_pole_band: false,
            guard_methods: Vec::new(),
            cal_sensitivities: Vec::new(),
        }
    }

    fn unresolved_pole(alpha_core: f64, guard_methods: Vec<Method>) -> Self {
        Self {
            alpha_scalar: f64::INFINITY,
            alpha_vector: f64::INFINITY,
            alpha_tensor: f64::INFINITY,
            alpha_core,
            cancel_scale: f64::INFINITY,
            min_detuning_au: Some(0.0),
            pole_sensitivity_au_per_ha: Some(f64::INFINITY),
            calibration_energy_unc_au: None,
            model_pole_unc_au: None,
            calibration_energy_caveat: None,
            is_model_pole_band: false,
            guard_methods,
            cal_sensitivities: Vec::new(),
        }
    }

    fn unresolved_model_pole_band(
        alpha_core: f64,
        det_known_phys: f64,
        caveat: String,
        guard_methods: Vec<Method>,
    ) -> Self {
        Self {
            alpha_scalar: f64::NAN,
            alpha_vector: f64::NAN,
            alpha_tensor: f64::NAN,
            alpha_core,
            cancel_scale: f64::NAN,
            min_detuning_au: Some(det_known_phys),
            pole_sensitivity_au_per_ha: None,
            calibration_energy_unc_au: None,
            model_pole_unc_au: None,
            calibration_energy_caveat: Some(caveat),
            is_model_pole_band: true,
            guard_methods,
            cal_sensitivities: Vec::new(),
        }
    }
}

impl AlkaliAtom {
    /// Whether `build_df_channel_hamiltonian` / `build_channel_hamiltonian` uses the exact
    /// nonrelativistic Coulomb operator (true only for bare-nucleus Z=1 hydrogen isotopes).
    pub(super) fn uses_nonrel_coulomb(&self) -> bool {
        self.data.atomic_number() == 1 && self.core.orbitals.is_empty()
    }

    /// Return the FE-DVR channel Hamiltonian and optional DFCP core-polarization radius
    /// `(h_ch, vpol_rho)` for channel `(lp, jp)`, using precomputed `h_by_lj` for `lp <= 2` and
    /// lazily calibrating/caching `f` channels (`lp == 3`) once per `AlkaliAtom` instance so
    /// `D`-state wavelength scans avoid repeated calibration.
    fn channel_hamiltonian(&self, lp: usize, jp: f64) -> Option<(&Mat<f64>, Option<f64>)> {
        let kap = kappa_for(lp, jp);
        if let Some(h_ch) = self.h_by_lj.get(&(lp, kap)) {
            let has_brueckner = self.core.brueckner.iter().any(|b| b.l == lp && b.kappa == kap);
            let vpol_rho = if !self.core.orbitals.is_empty() && !has_brueckner {
                self.rho_by_lj.get(&(lp, kap)).copied()
            } else {
                None
            };
            return Some((h_ch, vpol_rho));
        }
        if lp != 3 {
            return None;
        }
        let map = self.f_spec.0.get_or_init(|| {
            let z = self.data.atomic_number();
            let z_net = self.data.z_net.max(1);
            let rho_seed = if z_net > 1 { 0.75 * rho_seed_for_z(z) } else { rho_seed_for_z(z) };
            let mass_scale = HA_TO_CM / self.data.hartree_mu_cm();
            let n_grid = self.grid.n();
            let n_core_f = crate::constants::core_shells_by_l_znet(z, z_net, 3);
            let mut out = BTreeMap::new();
            for j_f in [2.5_f64, 3.5_f64] {
                let k_f = kappa_for(3, j_f);
                let e_target = (self.calibrate_brueckner && !self.core.orbitals.is_empty())
                    .then(|| self.level(self.data.n_base(3), 3, j_f).energy_au * mass_scale);
                let rho_ch = match e_target {
                    Some(et) => self.calibrate_dfcp_rho(3, j_f, et, rho_seed),
                    None => rho_seed,
                };
                let mut h_f = self.build_channel_hamiltonian(3, j_f, rho_ch);
                let (_, evecs) = match e_target {
                    Some(et) => self.close_bloch_channel_energy(&mut h_f, 3, j_f, et, Some(rho_ch)),
                    None => crate::linalg::symmetric_eigen(&h_f),
                };
                let idx_min = n_core_f.min(evecs.ncols().saturating_sub(1));
                let psi_min = crate::linalg::mat_col_as_slice(&evecs, idx_min).to_vec();
                // Compute exact full-Hamiltonian Hellmann-Feynman operator `dH_f / d(e_target)`
                // (differentiating both `V_pol` and the ZORA kinetic operator `build_zora_t` with
                // respect to `rho`) when `rho_ch` was actively bracket-calibrated against `e_target`.
                let dh_det = if e_target.is_some() && (rho_ch - rho_seed).abs() > 1.0e-12 {
                    let dr = (1.0e-4 * rho_ch).max(1.0e-6);
                    let rp = rho_ch + dr;
                    let rm = (rho_ch - dr).max(1.0e-4);
                    let denom_step = rp - rm;
                    let hp = self.build_channel_hamiltonian(3, j_f, rp);
                    let hm = self.build_channel_hamiltonian(3, j_f, rm);
                    let mut dh = Mat::<f64>::zeros(n_grid, n_grid);
                    let mut exp_val = 0.0;
                    for col in 0..n_grid {
                        let pc = psi_min[col];
                        let mut acc = 0.0;
                        for row in 0..n_grid {
                            let d = (hp[(row, col)] - hm[(row, col)]) / denom_step;
                            dh[(row, col)] = d;
                            acc += d * psi_min[row];
                        }
                        exp_val += acc * pc;
                    }
                    if exp_val.abs() > 1.0e-12 {
                        let inv = 1.0 / exp_val;
                        for col in 0..n_grid {
                            for row in 0..n_grid {
                                dh[(row, col)] *= inv;
                            }
                        }
                        Some(dh)
                    } else {
                        None
                    }
                } else {
                    None
                };
                out.insert(k_f, FChannelCacheEntry { h: h_f, rho: rho_ch, dh_det, psi_min });
            }
            out
        });
        let entry = map.get(&kap)?;
        let vpol_rho = if self.core.orbitals.is_empty() { None } else { Some(entry.rho) };
        Some((&entry.h, vpol_rho))
    }

    /// Brueckner Hellmann-Feynman expectation tuple `(den_sig, sig_sum, rank1_sum)` for channel
    /// `(lp <= 2, jp)`:
    /// - `den_sig = <psi_min | Sigma | psi_min>`
    /// - `sig_sum = <x_p | Sigma | x_p> + <x_m | Sigma | x_m>` (0 when `xs` is `None`)
    /// - `rank1_sum = <psi_min | x_p>^2 + <psi_min | x_m>^2` (0 when `xs` is `None`).
    fn channel_brueckner_terms(
        &self,
        lp: usize,
        jp: f64,
        xs: Option<(&Col<f64>, &Col<f64>)>,
    ) -> Option<(f64, f64, f64)> {
        let kap = kappa_for(lp, jp);
        let n_grid = self.grid.n();
        let (_, evecs) = self.low_spec.get(&(lp, kap))?;
        let idx_min = self.data.n_base(lp).checked_sub(lp + 1)?;
        if idx_min >= evecs.ncols() {
            return None;
        }
        let bch = self.core.brueckner.iter().find(|b| b.l == lp && b.kappa == kap)?;
        let psi_min = crate::linalg::mat_col_as_slice(evecs, idx_min);
        let m_act = bch.m_act;
        let v_act = crate::linalg::mat_from_col_slice(n_grid, m_act, &bch.v_act);
        let sig_act = crate::linalg::mat_from_col_slice(m_act, m_act, &bch.sigma_act);
        let mut w0 = vec![0.0; m_act];
        for col in 0..m_act {
            let mut s0 = 0.0;
            for row in 0..n_grid {
                s0 += v_act[(row, col)] * psi_min[row];
            }
            w0[col] = s0;
        }
        let mut den = 0.0;
        for c in 0..m_act {
            for r in 0..m_act {
                den += w0[r] * sig_act[(r, c)] * w0[c];
            }
        }
        if den.abs() <= 1.0e-12 {
            return None;
        }
        let Some((x_p, x_m)) = xs else {
            return Some((den, 0.0, 0.0));
        };
        let mut sig_sum = 0.0;
        let mut r1_sum = 0.0;
        let mut wx = vec![0.0; m_act];
        for x in [x_p, x_m] {
            let ov: f64 = (0..n_grid).map(|i| psi_min[i] * x[i]).sum();
            r1_sum += ov * ov;
            for col in 0..m_act {
                let mut sx = 0.0;
                for row in 0..n_grid {
                    sx += v_act[(row, col)] * x[row];
                }
                wx[col] = sx;
            }
            for c in 0..m_act {
                for r in 0..m_act {
                    sig_sum += wx[r] * sig_act[(r, c)] * wx[c];
                }
            }
        }
        Some((den, sig_sum, r1_sum))
    }

    /// Compute the unshifted Brueckner eigenvalue `e_base_min = <psi_min | H_DF + lam * Sigma | psi_min>`
    /// of the lowest calibrated valence state `idx_min = n_base(l_ch) - l_ch - 1`.
    fn brueckner_min_unshifted_eval(
        &self,
        l_ch: usize,
        j_ch: f64,
        lam: f64,
        den_min: f64,
        psi_min: &[f64],
    ) -> Option<f64> {
        let kap = kappa_for(l_ch, j_ch);
        let h_df = self.h_df_by_lj.get(&(l_ch, kap))?;
        let n_grid = self.grid.n();
        let mut h_df_m = 0.0;
        for col in 0..n_grid {
            let pc = psi_min[col];
            let mut acc = 0.0;
            for row in 0..n_grid {
                acc += h_df[(row, col)] * psi_min[row];
            }
            h_df_m += acc * pc;
        }
        Some(h_df_m + lam * den_min)
    }

    /// Compute `(den_min, shift_min, dpsi_min_dlam)` for the lowest calibrated valence eigenstate
    /// `idx_min` of `H_DF + lam * Sigma` using its exact unshifted eigenvalue `e_base_min`.
    #[allow(clippy::too_many_arguments)]
    fn brueckner_min_dpsi_dlam(
        &self,
        l_ch: usize,
        j_ch: f64,
        lam: f64,
        v_act: &Mat<f64>,
        sig_act: &Mat<f64>,
        evals: &[f64],
        evecs: &Mat<f64>,
        idx_min: usize,
    ) -> Option<(f64, f64, Vec<f64>)> {
        let n_grid = self.grid.n();
        let m_act = sig_act.nrows();
        let phi_m = crate::linalg::mat_col_as_slice(evecs, idx_min);
        let mut w = vec![0.0; m_act];
        for col in 0..m_act {
            let mut s = 0.0;
            for row in 0..n_grid {
                s += v_act[(row, col)] * phi_m[row];
            }
            w[col] = s;
        }
        let mut sw = vec![0.0; m_act];
        let mut den_m = 0.0;
        for r in 0..m_act {
            let mut s = 0.0;
            for c in 0..m_act {
                s += sig_act[(r, c)] * w[c];
            }
            sw[r] = s;
            den_m += w[r] * s;
        }
        let e_base_min = self.brueckner_min_unshifted_eval(l_ch, j_ch, lam, den_m, phi_m)?;
        let shift_m = evals[idx_min] - e_base_min;
        if shift_m.abs() <= 1.0e-12 {
            return Some((den_m, shift_m, Vec::new()));
        }
        let mut q = vec![0.0; n_grid];
        for col in 0..m_act {
            let s = sw[col];
            for row in 0..n_grid {
                q[row] += v_act[(row, col)] * s;
            }
        }
        let mut dpsi = vec![0.0; n_grid];
        for k in 0..evecs.ncols() {
            if k == idx_min {
                continue;
            }
            let de = evals[k] - e_base_min;
            if de.abs() <= 1.0e-12 {
                continue;
            }
            let phi_k = crate::linalg::mat_col_as_slice(evecs, k);
            let mut ov = 0.0;
            for i in 0..n_grid {
                ov += phi_k[i] * q[i];
            }
            if ov.abs() <= 1.0e-16 {
                continue;
            }
            let coeff = -ov / de;
            for i in 0..n_grid {
                dpsi[i] += coeff * phi_k[i];
            }
        }
        Some((den_m, shift_m, dpsi))
    }

    /// Exact Hellmann-Feynman expectation `(den_min, dh_dlam_sum, rank1_min_sum)` for an actively
    /// calibrated Brueckner channel `(lp <= 2, jp)` holding `e_target(n_base(lp), jp)` fixed:
    ///   `dH / d(lam) = Sigma - den_min |psi_min><psi_min| + e_fs_shift (|dpsi_min/dlam><psi_min| + |psi_min><dpsi_min/dlam|)`
    /// differentiating BOTH the fine-structure residual shift and its moving projector `|psi_min(lam)><psi_min(lam)|`.
    fn channel_dh_dlam_expectation(
        &self,
        lp: usize,
        jp: f64,
        x_p: &Col<f64>,
        x_m: &Col<f64>,
    ) -> Option<(f64, f64, f64)> {
        let kap = kappa_for(lp, jp);
        let n_grid = self.grid.n();
        let (evals, evecs) = self.low_spec.get(&(lp, kap))?;
        let idx_min = self.data.n_base(lp).checked_sub(lp + 1)?;
        if idx_min >= evecs.ncols() {
            return None;
        }
        let lam = self.rho_by_lj.get(&(lp, kap)).copied()?;
        if (lam - 1.0).abs() <= 1.0e-12 {
            return None;
        }
        let bch = self.core.brueckner.iter().find(|b| b.l == lp && b.kappa == kap)?;
        let m_act = bch.m_act;
        let v_act = crate::linalg::mat_from_col_slice(n_grid, m_act, &bch.v_act);
        let sig_act = crate::linalg::mat_from_col_slice(m_act, m_act, &bch.sigma_act);
        let (den_min, shift_min, dphi_min) =
            self.brueckner_min_dpsi_dlam(lp, jp, lam, &v_act, &sig_act, evals, evecs, idx_min)?;
        if den_min.abs() <= 1.0e-12 {
            return None;
        }

        // `<x_p | Sigma | x_p> + <x_m | Sigma | x_m>`.
        let mut dh_dlam = 0.0;
        let mut wx = vec![0.0; m_act];
        for x in [x_p, x_m] {
            for col in 0..m_act {
                let mut sx = 0.0;
                for row in 0..n_grid {
                    sx += v_act[(row, col)] * x[row];
                }
                wx[col] = sx;
            }
            for c in 0..m_act {
                for r in 0..m_act {
                    dh_dlam += wx[r] * sig_act[(r, c)] * wx[c];
                }
            }
        }

        let phi_m = crate::linalg::mat_col_as_slice(evecs, idx_min);
        let ov_p: f64 = (0..n_grid).map(|i| phi_m[i] * x_p[i]).sum();
        let ov_m: f64 = (0..n_grid).map(|i| phi_m[i] * x_m[i]).sum();
        let r1_min = ov_p * ov_p + ov_m * ov_m;
        dh_dlam -= den_min * r1_min;
        if !dphi_min.is_empty() {
            let dov_p: f64 = (0..n_grid).map(|i| dphi_min[i] * x_p[i]).sum();
            let dov_m: f64 = (0..n_grid).map(|i| dphi_min[i] * x_m[i]).sum();
            dh_dlam += 2.0 * shift_min * (ov_p * dov_p + ov_m * dov_m);
        }
        Some((den_min, dh_dlam, r1_min))
    }

    /// Exact Hellmann-Feynman sum `<x_p | dH / d(e_target) | x_p> + <x_m | dH / d(e_target) | x_m>`
    /// for an independently calibrated channel `(lp, jp)` (`lp == 0`, singly-anchored `lp == 1, 2`,
    /// or DFCP `lp == 3`), normalized so `<psi_min | dH / d(e_target) | psi_min> = 1`.
    fn channel_cal_expectation_single(
        &self,
        lp: usize,
        jp: f64,
        x_p: &Col<f64>,
        x_m: &Col<f64>,
    ) -> f64 {
        let kap = kappa_for(lp, jp);
        let n_grid = self.grid.n();
        if lp == 3 {
            let Some(entry) = self.f_spec.0.get().and_then(|m| m.get(&kap)) else {
                return 0.0;
            };
            if let Some(ref dh) = entry.dh_det {
                let mut sum = 0.0;
                for x in [x_p, x_m] {
                    for col in 0..n_grid {
                        let xc = x[col];
                        let mut acc = 0.0;
                        for row in 0..n_grid {
                            acc += dh[(row, col)] * x[row];
                        }
                        sum += acc * xc;
                    }
                }
                return sum;
            }
            let op: f64 = (0..n_grid).map(|i| entry.psi_min[i] * x_p[i]).sum();
            let om: f64 = (0..n_grid).map(|i| entry.psi_min[i] * x_m[i]).sum();
            return op * op + om * om;
        }
        if let Some((den_0, dh_dlam, r1_min)) = self.channel_dh_dlam_expectation(lp, jp, x_p, x_m) {
            return dh_dlam / den_0 + r1_min;
        }
        let Some((_, evecs)) = self.low_spec.get(&(lp, kap)) else {
            return 0.0;
        };
        let Some(idx_min) = self.data.n_base(lp).checked_sub(lp + 1) else {
            return 0.0;
        };
        if idx_min >= evecs.ncols() {
            return 0.0;
        }
        let psi_min = crate::linalg::mat_col_as_slice(evecs, idx_min);
        let op: f64 = (0..n_grid).map(|i| psi_min[i] * x_p[i]).sum();
        let om: f64 = (0..n_grid).map(|i| psi_min[i] * x_m[i]).sum();
        op * op + om * om
    }

    /// Return the `(2j+1)`-weighted Brueckner self-energy denominator `d_avg` when `l_ch == 1, 2`
    /// shares an actively calibrated Brueckner scale `lam_l` across both spin-orbit partners.
    fn shared_brueckner_doublet_den(&self, l_ch: usize) -> Option<f64> {
        if l_ch != 1 && l_ch != 2 {
            return None;
        }
        let j_lo = l_ch as f64 - 0.5;
        let j_hi = l_ch as f64 + 0.5;
        if !self.channel_uses_calibrated_target(l_ch, j_lo)
            || !self.channel_uses_calibrated_target(l_ch, j_hi)
        {
            return None;
        }
        let k_lo = kappa_for(l_ch, j_lo);
        let k_hi = kappa_for(l_ch, j_hi);
        let same_lam = self
            .rho_by_lj
            .get(&(l_ch, k_lo))
            .zip(self.rho_by_lj.get(&(l_ch, k_hi)))
            .is_some_and(|(&l1, &l2)| (l1 - l2).abs() < 1.0e-12 && (l1 - 1.0).abs() > 1.0e-12);
        if !same_lam {
            return None;
        }
        let (d_lo, _, _) = self.channel_brueckner_terms(l_ch, j_lo, None)?;
        let (d_hi, _, _) = self.channel_brueckner_terms(l_ch, j_hi, None)?;
        let w_lo = (2.0 * j_lo + 1.0) / ((4 * l_ch + 2) as f64);
        let d_avg = w_lo * d_lo + (1.0 - w_lo) * d_hi;
        (d_avg.abs() > 1.0e-12).then_some(d_avg)
    }

    /// Exact first-order open-boundary derivative `d|psi0_ext> / d(lam_0)` on `[0, r_ext]` of the
    /// lowest calibrated valence eigenstate of Brueckner channel `(l, j)` with respect to `lam_0`,
    /// solving the exact open-boundary Bloch linear system matching `refine_bloch_bound_state`
    /// (zero finite-box truncation error even when `r_ext > r_max`).
    #[allow(clippy::too_many_arguments)]
    fn initial_state_dpsi_dlam_ext(
        &self,
        l: usize,
        j: f64,
        h0_free: &Mat<f64>,
        w_b0: f64,
        m_b0: f64,
        kap_r0: f64,
        r_ext0: f64,
        ad_out0: f64,
        aq_out0: f64,
        z_net_f: f64,
        e0_ref: f64,
        psi0_ext: &[f64],
    ) -> Option<Vec<f64>> {
        if !self.channel_uses_calibrated_target(l, j) {
            return None;
        }
        let kap = kappa_for(l, j);
        let n_grid = self.grid.n();
        let n_ext = h0_free.nrows();
        let n_in = n_ext - 1;
        let (evals, evecs) = self.low_spec.get(&(l, kap))?;
        let idx_min = self.data.n_base(l).checked_sub(l + 1)?;
        if idx_min >= evecs.ncols() {
            return None;
        }
        let lam_0 = self.rho_by_lj.get(&(l, kap)).copied()?;
        if (lam_0 - 1.0).abs() <= 1.0e-12 {
            return None;
        }
        let bch = self.core.brueckner.iter().find(|b| b.l == l && b.kappa == kap)?;
        let m_act = bch.m_act;
        let v_act = crate::linalg::mat_from_col_slice(n_grid, m_act, &bch.v_act);
        let sig_act = crate::linalg::mat_from_col_slice(m_act, m_act, &bch.sigma_act);

        // Compute `q_ext = Sigma |psi0_ext>` (supported strictly on `[0, r_max]`).
        let mut w0 = vec![0.0; m_act];
        for col in 0..m_act {
            let mut s = 0.0;
            for row in 0..n_grid {
                s += v_act[(row, col)] * psi0_ext[row];
            }
            w0[col] = s;
        }
        let mut sw = vec![0.0; m_act];
        let mut den_0 = 0.0;
        for r in 0..m_act {
            let mut s = 0.0;
            for c in 0..m_act {
                s += sig_act[(r, c)] * w0[c];
            }
            sw[r] = s;
            den_0 += w0[r] * s;
        }
        let mut q_ext = vec![0.0; n_ext];
        for col in 0..m_act {
            let s = sw[col];
            for row in 0..n_grid {
                q_ext[row] += v_act[(row, col)] * s;
            }
        }
        let ov_q: f64 = (0..n_ext).map(|i| psi0_ext[i] * q_ext[i]).sum();
        let mut rhs = Col::<f64>::zeros(n_ext);
        for i in 0..n_ext {
            rhs[i] = -(q_ext[i] - ov_q * psi0_ext[i]);
        }

        // Build exact open-boundary unshifted operator `H_DF + lam_0 * Sigma + L_Bloch(e0_ref) - e0_base`
        // on `[0, r_ext]` (removing `shift_0 * |phi_0><phi_0|` and shifting the zero-mode `psi0_ext`
        // to +50 Ha so the system is nonsingular on the orthogonal complement of `psi0_ext`).
        let (u_b, up_b) = fugu_core::numerov::outer_boundary_uv_numerov_znet(
            e0_ref, l, r_ext0, ad_out0, aq_out0, z_net_f,
        );
        if !u_b.is_finite() || !up_b.is_finite() || u_b.abs() < 1.0e-12 {
            return None;
        }
        let bloch_diag = -(0.5 * m_b0 / w_b0) * (up_b / u_b + kap_r0);
        let phi0 = crate::linalg::mat_col_as_slice(evecs, idx_min);
        let e_base_0 = self.brueckner_min_unshifted_eval(l, j, lam_0, den_0, phi0)?;
        let shift_0 = evals[idx_min] - e_base_0;
        let e0_unshifted = e0_ref - shift_0;
        let mut a = h0_free.clone();
        a[(n_in, n_in)] += bloch_diag;
        for i in 0..n_ext {
            a[(i, i)] -= e0_unshifted;
        }
        if shift_0.abs() > 1.0e-12 {
            for col in 0..n_grid {
                let pc = shift_0 * phi0[col];
                for row in 0..n_grid {
                    a[(row, col)] -= phi0[row] * pc;
                }
            }
        }
        for col in 0..n_ext {
            let pc = 50.0 * psi0_ext[col];
            for row in 0..n_ext {
                a[(row, col)] += psi0_ext[row] * pc;
            }
        }
        let lu = crate::linalg::LuFactor::new(&a);
        let x = lu.solve_vec(&rhs)?;
        let ov_x: f64 = (0..n_ext).map(|i| psi0_ext[i] * x[i]).sum();
        let dpsi: Vec<f64> = (0..n_ext).map(|i| x[i] - ov_x * psi0_ext[i]).collect();
        dpsi.iter().all(|v| v.is_finite()).then_some(dpsi)
    }

    /// Validate FE-DVR cavity eligibility for lowest-valence Sternheimer polarizability, returning
    /// `(idx0, e0_use, omega_use, mu_scale, z2)` for `n == n_base(l)` (`l <= 2`).
    ///
    /// Returns `None` only when `(n, l, j)` is outside the lowest-valence `l <= 2` manifold (higher
    /// Rydberg states or `l >= 3`). Frequencies at or above the near-threshold Rydberg accumulation
    /// band (`e0 + |omega| >= -1e-4 * z_net^2`) are handled explicitly by callers as unresolved
    /// rather than silently falling back to truncated sum-over-states.
    pub(super) fn low_n_sternheimer_state(
        &self,
        n: usize,
        l: usize,
        j: f64,
        omega_au: f64,
        de_hfs_au: f64,
    ) -> Option<(usize, f64, f64, f64, f64)> {
        if l > 2 || n != self.data.n_base(l) {
            return None;
        }
        let kap0 = kappa_for(l, j);
        let (ev0, _) = self.low_spec.get(&(l, kap0))?;
        let idx0 = n.checked_sub(l + 1)?;
        if idx0 >= ev0.len() || ev0[idx0] >= 0.0 {
            return None;
        }
        let mu_scale = HA_TO_CM / self.data.hartree_mu_cm();
        // Ground-state bare-nucleus hydrogenic atoms keep exact infinite-mass Hartree units
        // (matching `ground_imag_pol_with_rpa`, `alpha_0(1S) = 4.5`, and exact Yan 1996 `C6`).
        // Multi-electron atoms and excited bare-nucleus states use reduced-mass frequency scaling
        // so all excited-state poles align with `self.level()`.
        let freq_scale = if l == 0 && self.core.orbitals.is_empty() { 1.0 } else { mu_scale };
        let omega_use = omega_au * freq_scale;
        let de_hfs_use = de_hfs_au * freq_scale;
        let z2 = self.data.z_net_f().powi(2);
        let e0_use = if self.uses_nonrel_coulomb() {
            -0.5 * z2 / ((n as f64) * (n as f64)) + de_hfs_use
        } else {
            ev0[idx0] + de_hfs_use
        };
        Some((idx0, e0_use, omega_use, mu_scale, z2))
    }

    /// Whether channel `(l, j)`'s FE-DVR Hamiltonian was actually calibrated against
    /// `self.level(n_base(l), l, j)` (`low_n_anchors` for `l <= 2`, or DFCP+Bloch for `l == 3`).
    fn channel_uses_calibrated_target(&self, l: usize, j: f64) -> bool {
        if !self.calibrate_brueckner || self.core.orbitals.is_empty() {
            return false;
        }
        if l <= 2 {
            let n0 = self.data.n_base(l);
            let lbl = format!("{}{}{}/2", n0, l_letter(l), (2.0 * j).round() as i32);
            self.data.quantum_defects.as_ref().is_some_and(|qd| qd.low_n_anchors.contains_key(&lbl))
        } else {
            true
        }
    }

    /// Calibration and model provenance methods actually used for channel `(l, j)` in low-`n`
    /// Sternheimer polarizability.
    fn sternheimer_channel_methods(&self, l: usize, j: f64) -> Vec<Method> {
        if self.core.orbitals.is_empty() {
            return Vec::new();
        }
        let n0 = self.data.n_base(l);
        let mut methods = Vec::new();
        if l > 2 {
            methods.push(Method::OneElectronModelPotential);
        }
        if self.channel_uses_calibrated_target(l, j) {
            Method::extend(&mut methods, self.level(n0, l, j).methods);
        }
        methods
    }

    /// Continuum-complete low-`n` dynamic scalar, vector, and tensor polarizability
    /// `(alpha_scalar, alpha_vector, alpha_tensor, alpha_core)` in `a0^3`, solved via the unified
    /// R-matrix Bloch-boundary FE-DVR Sternheimer equation
    /// `(H_{l' j'}^{free} - (E_0 +- omega) - (M(R)/(2 w_N)) L_Bloch(E_0 +- omega)) psi^(+-) = d_RPA psi_0`
    /// plus frequency-dependent relativistic RPA core polarizability and the exact real-frequency
    /// valence-core Pauli-blocking counterterm `delta_alpha_vc(omega)`.
    ///
    /// Matching the FE-DVR boundary at `r = r_max` to the exact inward Chawla-Numerov decaying
    /// Coulomb-plus-polarization solution `(u(r_max), u'(r_max))` eliminates finite-box distortion
    /// on every bound resonance up to `nu ~ 70` (including `n >= 5` Rydberg poles whose turning
    /// points exceed `r_max`) while preserving exact continuum completeness and `C^infty` smoothness
    /// across all bound-spectrum wavelengths.
    ///
    /// Returns:
    /// - `None` if `(n, l, j)` is outside the lowest-valence `l <= 2` manifold;
    /// - `Some(unresolved_threshold)` (`NaN`) if `e0 + |omega| >= -1e-4 * z_net^2` (unresolved
    ///   near-threshold `nu >= 70` Rydberg accumulation band or photoionization continuum);
    /// - `Some(unresolved_pole)` (`INFINITY`) if `|omega|` hits an exact undamped dipole resonance
    ///   pole (detected via LU inverse-power iteration independently of line strength and `n`,
    ///   never silently discarding the resonant transition).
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
    ) -> Option<LowNSternheimerOut> {
        let (idx0, e0_base, omega_mu, mu_scale, z2) =
            self.low_n_sternheimer_state(n, l, j, omega_au, de_hfs_au)?;
        let sign_w = if omega_mu < 0.0 { -1.0 } else { 1.0 };
        let omega_abs = omega_mu.abs();
        if !omega_abs.is_finite() || e0_base + omega_abs >= -1.0e-4 * z2 {
            return Some(LowNSternheimerOut::unresolved_threshold(alpha_core));
        }
        let kap0 = kappa_for(l, j);
        let (ev0, v0) = self.low_spec.get(&(l, kap0))?;
        let n_grid = self.grid.n();
        let psi0_inner = crate::linalg::mat_col_as_slice(v0, idx0);
        let is_ground = l == 0;
        let is_bare = self.core.orbitals.is_empty();
        let is_nonrel_coulomb = self.uses_nonrel_coulomb();
        let freq_scale = if is_ground && is_bare { 1.0 } else { mu_scale };
        let pol_scale = if !is_ground && is_bare { mu_scale.powi(3) } else { 1.0 };
        let zero_dv = vec![0.0; n_grid];
        let zf = self.data.atomic_number() as f64;
        let z_net_f = self.data.z_net_f();
        let r_max_in = self.grid.r_max;
        let (ad_pol, aq_pol) = self.v_pol_params();

        // Solve the initial state `(e0, psi0_ext)` on the exact same open-boundary Bloch-Whittaker
        // operator `H_free + Bloch` on `[0, r_ext]` as every intermediate channel so forward and
        // reverse transition poles coincide to machine precision by R-matrix domain invariance.
        let extra_edges = outer_extension_edges(e0_base, z_net_f, r_max_in);
        let de_hfs_use = e0_base
            - if is_nonrel_coulomb { -0.5 * z2 / ((n as f64) * (n as f64)) } else { ev0[idx0] };
        let (h0_ch, vpol_rho0) = self.channel_hamiltonian(l, j)?;
        let (ad_out0, aq_out0) = if vpol_rho0.is_some() { (ad_pol, aq_pol) } else { (0.0, 0.0) };
        let zora_kap0 = if is_nonrel_coulomb { None } else { Some(kap0) };
        let (grid0_ext, h0_free, w_b0, m_b0) = self.grid.extend_hamiltonian_outer(
            h0_ch,
            &extra_edges,
            false,
            zora_kap0,
            |r| {
                if is_nonrel_coulomb {
                    -zf / r + 0.5 * (l * (l + 1)) as f64 / (r * r)
                } else {
                    let v_p = vpol_rho0.map(|rho| self.v_pol(&[r], rho, l)[0]).unwrap_or(0.0);
                    -z_net_f / r + v_p
                }
            },
            |ik, r| {
                let v_coul =
                    if let Some(idx) = ik { -zf / r + self.core.v_dir[idx] } else { -z_net_f / r };
                let v_p = vpol_rho0.map(|rho| self.v_pol(&[r], rho, l)[0]).unwrap_or(0.0);
                v_coul + v_p
            },
        );
        let kap_r0 = if is_nonrel_coulomb { 0.0 } else { (kap0 as f64) / grid0_ext.r_max };
        let (e0_ref, psi0_ext) = refine_bloch_bound_state(
            &h0_free,
            w_b0,
            m_b0,
            kap_r0,
            l,
            grid0_ext.r_max,
            ad_out0,
            aq_out0,
            z_net_f,
            ev0[idx0],
            psi0_inner,
        )?;
        let e0 = if is_nonrel_coulomb {
            -0.5 * z2 / ((n as f64) * (n as f64)) + de_hfs_use
        } else {
            e0_ref + de_hfs_use
        };
        if e0 + omega_abs >= -1.0e-4 * z2 {
            return Some(LowNSternheimerOut::unresolved_threshold(alpha_core));
        }

        let r_last_in = self.grid.r[n_grid - 1];
        let dv_last_in = dv_rpa.last().copied().unwrap_or(0.0);

        let c_scalar = 1.0 / (3.0 * (2.0 * j + 1.0));
        let mut alpha_val = 0.0;
        let mut alpha_vec = 0.0;
        let mut alpha_ten = 0.0;
        let mut cancel_scale = alpha_core.abs();
        let mut min_detuning_au = f64::INFINITY;
        let mut pole_sensitivity = 0.0_f64;
        let mut d_alpha_de0 = 0.0_f64;
        let mut d_alpha_dlam0 = 0.0_f64;
        let mut cal_energy_unc_sq = 0.0_f64;
        let mut model_pole_unc_sq = 0.0_f64;
        let mut cal_caveats: Vec<(f64, String)> = Vec::new();
        let mut cal_sensitivities: Vec<(String, f64)> = Vec::new();
        let mut guard_methods: Vec<Method> = Vec::new();
        let mut model_band_reject: Option<(f64, String)> = None;
        let init_shared_den = self.shared_brueckner_doublet_den(l);
        let dpsi0_dlam = self.initial_state_dpsi_dlam_ext(
            l,
            j,
            &h0_free,
            w_b0,
            m_b0,
            kap_r0,
            grid0_ext.r_max,
            ad_out0,
            aq_out0,
            z_net_f,
            e0_ref,
            &psi0_ext,
        );

        for lp in [l.checked_sub(1), l.checked_add(1)].into_iter().flatten() {
            let j_lo = lp as f64 - 0.5;
            let j_hi = lp as f64 + 0.5;
            // When `lp == 1, 2` shares a `(2j+1)`-weighted Brueckner scale `lam_l` across both
            // spin-orbit channels, `dH_{jp} / d(e_t)` couples both channels through `lam_l` plus a
            // rank-1 `|psi_min><psi_min|` fine-structure shift on `jp == t`.
            let shared_doublet_den = self.shared_brueckner_doublet_den(lp);
            let mut shared_delta = 0.0_f64;
            let mut rank1_by_j = [0.0_f64; 2];

            for jp in [j_lo, j_hi] {
                if jp <= 0.0 || (jp - j).abs() > 1.0 + 1.0e-9 {
                    continue;
                }
                let kap = kappa_for(lp, jp);
                let rhs_in = apply_rpa_dipole_to_vec(
                    lp,
                    jp,
                    l,
                    j,
                    &psi0_ext[..n_grid],
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    dv_rpa,
                    rpa_u,
                );
                let mut drhs_in = dpsi0_dlam.as_deref().map(|dpsi0| {
                    apply_rpa_dipole_to_vec(
                        lp,
                        jp,
                        l,
                        j,
                        &dpsi0[..n_grid],
                        &self.grid,
                        &self.g_k,
                        &self.core.orbitals,
                        dv_rpa,
                        rpa_u,
                    )
                });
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
                        &psi0_ext[..n_grid],
                        &self.grid,
                        &self.g_k,
                        &self.core.orbitals,
                        &zero_dv,
                        &[],
                    ))
                };
                let dd_bare_vec = if core_ch.is_empty() {
                    None
                } else {
                    dpsi0_dlam.as_deref().map(|dpsi0| {
                        apply_rpa_dipole_to_vec(
                            lp,
                            jp,
                            l,
                            j,
                            &dpsi0[..n_grid],
                            &self.grid,
                            &self.g_k,
                            &self.core.orbitals,
                            &zero_dv,
                            &[],
                        )
                    })
                };

                let (h_ch, vpol_rho) = self.channel_hamiltonian(lp, jp)?;
                let (ad_out, aq_out) =
                    if vpol_rho.is_some() { (ad_pol, aq_pol) } else { (0.0, 0.0) };
                let zora_kap = if is_nonrel_coulomb { None } else { Some(kap) };
                let v_diag_outer = |r: f64| -> f64 {
                    if is_nonrel_coulomb {
                        -zf / r + 0.5 * (lp * (lp + 1)) as f64 / (r * r)
                    } else {
                        let v_p = vpol_rho.map(|rho| self.v_pol(&[r], rho, lp)[0]).unwrap_or(0.0);
                        -z_net_f / r + v_p
                    }
                };
                let v_loc_at = |ik: Option<usize>, r: f64| -> f64 {
                    let v_coul = if let Some(idx) = ik {
                        -zf / r + self.core.v_dir[idx]
                    } else {
                        -z_net_f / r
                    };
                    let v_p = vpol_rho.map(|rho| self.v_pol(&[r], rho, lp)[0]).unwrap_or(0.0);
                    v_coul + v_p
                };
                let (grid_ext, h_free, w_b, m_b) = self.grid.extend_hamiltonian_outer(
                    h_ch,
                    &extra_edges,
                    false,
                    zora_kap,
                    v_diag_outer,
                    v_loc_at,
                );
                let n_ext = grid_ext.n();
                let n_in = n_ext - 1;
                let r_ext = grid_ext.r_max;

                // Assemble full dipole source on `[0, r_ext]` (RPA-screened interior `[0, r_max]`
                // plus exact outer dipole `cl * (r + dv_tail) * psi0_ext` on `[r_max, r_ext)`).
                let mut rhs_ext = Col::<f64>::zeros(n_ext);
                for i in 0..n_grid {
                    rhs_ext[i] = rhs_in[i];
                }
                if n_in > n_grid {
                    let cl = fugu_core::angular::ck_j(lp, jp, l, j, 1);
                    for i in n_grid..n_in {
                        let ri = grid_ext.r[i];
                        let dv_tail = dv_last_in * (r_last_in / ri).powi(2);
                        rhs_ext[i] = cl * (ri + dv_tail) * psi0_ext[i];
                    }
                }

                let mut m_plus = h_free.clone();
                let mut m_minus = h_free.clone();

                // Project out the exact occupied core eigenstates of `h_ch` with exact real-frequency
                // Pauli blocking across scalar, vector, and tensor multipoles, shifting core poles
                // by +50 Ha. Using `h_ch`'s exact core eigenstates (rather than unconverged SCF
                // core vectors) guarantees `<phi_c | h_ch | psi_val> == 0` to `1e-16` so core
                // projection introduces zero spurious shift to valence transition poles.
                let n_core_ch = core_ch.len();
                let owned_f_core = if n_core_ch > 0 && !self.low_spec.contains_key(&(lp, kap)) {
                    Some(crate::linalg::symmetric_eigen(h_ch))
                } else {
                    None
                };
                for m_core in 0..n_core_ch {
                    let (e_c, phi_c): (f64, &[f64]) =
                        if let Some((ev_p, v_p)) = self.low_spec.get(&(lp, kap)) {
                            (ev_p[m_core], crate::linalg::mat_col_as_slice(v_p, m_core))
                        } else if let Some((ref ev_p, ref v_p)) = owned_f_core {
                            (ev_p[m_core], crate::linalg::mat_col_as_slice(v_p, m_core))
                        } else {
                            (core_ch[m_core].energy_au, &core_ch[m_core].psi)
                        };
                    let mut dot_rpa = 0.0;
                    for i in 0..n_grid {
                        dot_rpa += phi_c[i] * rhs_ext[i];
                    }
                    let ddot_rpa = drhs_in.as_ref().map(|dr| {
                        let mut s = 0.0;
                        for i in 0..n_grid {
                            s += phi_c[i] * dr[i];
                        }
                        s
                    });
                    if let Some(ref d_bare) = d_bare_vec {
                        let mut dot_bare = 0.0;
                        for i in 0..n_grid {
                            dot_bare += phi_c[i] * d_bare[i];
                        }
                        let de = e0 - e_c;
                        let denom = de * de - omega_abs * omega_abs;
                        if denom.abs() > 1.0e-12 {
                            let pauli_s = 2.0 * c_scalar * de * dot_bare * dot_rpa / denom;
                            alpha_val -= pauli_s;
                            cancel_scale += pauli_s.abs();
                            d_alpha_de0 += 2.0
                                * c_scalar
                                * dot_bare
                                * dot_rpa
                                * (de * de + omega_abs * omega_abs)
                                / (denom * denom);
                            if let (Some(dd_rpa), Some(ref dd_bare)) = (ddot_rpa, &dd_bare_vec) {
                                let mut ddot_bare = 0.0;
                                for i in 0..n_grid {
                                    ddot_bare += phi_c[i] * dd_bare[i];
                                }
                                d_alpha_dlam0 -=
                                    2.0 * c_scalar * de * (ddot_bare * dot_rpa + dot_bare * dd_rpa)
                                        / denom;
                            }
                            if omega_abs > 0.0 {
                                alpha_vec += c_vec * omega_abs * dot_bare * dot_rpa / denom;
                            }
                            if j >= 1.0 {
                                alpha_ten -= c_ten * de * dot_bare * dot_rpa / denom;
                            }
                        }
                    }
                    for i in 0..n_grid {
                        rhs_ext[i] -= dot_rpa * phi_c[i];
                    }
                    if let (Some(ref mut dr), Some(dd_rpa)) = (&mut drhs_in, ddot_rpa) {
                        for i in 0..n_grid {
                            dr[i] -= dd_rpa * phi_c[i];
                        }
                    }
                    for col in 0..n_grid {
                        let pc = 50.0 * phi_c[col];
                        for row in 0..n_grid {
                            let sh = phi_c[row] * pc;
                            m_plus[(row, col)] += sh;
                            m_minus[(row, col)] += sh;
                        }
                    }
                }

                // Exact analytic degeneracy within principal shell `n` for bare-nucleus atoms:
                // - nonrelativistic Z = 1 Coulomb: all `l' = l +- 1` partners in shell `n` (`2S-2P`, `3P-3D`);
                // - relativistic bare ZORA (`Z >= 2`): exact Dirac same-`(n, j)` partner (`2S1/2-2P1/2`).
                // Refine the degenerate partner onto `[0, r_ext]`, project it out, shift its pole
                // by +50 Ha, and retain its exact `Delta = 0` vector response `-c_vec * d^2 / omega_abs`.
                let deg_idx = if !is_ground && is_bare {
                    if is_nonrel_coulomb || (jp - j).abs() < 1.0e-9 {
                        n.checked_sub(lp + 1)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let kap_r = if is_nonrel_coulomb { 0.0 } else { (kap as f64) / r_ext };
                if let Some(m_deg) = deg_idx {
                    if let Some((ev_p, v_p)) = self.low_spec.get(&(lp, kap)) {
                        if m_deg < v_p.ncols() {
                            let psi_deg_in = crate::linalg::mat_col_as_slice(v_p, m_deg);
                            let psi_deg_ext = refine_bloch_bound_state(
                                &h_free,
                                w_b,
                                m_b,
                                kap_r,
                                lp,
                                r_ext,
                                ad_out,
                                aq_out,
                                z_net_f,
                                ev_p[m_deg],
                                psi_deg_in,
                            )?
                            .1;
                            let n_deg = n_in.min(psi_deg_ext.len());
                            let mut d_deg = 0.0;
                            for i in 0..n_deg {
                                d_deg += psi_deg_ext[i] * rhs_ext[i];
                            }
                            for i in 0..n_deg {
                                rhs_ext[i] -= d_deg * psi_deg_ext[i];
                            }
                            for col in 0..n_deg {
                                let pc = 50.0 * psi_deg_ext[col];
                                for row in 0..n_deg {
                                    let sh = psi_deg_ext[row] * pc;
                                    m_plus[(row, col)] += sh;
                                    m_minus[(row, col)] += sh;
                                }
                            }
                            if omega_abs > 0.0 {
                                alpha_vec -= c_vec * d_deg * d_deg / omega_abs;
                            }
                        }
                    }
                }

                let apply_bloch = |m: &mut Mat<f64>, e_eval: f64| -> (f64, f64, f64) {
                    for i in 0..n_ext {
                        m[(i, i)] -= e_eval;
                    }
                    let (u_b, up_b, ext_l2) =
                        fugu_core::numerov::outer_boundary_uv_norm_numerov_znet(
                            e_eval, lp, r_ext, ad_out, aq_out, z_net_f,
                        );
                    // Regularized Bloch boundary row `N`:
                    //   u_b * [(H_free - E) c]_N - (m_b / (2 w_b)) * (up_b + kap_r * u_b) * c_N = 0.
                    // Smooth and non-singular even when `u_b == 0` (outer node at `r = r_ext`).
                    for col in 0..n_ext {
                        m[(n_in, col)] *= u_b;
                    }
                    m[(n_in, n_in)] -= (0.5 * m_b / w_b) * (up_b + kap_r * u_b);
                    (u_b, up_b, ext_l2)
                };

                // Solve `M(E) x = rhs`, test pole singularity via one inverse-power step
                // `M(E) y = x_hat` (with `x_hat[N] = 0`, reusing LU), and evaluate the exact
                // Green's-function response derivative `d(rhs^T x)/dE = ||psi^(1)||_{L^2[0, inf)}^2`
                // (sum of interior FE-DVR norm and exact Numerov exterior tail norm, immune to
                // same-channel radial cancellations).
                let solve_checked = |m: &Mat<f64>,
                                     e_eval: f64,
                                     u_b: f64,
                                     up_b: f64,
                                     ext_l2: f64|
                 -> Option<(Col<f64>, f64, f64)> {
                    let lu = crate::linalg::LuFactor::new(m);
                    let x = lu.solve_vec(&rhs_ext)?;
                    let x_in_l2: f64 = (0..n_in).map(|i| x[i] * x[i]).sum();
                    let x_in_norm = x_in_l2.sqrt();
                    if !x_in_norm.is_finite() {
                        return None;
                    }
                    let mut detuning_est = f64::INFINITY;
                    if x_in_norm > 0.0 {
                        let mut x_hat = Col::<f64>::zeros(n_ext);
                        let inv_n = 1.0 / x_in_norm;
                        for i in 0..n_in {
                            x_hat[i] = x[i] * inv_n;
                        }
                        let y = lu.solve_vec(&x_hat)?;
                        let y_in_norm = (0..n_in).map(|i| y[i] * y[i]).sum::<f64>().sqrt();
                        if !y_in_norm.is_finite() {
                            return None;
                        }
                        let r_ratio = (r_ext * e_eval.abs() / z_net_f).max(0.0);
                        let p_in_est = ((2.0 / std::f64::consts::PI) * r_ratio * r_ratio.sqrt())
                            .clamp(1.0e-6, 1.0);
                        detuning_est = p_in_est / y_in_norm;
                        if detuning_est < 1.0e-13 {
                            return None;
                        }
                    }
                    let amp_ext = if u_b.abs() >= up_b.abs() {
                        x[n_in] / (w_b.sqrt() * u_b)
                    } else {
                        let mut r_n = -e_eval * x[n_in];
                        for col in 0..n_ext {
                            r_n += h_free[(n_in, col)] * x[col];
                        }
                        (2.0 * w_b.sqrt() / (m_b * up_b))
                            * (r_n - (0.5 * m_b / w_b) * kap_r * x[n_in])
                    };
                    let d_dot_de = x_in_l2 + x[n_in] * x[n_in] + amp_ext * amp_ext * ext_l2;
                    Some((x, detuning_est, d_dot_de))
                };

                let h_core_shifted = if self.calibrate_brueckner && !self.core.orbitals.is_empty() {
                    Some(m_plus.clone())
                } else {
                    None
                };

                let e_plus = e0 + omega_abs;
                let (u_p, up_p, ext_p) = apply_bloch(&mut m_plus, e_plus);
                let Some((x_p, det_p, d_dot_p_de)) =
                    solve_checked(&m_plus, e_plus, u_p, up_p, ext_p)
                else {
                    return Some(LowNSternheimerOut::unresolved_pole(alpha_core, guard_methods));
                };
                min_detuning_au = min_detuning_au.min(det_p);
                let (x_m, det_m, d_dot_m_de) = if omega_abs < 1.0e-14 {
                    (x_p.clone(), det_p, d_dot_p_de)
                } else {
                    let e_minus = e0 - omega_abs;
                    let (u_m, up_m, ext_m) = apply_bloch(&mut m_minus, e_minus);
                    let Some(res_m) = solve_checked(&m_minus, e_minus, u_m, up_m, ext_m) else {
                        return Some(LowNSternheimerOut::unresolved_pole(
                            alpha_core,
                            guard_methods,
                        ));
                    };
                    min_detuning_au = min_detuning_au.min(res_m.1);
                    res_m
                };

                // Guard unpinned measured/Ritz resonances (`n > n_base(lp)`, or `n >= n_base(lp)`
                // when the base channel itself is not calibrated in `H`) independently of dipole
                // strength: scan all explicit `low_n_anchors` in `(lp, jp)` plus the local Ritz
                // bracket `n_guess +- 1`, locate `E_model(n_near)` via symmetric Bloch-operator
                // Newton + bracketed bisection on `H_eff(E) = h_base_ch + bloch_diag(E) |N><N|`,
                // reject exact catalog poles (`det_known < 1e-13`) as `unresolved_pole`, reject
                // the finite-detuning model-vs-catalog disagreement band (or any unestablished
                // model pole) as `unresolved_model_pole_band`, and propagate `model_pole_unc_au`
                // + catalog provenance outside that band.
                if let Some(ref h_base_ch) = h_core_shifted {
                    let n_base_lp = self.data.n_base(lp);
                    let min_unpinned_n = if self.channel_uses_calibrated_target(lp, jp) {
                        n_base_lp + 1
                    } else {
                        n_base_lp
                    };
                    let ch_suffix = format!("{}{}/2", l_letter(lp), (2.0 * jp).round() as i32);
                    // Group both branches by level so each (n, lp, jp) needs just one
                    // model-pole search and contributes one shared energy error.
                    let mut candidates: std::collections::BTreeSet<usize> = self
                        .data
                        .quantum_defects
                        .iter()
                        .flat_map(|qd| qd.low_n_anchors.keys())
                        .filter_map(|key| key.strip_suffix(&ch_suffix)?.parse().ok())
                        .filter(|&n| n >= min_unpinned_n)
                        .collect();
                    let delta_est = n_base_lp as f64 - self.level(n_base_lp, lp, jp).nu;
                    let branches = [e_plus / freq_scale, (e0 - omega_abs) / freq_scale];
                    for e_ev_phys in branches {
                        let nu_ev = z_net_f / (-2.0 * e_ev_phys).sqrt();
                        let n_guess = (nu_ev + delta_est).round() as isize;
                        candidates.extend(
                            (n_guess.saturating_sub(1)..=n_guess.saturating_add(1))
                                .filter_map(|n| usize::try_from(n).ok())
                                .filter(|&n| n >= min_unpinned_n),
                        );
                    }

                    for n_near in candidates {
                        let level = self.level(n_near, lp, jp);
                        if !level.method.starts_with("calibrated_") {
                            continue;
                        }
                        let e_cat = level.energy_au;
                        let det_known = branches
                            .iter()
                            .map(|&e| (e - e_cat).abs())
                            .fold(f64::INFINITY, f64::min);
                        if det_known < 1.0e-13 {
                            Method::extend(&mut guard_methods, level.methods);
                            return Some(LowNSternheimerOut::unresolved_pole(
                                alpha_core,
                                guard_methods,
                            ));
                        }
                        // The band extends half an offset beyond the model pole, which
                        // itself lies at most 0.45 local spacings from the catalog energy.
                        let gap = z2 / level.nu.max(1.0).powi(3);
                        let window = 0.45 * gap;
                        let reach = 1.5 * window;
                        if det_known > reach {
                            continue;
                        }
                        Method::extend(&mut guard_methods, level.methods);
                        min_detuning_au = min_detuning_au.min(det_known * freq_scale);
                        let e_near_mu = e_cat * freq_scale;
                        let lo_mu = e_near_mu - window * freq_scale;
                        let hi_mu = (e_near_mu + window * freq_scale).min(-1.0e-4 * z2);
                        // Defer band errors so exact poles in other levels or channels
                        // retain precedence. Report the closest rejected detuning.
                        let mut reject = |det: f64, reason: &str| {
                            if model_band_reject.as_ref().is_none_or(|(d, _)| det < *d) {
                                let cav = format!(
                                    "detuning {det:.2e} Ha from uncalibrated {n_near}{ch_suffix}{reason}"
                                );
                                model_band_reject = Some((det, cav));
                            }
                        };
                        let Some((em, strength)) = find_bloch_model_pole_near(
                            h_base_ch,
                            n_in,
                            w_b,
                            m_b,
                            kap_r,
                            lp,
                            r_ext,
                            ad_out,
                            aq_out,
                            z_net_f,
                            e_near_mu,
                            lo_mu,
                            hi_mu,
                            gap * freq_scale,
                            &rhs_ext,
                        ) else {
                            reject(det_known, ": open-boundary model pole could not be established within +-0.45 level spacing");
                            continue;
                        };
                        let e_model = em / freq_scale;
                        let offset = (e_model - e_cat).abs();
                        let band_lo = e_cat.min(e_model) - 0.5 * offset;
                        let band_hi = e_cat.max(e_model) + 0.5 * offset;
                        if let Some(det) = branches
                            .into_iter()
                            .filter(|e| (band_lo..=band_hi).contains(e))
                            .map(|e| (e - e_cat).abs())
                            .min_by(f64::total_cmp)
                        {
                            reject(det, &format!(" lies within model-vs-catalog pole-shift band ({offset:.2e} Ha)"));
                            continue;
                        }
                        // A shift of this pole affects both denominators coherently, even
                        // if only one lies near the pole. The total resolvent norm would
                        // attribute every other level's response to this shift as well.
                        let derivative = branches
                            .into_iter()
                            .map(|e| strength / (em - e * freq_scale).powi(2))
                            .sum::<f64>();
                        let u = c_scalar * pol_scale * derivative * (em - e_near_mu).abs();
                        model_pole_unc_sq += u * u;
                    }
                }

                let dot_p = crate::linalg::dot(rhs_ext.as_ref(), x_p.as_ref());
                let dot_m = crate::linalg::dot(rhs_ext.as_ref(), x_m.as_ref());
                if !dot_p.is_finite()
                    || !dot_m.is_finite()
                    || !d_dot_p_de.is_finite()
                    || !d_dot_m_de.is_finite()
                {
                    return Some(LowNSternheimerOut::unresolved_pole(alpha_core, guard_methods));
                }

                let ch_s = c_scalar * (dot_p + dot_m);
                alpha_val += ch_s;
                let scale_p = if det_p.is_finite() {
                    dot_p.abs().max(d_dot_p_de * det_p)
                } else {
                    dot_p.abs()
                };
                let scale_m = if det_m.is_finite() {
                    dot_m.abs().max(d_dot_m_de * det_m)
                } else {
                    dot_m.abs()
                };
                cancel_scale += c_scalar * (scale_p + scale_m);
                let ch_sens_mu = c_scalar * (d_dot_p_de + d_dot_m_de);
                pole_sensitivity += ch_sens_mu;
                d_alpha_de0 += ch_sens_mu;
                if let Some(ref dr) = drhs_in {
                    let mut d_dot = 0.0;
                    for i in 0..n_grid {
                        d_dot += dr[i] * (x_p[i] + x_m[i]);
                    }
                    if n_in > n_grid {
                        if let Some(ref dpsi0) = dpsi0_dlam {
                            let cl = fugu_core::angular::ck_j(lp, jp, l, j, 1);
                            for i in n_grid..n_in {
                                let ri = grid_ext.r[i];
                                let dv_tail = dv_last_in * (r_last_in / ri).powi(2);
                                let dr_i = cl * (ri + dv_tail) * dpsi0[i];
                                d_dot += dr_i * (x_p[i] + x_m[i]);
                            }
                        }
                    }
                    d_alpha_dlam0 += 2.0 * c_scalar * d_dot;
                }
                if let Some(d_avg) = shared_doublet_den {
                    if let Some((_, dh_dlam, r1_sum)) =
                        self.channel_dh_dlam_expectation(lp, jp, &x_p, &x_m)
                    {
                        shared_delta += c_scalar * dh_dlam / d_avg;
                        let j_idx = usize::from((jp - j_hi).abs() < 1.0e-9);
                        rank1_by_j[j_idx] = c_scalar * r1_sum;
                    }
                } else if self.channel_uses_calibrated_target(lp, jp) {
                    let n_ch = self.data.n_base(lp);
                    let lv_ch = self.level(n_ch, lp, jp);
                    let u_ch = crate::uncertainty::alkali_level_unc(&self.data, &lv_ch);
                    let sigma_e_ch_ha = u_ch.binding_energy_cm_unc / HA_TO_CM;
                    // Exact Hellmann-Feynman derivative `|d(alpha_ch) / d(e_target_phys)|` through
                    // the calibrated operator `H_{lp,jp}(e_target)` (not a rigid channel shift),
                    // preventing higher radial resonances from inheriting lowest-level error.
                    let cal_sum = self.channel_cal_expectation_single(lp, jp, &x_p, &x_m);
                    let ch_cal_sens_phys = c_scalar * cal_sum.abs() * pol_scale * freq_scale;
                    let ch_cal_unc = ch_cal_sens_phys * sigma_e_ch_ha;
                    let lbl_ch = format!("{}{}{}/2", n_ch, l_letter(lp), (2.0 * jp).round() as i32);
                    cal_sensitivities.push((lbl_ch.clone(), ch_cal_sens_phys));
                    cal_energy_unc_sq += ch_cal_unc * ch_cal_unc;
                    if let Some(cav) = u_ch.caveat {
                        cal_caveats
                            .push((ch_cal_unc, format!("{lbl_ch} calibration target: {cav}")));
                    }
                }
                if omega_abs > 0.0 {
                    alpha_vec += 0.5 * c_vec * (dot_p - dot_m);
                }
                if j >= 1.0 {
                    alpha_ten += 0.5 * c_ten * (dot_p + dot_m);
                }
            }

            if shared_doublet_den.is_some() {
                let n_ch = self.data.n_base(lp);
                for (j_idx, jt) in [(0usize, j_lo), (1usize, j_hi)] {
                    let w_t = (2.0 * jt + 1.0) / ((4 * lp + 2) as f64);
                    let ch_cal_sens_phys =
                        (w_t * shared_delta + rank1_by_j[j_idx]).abs() * pol_scale * freq_scale;
                    let lv_ch = self.level(n_ch, lp, jt);
                    let u_ch = crate::uncertainty::alkali_level_unc(&self.data, &lv_ch);
                    let sigma_e_ch_ha = u_ch.binding_energy_cm_unc / HA_TO_CM;
                    let ch_cal_unc = ch_cal_sens_phys * sigma_e_ch_ha;
                    let lbl_ch = format!("{}{}{}/2", n_ch, l_letter(lp), (2.0 * jt).round() as i32);
                    cal_sensitivities.push((lbl_ch.clone(), ch_cal_sens_phys));
                    cal_energy_unc_sq += ch_cal_unc * ch_cal_unc;
                    if let Some(cav) = u_ch.caveat {
                        cal_caveats
                            .push((ch_cal_unc, format!("{lbl_ch} calibration target: {cav}")));
                    }
                }
            }
        }

        if let Some((det_band, cav_band)) = model_band_reject {
            return Some(LowNSternheimerOut::unresolved_model_pole_band(
                alpha_core,
                det_band,
                cav_band,
                guard_methods,
            ));
        }

        alpha_vec *= sign_w;

        // Exact reduced-mass coordinate+energy scaling `(m_e / mu)^3` for bare-nucleus excited
        // states (dipole scales as `m_e / mu`, energy as `mu / m_e`), eliminating the 0.1635%
        // finite-mass discrepancy on 1H excited polarizabilities.
        // Convert detuning (`1 / freq_scale`) and sensitivity (`pol_scale * freq_scale`) back to
        // physical Hartree units so diagnostics match physical-frequency derivatives (`mu_scale^4`
        // for bare excited hydrogen and `mu_scale` for multi-electron atoms).
        if !is_ground && is_bare {
            alpha_val *= pol_scale;
            alpha_vec *= pol_scale;
            alpha_ten *= pol_scale;
            cancel_scale *= pol_scale;
        }
        let min_detuning_phys =
            (min_detuning_au / freq_scale).is_finite().then_some(min_detuning_au / freq_scale);
        let pole_sens_phys = pole_sensitivity * pol_scale * freq_scale;
        // Propagate calibrated initial-state energy uncertainties coherently across all dipole
        // channels, including BOTH the resolvent energy derivative `d alpha / d E_0` and the
        // first-order initial-eigenvector response `(d alpha / d lam_0) * (d lam_0 / d e_t)`
        // (including the shared-doublet spin-orbit partner `j_other` when `l == 1, 2` shares `lam_l`).
        if let Some(d_avg) = init_shared_den {
            let j_lo0 = l as f64 - 0.5;
            let j_hi0 = l as f64 + 0.5;
            for jt in [j_lo0, j_hi0] {
                let w_t = (2.0 * jt + 1.0) / ((4 * l + 2) as f64);
                let is_init = (jt - j).abs() < 1.0e-9;
                let sens_t =
                    (if is_init { d_alpha_de0 } else { 0.0 } + (w_t / d_avg) * d_alpha_dlam0).abs()
                        * pol_scale
                        * freq_scale;
                let lv_t = self.level(n, l, jt);
                let u_t = crate::uncertainty::alkali_level_unc(&self.data, &lv_t);
                let sigma_t_ha = u_t.binding_energy_cm_unc / HA_TO_CM;
                let unc_t = sens_t * sigma_t_ha;
                let lbl_t = format!("{}{}{}/2", n, l_letter(l), (2.0 * jt).round() as i32);
                cal_sensitivities.push((lbl_t.clone(), sens_t));
                cal_energy_unc_sq += unc_t * unc_t;
                if let Some(cav) = u_t.caveat {
                    cal_caveats.push((unc_t, format!("{lbl_t} calibration target: {cav}")));
                }
            }
        } else if self.channel_uses_calibrated_target(l, j) {
            let d_lam_de0 = if dpsi0_dlam.is_some() {
                self.channel_brueckner_terms(l, j, None)
                    .map(|(den_0, _, _)| 1.0 / den_0)
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            let sens_0 = (d_alpha_de0 + d_lam_de0 * d_alpha_dlam0).abs() * pol_scale * freq_scale;
            let lv0 = self.level(n, l, j);
            let u0 = crate::uncertainty::alkali_level_unc(&self.data, &lv0);
            let sigma_e0_ha = u0.binding_energy_cm_unc / HA_TO_CM;
            let e0_cal_unc = sens_0 * sigma_e0_ha;
            let lbl0 = format!("{}{}{}/2", n, l_letter(l), (2.0 * j).round() as i32);
            cal_sensitivities.push((lbl0.clone(), sens_0));
            cal_energy_unc_sq += e0_cal_unc * e0_cal_unc;
            if let Some(cav0) = u0.caveat {
                cal_caveats.push((e0_cal_unc, format!("{lbl0} calibration target: {cav0}")));
            }
        }
        let cal_unc = cal_energy_unc_sq.sqrt();
        let model_pole_unc = model_pole_unc_sq.sqrt();
        let total_scalar = alpha_val + alpha_core;
        let resp_scale = total_scalar.abs().max(cancel_scale);
        let kept_caveats: Vec<String> = cal_caveats
            .into_iter()
            .filter(|(u, _)| *u > 1.0e-4 * resp_scale.max(1.0))
            .map(|(_, c)| c)
            .collect();
        let cal_caveat = (!kept_caveats.is_empty()).then(|| kept_caveats.join("; "));

        Some(LowNSternheimerOut {
            alpha_scalar: total_scalar,
            alpha_vector: alpha_vec,
            alpha_tensor: alpha_ten,
            alpha_core,
            cancel_scale,
            min_detuning_au: min_detuning_phys,
            pole_sensitivity_au_per_ha: pole_sens_phys.is_finite().then_some(pole_sens_phys),
            calibration_energy_unc_au: (cal_unc > 0.0 && cal_unc.is_finite()).then_some(cal_unc),
            model_pole_unc_au: (model_pole_unc > 0.0 && model_pole_unc.is_finite())
                .then_some(model_pole_unc),
            calibration_energy_caveat: cal_caveat,
            is_model_pole_band: false,
            guard_methods,
            cal_sensitivities,
        })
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
        if let Some(out) = self.low_n_dynamic_pol_full_with_rpa(
            n_s, 0, 0.5, omega_au, de_hfs_au, alpha_core, dv_rpa, rpa_u,
        ) {
            (out.alpha_scalar, out.alpha_vector, out.alpha_core)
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
            let n_core_p = self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap).count();
            for m_core in 0..n_core_p {
                let phi_c = crate::linalg::mat_col_as_slice(v_p, m_core);
                let mut dot = 0.0;
                for i in 0..n_grid {
                    dot += phi_c[i] * rhs_proj[i];
                }
                for i in 0..n_grid {
                    rhs_proj[i] -= dot * phi_c[i];
                }
            }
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
            // using the exact occupied `low_spec` core eigenpairs (consistent with real-axis Sternheimer).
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
                for m_core in 0..n_core_p {
                    let de = e0 - ev_p[m_core];
                    let denom = de * de + xi2;
                    if denom <= 1.0e-12 {
                        continue;
                    }
                    let phi_c = crate::linalg::mat_col_as_slice(v_p, m_core);
                    let mut db = 0.0;
                    let mut dr = 0.0;
                    for i in 0..n_grid {
                        db += phi_c[i] * d_bare_vec[i];
                        dr += phi_c[i] * d_rpa_vec[i];
                    }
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
    ) -> Option<LowNSternheimerOut> {
        // Check cavity and threshold eligibility BEFORE solving dynamic core RPA.
        let (_, e0, omega_use, _, z2) =
            self.low_n_sternheimer_state(n, l, j, omega_au, de_hfs_au)?;
        let omega_abs = omega_use.abs();
        if !omega_abs.is_finite() || e0 + omega_abs >= -1.0e-4 * z2 {
            return Some(LowNSternheimerOut::unresolved_threshold(self.core.alpha_d_rpa_0));
        }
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
                omega_au.abs(),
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
        if let Some(out) = self.low_n_dynamic_pol_full_au(n_s, 0, 0.5, omega_au, de_hfs_au) {
            (out.alpha_scalar, out.alpha_vector, out.alpha_core)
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
            let n_core_p = self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap).count();
            let (ev_p, v_p) = &self.low_spec[&(1, kap)];
            for m_core in 0..n_core_p {
                let de = e_v - ev_p[m_core];
                let denom = de * de - omega_au * omega_au;
                if denom.abs() < 1.0e-12 {
                    continue;
                }
                let phi_c = crate::linalg::mat_col_as_slice(v_p, m_core);
                let mut db = 0.0;
                let mut dr = 0.0;
                for i in 0..n_grid {
                    db += phi_c[i] * d_bare_vec[i];
                    dr += phi_c[i] * d_rpa_vec[i];
                }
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
        let state = StateSpec {
            n: self.data.n_base(0),
            l: 0,
            s: 0.5,
            j: 0.5,
            f: f_opt,
            nu_target: None,
            odd_parity: false,
        };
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

        let span = w_hi - w_lo;
        if !span.is_finite() || span <= 0.0 {
            bail!("no distinct D1 and D2 lines for tune-out of {}", self.data.species);
        }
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
        let mut eval_g = |w: f64| -> Result<(f64, f64, f64)> {
            let (a_core, _, dv_rpa, rpa_u) = rpa_ws.solve_omega(w, Some(&last_u));
            let (alpha, _) = self.ground_dynamic_pol_with_rpa(w, de_hfs, a_core, &dv_rpa, &rpa_u);
            let g = alpha * ((w - w_lo) * (w_hi - w) / span2);
            if !alpha.is_finite() || !g.is_finite() || !a_core.is_finite() {
                bail!(
                    "tune-out bracket contains an unresolved resonance for {} at omega={w} Ha",
                    self.data.species
                );
            }
            last_u = rpa_u;
            Ok((alpha, g, a_core))
        };
        let (_, mut ga, _) = eval_g(a)?;
        let (_, mut gb, _) = eval_g(b)?;
        if ga * gb > 0.0 {
            bail!(
                "failed to bracket tune-out wavelength for {} between D1 and D2",
                self.data.species
            );
        }
        let mut root_core = None;
        let mut side = 0i32;
        let tol_w = (1.0e-9 * span).min(1.0e-12);
        for _ in 0..64 {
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
            let (alpha_m, gm, ac) = eval_g(m)?;
            if alpha_m.abs() < 1.0e-8 {
                a = m;
                b = m;
                root_core = Some(ac);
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
        let a_core = match root_core {
            Some(ac) => ac,
            None if b - a <= tol_w => eval_g(w_to)?.2,
            None => bail!("tune-out search did not converge for {}", self.data.species),
        };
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
    /// The lowest S and P shells use continuum Sternheimer response with RPA.
    /// With an occupied core, D states would need F intermediates beyond the
    /// nonlocal S/P/D correlation model. Those states retain the sum over
    /// states, as do higher shells. See [`Self::sternheimer_polarizability`]
    /// for the experimental D response with a local F-channel potential.
    pub fn polarizability(
        &self,
        n: usize,
        l: usize,
        j: f64,
        f_opt: Option<f64>,
        wavelength_nm: f64,
    ) -> PolarizabilityResult {
        if l < 2 || self.core.orbitals.is_empty() {
            if let Some(pol) = self.sternheimer_polarizability(n, l, j, f_opt, wavelength_nm) {
                return pol;
            }
        }
        let omega_au =
            if wavelength_nm > 0.0 { wavelength_nm_to_omega_au(wavelength_nm) } else { 0.0 };
        let j2 = (2.0 * j).round() as i32;
        let lbl = format!("{}{}{}/2", n, l_letter(l), j2);
        let de_hfs =
            if l == 0 && n == self.data.n_base(0) { self.ground_hfs_shift_au(f_opt) } else { 0.0 };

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
            cancellation_scale_au: alpha_scalar.abs(),
            min_pole_detuning_au: None,
            pole_sensitivity_au_per_ha: None,
            calibration_energy_unc_au: None,
            model_pole_unc_au: None,
            calibration_energy_caveat: None,
            methods,
            method: method.to_string(),
        }
    }

    /// Evaluate the continuum FE-DVR response of the lowest S, P or D shell.
    ///
    /// For D states with an occupied core, the F channels use a local
    /// polarization potential. Their model discrepancy is unquantified.
    /// Returns `None` outside the supported manifold. Check the returned
    /// [`PolarizabilityResult::check_finite`] before using a value near a
    /// resonance or ionization threshold.
    pub fn sternheimer_polarizability(
        &self,
        n: usize,
        l: usize,
        j: f64,
        f_opt: Option<f64>,
        wavelength_nm: f64,
    ) -> Option<PolarizabilityResult> {
        if l > 2 || n != self.data.n_base(l) {
            return None;
        }
        let omega_au =
            if wavelength_nm > 0.0 { wavelength_nm_to_omega_au(wavelength_nm) } else { 0.0 };
        let j2 = (2.0 * j).round() as i32;
        let lbl = format!("{}{}{}/2", n, l_letter(l), j2);
        let de_hfs =
            if l == 0 && n == self.data.n_base(0) { self.ground_hfs_shift_au(f_opt) } else { 0.0 };

        let out = self.low_n_dynamic_pol_full_au(n, l, j, omega_au, de_hfs)?;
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
        Method::extend(&mut methods, out.guard_methods);
        Method::extend(&mut methods, [Method::SternheimerRpa]);
        let method = if out.is_model_pole_band {
            "sternheimer_rpa_unresolved_model_pole_band"
        } else if out.alpha_scalar.is_nan() {
            "sternheimer_rpa_unresolved_threshold"
        } else if out.alpha_scalar.is_infinite() {
            "sternheimer_rpa_unresolved_pole"
        } else if l == 0 {
            if self.core.orbitals.is_empty() && !self.uses_nonrel_coulomb() {
                "sternheimer_rpa_continuum_zora"
            } else {
                "sternheimer_rpa_continuum"
            }
        } else if self.uses_nonrel_coulomb() {
            "sternheimer_rpa_continuum_hydrogenic_excited"
        } else if self.core.orbitals.is_empty() {
            "sternheimer_rpa_continuum_zora_excited"
        } else {
            "sternheimer_rpa_continuum_excited"
        };
        Some(PolarizabilityResult {
            species: self.data.species.clone(),
            state: lbl,
            wavelength_nm,
            omega_au,
            alpha_scalar_au: out.alpha_scalar,
            alpha_vector_au: out.alpha_vector,
            alpha_tensor_au: out.alpha_tensor,
            alpha_core_au: out.alpha_core,
            cancellation_scale_au: out.cancel_scale,
            min_pole_detuning_au: out.min_detuning_au,
            pole_sensitivity_au_per_ha: out.pole_sensitivity_au_per_ha,
            calibration_energy_unc_au: out.calibration_energy_unc_au,
            model_pole_unc_au: out.model_pole_unc_au,
            calibration_energy_caveat: out.calibration_energy_caveat,
            methods,
            method: method.to_string(),
        })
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
        let base_unc = crate::uncertainty::polarizability_unc(n, &base_pol);
        let base_pole_prox = base_unc.components.as_ref().and_then(|c| c.pole_proximity);
        // Separate valence and core atomic uncertainties so `tweezer_pol_unc` propagates valence
        // through `eta_pond` and core through `f_core` without double-counting core uncertainty.
        let base_core_unc =
            base_unc.alpha_core_au_unc.is_finite().then_some(base_unc.alpha_core_au_unc);
        let base_val_unc = if base_unc.alpha_scalar_au_unc.is_finite() {
            let c_u = base_core_unc.unwrap_or(0.0);
            Some((base_unc.alpha_scalar_au_unc.powi(2) - c_u * c_u).max(0.0).sqrt())
        } else {
            None
        };
        // Suppress point-dipole-only geometry warnings ("need ponderomotive averaging") on the
        // averaged tweezer result while preserving near-pole and model-discrepancy caveats.
        let base_tweezer_caveat =
            base_unc.caveat.filter(|c| !c.contains("need ponderomotive averaging"));
        let lam_um = wavelength_nm * 1.0e-3;
        let z_r_um = std::f64::consts::PI * waist_um * waist_um / lam_um.max(1.0e-9);
        if !base_pol.alpha_scalar_au.is_finite() {
            return TweezerPolarizabilityResult {
                methods: base_pol.methods,
                species: self.data.species.clone(),
                state: base_pol.state,
                mj,
                wavelength_nm,
                waist_um,
                rayleigh_range_um: z_r_um,
                beam,
                point_dipole_alpha_au: base_pol.alpha_scalar_au,
                point_dipole_valence_au_unc: None,
                point_dipole_core_au_unc: base_core_unc,
                point_dipole_pole_proximity: base_pole_prox,
                point_dipole_caveat: base_tweezer_caveat,
                alpha_core_au: base_pol.alpha_core_au,
                eta_pond_center: f64::NAN,
                eta_pond_ring: f64::NAN,
                alpha_eff_center_au: base_pol.alpha_scalar_au,
                alpha_eff_ring_au: base_pol.alpha_scalar_au,
                trap_character: "unresolved".to_string(),
                power_mw,
                shift_center_mhz: None,
                trap_depth_mhz: None,
            };
        }
        let lv = self.level(n, l, j);
        let ad = self.data.alpha_d_core_au.value;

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
            point_dipole_valence_au_unc: base_val_unc,
            point_dipole_core_au_unc: base_core_unc,
            point_dipole_pole_proximity: base_pole_prox,
            point_dipole_caveat: base_tweezer_caveat,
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
