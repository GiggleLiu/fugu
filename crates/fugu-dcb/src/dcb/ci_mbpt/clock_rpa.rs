//! Four-component relativistic divalent clock polarizability, magic wavelength, and MR-RPA.

use super::*;

/// Build the per-orbital Brueckner self-energy derivative renormalization matrix
/// `Z = (I - dSigma_1^(inf)/dE)^{-1/2}` (block-diagonal in Dirac `kappa`, `n_orb x n_orb`).
pub(crate) fn build_brueckner_z_norm(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    ci: &DivalentCiSpace,
) -> Mat<f64> {
    let n_orb = ci.orbs.len();
    let mut z_full = Mat::<f64>::identity(n_orb, n_orb);
    if !ci.cfg.include_sigma1 || df.core_orbitals.is_empty() {
        return z_full;
    }

    let kap_list: Vec<(i32, Vec<usize>)> =
        ci.orbs_by_kap.iter().map(|(&k, v)| (k, v.clone())).collect();
    let delta_e = 0.002_f64;

    let z_blocks: Vec<(Vec<usize>, Mat<f64>)> = kap_list
        .into_par_iter()
        .map(|(kap, ci_ids)| {
            let n_k = ci_ids.len();
            let cs_ids = &eng.cs.virt_by_kap[&kap][..n_k];
            let v0 = cs_ids[0];
            let e_dhf0 = eng.cs.orbs[v0].energy_au;
            let e_ref = ci.orbs[ci_ids[0]].energy_au;
            let fks = eng.compute_state_screening_factors(v0, e_dhf0);
            let lam = ci.cfg.sigma1_scale_by_kappa.get(&kap).copied().unwrap_or(1.0);

            let s_plus = eng.sigma_total_matrix_with_fk(cs_ids, e_ref + delta_e, &fks);
            let s_minus = eng.sigma_total_matrix_with_fk(cs_ids, e_ref - delta_e, &fks);
            let dsig_dhf = Scale(lam / (2.0 * delta_e)) * (&s_plus - &s_minus);

            let mut u_mat = Mat::<f64>::zeros(n_k, n_k);
            for (col, &oid) in ci_ids.iter().enumerate() {
                for (row, &c) in ci.orbs[oid].dhf_coeffs.iter().enumerate() {
                    u_mat[(row, col)] = c;
                }
            }
            let dsig_br =
                crate::linalg::matmul(&crate::linalg::matmul_tr_a(&u_mat, &dsig_dhf), &u_mat);
            let m_mat = crate::linalg::symmetrize(&(Mat::<f64>::identity(n_k, n_k) - &dsig_br));
            let (evals, evecs) = crate::linalg::symmetric_eigen(&m_mat);
            let mut z_sub = Mat::<f64>::zeros(n_k, n_k);
            for k in 0..n_k {
                let s = 1.0 / evals[k].max(0.5).sqrt();
                for i in 0..n_k {
                    let ui = evecs[(i, k)] * s;
                    for j in 0..n_k {
                        z_sub[(i, j)] += ui * evecs[(j, k)];
                    }
                }
            }
            (ci_ids, z_sub)
        })
        .collect();

    for (ci_ids, z_sub) in z_blocks {
        for (i, &gi) in ci_ids.iter().enumerate() {
            for (j, &gj) in ci_ids.iter().enumerate() {
                z_full[(gi, gj)] = z_sub[(i, j)];
            }
        }
    }
    z_full
}

/// Precomputed static core-valence Coulomb potentials `w[r] * Y^k(core_b, val_v; r)` and
/// E1 pair metadata so evaluating the exact 4c RPA-dressed dipole matrix `D_1(omega)` at any
/// frequency `omega` executes zero `coulomb_potential_l` calls (bit-for-bit parity with
/// `Rpa4cSolution::reduced_matrix_element`, ~40x faster across `brentq` sweeps).
pub(crate) struct Rpa4cValenceDipoleCache {
    n_orb: usize,
    /// `(a, b, c_l, bare_val, w_c_l_rho_ab)` for all E1-allowed upper-triangle valence pairs.
    pairs: Vec<(usize, usize, f64, f64, Vec<f64>)>,
    /// `w_yk[(b_core, v_val, k)] = w[iq] * Y^k(core_b, val_v; r_iq)` for all allowed `(b, v, k)`.
    w_yk: BTreeMap<(usize, usize, usize), Vec<f64>>,
    k_max_g: usize,
}

impl Rpa4cValenceDipoleCache {
    pub(crate) fn build(df: &DiracFockAtom, spinors: &[DiracSpinor]) -> Self {
        let n_orb = spinors.len();
        let nq = df.grid.n_quad();
        let k_max_g = df.g_w.len() - 1;

        let mut pair_ids = Vec::new();
        for a in 0..n_orb {
            for b in a..n_orb {
                if spinors[a].l.abs_diff(spinors[b].l) == 1
                    && (spinors[a].j - spinors[b].j).abs() <= 1.0 + 1.0e-9
                {
                    let c_l = ck_j(spinors[a].l, spinors[a].j, spinors[b].l, spinors[b].j, 1);
                    if c_l.abs() >= 1.0e-14 {
                        pair_ids.push((a, b, c_l));
                    }
                }
            }
        }
        let pairs: Vec<(usize, usize, f64, f64, Vec<f64>)> = pair_ids
            .into_par_iter()
            .map(|(a, b, c_l)| {
                let va = &spinors[a];
                let vb = &spinors[b];
                let mut bare = 0.0;
                let mut wrho = vec![0.0; nq];
                for (iq, dst) in wrho.iter_mut().enumerate() {
                    let w_cl_rho =
                        df.grid.w[iq] * c_l * (va.p[iq] * vb.p[iq] + va.q[iq] * vb.q[iq]);
                    *dst = w_cl_rho;
                    bare += w_cl_rho * df.grid.r[iq];
                }
                (a, b, c_l, bare, wrho)
            })
            .collect();

        // Precompute `w * Y^k(core_b, val_v)` across all `(b, v, k)` in parallel
        let mut bv_jobs = Vec::new();
        for (b, ob) in df.core_orbitals.iter().enumerate() {
            for (v, ov) in spinors.iter().enumerate() {
                let k_lo = ob.l.abs_diff(ov.l);
                let k_hi = (ob.l + ov.l).min(k_max_g);
                if k_lo <= k_hi {
                    bv_jobs.push((b, v, k_lo, k_hi));
                }
            }
        }
        let yk_entries: Vec<((usize, usize, usize), Vec<f64>)> = bv_jobs
            .into_par_iter()
            .flat_map_iter(|(b, v, k_lo, k_hi)| {
                let ob = &df.core_orbitals[b];
                let ov = &spinors[v];
                let prod: Vec<f64> =
                    (0..nq).map(|iq| ob.p[iq] * ov.p[iq] + ob.q[iq] * ov.q[iq]).collect();
                let mut out = Vec::new();
                for k in k_lo..=k_hi {
                    if !(ob.l + ov.l + k).is_multiple_of(2) {
                        continue;
                    }
                    let mut yk = df.grid.coulomb_potential_l(k, &prod);
                    for (dst, &w) in yk.iter_mut().zip(df.grid.w.iter()) {
                        *dst *= w;
                    }
                    out.push(((b, v, k), yk));
                }
                out
            })
            .collect();
        let w_yk: BTreeMap<(usize, usize, usize), Vec<f64>> = yk_entries.into_iter().collect();

        Self { n_orb, pairs, w_yk, k_max_g }
    }

    /// Evaluate the exact 4c RPA-screened single-particle reduced E1 dipole matrix `D_1(omega)`.
    pub(crate) fn build_dipole_matrix(
        &self,
        df: &DiracFockAtom,
        rpa: &Rpa4cSolution,
        spinors: &[DiracSpinor],
        z_norm: Option<&Mat<f64>>,
    ) -> Mat<f64> {
        let nq = df.grid.n_quad();
        let vals: Vec<(usize, usize, f64)> = self
            .pairs
            .par_iter()
            .map(|(a, b, _c_l, bare, wrho)| {
                let v1 = &spinors[*a];
                let v2 = &spinors[*b];
                let mut total =
                    *bare + wrho.iter().zip(rpa.dv_dir.iter()).map(|(&x, &y)| x * y).sum::<f64>();
                for ch in &rpa.channels {
                    let ob = &df.core_orbitals[ch.core_idx];
                    // X block: uses static `w_yk[(ch.core_idx, b, k)]` dotted with `rho(v1, ch.u)`
                    let kx_lo = v1.l.abs_diff(ch.lp).max(v2.l.abs_diff(ob.l));
                    let kx_hi = (v1.l + ch.lp).min(v2.l + ob.l).min(self.k_max_g);
                    let mut x_acc_vec: Option<Vec<f64>> = None;
                    for k in kx_lo..=kx_hi {
                        if !(v1.l + ch.lp + k).is_multiple_of(2)
                            || !(v2.l + ob.l + k).is_multiple_of(2)
                        {
                            continue;
                        }
                        let w6 = wigner6j(v1.j, 1.0, v2.j, ob.j, k as f64, ch.jp);
                        if w6 == 0.0 {
                            continue;
                        }
                        let p_int = (ch.jp + ob.j + (k + 1) as f64).round() as i32;
                        let ph = if p_int.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        let coef = ph
                            * w6
                            * ck_j(v1.l, v1.j, ch.lp, ch.jp, k)
                            * ck_j(ob.l, ob.j, v2.l, v2.j, k);
                        if coef.abs() < 1.0e-15 {
                            continue;
                        }
                        if let Some(wyk) = self.w_yk.get(&(ch.core_idx, *b, k)) {
                            let acc = x_acc_vec.get_or_insert_with(|| vec![0.0; nq]);
                            for (dst, &val) in acc.iter_mut().zip(wyk.iter()) {
                                *dst += coef * val;
                            }
                        }
                    }
                    if let Some(wyk_sum) = x_acc_vec {
                        let mut acc = 0.0;
                        for (iq, &ws) in wyk_sum.iter().enumerate() {
                            acc += (v1.p[iq] * ch.u_p[iq] + v1.q[iq] * ch.u_q[iq]) * ws;
                        }
                        total -= acc;
                    }

                    // Y block: by symmetry of `G_k`, uses static `w_yk[(ch.core_idx, a, k)]` dotted with `rho(v2, ch.u)`
                    let ky_lo = v1.l.abs_diff(ob.l).max(v2.l.abs_diff(ch.lp));
                    let ky_hi = (v1.l + ob.l).min(v2.l + ch.lp).min(self.k_max_g);
                    let mut y_acc_vec: Option<Vec<f64>> = None;
                    for k in ky_lo..=ky_hi {
                        if !(v1.l + ob.l + k).is_multiple_of(2)
                            || !(v2.l + ch.lp + k).is_multiple_of(2)
                        {
                            continue;
                        }
                        let w6 = wigner6j(v1.j, 1.0, v2.j, ch.jp, k as f64, ob.j);
                        if w6 == 0.0 {
                            continue;
                        }
                        let ph = if (k + 2).is_multiple_of(2) { 1.0 } else { -1.0 };
                        let coef = ph
                            * w6
                            * ck_j(v1.l, v1.j, ob.l, ob.j, k)
                            * ck_j(ch.lp, ch.jp, v2.l, v2.j, k);
                        if coef.abs() < 1.0e-15 {
                            continue;
                        }
                        if let Some(wyk) = self.w_yk.get(&(ch.core_idx, *a, k)) {
                            let acc = y_acc_vec.get_or_insert_with(|| vec![0.0; nq]);
                            for (dst, &val) in acc.iter_mut().zip(wyk.iter()) {
                                *dst += coef * val;
                            }
                        }
                    }
                    if let Some(wyk_sum) = y_acc_vec {
                        let mut acc = 0.0;
                        for (iq, &ws) in wyk_sum.iter().enumerate() {
                            acc += (v2.p[iq] * ch.u_p[iq] + v2.q[iq] * ch.u_q[iq]) * ws;
                        }
                        total -= acc;
                    }
                }
                (*a, *b, total)
            })
            .collect();

        let mut d1 = Mat::<f64>::zeros(self.n_orb, self.n_orb);
        for (a, b, val) in vals {
            d1[(a, b)] = val;
            if a != b {
                d1[(b, a)] = phase_f(spinors[a].j - spinors[b].j) * val;
            }
        }
        if let Some(z) = z_norm {
            crate::linalg::matmul(&crate::linalg::matmul(z, &d1), z)
        } else {
            d1
        }
    }
}

/// Build the exact 4-component RPA-screened single-particle reduced E1 dipole matrix
/// `D_1(omega)[a, b] = <a || d_RPA(omega) || b>` on `spinors` (`n_orb x n_orb`), optionally
/// applying Brueckner derivative normalization `Z * D_1 * Z`.
#[cfg(test)]
pub(super) fn build_4c_dipole_matrix(
    df: &DiracFockAtom,
    rpa: &Rpa4cSolution,
    spinors: &[DiracSpinor],
    z_norm: Option<&Mat<f64>>,
) -> Mat<f64> {
    let n_orb = spinors.len();
    let mut pairs = Vec::new();
    for a in 0..n_orb {
        for b in a..n_orb {
            if spinors[a].l.abs_diff(spinors[b].l) == 1
                && (spinors[a].j - spinors[b].j).abs() <= 1.0 + 1.0e-9
            {
                pairs.push((a, b));
            }
        }
    }
    let vals: Vec<(usize, usize, f64)> = pairs
        .into_par_iter()
        .map(|(a, b)| (a, b, rpa.reduced_matrix_element(df, &spinors[a], &spinors[b])))
        .collect();

    let mut d1 = Mat::<f64>::zeros(n_orb, n_orb);
    for (a, b, val) in vals {
        d1[(a, b)] = val;
        if a != b {
            d1[(b, a)] = phase_f(spinors[a].j - spinors[b].j) * val;
        }
    }
    if let Some(z) = z_norm {
        crate::linalg::matmul(&crate::linalg::matmul(z, &d1), z)
    } else {
        d1
    }
}

/// Exact two-electron reduced E1 dipole vector `<Phi_f(J=1) || D^{(1)} || Psi_i(J=0)>`
/// (matching `ci_rpa.rs` and verified to `< 1e-13` against bitmask Fock-space oracle).
pub(crate) fn build_two_elec_dipole_vec_4c(
    orbs: &[CiValenceOrbital],
    csfs_f: &[(usize, usize)],
    csfs_i: &[(usize, usize)],
    psi_i: &Col<f64>,
    d1: &Mat<f64>,
) -> Col<f64> {
    let n_orbs = orbs.len();
    let sq3 = 3.0_f64.sqrt();
    let mut by_orb_i: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_orbs];
    for (idx_i, &(c, d)) in csfs_i.iter().enumerate() {
        let ei = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let ci_amp = psi_i[idx_i] * ei;
        if ci_amp.abs() < 1.0e-14 {
            continue;
        }
        let ex_i = -phase_f(orbs[c].j + orbs[d].j);
        by_orb_i[d].push((c, ci_amp));
        by_orb_i[c].push((d, ex_i * ci_amp));
    }

    let mut out = Col::<f64>::zeros(csfs_f.len());
    for (idx_f, &(a, b)) in csfs_f.iter().enumerate() {
        let ef = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let ja = orbs[a].j;
        let jb = orbs[b].j;
        let ex_f = -phase_f(ja + jb - 1.0);
        let mut acc = 0.0;
        for &(c_act, amp) in &by_orb_i[b] {
            let d_ac = d1[(a, c_act)];
            if d_ac != 0.0 {
                let w6 = wigner6j(ja, 1.0, jb, 0.0, orbs[c_act].j, 1.0);
                if w6 != 0.0 {
                    acc += amp * phase_f(ja + jb + 1.0) * sq3 * w6 * d_ac;
                }
            }
        }
        for &(c_act, amp) in &by_orb_i[a] {
            let d_bc = d1[(b, c_act)];
            if d_bc != 0.0 {
                let w6 = wigner6j(jb, 1.0, ja, 0.0, orbs[c_act].j, 1.0);
                if w6 != 0.0 {
                    acc += ex_f * amp * phase_f(jb + ja + 1.0) * sq3 * w6 * d_bc;
                }
            }
        }
        out[idx_f] = ef * acc;
    }
    out
}

/// Build the extended `J = 1^-` reduced dipole vector `[2v | 3p1h]` from a `J = 0^+` state `psi_1s0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_extended_1o_dipole_vec_4c(
    df: &DiracFockAtom,
    rpa: &Rpa4cSolution,
    ci: &DivalentCiSpace,
    spinors: &[DiracSpinor],
    csfs_1o_2v: &[(usize, usize)],
    csfs_1o_3p1h: &[OpenCore3p1hCsf],
    csfs_0e: &[(usize, usize)],
    psi_1s0: &Col<f64>,
    d1: &Mat<f64>,
) -> Col<f64> {
    let v_2v = build_two_elec_dipole_vec_4c(&ci.orbs, csfs_1o_2v, csfs_0e, psi_1s0, d1);
    let n_2v = csfs_1o_2v.len();
    let n_3p = csfs_1o_3p1h.len();
    let mut out = Col::<f64>::zeros(n_2v + n_3p);
    for i in 0..n_2v {
        out[i] = v_2v[i];
    }
    if n_3p == 0 {
        return out;
    }
    // The action on a core spinor depends only on the target kappa. Each
    // spectator and radial excitation of that channel shares the result.
    let channels: std::collections::BTreeSet<_> =
        csfs_1o_3p1h.iter().map(|csf| (csf.core_df_idx, spinors[csf.p_ci_idx].kappa)).collect();
    let core_dipoles: BTreeMap<_, _> = channels
        .into_par_iter()
        .map(|(c, kappa)| {
            let eff = rpa.apply_to_spinor(
                df,
                l_from_kappa(kappa),
                j_from_kappa(kappa),
                &df.core_orbitals[c],
            );
            ((c, kappa), eff)
        })
        .collect();
    // Either D excites c to p on top of v², or it excites c to v on
    // (v,p)₀. In the latter contraction both initial and final pair
    // coefficients enter, giving -sqrt(2)/(2j_v+1).
    let d_pc: Vec<f64> = csfs_1o_3p1h
        .par_iter()
        .map(|csf| {
            let v = csf.spec_pair_orb_id;
            let p = csf.p_ci_idx;
            let (eff_p, eff_q) = &core_dipoles[&(csf.core_df_idx, spinors[p].kappa)];
            let dipole = |orb: &DiracSpinor| -> f64 {
                (0..df.grid.n_quad())
                    .map(|i| df.grid.w[i] * (orb.p[i] * eff_p[i] + orb.q[i] * eff_q[i]))
                    .sum()
            };
            let c_vv = csfs_0e.binary_search(&(v, v)).map(|i| psi_1s0[i]).unwrap_or(0.0);
            let mut val = c_vv * dipole(&spinors[p]);
            if spinors[p].kappa == spinors[v].kappa {
                if let Ok(i) = csfs_0e.binary_search(&(v.min(p), v.max(p))) {
                    val -= psi_1s0[i] * 2.0_f64.sqrt() / (2.0 * ci.orbs[v].j + 1.0)
                        * dipole(&spinors[v]);
                }
            }
            val
        })
        .collect();
    for (i, d_val) in d_pc.into_iter().enumerate() {
        out[n_2v + i] = d_val;
    }
    out
}

/// Build the extended `J = 1^+` reduced dipole vector `[2v | 4p1h]` from a `J = 0^-` (`^3P_0`)
/// state `psi_3p0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_extended_1e_dipole_vec_4c(
    df: &DiracFockAtom,
    rpa: &Rpa4cSolution,
    ci: &DivalentCiSpace,
    spinors: &[DiracSpinor],
    csfs_1e_2v: &[(usize, usize)],
    csfs_1e_4p1h: &[OpenCore3p1hCsf],
    csfs_0o: &[(usize, usize)],
    psi_3p0: &Col<f64>,
    d1: &Mat<f64>,
    s_id: usize,
    p0_id: usize,
) -> Col<f64> {
    let v_2v = build_two_elec_dipole_vec_4c(&ci.orbs, csfs_1e_2v, csfs_0o, psi_3p0, d1);
    let n_2v = csfs_1e_2v.len();
    let n_4p = csfs_1e_4p1h.len();
    let mut out = Col::<f64>::zeros(n_2v + n_4p);
    for i in 0..n_2v {
        out[i] = v_2v[i];
    }
    if n_4p == 0 {
        return out;
    }
    let (s_lo, s_hi) = if s_id < p0_id { (s_id, p0_id) } else { (p0_id, s_id) };
    let c_sp0 = csfs_0o.binary_search(&(s_lo, s_hi)).map(|idx| psi_3p0[idx]).unwrap_or(0.0);
    // Direct core-to-virtual E1 dipole `<(p c^{-1})_{1^-} (s p_0)_{0^-}; 1^+ || D^(1) || Psi_3P0>`:
    //   - From `|(s, p_0) 0^->`: `+C_{s,p0} * <p || d_RPA || c>`
    //   - From `|(s, p) 0^->` (`kappa_p == +1`, `p != p0`): `-0.5 * C_{s,p} * <p_0 || d_RPA || c>`
    //   - From `|(p_0, p) 0^->` (`kappa_p == -1`, `p != s`): `-0.5 * C_{p0,p} * <s || d_RPA || c>`
    let d_pc: Vec<f64> = csfs_1e_4p1h
        .par_iter()
        .map(|csf| {
            let oc = &df.core_orbitals[csf.core_df_idx];
            let op = &spinors[csf.p_ci_idx];
            let mut val = if c_sp0.abs() > 1.0e-14 {
                c_sp0 * rpa.reduced_matrix_element(df, op, oc)
            } else {
                0.0
            };
            if op.kappa == 1 && csf.p_ci_idx != p0_id {
                let (lo, hi) =
                    if s_id < csf.p_ci_idx { (s_id, csf.p_ci_idx) } else { (csf.p_ci_idx, s_id) };
                if let Ok(idx_sp) = csfs_0o.binary_search(&(lo, hi)) {
                    let c_sp = psi_3p0[idx_sp];
                    if c_sp.abs() > 1.0e-14 {
                        val -= 0.5 * c_sp * rpa.reduced_matrix_element(df, &spinors[p0_id], oc);
                    }
                }
            } else if op.kappa == -1 && csf.p_ci_idx != s_id {
                let (lo, hi) = if p0_id < csf.p_ci_idx {
                    (p0_id, csf.p_ci_idx)
                } else {
                    (csf.p_ci_idx, p0_id)
                };
                if let Ok(idx_pp) = csfs_0o.binary_search(&(lo, hi)) {
                    let c_pp = psi_3p0[idx_pp];
                    if c_pp.abs() > 1.0e-14 {
                        val -= 0.5 * c_pp * rpa.reduced_matrix_element(df, &spinors[s_id], oc);
                    }
                }
            }
            val
        })
        .collect();
    for (i, d_val) in d_pc.into_iter().enumerate() {
        out[n_2v + i] = d_val;
    }
    out
}

/// Solution of a multireference Random Phase Approximation (MR-RPA) excitation system
/// `(A + B)(X_k + Y_k) = omega_k (X_k - Y_k)`, `(A - B)(X_k - Y_k) = omega_k (X_k + Y_k)`
/// normalized to `(X_k + Y_k)^T (X_k - Y_k) = 1`.
pub(super) struct MrRpaSolution {
    /// Excitation energies `omega_k` (Hartrees, sorted ascending).
    pub(super) omega_au: Vec<f64>,
    /// Columns `k` are `X_k + Y_k` (`n x n`), giving exact RPA transition dipoles `d^T (X_k + Y_k)`.
    pub(super) x_plus_y: Mat<f64>,
    /// Columns `k` are `X_k - Y_k` (`n x n`), giving exact RPA norm weights `(X_k + Y_k)_i (X_k - Y_k)_i`.
    pub(super) x_minus_y: Mat<f64>,
}

/// Solve the symmetric MR-RPA eigenvalue problem for `(A, B)` via Cholesky + Inverse-SVD:
///   `P = A + B = L_P L_P^T`, `M = A - B = L_M L_M^T`, `K = L_M^{-1} L_P^{-T} = U diag(1/omega) V^T`,
///   `X_k + Y_k = sqrt(omega_k) L_P^{-T} V_k`, `X_k - Y_k = sqrt(omega_k) L_M^{-T} U_k`.
///
/// Putting `1/omega` as the TOP singular values of `K` avoids squaring B-spline condition numbers
/// (`omega_max^2 ~ 10^16`) and delivers full 15-digit accuracy on low-lying excitations and
/// static/dynamic polarizabilities. Falls back cleanly to Tamm-Dancoff (`B = 0`) if `B == 0`
/// or if `A + B` or `A - B` is not strictly positive definite.
pub(super) fn solve_mr_rpa_system(a_mat: &Mat<f64>, b_mat: &Mat<f64>) -> MrRpaSolution {
    let n = a_mat.nrows();
    let mut max_b = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            max_b = max_b.max(b_mat[(i, j)].abs());
        }
    }
    if max_b < 1.0e-15 {
        let (evals, evecs) = crate::linalg::symmetric_eigen(a_mat);
        return MrRpaSolution { omega_au: evals, x_plus_y: evecs.clone(), x_minus_y: evecs };
    }

    let tda_fallback = || {
        let (evals, evecs) = crate::linalg::symmetric_eigen(a_mat);
        MrRpaSolution { omega_au: evals, x_plus_y: evecs.clone(), x_minus_y: evecs }
    };

    let p_mat = crate::linalg::symmetrize(&(a_mat + b_mat));
    let m_mat = crate::linalg::symmetrize(&(a_mat - b_mat));
    let (Some(l_p), Some(l_m)) =
        (crate::linalg::cholesky_lower(&p_mat), crate::linalg::cholesky_lower(&m_mat))
    else {
        return tda_fallback();
    };
    let eye = Mat::<f64>::identity(n, n);
    let (Some(inv_lp), Some(inv_lm)) = (
        crate::linalg::solve_lower_triangular_mat(&l_p, &eye),
        crate::linalg::solve_lower_triangular_mat(&l_m, &eye),
    ) else {
        return tda_fallback();
    };
    // `K = L_M^{-1} L_P^{-T}` has singular values `sigma_k = 1 / omega_k` (descending => `omega_k` ascending)
    let k_mat = crate::linalg::matmul_tr_b(&inv_lm, &inv_lp);
    let Some((sigmas, u_mat, v_mat)) = crate::linalg::thin_svd(&k_mat) else {
        return tda_fallback();
    };
    if sigmas.iter().any(|&s| !s.is_finite() || s <= 1.0e-15) {
        return tda_fallback();
    }

    let omega_au: Vec<f64> = sigmas.iter().map(|&s| 1.0 / s).collect();
    let mut x_plus_y = crate::linalg::matmul_tr_a(&inv_lp, &v_mat);
    let mut x_minus_y = crate::linalg::matmul_tr_a(&inv_lm, &u_mat);
    for (k, &wk) in omega_au.iter().enumerate() {
        let sq = wk.sqrt();
        for i in 0..n {
            x_plus_y[(i, k)] *= sq;
            x_minus_y[(i, k)] *= sq;
        }
    }
    MrRpaSolution { omega_au, x_plus_y, x_minus_y }
}

pub(super) fn brentq_clock<F: FnMut(f64) -> f64>(mut f: F, a: f64, b: f64, tol: f64) -> f64 {
    let fa = f(a);
    if fa.abs() < tol {
        return a;
    }
    let fb = f(b);
    if fb.abs() < tol {
        return b;
    }
    crate::numerics::brentq_with_endpoints(f, a, b, fa, fb, tol, 80)
}

/// Solve pure ab initio four-component relativistic divalent clock structure, E1 dipoles,
/// static & dynamic polarizabilities `alpha_0(1S0)`, `alpha_0(3P0)`, `Delta alpha`, and
/// clock magic wavelength `lambda_magic` using `CI + Sigma_1^(inf) + Sigma_2^(RPA) + 4c RPA`,
/// with optional open-core `2v + 3p1h` multireference CI (`4f^13 5d 6s^2` in `174Yb`,
/// `(n-1)d^9 ns^2 np` in Group-12 `Zn`, `Cd`, `Hg`).
///
/// Panics if the requested CBS-IP-CCSD correction fails. Use
/// [`try_solve_divalent_clock_4c`] to handle these errors.
pub fn solve_divalent_clock_4c(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    cfg: &DivalentClock4cConfig,
) -> DivalentClock4cResult {
    try_solve_divalent_clock_4c(df, eng, cfg).expect("divalent clock calculation failed")
}

/// Solve the four-component clock and propagate errors from the optional IP core-hole model.
pub fn try_solve_divalent_clock_4c(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    cfg: &DivalentClock4cConfig,
) -> Result<DivalentClock4cResult, String> {
    let ip_holes = clock_ip_core_holes(df, eng, cfg)?;
    let ci = DivalentCiSpace::build(df, eng, None, cfg.ci_cfg.clone());
    if ci.target_orbital(-1).is_none() || ci.target_orbital(1).is_none() {
        return Err("insufficient clock CI basis: need both s1/2 and p1/2 valence orbitals".into());
    }
    let ws = OpenCoreWorkspace::try_build(df, eng, &ci, &cfg.open_core_shells, ip_holes.as_ref())?;
    Ok(solve_clock_with_workspace(df, eng, cfg, &ci, ws.as_ref()))
}

pub(super) fn solve_clock_with_workspace(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    cfg: &DivalentClock4cConfig,
    ci: &DivalentCiSpace,
    ws_open: Option<&OpenCoreWorkspace>,
) -> DivalentClock4cResult {
    const NM_HA_CONV: f64 = 45.563_352_529_120;
    let spinors = ci.brueckner_spinors(df);
    let z_norm =
        if cfg.include_brueckner_z_norm { Some(build_brueckner_z_norm(df, eng, ci)) } else { None };

    // Solve `0^+`, `0^-` standard `2v` sectors, plus `1^-` (`2v + 3p1h`) and `1^+` (`2v + 4p1h`)
    // with optional MR-RPA (`2p2h` ground-state correlation `B`-matrix).
    let s0 = ci.solve_sector(0, 0);
    let p0 = ci.solve_sector(0, 1);

    let s_id = ci.target_orbital(-1).expect("missing lowest s1/2 orbital").id;
    let p0_id_opt = ci.target_orbital(1).map(|o| o.id);
    let e_ion = ci.orbs[s_id].energy_au;
    let e_1s0 = s0.energies_au[0];
    let psi_1s0 = s0.eigvecs.col(0).to_owned();
    let e_3p0 = p0.energies_au[0];
    let psi_3p0 = p0.eigvecs.col(0).to_owned();

    let spectator_ids = open_core_spectator_ids(ci, &s0, cfg.correlate_open_core_spectator);
    let (csf_1o_2v, csf_1o_3p1h, sol_1o) = if let Some(ws) = ws_open {
        let dc_1o = if cfg.use_mr_rpa_open_core { Some(e_1s0) } else { None };
        let (c2, c3, mut h_1o, b_1o) =
            assemble_sector_1o_open_core_ab(eng, ci, ws, &spectator_ids, dc_1o);
        if c3.is_empty() {
            let s1o = ci.solve_sector(1, 1);
            let de: Vec<f64> = s1o.energies_au.iter().map(|&e| e - e_1s0).collect();
            let sol = MrRpaSolution {
                omega_au: de,
                x_plus_y: s1o.eigvecs.clone(),
                x_minus_y: s1o.eigvecs,
            };
            (s1o.csfs, Vec::new(), sol)
        } else {
            for i in 0..h_1o.nrows() {
                h_1o[(i, i)] -= e_1s0;
            }
            let sol = if cfg.use_mr_rpa_open_core {
                solve_mr_rpa_system(&h_1o, &b_1o)
            } else {
                let (ev, evec) = crate::linalg::symmetric_eigen(&h_1o);
                MrRpaSolution { omega_au: ev, x_plus_y: evec.clone(), x_minus_y: evec }
            };
            (c2, c3, sol)
        }
    } else {
        let s1o = ci.solve_sector(1, 1);
        let de: Vec<f64> = s1o.energies_au.iter().map(|&e| e - e_1s0).collect();
        let sol =
            MrRpaSolution { omega_au: de, x_plus_y: s1o.eigvecs.clone(), x_minus_y: s1o.eigvecs };
        (s1o.csfs, Vec::new(), sol)
    };

    let (csf_1e_2v, csf_1e_4p1h, sol_1e) = if cfg.include_4p1h_in_1e {
        if let (Some(ws), Some(_p0_id)) = (ws_open, p0_id_opt) {
            let dc_1e = if cfg.use_mr_rpa_open_core { Some(e_3p0) } else { None };
            let (c2, c4, mut h_1e, b_1e) = assemble_sector_1e_open_core_ab(eng, ci, ws, dc_1e);
            if c4.is_empty() {
                let s1e = ci.solve_sector(1, 0);
                let de: Vec<f64> = s1e.energies_au.iter().map(|&e| e - e_3p0).collect();
                let sol = MrRpaSolution {
                    omega_au: de,
                    x_plus_y: s1e.eigvecs.clone(),
                    x_minus_y: s1e.eigvecs,
                };
                (s1e.csfs, Vec::new(), sol)
            } else {
                for i in 0..h_1e.nrows() {
                    h_1e[(i, i)] -= e_3p0;
                }
                let sol = if cfg.use_mr_rpa_open_core {
                    solve_mr_rpa_system(&h_1e, &b_1e)
                } else {
                    let (ev, evec) = crate::linalg::symmetric_eigen(&h_1e);
                    MrRpaSolution { omega_au: ev, x_plus_y: evec.clone(), x_minus_y: evec }
                };
                (c2, c4, sol)
            }
        } else {
            let s1e = ci.solve_sector(1, 0);
            let de: Vec<f64> = s1e.energies_au.iter().map(|&e| e - e_3p0).collect();
            let sol = MrRpaSolution {
                omega_au: de,
                x_plus_y: s1e.eigvecs.clone(),
                x_minus_y: s1e.eigvecs,
            };
            (s1e.csfs, Vec::new(), sol)
        }
    } else {
        let s1e = ci.solve_sector(1, 0);
        let de: Vec<f64> = s1e.energies_au.iter().map(|&e| e - e_3p0).collect();
        let sol =
            MrRpaSolution { omega_au: de, x_plus_y: s1e.eigvecs.clone(), x_minus_y: s1e.eigvecs };
        (s1e.csfs, Vec::new(), sol)
    };

    // Non-double-counted 4c TDHF-RPA setup:
    // - `^1S_0 -> 1^-` handles the active particle range explicitly for each
    //   retained parent, omitting the triply occupied configurations p=v.
    // - `^3P_0 -> 1^+` with `4p1h` excludes `0..n_active[kap]` EXCEPT keeping `p0_id` (`ord = 0` on
    //   `kap = +1`) in RPA because `p0_id` is omitted from `4p1h`; when `open_core_shells` do not
    //   E1-couple to `l = 1` (e.g. `174Yb 4f^14`), `rpa_3p` is identical to `rpa_1s` and reused!
    let has_open_core = !csf_1o_3p1h.is_empty();
    let has_4p1h = !csf_1e_4p1h.is_empty();
    let mut excl_ranges_1s: BTreeMap<i32, (usize, usize)> = BTreeMap::new();
    let mut excl_ranges_3p: BTreeMap<i32, (usize, usize)> = BTreeMap::new();
    for (&kap, ids) in &ci.orbs_by_kap {
        excl_ranges_1s.insert(kap, (0, ids.len()));
        if kap == 1 && p0_id_opt.is_some() {
            excl_ranges_3p.insert(kap, (1, ids.len()));
        } else {
            excl_ranges_3p.insert(kap, (0, ids.len()));
        }
    }
    let open_core_couples_to_p0 = cfg.open_core_shells.iter().any(|&(_, lc)| lc.abs_diff(1) == 1);
    let distinct_rpa_3p =
        has_open_core && (!has_4p1h || (open_core_couples_to_p0 && p0_id_opt.is_some()));

    let solve_rpa_pair_at = |omega_au: f64| -> (Rpa4cSolution, Option<Rpa4cSolution>) {
        if has_open_core {
            let r_1s = Rpa4cSolution::solve_excluding_ranges(
                df,
                1,
                omega_au,
                &cfg.open_core_shells,
                &excl_ranges_1s,
            );
            let r_3p = if !has_4p1h {
                Some(Rpa4cSolution::solve(df, 1, omega_au))
            } else if distinct_rpa_3p {
                Some(Rpa4cSolution::solve_excluding_ranges(
                    df,
                    1,
                    omega_au,
                    &cfg.open_core_shells,
                    &excl_ranges_3p,
                ))
            } else {
                None
            };
            (r_1s, r_3p)
        } else {
            (Rpa4cSolution::solve(df, 1, omega_au), None)
        }
    };
    let d1_cache = Rpa4cValenceDipoleCache::build(df, &spinors);

    let orbital_occupations = |csfs: &[(usize, usize)], psi: &Col<f64>| -> Vec<f64> {
        let mut occ = vec![0.0; ci.orbs.len()];
        for (idx, &(a, b)) in csfs.iter().enumerate() {
            let p2 = psi[idx] * psi[idx];
            occ[a] += p2;
            occ[b] += p2;
        }
        occ
    };
    let occ_1s0 = orbital_occupations(&s0.csfs, &psi_1s0);
    let occ_3p0 = orbital_occupations(&p0.csfs, &psi_3p0);

    // Pauli-blocking counterterm `Delta alpha_vc`: skip `open_core_shells` for any orbital `v`
    // whose `open_core -> v` transition was already excluded from `rpa`.
    let delta_alpha_vc =
        |occ: &[f64], rpa: &Rpa4cSolution, excl: Option<&BTreeMap<i32, (usize, usize)>>| -> f64 {
            let mut tot = 0.0;
            for (i, &oc) in occ.iter().enumerate() {
                if oc <= 1.0e-5 {
                    continue;
                }
                let orb = &ci.orbs[i];
                let is_excluded = excl
                    .and_then(|m| m.get(&orb.kappa))
                    .is_some_and(|&(lo, hi)| orb.ord >= lo && orb.ord < hi);
                let dvc_i = if is_excluded {
                    rpa.delta_alpha_vc_excluding_au(df, &spinors[i], &cfg.open_core_shells)
                } else {
                    rpa.delta_alpha_vc_au(df, &spinors[i])
                };
                tot += oc * dvc_i;
            }
            tot
        };

    let (rpa0_1s, rpa0_3p_opt) = solve_rpa_pair_at(0.0);
    let rpa0_3p = rpa0_3p_opt.as_ref().unwrap_or(&rpa0_1s);
    // The static completeness estimate weights the removed core response by the
    // ground-state CI probability outside the explicit spectator parents.
    let alpha_core_full_0 = if has_open_core && has_4p1h {
        Rpa4cSolution::solve(df, 1, 0.0).alpha_core_au
    } else {
        rpa0_3p.alpha_core_au
    };
    let pair_weight: f64 = spectator_ids
        .iter()
        .map(|&v| {
            let idx = s0.csfs.binary_search(&(v, v)).expect("scalar pair missing from CI");
            psi_1s0[idx].powi(2)
        })
        .sum();
    let c_sp0 = if let Some(p0_id) = p0_id_opt {
        let (lo, hi) = if s_id < p0_id { (s_id, p0_id) } else { (p0_id, s_id) };
        p0.csfs.binary_search(&(lo, hi)).map(|idx| psi_3p0[idx]).unwrap_or(0.0)
    } else {
        0.0
    };
    let spec_comp_1s0 = if has_open_core {
        (1.0 - pair_weight).max(0.0) * (alpha_core_full_0 - rpa0_1s.alpha_core_au).max(0.0)
    } else {
        0.0
    };
    let spec_comp_3p0 = if has_4p1h {
        (1.0 - c_sp0 * c_sp0).max(0.0) * (alpha_core_full_0 - rpa0_3p.alpha_core_au).max(0.0)
    } else {
        0.0
    };

    let d1_0_1s = d1_cache.build_dipole_matrix(df, &rpa0_1s, &spinors, z_norm.as_ref());
    let d1_0_3p = if distinct_rpa_3p {
        d1_cache.build_dipole_matrix(df, rpa0_3p, &spinors, z_norm.as_ref())
    } else {
        d1_0_1s.clone()
    };
    let d_1s0_csf_0 = build_extended_1o_dipole_vec_4c(
        df,
        &rpa0_1s,
        ci,
        &spinors,
        &csf_1o_2v,
        &csf_1o_3p1h,
        &s0.csfs,
        &psi_1s0,
        &d1_0_1s,
    );
    let dvec_1s0_0 = crate::linalg::matvec_tr(&sol_1o.x_plus_y, &d_1s0_csf_0);
    let de_1o = sol_1o.omega_au.clone();

    let d_3p0_csf_0 = if has_4p1h {
        build_extended_1e_dipole_vec_4c(
            df,
            rpa0_3p,
            ci,
            &spinors,
            &csf_1e_2v,
            &csf_1e_4p1h,
            &p0.csfs,
            &psi_3p0,
            &d1_0_3p,
            s_id,
            p0_id_opt.unwrap(),
        )
    } else {
        build_two_elec_dipole_vec_4c(&ci.orbs, &csf_1e_2v, &p0.csfs, &psi_3p0, &d1_0_3p)
    };
    let dvec_3p0_0 = crate::linalg::matvec_tr(&sol_1e.x_plus_y, &d_3p0_csf_0);
    let de_1e = sol_1e.omega_au.clone();

    let excl_1s_opt = if has_open_core { Some(&excl_ranges_1s) } else { None };
    let excl_3p_opt = if has_4p1h { Some(&excl_ranges_3p) } else { None };
    let dvc_1s0_0 = delta_alpha_vc(&occ_1s0, &rpa0_1s, excl_1s_opt);
    let dvc_3p0_0 = delta_alpha_vc(&occ_3p0, rpa0_3p, excl_3p_opt);

    let alpha0_1s0: f64 = (0..de_1o.len())
        .filter(|&k| de_1o[k] > 1.0e-5)
        .map(|k| (2.0 / 3.0) * dvec_1s0_0[k] * dvec_1s0_0[k] / de_1o[k])
        .sum::<f64>()
        + rpa0_1s.alpha_core_au
        + spec_comp_1s0
        + dvc_1s0_0;

    let alpha0_3p0: f64 = (0..de_1e.len())
        .filter(|&k| de_1e[k].abs() > 1.0e-5)
        .map(|k| (2.0 / 3.0) * dvec_3p0_0[k] * dvec_3p0_0[k] / de_1e[k])
        .sum::<f64>()
        + rpa0_3p.alpha_core_au
        + spec_comp_3p0
        + dvc_3p0_0;

    // Identify `^3P_1` (lowest odd `J = 1` root), physical `^1P_1` (strongest low-lying dipole
    // line from `^1S_0`), and lowest dominant `3p1h` intruder (`> 40%` RPA norm weight).
    let n_2v = csf_1o_2v.len();
    let w_3p1h_of_root = |root: usize| -> f64 {
        let mut w = 0.0;
        for row in n_2v..sol_1o.x_plus_y.nrows() {
            w += sol_1o.x_plus_y[(row, root)] * sol_1o.x_minus_y[(row, root)];
        }
        w
    };
    let idx_1p1 = (0..de_1o.len())
        .filter(|&k| de_1o[k] > 0.01 && de_1o[k] < 0.45 && w_3p1h_of_root(k) < 0.55)
        .max_by(|&a, &b| {
            (dvec_1s0_0[a] * dvec_1s0_0[a]).total_cmp(&(dvec_1s0_0[b] * dvec_1s0_0[b]))
        })
        .unwrap_or(1.min(de_1o.len().saturating_sub(1)));

    let dominant_intruder_cm = if !csf_1o_3p1h.is_empty() {
        (0..de_1o.len())
            .find(|&k| de_1o[k] > 0.01 && w_3p1h_of_root(k) > 0.40)
            .map(|k| de_1o[k] * HA_TO_CM)
    } else {
        None
    };

    let e_3p1_cm = de_1o.first().copied().unwrap_or(0.0) * HA_TO_CM;
    let e_1p1_cm = de_1o.get(idx_1p1).copied().unwrap_or(0.0) * HA_TO_CM;
    let d_1s0_1p1_au = if idx_1p1 < dvec_1s0_0.nrows() { dvec_1s0_0[idx_1p1].abs() } else { 0.0 };
    let intruder_weight_in_1p1 = w_3p1h_of_root(idx_1p1);

    let eval_diff_alpha = |omega_au: f64, de_1o_use: &[f64], de_1e_use: &[f64]| -> f64 {
        let (rpa_1s, rpa_3p_opt) = solve_rpa_pair_at(omega_au);
        let rpa_3p = rpa_3p_opt.as_ref().unwrap_or(&rpa_1s);
        let d1_1s = d1_cache.build_dipole_matrix(df, &rpa_1s, &spinors, z_norm.as_ref());
        let d1_3p = if distinct_rpa_3p {
            d1_cache.build_dipole_matrix(df, rpa_3p, &spinors, z_norm.as_ref())
        } else {
            d1_1s.clone()
        };
        let dv1s = crate::linalg::matvec_tr(
            &sol_1o.x_plus_y,
            &build_extended_1o_dipole_vec_4c(
                df,
                &rpa_1s,
                ci,
                &spinors,
                &csf_1o_2v,
                &csf_1o_3p1h,
                &s0.csfs,
                &psi_1s0,
                &d1_1s,
            ),
        );
        let d_3p_csf = if has_4p1h {
            build_extended_1e_dipole_vec_4c(
                df,
                rpa_3p,
                ci,
                &spinors,
                &csf_1e_2v,
                &csf_1e_4p1h,
                &p0.csfs,
                &psi_3p0,
                &d1_3p,
                s_id,
                p0_id_opt.unwrap(),
            )
        } else {
            build_two_elec_dipole_vec_4c(&ci.orbs, &csf_1e_2v, &p0.csfs, &psi_3p0, &d1_3p)
        };
        let dv3p = crate::linalg::matvec_tr(&sol_1e.x_plus_y, &d_3p_csf);
        let w2 = omega_au * omega_au;
        let a_1s: f64 = (0..de_1o_use.len())
            .filter(|&k| de_1o_use[k] > 1.0e-5)
            .map(|k| {
                (2.0 / 3.0) * de_1o_use[k] * dv1s[k] * dv1s[k] / (de_1o_use[k] * de_1o_use[k] - w2)
            })
            .sum::<f64>()
            + rpa_1s.alpha_core_au
            + spec_comp_1s0
            + delta_alpha_vc(&occ_1s0, &rpa_1s, excl_1s_opt);
        let a_3p: f64 = (0..de_1e_use.len())
            .filter(|&k| de_1e_use[k].abs() > 1.0e-5)
            .map(|k| {
                (2.0 / 3.0) * de_1e_use[k] * dv3p[k] * dv3p[k] / (de_1e_use[k] * de_1e_use[k] - w2)
            })
            .sum::<f64>()
            + rpa_3p.alpha_core_au
            + spec_comp_3p0
            + delta_alpha_vc(&occ_3p0, rpa_3p, excl_3p_opt);
        a_3p - a_1s
    };

    let find_clock_magic_nm = |de_1o_use: &[f64], de_1e_use: &[f64]| -> Option<f64> {
        let mut poles = Vec::new();
        for (k, &de) in de_1e_use.iter().enumerate() {
            if dvec_3p0_0[k] * dvec_3p0_0[k] > 0.05 && de > 0.015 {
                poles.push(de);
            }
        }
        for (k, &de) in de_1o_use.iter().enumerate() {
            if dvec_1s0_0[k] * dvec_1s0_0[k] > 0.05 && de > 0.015 {
                poles.push(de);
            }
        }
        poles.sort_by(|a, b| a.total_cmp(b));
        let mut merged = vec![0.02_f64];
        for p in poles {
            if p < 0.25 && p - *merged.last().unwrap() > 5.0e-4 {
                merged.push(p);
            }
        }
        merged.push(0.25);

        for win in merged.windows(2) {
            let w_lo = win[0] + 1.5e-3;
            let w_hi = win[1] - 1.5e-3;
            if w_hi <= w_lo {
                continue;
            }
            let mut prev_w = None;
            let mut prev_f = None;
            for step in 0..35 {
                let w = w_lo + (w_hi - w_lo) * (step as f64) / 34.0;
                let w2 = w * w;
                let a1: f64 = (0..de_1o_use.len())
                    .filter(|&k| de_1o_use[k] > 1.0e-5)
                    .map(|k| {
                        (2.0 / 3.0) * de_1o_use[k] * dvec_1s0_0[k] * dvec_1s0_0[k]
                            / (de_1o_use[k] * de_1o_use[k] - w2)
                    })
                    .sum::<f64>()
                    + rpa0_1s.alpha_core_au
                    + spec_comp_1s0
                    + dvc_1s0_0;
                let a3: f64 = (0..de_1e_use.len())
                    .filter(|&k| de_1e_use[k].abs() > 1.0e-5)
                    .map(|k| {
                        (2.0 / 3.0) * de_1e_use[k] * dvec_3p0_0[k] * dvec_3p0_0[k]
                            / (de_1e_use[k] * de_1e_use[k] - w2)
                    })
                    .sum::<f64>()
                    + rpa0_3p.alpha_core_au
                    + spec_comp_3p0
                    + dvc_3p0_0;
                let f = a3 - a1;
                if let (Some(pw), Some(pf)) = (prev_w, prev_f) {
                    if pf * f <= 0.0 && a1 > 10.0 && a3 > 10.0 {
                        let fa = eval_diff_alpha(pw, de_1o_use, de_1e_use);
                        let fb = eval_diff_alpha(w, de_1o_use, de_1e_use);
                        if fa * fb <= 0.0 {
                            let wf = brentq_clock(
                                |x| eval_diff_alpha(x, de_1o_use, de_1e_use),
                                pw,
                                w,
                                1.0e-7,
                            );
                            return Some(NM_HA_CONV / wf);
                        }
                        let wa = (pw - 0.005).max(w_lo);
                        let wb = (w + 0.005).min(w_hi);
                        let fa2 = eval_diff_alpha(wa, de_1o_use, de_1e_use);
                        let fb2 = eval_diff_alpha(wb, de_1o_use, de_1e_use);
                        if fa2 * fb2 <= 0.0 {
                            let wf = brentq_clock(
                                |x| eval_diff_alpha(x, de_1o_use, de_1e_use),
                                wa,
                                wb,
                                1.0e-7,
                            );
                            return Some(NM_HA_CONV / wf);
                        }
                    }
                }
                prev_w = Some(w);
                prev_f = Some(f);
            }
        }
        None
    };

    let (magic_zs, magic_cal) = if cfg.compute_magic {
        let m_zs = find_clock_magic_nm(&de_1o, &de_1e);
        let m_cal = if let Some(lvls) = &cfg.low_n_levels_cm {
            let mut de_1o_cal = de_1o.clone();
            let mut de_1e_cal = de_1e.clone();
            if let Some(&e1p) = lvls.iter().find(|(k, _)| k.ends_with("_1P1")).map(|(_, v)| v) {
                de_1o_cal[idx_1p1] = e1p / HA_TO_CM;
            }
            if let Some(&e3p) = lvls.iter().find(|(k, _)| k.ends_with("_3P0")).map(|(_, v)| v) {
                let e_3d1_exp = lvls.iter().find(|(k, _)| k.ends_with("_3D1")).map(|(_, &v)| v);
                let e_3s1_exp = lvls.iter().find(|(k, _)| k.ends_with("_3S1")).map(|(_, &v)| v);
                let mut best_3d1 = None;
                let mut best_3s1 = None;
                for k in 0..de_1e.len() {
                    if dvec_3p0_0[k] * dvec_3p0_0[k] < 0.25 || de_1e[k] < 0.005 {
                        continue;
                    }
                    let mut w_sd = 0.0;
                    let mut w_ss = 0.0;
                    for (idx, &(a, b)) in csf_1e_2v.iter().enumerate() {
                        let la = ci.orbs[a].l;
                        let lb = ci.orbs[b].l;
                        let p2 = sol_1e.x_plus_y[(idx, k)] * sol_1e.x_minus_y[(idx, k)];
                        if (la == 0 && lb == 2) || (la == 2 && lb == 0) {
                            w_sd += p2;
                        } else if la == 0 && lb == 0 {
                            w_ss += p2;
                        }
                    }
                    if best_3d1.is_none() && w_sd > 0.40 {
                        best_3d1 = Some(k);
                    }
                    if best_3s1.is_none() && w_ss > 0.40 {
                        best_3s1 = Some(k);
                    }
                    if best_3d1.is_some() && best_3s1.is_some() {
                        break;
                    }
                }
                if let (Some(k3d), Some(e3d)) = (best_3d1, e_3d1_exp) {
                    de_1e_cal[k3d] = (e3d - e3p) / HA_TO_CM;
                }
                if let (Some(k3s), Some(e3s)) = (best_3s1, e_3s1_exp) {
                    de_1e_cal[k3s] = (e3s - e3p) / HA_TO_CM;
                }
            }
            find_clock_magic_nm(&de_1o_cal, &de_1e_cal)
        } else {
            m_zs
        };
        (m_zs, m_cal)
    } else {
        (None, None)
    };

    DivalentClock4cResult {
        z: df.cfg.z,
        open_core_shells: cfg.open_core_shells.clone(),
        n_csf_2v_1o: csf_1o_2v.len(),
        n_csf_3p1h_1o: csf_1o_3p1h.len(),
        n_csf_4p1h_1e: csf_1e_4p1h.len(),
        e_1s0_ha: e_1s0,
        ip_cm: (e_ion - e_1s0) * HA_TO_CM,
        e_3p0_cm: (e_3p0 - e_1s0) * HA_TO_CM,
        e_3p1_cm,
        e_1p1_cm,
        d_1s0_1p1_au,
        intruder_weight_in_1p1,
        dominant_intruder_cm,
        alpha0_1s0_au: alpha0_1s0,
        alpha0_3p0_au: alpha0_3p0,
        delta_alpha0_au: alpha0_3p0 - alpha0_1s0,
        alpha_core_0_au: alpha_core_full_0,
        delta_alpha_vc_1s0_au: dvc_1s0_0,
        delta_alpha_vc_3p0_au: dvc_3p0_0,
        magic_wavelength_zero_shot_nm: magic_zs,
        magic_wavelength_cal_nm: magic_cal,
    }
}
