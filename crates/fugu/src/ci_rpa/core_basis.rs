//! Closed-shell `V^{N-2}` Dirac-Fock core, Sturmian He basis, and nonlocal TDHF-RPA dipole kernels.

use super::*;

pub(super) struct ChannelSpec {
    pub(super) n_occ: usize,
    pub(super) evals_all: Vec<f64>,
    pub(super) evecs_all: Mat<f64>,
    pub(super) evals_virt: Vec<f64>,
    pub(super) evecs_virt: Mat<f64>,
    pub(super) h_df: Mat<f64>,
}

pub(super) struct Vn2Core {
    pub(super) n_core: usize,
    pub(super) orbitals: Vec<CoreOrbital>,
    pub(super) channels: BTreeMap<(usize, usize), ChannelSpec>,
}

pub(super) fn solve_vn2_core_and_orbitals(
    z: f64,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    l_max_basis: usize,
    nonrel_mode: bool,
) -> Vn2Core {
    let n = grid.n();
    let n_core = ((z.round() as i32) - 2).max(0) as usize;
    let raw_shells = core_config_for_electrons(n_core);
    let mut subshells: Vec<(usize, usize, usize, i32)> = Vec::new();
    for (nc, lc) in raw_shells {
        if lc == 0 {
            subshells.push((nc, 0, 1, -1));
        } else {
            subshells.push((nc, lc, 2 * lc - 1, lc as i32));
            subshells.push((nc, lc, 2 * lc + 1, -((lc + 1) as i32)));
        }
    }

    let mut v_dir = vec![0.0; n];
    let mut orbitals: Vec<CoreOrbital> = Vec::new();

    if !subshells.is_empty() {
        let mut by_chan: BTreeMap<(usize, usize, i32), Vec<usize>> = BTreeMap::new();
        for &(nc, lc, j2, kap) in &subshells {
            by_chan.entry((lc, j2, kap)).or_default().push(nc);
        }
        for v in by_chan.values_mut() {
            v.sort_unstable();
        }

        for (v, &r) in v_dir.iter_mut().zip(grid.r.iter()) {
            *v = (n_core as f64) * (1.0 - (-1.2 * r).exp()) / r;
        }

        for it in 0..60 {
            let v_loc: Vec<f64> = (0..n).map(|i| -z / grid.r[i] + v_dir[i]).collect();
            let m_r: Vec<f64> =
                if nonrel_mode { vec![1.0; n] } else { FeDvr::zora_mass_factor(&v_loc) };

            let mut new_orbs = Vec::with_capacity(subshells.len());
            let mut rho_tot = Col::<f64>::zeros(n);
            for (&(lc, j2, kap), nlist) in &by_chan {
                let mut h = if nonrel_mode {
                    let mut t = grid.t_kin.clone();
                    if lc > 0 {
                        let cf = 0.5 * ((lc * (lc + 1)) as f64);
                        for i in 0..n {
                            t[(i, i)] += cf / (grid.r[i] * grid.r[i]);
                        }
                    }
                    t
                } else {
                    grid.build_zora_t(kap, &m_r)
                };
                for i in 0..n {
                    h[(i, i)] += v_loc[i];
                }
                if !orbitals.is_empty() {
                    h += build_fock_exchange(lc, 0.5 * (j2 as f64), &orbitals, g_k);
                }
                let (evals, evecs) = sorted_sym_eigen(&h);
                for (k_idx, &n_q) in nlist.iter().enumerate() {
                    let mut psi: Vec<f64> = crate::linalg::mat_col_as_slice(&evecs, k_idx).to_vec();
                    let lim = n.min(30);
                    let imax = (0..lim)
                        .max_by(|&a, &b| psi[a].abs().total_cmp(&psi[b].abs()))
                        .unwrap_or(0);
                    if psi[imax] < 0.0 {
                        for v in &mut psi {
                            *v = -*v;
                        }
                    }
                    let occ = (j2 + 1) as f64;
                    for i in 0..n {
                        rho_tot[i] += occ * psi[i] * psi[i];
                    }
                    new_orbs.push(CoreOrbital {
                        n: n_q,
                        l: lc,
                        j: 0.5 * (j2 as f64),
                        kappa: kap,
                        energy_au: evals[k_idx],
                        psi,
                    });
                }
            }

            let v_new = crate::linalg::matvec(&g_k[0], &rho_tot);
            let mut diff = 0.0_f64;
            let mix = if it < 10 { 0.5 } else { 0.35 };
            for i in 0..n {
                diff = diff.max((v_new[i] - v_dir[i]).abs());
                v_dir[i] = (1.0 - mix) * v_dir[i] + mix * v_new[i];
            }
            orbitals = new_orbs;
            if it >= 4 && diff < 1.0e-10 {
                break;
            }
        }
    }

    let v_loc: Vec<f64> = (0..n).map(|i| -z / grid.r[i] + v_dir[i]).collect();
    let m_r: Vec<f64> = if nonrel_mode { vec![1.0; n] } else { FeDvr::zora_mass_factor(&v_loc) };

    let mut chan_keys = Vec::new();
    for l in 0..=l_max_basis {
        for j2 in j2_list(l) {
            chan_keys.push((l, j2));
        }
    }

    let chan_entries: Vec<((usize, usize), ChannelSpec)> = chan_keys
        .into_par_iter()
        .map(|(l, j2)| {
            let kap = kappa_for_j2(l, j2);
            let mut h = if nonrel_mode {
                let mut t = grid.t_kin.clone();
                if l > 0 {
                    let cf = 0.5 * ((l * (l + 1)) as f64);
                    for i in 0..n {
                        t[(i, i)] += cf / (grid.r[i] * grid.r[i]);
                    }
                }
                t
            } else {
                grid.build_zora_t(kap, &m_r)
            };
            for i in 0..n {
                h[(i, i)] += v_loc[i];
            }
            if !orbitals.is_empty() {
                h += build_fock_exchange(l, 0.5 * (j2 as f64), &orbitals, g_k);
            }
            let (evals, mut evecs) = sorted_sym_eigen(&h);
            for col in 0..n {
                if evecs[(0, col)] < 0.0 {
                    for row in 0..n {
                        evecs[(row, col)] = -evecs[(row, col)];
                    }
                }
            }
            let n_occ = orbitals
                .iter()
                .filter(|o| o.l == l && ((2.0 * o.j).round() as usize) == j2)
                .count();
            let n_virt = n.saturating_sub(n_occ);
            let evals_virt = evals[n_occ..].to_vec();
            let evecs_virt = evecs.subcols(n_occ, n_virt).to_owned();
            (
                (l, j2),
                ChannelSpec {
                    n_occ,
                    evals_all: evals,
                    evecs_all: evecs,
                    evals_virt,
                    evecs_virt,
                    h_df: h,
                },
            )
        })
        .collect();

    let mut channels = BTreeMap::new();
    for (k, v) in chan_entries {
        channels.insert(k, v);
    }
    Vn2Core { n_core, orbitals, channels }
}

/// Exact Coulomb-Sturmian dual basis for coreless two-electron systems (`He`, `Z = 2`).
pub(super) fn build_coulomb_sturmian_he_basis(
    core: &Vn2Core,
    grid: &FeDvr,
    sched: &[usize],
    zeta_fac: f64,
) -> BTreeMap<(usize, usize), (Vec<f64>, Mat<f64>)> {
    let n = grid.n();
    let psi_1s = core.channels[&(0, 1)].evecs_virt.col(0);
    let r_1s: f64 = (0..n).map(|i| psi_1s[i] * psi_1s[i] * grid.r[i]).sum();
    let zeta = zeta_fac / r_1s;
    let sr: Vec<f64> = grid.r.iter().map(|&r| r.sqrt()).collect();

    let mut out = BTreeMap::new();
    for (l, &m_tot) in sched.iter().enumerate() {
        // Generalized eigenproblem (T_l + 0.5 zeta^2 I) phi = lambda (1/r) phi
        // Transform via phi = sqrt(r) * y => M_{ij} = sqrt(r_i) * A_{ij} * sqrt(r_j)
        let mut m_mat = Mat::<f64>::zeros(n, n);
        let cf = 0.5 * ((l * (l + 1)) as f64);
        let z2h = 0.5 * zeta * zeta;
        for i in 0..n {
            for j in 0..n {
                let mut a_ij = grid.t_kin[(i, j)];
                if i == j {
                    a_ij += z2h + cf / (grid.r[i] * grid.r[i]);
                }
                m_mat[(i, j)] = sr[i] * a_ij * sr[j];
            }
        }
        let (_, y_st) = sorted_sym_eigen(&m_mat);
        let mb = if l <= 1 { 5 } else { 0 };
        let mc = m_tot - mb;
        let n_st = (mc + 4).min(n);

        for j2 in j2_list(l) {
            let ch = &core.channels[&(l, j2)];
            let mut raw = Mat::<f64>::zeros(n, mb + n_st);
            for col in 0..mb {
                raw.col_mut(col).copy_from(ch.evecs_virt.col(col));
            }
            for col in 0..n_st {
                for row in 0..n {
                    raw[(row, mb + col)] = sr[row] * y_st[(row, col)];
                }
            }
            let q = raw.as_ref().qr(Par::Seq).compute_thin_Q(Par::Seq);
            let sub = q.subcols(0, m_tot).to_owned();
            let hs = crate::linalg::matmul_tr_a(&sub, &crate::linalg::matmul(&ch.h_df, &sub));
            let (evs, us) = sorted_sym_eigen(&hs);
            let mut psi_s = crate::linalg::matmul(&sub, &us);
            for col in 0..m_tot {
                if psi_s[(0, col)] < 0.0 {
                    for row in 0..n {
                        psi_s[(row, col)] = -psi_s[(row, col)];
                    }
                }
            }
            out.insert((l, j2), (evs, psi_s));
        }
    }
    out
}

/// Dual-basis Sturmian FE-DVR active orbitals for closed-core divalent atoms (`Z >= 4`).
pub(super) fn build_sturmian_dual_orbitals(
    core: &Vn2Core,
    grid: &FeDvr,
    m_bound: usize,
    m_corr: usize,
    r_corr: f64,
    l_max_ci: usize,
) -> BTreeMap<(usize, usize), (Vec<f64>, Mat<f64>)> {
    let n = grid.n();
    let v_conf: Vec<f64> = grid.r.iter().map(|&r| 0.12 * (r / r_corr).powi(2)).collect();
    let mut out = BTreeMap::new();
    for l in 0..=l_max_ci {
        for j2 in j2_list(l) {
            let ch = &core.channels[&(l, j2)];
            let n_virt = ch.evecs_virt.ncols();
            let mb = m_bound.min(n_virt);
            let mc = m_corr.min(n_virt.saturating_sub(mb));
            if mc == 0 {
                out.insert(
                    (l, j2),
                    (ch.evals_virt[..mb].to_vec(), ch.evecs_virt.subcols(0, mb).to_owned()),
                );
                continue;
            }
            let q_mat = ch.evecs_virt.subcols(mb, n_virt - mb).to_owned();
            let mut vq = q_mat.clone();
            for col in 0..vq.ncols() {
                for row in 0..n {
                    vq[(row, col)] *= v_conf[row];
                }
            }
            let mut h_q = crate::linalg::matmul_tr_a(&q_mat, &vq);
            for k in 0..(n_virt - mb) {
                h_q[(k, k)] += ch.evals_virt[mb + k];
            }
            let (_, v_q) = sorted_sym_eigen(&h_q);
            let corr_orbs = crate::linalg::matmul(&q_mat, &v_q.subcols(0, mc).to_owned());
            let m_tot = mb + mc;
            let mut sub = Mat::<f64>::zeros(n, m_tot);
            for col in 0..mb {
                sub.col_mut(col).copy_from(ch.evecs_virt.col(col));
            }
            for col in 0..mc {
                sub.col_mut(mb + col).copy_from(corr_orbs.col(col));
            }
            let h_sub = crate::linalg::matmul_tr_a(&sub, &crate::linalg::matmul(&ch.h_df, &sub));
            let (ev_sub, u_sub) = sorted_sym_eigen(&h_sub);
            let mut psi_sub = crate::linalg::matmul(&sub, &u_sub);
            for col in 0..m_tot {
                if psi_sub[(0, col)] < 0.0 {
                    for row in 0..n {
                        psi_sub[(row, col)] = -psi_sub[(row, col)];
                    }
                }
            }
            out.insert((l, j2), (ev_sub, psi_sub));
        }
    }
    out
}

#[derive(Clone)]
pub(super) struct RpaChannelItem {
    u: Col<f64>,
}

/// Coupled relativistic `j`-subshell RPA dipole response returning `(alpha_core, dv_dir, rpa_items)`.
pub(super) struct RpaPairRec {
    oi: usize,
    lp: usize,
    jp2: usize,
    c1: f64,
}

pub(super) struct RpaDipoleWorkspace {
    pub(super) pairs: Vec<RpaPairRec>,
    x_terms: Vec<Vec<(usize, f64, Col<f64>)>>,
    y_terms: Vec<Vec<(usize, usize, f64, usize)>>,
    u_cache: Vec<Col<f64>>,
}

impl RpaDipoleWorkspace {
    pub(super) fn new(core: &Vn2Core, grid: &FeDvr, g_k: &[Mat<f64>]) -> Self {
        let n = grid.n();
        if core.orbitals.is_empty() {
            return Self { pairs: vec![], x_terms: vec![], y_terms: vec![], u_cache: vec![] };
        }
        let orbitals = &core.orbitals;
        let k_max = g_k.len() - 1;
        let mut pairs: Vec<RpaPairRec> = Vec::new();
        for (oi, orb) in orbitals.iter().enumerate() {
            let la = orb.l;
            let ja2 = (2.0 * orb.j).round() as usize;
            for dl in [-1i32, 1i32] {
                let lp_i = la as i32 + dl;
                if lp_i < 0 {
                    continue;
                }
                let lp = lp_i as usize;
                for jp2 in j2_list(lp) {
                    if jp2.abs_diff(ja2) <= 2 && core.channels.contains_key(&(lp, jp2)) {
                        let c1 = ck_j2(lp, jp2, la, ja2, 1);
                        if c1.abs() > 1.0e-12 {
                            pairs.push(RpaPairRec { oi, lp, jp2, c1 });
                        }
                    }
                }
            }
        }

        let mut pair_yk: BTreeMap<(usize, usize, usize), Col<f64>> = BTreeMap::new();
        for (ia, oa) in orbitals.iter().enumerate() {
            for (ib, ob) in orbitals.iter().enumerate().skip(ia) {
                let mut k = oa.l.abs_diff(ob.l);
                let k_hi = (oa.l + ob.l).min(k_max);
                while k <= k_hi {
                    let prod = Col::from_fn(n, |i| oa.psi[i] * ob.psi[i]);
                    let yk = crate::linalg::matvec(&g_k[k], &prod);
                    pair_yk.insert((ia, ib, k), yk.clone());
                    pair_yk.insert((ib, ia, k), yk);
                    k += 2;
                }
            }
        }

        let mut x_terms: Vec<Vec<(usize, f64, Col<f64>)>> = vec![vec![]; pairs.len()];
        let mut y_terms: Vec<Vec<(usize, usize, f64, usize)>> = vec![vec![]; pairs.len()];
        for (i, p1) in pairs.iter().enumerate() {
            let oa = &orbitals[p1.oi];
            let ja2 = (2.0 * oa.j).round() as usize;
            for (j, p2) in pairs.iter().enumerate() {
                let ob = &orbitals[p2.oi];
                let jb2 = (2.0 * ob.j).round() as usize;
                let kx_lo = p1.lp.abs_diff(p2.lp).max(oa.l.abs_diff(ob.l));
                let kx_hi = (p1.lp + p2.lp).min(oa.l + ob.l).min(k_max);
                for k in kx_lo..=kx_hi {
                    if !(p1.lp + p2.lp + k).is_multiple_of(2)
                        || !(oa.l + ob.l + k).is_multiple_of(2)
                    {
                        continue;
                    }
                    let w6 = w6_2(p1.jp2, 2, ja2, jb2, 2 * k, p2.jp2);
                    if w6 == 0.0 {
                        continue;
                    }
                    let ph =
                        if ((p2.jp2 + jb2) / 2 + k + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                    let coef = ph
                        * w6
                        * ck_j2(p1.lp, p1.jp2, p2.lp, p2.jp2, k)
                        * ck_j2(ob.l, jb2, oa.l, ja2, k);
                    if coef.abs() > 1.0e-14 {
                        if let Some(yk) = pair_yk.get(&(p1.oi, p2.oi, k)) {
                            x_terms[i].push((j, coef, yk.clone()));
                        }
                    }
                }
                let ky_lo = p1.lp.abs_diff(ob.l).max(oa.l.abs_diff(p2.lp));
                let ky_hi = (p1.lp + ob.l).min(oa.l + p2.lp).min(k_max);
                for k in ky_lo..=ky_hi {
                    if !(p1.lp + ob.l + k).is_multiple_of(2)
                        || !(oa.l + p2.lp + k).is_multiple_of(2)
                    {
                        continue;
                    }
                    let w6 = w6_2(p1.jp2, 2, ja2, p2.jp2, 2 * k, jb2);
                    if w6 == 0.0 {
                        continue;
                    }
                    let ph = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                    let coef = ph
                        * w6
                        * ck_j2(p1.lp, p1.jp2, ob.l, jb2, k)
                        * ck_j2(p2.lp, p2.jp2, oa.l, ja2, k);
                    if coef.abs() > 1.0e-14 {
                        y_terms[i].push((j, k, coef, p2.oi));
                    }
                }
            }
        }
        let u_cache = vec![Col::zeros(n); pairs.len()];
        Self { pairs, x_terms, y_terms, u_cache }
    }

    pub(super) fn solve(
        &mut self,
        core: &Vn2Core,
        grid: &FeDvr,
        g_k: &[Mat<f64>],
        omega_au: f64,
    ) -> (f64, Vec<f64>, Vec<RpaChannelItem>) {
        self.solve_with_w2(core, grid, g_k, omega_au * omega_au)
    }

    pub(super) fn solve_imag(
        &mut self,
        core: &Vn2Core,
        grid: &FeDvr,
        g_k: &[Mat<f64>],
        xi_au: f64,
    ) -> (f64, Vec<f64>, Vec<RpaChannelItem>) {
        self.solve_with_w2(core, grid, g_k, -xi_au * xi_au)
    }

    fn solve_with_w2(
        &mut self,
        core: &Vn2Core,
        grid: &FeDvr,
        g_k: &[Mat<f64>],
        w2: f64,
    ) -> (f64, Vec<f64>, Vec<RpaChannelItem>) {
        let n = grid.n();
        if self.pairs.is_empty() {
            return (0.0, vec![0.0; n], vec![]);
        }
        let orbitals = &core.orbitals;
        let n_pairs = self.pairs.len();
        let mut diis_u: Vec<Vec<Col<f64>>> = Vec::new();
        let mut diis_r: Vec<Vec<Col<f64>>> = Vec::new();
        let max_hist = 6usize;

        for _ in 0..55 {
            let mut drho1 = Col::<f64>::zeros(n);
            for (p, u) in self.pairs.iter().zip(self.u_cache.iter()) {
                let psi_a = &orbitals[p.oi].psi;
                for i in 0..n {
                    drho1[i] += p.c1 * psi_a[i] * u[i];
                }
            }
            let dv_dir = Scale(2.0 / 3.0) * crate::linalg::matvec(&g_k[1], &drho1);

            let pairs_ref = &self.pairs;
            let u_ref = &self.u_cache;
            let x_ref = &self.x_terms;
            let y_ref = &self.y_terms;
            let step_res: Vec<(f64, Col<f64>)> = (0..n_pairs)
                .into_par_iter()
                .map(|idx| {
                    let p = &pairs_ref[idx];
                    let oa = &orbitals[p.oi];
                    let mut rhs = Col::<f64>::zeros(n);
                    for i in 0..n {
                        rhs[i] = -p.c1 * (grid.r[i] + dv_dir[i]) * oa.psi[i];
                    }
                    for (j, coef, yk) in &x_ref[idx] {
                        let uj = &u_ref[*j];
                        for i in 0..n {
                            rhs[i] += coef * yk[i] * uj[i];
                        }
                    }
                    for &(j, k, coef, ob_idx) in &y_ref[idx] {
                        let uj = &u_ref[j];
                        let prod = Col::from_fn(n, |i| uj[i] * oa.psi[i]);
                        let gk_p = crate::linalg::matvec(&g_k[k], &prod);
                        let psi_b = &orbitals[ob_idx].psi;
                        for i in 0..n {
                            rhs[i] += coef * gk_p[i] * psi_b[i];
                        }
                    }
                    let ch = &core.channels[&(p.lp, p.jp2)];
                    let mut coeff = crate::linalg::matvec_tr(&ch.evecs_virt, &rhs);
                    for (m, &ev) in ch.evals_virt.iter().enumerate() {
                        let de = ev - oa.energy_au;
                        coeff[m] *= de / (de * de - w2);
                    }
                    let u_sol = crate::linalg::matvec(&ch.evecs_virt, &coeff);
                    let du = (&u_sol - &u_ref[idx]).norm_l2();
                    (du, u_sol)
                })
                .collect();

            let mut max_du = 0.0_f64;
            let mut u_raw: Vec<Col<f64>> = Vec::with_capacity(n_pairs);
            let mut r_cur: Vec<Col<f64>> = Vec::with_capacity(n_pairs);
            for (idx, (du, u_sol)) in step_res.into_iter().enumerate() {
                max_du = max_du.max(du);
                r_cur.push(&u_sol - &self.u_cache[idx]);
                u_raw.push(u_sol);
            }
            if max_du < 1.0e-9 {
                self.u_cache = u_raw;
                break;
            }

            if diis_u.len() == max_hist {
                diis_u.remove(0);
                diis_r.remove(0);
            }
            diis_u.push(u_raw.clone());
            diis_r.push(r_cur);

            let m = diis_u.len();
            let mut used_diis = false;
            if m >= 2 {
                let mut b = Mat::<f64>::zeros(m + 1, m + 1);
                let mut rhs_b = Col::<f64>::zeros(m + 1);
                for i in 0..m {
                    for j in i..m {
                        let dot: f64 = diis_r[i]
                            .iter()
                            .zip(diis_r[j].iter())
                            .map(|(a, b)| crate::linalg::dot(a.as_ref(), b.as_ref()))
                            .sum();
                        b[(i, j)] = dot;
                        b[(j, i)] = dot;
                    }
                    b[(i, m)] = -1.0;
                    b[(m, i)] = -1.0;
                }
                rhs_b[m] = -1.0;
                if let Some(sol) = crate::linalg::lu_solve_vec(&b, &rhs_b) {
                    let l1: f64 = (0..m).map(|i| sol[i].abs()).sum();
                    if l1.is_finite() && l1 < 20.0 {
                        for (p_idx, u_slot) in self.u_cache.iter_mut().enumerate().take(n_pairs) {
                            let mut acc = Col::<f64>::zeros(n);
                            for (i, du) in diis_u.iter().enumerate().take(m) {
                                acc += Scale(sol[i]) * &du[p_idx];
                            }
                            *u_slot = acc;
                        }
                        used_diis = true;
                    }
                }
            }
            if !used_diis {
                for (u_slot, ur) in self.u_cache.iter_mut().zip(u_raw.iter()) {
                    *u_slot = Scale(0.4) * &*u_slot + Scale(0.6) * ur;
                }
            }
        }

        let mut drho1 = Col::<f64>::zeros(n);
        for (p, u) in self.pairs.iter().zip(self.u_cache.iter()) {
            let psi_a = &orbitals[p.oi].psi;
            for i in 0..n {
                drho1[i] += p.c1 * psi_a[i] * u[i];
            }
        }
        let dv_dir_v = Scale(2.0 / 3.0) * crate::linalg::matvec(&g_k[1], &drho1);
        let alpha_core: f64 = -(2.0 / 3.0) * (0..n).map(|i| grid.r[i] * drho1[i]).sum::<f64>();
        let rpa_items = self.u_cache.iter().map(|u| RpaChannelItem { u: u.clone() }).collect();
        (alpha_core, crate::linalg::col_as_slice(&dv_dir_v).to_vec(), rpa_items)
    }
}

/// Precomputed static (`omega`-independent) RPA exchange kernels for a dipole-allowed
/// orbital-channel pair `(psi1, psi2)`, eliminating all `O(n^2)` Coulomb GEMMs during
/// frequency scans (`brentq` magic-wavelength evaluation).
pub(super) struct RpaDipolePairKernel {
    c1_val: f64,
    m1: usize,
    m2: usize,
    /// `(item_idx, m_x (n x m2))` where `m_x = sum_k (-coef_x) * (g_k[k] * (ob.psi .* psi2))`.
    x_blocks: Vec<(usize, Mat<f64>)>,
    /// `(item_idx, n_y (n x m1))` where `n_y = sum_k (-coef_y) * (g_k[k] * (ob.psi .* psi1))`.
    y_blocks: Vec<(usize, Mat<f64>)>,
}

impl RpaDipolePairKernel {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        lv1: usize,
        jv1_2: usize,
        psi1_mat: &Mat<f64>,
        lv2: usize,
        jv2_2: usize,
        psi2_mat: &Mat<f64>,
        core: &Vn2Core,
        g_k: &[Mat<f64>],
        rpa_pairs: &[RpaPairRec],
    ) -> Self {
        let m1 = psi1_mat.ncols();
        let m2 = psi2_mat.ncols();
        let n = psi1_mat.nrows();
        let c1_val = ck_j2(lv1, jv1_2, lv2, jv2_2, 1);
        if c1_val.abs() < 1.0e-14 || rpa_pairs.is_empty() {
            return Self { c1_val, m1, m2, x_blocks: Vec::new(), y_blocks: Vec::new() };
        }
        let k_max = g_k.len() - 1;
        // Cache `g_k[k] * (ob.psi .* psi2)` and `g_k[k] * (ob.psi .* psi1)` per `(oi, k)`
        let mut yk_p2: BTreeMap<(usize, usize), Mat<f64>> = BTreeMap::new();
        let mut yk_p1: BTreeMap<(usize, usize), Mat<f64>> = BTreeMap::new();
        let mut x_blocks = Vec::new();
        let mut y_blocks = Vec::new();

        for (idx, p) in rpa_pairs.iter().enumerate() {
            let ob = &core.orbitals[p.oi];
            let jb2 = (2.0 * ob.j).round() as usize;

            // X block: sum_k (-coef_x) * (g_k[k] * (ob.psi .* psi2))
            let kx_lo = lv1.abs_diff(p.lp).max(lv2.abs_diff(ob.l));
            let kx_hi = (lv1 + p.lp).min(lv2 + ob.l).min(k_max);
            let mut mx_opt: Option<Mat<f64>> = None;
            for (k, gk) in g_k.iter().enumerate().take(kx_hi + 1).skip(kx_lo) {
                if !(lv1 + p.lp + k).is_multiple_of(2) || !(lv2 + ob.l + k).is_multiple_of(2) {
                    continue;
                }
                let w6 = w6_2(jv1_2, 2, jv2_2, jb2, 2 * k, p.jp2);
                if w6 == 0.0 {
                    continue;
                }
                let ph = if ((p.jp2 + jb2) / 2 + k + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                let coef =
                    ph * w6 * ck_j2(lv1, jv1_2, p.lp, p.jp2, k) * ck_j2(ob.l, jb2, lv2, jv2_2, k);
                if coef.abs() > 1.0e-14 {
                    let yk = yk_p2.entry((p.oi, k)).or_insert_with(|| {
                        let mut ob_p2 = psi2_mat.clone();
                        for col in 0..m2 {
                            let dst = crate::linalg::mat_col_as_slice_mut(&mut ob_p2, col);
                            for (d, &p_val) in dst.iter_mut().zip(ob.psi.iter()) {
                                *d *= p_val;
                            }
                        }
                        crate::linalg::matmul(gk, &ob_p2)
                    });
                    let acc = mx_opt.get_or_insert_with(|| Mat::<f64>::zeros(n, m2));
                    crate::linalg::axpy_mat(acc, -coef, yk);
                }
            }
            if let Some(mx) = mx_opt {
                x_blocks.push((idx, mx));
            }

            // Y block: sum_k (-coef_y) * (g_k[k] * (ob.psi .* psi1))
            let ky_lo = lv1.abs_diff(ob.l).max(lv2.abs_diff(p.lp));
            let ky_hi = (lv1 + ob.l).min(lv2 + p.lp).min(k_max);
            let mut ny_opt: Option<Mat<f64>> = None;
            for (k, gk) in g_k.iter().enumerate().take(ky_hi + 1).skip(ky_lo) {
                if !(lv1 + ob.l + k).is_multiple_of(2) || !(lv2 + p.lp + k).is_multiple_of(2) {
                    continue;
                }
                let w6 = w6_2(jv1_2, 2, jv2_2, p.jp2, 2 * k, jb2);
                if w6 == 0.0 {
                    continue;
                }
                let ph = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                let coef =
                    ph * w6 * ck_j2(lv1, jv1_2, ob.l, jb2, k) * ck_j2(p.lp, p.jp2, lv2, jv2_2, k);
                if coef.abs() > 1.0e-14 {
                    let yk = yk_p1.entry((p.oi, k)).or_insert_with(|| {
                        let mut ob_p1 = psi1_mat.clone();
                        for col in 0..m1 {
                            let dst = crate::linalg::mat_col_as_slice_mut(&mut ob_p1, col);
                            for (d, &p_val) in dst.iter_mut().zip(ob.psi.iter()) {
                                *d *= p_val;
                            }
                        }
                        crate::linalg::matmul(gk, &ob_p1)
                    });
                    let acc = ny_opt.get_or_insert_with(|| Mat::<f64>::zeros(n, m1));
                    crate::linalg::axpy_mat(acc, -coef, yk);
                }
            }
            if let Some(ny) = ny_opt {
                y_blocks.push((idx, ny));
            }
        }
        Self { c1_val, m1, m2, x_blocks, y_blocks }
    }

    pub(super) fn eval(
        &self,
        psi1_mat: &Mat<f64>,
        psi2_mat: &Mat<f64>,
        grid: &FeDvr,
        dv_dir: &[f64],
        rpa_u: &[RpaChannelItem],
    ) -> Mat<f64> {
        if self.c1_val.abs() < 1.0e-14 {
            return Mat::zeros(self.m1, self.m2);
        }
        let n = grid.n();
        let mut r_psi2 = psi2_mat.clone();
        for col in 0..self.m2 {
            let dst = crate::linalg::mat_col_as_slice_mut(&mut r_psi2, col);
            for row in 0..n {
                dst[row] *= grid.r[row] + dv_dir[row];
            }
        }
        let mut d_mat = Scale(self.c1_val) * crate::linalg::matmul_tr_a(psi1_mat, &r_psi2);
        if rpa_u.is_empty() {
            return d_mat;
        }
        let mut p1_u = Mat::<f64>::zeros(n, self.m1);
        for (idx, mx) in &self.x_blocks {
            let u = crate::linalg::col_as_slice(&rpa_u[*idx].u);
            for col in 0..self.m1 {
                let src = crate::linalg::mat_col_as_slice(psi1_mat, col);
                let dst = crate::linalg::mat_col_as_slice_mut(&mut p1_u, col);
                for row in 0..n {
                    dst[row] = src[row] * u[row];
                }
            }
            crate::linalg::matmul_tr_a_add(&mut d_mat, 1.0, &p1_u, mx);
        }
        let mut u_p2 = Mat::<f64>::zeros(n, self.m2);
        for (idx, ny) in &self.y_blocks {
            let u = crate::linalg::col_as_slice(&rpa_u[*idx].u);
            for col in 0..self.m2 {
                let src = crate::linalg::mat_col_as_slice(psi2_mat, col);
                let dst = crate::linalg::mat_col_as_slice_mut(&mut u_p2, col);
                for row in 0..n {
                    dst[row] = src[row] * u[row];
                }
            }
            crate::linalg::matmul_tr_a_add(&mut d_mat, 1.0, ny, &u_p2);
        }
        d_mat
    }
}
