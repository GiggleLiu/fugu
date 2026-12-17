//! TDHF-screened Coulomb kernels, `k = 0` dynamical GW self-energy, and `Sigma_1` / `dSigma_1/dE`.

use super::*;

pub(super) fn sym_mat(m: &Mat<f64>) -> Mat<f64> {
    crate::linalg::symmetrize(m)
}

pub(super) fn build_tdhf_screened_kernels(
    core: &Vn2Core,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    alpha_d_tdhf_rpa: f64,
    k_max_scr: usize,
) -> (Vec<Mat<f64>>, Vec<Mat<f64>>, f64) {
    let n = grid.n();
    let mut w_k: Vec<Mat<f64>> = g_k.to_vec();
    let mut dw_k: Vec<Mat<f64>> = g_k.iter().map(|_| Mat::zeros(n, n)).collect();
    if core.orbitals.is_empty() || alpha_d_tdhf_rpa <= 0.0 {
        return (w_k, dw_k, 0.0);
    }

    let k_lim = k_max_scr.min(g_k.len() - 1);
    let pis: Vec<Mat<f64>> = (0..=k_lim)
        .into_par_iter()
        .map(|k| {
            let mut pi_k = Mat::<f64>::zeros(n, n);
            let pref = -2.0 / ((2 * k + 1) as f64);
            for oa in &core.orbitals {
                let ja2 = (2.0 * oa.j).round() as usize;
                for (&(ln, jn2), ch) in &core.channels {
                    let ck = ck_j2(oa.l, ja2, ln, jn2, k);
                    if ck.abs() < 1.0e-14 {
                        continue;
                    }
                    let nv = ch.evecs_virt.ncols();
                    let mut prod = Mat::<f64>::zeros(n, nv);
                    let mut prod_w = Mat::<f64>::zeros(n, nv);
                    for col in 0..nv {
                        let inv_de = 1.0 / (ch.evals_virt[col] - oa.energy_au);
                        for row in 0..n {
                            let p = oa.psi[row] * ch.evecs_virt[(row, col)];
                            prod[(row, col)] = p;
                            prod_w[(row, col)] = p * inv_de;
                        }
                    }
                    crate::linalg::matmul_tr_b_add(&mut pi_k, pref * ck * ck, &prod_w, &prod);
                }
            }
            pi_k
        })
        .collect();

    let pi1 = &pis[1];
    let g1 = &g_k[1];
    let r_vec = crate::linalg::col_from_slice(&grid.r);
    let pi1_g1 = crate::linalg::matmul(pi1, g1);
    let pi1_r = crate::linalg::matvec(pi1, &r_vec);
    let eye = Mat::<f64>::identity(n, n);

    let alpha_of_gamma = |gam: f64| -> f64 {
        let a = &eye - Scale(gam) * &pi1_g1;
        let sol = crate::linalg::lu_solve_vec(&a, &pi1_r).unwrap_or_else(|| Col::zeros(n));
        -crate::linalg::dot(r_vec.as_ref(), sol.as_ref())
    };

    let a_hf = alpha_of_gamma(0.0);
    let a_drpa = alpha_of_gamma(1.0);
    let gamma = if alpha_d_tdhf_rpa >= a_hf {
        0.0
    } else if alpha_d_tdhf_rpa <= a_drpa {
        1.0
    } else {
        brentq(|g| alpha_of_gamma(g) - alpha_d_tdhf_rpa, 0.0, 1.0, 1.0e-10)
    };

    for (k, pi_k) in pis.iter().enumerate() {
        let gk = &g_k[k];
        // k = 0 uses full direct monopole dRPA (gamma_0 = 1.0) in 2-body valence-valence Sigma_2;
        // k >= 1 uses ab initio dipole TDHF-RPA local-field factor gamma_lf!
        let gam_use = if k == 0 { 1.0 } else { gamma };
        let gk_pik = crate::linalg::matmul(gk, pi_k);
        let a = &eye - Scale(gam_use) * &gk_pik;
        let wk_raw = crate::linalg::lu_solve_mat(&a, gk).unwrap_or_else(|| gk.clone());
        let wk = sym_mat(&wk_raw);
        let dwk = sym_mat(&crate::linalg::matmul(&gk_pik, &wk));
        w_k[k] = wk;
        dw_k[k] = dwk;
    }
    (w_k, dw_k, gamma)
}

pub(super) type ChanKey = (usize, usize);
pub(super) type ChanPair = (ChanKey, ChanKey);
pub(super) type ActiveBasisMap = BTreeMap<ChanKey, (Vec<f64>, Mat<f64>)>;

pub(super) fn compute_k0_dyn_gw_sigma1(
    core: &Vn2Core,
    active_basis: &ActiveBasisMap,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    l_max_ci: usize,
    n_quad: usize,
    pauli_gamma0: f64,
) -> BTreeMap<ChanKey, Mat<f64>> {
    let mut out = BTreeMap::new();
    if core.orbitals.is_empty() {
        return out;
    }
    let k0_gw = K0DynGwKernel::new(
        grid.n(),
        &g_k[0],
        n_quad,
        pauli_gamma0,
        core.orbitals.iter().map(|oa| {
            let ja2 = (2.0 * oa.j).round() as usize;
            let ch = &core.channels[&(oa.l, ja2)];
            let ck = ck_j2(oa.l, ja2, oa.l, ja2, 0);
            (oa.psi.as_slice(), oa.energy_au, ck, ch.evals_virt.as_slice(), &ch.evecs_virt)
        }),
    );

    let mut chan_keys = Vec::new();
    for l in 0..=l_max_ci {
        for j2 in j2_list(l) {
            chan_keys.push((l, j2));
        }
    }

    let entries: Vec<((usize, usize), Mat<f64>)> = chan_keys
        .into_par_iter()
        .map(|(l, j2)| {
            let (ev_v, psi_v) = &active_basis[&(l, j2)];
            let ch_m = &core.channels[&(l, j2)];
            let s_dyn = k0_gw.eval_channel_sigma(
                ev_v[0],
                ch_m.n_occ,
                &ch_m.evals_all,
                &ch_m.evecs_all,
                psi_v,
            );
            ((l, j2), s_dyn)
        })
        .collect();

    for (k, v) in entries {
        out.insert(k, v);
    }
    out
}

#[allow(clippy::type_complexity)]
pub(super) fn build_sigma1_and_dsigma1(
    core: &Vn2Core,
    active_basis: &BTreeMap<(usize, usize), (Vec<f64>, Mat<f64>)>,
    grid: &FeDvr,
    g_k: &[Mat<f64>],
    w_k: &[Mat<f64>],
    l_max_ci: usize,
    pauli_gamma0: f64,
) -> (BTreeMap<(usize, usize), Mat<f64>>, BTreeMap<(usize, usize), Mat<f64>>) {
    let mut sigma_by_chan = BTreeMap::new();
    let mut dsigma_by_chan = BTreeMap::new();
    if core.orbitals.is_empty() {
        for (&key, (ev_s, _)) in active_basis {
            let m = ev_s.len();
            sigma_by_chan.insert(key, Mat::zeros(m, m));
            dsigma_by_chan.insert(key, Mat::zeros(m, m));
        }
        return (sigma_by_chan, dsigma_by_chan);
    }

    let k0_dyn =
        compute_k0_dyn_gw_sigma1(core, active_basis, grid, g_k, l_max_ci, 24, pauli_gamma0);
    let k_max = g_k.len() - 1;
    let n = grid.n();
    let chan_entries_ref: Vec<((usize, usize), &ChannelSpec)> =
        core.channels.iter().map(|(&k, v)| (k, v)).collect();
    let n_chans = chan_entries_ref.len();
    let n_core = core.orbitals.len();
    let k_screened: Vec<bool> =
        (0..=k_max).map(|k| (&w_k[k] - &g_k[k]).norm_max() > 1.0e-15).collect();

    // Exact radial zero-support `supp[ia]` for each core orbital (`|psi_a[r]| > 1e-16`),
    // cutting inner GEMM dimension from `n` (~153) to `15..85` for deep core shells with
    // zero approximation (`< 1e-15` exact!).
    let core_supp: Vec<Vec<usize>> = core
        .orbitals
        .iter()
        .map(|oa| (0..n).filter(|&r| oa.psi[r].abs() > 1.0e-16).collect())
        .collect();

    // Precompute compact `ac_supp[(ia, ic)]` of shape `nc x n_supp(ia)` (reused across all
    // valence channels and multipoles) and `yk_b_map`/`yk_s_map` for the 2h-1p Pauli loop.
    let ac_supp: Vec<Vec<Mat<f64>>> = (0..n_core)
        .into_par_iter()
        .map(|ia| {
            let oa = &core.orbitals[ia];
            let supp = &core_supp[ia];
            let ns = supp.len();
            (0..n_chans)
                .map(|ic| {
                    let ch = chan_entries_ref[ic].1;
                    let nc = ch.evecs_virt.ncols();
                    let mut m = Mat::<f64>::zeros(nc, ns);
                    for (si, &r) in supp.iter().enumerate() {
                        let pa = oa.psi[r];
                        let dst = crate::linalg::mat_col_as_slice_mut(&mut m, si);
                        for (col, d) in dst.iter_mut().enumerate().take(nc) {
                            *d = pa * ch.evecs_virt[(r, col)];
                        }
                    }
                    m
                })
                .collect()
        })
        .collect();

    let mut yk_jobs: Vec<(usize, usize, usize)> = Vec::new();
    for ia in 0..n_core {
        let la = core.orbitals[ia].l;
        let ja2 = (2.0 * core.orbitals[ia].j).round() as usize;
        for (ic, &((lc, jc2), _)) in chan_entries_ref.iter().enumerate() {
            let mut k = la.abs_diff(lc);
            let kh = (la + lc).min(k_max);
            while k <= kh {
                if ck_j2(la, ja2, lc, jc2, k).abs() > 1.0e-13 {
                    yk_jobs.push((ia, ic, k));
                }
                k += 2;
            }
        }
    }
    let yk_pairs: Vec<((usize, usize, usize), Mat<f64>, Mat<f64>)> = yk_jobs
        .into_par_iter()
        .map(|(ia, ic, k)| {
            let supp = &core_supp[ia];
            let ns = supp.len();
            let ac_s = &ac_supp[ia][ic];
            let mut gk_s = Mat::<f64>::zeros(ns, n);
            for col in 0..n {
                let src = crate::linalg::mat_col_as_slice(&g_k[k], col);
                let dst = crate::linalg::mat_col_as_slice_mut(&mut gk_s, col);
                for (si, &r) in supp.iter().enumerate() {
                    dst[si] = src[r];
                }
            }
            let yk_b_t = crate::linalg::matmul(ac_s, &gk_s);
            let yk_s_t = if k_screened[k] {
                let mut wk_s = Mat::<f64>::zeros(ns, n);
                for col in 0..n {
                    let src = crate::linalg::mat_col_as_slice(&w_k[k], col);
                    let dst = crate::linalg::mat_col_as_slice_mut(&mut wk_s, col);
                    for (si, &r) in supp.iter().enumerate() {
                        dst[si] = src[r];
                    }
                }
                crate::linalg::matmul(ac_s, &wk_s)
            } else {
                yk_b_t.clone()
            };
            ((ia, ic, k), yk_b_t, yk_s_t)
        })
        .collect();

    let mut yk_b_map: BTreeMap<(usize, usize, usize), Mat<f64>> = BTreeMap::new();
    let mut yk_s_map: BTreeMap<(usize, usize, usize), Mat<f64>> = BTreeMap::new();
    for (key, yb, ys) in yk_pairs {
        yk_b_map.insert(key, yb);
        yk_s_map.insert(key, ys);
    }

    let mut val_keys = Vec::new();
    for l in 0..=l_max_ci {
        for j2 in j2_list(l) {
            val_keys.push((l, j2));
        }
    }
    let n_val = val_keys.len();

    // Associative re-parenthesization: precompute `gv_b[iv_k][ic][k] = g_k[k] * vm_t[ic]` and
    // `gv_s[iv_k][ic][k] = w_k[k] * vm_t[ic]` ONCE per `(val_key, ic, k)` across all cores `ia`!
    struct ValPrep {
        l: usize,
        j2: usize,
        mv: usize,
        e_ref: f64,
        ks_vm_by_c: Vec<Vec<usize>>,
        gv_b: BTreeMap<(usize, usize), Mat<f64>>,
        gv_s: BTreeMap<(usize, usize), Mat<f64>>,
    }

    let val_preps: Vec<ValPrep> = val_keys
        .par_iter()
        .map(|&(l, j2)| {
            let (ev_v, psi_v) = &active_basis[&(l, j2)];
            let mv = ev_v.len();
            let e_ref = ev_v[0];
            let mut ks_vm_by_c: Vec<Vec<usize>> = vec![Vec::new(); n_chans];
            let mut gv_b = BTreeMap::new();
            let mut gv_s = BTreeMap::new();
            for (ic, &((lm, jm2), ch_m)) in chan_entries_ref.iter().enumerate() {
                let mut ks_vm = Vec::new();
                let mut k = l.abs_diff(lm);
                let kh = (l + lm).min(k_max);
                while k <= kh {
                    if ck_j2(l, j2, lm, jm2, k).abs() > 1.0e-13 {
                        ks_vm.push(k);
                    }
                    k += 2;
                }
                if !ks_vm.is_empty() {
                    let nm = ch_m.evecs_virt.ncols();
                    let mut vm_t = Mat::<f64>::zeros(n, nm * mv);
                    for iv in 0..mv {
                        let pv = crate::linalg::mat_col_as_slice(psi_v, iv);
                        for im in 0..nm {
                            let cm = crate::linalg::mat_col_as_slice(&ch_m.evecs_virt, im);
                            let dst = crate::linalg::mat_col_as_slice_mut(&mut vm_t, iv * nm + im);
                            for row in 0..n {
                                dst[row] = pv[row] * cm[row];
                            }
                        }
                    }
                    for &k in &ks_vm {
                        gv_b.insert((ic, k), crate::linalg::matmul(&g_k[k], &vm_t));
                        if k_screened[k] {
                            gv_s.insert((ic, k), crate::linalg::matmul(&w_k[k], &vm_t));
                        }
                    }
                    ks_vm_by_c[ic] = ks_vm;
                }
            }
            ValPrep { l, j2, mv, e_ref, ks_vm_by_c, gv_b, gv_s }
        })
        .collect();

    // Parallelize 2p-1h diagrams across ALL `(val_idx, ia)` tasks (`n_val * n_core` balanced jobs)
    // using upper-triangle `im_c <= in_c` symmetry (zero duplicate exchange GEMMs!) and exact
    // radial zero-support slicing on `ac_supp * gv_a`!
    let jobs_2p1h: Vec<(usize, usize)> =
        (0..n_val).flat_map(|vi| (0..n_core).map(move |ia| (vi, ia))).collect();

    let slice_rows = |src: &Mat<f64>, supp: &[usize]| -> Mat<f64> {
        let ns = supp.len();
        let nc = src.ncols();
        let mut out = Mat::<f64>::zeros(ns, nc);
        for col in 0..nc {
            let sc = crate::linalg::mat_col_as_slice(src, col);
            let dc = crate::linalg::mat_col_as_slice_mut(&mut out, col);
            for (si, &r) in supp.iter().enumerate() {
                dc[si] = sc[r];
            }
        }
        out
    };

    let contrib_2p1h: Vec<(usize, Mat<f64>, Mat<f64>)> = jobs_2p1h
        .into_par_iter()
        .map(|(vi, ia)| {
            let vp = &val_preps[vi];
            let (l, j2, mv, e_ref) = (vp.l, vp.j2, vp.mv, vp.e_ref);
            let inv_2j1 = 1.0 / ((j2 + 1) as f64);
            let oa = &core.orbitals[ia];
            let la = oa.l;
            let ja2 = (2.0 * oa.j).round() as usize;
            let ea = oa.energy_au;
            let supp = &core_supp[ia];

            let mut sig = Mat::<f64>::zeros(mv, mv);
            let mut dsig = Mat::<f64>::zeros(mv, mv);

            // Row-slice `gv_b` and `gv_s` to `supp[ia]` once per `(vi, ia)`
            let mut gv_b_a: BTreeMap<(usize, usize), Mat<f64>> = BTreeMap::new();
            let mut gv_s_a: BTreeMap<(usize, usize), Mat<f64>> = BTreeMap::new();
            for (&key, mat) in &vp.gv_b {
                gv_b_a.insert(key, slice_rows(mat, supp));
            }
            for (&key, mat) in &vp.gv_s {
                gv_s_a.insert(key, slice_rows(mat, supp));
            }

            for im_c in 0..n_chans {
                let ((lm, jm2), ch_m) = chan_entries_ref[im_c];
                let nm = ch_m.evecs_virt.ncols();
                for in_c in im_c..n_chans {
                    let ((ln, jn2), ch_n) = chan_entries_ref[in_c];
                    let nn = ch_n.evecs_virt.ncols();

                    let ks_mn: Vec<usize> = vp.ks_vm_by_c[im_c]
                        .iter()
                        .copied()
                        .filter(|&k| {
                            (la + ln + k).is_multiple_of(2)
                                && ck_j2(la, ja2, ln, jn2, k).abs() > 1.0e-13
                        })
                        .collect();
                    let ks_nm: Vec<usize> = if im_c == in_c {
                        ks_mn.clone()
                    } else {
                        vp.ks_vm_by_c[in_c]
                            .iter()
                            .copied()
                            .filter(|&kp| {
                                (la + lm + kp).is_multiple_of(2)
                                    && ck_j2(la, ja2, lm, jm2, kp).abs() > 1.0e-13
                            })
                            .collect()
                    };
                    if ks_mn.is_empty() && ks_nm.is_empty() {
                        continue;
                    }

                    let mn = nm * nn;
                    let mut inv_den_mn = vec![0.0; mn];
                    let mut d_inv_den_mn = vec![0.0; mn];
                    for (im, &em) in ch_m.evals_virt.iter().enumerate().take(nm) {
                        let base = im * nn;
                        for (in_, &en) in ch_n.evals_virt.iter().enumerate().take(nn) {
                            let d = 1.0 / (e_ref + ea - em - en);
                            inv_den_mn[base + in_] = d;
                            d_inv_den_mn[base + in_] = -(d * d);
                        }
                    }

                    let need_ex = !ks_mn.is_empty() && !ks_nm.is_empty();
                    let mut mn_saved: Vec<(usize, f64, Vec<f64>, Vec<f64>, Vec<f64>)> =
                        if need_ex { Vec::with_capacity(ks_mn.len()) } else { Vec::new() };

                    // Direct `(im_c, in_c)` (zero-copy flat `mb` and `ms`!)
                    for &k in &ks_mn {
                        let ang = (if k.is_multiple_of(2) { 1.0 } else { -1.0 })
                            * ck_j2(l, j2, lm, jm2, k)
                            * ck_j2(la, ja2, ln, jn2, k);
                        let mb_flat = crate::linalg::matmul_to_flat_col_major(
                            &ac_supp[ia][in_c],
                            &gv_b_a[&(im_c, k)],
                        );
                        let ms_flat = if k_screened[k] {
                            crate::linalg::matmul_to_flat_col_major(
                                &ac_supp[ia][in_c],
                                &gv_s_a[&(im_c, k)],
                            )
                        } else {
                            mb_flat.clone()
                        };
                        let mut xsd_flat = vec![0.0; mn * mv];
                        let mut dxsd_flat = vec![0.0; mn * mv];
                        for iv in 0..mv {
                            let off = iv * mn;
                            let ms_s = &ms_flat[off..off + mn];
                            let xsd_s = &mut xsd_flat[off..off + mn];
                            let dxsd_s = &mut dxsd_flat[off..off + mn];
                            for idx in 0..mn {
                                let vs = ang * ms_s[idx];
                                xsd_s[idx] = vs * inv_den_mn[idx];
                                dxsd_s[idx] = vs * d_inv_den_mn[idx];
                            }
                        }
                        let scale_ang = (inv_2j1 / ((2 * k + 1) as f64)) * ang;
                        if k > 0 {
                            crate::linalg::matmul_flat_tr_a_add(
                                &mut sig, scale_ang, &mb_flat, &xsd_flat, mn, mv, mv,
                            );
                        }
                        crate::linalg::matmul_flat_tr_a_add(
                            &mut dsig, scale_ang, &mb_flat, &dxsd_flat, mn, mv, mv,
                        );
                        if need_ex {
                            mn_saved.push((k, ang, mb_flat, xsd_flat, dxsd_flat));
                        }
                    }

                    if im_c == in_c {
                        // Diagonal channel pair: reuse `mn_saved` directly for exchange (zero extra GEMM!)
                        let mut xe_flat = vec![0.0; mn * mv];
                        for &(kp, ang_kp, ref mb_kp, _, _) in &mn_saved {
                            for iv in 0..mv {
                                let off = iv * mn;
                                for in_ in 0..nn {
                                    let src_base = off + in_ * nm;
                                    for im in 0..nm {
                                        xe_flat[off + im * nn + in_] =
                                            ang_kp * mb_kp[src_base + im];
                                    }
                                }
                            }
                            for &(k, _, _, ref xsd, ref dxsd) in &mn_saved {
                                let w6 = w6_2(j2, jm2, 2 * k, ja2, jn2, 2 * kp);
                                if w6.abs() > 1.0e-14 {
                                    let mut p1 = Mat::<f64>::zeros(mv, mv);
                                    let mut p2 = Mat::<f64>::zeros(mv, mv);
                                    crate::linalg::matmul_flat_tr_a_add(
                                        &mut p1, 1.0, xsd, &xe_flat, mn, mv, mv,
                                    );
                                    crate::linalg::matmul_flat_tr_a_add(
                                        &mut p2, 1.0, dxsd, &xe_flat, mn, mv, mv,
                                    );
                                    sig += Scale(inv_2j1 * w6) * sym_mat(&p1);
                                    dsig += Scale(inv_2j1 * w6) * sym_mat(&p2);
                                }
                            }
                        }
                    } else {
                        // Off-diagonal `im_c < in_c`: compute direct `(in_c, im_c)` AND BOTH exchanges
                        // `(im_c, in_c)` and `(in_c, im_c)` with ZERO duplicate exchange GEMMs!
                        let mut inv_den_nm = vec![0.0; mn];
                        let mut d_inv_den_nm = vec![0.0; mn];
                        for im in 0..nm {
                            for in_ in 0..nn {
                                inv_den_nm[in_ * nm + im] = inv_den_mn[im * nn + in_];
                                d_inv_den_nm[in_ * nm + im] = d_inv_den_mn[im * nn + in_];
                            }
                        }
                        let mut nm_saved: Vec<(usize, Vec<f64>, Vec<f64>)> =
                            if need_ex { Vec::with_capacity(ks_nm.len()) } else { Vec::new() };
                        let mut xe_mn_flat = if need_ex { vec![0.0; mn * mv] } else { Vec::new() };

                        for &kp in &ks_nm {
                            let ang_kp = (if kp.is_multiple_of(2) { 1.0 } else { -1.0 })
                                * ck_j2(l, j2, ln, jn2, kp)
                                * ck_j2(la, ja2, lm, jm2, kp);
                            let mb_sw = crate::linalg::matmul_to_flat_col_major(
                                &ac_supp[ia][im_c],
                                &gv_b_a[&(in_c, kp)],
                            );
                            let ms_sw = if k_screened[kp] {
                                crate::linalg::matmul_to_flat_col_major(
                                    &ac_supp[ia][im_c],
                                    &gv_s_a[&(in_c, kp)],
                                )
                            } else {
                                mb_sw.clone()
                            };
                            let mut xsd_nm = vec![0.0; mn * mv];
                            let mut dxsd_nm = vec![0.0; mn * mv];
                            for iv in 0..mv {
                                let off = iv * mn;
                                let ms_s = &ms_sw[off..off + mn];
                                let xsd_s = &mut xsd_nm[off..off + mn];
                                let dxsd_s = &mut dxsd_nm[off..off + mn];
                                for idx in 0..mn {
                                    let vs = ang_kp * ms_s[idx];
                                    xsd_s[idx] = vs * inv_den_nm[idx];
                                    dxsd_s[idx] = vs * d_inv_den_nm[idx];
                                }
                            }
                            let scale_ang = (inv_2j1 / ((2 * kp + 1) as f64)) * ang_kp;
                            if kp > 0 {
                                crate::linalg::matmul_flat_tr_a_add(
                                    &mut sig, scale_ang, &mb_sw, &xsd_nm, mn, mv, mv,
                                );
                            }
                            crate::linalg::matmul_flat_tr_a_add(
                                &mut dsig, scale_ang, &mb_sw, &dxsd_nm, mn, mv, mv,
                            );

                            if need_ex {
                                // Exchange `(im_c, in_c)` using already-computed `mb_sw`!
                                for iv in 0..mv {
                                    let off = iv * mn;
                                    for in_ in 0..nn {
                                        let src_base = off + in_ * nm;
                                        for im in 0..nm {
                                            xe_mn_flat[off + im * nn + in_] =
                                                ang_kp * mb_sw[src_base + im];
                                        }
                                    }
                                }
                                for &(k, _, _, ref xsd, ref dxsd) in &mn_saved {
                                    let w6 = w6_2(j2, jm2, 2 * k, ja2, jn2, 2 * kp);
                                    if w6.abs() > 1.0e-14 {
                                        let mut p1 = Mat::<f64>::zeros(mv, mv);
                                        let mut p2 = Mat::<f64>::zeros(mv, mv);
                                        crate::linalg::matmul_flat_tr_a_add(
                                            &mut p1,
                                            1.0,
                                            xsd,
                                            &xe_mn_flat,
                                            mn,
                                            mv,
                                            mv,
                                        );
                                        crate::linalg::matmul_flat_tr_a_add(
                                            &mut p2,
                                            1.0,
                                            dxsd,
                                            &xe_mn_flat,
                                            mn,
                                            mv,
                                            mv,
                                        );
                                        sig += Scale(inv_2j1 * w6) * sym_mat(&p1);
                                        dsig += Scale(inv_2j1 * w6) * sym_mat(&p2);
                                    }
                                }
                                nm_saved.push((kp, xsd_nm, dxsd_nm));
                            }
                        }

                        if need_ex {
                            // Exchange `(in_c, im_c)` using already-computed `mb_mn`!
                            let mut xe_nm_flat = vec![0.0; mn * mv];
                            for &(k, ang_k, ref mb_mn, _, _) in &mn_saved {
                                for iv in 0..mv {
                                    let off = iv * mn;
                                    for im in 0..nm {
                                        let src_base = off + im * nn;
                                        for in_ in 0..nn {
                                            xe_nm_flat[off + in_ * nm + im] =
                                                ang_k * mb_mn[src_base + in_];
                                        }
                                    }
                                }
                                for &(kp, ref xsd_nm, ref dxsd_nm) in &nm_saved {
                                    let w6 = w6_2(j2, jn2, 2 * kp, ja2, jm2, 2 * k);
                                    if w6.abs() > 1.0e-14 {
                                        let mut p1 = Mat::<f64>::zeros(mv, mv);
                                        let mut p2 = Mat::<f64>::zeros(mv, mv);
                                        crate::linalg::matmul_flat_tr_a_add(
                                            &mut p1,
                                            1.0,
                                            xsd_nm,
                                            &xe_nm_flat,
                                            mn,
                                            mv,
                                            mv,
                                        );
                                        crate::linalg::matmul_flat_tr_a_add(
                                            &mut p2,
                                            1.0,
                                            dxsd_nm,
                                            &xe_nm_flat,
                                            mn,
                                            mv,
                                            mv,
                                        );
                                        sig += Scale(inv_2j1 * w6) * sym_mat(&p1);
                                        dsig += Scale(inv_2j1 * w6) * sym_mat(&p2);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            (vi, sig, dsig)
        })
        .collect();

    // 2h-1p Pauli-blocking diagrams (c + d) in parallel over valence channels
    let mut sig_by_vi: Vec<Mat<f64>> = val_keys.iter().map(|key| k0_dyn[key].clone()).collect();
    let mut dsig_by_vi: Vec<Mat<f64>> =
        val_preps.iter().map(|vp| Mat::<f64>::zeros(vp.mv, vp.mv)).collect();
    for (vi, s, ds) in contrib_2p1h {
        sig_by_vi[vi] += &s;
        dsig_by_vi[vi] += &ds;
    }

    let results_2h1p: Vec<(usize, Mat<f64>, Mat<f64>)> = (0..n_val)
        .into_par_iter()
        .map(|vi| {
            let (l, j2) = val_keys[vi];
            let (ev_v, psi_v) = &active_basis[&(l, j2)];
            let mv = ev_v.len();
            let e_ref = ev_v[0];
            let inv_2j1 = 1.0 / ((j2 + 1) as f64);
            let mut sig = Mat::<f64>::zeros(mv, mv);
            let mut dsig = Mat::<f64>::zeros(mv, mv);

            // 2h-1p Pauli blocking diagrams (c + d) reusing precomputed `yk_b_map`/`yk_s_map`
            let mut va_prod_by_c: Vec<Mat<f64>> = Vec::with_capacity(n_core);
            for oa in &core.orbitals {
                let mut va_t = Mat::<f64>::zeros(mv, n);
                for iv in 0..mv {
                    let pv = crate::linalg::mat_col_as_slice(psi_v, iv);
                    for row in 0..n {
                        va_t[(iv, row)] = oa.psi[row] * pv[row];
                    }
                }
                va_prod_by_c.push(va_t);
            }
            for (ia, oa) in core.orbitals.iter().enumerate() {
                let la = oa.l;
                let ja2 = (2.0 * oa.j).round() as usize;
                let ea = oa.energy_au;
                let va_prod_t = &va_prod_by_c[ia];
                for (ib, ob) in core.orbitals.iter().enumerate() {
                    let lb = ob.l;
                    let jb2 = (2.0 * ob.j).round() as usize;
                    let eb = ob.energy_au;
                    let vb_prod_t = &va_prod_by_c[ib];
                    for (im_c, &((lm, jm2), ch_m)) in chan_entries_ref.iter().enumerate() {
                        let mut ks_va = Vec::new();
                        let mut k = l.abs_diff(la);
                        let kh = (l + la).min(k_max);
                        while k <= kh {
                            if (lm + lb + k).is_multiple_of(2)
                                && ck_j2(l, j2, la, ja2, k).abs() > 1.0e-13
                                && ck_j2(lm, jm2, lb, jb2, k).abs() > 1.0e-13
                            {
                                ks_va.push(k);
                            }
                            k += 2;
                        }
                        if ks_va.is_empty() {
                            continue;
                        }
                        let nm = ch_m.evecs_virt.ncols();
                        let inv_den: Vec<f64> = ch_m
                            .evals_virt
                            .iter()
                            .map(|&em| 1.0 / (ea + eb - em - e_ref))
                            .collect();
                        let d_inv_den: Vec<f64> = inv_den.iter().map(|&d| d * d).collect();

                        let mut x_dir_s: Vec<(usize, Mat<f64>)> = Vec::with_capacity(ks_va.len());
                        for &k in &ks_va {
                            let ang = (if k.is_multiple_of(2) { 1.0 } else { -1.0 })
                                * ck_j2(l, j2, la, ja2, k)
                                * ck_j2(lm, jm2, lb, jb2, k);
                            let xb = Scale(ang)
                                * crate::linalg::matmul_tr_b(va_prod_t, &yk_b_map[&(ib, im_c, k)]);
                            let xs = Scale(ang)
                                * crate::linalg::matmul_tr_b(va_prod_t, &yk_s_map[&(ib, im_c, k)]);
                            let mut xb_d = Mat::<f64>::zeros(mv, nm);
                            let mut xb_dd = Mat::<f64>::zeros(mv, nm);
                            for col in 0..nm {
                                let d = inv_den[col];
                                let dd = d_inv_den[col];
                                for row in 0..mv {
                                    xb_d[(row, col)] = xb[(row, col)] * d;
                                    xb_dd[(row, col)] = xb[(row, col)] * dd;
                                }
                            }
                            let scale = inv_2j1 / ((2 * k + 1) as f64);
                            if k > 0 {
                                crate::linalg::matmul_tr_b_add(&mut sig, -scale, &xb_d, &xs);
                            }
                            crate::linalg::matmul_tr_b_add(&mut dsig, -scale, &xb_dd, &xs);
                            x_dir_s.push((k, xs));
                        }

                        let mut ks_vb = Vec::new();
                        let mut kp = l.abs_diff(lb);
                        let kph = (l + lb).min(k_max);
                        while kp <= kph {
                            if (lm + la + kp).is_multiple_of(2)
                                && ck_j2(l, j2, lb, jb2, kp).abs() > 1.0e-13
                                && ck_j2(lm, jm2, la, ja2, kp).abs() > 1.0e-13
                            {
                                ks_vb.push(kp);
                            }
                            kp += 2;
                        }
                        if !ks_vb.is_empty() {
                            let mut xex: Vec<(usize, Mat<f64>)> = Vec::with_capacity(ks_vb.len());
                            for &kp in &ks_vb {
                                let ang_ex = (if kp.is_multiple_of(2) { 1.0 } else { -1.0 })
                                    * ck_j2(l, j2, lb, jb2, kp)
                                    * ck_j2(lm, jm2, la, ja2, kp);
                                let xe = Scale(ang_ex)
                                    * crate::linalg::matmul_tr_b(
                                        vb_prod_t,
                                        &yk_b_map[&(ia, im_c, kp)],
                                    );
                                xex.push((kp, xe));
                            }
                            for (k, xs) in &x_dir_s {
                                let mut xs_d = Mat::<f64>::zeros(mv, nm);
                                let mut xs_dd = Mat::<f64>::zeros(mv, nm);
                                for col in 0..nm {
                                    let d = inv_den[col];
                                    let dd = d_inv_den[col];
                                    for row in 0..mv {
                                        xs_d[(row, col)] = xs[(row, col)] * d;
                                        xs_dd[(row, col)] = xs[(row, col)] * dd;
                                    }
                                }
                                for (kp, xe) in &xex {
                                    let w6 = w6_2(j2, ja2, 2 * k, jm2, jb2, 2 * kp);
                                    if w6.abs() > 1.0e-14 {
                                        sig -= Scale(inv_2j1 * w6)
                                            * sym_mat(&crate::linalg::matmul_tr_b(&xs_d, xe));
                                        dsig -= Scale(inv_2j1 * w6)
                                            * sym_mat(&crate::linalg::matmul_tr_b(&xs_dd, xe));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            (vi, sig, dsig)
        })
        .collect();

    for (vi, s, ds) in results_2h1p {
        sig_by_vi[vi] += &s;
        dsig_by_vi[vi] += &ds;
        sigma_by_chan.insert(val_keys[vi], sym_mat(&sig_by_vi[vi]));
        dsigma_by_chan.insert(val_keys[vi], sym_mat(&dsig_by_vi[vi]));
    }
    (sigma_by_chan, dsigma_by_chan)
}
