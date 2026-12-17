//! First-principles ab initio E1 radiative decay tables for divalent MQDT closed-channel
//! perturbers (`d ns`, `p np`, `d nd`, `d np`, `p ns`).
//!
//! For each closed-channel configuration `(core_shell, outer_l)` of a closed-core divalent atom
//! (`He, Mg, Ca, Sr, Ba`), this module constructs the neutral-screened Feshbach closed-channel
//! wavefunction by diagonalizing `Q H Q` inside the `(core, outer)` CI subspace of the
//! `Dirac-Fock + Sigma^(inf) + 4c-RPA + Brueckner Z-norm` two-valence CI space, aligns coupled
//! fine-structure doublets to exact `(l, s)j` phase conventions, and computes reduced E1
//! transition amplitudes `<Psi_f || D^(1)_RPA || phi_c>` to all lower CI eigenstates.
//!
//! Zero empirical dipole parameters and zero species-specific branching are used.

use super::bspline::DiracSpinor;
use super::ci_mbpt::{
    build_brueckner_z_norm, phase_f, CiSectorSolution, CiValenceOrbital, DivalentCiConfig,
    DivalentCiSpace, DivalentClock4cConfig, Rpa4cValenceDipoleCache,
};
use super::dirac_fock::{DcbConfig, DiracFockAtom};
/// Whether the closed-core CI+MBPT closed-channel perturber E1 solver supports this nuclear charge.
#[doc(hidden)]
pub fn closed_channel_e1_supported(z: u32) -> bool {
    matches!(z, 2 | 12 | 20 | 38 | 56)
}
use super::rpa4c::Rpa4cSolution;
use super::sigma_inf::{SigmaInfConfig, SigmaInfEngine};
use crate::angular::{wigner6j, wigner9j};
use crate::constants::HA_TO_CM;
use colmat::Mat;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::path::Path;

/// Basis and operator settings for the ab initio closed-channel E1 decay table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClosedChannelE1Config {
    pub r_max: f64,
    pub n_spans: usize,
    pub l_max: usize,
    pub l_ci: usize,
    pub n_orb_per_kappa: usize,
    pub n_orb_high_l: usize,
    pub dress_rpa: bool,
    pub brueckner_z_norm: bool,
}

impl Default for ClosedChannelE1Config {
    fn default() -> Self {
        Self {
            r_max: 26.0,
            n_spans: 24,
            l_max: 4,
            l_ci: 3,
            n_orb_per_kappa: 10,
            n_orb_high_l: 6,
            dress_rpa: true,
            brueckner_z_norm: true,
        }
    }
}

/// Identifier of an ab initio Feshbach closed-channel basis function.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ClosedChannelKey {
    /// Coupled fine-structure doublet `[d_{5/2} ns_{1/2}, d_{3/2} ns_{1/2}]` in `(J=2, even)`,
    /// phase-aligned to standard `(l, s)j` order `(d, s)` so MQDT amplitudes `(Z_0, Z_1)` combine
    /// coherently as `Z_0 d_0 + Z_1 d_1`.
    CoupledDsDoubletJ2,
    /// Single closed channel `(core_l, outer_l)` with definite `(J, parity, L, S)`.
    SingleLs { j: usize, parity: usize, core_l: usize, outer_l: usize, l_tot: usize, s_tot: usize },
}

/// One lower two-valence CI final eigenstate below the first ionization threshold.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClosedDecayFinal {
    pub j: usize,
    /// 0 for even, 1 for odd.
    pub parity: usize,
    pub root: usize,
    /// CI excitation energy relative to the `J=0` even ground state, in `cm^-1`.
    pub e_cm: f64,
}

/// Reduced E1 transition amplitudes from one closed channel (or coupled doublet) to lower CI states.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClosedChannelDecay {
    pub key: ClosedChannelKey,
    /// Feshbach closed-channel excitation energy relative to ground, in `cm^-1`.
    pub e_ci_cm: f64,
    /// Single-channel amplitudes `(final_idx, <final || D || phi_c>)` in `e a0`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dipoles: Vec<(usize, f64)>,
    /// Coupled-doublet amplitudes `(final_idx, d_c0, d_c1)` in `e a0`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coupled_dipoles: Vec<(usize, f64, f64)>,
}

/// Cached ab initio closed-channel E1 decay table for a divalent atom.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClosedChannelE1Table {
    pub z: u32,
    pub mass_number: u32,
    pub config: ClosedChannelE1Config,
    pub finals: Vec<ClosedDecayFinal>,
    pub channels: Vec<ClosedChannelDecay>,
}

impl ClosedChannelE1Table {
    /// Look up the decay entry for a given [`ClosedChannelKey`].
    pub fn channel(&self, key: &ClosedChannelKey) -> Option<&ClosedChannelDecay> {
        self.channels.iter().find(|ch| ch.key == *key)
    }
}

/// Parse an ionic core threshold label (e.g. `"4d_3/2"`, `"4d_5/2"`, `"5p_1/2"`, `"5p_3/2"`) into
/// its Dirac `kappa` quantum number, ignoring averages and open-core hole labels.
fn parse_ion_core_kappa(label: &str) -> Option<i32> {
    if label.ends_with("_avg") || label.contains("4f13") {
        return None;
    }
    if label.ends_with("p_1/2") {
        Some(1)
    } else if label.ends_with("p_3/2") {
        Some(-2)
    } else if label.ends_with("d_3/2") {
        Some(2)
    } else if label.ends_with("d_5/2") {
        Some(-3)
    } else {
        None
    }
}

/// Sign of the outermost significant lobe (`> 5%` of peak) of the large radial component `P(r)`.
fn outer_lobe_sign(p: &[f64]) -> f64 {
    let max_p = p.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    for &v in p.iter().rev() {
        if v.abs() > 0.05 * max_p {
            return if v >= 0.0 { 1.0 } else { -1.0 };
        }
    }
    1.0
}

/// Reduced E1 matrix element `<Psi_f(J_f, p_f) || D^(1) || Phi_i(J_i, p_i)>` between a CI sector
/// eigenstate `root_f` and an arbitrary CI vector `v_i` in the `(J_i, p_i)` CSF basis `csfs_i`.
#[allow(clippy::too_many_arguments)]
fn reduced_e1_vec(
    orbs: &[CiValenceOrbital],
    sol_f: &CiSectorSolution,
    root_f: usize,
    csfs_i: &[(usize, usize)],
    v_i: &[f64],
    j_i: usize,
    p_i: usize,
    d1: &Mat<f64>,
) -> f64 {
    let j_f = sol_f.j_tot;
    if sol_f.parity == p_i || j_f.abs_diff(j_i) > 1 || (j_f == 0 && j_i == 0) {
        return 0.0;
    }
    let mult = (((2 * j_f + 1) * (2 * j_i + 1)) as f64).sqrt();
    let (jf, ji) = (j_f as f64, j_i as f64);
    let eta = |a, b| if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };

    let mut by_spec = vec![Vec::new(); orbs.len()];
    for (row, &(c, d)) in csfs_i.iter().enumerate() {
        let w = v_i[row] * eta(c, d);
        if w != 0.0 {
            by_spec[d].push((c, w));
            by_spec[c].push((d, -phase_f(orbs[c].j + orbs[d].j - ji) * w));
        }
    }
    let contract = |active: usize, spec: usize| {
        let (ja, jb) = (orbs[active].j, orbs[spec].j);
        let mut s = 0.0;
        for &(c, w) in &by_spec[spec] {
            let dac = d1[(active, c)];
            if dac != 0.0 {
                s += w * wigner6j(ja, jf, jb, ji, orbs[c].j, 1.0) * dac;
            }
        }
        phase_f(ja + jb + ji + 1.0) * s
    };

    let mut amp = 0.0;
    for (row, &(a, b)) in sol_f.csfs.iter().enumerate() {
        let w = sol_f.eigvecs[(row, root_f)] * eta(a, b);
        if w != 0.0 {
            let ex = -phase_f(orbs[a].j + orbs[b].j - jf);
            amp += w * (contract(a, b) + ex * contract(b, a));
        }
    }
    mult * amp
}

/// Build and diagonalize the CI Hamiltonian restricted to a list of `(csf_row, sign)` entries.
fn solve_subspace_h(
    ci: &DivalentCiSpace,
    csfs: &[(usize, usize)],
    j_tot: usize,
    sub: &[(usize, f64)],
) -> (Vec<f64>, Mat<f64>) {
    let n = sub.len();
    let mut h = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        let (ra, sa) = sub[i];
        let (a, b) = csfs[ra];
        let ea = ci.orbs[a].energy_au + ci.orbs[b].energy_au;
        for j in i..n {
            let (rb, sb) = sub[j];
            let (c, d) = csfs[rb];
            let mut hij = sa * sb * ci.v_anti_j(a, b, c, d, j_tot);
            if i == j {
                hij += ea;
            }
            h[(i, j)] = hij;
            h[(j, i)] = hij;
        }
    }
    crate::linalg::symmetric_eigen(&h)
}

/// Phase factor converting a Dirac-Fock `(s, l)j` spinor to standard `(l, s)j` coupling:
/// `(-1)^{l + 1/2 - j}`.
fn sl_to_ls_phase(orb: &CiValenceOrbital) -> f64 {
    phase_f(orb.l as f64 + 0.5 - orb.j)
}

/// Exact `(l_a, 1/2)j_a, (l_b, 1/2)j_b -> (L, S)J` unitary recoupling coefficient.
fn jj_to_ls_coeff(
    la: usize,
    ja: f64,
    lb: usize,
    jb: f64,
    l_tot: usize,
    s_tot: usize,
    j_tot: usize,
) -> f64 {
    let pre =
        ((2.0 * ja + 1.0) * (2.0 * jb + 1.0) * ((2 * l_tot + 1) as f64) * ((2 * s_tot + 1) as f64))
            .sqrt();
    pre * wigner9j(la as f64, 0.5, ja, lb as f64, 0.5, jb, l_tot as f64, s_tot as f64, j_tot as f64)
}

/// Solve a single screened `(t_id, outer_kap)` channel and fix its phase to positive outer lobes
/// and `(l, s)j` coupling on both core and outer orbitals.
fn solve_screened_jj_ref(
    ci: &DivalentCiSpace,
    spinors: &[DiracSpinor],
    csfs: &[(usize, usize)],
    j_tot: usize,
    t_id: usize,
    outer_kap: i32,
    exclude_orb: Option<usize>,
) -> Option<Vec<f64>> {
    let jf = j_tot as f64;
    let ot = &ci.orbs[t_id];
    let mut sub = Vec::new();
    let mut outer_ids = Vec::new();
    for (row, &(a, b)) in csfs.iter().enumerate() {
        let cand = if a == t_id && ci.orbs[b].kappa == outer_kap {
            Some((b, 1.0))
        } else if b == t_id && ci.orbs[a].kappa == outer_kap {
            Some((a, -phase_f(ci.orbs[a].j + ot.j - jf)))
        } else {
            None
        };
        if let Some((m_id, sgn)) = cand {
            if exclude_orb != Some(m_id) {
                sub.push((row, sgn));
                outer_ids.push(m_id);
            }
        }
    }
    if sub.is_empty() {
        return None;
    }
    let (_evals, evecs) = solve_subspace_h(ci, csfs, j_tot, &sub);
    let nq = spinors[0].p.len();
    let mut p_out = vec![0.0; nq];
    for (i, &m_id) in outer_ids.iter().enumerate() {
        let c = evecs[(i, 0)];
        for (iq, val) in p_out.iter_mut().enumerate() {
            *val += c * spinors[m_id].p[iq];
        }
    }
    let fix = outer_lobe_sign(&p_out)
        * outer_lobe_sign(&spinors[t_id].p)
        * sl_to_ls_phase(ot)
        * sl_to_ls_phase(&ci.orbs[outer_ids[0]]);
    let mut v_full = vec![0.0; csfs.len()];
    for (i, &(row, sgn)) in sub.iter().enumerate() {
        v_full[row] = sgn * evecs[(i, 0)] * fix;
    }
    Some(v_full)
}

/// Build the coupled `(d_{5/2} ns, d_{3/2} ns)` `J=2` even Feshbach doublet, aligned via polar
/// orthogonalization onto the exact `(l, s)j` phase-fixed `jj` channels `[d_{5/2} ns, d_{3/2} ns]`.
fn solve_coupled_ds_doublet_j2(
    ci: &DivalentCiSpace,
    spinors: &[DiracSpinor],
    csfs_2p: &[(usize, usize)],
    id_s0: usize,
    id_d5: usize,
    id_d3: usize,
) -> Option<(f64, Vec<f64>, Vec<f64>)> {
    let v_ref0 = solve_screened_jj_ref(ci, spinors, csfs_2p, 2, id_d5, -1, Some(id_s0))?;
    let v_ref1 = solve_screened_jj_ref(ci, spinors, csfs_2p, 2, id_d3, -1, Some(id_s0))?;

    let mut sub = Vec::new();
    for (row, &(a, b)) in csfs_2p.iter().enumerate() {
        for t_id in [id_d5, id_d3] {
            let ot = &ci.orbs[t_id];
            let cand = if a == t_id && ci.orbs[b].kappa == -1 {
                Some((b, 1.0))
            } else if b == t_id && ci.orbs[a].kappa == -1 {
                Some((a, -phase_f(ci.orbs[a].j + ot.j - 2.0)))
            } else {
                None
            };
            if let Some((m_id, sgn)) = cand {
                if m_id != id_s0 {
                    sub.push((row, sgn));
                }
            }
        }
    }
    if sub.len() < 2 {
        return None;
    }
    let (evals, evecs) = solve_subspace_h(ci, csfs_2p, 2, &sub);
    let mut psi = [vec![0.0; csfs_2p.len()], vec![0.0; csfs_2p.len()]];
    for k in 0..2 {
        for (i, &(row, sgn)) in sub.iter().enumerate() {
            psi[k][row] += sgn * evecs[(i, k)];
        }
    }
    // 2x2 overlap P[c][k] = <v_ref_c | psi_k>, then polar-orthogonalize U = P (P^T P)^(-1/2).
    let mut p = [[0.0; 2]; 2];
    for (c, vref) in [&v_ref0, &v_ref1].iter().enumerate() {
        for k in 0..2 {
            p[c][k] = vref.iter().zip(psi[k].iter()).map(|(a, b)| a * b).sum();
        }
    }
    let mut gram = Mat::<f64>::zeros(2, 2);
    for a in 0..2 {
        for b in 0..2 {
            gram[(a, b)] = p[0][a] * p[0][b] + p[1][a] * p[1][b];
        }
    }
    let (ge, gv) = crate::linalg::symmetric_eigen(&gram);
    if ge[0] <= 1.0e-6 {
        return None;
    }
    let mut ginv = [[0.0; 2]; 2];
    for m in 0..2 {
        let s = 1.0 / ge[m].sqrt();
        for a in 0..2 {
            for b in 0..2 {
                ginv[a][b] += gv[(a, m)] * s * gv[(b, m)];
            }
        }
    }
    let mut u = [[0.0; 2]; 2];
    for c in 0..2 {
        for k in 0..2 {
            u[c][k] = p[c][0] * ginv[0][k] + p[c][1] * ginv[1][k];
        }
    }
    let mut v0 = vec![0.0; csfs_2p.len()];
    let mut v1 = vec![0.0; csfs_2p.len()];
    for i in 0..csfs_2p.len() {
        v0[i] = u[0][0] * psi[0][i] + u[0][1] * psi[1][i];
        v1[i] = u[1][0] * psi[0][i] + u[1][1] * psi[1][i];
    }
    Some((0.5 * (evals[0] + evals[1]), v0, v1))
}

/// Core target orbital IDs for angular momentum `core_l` (`1` for `p`, `2` for `d`).
fn core_target_ids(ci: &DivalentCiSpace, core_l: usize) -> Vec<usize> {
    let kappas: &[i32] = match core_l {
        1 => &[1, -2],
        2 => &[2, -3],
        _ => &[],
    };
    kappas.iter().filter_map(|&k| ci.target_orbital(k).map(|o| o.id)).collect()
}

/// Compute the total `LS` weight `|<L, S; J | psi>|^2` of an eigenstate `v_full` in a
/// `(core_ids, outer_l)` Feshbach block.
#[allow(clippy::too_many_arguments)]
fn ls_weight_in_block(
    ci: &DivalentCiSpace,
    spinors: &[DiracSpinor],
    csfs: &[(usize, usize)],
    v_full: &[f64],
    core_ids: &[usize],
    outer_l: usize,
    l_tot: usize,
    s_tot: usize,
    j_tot: usize,
) -> f64 {
    let jf = j_tot as f64;
    let core_l = ci.orbs[core_ids[0]].l;
    // Group outer orbitals by radial shell index `n_idx` (position within their kappa ladder)
    // so both fine-structure components of each outer radial shell combine coherently.
    let mut shell_index = vec![0usize; ci.orbs.len()];
    for ids in ci.orbs_by_kap.values() {
        for (rank, &oid) in ids.iter().enumerate() {
            shell_index[oid] = rank;
        }
    }
    let same_shell_amp = |a: usize, b: usize| -> f64 {
        let oa = &ci.orbs[a];
        let ob = &ci.orbs[b];
        if !(l_tot + s_tot).is_multiple_of(2) {
            return 0.0;
        }
        let ph = sl_to_ls_phase(oa)
            * sl_to_ls_phase(ob)
            * outer_lobe_sign(&spinors[a].p)
            * outer_lobe_sign(&spinors[b].p);
        let u = jj_to_ls_coeff(oa.l, oa.j, ob.l, ob.j, l_tot, s_tot, j_tot);
        let mult = if a == b { 1.0 } else { std::f64::consts::SQRT_2 };
        ph * mult * u
    };

    let mut amp_by_outer_shell: BTreeMap<(bool, usize), f64> = BTreeMap::new();
    for (row, &(a, b)) in csfs.iter().enumerate() {
        let c = v_full[row];
        if c.abs() < 1.0e-14 {
            continue;
        }
        let a_core = core_ids.contains(&a);
        let b_core = core_ids.contains(&b);
        if a_core && b_core && core_l == outer_l {
            *amp_by_outer_shell.entry((true, 0)).or_insert(0.0) += c * same_shell_amp(a, b);
        } else if a_core && ci.orbs[b].l == outer_l {
            let oa = &ci.orbs[a];
            let ob = &ci.orbs[b];
            let ph = sl_to_ls_phase(oa)
                * sl_to_ls_phase(ob)
                * outer_lobe_sign(&spinors[a].p)
                * outer_lobe_sign(&spinors[b].p);
            let u = jj_to_ls_coeff(oa.l, oa.j, ob.l, ob.j, l_tot, s_tot, j_tot);
            *amp_by_outer_shell.entry((false, shell_index[b])).or_insert(0.0) += c * ph * u;
        } else if b_core && ci.orbs[a].l == outer_l {
            let oa = &ci.orbs[a];
            let ob = &ci.orbs[b];
            let ex = -phase_f(oa.j + ob.j - jf);
            let ph = sl_to_ls_phase(ob)
                * sl_to_ls_phase(oa)
                * outer_lobe_sign(&spinors[b].p)
                * outer_lobe_sign(&spinors[a].p);
            let u = jj_to_ls_coeff(ob.l, ob.j, oa.l, oa.j, l_tot, s_tot, j_tot);
            *amp_by_outer_shell.entry((false, shell_index[a])).or_insert(0.0) += c * ex * ph * u;
        }
    }
    amp_by_outer_shell.values().map(|a| a * a).sum()
}

/// Solve a single-channel `(core_l, outer_l)` Feshbach block in `(j_tot, parity)` and select the
/// lowest root with dominant `(l_tot, s_tot)` `LS` projection.
#[allow(clippy::too_many_arguments)]
fn solve_single_ls_channel(
    ci: &DivalentCiSpace,
    spinors: &[DiracSpinor],
    csfs: &[(usize, usize)],
    id_s0: usize,
    j_tot: usize,
    core_l: usize,
    outer_l: usize,
    l_tot: usize,
    s_tot: usize,
) -> Option<(f64, Vec<f64>)> {
    let core_ids = core_target_ids(ci, core_l);
    if core_ids.is_empty() {
        return None;
    }
    // For `d^2` (both electrons in the localized core shell `core_l == 2 == outer_l`), restrict to
    // the valence `d^2` shell so higher box-continuum `(d, nd)` states do not contaminate `d^2`.
    let same_core_only = core_l == 2 && outer_l == 2;
    let mut sub = Vec::new();
    for (row, &(a, b)) in csfs.iter().enumerate() {
        if a == id_s0 || b == id_s0 {
            continue;
        }
        let a_core = core_ids.contains(&a);
        let b_core = core_ids.contains(&b);
        let keep = if same_core_only {
            a_core && b_core
        } else {
            (a_core && ci.orbs[b].l == outer_l) || (b_core && ci.orbs[a].l == outer_l)
        };
        if keep {
            sub.push((row, 1.0));
        }
    }
    if sub.is_empty() {
        return None;
    }
    let (evals, evecs) = solve_subspace_h(ci, csfs, j_tot, &sub);
    // Search only the lowest-shell multiplet (at most 6 roots) for the target `(L, S)` term.
    let n_check = evals.len().min(6);
    let mut best: Option<(usize, f64, Vec<f64>)> = None;
    for k in 0..n_check {
        let mut v_full = vec![0.0; csfs.len()];
        for (i, &(row, sgn)) in sub.iter().enumerate() {
            v_full[row] = sgn * evecs[(i, k)];
        }
        let w =
            ls_weight_in_block(ci, spinors, csfs, &v_full, &core_ids, outer_l, l_tot, s_tot, j_tot);
        if w >= 0.45 {
            return Some((evals[k], v_full));
        }
        if best.as_ref().is_none_or(|b| w > b.1) {
            best = Some((k, w, v_full));
        }
    }
    let (k, w, v_full) = best?;
    (w >= 0.15).then_some((evals[k], v_full))
}

/// Solve the first-principles closed-channel E1 decay table for a closed-core divalent atom.
pub fn solve_closed_channel_e1(
    z: u32,
    mass_number: u32,
    ip_cm: f64,
    excited_core_thresholds_cm: &BTreeMap<String, f64>,
    cfg: &ClosedChannelE1Config,
) -> Result<ClosedChannelE1Table, String> {
    if !closed_channel_e1_supported(z) {
        if !DivalentClock4cConfig::recommended_open_core_shells(z).is_empty() {
            return Err("open-core species are outside the closed-channel E1 solver domain".into());
        }
        return Err(format!("Z={z} is outside the closed-channel E1 solver domain"));
    }
    if mass_number == 0 || !ip_cm.is_finite() || ip_cm <= 0.0 {
        return Err("invalid isotope or ionization potential".into());
    }

    let mut df_cfg = DcbConfig::standard(z, Some(mass_number), 2);
    df_cfg.r_max = cfg.r_max;
    df_cfg.n_spans = cfg.n_spans;
    df_cfg.order_k = 8;
    df_cfg.n_gauss = 9;
    df_cfg.l_max = cfg.l_max;
    let df = DiracFockAtom::solve(df_cfg);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: cfg.l_max,
            n_virt_per_kappa: 16,
            n_omega: 10,
            core_min_energy_au: Some(-80.0),
            kernel_rank_tol: 1.0e-10,
            n_brueckner_orbs: 12,
            extrapolate_l_max: true,
            ..Default::default()
        },
    );

    // Build the bound two-valence CI+MBPT space (`sigma1_eval_at_threshold = false` so Brueckner
    // spinors are mutually consistent with `build_brueckner_z_norm`), anchoring ionic target
    // splittings relative to ground `ns_{1/2}` using the species' ionic thresholds.
    let mut ci_cfg = DivalentCiConfig {
        l_ci: cfg.l_ci,
        n_orb_per_kappa: cfg.n_orb_per_kappa,
        n_orb_high_l: cfg.n_orb_high_l,
        sigma1_eval_at_threshold: false,
        ..DivalentCiConfig::default()
    };
    let mut probe_cfg = ci_cfg.clone();
    probe_cfg.include_sigma2 = false;
    let ci_probe = DivalentCiSpace::build(&df, &eng, None, probe_cfg);
    if let Some(t_s) = ci_probe.target_orbital(-1) {
        let e_s = t_s.energy_au;
        ci_cfg.target_energies_override.insert(-1, e_s);
        for (label, &th_cm) in excited_core_thresholds_cm {
            if let Some(kap) = parse_ion_core_kappa(label) {
                if th_cm.is_finite() && th_cm > ip_cm {
                    ci_cfg.target_energies_override.insert(kap, e_s + (th_cm - ip_cm) / HA_TO_CM);
                }
            }
        }
    }
    let ci = DivalentCiSpace::build(&df, &eng, None, ci_cfg);
    let spinors = ci.brueckner_spinors(&df);
    let z_norm = cfg.brueckner_z_norm.then(|| build_brueckner_z_norm(&df, &eng, &ci));
    let d1 = if cfg.dress_rpa {
        let rpa = Rpa4cSolution::solve(&df, 1, 0.0);
        let cache = Rpa4cValenceDipoleCache::build(&df, &spinors);
        cache.build_dipole_matrix(&df, &rpa, &spinors, z_norm.as_ref())
    } else {
        let bare = Mat::from_fn(spinors.len(), spinors.len(), |a, b| {
            df.reduced_e1_df(&spinors[a], &spinors[b])
        });
        if let Some(z_mat) = &z_norm {
            crate::linalg::matmul(&crate::linalg::matmul(z_mat, &bare), z_mat)
        } else {
            bare
        }
    };

    // Solve bound two-valence CI final sectors `J = 0..=4`, both parities.
    let mut sectors: BTreeMap<(usize, usize), CiSectorSolution> = BTreeMap::new();
    let mut finals = Vec::new();
    let mut e_ground = 0.0;
    let e_cut_cm = ip_cm - 250.0;
    for j in 0..=4 {
        for parity in 0..=1 {
            let sec = ci.solve_sector(j, parity);
            if (j, parity) == (0, 0) {
                e_ground = *sec.energies_au.first().ok_or("empty CI ground sector")?;
            }
            for (root, &e_au) in sec.energies_au.iter().take(16).enumerate() {
                let e_cm = (e_au - e_ground) * HA_TO_CM;
                if e_cm <= e_cut_cm {
                    finals.push(ClosedDecayFinal { j, parity, root, e_cm });
                }
            }
            sectors.insert((j, parity), sec);
        }
    }

    let id_s0 = ci.target_orbital(-1).ok_or("missing ground s target orbital")?.id;
    let mut channels = Vec::new();
    let mut csfs_cache: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
    for j in 0..=3 {
        for parity in 0..=1 {
            csfs_cache.insert((j, parity), ci.enumerate_csfs(j, parity));
        }
    }

    // 1. Coupled `(d_{5/2} ns, d_{3/2} ns)` `J=2` even doublet (present whenever `d` core exists).
    if let (Some(td5), Some(td3)) = (ci.target_orbital(-3), ci.target_orbital(2)) {
        let csfs_2p = &csfs_cache[&(2, 0)];
        if let Some((e_au, v0, v1)) =
            solve_coupled_ds_doublet_j2(&ci, &spinors, csfs_2p, id_s0, td5.id, td3.id)
        {
            let mut coupled_dipoles = Vec::new();
            for (f_idx, f) in finals.iter().enumerate() {
                if f.parity != 1 || f.j.abs_diff(2) > 1 {
                    continue;
                }
                let sec = &sectors[&(f.j, f.parity)];
                let d0 = reduced_e1_vec(&ci.orbs, sec, f.root, csfs_2p, &v0, 2, 0, &d1);
                let d1_val = reduced_e1_vec(&ci.orbs, sec, f.root, csfs_2p, &v1, 2, 0, &d1);
                if d0.abs().max(d1_val.abs()) >= 1.0e-5 {
                    coupled_dipoles.push((f_idx, d0, d1_val));
                }
            }
            channels.push(ClosedChannelDecay {
                key: ClosedChannelKey::CoupledDsDoubletJ2,
                e_ci_cm: (e_au - e_ground) * HA_TO_CM,
                dipoles: Vec::new(),
                coupled_dipoles,
            });
        }
    }

    // 2. Standard single-channel Feshbach perturbers for alkaline-earth `S, P, D, F` series.
    let single_specs: &[(usize, usize, usize, usize, usize, usize)] = &[
        // (j, parity, core_l, outer_l, l_tot, s_tot)
        (2, 0, 1, 1, 2, 0), // p np ^1D_2
        (2, 0, 2, 2, 1, 1), // d^2  ^3P_2
        (0, 0, 2, 2, 0, 0), // d^2  ^1S_0
        (0, 0, 1, 1, 0, 0), // p np ^1S_0
        (1, 0, 1, 1, 0, 1), // p np ^3S_1
        (1, 0, 2, 0, 2, 1), // d ns ^3D_1
        (3, 0, 2, 0, 2, 1), // d ns ^3D_3
        (3, 0, 2, 2, 3, 1), // d^2  ^3F_3
        (1, 1, 2, 1, 1, 0), // d np ^1P_1
        (0, 1, 2, 1, 1, 1), // d np ^3P_0
        (1, 1, 2, 1, 1, 1), // d np ^3P_1
        (2, 1, 2, 1, 1, 1), // d np ^3P_2
        (3, 1, 2, 1, 3, 0), // d np ^1F_3
    ];
    for &(j, parity, core_l, outer_l, l_tot, s_tot) in single_specs {
        let csfs = &csfs_cache[&(j, parity)];
        if let Some((e_au, v_c)) =
            solve_single_ls_channel(&ci, &spinors, csfs, id_s0, j, core_l, outer_l, l_tot, s_tot)
        {
            let mut dipoles = Vec::new();
            for (f_idx, f) in finals.iter().enumerate() {
                if f.parity == parity || f.j.abs_diff(j) > 1 || (f.j == 0 && j == 0) {
                    continue;
                }
                let sec = &sectors[&(f.j, f.parity)];
                let d = reduced_e1_vec(&ci.orbs, sec, f.root, csfs, &v_c, j, parity, &d1);
                if d.abs() >= 1.0e-5 {
                    dipoles.push((f_idx, d));
                }
            }
            channels.push(ClosedChannelDecay {
                key: ClosedChannelKey::SingleLs { j, parity, core_l, outer_l, l_tot, s_tot },
                e_ci_cm: (e_au - e_ground) * HA_TO_CM,
                dipoles,
                coupled_dipoles: Vec::new(),
            });
        }
    }

    Ok(ClosedChannelE1Table { z, mass_number, config: cfg.clone(), finals, channels })
}

/// Load the closed-channel E1 table from disk cache, or solve and cache it on a miss.
#[cfg(not(target_arch = "wasm32"))]
pub fn solve_closed_channel_e1_cached(
    z: u32,
    mass_number: u32,
    ip_cm: f64,
    excited_core_thresholds_cm: &BTreeMap<String, f64>,
    cfg: &ClosedChannelE1Config,
    cache_dir: Option<&Path>,
) -> Result<ClosedChannelE1Table, String> {
    let solve = || solve_closed_channel_e1(z, mass_number, ip_cm, excited_core_thresholds_cm, cfg);
    let Some(dir) = cache_dir.filter(|_| closed_channel_e1_supported(z)) else {
        return solve();
    };
    let inputs =
        serde_json::to_vec(&(cfg, ip_cm, excited_core_thresholds_cm)).map_err(|e| e.to_string())?;
    let hash = crate::disk_cache::fnv1a(&inputs);
    let path = dir.join(format!("divalent_closed_e1_v1_z{z}_a{mass_number}_{hash:016x}.json"));
    if let Ok(bytes) = fs::read(&path) {
        if let Ok(table) = serde_json::from_slice::<ClosedChannelE1Table>(&bytes) {
            if table.z == z && table.mass_number == mass_number {
                return Ok(table);
            }
        }
    }
    let table = solve()?;
    if let Ok(bytes) = serde_json::to_vec(&table) {
        if let Ok(cached) = serde_json::from_slice::<ClosedChannelE1Table>(&bytes) {
            let _ = crate::disk_cache::write_atomic(&path, dir, &bytes);
            return Ok(cached);
        }
    }
    Ok(table)
}

#[cfg(target_arch = "wasm32")]
pub fn solve_closed_channel_e1_cached(
    z: u32,
    mass_number: u32,
    ip_cm: f64,
    excited_core_thresholds_cm: &BTreeMap<String, f64>,
    cfg: &ClosedChannelE1Config,
    _cache_dir: Option<&Path>,
) -> Result<ClosedChannelE1Table, String> {
    solve_closed_channel_e1(z, mass_number, ip_cm, excited_core_thresholds_cm, cfg)
}
