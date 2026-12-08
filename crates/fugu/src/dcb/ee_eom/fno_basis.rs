//! Virtual orbital selection for neutral excitation spectra.

use crate::dcb::all_order::{CoulombSpace, LccsdConfig};
use crate::dcb::bspline::l_from_kappa;
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::dcb::fno::{build_fno_coulomb_space_with_multipoles, FnoConfig};

/// Retain up to `retained_per_kappa` virtual radials per κ from the canonical
/// Dirac–Fock candidates. In each s, p and d channel the lowest virtual stays
/// canonical. The leading eigenvectors of the active closed-shell MP2 density
/// restricted to the orthogonal complement fill the remaining slots. The
/// projected Fock operator sets their semicanonical orbitals and energies.
///
/// # Panics
///
/// Panics when `retained_per_kappa` is zero.
pub fn build_neutral_fno_space(
    df: &DiracFockAtom,
    full: &CoulombSpace,
    cfg: &LccsdConfig,
    retained_per_kappa: usize,
) -> CoulombSpace {
    assert!(retained_per_kappa > 0, "the neutral FNO rank must be positive");
    let frozen_valence_by_kappa = full
        .virt_by_kap
        .keys()
        .filter(|&&kap| l_from_kappa(kap) <= cfg.l_max.min(2))
        .map(|&kap| (kap, 1))
        .collect();
    let fno = FnoConfig {
        l_max: cfg.l_max,
        n_virt_keep_per_kappa: retained_per_kappa,
        frozen_valence_by_kappa,
        core_weight: 1.0,
        valence_weight: 0.0,
        core_min_energy_au: cfg.core_min_energy_au,
        compute_fno_mp2_diagnostics: false,
        kernel_rank_tol: cfg.kernel_rank_tol,
        ..Default::default()
    };
    build_fno_coulomb_space_with_multipoles(df, full, &fno, cfg.k_max).cs_fno
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcb::all_order::ActiveOrb;
    use crate::dcb::dirac_fock::DcbConfig;
    use crate::dcb::fno::compute_mp2_virtual_rdm_core;
    use crate::linalg::symmetric_eigen;
    use colmat::Mat;

    fn overlap(a: &ActiveOrb, b: &ActiveOrb, weights: &[f64]) -> f64 {
        weights.iter().enumerate().map(|(i, w)| w * (a.p[i] * b.p[i] + a.q[i] * b.q[i])).sum()
    }

    #[test]
    fn neutral_fno_retains_spectroscopic_radials_and_diagonal_fock() {
        let mut atom_cfg = DcbConfig::coulomb_only(2, Some(4), 0);
        atom_cfg.n_spans = 18;
        atom_cfg.r_max = 24.0;
        atom_cfg.l_max = 3;
        let df = DiracFockAtom::solve(atom_cfg);
        assert!(df.scf_converged);
        let cfg = LccsdConfig { l_max: 3, n_virt_per_kappa: 6, k_max: 6, ..Default::default() };
        let full = CoulombSpace::build(&df, &cfg);
        let keep = 3;
        let retained = build_neutral_fno_space(&df, &full, &cfg, keep);
        let (density, _) = compute_mp2_virtual_rdm_core(&full);
        let mut max_retention_error = 0.0_f64;
        let mut max_overlap_error = 0.0_f64;
        let mut max_fock_error = 0.0_f64;
        let mut max_occupation_error = 0.0_f64;
        for kap in [-1, 1, -2, 2, -3, 3, -4] {
            let candidates = &full.virt_by_kap[&kap];
            let orbitals = &retained.virt_by_kap[&kap];
            assert_eq!(orbitals.len(), keep);
            let protected = usize::from(matches!(kap, -1 | 1 | -2 | 2 | -3));
            let coeff = Mat::from_fn(candidates.len(), keep, |m, i| {
                overlap(&full.orbs[candidates[m]], &retained.orbs[orbitals[i]], &df.grid.w)
            });
            if protected == 1 {
                let error = (coeff[(0, 0)].abs() - 1.0).abs();
                max_retention_error = max_retention_error.max(error);
                assert!(error < 1e-12, "lost lowest κ={kap} spinor");
            }
            for (i, &p) in orbitals.iter().enumerate() {
                for (j, &q) in orbitals.iter().enumerate() {
                    let ov = overlap(&retained.orbs[p], &retained.orbs[q], &df.grid.w);
                    let error = (ov - f64::from(i == j)).abs();
                    max_overlap_error = max_overlap_error.max(error);
                    assert!(error < 1e-12, "overlap κ={kap} ({i},{j})");
                    let fock: f64 = candidates
                        .iter()
                        .enumerate()
                        .map(|(m, &c)| coeff[(m, i)] * full.orbs[c].energy_au * coeff[(m, j)])
                        .sum();
                    let expected = if i == j { retained.orbs[p].energy_au } else { 0.0 };
                    let error = (fock - expected).abs();
                    max_fock_error = max_fock_error.max(error);
                    assert!(error < 1e-12, "Fock κ={kap} ({i},{j})");
                }
            }
            // A rank-k natural-orbital projector maximizes Tr(P D) on the
            // complementary radial space, also after the semicanonical rotation.
            let d = &density[&kap];
            let n = candidates.len() - protected;
            let secondary = Mat::from_fn(n, n, |i, j| d[(i + protected, j + protected)]);
            let (mut occupations, _) = symmetric_eigen(&secondary);
            occupations.sort_by(|a, b| b.total_cmp(a));
            let optimum: f64 = occupations.iter().take(keep - protected).sum();
            let mut captured = 0.0;
            for i in protected..keep {
                for row in protected..candidates.len() {
                    for col in protected..candidates.len() {
                        captured += coeff[(row, i)] * d[(row, col)] * coeff[(col, i)];
                    }
                }
            }
            assert!(optimum > 0.0);
            let error = (captured / optimum - 1.0).abs();
            max_occupation_error = max_occupation_error.max(error);
            assert!(error < 1e-12, "MP2 occupation κ={kap}");
        }
        eprintln!("Neutral FNO max errors: protected overlap {max_retention_error:.3e}, orthonormality {max_overlap_error:.3e}, Fock {max_fock_error:.3e} Ha, relative MP2 occupation {max_occupation_error:.3e}");
    }
}
