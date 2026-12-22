//! Connected perturbative triples for one-valence attachment.
#[cfg(test)]
use super::{connected, magnetic};
use super::{ea_spherical, spin_orbitals, CoreTriples};
use crate::dcb::cc::ea::{EaHamiltonian, EaRoot};
use crate::dcb::cc::solver;
use anyhow::{ensure, Result};

/// Additive corrections to the EA eigenvalue in Hartree.
#[derive(Debug, Default, Clone, Copy)]
pub struct EaTriples {
    /// Attached 3p2h Schur complement.
    pub star: f64,
    /// Direct commutator with the second-order core triples.
    pub ground_direct: f64,
    /// Commutator with the core singles/doubles response.
    pub ground_relax: f64,
    /// Sum of the three shifts, to be added to the EA root energy.
    pub total: f64,
}

impl<'a> EaHamiltonian<'a> {
    /// First-order connected triples for a biorthogonal root of this sector.
    pub fn triples(&self, root: &EaRoot) -> Result<EaTriples> {
        self.check_root(root)?;
        self.triples_with_core(root, &CoreTriples::new(self.hbar.clone())?)
    }

    pub(in crate::dcb::cc) fn triples_with_core(
        &self,
        root: &EaRoot,
        core: &CoreTriples<'a>,
    ) -> Result<EaTriples> {
        self.triples_with_core_and_relax(root, core, None)
    }

    pub(in crate::dcb::cc) fn triples_with_core_and_relax(
        &self,
        root: &EaRoot,
        core: &CoreTriples<'a>,
        shared_relax: Option<(
            &crate::dcb::cc::sector_2p2h::Sector<'a>,
            &std::sync::Arc<super::EaHRows>,
        )>,
    ) -> Result<EaTriples> {
        self.check_root(root)?;
        ensure!(core.key == self.hbar.key, "triples belong to another CCSD reference");
        ensure!(
            (solver::dot(&root.left, &root.right) - 1.).abs() < 1e-8,
            "root is not biorthonormal"
        );
        let cs = self.hbar.cs;
        if spin_orbitals(cs, &cs.virt_indices) < 3 || spin_orbitals(cs, &cs.core_indices) < 2 {
            return Ok(EaTriples::default());
        }
        let ea_core = core.ea_state(&self.hbar)?;
        let relax = if ea_core.has_core_triples {
            if let Some((scalar, rows)) = shared_relax {
                Some((scalar, rows))
            } else {
                let (scalar, rows) = core.ea_relax(&self.hbar);
                Some((scalar, rows))
            }
        } else {
            None
        };
        ea_spherical::eval_ea_triples(self, ea_core, relax, root)
    }

    pub(in crate::dcb::cc) fn triples_relaxation_with_core_and_relax(
        &self,
        root: &EaRoot,
        core: &CoreTriples<'a>,
        scalar: &crate::dcb::cc::sector_2p2h::Sector<'a>,
        ea_rows: &std::sync::Arc<super::EaHRows>,
    ) -> Result<super::ea_relax::EaTriplesRelaxation> {
        self.check_root(root)?;
        ensure!(core.key == self.hbar.key, "triples belong to another CCSD reference");
        ensure!(
            (solver::dot(&root.left, &root.right) - 1.).abs() < 1e-8,
            "root is not biorthonormal"
        );
        let ea_core = core.ea_state(&self.hbar)?;
        super::ea_relax::eval_ea_triples_relax(self, ea_core, scalar, ea_rows, root)
    }

    #[cfg(test)]
    pub(in crate::dcb::cc) fn triples_magnetic_oracle(
        &self,
        root: &EaRoot,
        core: &CoreTriples<'a>,
    ) -> Result<EaTriples> {
        self.check_root(root)?;
        ensure!(core.key == self.hbar.key, "triples belong to another CCSD reference");
        let core = core.state(&self.hbar)?;
        let k = 2 * self.kappa.abs() - 1;
        let c = core.contractions.get_or_init(|| connected::Contractions::new(&self.hbar, core));
        let m = &c.magnetic;
        let vacuum = m.empty();
        let convert = |amplitudes: &[f64]| {
            let mut sd = connected::Sd::new();
            for (&a, &w) in self.singles.iter().zip(amplitudes) {
                magnetic::accumulate(&m.orbital(a), &vacuum, k, 1, w, &mut sd.single);
            }
            for (p, &w) in self.pairs.iter().zip(&amplitudes[self.singles.len()..]) {
                magnetic::accumulate(
                    &m.pair(p.a, p.b, p.jp),
                    &m.orbital(p.i),
                    k,
                    1,
                    w,
                    &mut sd.double,
                );
            }
            sd
        };
        let (r, l) = (convert(&root.right), convert(&root.left));
        let (star, ground_direct, ground_relax) =
            connected::ea_shifts(&self.hbar, c, &r, &l, root.energy)?;
        Ok(EaTriples {
            star,
            ground_direct,
            ground_relax,
            total: star + ground_direct + ground_relax,
        })
    }
}
