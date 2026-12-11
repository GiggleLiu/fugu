//! Connected perturbative triples for one-valence attachment.
use super::{product, CoreTriples, Hamiltonian, Ket, Products, Side};
use crate::dcb::bspline::l_from_kappa;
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

impl EaHamiltonian<'_> {
    /// First-order connected triples for a biorthogonal root of this sector.
    pub fn triples(&self, root: &EaRoot) -> Result<EaTriples> {
        self.check_root(root)?;
        self.triples_with_core(root, &CoreTriples::new(self.hbar.clone())?)
    }

    pub(in crate::dcb::cc) fn triples_with_core(
        &self,
        root: &EaRoot,
        core: &CoreTriples,
    ) -> Result<EaTriples> {
        self.check_root(root)?;
        ensure!(core.key == self.hbar.key, "triples belong to another CCSD reference");
        ensure!(
            (solver::dot(&root.left, &root.right) - 1.).abs() < 1e-8,
            "root is not biorthonormal"
        );
        if core.particles.is_empty() {
            return Ok(EaTriples::default());
        }

        let cs = self.hbar.cs;
        let k = 2 * self.kappa.abs() - 1;
        let parity = l_from_kappa(self.kappa) % 2;
        let mut pr = Products::new(Side::new(cs));
        let mut sd = Vec::with_capacity(self.dimension());
        for &a in &self.singles {
            sd.push(Ket { p: pr.orbital(a), h: 0, k });
        }
        for p in &self.pairs {
            sd.push(Ket { p: pr.pair(p.a, p.b, p.jp), h: pr.orbital(p.i), k });
        }
        let (vectors, pid) = core.register(&mut pr);
        let mut rows = sd.clone();
        let mut gaps = Vec::new();
        for (start, &i) in cs.core_indices.iter().enumerate() {
            for &j in &cs.core_indices[start..] {
                let (oi, oj) = (&cs.orbs[i], &cs.orbs[j]);
                let hole_parity = (oi.l + oj.l) % 2;
                let hole_energy = oi.energy_au + oj.energy_au;
                let (ji, jj) = ((2. * oi.j) as i32, (2. * oj.j) as i32);
                for jh in product::ranks(ji, jj).filter(|&jh| i != j || jh % 4 == 0) {
                    let h = pr.pair(i, j, (jh / 2) as usize);
                    for (a, (p, &(pi, eps))) in
                        core.particles.iter().zip(&core.particles_energies).enumerate()
                    {
                        if pi ^ hole_parity == parity && (p.j2 - jh).abs() <= k && k <= p.j2 + jh {
                            rows.push(Ket { p: pid[a], h, k });
                            gaps.push(eps - hole_energy);
                        }
                    }
                }
            }
        }
        if gaps.is_empty() {
            return Ok(EaTriples::default());
        }

        let mut ham = Hamiltonian::new(&self.hbar);
        let l = product::vector(&sd, &root.left);
        // T2 cannot lower rank. From a 3p2h ket, only the T1-transformed
        // Hamiltonian can reach either part of the left EA root.
        let triples = &rows[sd.len()..];
        let left = ham.project_transpose(&mut pr, &l, triples, 3);
        let moments: Vec<_> = triples.iter().zip(gaps).map(|(&id, d)| (id, d, left[&id])).collect();
        let r = product::vector(&sd, &root.right);
        let l2 = product::vector(&sd[self.singles.len()..], &root.left[self.singles.len()..]);
        let right = vectors.right_moments(&mut pr, &mut ham, &r, &rows, 4);
        let (star, ground_direct, ground_relax) =
            vectors.shifts(&mut pr, &r, &l2, &moments, &right, root.energy)?;
        Ok(EaTriples {
            star,
            ground_direct,
            ground_relax,
            total: star + ground_direct + ground_relax,
        })
    }
}
