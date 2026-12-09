//! Connected triples in particle-pair and hole-pair angular momentum coupling.
pub(super) mod basis;
mod hamiltonian;
pub(super) mod moments;
mod parentage;
mod product;

use super::{solver, EeRoot, EeSector};
use crate::dcb::cc::tensor::hat;
use anyhow::{ensure, Result};
use basis::{triples, Triple};
use hamiltonian::Hamiltonian;
use moments::{Deexcitation, GroundMoments, LeftMoments};
use parentage::Side;
use product::{Ket, Products, Vector};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

/// Additive excitation-energy corrections in Hartree, using the literal
/// commutators with the second-order ground triples and relaxed SD amplitudes.
#[derive(Debug, Default, Clone, Copy)]
pub struct EeTriples {
    /// Excited-state triples contribution.
    pub star: f64,
    /// Direct commutator with the second-order scalar triples.
    pub ground_direct: f64,
    /// Commutator with the ground-state singles/doubles response.
    pub ground_relax: f64,
    /// Sum of all three shifts, to be added to the CCSD root energy.
    pub total: f64,
}

impl EeSector<'_> {
    /// First-order triples shifts for a biorthogonal root outside 0⁺.
    ///
    /// The input must come from this sector and reference. As with
    /// `single_weights`, a root tagged with a different sector panics.
    pub fn triples(&self, root: &EeRoot) -> Result<EeTriples> {
        let b = &self.inner.basis;
        let h = &self.inner.hbar;
        let cs = h.cs;
        ensure!((b.k, b.parity) != (0, 0), "ground symmetry requires a reference component");
        ensure!(
            root.right.len() == self.dimension() && root.left.len() == self.dimension(),
            "root dimension differs from sector"
        );
        // Reuse the sector's reference and symmetry check.
        let _ = self.single_weights(root);
        ensure!(
            (solver::dot(&root.left, &root.right) - 1.).abs() < 1e-8,
            "root is not biorthonormal"
        );
        let holes = triples(cs, &cs.core_indices);
        if holes.is_empty() {
            return Ok(EeTriples::default());
        }
        let particles = triples(cs, &cs.virt_indices);
        if particles.is_empty() {
            return Ok(EeTriples::default());
        }
        let parity = |t: &Triple| t.shells.iter().map(|&i| cs.orbs[i].l).sum::<usize>() % 2;
        let energy = |t: &Triple| t.shells.iter().map(|&i| cs.orbs[i].energy_au).sum::<f64>();
        let even = self.with_symmetry(0, 0)?;
        let scalar = &even.inner.basis;
        let ground = GroundMoments::new(h);
        let deexc = Deexcitation::new(h, scalar);
        let left = LeftMoments::new(h, b, &root.left);
        let k = 2 * b.k as i32;
        let particles_energies: Vec<_> = particles.iter().map(|p| (parity(p), energy(p))).collect();
        let groups: Vec<_> = holes.chunk_by(|a, b| a.shells == b.shells).collect();
        // Collect the shell groups in their enumeration order on native and WASM.
        #[cfg(not(target_arch = "wasm32"))]
        let iter = groups.par_iter();
        #[cfg(target_arch = "wasm32")]
        let iter = groups.iter();
        let blocks = iter
            .map(|group| {
                let mut rhs = vec![0.; scalar.diagonal.len()];
                let hole_parity = parity(&group[0]);
                let hole_energy = energy(&group[0]);
                let mut channels = Vec::with_capacity(group.len());
                for q in group.iter() {
                    let mut t3 = Vec::new();
                    let mut excited = Vec::new();
                    for (i, (p, &(particle_parity, particle_energy))) in
                        particles.iter().zip(&particles_energies).enumerate()
                    {
                        let pi = particle_parity ^ hole_parity;
                        let d = particle_energy - hole_energy;
                        if pi == 0 && p.j2 == q.j2 {
                            let numerator = ground.value(p, q);
                            if numerator != 0. {
                                ensure!(
                                    d.is_finite() && d != 0.,
                                    "singular ground triples denominator"
                                );
                                let t = -numerator / d;
                                t3.push((i, t));
                                deexc.scatter(p, q, -t, &mut rhs);
                            }
                        }
                        if pi == usize::from(b.parity)
                            && (p.j2 - q.j2).abs() <= k
                            && k <= p.j2 + q.j2
                        {
                            excited.push((i, d, left.value(p, q)));
                        }
                    }
                    channels.push((t3, excited));
                }
                Ok((rhs, channels))
            })
            .collect::<Vec<Result<_>>>();
        let mut pr = Products::new(Side::new(cs));
        let sd = pr.sd(b);
        let sd0 = pr.sd(scalar);
        let pid: Vec<_> = particles.iter().map(|p| pr.side.triple_id(p)).collect();
        let mut rhs = vec![0.; sd0.len()];
        let mut t3 = Vector::new();
        let mut moments = Vec::new();
        let mut rows = sd.clone();
        for (group, block) in groups.iter().zip(blocks) {
            let (r, channels) = block?;
            for (u, v) in rhs.iter_mut().zip(r) {
                *u += v;
            }
            for (q, (t, excited)) in group.iter().zip(channels) {
                let id = pr.side.triple_id(q);
                for (i, v) in t {
                    t3.insert(Ket { p: pid[i], h: id, k: 0 }, v);
                }
                for (i, d, l) in excited {
                    let ket = Ket { p: pid[i], h: id, k };
                    rows.push(ket);
                    moments.push((ket, d, l));
                }
            }
        }
        let dt = solver::linear(&scalar.diagonal, &rhs, 1e-14, |x| even.apply(x, false))?;
        let mut t2 = Vector::new();
        let mut g2 = Vector::new();
        for (&id, d) in sd0[scalar.singles.len()..].iter().zip(&scalar.doubles) {
            let fac = hat(d.jp as f64);
            t2.insert(id, fac * h.ladders.t2(d.jp, d.a, d.b, d.i, d.j));
            g2.insert(id, fac * h.ladders.oovv(d.jp, d.i, d.j, d.a, d.b));
        }
        let r = product::vector(&sd, &root.right);
        // Absorb T1 into the one- and two-electron integrals. A two-body
        // Hamiltonian can lower a quintuple to a triple. Higher ranks cannot
        // contribute, even before the cancellation of disconnected products.
        let dressed = pr.dress_t2(&t2, &r, 5, 1.);
        let mut ham = Hamiltonian::new(h);
        let action = ham.project(&mut pr, &dressed, &rows, 5);
        let right = pr.dress_t2(&t2, &action, 3, -1.);
        let mut star = 0.;
        for &(ket, d, l) in &moments {
            let value = l * right.get(&ket).copied().unwrap_or_default();
            if value != 0. {
                ensure!(root.omega != d, "singular excited triples denominator");
                star += value / (root.omega - d);
            }
        }
        // The SD part of [Hbar,deltaT] cancels by the two eigenvector
        // equations. Its rank-three and rank-four products survive.
        let dt = product::vector(&sd0, &dt);
        let relaxed = pr.multiply(&r, &dt, 4);
        let mixed = moments
            .iter()
            .map(|(id, _, w)| w * relaxed.get(id).copied().unwrap_or_default())
            .sum::<f64>();
        let l2 = product::vector(&sd[b.singles.len()..], &root.left[b.singles.len()..]);
        let l4 = pr.multiply(&l2, &g2, 4);
        let direct = product::dot(&l4, &pr.multiply(&r, &t3, 4));
        let relax = mixed + product::dot(&l4, &relaxed);
        let total = star + direct + relax;
        ensure!(total.is_finite(), "nonfinite connected triples shift");
        Ok(EeTriples { star, ground_direct: direct, ground_relax: relax, total })
    }
}
