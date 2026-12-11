//! Connected triples in particle-pair and hole-pair angular momentum coupling.
pub(super) mod basis;
mod ea;
mod hamiltonian;
pub(super) mod moments;
mod parentage;
mod product;

use super::{basis::Basis, hbar::RadialHBar, sector_2p2h::Sector, solver, EeRoot, EeSector};
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::cc::tensor::hat;
use anyhow::{ensure, Result};
use basis::{triples, Triple};
pub use ea::EaTriples;
use hamiltonian::Hamiltonian;
use moments::{Deexcitation, GroundMoments, LeftMoments};
use parentage::Side;
use product::{Ket, Products, Vector};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::sync::Arc;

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

/// State-independent scalar amplitudes in radial coordinates. Each sector
/// registers its own parentage IDs, with the scalar amplitudes in the same order.
pub(super) struct CoreTriples {
    key: u64,
    particles: Vec<Triple>,
    particles_energies: Vec<(usize, f64)>,
    holes: Vec<Triple>,
    scalar: Basis,
    t3: Vec<Vec<(usize, f64)>>,
    dt: Vec<f64>,
    t2: Vec<f64>,
    g2: Vec<f64>,
}

fn parity_energy(cs: &CoulombSpace, t: &Triple) -> (usize, f64) {
    (
        t.shells.iter().map(|&i| cs.orbs[i].l).sum::<usize>() % 2,
        t.shells.iter().map(|&i| cs.orbs[i].energy_au).sum(),
    )
}

impl CoreTriples {
    pub(super) fn new(h: Arc<RadialHBar<'_>>) -> Result<Self> {
        let cs = h.cs;
        let holes = triples(cs, &cs.core_indices);
        let particles = triples(cs, &cs.virt_indices);
        let particles_energies: Vec<_> = particles.iter().map(|p| parity_energy(cs, p)).collect();
        let (scalar, t3, dt) = if holes.is_empty() || particles.is_empty() {
            (Basis::new(cs, 0, 0), Vec::new(), Vec::new())
        } else {
            let even = Sector::build(h.clone(), 0, 0);
            let ground = GroundMoments::new(&h);
            let deexc = Deexcitation::new(&h, &even.basis);
            let groups: Vec<_> = holes.chunk_by(|a, b| a.shells == b.shells).collect();
            // Accumulate shell groups in their enumeration order on native and WASM.
            #[cfg(not(target_arch = "wasm32"))]
            let iter = groups.par_iter();
            #[cfg(target_arch = "wasm32")]
            let iter = groups.iter();
            let blocks = iter
                .map(|group| {
                    let mut rhs = vec![0.; even.basis.diagonal.len()];
                    let (parity, energy) = parity_energy(cs, &group[0]);
                    let mut channels = Vec::with_capacity(group.len());
                    for q in group.iter() {
                        let mut t3 = Vec::new();
                        for (i, (p, &(pi, eps))) in
                            particles.iter().zip(&particles_energies).enumerate()
                        {
                            if pi != parity || p.j2 != q.j2 {
                                continue;
                            }
                            let numerator = ground.value(p, q);
                            if numerator != 0. {
                                let d = eps - energy;
                                ensure!(
                                    d.is_finite() && d != 0.,
                                    "singular ground triples denominator"
                                );
                                let t = -numerator / d;
                                t3.push((i, t));
                                deexc.scatter(p, q, -t, &mut rhs);
                            }
                        }
                        channels.push(t3);
                    }
                    Ok((rhs, channels))
                })
                .collect::<Vec<Result<_>>>();
            let mut rhs = vec![0.; even.basis.diagonal.len()];
            let mut t3 = Vec::with_capacity(holes.len());
            for block in blocks {
                let (r, channels) = block?;
                for (u, v) in rhs.iter_mut().zip(r) {
                    *u += v;
                }
                t3.extend(channels);
            }
            let dt = solver::linear(&even.basis.diagonal, &rhs, 1e-14, |x| even.apply(x))?;
            (even.basis, t3, dt)
        };
        let mut t2 = Vec::with_capacity(scalar.doubles.len());
        let mut g2 = Vec::with_capacity(scalar.doubles.len());
        for d in &scalar.doubles {
            let fac = hat(d.jp as f64);
            t2.push(fac * h.ladders.t2(d.jp, d.a, d.b, d.i, d.j));
            g2.push(fac * h.ladders.oovv(d.jp, d.i, d.j, d.a, d.b));
        }
        Ok(Self { key: h.key, particles, particles_energies, holes, scalar, t3, dt, t2, g2 })
    }

    fn register(&self, pr: &mut Products) -> (CoreVectors, Vec<usize>) {
        let sd = pr.sd(&self.scalar);
        let doubles = &sd[self.scalar.singles.len()..];
        let pid: Vec<_> = self.particles.iter().map(|p| pr.side.triple_id(p)).collect();
        let mut t3 = Vector::new();
        for (q, amplitudes) in self.holes.iter().zip(&self.t3) {
            let h = pr.side.triple_id(q);
            for &(i, v) in amplitudes {
                t3.insert(Ket { p: pid[i], h, k: 0 }, v);
            }
        }
        let t2 = doubles.iter().copied().zip(self.t2.iter().copied()).collect();
        let g2 = doubles.iter().copied().zip(self.g2.iter().copied()).collect();
        let dt = product::vector(&sd, &self.dt);
        (CoreVectors { t2, g2, t3, dt }, pid)
    }
}

struct CoreVectors {
    t2: Vector,
    g2: Vector,
    t3: Vector,
    dt: Vector,
}

impl CoreVectors {
    fn right_moments(
        &self,
        pr: &mut Products,
        ham: &mut Hamiltonian<'_, '_>,
        r: &Vector,
        rows: &[Ket],
        max_holes: usize,
    ) -> Vector {
        // T1 is absorbed into H. Its two-body part can lower a quintuple
        // to a triple, so the right exponential must reach five particles.
        let dressed = pr.dress_t2(&self.t2, r, 5, 1.);
        let action = ham.project(pr, &dressed, rows, max_holes);
        pr.dress_t2(&self.t2, &action, 3, -1.)
    }

    fn shifts(
        &self,
        pr: &mut Products,
        r: &Vector,
        l2: &Vector,
        moments: &[(Ket, f64, f64)],
        right: &Vector,
        energy: f64,
    ) -> Result<(f64, f64, f64)> {
        let mut star = 0.;
        for &(ket, d, l) in moments {
            let value = l * right.get(&ket).copied().unwrap_or_default();
            if value != 0. {
                ensure!(energy != d, "singular excited triples denominator");
                star += value / (energy - d);
            }
        }
        // The SD part of [Hbar,deltaT] cancels by the two eigenvector
        // equations. Its three- and four-particle products survive.
        let relaxed = pr.multiply(r, &self.dt, 4);
        let mixed = moments
            .iter()
            .map(|(id, _, w)| w * relaxed.get(id).copied().unwrap_or_default())
            .sum::<f64>();
        let l4 = pr.multiply(l2, &self.g2, 4);
        let direct = product::dot(&l4, &pr.multiply(r, &self.t3, 4));
        let relax = mixed + product::dot(&l4, &relaxed);
        ensure!((star + direct + relax).is_finite(), "nonfinite connected triples shift");
        Ok((star, direct, relax))
    }
}

impl EeSector<'_> {
    /// First-order triples shifts for a biorthogonal root outside 0⁺.
    ///
    /// The input must come from this sector and reference. As with
    /// `single_weights`, a root tagged with a different sector panics.
    pub fn triples(&self, root: &EeRoot) -> Result<EeTriples> {
        self.check_triples_root(root)?;
        self.triples_with_core(root, &CoreTriples::new(self.inner.hbar.clone())?)
    }

    fn check_triples_root(&self, root: &EeRoot) -> Result<()> {
        let b = &self.inner.basis;
        ensure!((b.k, b.parity) != (0, 0), "ground symmetry requires a reference component");
        ensure!(
            root.right.len() == self.dimension() && root.left.len() == self.dimension(),
            "root dimension differs from sector"
        );
        let _ = self.single_weights(root);
        ensure!(
            (solver::dot(&root.left, &root.right) - 1.).abs() < 1e-8,
            "root is not biorthonormal"
        );
        Ok(())
    }

    pub(super) fn triples_with_core(&self, root: &EeRoot, core: &CoreTriples) -> Result<EeTriples> {
        self.check_triples_root(root)?;
        let b = &self.inner.basis;
        let h = &self.inner.hbar;
        ensure!(core.key == h.key, "triples belong to another CCSD reference");
        if core.holes.is_empty() || core.particles.is_empty() {
            return Ok(EeTriples::default());
        }
        let left = LeftMoments::new(h, b, &root.left);
        let k = 2 * b.k as i32;
        let mut pr = Products::new(Side::new(h.cs));
        let sd = pr.sd(b);
        let (vectors, pid) = core.register(&mut pr);
        let mut moments = Vec::new();
        let mut rows = sd.clone();
        for q in &core.holes {
            let (parity, energy) = parity_energy(h.cs, q);
            let id = pr.side.triple_id(q);
            for (i, (p, &(pi, eps))) in
                core.particles.iter().zip(&core.particles_energies).enumerate()
            {
                if pi ^ parity == usize::from(b.parity)
                    && (p.j2 - q.j2).abs() <= k
                    && k <= p.j2 + q.j2
                {
                    let ket = Ket { p: pid[i], h: id, k };
                    rows.push(ket);
                    moments.push((ket, eps - energy, left.value(p, q)));
                }
            }
        }
        let r = product::vector(&sd, &root.right);
        let l2 = product::vector(&sd[b.singles.len()..], &root.left[b.singles.len()..]);
        let right = vectors.right_moments(&mut pr, &mut Hamiltonian::new(h), &r, &rows, 5);
        let (star, ground_direct, ground_relax) =
            vectors.shifts(&mut pr, &r, &l2, &moments, &right, root.omega)?;
        Ok(EeTriples {
            star,
            ground_direct,
            ground_relax,
            total: star + ground_direct + ground_relax,
        })
    }
}
