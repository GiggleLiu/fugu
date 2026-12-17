//! Connected triples in particle-pair and hole-pair angular momentum coupling.
pub(super) mod basis;
mod connected;
mod ea;
mod magnetic;
pub(super) mod moments;
mod wick;

use super::{basis::Basis, hbar::RadialHBar, sector_2p2h::Sector, solver, EeRoot, EeSector};
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::cc::tensor::hat;
use anyhow::{ensure, Result};
use basis::{triples, Triple};
pub use ea::EaTriples;
use moments::{Deexcitation, GroundMoments, LeftMoments};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::sync::{Arc, OnceLock};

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

/// State-independent scalar amplitudes in radial coordinates.
pub(super) struct CoreTriples {
    key: u64,
    particles: Vec<Triple>,
    particles_energies: Vec<(usize, f64)>,
    holes: Vec<Triple>,
    scalar: Basis,
    t3: Vec<Vec<(usize, f64)>>,
    dt: Vec<f64>,
    t2: Vec<f64>,
    contractions: OnceLock<connected::Contractions>,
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
        for d in &scalar.doubles {
            let fac = hat(d.jp as f64);
            t2.push(fac * h.ladders.t2(d.jp, d.a, d.b, d.i, d.j));
        }
        Ok(Self {
            key: h.key,
            particles,
            particles_energies,
            holes,
            scalar,
            t3,
            dt,
            t2,
            contractions: OnceLock::new(),
        })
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
        let c = core.contractions.get_or_init(|| connected::Contractions::new(h, core));
        let k = 2 * b.k as i32;
        let convert = |amplitudes: &[f64]| {
            let mut sd = connected::Sd::new();
            for (s, &w) in b.singles.iter().zip(amplitudes) {
                magnetic::accumulate(
                    &c.magnetic.orbital(s.a),
                    &c.magnetic.orbital(s.i),
                    k,
                    0,
                    w,
                    &mut sd.single,
                );
            }
            for (d, &w) in b.doubles.iter().zip(&amplitudes[b.singles.len()..]) {
                magnetic::accumulate(
                    &c.magnetic.pair(d.a, d.b, d.jp),
                    &c.magnetic.pair(d.i, d.j, d.jh),
                    k,
                    0,
                    w,
                    &mut sd.double,
                );
            }
            sd
        };
        let rows = connected::ee_holes(h, core, c);
        let sector = connected::Sector {
            rows: &rows,
            k,
            parity: usize::from(b.parity),
            energy: root.omega,
            left: &left,
        };
        let (star, ground_direct, ground_relax) =
            connected::ee_shifts(core, h, c, &convert(&root.right), &convert(&root.left), sector)?;
        Ok(EeTriples {
            star,
            ground_direct,
            ground_relax,
            total: star + ground_direct + ground_relax,
        })
    }
}
