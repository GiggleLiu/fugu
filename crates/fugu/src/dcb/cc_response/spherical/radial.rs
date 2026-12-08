//! Conversion between normalized pair CSFs and the all-order solver's particle-hole
//! multipoles. Only antisymmetrized doubles are observable. The inverse puts one
//! half of the antisymmetric pair amplitude in each direct/exchange ordering.
//! This fixes the gauge for equal and unequal radial orbitals alike.

use super::coupling::Channel;
use crate::dcb::all_order::{CcsdCore, CoulombSpace, DoublesTensor};
use crate::dcb::ip_ccsd::Recoupling;

/// Amplitudes in the storage convention of the spherical all-order solvers.
#[derive(Debug, Clone)]
pub struct RadialAmplitudes {
    /// The EA pole's 1p coefficient. Zero for a closed-core excitation vector.
    pub reference: f64,
    /// Core `[i * n_virtual + a]` or EA `[a]`. The EA reference slot is zero.
    pub singles: Vec<f64>,
    /// Direct particle-hole multipoles, in the antisymmetric pair gauge.
    pub doubles: DoublesTensor,
}

fn phase(n: f64) -> f64 {
    if n.round() as i32 & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

fn equal_pair(a: usize, b: usize) -> f64 {
    if a == b {
        2.0_f64.sqrt()
    } else {
        1.0
    }
}

fn core_weight(i: usize, j: usize, a: usize, b: usize, pair: usize) -> f64 {
    equal_pair(i, j) * equal_pair(a, b) / ((2 * pair + 1) as f64).sqrt()
}

pub(super) fn ea_weight(
    cs: &CoulombSpace,
    v: usize,
    i: usize,
    a: usize,
    b: usize,
    pair: usize,
) -> f64 {
    ea_weight_j(cs, cs.orbs[v].j, i, a, b, pair)
}

pub(super) fn ea_weight_j(
    cs: &CoulombSpace,
    jv: f64,
    i: usize,
    a: usize,
    b: usize,
    pair: usize,
) -> f64 {
    // Recouple the time-reversed hole to the external spinor of projection +1/2.
    phase(pair as f64 + cs.orbs[i].j - jv + 1.0)
        * equal_pair(a, b)
        * ((2.0 * jv + 1.0) / (2 * pair + 1) as f64).sqrt()
}

struct RadialMap<'a> {
    cs: &'a CoulombSpace,
    recouple: Recoupling,
    pos: Vec<usize>,
}

impl<'a> RadialMap<'a> {
    fn new(cs: &'a CoulombSpace) -> Self {
        let mut pos = vec![0; cs.orbs.len()];
        for indices in [&cs.core_indices, &cs.virt_indices] {
            for (position, &id) in indices.iter().enumerate() {
                pos[id] = position;
            }
        }
        Self { cs, recouple: Recoupling::new(cs), pos }
    }

    /// Direct radial tensor in the basis of pairs with angular momentum J.
    fn direct(&self, ids: [usize; 4], pair: usize, mut multipole: impl FnMut(usize) -> f64) -> f64 {
        self.recouple
            .coefficients(self.cs, ids, pair)
            .iter()
            .enumerate()
            .filter(|(_, w)| **w != 0.0)
            .map(|(k, w)| w * multipole(k))
            .sum()
    }

    fn antisymmetric_sign(&self, p: usize, q: usize, pair: usize) -> f64 {
        -phase(self.cs.orbs[p].j + self.cs.orbs[q].j - pair as f64)
    }

    /// The inverse Racah transform has metric (2J+1)(2k+1).
    fn add_ordering(
        &self,
        doubles: &mut DoublesTensor,
        ids: [usize; 4],
        pair: usize,
        pair_value: f64,
    ) {
        let [a, b, i, j] = ids;
        let h = if self.cs.orbs[i].is_core { self.pos[i] } else { 0 };
        let row = self.recouple.coefficients(self.cs, ids, pair);
        for (k, &w) in row.iter().enumerate().filter(|(_, w)| **w != 0.0) {
            let value = pair_value * ((2 * pair + 1) * (2 * k + 1)) as f64 * w;
            doubles.add(k, h, self.pos[j], self.pos[a], self.pos[b], value);
        }
    }

    fn core_projection(
        &self,
        labels: &[Channel],
        singles: &[f64],
        mut reduced: impl FnMut(usize, usize, usize, usize, usize) -> f64,
    ) -> Vec<f64> {
        let cs = self.cs;
        labels
            .iter()
            .map(|label| match *label {
                Channel::Single { i, a } => {
                    (2.0 * cs.orbs[i].j + 1.0).sqrt()
                        * singles[self.pos[i] * cs.virt_indices.len() + self.pos[a]]
                }
                Channel::Double { i, j, a, b, hole_rank, particle_rank } => {
                    assert_eq!(hole_rank, particle_rank, "expected a scalar core pair");
                    let p = particle_rank;
                    let direct = self.direct([a, b, i, j], p, |k| reduced(k, a, b, i, j));
                    let exchange = self.direct([a, b, j, i], p, |k| reduced(k, a, b, j, i));
                    (direct + self.antisymmetric_sign(i, j, p) * exchange)
                        / core_weight(i, j, a, b, p)
                }
                _ => unreachable!("expected a core channel"),
            })
            .collect()
    }
}

/// Radial SD labels in the order used by the native neutral-excitation solver.
pub(super) fn core_labels(cs: &CoulombSpace, rank: usize, parity: u8) -> Vec<Channel> {
    let parity = parity as usize;
    let mut labels = Vec::new();
    for &i in &cs.core_indices {
        for &a in &cs.virt_indices {
            let (oi, oa) = (&cs.orbs[i], &cs.orbs[a]);
            if (oi.l + oa.l) % 2 == parity
                && (oi.j - oa.j).abs() as usize <= rank
                && rank <= (oi.j + oa.j) as usize
            {
                labels.push(Channel::Single { i, a });
            }
        }
    }
    for (ip, &i) in cs.core_indices.iter().enumerate() {
        for &j in &cs.core_indices[ip..] {
            let (oi, oj) = (&cs.orbs[i], &cs.orbs[j]);
            for hole_rank in (oi.j - oj.j).abs() as usize..=(oi.j + oj.j) as usize {
                if i == j && hole_rank % 2 == 1 {
                    continue;
                }
                for (ap, &a) in cs.virt_indices.iter().enumerate() {
                    for &b in &cs.virt_indices[ap..] {
                        let (oa, ob) = (&cs.orbs[a], &cs.orbs[b]);
                        if (oi.l + oj.l + oa.l + ob.l) % 2 != parity {
                            continue;
                        }
                        let low = ((oa.j - ob.j).abs() as usize).max(hole_rank.abs_diff(rank));
                        let high = ((oa.j + ob.j) as usize).min(hole_rank.saturating_add(rank));
                        for particle_rank in low..=high {
                            if a != b || particle_rank.is_multiple_of(2) {
                                labels.push(Channel::Double {
                                    i,
                                    j,
                                    a,
                                    b,
                                    hole_rank,
                                    particle_rank,
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    labels
}

pub(super) fn scalar_core_labels(cs: &CoulombSpace) -> Vec<Channel> {
    core_labels(cs, 0, 0)
}

/// Normalized 1p and 2p1h CSFs for an attachment of the specified symmetry.
pub(super) fn ea_labels(cs: &CoulombSpace, kappa: i32) -> Vec<Channel> {
    use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
    let jv = j_from_kappa(kappa);
    let parity = l_from_kappa(kappa) % 2;
    let mut labels: Vec<_> = cs
        .virt_indices
        .iter()
        .copied()
        .filter(|&a| cs.orbs[a].kappa == kappa)
        .map(|a| Channel::Attachment { a })
        .collect();
    for &i in &cs.core_indices {
        let oi = &cs.orbs[i];
        for (ap, &a) in cs.virt_indices.iter().enumerate() {
            for &b in &cs.virt_indices[ap..] {
                let (oa, ob) = (&cs.orbs[a], &cs.orbs[b]);
                if (oi.l + oa.l + ob.l) % 2 != parity {
                    continue;
                }
                let low = (jv - oi.j).abs().max((oa.j - ob.j).abs()) as usize;
                let high = (jv + oi.j).min(oa.j + ob.j) as usize;
                for particle_rank in low..=high {
                    if a != b || particle_rank.is_multiple_of(2) {
                        labels.push(Channel::PairHole { i, a, b, particle_rank });
                    }
                }
            }
        }
    }
    labels
}

/// The reference row of Hbar, i.e. the analytic CCSD correlation-energy gradient
/// in orthonormal scalar coordinates. De-excitations are F_ia and <ij||ab>.
pub(super) fn core_energy_gradient(
    cs: &CoulombSpace,
    cc: &CcsdCore,
    labels: &[Channel],
) -> Vec<f64> {
    RadialMap::new(cs).core_projection(labels, &cc.hbar.f_ar, |k, a, b, i, j| cs.x_k(k, a, b, i, j))
}

pub(super) fn core_from_radial(
    cs: &CoulombSpace,
    labels: &[Channel],
    t1: &[f64],
    t2: &DoublesTensor,
) -> Vec<f64> {
    let map = RadialMap::new(cs);
    map.core_projection(labels, t1, |k, a, b, i, j| {
        t2.get(k, map.pos[i], map.pos[j], map.pos[a], map.pos[b])
    })
}

pub(super) fn core_to_radial(
    cs: &CoulombSpace,
    labels: &[Channel],
    x: &[f64],
) -> Result<RadialAmplitudes, String> {
    if x.len() != labels.len() {
        return Err("core amplitudes differ in dimension from the scalar sector".into());
    }
    let map = RadialMap::new(cs);
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let mut singles = vec![0.0; nc * nv];
    let mut doubles = DoublesTensor::zeros(cs.k_max, nc, nc, nv);
    for (label, &c) in labels.iter().zip(x) {
        match *label {
            Channel::Single { i, a } => {
                singles[map.pos[i] * nv + map.pos[a]] = c / (2.0 * cs.orbs[i].j + 1.0).sqrt();
            }
            Channel::Double { i, j, a, b, hole_rank, particle_rank }
                if hole_rank == particle_rank =>
            {
                let p = particle_rank;
                let value = 0.5 * core_weight(i, j, a, b, p) * c;
                let swap_h = map.antisymmetric_sign(i, j, p);
                let swap_p = map.antisymmetric_sign(a, b, p);
                map.add_ordering(&mut doubles, [a, b, i, j], p, value);
                if a != b {
                    map.add_ordering(&mut doubles, [b, a, i, j], p, swap_p * value);
                }
                if i != j {
                    map.add_ordering(&mut doubles, [a, b, j, i], p, swap_h * value);
                    if a != b {
                        map.add_ordering(&mut doubles, [b, a, j, i], p, swap_p * swap_h * value);
                    }
                }
            }
            _ => return Err("expected scalar closed-core amplitudes".into()),
        }
    }
    Ok(RadialAmplitudes { reference: 0., singles, doubles })
}

pub(super) fn ea_from_radial(
    cs: &CoulombSpace,
    labels: &[Channel],
    v: usize,
    reference: f64,
    s1: &[f64],
    s2: &DoublesTensor,
) -> Vec<f64> {
    let map = RadialMap::new(cs);
    labels
        .iter()
        .map(|label| match *label {
            Channel::Attachment { a } => {
                if a == v {
                    reference
                } else {
                    s1[map.pos[a]]
                }
            }
            Channel::PairHole { i, a, b, particle_rank: p } => {
                let direct = |a: usize, b: usize| {
                    map.direct([a, b, v, i], p, |k| {
                        s2.get(k, 0, map.pos[i], map.pos[a], map.pos[b])
                    })
                };
                (direct(a, b) + map.antisymmetric_sign(a, b, p) * direct(b, a))
                    / ea_weight(cs, v, i, a, b, p)
            }
            _ => unreachable!("expected an attachment channel"),
        })
        .collect()
}

pub(super) fn ea_to_radial(
    cs: &CoulombSpace,
    labels: &[Channel],
    v: usize,
    x: &[f64],
) -> Result<RadialAmplitudes, String> {
    if x.len() != labels.len()
        || !labels.iter().any(|label| matches!(label, Channel::Attachment { a } if *a == v))
    {
        return Err("EA amplitudes or reference differ from the requested sector".into());
    }
    let map = RadialMap::new(cs);
    let mut reference = 0.0;
    let mut singles = vec![0.; cs.virt_indices.len()];
    let mut doubles =
        DoublesTensor::zeros(cs.k_max, 1, cs.core_indices.len(), cs.virt_indices.len());
    for (label, &c) in labels.iter().zip(x) {
        match *label {
            Channel::Attachment { a } if a == v => reference = c,
            Channel::Attachment { a } => singles[map.pos[a]] = c,
            Channel::PairHole { i, a, b, particle_rank: p } => {
                let value = 0.5 * c * ea_weight(cs, v, i, a, b, p);
                map.add_ordering(&mut doubles, [a, b, v, i], p, value);
                if a != b {
                    let exchange = map.antisymmetric_sign(a, b, p);
                    map.add_ordering(&mut doubles, [b, a, v, i], p, exchange * value);
                }
            }
            _ => return Err("expected electron-attachment amplitudes".into()),
        }
    }
    Ok(RadialAmplitudes { reference, singles, doubles })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcb::all_order::{
        outer_core_energy_cutoff, solve_ccsd_core, solve_ccsd_valence, LccsdConfig,
    };
    use crate::dcb::cc_response::spherical::coupling::Coupling;
    use crate::dcb::cc_response::{AxialSpace, Property};
    use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
    use colmat::Mat;
    use std::collections::HashMap;

    fn close(label: &str, a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (row, (a, b)) in a.iter().zip(b).enumerate() {
            assert!((a - b).abs() < 1e-11, "{label} row {row}: {a:e} vs {b:e}");
        }
    }

    fn expand(coupling: &Coupling, c: &[f64], rows: usize) -> Vec<f64> {
        let mut expanded = vec![0.0; rows];
        for (col, amp) in coupling.columns.iter().zip(c) {
            for &(row, weight) in col {
                expanded[row] += amp * weight;
            }
        }
        expanded
    }

    fn test_vector(n: usize) -> Vec<f64> {
        (0..n).map(|a| (1.0 + a as f64 * 1.43).sin()).collect()
    }

    #[test]
    fn scalar_and_attachment_radial_tensors_reproduce_magnetic_components() {
        // Both 2p subshells are active, so equivalent and inequivalent hole
        // pairs occur. Two radial virtuals also test the off-reference 1p slot.
        let mut atomic = DcbConfig::coulomb_only(11, Some(23), 1);
        atomic.n_spans = 20;
        atomic.r_max = 30.;
        atomic.l_max = 1;
        let df = DiracFockAtom::solve(atomic);
        let cfg = LccsdConfig {
            l_max: 1,
            n_virt_per_kappa: 2,
            k_max: 2,
            kernel_rank_tol: 1e-13,
            max_iters: 160,
            tol: 2e-14,
            mixing: 0.55,
            core_min_energy_au: outer_core_energy_cutoff(&df, 2),
        };
        let cs = CoulombSpace::build(&df, &cfg);
        let cc = solve_ccsd_core(&cs, &cfg);
        assert!(cc.is_converged());
        let ax = AxialSpace::new(&cs, &cc).unwrap();
        let c = Coupling::core(&cs, &ax.spins, &ax.basis, 0, 0);
        let labels = scalar_core_labels(&cs);
        assert_eq!(labels, c.labels);
        let n = ax.n_core_amplitudes();
        let actual = core_from_radial(&cs, &labels, &cc.core.t1, &cc.core.t2);
        let terms: HashMap<_, _> = ax.cluster.terms.iter().copied().collect();
        let axial_cluster = ax.basis.core[1..]
            .iter()
            .map(|row| row.phase * terms.get(&row.word).copied().unwrap_or(0.))
            .collect::<Vec<_>>();
        close("nonlinear T", &expand(&c, &actual, n), &axial_cluster);
        close(
            "energy gradient",
            &expand(&c, &core_energy_gradient(&cs, &cc, &labels), n),
            &ax.core_energy_gradient().unwrap(),
        );

        let trial = test_vector(labels.len());
        let radial = core_to_radial(&cs, &labels, &trial).unwrap();
        close(
            "scalar inverse",
            &core_from_radial(&cs, &labels, &radial.singles, &radial.doubles),
            &trial,
        );
        let mut synthetic = cc.clone();
        synthetic.core.t1 = radial.singles;
        synthetic.core.t2 = radial.doubles;
        let test_ax = AxialSpace::new(&cs, &synthetic).unwrap();
        let terms: HashMap<_, _> = test_ax.cluster.terms.iter().copied().collect();
        let magnetic = test_ax.basis.core[1..]
            .iter()
            .map(|row| row.phase * terms.get(&row.word).copied().unwrap_or(0.))
            .collect::<Vec<_>>();
        close("arbitrary scalar vector", &expand(&c, &trial, n), &magnetic);

        // An independent Lambda and asymmetric one-body probe distinguish
        // left/right transpositions in all four blocks of the radial density.
        let left: Vec<_> = trial.iter().copied().rev().collect();
        let density = super::super::density::scalar_density(&cs, &labels, &trial, &left);
        let spins = test_ax.orbitals();
        let probe = Mat::from_fn(spins.len(), spins.len(), |p, q| {
            let ((a, ma), (b, mb)) = (spins[p], spins[q]);
            if ma == 1 && mb == 1 && cs.orbs[a].kappa == cs.orbs[b].kappa {
                (1.0 + 13.0 * a as f64 + 7.0 * b as f64).cos()
            } else {
                0.
            }
        });
        let property = test_ax.one_body(&probe);
        let col = property.core_column();
        let magnetic_expectation =
            col[0] + col[1..].iter().zip(expand(&c, &left, n)).map(|(o, l)| o * l).sum::<f64>();
        let mut radial_expectation = 0.;
        for (p, &(a, _)) in spins.iter().enumerate() {
            for (q, &(b, _)) in spins.iter().enumerate() {
                radial_expectation += density[(a, b)] * probe[(p, q)];
            }
        }
        close("arbitrary left/right density", &[radial_expectation], &[magnetic_expectation]);

        for kappa in [-1, 1, -2] {
            let v = cs.lowest_valence_idx(kappa).unwrap();
            let mut state = solve_ccsd_valence(&cs, &cc, v, &cfg);
            let c = Coupling::ea(&cs, &ax.spins, &ax.basis, kappa);
            assert_eq!(ea_labels(&cs, kappa), c.labels);
            let actual = ea_from_radial(&cs, &c.labels, v, 1.0, &state.s1, &state.s2);
            close("EA right", &expand(&c, &actual, ax.n_ea()), &ax.right(&state));

            let mut trial = test_vector(c.labels.len());
            // AxialSpace::right uses intermediate normalization.
            trial[c
                .labels
                .iter()
                .position(|label| *label == Channel::Attachment { a: v })
                .unwrap()] = 1.0;
            let radial = ea_to_radial(&cs, &c.labels, v, &trial).unwrap();
            assert_eq!(radial.singles[state.v_pos], 0.);
            close(
                "EA inverse",
                &ea_from_radial(
                    &cs,
                    &c.labels,
                    v,
                    radial.reference,
                    &radial.singles,
                    &radial.doubles,
                ),
                &trial,
            );
            state.s1 = radial.singles;
            state.s2 = radial.doubles;
            close("arbitrary EA vector", &expand(&c, &trial, ax.n_ea()), &ax.right(&state));
        }
    }
}
