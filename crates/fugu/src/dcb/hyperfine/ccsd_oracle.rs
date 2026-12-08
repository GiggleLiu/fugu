//! Literal one-body action on the Slater determinants from the independent
//! magnetic-substate LCCSD solve. Tests the angular contractions of the
//! singles/doubles vertex, which apply to either linear or nonlinear amplitudes.

use std::collections::BTreeMap;

use super::oracle::spin_angular;
use super::{m1_ccsd_blocks, reduced_m1_matrix, NuclearMagnetizationModel};
use crate::angular::wigner3j;
use crate::dcb::all_order::tests::{fock_one_body, verify_m1_fock_space_oracle};
use crate::dcb::all_order::{ActiveOrb, CoulombSpace, LccsdCore, LccsdValence};
use crate::dcb::dirac_fock::DiracFockAtom;

type Determinants = BTreeMap<u32, f64>;

pub(in crate::dcb) struct FockValence<'a> {
    pub spin_orbital: usize,
    pub amplitudes: &'a LccsdValence,
    pub parts: &'a [Determinants; 5],
}

// Axial component in the uncoupled orbital × Pauli basis. The last
// sign converts orbital-first Clebsch–Gordan coefficients to the
// spin-first phase of the active orbitals.
fn point_m1_z(df: &DiracFockAtom, a: &ActiveOrb, b: &ActiveOrb, m2: i32) -> f64 {
    let ab = spin_angular(a.kappa, m2, -b.kappa, m2, 1, true);
    let ba = spin_angular(-a.kappa, m2, b.kappa, m2, 1, true);
    let radial: f64 = (0..df.grid.n_quad())
        .map(|i| {
            df.grid.w[i] / df.grid.r[i].powi(2) * (ab * a.p[i] * b.q[i] - ba * a.q[i] * b.p[i])
        })
        .sum();
    let phase = |o: &ActiveOrb| if (o.l as f64 + 0.5 - o.j) == 0.0 { 1.0 } else { -1.0 };
    phase(a) * phase(b) * std::f64::consts::SQRT_2 * radial
}

fn norm_squared(state: &Determinants) -> f64 {
    state.values().map(|x| x * x).sum()
}

fn linked_norm(parts: &[Determinants; 5], core_norm: f64) -> f64 {
    let mut combined = Determinants::new();
    for part in parts {
        for (&mask, &c) in part {
            *combined.entry(mask).or_default() += c;
        }
    }
    norm_squared(&combined) - 1.0 - core_norm
}

// a_v T₂ |C>. Its one-body matrix elements isolate the internal insertions
// in T₂† M1 T₂ after anticommuting the two external creation/annihilation operators.
fn remove_particle(core_doubles: &Determinants, orbital: usize) -> Determinants {
    let bit = 1u32 << orbital;
    core_doubles
        .iter()
        .filter(|(mask, _)| *mask & bit != 0)
        .map(|(&mask, &c)| {
            let sign = if (mask & (bit - 1)).count_ones().is_multiple_of(2) { 1.0 } else { -1.0 };
            (mask ^ bit, sign * c)
        })
        .collect()
}

pub(in crate::dcb) fn check_m1_blocks(
    atom: &str,
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    core: &LccsdCore,
    spin_orbitals: &[(usize, i32)],
    core_parts: &[Determinants; 5],
    states: &[FockValence; 3],
) {
    let n = spin_orbitals.len();
    let mut m1 = vec![0.0; n * n];
    let mut particle = vec![0.0; n * n];
    let mut hole = vec![0.0; n * n];
    for (p, &(a, ma)) in spin_orbitals.iter().enumerate() {
        for (q, &(b, mb)) in spin_orbitals.iter().enumerate() {
            if ma == mb {
                let z = point_m1_z(df, &cs.orbs[a], &cs.orbs[b], ma);
                m1[p * n + q] = z;
                if cs.orbs[a].is_core && cs.orbs[b].is_core {
                    hole[p * n + q] = z;
                } else if !cs.orbs[a].is_core && !cs.orbs[b].is_core {
                    particle[p * n + q] = z;
                }
            }
        }
    }

    let core_t1_norm = norm_squared(&core_parts[1]);
    let core_t2_norm = norm_squared(&core_parts[2]);
    let norms = states.each_ref().map(|s| linked_norm(s.parts, core_t1_norm + core_t2_norm));
    for (state, norm) in states.iter().zip(norms) {
        assert!((state.amplitudes.norm_n_v - norm).abs() < 1e-11, "{atom} linked N = {norm:e}");
    }
    let z_reduced = reduced_m1_matrix(df, cs, NuclearMagnetizationModel::Point);
    let labels = ["1", "T1", "T2", "S1", "S2"];
    let mut mismatches = Vec::new();
    for (pair, w, v) in [("S1/2", 0, 0), ("P1/2", 1, 1), ("P3/2", 2, 2), ("P1/2–P3/2", 1, 2)] {
        let norm_factor = ((1.0 + norms[w]) * (1.0 + norms[v])).sqrt().recip();
        let (w, v) = (&states[w], &states[v]);
        let jw = cs.orbs[w.amplitudes.v_idx].j;
        let jv = cs.orbs[v.amplitudes.v_idx].j;
        let phase = if (jw - 0.5) as i32 % 2 == 0 { 1.0 } else { -1.0 };
        let we = phase * wigner3j(jw, 1.0, jv, -0.5, 0.0, 0.5);
        assert_ne!(we, 0.0);
        let evaluate =
            |z: &[f64], bra: &Determinants, ket: &Determinants| fock_one_body(n, z, bra, ket) / we;
        let production = m1_ccsd_blocks(cs, &z_reduced, core, w.amplitudes, v.amplitudes);
        let bare = m1[w.spin_orbital * n + v.spin_orbital] / we;
        assert!(bare.abs() > 1e-8, "{atom} {pair}: missing bare M1 tensor");
        let mut numerator = 0.0;
        let mut max_error = 0.0_f64;
        let mut worst = (0, 0);
        for (i, bra) in w.parts.iter().enumerate() {
            for (j, ket) in v.parts.iter().enumerate() {
                let disconnected = match (i, j) {
                    (1, 1) => core_t1_norm * bare,
                    (2, 2) => core_t2_norm * bare,
                    _ => 0.0,
                };
                let reference = evaluate(&m1, bra, ket) - disconnected;
                let result = production.blocks[i][j];
                let error = (result - reference).abs();
                assert!(error.is_finite());
                if error >= 1e-11 {
                    mismatches.push(format!(
                        "{atom} {pair} <{}|M1|{}> reduced={result:.16e} Fock={reference:.16e}",
                        labels[i], labels[j]
                    ));
                }
                if error > max_error {
                    max_error = error;
                    worst = (i, j);
                }
                numerator += reference;
            }
        }
        eprintln!(
            "{atom} {pair} max |reduced − Fock| over 25 M1 blocks = {max_error:.16e} in <{}|M1|{}>",
            labels[worst.0], labels[worst.1]
        );

        // The rank-one core trace vanishes for the closed shell. On S₂
        // the particle/hole restrictions therefore pick out its two insertions.
        // On T₂ the internal term is −<a_v T₂ C|M1|a_w T₂ C>.
        let core_w = remove_particle(&core_parts[2], w.spin_orbital);
        let core_v = remove_particle(&core_parts[2], v.spin_orbital);
        for (label, result, reference) in [
            (
                "valence particle",
                production.valence_particle,
                evaluate(&particle, &w.parts[4], &v.parts[4]),
            ),
            ("valence hole", production.valence_hole, evaluate(&hole, &w.parts[4], &v.parts[4])),
            ("core particle", production.core_particle, -evaluate(&particle, &core_v, &core_w)),
            ("core hole", production.core_hole, -evaluate(&hole, &core_v, &core_w)),
            ("linked numerator", production.numerator, numerator),
            ("normalization factor", production.norm_factor, norm_factor),
            ("normalized tensor", production.normalized, numerator * norm_factor),
        ] {
            let error = (result - reference).abs();
            if !error.is_finite() || error >= 1e-11 {
                mismatches.push(format!(
                    "{atom} {pair} {label}: reduced={result:.16e} Fock={reference:.16e}"
                ));
            }
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

#[test]
fn li7_all_25_m1_blocks_match_spin_orbital_fock_space() {
    verify_m1_fock_space_oracle("7Li", 3, 7, 3);
}

#[test]
fn na23_all_25_m1_blocks_match_spin_orbital_fock_space() {
    verify_m1_fock_space_oracle("23Na", 11, 23, 2);
}
