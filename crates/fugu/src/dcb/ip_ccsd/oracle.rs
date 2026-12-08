//! Independent determinant projection of exp(-T) H_N exp(T) in the N-1 sector.
//! All operator strings below act on electron occupations, including those in the core.

use std::collections::BTreeMap;

use colmat::{Mat, Par};

use super::solve_ip_eom_ccsd;
use crate::angular::wigner3j;
use crate::dcb::all_order::{solve_ccsd_core, CcsdCore, CoulombSpace, LccsdConfig};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};

type State = BTreeMap<u32, f64>;

#[derive(Clone, Copy)]
struct SpinOrbital {
    radial: usize,
    position: usize,
    j: f64,
    m2: i32,
}

// The listed operators act in right-to-left order; true creates an electron.
fn act<const N: usize>(mut mask: u32, operators: [(usize, bool); N]) -> Option<(u32, f64)> {
    let mut parity = 0;
    for (p, create) in operators {
        let bit = 1 << p;
        if (mask & bit != 0) == create {
            return None;
        }
        parity ^= (mask & (bit - 1)).count_ones();
        mask ^= bit;
    }
    Some((mask, if parity % 2 == 0 { 1.0 } else { -1.0 }))
}

#[derive(Clone, Copy)]
enum Term {
    One(usize, usize),
    Two(usize, usize, usize, usize),
}

impl Term {
    fn apply(self, mask: u32) -> Option<(u32, f64)> {
        match self {
            Self::One(p, q) => act(mask, [(q, false), (p, true)]),
            Self::Two(p, q, r, s) => act(mask, [(r, false), (s, false), (q, true), (p, true)]),
        }
    }

    fn adjoint(self) -> Self {
        match self {
            Self::One(p, q) => Self::One(q, p),
            Self::Two(p, q, r, s) => Self::Two(r, s, p, q),
        }
    }
}

fn apply(terms: &[(Term, f64)], state: &State) -> State {
    let mut out = State::new();
    for (&mask, &amplitude) in state {
        for &(term, coefficient) in terms {
            if let Some((det, sign)) = term.apply(mask) {
                *out.entry(det).or_default() += sign * coefficient * amplitude;
            }
        }
    }
    out
}

fn exponential(terms: &[(Term, f64)], state: &State, reference: u32, max_holes: u32) -> State {
    let mut total = state.clone();
    let mut term = state.clone();
    for k in 1..=reference.count_ones() {
        term = apply(terms, &term);
        term.retain(|&mask, _| (reference & !mask).count_ones() <= max_holes);
        if term.is_empty() {
            break;
        }
        for (&det, value) in &mut term {
            *value /= k as f64;
            *total.entry(det).or_default() += *value;
        }
    }
    total
}

fn dot(left: &State, right: &State) -> f64 {
    left.iter().map(|(d, l)| l * right.get(d).unwrap_or(&0.0)).sum()
}

// Undo the particle-hole tensor coupling with the two Wigner-Eckart 3-j factors.
fn expand(orbitals: [SpinOrbital; 4], k_max: usize, reduced: impl Fn(usize) -> f64) -> f64 {
    let [p, q, r, s] = orbitals;
    if p.m2 + q.m2 != r.m2 + s.m2 {
        return 0.0;
    }
    let projection = (q.m2 - s.m2) / 2;
    let m = |o: SpinOrbital| o.m2 as f64 * 0.5;
    let mut result = 0.0;
    for k in projection.unsigned_abs() as usize..=k_max {
        let value = reduced(k);
        if value == 0.0 {
            continue;
        }
        let rank = k as f64;
        let mu = projection as f64;
        let phase = (p.j - m(p) + q.j - m(q) + rank - mu).round() as i32;
        result += (-1.0_f64).powi(phase)
            * wigner3j(p.j, rank, r.j, -m(p), -mu, m(r))
            * wigner3j(q.j, rank, s.j, -m(q), mu, m(s))
            * value;
    }
    result
}

struct Oracle {
    orbitals: Vec<SpinOrbital>,
    core: Vec<usize>,
    virtuals: Vec<usize>,
    reference: u32,
    hn: Vec<(Term, f64)>,
    constant: f64,
    cluster: Vec<(Term, f64)>,
    minus_adjoint: Vec<(Term, f64)>,
}

impl Oracle {
    fn new(cs: &CoulombSpace, cc: &CcsdCore) -> Self {
        let mut orbitals = Vec::new();
        let mut core = Vec::new();
        let mut virtuals = Vec::new();
        for o in &cs.orbs {
            let (radials, spins) = if o.is_core {
                (&cs.core_indices, &mut core)
            } else {
                (&cs.virt_indices, &mut virtuals)
            };
            let position = radials.iter().position(|&i| i == o.idx).unwrap();
            let j2 = (o.j * 2.0).round() as i32;
            for m2 in (-j2..=j2).step_by(2) {
                spins.push(orbitals.len());
                orbitals.push(SpinOrbital { radial: o.idx, position, j: o.j, m2 });
            }
        }
        let count = orbitals.len();
        assert!(count <= u32::BITS as usize);
        let reference = core.iter().fold(0, |mask, &p| mask | (1 << p));
        let raw_g = |p: usize, q: usize, r: usize, s: usize| {
            let os = [p, q, r, s].map(|a| orbitals[a]);
            let [a, b, c, d] = os.map(|o| o.radial);
            expand(os, cs.k_max, |k| cs.x_k(k, a, b, c, d))
        };
        let g = |p, q, r, s| raw_g(p, q, r, s) - raw_g(p, q, s, r);
        let raw_t = |p: usize, q: usize, r: usize, s: usize| {
            let os = [p, q, r, s].map(|a| orbitals[a]);
            let [a, b, i, j] = os.map(|o| o.position);
            expand(os, cs.k_max, |k| cc.core.t2.get(k, i, j, a, b))
        };
        let energy = |p: usize| cs.orbs[orbitals[p].radial].energy_au;

        // Convert the normal-ordered canonical Hamiltonian to bare electron strings.
        let mut constant = -core.iter().map(|&i| energy(i)).sum::<f64>();
        let mut hn = Vec::new();
        for &i in &core {
            for &j in &core {
                constant += 0.5 * g(i, j, i, j);
            }
        }
        for p in 0..count {
            for q in 0..count {
                let fock = if p == q { energy(p) } else { 0.0 };
                let h = fock - core.iter().map(|&i| g(p, i, q, i)).sum::<f64>();
                if h != 0.0 {
                    hn.push((Term::One(p, q), h));
                }
            }
            for q in p + 1..count {
                for r in 0..count {
                    for s in r + 1..count {
                        let value = g(p, q, r, s);
                        if value != 0.0 {
                            hn.push((Term::Two(p, q, r, s), value));
                        }
                    }
                }
            }
        }

        let mut cluster = Vec::new();
        for (a_pos, &a) in virtuals.iter().enumerate() {
            for (i_pos, &i) in core.iter().enumerate() {
                let (oa, oi) = (orbitals[a], orbitals[i]);
                if oa.m2 == oi.m2 && cs.orbs[oa.radial].kappa == cs.orbs[oi.radial].kappa {
                    let t = cc.core.t1[oi.position * cs.virt_indices.len() + oa.position];
                    if t != 0.0 {
                        cluster.push((Term::One(a, i), t));
                    }
                }
                for &b in &virtuals[a_pos + 1..] {
                    for &j in &core[i_pos + 1..] {
                        let t = raw_t(a, b, i, j) - raw_t(a, b, j, i);
                        if t != 0.0 {
                            cluster.push((Term::Two(a, b, i, j), t));
                        }
                    }
                }
            }
        }
        let minus_adjoint = cluster.iter().map(|&(op, t)| (op.adjoint(), -t)).collect();
        Self { orbitals, core, virtuals, reference, hn, constant, cluster, minus_adjoint }
    }

    fn dressed_bra(&self, det: u32) -> State {
        let bra = exponential(&self.minus_adjoint, &State::from([(det, 1.0)]), self.reference, 2);
        let mut h_bra = apply(&self.hn, &bra);
        for (&d, &v) in &bra {
            *h_bra.entry(d).or_default() += self.constant * v;
        }
        h_bra
    }

    fn dressed_ket(&self, det: u32) -> State {
        // H_N removes at most two holes. Four holes exhaust its support against a 2h1p bra.
        exponential(&self.cluster, &State::from([(det, 1.0)]), self.reference, 4)
    }

    fn projected(&self, basis: &[u32], e_corr: f64) -> Mat<f64> {
        let rows: Vec<_> = basis.iter().map(|&det| self.dressed_bra(det)).collect();
        let cols: Vec<_> = basis.iter().map(|&det| self.dressed_ket(det)).collect();
        Mat::from_fn(basis.len(), basis.len(), |i, j| {
            dot(&rows[i], &cols[j]) - if i == j { e_corr } else { 0.0 }
        })
    }

    fn spin(&self, radial: usize, m2: i32) -> usize {
        self.orbitals.iter().position(|o| o.radial == radial && o.m2 == m2).unwrap()
    }

    fn basis(&self, cs: &CoulombSpace, m2: i32, parity: usize) -> Vec<u32> {
        let mut basis = Vec::new();
        let l = |p: usize| cs.orbs[self.orbitals[p].radial].l;
        for (pos, &i) in self.core.iter().enumerate() {
            if -self.orbitals[i].m2 == m2 && l(i) % 2 == parity {
                basis.push(self.reference ^ (1 << i));
            }
            for &j in &self.core[pos + 1..] {
                for &a in &self.virtuals {
                    if self.orbitals[a].m2 - self.orbitals[i].m2 - self.orbitals[j].m2 == m2
                        && (l(i) + l(j) + l(a)) % 2 == parity
                    {
                        basis.push(self.reference ^ (1 << i) ^ (1 << j) ^ (1 << a));
                    }
                }
            }
        }
        basis
    }
}

fn determinant_vector(
    oracle: &Oracle,
    basis: &[u32],
    coefficients: &[super::SpinAmplitude],
) -> Vec<f64> {
    let mut vector = vec![0.0; basis.len()];
    for &(i, mi, pair, x) in coefficients {
        let i = oracle.spin(i, mi);
        let (det, sign) = match pair {
            None => act(oracle.reference, [(i, false)]),
            Some((j, mj, a, ma)) => {
                let j = oracle.spin(j, mj);
                let a = oracle.spin(a, ma);
                assert!(i < j);
                act(oracle.reference, [(i, false), (j, false), (a, true)])
            }
        }
        .unwrap();
        let row = basis.iter().position(|&d| d == det).expect("wrong M, parity or excitation rank");
        vector[row] += x * sign;
    }
    vector
}

fn check_sector(cs: &CoulombSpace, cc: &CcsdCore, oracle: &Oracle, c: usize, e_corr: f64) {
    let j2 = (cs.orbs[c].j * 2.0).round() as i32;
    let parity = cs.orbs[c].l % 2;
    let basis = oracle.basis(cs, j2, parity);
    let h = oracle.projected(&basis, e_corr);
    let coupled = super::IpMatrix::build(cs, cc, c).unwrap();
    let n = coupled.h.nrows();
    // Every multiplet with J' >= M contributes one determinant combination at M.
    let multiplicity = basis.len() - oracle.basis(cs, j2 + 2, parity).len();
    assert_eq!(n, multiplicity, "incomplete J/parity block for kappa={}", cs.orbs[c].kappa);
    let mut angular = Mat::zeros(basis.len(), n);
    for col in 0..n {
        let mut unit = vec![0.0; n];
        unit[col] = 1.0;
        let expanded = determinant_vector(oracle, &basis, &coupled.spin_amplitudes(&unit));
        for (row, value) in expanded.into_iter().enumerate() {
            angular[(row, col)] = value;
        }
    }
    // Test every coupled matrix column against every determinant bra, including components
    // outside the fixed-J subspace. These columns exercise 2h1p-to-2h1p mixing independently
    // of the amplitudes populated by the target root.
    let mut max_action_err = 0.0_f64;
    for col in 0..n {
        for row in 0..basis.len() {
            let exact: f64 = (0..basis.len()).map(|k| h[(row, k)] * angular[(k, col)]).sum();
            let production: f64 = (0..n).map(|k| angular[(row, k)] * coupled.h[(k, col)]).sum();
            max_action_err = max_action_err.max((exact - production).abs());
            assert!((exact - production).abs() < 1e-11,
                "kappa={} column {col} determinant {:#x}: oracle {exact:.15e}, production {production:.15e}",
                cs.orbs[c].kappa, basis[row]);
        }
        for other in 0..=col {
            let overlap: f64 =
                (0..basis.len()).map(|k| angular[(k, col)] * angular[(k, other)]).sum();
            let delta = if col == other { 1.0 } else { 0.0 };
            assert!(
                (overlap - delta).abs() < 1e-12,
                "coupled basis overlap [{col}, {other}] = {overlap}"
            );
        }
    }

    let solved = solve_ip_eom_ccsd(cs, cc, c).unwrap();
    let vector = determinant_vector(oracle, &basis, &solved.spin_amplitudes);
    let hole = oracle.spin(c, -(cs.orbs[c].j * 2.0).round() as i32);
    let (target_det, target_sign) = act(oracle.reference, [(hole, false)]).unwrap();
    let target = basis.iter().position(|&d| d == target_det).unwrap();
    assert!((vector[target] - target_sign).abs() < 1e-12, "intermediate normalization");
    let mut max_residual = 0.0_f64;
    for row in 0..basis.len() {
        let action: f64 = (0..basis.len()).map(|k| h[(row, k)] * vector[k]).sum();
        let residual = action - solved.omega_au * vector[row];
        max_residual = max_residual.max(residual.abs());
        assert!(
            residual.abs() < 1e-11,
            "kappa={} determinant {:#x}: residual {residual:.4e}",
            cs.orbs[c].kappa,
            basis[row]
        );
    }

    // Select the independent right eigenvector with the largest normalized target-hole weight.
    let eig = h.eigen(Par::Seq).unwrap();
    let weights: Vec<_> = (0..basis.len())
        .map(|k| {
            let norm: f64 = (0..basis.len()).map(|row| eig.U()[(row, k)].norm_sqr()).sum();
            eig.U()[(target, k)].norm_sqr() / norm
        })
        .collect();
    let root = (0..basis.len()).max_by(|&i, &j| weights[i].total_cmp(&weights[j])).unwrap();
    let omega = eig.S()[root];
    let energy_err = (omega.re - solved.omega_au).abs();
    eprintln!(
        "IP oracle n={} kappa={} dimension={} determinants={} target_weight={:.9} omega={:.15} Ha, max_action_err={max_action_err:.3e} max_residual={max_residual:.3e} energy_err={energy_err:.3e} Ha",
        cs.orbs[c].n, cs.orbs[c].kappa, n, basis.len(), weights[root], omega.re,
    );
    assert!(omega.im.abs() < 1e-12 && weights[root] > 0.5);
    assert!(
        energy_err < 1e-11,
        "kappa={} oracle {:.15e} production {:.15e}",
        cs.orbs[c].kappa,
        omega.re,
        solved.omega_au
    );
}

fn check_atom(z: u32, mass: u32, charge: u32, virtual_shells: usize, targets: &[(usize, i32)]) {
    let mut cfg = DcbConfig::coulomb_only(z, Some(mass), charge);
    cfg.l_max = 1;
    cfg.n_spans = 20;
    cfg.r_max = 30.0;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let cfg = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: virtual_shells,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 120,
        tol: 1e-13,
        mixing: 0.55,
        core_min_energy_au: None,
    };
    let cs = CoulombSpace::build(&df, &cfg);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.core.final_residual <= cfg.tol, "core residual {}", cc.core.final_residual);
    let oracle = Oracle::new(&cs, &cc);
    assert_eq!(oracle.core.len() as u32, z - charge);
    let e_corr = dot(&oracle.dressed_bra(oracle.reference), &oracle.dressed_ket(oracle.reference));
    assert!(
        (e_corr - cc.e_corr_core_au).abs() < 1e-11,
        "core correlation energy oracle {e_corr:.15e}, CCSD {:.15e}",
        cc.e_corr_core_au
    );
    for &(n, kappa) in targets {
        let c = *cs
            .core_indices
            .iter()
            .find(|&&i| cs.orbs[i].n == n && cs.orbs[i].kappa == kappa)
            .unwrap();
        check_sector(&cs, &cc, &oracle, c, e_corr);
    }
}

#[test]
fn helium_4_ip_matrix_and_root_match_n_minus_one_determinants() {
    check_atom(2, 4, 0, 2, &[(1, -1)]);
}

#[test]
fn sodium_ion_2s_and_both_2p_ip_matrices_and_roots_match_n_minus_one_determinants() {
    check_atom(11, 23, 1, 1, &[(2, -1), (2, 1), (2, -2)]);
}
