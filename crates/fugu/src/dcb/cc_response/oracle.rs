//! Independent magnetic-substate CCSD and EA-EOM-CCSD solves on real atomic integrals.
//! The oracle builds electron strings in the full fixed-N, fixed-M determinant spaces.
//! Every core cluster, including the zero-field one, is solved in spin orbitals.

mod triples;

use crate::angular::wigner3j;
use crate::dcb::all_order::{solve_ccsd_core, solve_ccsd_valence, CoulombSpace, LccsdConfig};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::hyperfine::{reduced_m1_matrix, NuclearMagnetizationModel};
use crate::linalg::{matmul, LuFactor};
use colmat::{c64, Col, Mat};

#[test]
fn li7_response_matches_independent_bitmasks_and_finite_fields() {
    check_atom(3, 7, 1);
}

#[test]
fn na23_response_matches_independent_bitmasks_and_finite_fields() {
    check_atom(11, 23, 1);
}

#[test]
fn li7_two_radial_shell_roots_and_same_basis_ea_triples_increment() {
    check_atom(3, 7, 2);
}

const BITMASK_TOL: f64 = 1e-11;

#[derive(Clone, Copy)]
enum StringOp {
    One(usize, usize),
    Two(usize, usize, usize, usize),
    Three([usize; 3], [usize; 3]),
}

fn toggle(mask: &mut u32, p: usize, create: bool) -> Option<f64> {
    let bit = 1 << p;
    if (*mask & bit != 0) == create {
        return None;
    }
    let odd = (*mask & (bit - 1)).count_ones() % 2 == 1;
    *mask ^= bit;
    Some(if odd { -1.0 } else { 1.0 })
}

impl StringOp {
    fn on(self, mut mask: u32) -> Option<(u32, f64)> {
        let sign = match self {
            Self::One(p, q) => toggle(&mut mask, q, false)? * toggle(&mut mask, p, true)?,
            Self::Two(p, q, r, s) => {
                toggle(&mut mask, r, false)?
                    * toggle(&mut mask, s, false)?
                    * toggle(&mut mask, q, true)?
                    * toggle(&mut mask, p, true)?
            }
            Self::Three(p, h) => {
                toggle(&mut mask, h[0], false)?
                    * toggle(&mut mask, h[1], false)?
                    * toggle(&mut mask, h[2], false)?
                    * toggle(&mut mask, p[2], true)?
                    * toggle(&mut mask, p[1], true)?
                    * toggle(&mut mask, p[0], true)?
            }
        };
        Some((mask, sign))
    }
}

struct SpinSpace<'a> {
    cs: &'a CoulombSpace,
    spin: Vec<(usize, i32)>,
    reference: u32,
}

impl<'a> SpinSpace<'a> {
    fn new(cs: &'a CoulombSpace) -> Self {
        let mut spin = Vec::new();
        let mut reference = 0;
        for orb in &cs.orbs {
            let j2 = (2.0 * orb.j) as i32;
            for m2 in (-j2..=j2).step_by(2) {
                if orb.is_core {
                    reference |= 1 << spin.len();
                }
                spin.push((orb.idx, m2));
            }
        }
        assert!(spin.len() < 32);
        Self { cs, spin, reference }
    }

    fn masks(&self, electrons: u32, m2: i32) -> Vec<u32> {
        (0..1u32 << self.spin.len())
            .filter(|&d| {
                d.count_ones() == electrons
                    && self
                        .spin
                        .iter()
                        .enumerate()
                        .filter(|(p, _)| d & (1 << p) != 0)
                        .map(|(_, o)| o.1)
                        .sum::<i32>()
                        == m2
            })
            .collect()
    }

    fn direct(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let [(a, ma), (b, mb), (c, mc), (d, md)] = [p, q, r, s].map(|i| self.spin[i]);
        if ma + mb != mc + md {
            return 0.0;
        }
        let [ja, jb, jc, jd] = [a, b, c, d].map(|i| self.cs.orbs[i].j);
        let mu = (mb - md) / 2;
        (mu.unsigned_abs() as usize..=self.cs.k_max)
            .map(|k| {
                let x = self.cs.x_k(k, a, b, c, d);
                if x == 0.0 {
                    return 0.0;
                }
                let [ma, mb, mc, md] = [ma, mb, mc, md].map(|m| m as f64 / 2.0);
                let phase = (-1.0_f64).powi((ja - ma + jb - mb).round() as i32 + k as i32 - mu);
                phase
                    * wigner3j(ja, k as f64, jc, -ma, -(mu as f64), mc)
                    * wigner3j(jb, k as f64, jd, -mb, mu as f64, md)
                    * x
            })
            .sum()
    }

    fn hamiltonian(&self) -> Vec<(StringOp, f64)> {
        let g = |p, q, r, s| self.direct(p, q, r, s) - self.direct(p, q, s, r);
        let n = self.spin.len();
        let mut terms = Vec::new();
        for p in 0..n {
            for q in 0..n {
                let f = if p == q { self.cs.orbs[self.spin[p].0].energy_au } else { 0.0 };
                let h = f
                    - (0..n)
                        .filter(|i| self.reference & (1 << i) != 0)
                        .map(|i| g(p, i, q, i))
                        .sum::<f64>();
                if h != 0.0 {
                    terms.push((StringOp::One(p, q), h));
                }
            }
            for q in p + 1..n {
                for r in 0..n {
                    for s in r + 1..n {
                        let v = g(p, q, r, s);
                        if v != 0.0 {
                            terms.push((StringOp::Two(p, q, r, s), v));
                        }
                    }
                }
            }
        }
        terms
    }

    fn rank_one(&self, radial: &[f64]) -> Mat<f64> {
        Mat::from_fn(self.spin.len(), self.spin.len(), |i, j| {
            let (a, ma) = self.spin[i];
            let (b, mb) = self.spin[j];
            if ma != mb {
                return 0.0;
            }
            let m = ma as f64 / 2.0;
            let ja = self.cs.orbs[a].j;
            (-1.0_f64).powi((ja - m).round() as i32)
                * wigner3j(ja, 1.0, self.cs.orbs[b].j, -m, 0.0, m)
                * radial[a * self.cs.orbs.len() + b]
        })
    }

    /// J_- J_+ at fixed M from literal one-electron raising strings. At zero
    /// field J² resolves the two nearly degenerate P roots to machine precision.
    fn j2(&self, basis: &[u32], m2: i32) -> Mat<f64> {
        let upper = self.masks(basis[0].count_ones(), m2 + 2);
        let mut raising = Vec::new();
        for (p, &(orb, mp)) in self.spin.iter().enumerate() {
            let m = mp as f64 / 2.0;
            let j = self.cs.orbs[orb].j;
            if m < j {
                raising.push((StringOp::One(p + 1, p), ((j - m) * (j + m + 1.0)).sqrt()));
            }
        }
        let up = literal_matrix(&upper, basis, &raising);
        let mut j2 = crate::linalg::matmul_tr_a(&up, &up);
        let m = m2 as f64 / 2.0;
        for i in 0..basis.len() {
            j2[(i, i)] += m * (m + 1.0);
        }
        j2
    }
}

fn one_electron(matrix: &Mat<f64>) -> Vec<(StringOp, f64)> {
    (0..matrix.nrows())
        .flat_map(|p| {
            (0..matrix.ncols()).filter_map(move |q| {
                let value = matrix[(p, q)];
                (value != 0.0).then_some((StringOp::One(p, q), value))
            })
        })
        .collect()
}

fn literal_matrix(rows: &[u32], cols: &[u32], terms: &[(StringOp, f64)]) -> Mat<f64> {
    let mut matrix = Mat::zeros(rows.len(), cols.len());
    for (j, &mask) in cols.iter().enumerate() {
        for &(op, value) in terms {
            if let Some((d, sign)) = op.on(mask) {
                if let Ok(i) = rows.binary_search(&d) {
                    matrix[(i, j)] += sign * value;
                }
            }
        }
    }
    matrix
}

struct Excitation {
    det: u32,
    op: StringOp,
    sign: f64,
}

fn core_excitations(reference: u32, masks: &[u32]) -> Vec<Excitation> {
    let indices = |m| (0..32).filter(|p| m & (1u32 << p) != 0).collect::<Vec<_>>();
    masks
        .iter()
        .filter_map(|&det| {
            let holes = indices(reference & !det);
            let particles = indices(det & !reference);
            let op = match (&particles[..], &holes[..]) {
                ([a], [i]) => StringOp::One(*a, *i),
                ([a, b], [i, j]) => StringOp::Two(*a, *b, *i, *j),
                _ => return None,
            };
            Some(Excitation { det, op, sign: op.on(reference).unwrap().1 })
        })
        .collect()
}

struct Sector {
    masks: Vec<u32>,
    h: Mat<f64>,
    /// Sparse action table of each pure excitation. Each source/destination
    /// pair has a sign relative to the canonical core determinant ordering.
    maps: Vec<Vec<(usize, usize, f64)>>,
}

impl Sector {
    fn new(masks: Vec<u32>, terms: &[(StringOp, f64)], exc: &[Excitation]) -> Self {
        let h = literal_matrix(&masks, &masks, terms);
        let maps = exc
            .iter()
            .map(|x| {
                masks
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &d)| {
                        let (out, sign) = x.op.on(d)?;
                        Some((masks.binary_search(&out).unwrap(), j, sign * x.sign))
                    })
                    .collect()
            })
            .collect();
        Self { masks, h, maps }
    }

    fn indices(&self, masks: &[u32]) -> Vec<usize> {
        masks.iter().map(|d| self.masks.binary_search(d).unwrap()).collect()
    }

    /// All pure particle-hole excitations commute and square to zero, so the
    /// dense product of (I+t_mu tau_mu) equals the complete finite exponential.
    fn exp(&self, amplitudes: &[f64], sign: f64) -> Mat<f64> {
        let n = self.masks.len();
        let mut result = Mat::identity(n, n);
        for (maps, &t) in self.maps.iter().zip(amplitudes) {
            for &(dest, src, s) in maps {
                let coeff = sign * t * s;
                for k in 0..n {
                    let contribution = coeff * result[(src, k)];
                    result[(dest, k)] += contribution;
                }
            }
        }
        result
    }

    fn transform(&self, bare: &Mat<f64>, t: &[f64]) -> Mat<f64> {
        matmul(&self.exp(t, -1.0), &matmul(bare, &self.exp(t, 1.0)))
    }
}

fn submatrix(m: &Mat<f64>, indices: &[usize]) -> Mat<f64> {
    Mat::from_fn(indices.len(), indices.len(), |i, j| m[(indices[i], indices[j])])
}

fn solve(a: &Mat<f64>, b: &[f64]) -> Vec<f64> {
    let rhs = Col::from_fn(b.len(), |i| b[i]);
    let solution = LuFactor::new(a).solve_vec(&rhs).expect("singular oracle linear system");
    crate::linalg::col_as_slice(&solution).to_vec()
}

struct Cluster {
    t: Vec<f64>,
    hbar: Mat<f64>,
    jac: Mat<f64>,
}

fn spin_ccsd(
    core: &Sector,
    h: &Mat<f64>,
    exc: &[Excitation],
    reference: u32,
    initial: &[f64],
) -> Cluster {
    let reference = core.masks.binary_search(&reference).unwrap();
    let indices: Vec<_> = exc.iter().map(|x| core.masks.binary_search(&x.det).unwrap()).collect();
    let mut t = initial.to_vec();
    for _ in 0..15 {
        let hbar = core.transform(h, &t);
        let residual: Vec<_> = indices.iter().map(|&i| hbar[(i, reference)]).collect();
        // Differentiate the literal similarity: J_ij = <i|[Hbar,tau_j]|C>.
        let mut jac = submatrix(&hbar, &indices);
        for (j, map) in core.maps.iter().enumerate() {
            for &(dest, src, sign) in map {
                if let Ok(i) = indices.binary_search(&dest) {
                    jac[(i, j)] -= sign * hbar[(src, reference)];
                }
            }
        }
        if residual.iter().all(|r| r.abs() < 5e-16) {
            return Cluster { t, hbar, jac };
        }
        let delta = solve(&jac, &residual);
        for (ti, di) in t.iter_mut().zip(delta) {
            *ti -= di;
        }
    }
    panic!("spin-orbital CCSD Newton solve did not converge");
}

struct Root {
    energy: f64,
    l: Vec<f64>,
    r: Vec<f64>,
}

/// Solve in intermediate normalization. The reference-row Rayleigh quotient
/// retains the small field shift when the reference diagonal has been removed.
fn ea_root(h: &Mat<f64>, target: usize) -> Root {
    let mut r = vec![0.0; h.nrows()];
    r[target] = 1.0;
    root_from(h, target, r)
}

fn root_from(h: &Mat<f64>, target: usize, mut r: Vec<f64>) -> Root {
    let n = h.nrows();
    let other: Vec<_> = (0..n).filter(|&i| i != target).collect();
    for iter in 0..24 {
        let action: Vec<f64> = (0..n).map(|i| (0..n).map(|j| h[(i, j)] * r[j]).sum()).collect();
        let energy = action[target];
        let res: Vec<_> = other.iter().map(|&i| action[i] - energy * r[i]).collect();
        if iter >= 3 && res.iter().all(|x| x.abs() < 3e-15) {
            let a = Mat::from_fn(other.len(), other.len(), |i, j| {
                h[(other[j], other[i])] - if i == j { energy } else { 0.0 }
            });
            let rhs: Vec<_> = other.iter().map(|&i| -h[(target, i)]).collect();
            let mut l = vec![0.0; n];
            l[target] = 1.0;
            for (&i, x) in other.iter().zip(solve(&a, &rhs)) {
                l[i] = x;
            }
            let overlap: f64 = l.iter().zip(&r).map(|(x, y)| x * y).sum();
            for li in &mut l {
                *li /= overlap;
            }
            return Root { energy, l, r };
        }
        let jac = Mat::from_fn(other.len(), other.len(), |i, j| {
            let (a, b) = (other[i], other[j]);
            h[(a, b)] - if i == j { energy } else { 0.0 } - r[a] * h[(target, b)]
        });
        for (&i, delta) in other.iter().zip(solve(&jac, &res)) {
            r[i] -= delta;
        }
    }
    panic!("EA root did not converge");
}

fn contract(l: &[f64], op: &Mat<f64>, r: &[f64]) -> f64 {
    (0..r.len()).map(|j| r[j] * (0..l.len()).map(|i| l[i] * op[(i, j)]).sum::<f64>()).sum()
}

fn close(label: &str, actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() < tol,
        "{label}: production={actual:.16e}, oracle={expected:.16e}, |difference|={:.3e}",
        (actual - expected).abs()
    );
}

fn check_matrix(label: &str, actual: &Mat<f64>, expected: &Mat<f64>) {
    assert_eq!((actual.nrows(), actual.ncols()), (expected.nrows(), expected.ncols()));
    for i in 0..expected.nrows() {
        for j in 0..expected.ncols() {
            close(&format!("{label}[{i},{j}]"), actual[(i, j)], expected[(i, j)], BITMASK_TOL);
        }
    }
}

struct AtomOracle {
    reference: u32,
    core: Sector,
    ea: Sector,
    exc: Vec<Excitation>,
    zero: Cluster,
}

impl AtomOracle {
    fn new(spin: &SpinSpace<'_>) -> Self {
        let reference = spin.reference;
        let n = reference.count_ones();
        let masks = spin.masks(n, 0);
        let exc = core_excitations(reference, &masks);
        let terms = spin.hamiltonian();
        let mut core = Sector::new(masks, &terms, &exc);
        let mut ea = Sector::new(spin.masks(n + 1, 1), &terms, &exc);
        let r = core.masks.binary_search(&reference).unwrap();
        let reference_energy = core.h[(r, r)];
        for h in [&mut core.h, &mut ea.h] {
            for i in 0..h.nrows() {
                h[(i, i)] -= reference_energy;
            }
        }
        let zero = spin_ccsd(&core, &core.h, &exc, reference, &vec![0.; exc.len()]);
        Self { reference, core, ea, exc, zero }
    }

    fn core_rdm(&self, norb: usize) -> Mat<f64> {
        let k = self.core.masks.binary_search(&self.reference).unwrap();
        let ix: Vec<_> =
            self.exc.iter().map(|x| self.core.masks.binary_search(&x.det).unwrap()).collect();
        let rhs: Vec<_> = ix.iter().map(|&i| -self.zero.hbar[(k, i)]).collect();
        let lambda = solve(&self.zero.jac.transpose().to_owned(), &rhs);
        let exp_minus = self.core.exp(&self.zero.t, -1.0);
        let exp_plus = self.core.exp(&self.zero.t, 1.0);
        let bra: Vec<_> = (0..self.core.masks.len())
            .map(|j| {
                exp_minus[(k, j)]
                    + ix.iter().zip(&lambda).map(|(&i, l)| l * exp_minus[(i, j)]).sum::<f64>()
            })
            .collect();
        let mut dm = Mat::zeros(norb, norb);
        for p in 0..norb {
            for q in 0..norb {
                let string = StringOp::One(p, q);
                for (j, &d) in self.core.masks.iter().enumerate() {
                    if let Some((out, sign)) = string.on(d) {
                        if let Ok(i) = self.core.masks.binary_search(&out) {
                            dm[(p, q)] += bra[i] * sign * exp_plus[(j, k)];
                        }
                    }
                }
            }
        }
        dm
    }

    /// At an EA pole the projected commutator contributes (E_bra-E_ket) L X R.
    /// It cancels the moving-basis term. Only Hbar acting on the omitted
    /// 3p2h and higher part of X R survives, since X cannot reduce hole rank.
    fn on_shell(
        &self,
        ea_hbar: &Mat<f64>,
        core_dipole: &Mat<f64>,
        ea_indices: &[usize],
        bare_moment: f64,
        bra: &Root,
        ket: &Root,
    ) -> f64 {
        let omega = bra.energy - ket.energy;
        let mut a = self.zero.jac.clone();
        for i in 0..a.nrows() {
            a[(i, i)] -= omega;
        }
        let reference = self.core.masks.binary_search(&self.reference).unwrap();
        let rhs: Vec<_> = self
            .exc
            .iter()
            .map(|ex| {
                let i = self.core.masks.binary_search(&ex.det).unwrap();
                -core_dipole[(i, reference)]
            })
            .collect();
        let x = solve(&a, &rhs);
        let mut r = vec![0.; self.ea.masks.len()];
        for (i, &k) in ea_indices.iter().enumerate() {
            r[k] = ket.r[i];
        }
        let mut xr = vec![0.; self.ea.masks.len()];
        for (map, c) in self.ea.maps.iter().zip(x) {
            for &(out, src, sign) in map {
                xr[out] += c * sign * r[src];
            }
        }
        for &k in ea_indices {
            xr[k] = 0.0;
        }
        bare_moment
            + ea_indices
                .iter()
                .zip(&bra.l)
                .map(|(&i, l)| {
                    l * xr.iter().enumerate().map(|(j, v)| ea_hbar[(i, j)] * v).sum::<f64>()
                })
                .sum::<f64>()
    }

    /// Independently converge T(f) and the EA root of the perturbed Hamiltonian.
    /// The diagonal shift is constant in the field and preserves energy derivatives.
    fn energies(
        &self,
        core_o: &Mat<f64>,
        ea_o: &Mat<f64>,
        ea_indices: &[usize],
        target: usize,
        f: f64,
    ) -> [f64; 2] {
        let core_h = &self.core.h + colmat::Scale(f) * core_o;
        let cluster = spin_ccsd(&self.core, &core_h, &self.exc, self.reference, &self.zero.t);
        let rf = self.core.masks.binary_search(&self.reference).unwrap();
        let mut ea_h = &self.ea.h + colmat::Scale(f) * ea_o;
        let shift = self.ea.h[(ea_indices[target], ea_indices[target])];
        for i in 0..ea_h.nrows() {
            ea_h[(i, i)] -= shift;
        }
        // Removing the zero-field target diagonal before adding its field term
        // retains the latter even when the target shift is tiny.
        ea_h[(ea_indices[target], ea_indices[target])] =
            f * ea_o[(ea_indices[target], ea_indices[target])];
        let hbar = self.ea.transform(&ea_h, &cluster.t);
        let root = ea_root(&submatrix(&hbar, ea_indices), target);
        [cluster.hbar[(rf, rf)], root.energy]
    }
}

/// Three photon sectors exhaust all paths contributing to the quadratic
/// quasienergy shift. The two Fourier coefficients of the perturbation are fD.
fn floquet_blocks(h: &Mat<f64>, d: &Mat<f64>, f: f64, omega: f64, shift: f64) -> Mat<f64> {
    let n = h.nrows();
    Mat::from_fn(3 * n, 3 * n, |i, j| {
        let (a, b) = (i / n, j / n);
        let (p, q) = (i % n, j % n);
        match a.abs_diff(b) {
            0 => h[(p, q)] + if p == q { (a as f64 - 1.0) * omega - shift } else { 0.0 },
            1 => f * d[(p, q)],
            _ => 0.0,
        }
    })
}

/// For the two-electron Li+ reference, ordinary Floquet FCI gives its
/// periodic core wavefunction directly. Recover the connected T1,T2 by
/// taking the logarithm of its CI expansion at each quadrature point.
fn periodic_li_cluster(
    oracle: &AtomOracle,
    core_d: &Mat<f64>,
    f: f64,
    omega: f64,
) -> Vec<[f64; 5]> {
    assert_eq!(oracle.reference.count_ones(), 2);
    let core = &oracle.core;
    let n = core.masks.len();
    let r = core.masks.binary_search(&oracle.reference).unwrap();
    let fc = ea_root(&floquet_blocks(&core.h, core_d, f, omega, 0.0), n + r);
    // Transform the change about T(0); a large constant mode otherwise leaks
    // Fourier roundoff into the tiny ±1 modes at the resonant test fields.
    let mut harmonics: Vec<_> = oracle.zero.t.iter().map(|t| [0., 0., *t, 0., 0.]).collect();
    const SAMPLES: usize = 32;
    for k in 0..SAMPLES {
        let angle = std::f64::consts::TAU * k as f64 / SAMPLES as f64;
        let phase = c64::new(angle.cos(), angle.sin());
        let coeff = |i| fc.r[n + i] + phase * fc.r[2 * n + i] + phase.conj() * fc.r[i];
        let reference = coeff(r);
        let ci: Vec<_> = (0..n).map(|i| coeff(i) / reference).collect();
        let mut disconnected = vec![c64::new(0.0, 0.0); n];
        for (x, map) in oracle.exc.iter().zip(&core.maps) {
            if (oracle.reference & !x.det).count_ones() != 1 {
                continue;
            }
            let single = ci[core.masks.binary_search(&x.det).unwrap()];
            for &(out, src, sign) in map {
                if (oracle.reference & !core.masks[src]).count_ones() == 1 {
                    disconnected[out] += single * ci[src] * (0.5 * sign);
                }
            }
        }
        for ((x, ts), t0) in oracle.exc.iter().zip(&mut harmonics).zip(&oracle.zero.t) {
            let i = core.masks.binary_search(&x.det).unwrap();
            let amplitude = ci[i] - disconnected[i] - *t0;
            for (q, t) in ts.iter_mut().enumerate() {
                let theta = (2 - q as i32) as f64 * angle;
                *t += (amplitude * c64::new(theta.cos(), theta.sin())).re / SAMPLES as f64;
            }
        }
    }
    harmonics
}

fn li_floquet_ea(
    oracle: &AtomOracle,
    bare: [&Mat<f64>; 2],
    ei: &[usize],
    target: usize,
    f: f64,
    omega: f64,
) -> Mat<f64> {
    let [core_d, ea_d] = bare;
    let harmonics = periodic_li_cluster(oracle, core_d, f, omega);
    let ea = &oracle.ea;
    let n = ea.masks.len();
    let mut t = Mat::zeros(3 * n, 3 * n);
    for (modes, map) in harmonics.iter().zip(&ea.maps) {
        for &(dest, src, sign) in map {
            for a in 0..3 {
                for b in 0..3 {
                    t[(a * n + dest, b * n + src)] += sign * modes[2 + a - b];
                }
            }
        }
    }
    // With two core electrons T³=0, also in photon space.
    let even = Mat::<f64>::identity(3 * n, 3 * n) + colmat::Scale(0.5) * matmul(&t, &t);
    let full = floquet_blocks(&ea.h, ea_d, f, omega, ea.h[(ei[target], ei[target])]);
    let hbar = matmul(&(&even - &t), &matmul(&full, &(&even + &t)));
    let projected: Vec<_> = (0..3).flat_map(|a| ei.iter().map(move |i| a * n + i)).collect();
    submatrix(&hbar, &projected)
}

/// Represent the three low-lying zero-field states explicitly. In this basis
/// scalar H has exactly diagonal S/P columns and rows. Evaluating the photon
/// offsets as excitation energies keeps the resonant splitting near zero even
/// when the fine-structure gap is six orders smaller than the total energy.
struct PoleBasis {
    right: Mat<f64>,
    inverse: Mat<f64>,
    unperturbed: Mat<f64>,
}

impl PoleBasis {
    fn new(h: &Mat<f64>, roots: &[Root], targets: &[usize], omega: f64) -> Self {
        let n = h.nrows();
        let v = Mat::from_fn(n, n, |i, j| {
            if let Some(k) = targets.iter().position(|t| *t == j) {
                return roots[k].r[i];
            }
            // Every complementary column is biorthogonal to all three low roots.
            (if i == j { 1.0 } else { 0.0 }) - roots.iter().map(|s| s.r[i] * s.l[j]).sum::<f64>()
        });
        let inverse = LuFactor::new(&v).solve_mat(&Mat::identity(n, n)).unwrap();
        let hv = matmul(&inverse, &matmul(h, &v));
        let mut base = hv.clone();
        for (&i, s) in targets.iter().zip(roots) {
            for j in 0..n {
                base[(i, j)] = 0.;
                base[(j, i)] = 0.;
            }
            base[(i, i)] = s.energy;
        }
        // These are exact symmetry zeros, up to roundoff in the dense transform.
        assert!((&base - &hv).norm_max() < 1e-12);
        let replicate = |a: &Mat<f64>| {
            Mat::from_fn(3 * n, 3 * n, |i, j| if i / n == j / n { a[(i % n, j % n)] } else { 0.0 })
        };
        let right = replicate(&v);
        let inverse = replicate(&inverse);
        let mut unperturbed = replicate(&base);
        for i in 0..3 * n {
            unperturbed[(i, i)] =
                (base[(i % n, i % n)] - roots[0].energy) + (i / n) as f64 * omega - omega;
        }
        Self { right, inverse, unperturbed }
    }

    fn strength(
        &self,
        target_s: usize,
        target_p: usize,
        step: f64,
        perturbation: impl Fn(f64) -> Mat<f64>,
    ) -> f64 {
        let n = self.right.nrows() / 3;
        let mut slope = 0.0;
        for (k, weight) in [4. / 5., -1. / 5., 4. / 105., -1. / 280.].into_iter().enumerate() {
            let f = (k + 1) as f64 * step;
            let dh = matmul(&self.inverse, &matmul(&perturbation(f), &self.right));
            let h = &self.unperturbed + &dh;
            let branch = |sign: f64| {
                let mut r = vec![0.; 3 * n];
                r[n + target_s] = 1.;
                r[target_p] = sign;
                root_from(&h, n + target_s, r).energy
            };
            slope += weight * (branch(1.) - branch(-1.)).abs() / step;
        }
        slope
    }
}

fn li_ionic_sos(oracle: &AtomOracle, d: &Mat<f64>, omega: f64) -> f64 {
    let (e, v) = crate::linalg::symmetric_eigen(&oracle.core.h);
    let g = (0..e.len()).min_by(|&a, &b| e[a].total_cmp(&e[b])).unwrap();
    let eigen_d = crate::linalg::matmul_tr_a(&v, &matmul(d, &v));
    (0..e.len())
        .filter(|&j| j != g)
        .map(|j| {
            let gap = e[j] - e[g];
            eigen_d[(g, j)] * eigen_d[(j, g)] * ((gap - omega).recip() + (gap + omega).recip())
        })
        .sum()
}

fn masks(determinants: Vec<Vec<usize>>) -> Vec<u32> {
    determinants.iter().map(|occ| occ.iter().fold(0, |d, p| d | (1 << p))).collect()
}

fn check_atom(z: u32, mass: u32, virtuals: usize) {
    use super::{AxialSpace, CoreResponse, Derivatives, E1Transition, Property};
    let mut config = DcbConfig::coulomb_only(z, Some(mass), 1);
    config.n_spans = 20;
    config.l_max = 1;
    config.r_max = 30.0;
    let df = DiracFockAtom::solve(config);
    assert!(df.scf_converged);
    let cfg = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: virtuals,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 160,
        tol: 2e-14,
        mixing: 0.55,
        core_min_energy_au: crate::dcb::all_order::outer_core_energy_cutoff(&df, 1),
    };
    let cs = CoulombSpace::build(&df, &cfg);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.core.final_residual <= cfg.tol);
    let spin = SpinSpace::new(&cs);
    let oracle = AtomOracle::new(&spin);
    let ax = AxialSpace::new(&cs, &cc).unwrap();
    assert_eq!(ax.orbitals(), spin.spin);
    let core_dets = masks(ax.core_determinants());
    let ea_dets = masks(ax.ea_determinants());
    assert_eq!(core_dets[0], spin.reference);
    assert_eq!(core_dets.len(), 1 + oracle.exc.len());
    let expected_ea: Vec<_> = oracle
        .ea
        .masks
        .iter()
        .copied()
        .filter(|&d| (spin.reference & !d).count_ones() <= 1)
        .collect();
    let mut sorted = ea_dets.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, expected_ea, "incomplete M=1/2 EA block");
    let ci = oracle.core.indices(&core_dets);
    let ei = oracle.ea.indices(&ea_dets);
    let full_ea_hbar = oracle.ea.transform(&oracle.ea.h, &oracle.zero.t);
    let h_ea = submatrix(&full_ea_hbar, &ei);
    check_matrix("Hbar core", &ax.h().core, &submatrix(&oracle.zero.hbar, &ci));
    check_matrix("Hbar EA", &ax.h().ea, &h_ea);
    let resp = CoreResponse::new(&ax).unwrap();
    let core_energy = oracle.zero.hbar[(ci[0], ci[0])];
    close("core energy", cc.e_corr_core_au, core_energy, BITMASK_TOL);

    let mut lambda_residual = 0.0_f64;
    // Apply the independently formed Jacobian transpose to production Lambda.
    for (j, ex) in oracle.exc.iter().enumerate() {
        let k = oracle.core.masks.binary_search(&ex.det).unwrap();
        let lhs = oracle.zero.hbar[(ci[0], k)]
            + oracle
                .exc
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let prod = core_dets.iter().position(|d| *d == x.det).unwrap() - 1;
                    resp.lambda[prod] * oracle.zero.jac[(i, j)]
                })
                .sum::<f64>();
        close("Lambda stationarity", lhs, 0.0, BITMASK_TOL);
        lambda_residual = lambda_residual.max(lhs.abs());
    }
    let rdm = oracle.core_rdm(spin.spin.len());
    let production_rdm = ax.core_density(&resp);
    check_matrix("core one-body density", &production_rdm, &rdm);
    eprintln!(
        "Z={z} max Hbar(core/EA)={:.3e}/{:.3e}, Lambda residual={lambda_residual:.3e}, 1RDM={:.3e}",
        (&ax.h().core - submatrix(&oracle.zero.hbar, &ci)).norm_max(),
        (&ax.h().ea - &h_ea).norm_max(),
        (&production_rdm - &rdm).norm_max()
    );

    let m1_reduced = reduced_m1_matrix(&df, &cs, NuclearMagnetizationModel::Point);
    let ea_prop = |radial: &[f64]| {
        let spin_op = one_electron(&spin.rank_one(radial));
        let bare = literal_matrix(&oracle.ea.masks, &oracle.ea.masks, &spin_op);
        submatrix(&oracle.ea.transform(&bare, &oracle.zero.t), &ei)
    };
    let e1 = ax.tensor(&cs.z_e1, 1);
    let m1 = ax.tensor(&m1_reduced, 1);
    if z == 3 && virtuals == 1 {
        let other = AxialSpace::new(&cs, &cc).unwrap();
        let mismatched = other.tensor(&cs.z_e1, 1);
        assert!(resp.core_polarizability(&ax, &mismatched, 0.).is_err());
        assert!(resp.core_polarizability(&other, &e1, 0.).is_err());
    }
    let e1_exact = ea_prop(&cs.z_e1);
    let m1_exact = ea_prop(&m1_reduced);
    check_matrix("E1 Obar", &e1.value().ea, &e1_exact);
    check_matrix("M1 Obar", &m1.value().ea, &m1_exact);

    let j2 = submatrix(&spin.j2(&oracle.ea.masks, 1), &ei);
    let we = |j: f64, k: f64| {
        (-1.0_f64).powi((j - 0.5).round() as i32) * wigner3j(j, 1.0, k, -0.5, 0.0, 0.5)
    };
    let mut roots = Vec::new();
    let mut prod = Vec::new();
    let mut max_single = 0.0_f64;
    let mut targets = Vec::new();
    let mut max_m1 = 0.0_f64;
    let mut max_r = 0.0_f64;
    let mut max_l = 0.0_f64;
    let mut max_overlap = 0.0_f64;
    for kappa in [-1, 1, -2] {
        let v = cs.lowest_valence_idx(kappa).unwrap();
        let j = cs.orbs[v].j;
        let p = spin.spin.iter().position(|o| *o == (v, 1)).unwrap();
        let target = ea_dets.iter().position(|d| *d == (spin.reference | (1 << p))).unwrap();
        targets.push(target);
        let h = Mat::from_fn(ei.len(), ei.len(), |i, k| {
            h_ea[(i, k)] + 0.25 * (j2[(i, k)] - if i == k { j * (j + 1.0) } else { 0.0 })
        });
        let root = ea_root(&h, target);
        let val = solve_ccsd_valence(&cs, &cc, v, &cfg);
        max_single = max_single.max(val.s1.iter().map(|x| x.abs()).fold(0., f64::max));
        assert!(val.final_residual <= cfg.tol);
        let energy = cc.e_corr_core_au + cs.orbs[v].energy_au + val.delta_e_au;
        close("EA energy", energy, root.energy, BITMASK_TOL);
        let state = resp.state(&ax, energy, &ax.right(&val)).unwrap();
        for i in 0..ei.len() {
            max_r = max_r.max((state.right[i] - root.r[i]).abs());
            max_l = max_l.max((state.left[i] - root.l[i]).abs());
            close(&format!("R[{kappa},{i}]"), state.right[i], root.r[i], BITMASK_TOL);
            close(&format!("L[{kappa},{i}]"), state.left[i], root.l[i], BITMASK_TOL);
        }
        let overlap = state.left.iter().zip(&state.right).map(|(l, r)| l * r).sum::<f64>();
        close("L dot R", overlap, 1.0, BITMASK_TOL);
        max_overlap = max_overlap.max((overlap - 1.0).abs());
        max_m1 = max_m1.max(
            ((resp.diagonal(&state, &m1).pure - contract(&root.l, &m1_exact, &root.r)) / we(j, j))
                .abs(),
        );
        close(
            "reduced pure M1",
            resp.diagonal(&state, &m1).pure / we(j, j),
            contract(&root.l, &m1_exact, &root.r) / we(j, j),
            BITMASK_TOL,
        );
        roots.push(root);
        prod.push(state);
    }
    let core_d = literal_matrix(
        &oracle.core.masks,
        &oracle.core.masks,
        &one_electron(&spin.rank_one(&cs.z_e1)),
    );
    let core_d = oracle.core.transform(&core_d, &oracle.zero.t);
    check_matrix("core E1 Obar", &e1.value().core, &submatrix(&core_d, &ci));
    let mut max_directed = 0.0_f64;
    let mut max_on_shell = 0.0_f64;
    let j = [0.5, 0.5, 1.5];
    for w in 1..=2 {
        let line = E1Transition::from_states(&prod[w], j[w], &prod[0], j[0], &e1).unwrap();
        for (a, b, directed) in [(w, 0, line.bra_from_ket), (0, w, line.ket_from_bra)] {
            let moment = contract(&roots[a].l, &e1_exact, &roots[b].r);
            let factor = we(j[a], j[b]);
            let exact =
                oracle.on_shell(&full_ea_hbar, &core_d, &ei, moment, &roots[a], &roots[b]) / factor;
            let on_shell = resp.transition(&ax, &prod[a], &prod[b], &e1).unwrap() / factor;
            max_on_shell = max_on_shell.max((on_shell - exact).abs());
            max_directed = max_directed.max((directed - moment / factor).abs());
            close("reduced on-shell E1", on_shell, exact, BITMASK_TOL);
            close("reduced directed E1", directed, moment / factor, BITMASK_TOL);
        }
    }

    if virtuals > 1 {
        assert!(max_single > 1e-7, "second radial shell did not mix");
        let full_j2 = spin.j2(&oracle.ea.masks, 1);
        let full_d = literal_matrix(
            &oracle.ea.masks,
            &oracle.ea.masks,
            &one_electron(&spin.rank_one(&cs.z_e1)),
        );
        let full_m = literal_matrix(
            &oracle.ea.masks,
            &oracle.ea.masks,
            &one_electron(&spin.rank_one(&m1_reduced)),
        );
        let mut fci = Vec::new();
        let mut energies = Vec::new();
        for (i, j) in [0.5, 0.5, 1.5].into_iter().enumerate() {
            let h = Mat::from_fn(full_j2.nrows(), full_j2.ncols(), |p, q| {
                oracle.ea.h[(p, q)]
                    + 0.25 * (full_j2[(p, q)] - if p == q { j * (j + 1.0) } else { 0.0 })
            });
            let root = ea_root(&h, ei[targets[i]]);
            let norm = root.r.iter().map(|v| v * v).sum::<f64>().sqrt();
            fci.push(root.r.into_iter().map(|v| v / norm).collect::<Vec<_>>());
            energies.push(root.energy);
        }
        // T1+T2 spans the full two-electron ionic problem. In the neutral
        // three-electron space the complement of 1p+2p1h contains precisely
        // the 3p2h determinants. The FCI-minus-CC differences isolate their
        // effect for these fixed orbitals, l cutoff, and Coulomb integrals.
        assert_eq!(spin.reference.count_ones(), 2);
        assert!(oracle.ea.masks.iter().all(|d| (spin.reference & !d).count_ones() <= 2));
        eprintln!("Li two-shell: max radial EA single={max_single:.4e}, EA projected/full={}/{}, max R/L differences={max_r:.3e}/{max_l:.3e}",ei.len(),oracle.ea.masks.len());
        for (j, w) in [(0.5, 1), (1.5, 2)] {
            let factor = we(j, 0.5).abs();
            let full = contract(&fci[w], &full_d, &fci[0]).abs() / factor;
            let fixed =
                (prod[w].moment(&prod[0], &e1) * prod[0].moment(&prod[w], &e1)).sqrt() / factor;
            let relaxed = (resp.transition(&ax, &prod[w], &prod[0], &e1).unwrap()
                * resp.transition(&ax, &prod[0], &prod[w], &e1).unwrap())
            .sqrt()
                / factor;
            eprintln!("Li two-shell D{w} reduced magnitude: fixed-T={fixed:.12}, on-shell={relaxed:.12}, FCI={full:.12}, FCI−on-shell={:.5e}",full-relaxed);
        }
        let m = resp.diagonal(&prod[0], &m1);
        let m1_fci = contract(&fci[0], &full_m, &fci[0]) / we(0.5, 0.5);
        eprintln!("Li two-shell S reduced M1: pure={:.12}, relaxed={:.12}, FCI={m1_fci:.12}, FCI−relaxed={:.5e}",m.pure/we(0.5,0.5),m.relaxed/we(0.5,0.5),m1_fci-m.relaxed/we(0.5,0.5));
        let n = oracle.ea.masks.len();
        let resolvent = Mat::from_fn(n, n, |i, j| {
            oracle.ea.h[(i, j)] - if i == j { energies[0] } else { 0.0 } + fci[0][i] * fci[0][j]
        });
        let d_g: Vec<f64> =
            (0..n).map(|i| (0..n).map(|j| full_d[(i, j)] * fci[0][j]).sum()).collect();
        let fci_alpha =
            2.0 * d_g.iter().zip(solve(&resolvent, &d_g)).map(|(d, v)| d * v).sum::<f64>();
        let alpha = resp.polarizability(&ax, &prod[0], &e1, 0.0).unwrap();
        eprintln!(
            "Li two-shell alpha(0): CCSD={:.12}, FCI={fci_alpha:.12}, FCI−CCSD={:.5e}",
            alpha.total,
            fci_alpha - alpha.total
        );
        return;
    }

    let literal = |s: &Sector, op: &Mat<f64>| literal_matrix(&s.masks, &s.masks, &one_electron(op));
    let field = |op: &Mat<f64>| (literal(&oracle.core, op), literal(&oracle.ea, op));
    let slope = |core_field: &Mat<f64>, ea_field: &Mat<f64>, index: usize, h: f64| {
        let mut slope = [0.0; 2];
        for (k, w) in [4.0 / 5.0, -1.0 / 5.0, 4.0 / 105.0, -1.0 / 280.0].into_iter().enumerate() {
            let f = h * (k + 1) as f64;
            let plus = oracle.energies(core_field, ea_field, &ei, targets[index], f);
            let minus = oracle.energies(core_field, ea_field, &ei, targets[index], -f);
            for i in 0..2 {
                slope[i] += w * (plus[i] - minus[i]) / h;
            }
        }
        slope
    };
    // A scalar with a nonzero core trace and core-virtual radial mixing
    // independently checks the total-energy convention for Lambda and Z.
    let scalar = Mat::from_fn(spin.spin.len(), spin.spin.len(), |p, q| {
        let (a, m) = spin.spin[p];
        let (b, n) = spin.spin[q];
        if p == q {
            0.125
        } else if m == n && cs.orbs[a].kappa == cs.orbs[b].kappa {
            0.2 / (1 + a.abs_diff(b)) as f64
        } else {
            0.0
        }
    });
    let (c, e) = field(&scalar);
    let scalar_fd = slope(&c, &e, 0, 5e-4);
    let scalar_derivative = resp.diagonal(&prod[0], &ax.one_body(&scalar));
    close("scalar core first derivative", scalar_derivative.core, scalar_fd[0], BITMASK_TOL);
    close("scalar total first derivative", scalar_derivative.relaxed, scalar_fd[1], BITMASK_TOL);
    eprintln!(
        "Z={z} scalar core/neutral={:.12}/{:.12}, finite-field errors={:.3e}/{:.3e}",
        scalar_derivative.core,
        scalar_derivative.relaxed,
        scalar_derivative.core - scalar_fd[0],
        scalar_derivative.relaxed - scalar_fd[1]
    );
    let (c, e) = field(&spin.rank_one(&m1_reduced));
    eprintln!("Z={z} max R={max_r:.3e}, L={max_l:.3e}, L⋅R−1={max_overlap:.3e}, reduced pure M1={max_m1:.3e}, directed E1={max_directed:.3e}, on-shell E1={max_on_shell:.3e}");
    let fine_split = (roots[2].energy - roots[1].energy).abs();
    let p1p3 = contract(&roots[1].l, &m1_exact, &roots[2].r).abs();
    let p3p1 = contract(&roots[2].l, &m1_exact, &roots[1].r).abs();
    let diag_split = (resp.diagonal(&prod[1], &m1).pure - resp.diagonal(&prod[2], &m1).pure).abs();
    let p_step = (0.015 * fine_split / p1p3.max(p3p1).max(diag_split)).min(0.0005);
    for (index, h) in [0.0005, p_step, p_step].into_iter().enumerate() {
        // These steps resolve the fine-structure gap with both P roots present.
        let slope = slope(&c, &e, index, h);
        let diagonal = resp.diagonal(&prod[index], &m1);
        eprintln!("Z={z} M1 state {index} (M=1/2) pure={:.13e}, relaxed={:.13e}, finite-field={:.13e}, error={:.3e}, step={h:.3e}",
            diagonal.pure,diagonal.relaxed,slope[1],diagonal.relaxed-slope[1]);
        for (d, fd) in [(diagonal.core, slope[0]), (diagonal.relaxed, slope[1])] {
            close("relaxed first derivative", d, fd, BITMASK_TOL);
        }
    }

    let (c, e) = field(&spin.rank_one(&cs.z_e1));
    let h = 0.00020;
    let energy = |f| oracle.energies(&c, &e, &ei, targets[0], f);
    let zero = energy(0.0);
    let mut curvature = [0.0; 2];
    // Centered nine-point second derivative. Subtract E(0) before summing
    // weights so their cancellation does not discard the Stark shift.
    for (k, weight) in [8.0 / 5.0, -1.0 / 5.0, 8.0 / 315.0, -1.0 / 560.0].into_iter().enumerate() {
        let f = h * (k + 1) as f64;
        let plus = energy(f);
        let minus = energy(-f);
        for i in 0..2 {
            curvature[i] += weight * ((plus[i] - zero[i]) + (minus[i] - zero[i])) / h.powi(2);
        }
    }
    let alpha = resp.polarizability(&ax, &prod[0], &e1, 0.0).unwrap();
    let ionic = resp.core_polarizability(&ax, &e1, 0.0).unwrap();
    close("closed-core and combined CCSD response", ionic, alpha.core, BITMASK_TOL);
    for (actual, reference) in [(ionic, -curvature[0]), (alpha.total, -curvature[1])] {
        close("static polarizability", actual, reference, 1e-9);
    }
    if spin.reference.count_ones() == 2 {
        // Below and above the principal neutral doublet; neither frequency
        // coincides with a projected EA pole or an ionic excitation.
        for omega in [0.018, 0.095] {
            let ac = resp.polarizability(&ax, &prod[0], &e1, omega).unwrap();
            let ionic = li_ionic_sos(&oracle, &c, omega);
            close("ionic FCI dynamic polarizability", ac.core, ionic, BITMASK_TOL);
            close(
                "closed-shell FCI resolvent",
                resp.core_polarizability(&ax, &e1, omega).unwrap(),
                ionic,
                BITMASK_TOL,
            );
            let f = 0.00014;
            let energy = |field| {
                let h = li_floquet_ea(&oracle, [&c, &e], &ei, targets[0], field, omega);
                ea_root(&h, ei.len() + targets[0]).energy
            };
            let zero = energy(0.0);
            let mut alpha_ac = 0.0;
            for (k, weight) in
                [8.0 / 5.0, -1.0 / 5.0, 8.0 / 315.0, -1.0 / 560.0].into_iter().enumerate()
            {
                let field = f * (k + 1) as f64;
                alpha_ac -=
                    weight * ((energy(field) - zero) + (energy(-field) - zero)) / (2. * f * f);
            }
            eprintln!("Z={z}, omega={omega}, core FCI error={:.3e}, neutral alpha(omega)={:.12}, finite Floquet field={alpha_ac:.12}, error={:.3e}",ac.core-ionic,ac.total,ac.total-alpha_ac);
            close("neutral Floquet dynamic polarizability", ac.total, alpha_ac, 1e-9);
        }
        // At each independent D-line frequency the zeroth-photon S and
        // minus-one-photon P roots are degenerate. The linear avoided-crossing
        // splitting measures the product of the two directed on-shell vertices.
        for w in 1..=2 {
            let omega = roots[w].energy - roots[0].energy;
            let up = resp.transition(&ax, &prod[w], &prod[0], &e1).unwrap();
            let down = resp.transition(&ax, &prod[0], &prod[w], &e1).unwrap();
            let expected = (up * down).sqrt();
            let basis = PoleBasis::new(&h_ea, &roots, &targets, omega);
            let h0 = li_floquet_ea(&oracle, [&c, &e], &ei, targets[0], 0.0, omega);
            let relaxed =
                |field| li_floquet_ea(&oracle, [&c, &e], &ei, targets[0], field, omega) - &h0;
            let frozen =
                |field| floquet_blocks(&Mat::zeros(ei.len(), ei.len()), &e1_exact, field, 0.0, 0.0);
            let fixed = (prod[w].moment(&prod[0], &e1) * prod[0].moment(&prod[w], &e1)).sqrt();
            let factor = we([0.5, 0.5, 1.5][w], 0.5).abs();
            // Bound the dimensionless perturbation of the neighboring P root
            // using the bare dipole. Repeat at half that field independently.
            let step = 0.01 * fine_split / spin.rank_one(&cs.z_e1).norm_max();
            for h in [step, 0.5 * step] {
                let f0 = basis.strength(targets[0], targets[w], h, frozen) / factor;
                let f1 = basis.strength(targets[0], targets[w], h, relaxed) / factor;
                eprintln!("Z={z}, D{w} step={h:.3e}, reduced fixed-T/finite={:.12}/{f0:.12} diff={:.3e}, on-shell/finite={:.12}/{f1:.12} diff={:.3e}",fixed/factor,fixed/factor-f0,expected/factor,expected/factor-f1);
                close("fixed-T D-line Floquet splitting", fixed / factor, f0, BITMASK_TOL);
                close("relaxed D-line Floquet splitting", expected / factor, f1, BITMASK_TOL);
                assert!((f0 - f1).abs() > 1e-7, "frozen T reproduced the on-shell pole strength");
            }
        }
    }
    eprintln!("Z={z}, active core electrons={}, determinants core/EA={}/{}, alpha(core)={:.12} alpha(neutral)={:.12}, curvature errors={:.3e}/{:.3e}",spin.reference.count_ones(),oracle.core.masks.len(),oracle.ea.masks.len(),alpha.core,alpha.total,alpha.core+curvature[0],alpha.total+curvature[1]);
}
