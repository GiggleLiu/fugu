//! Literal determinant matrices for the perturbative triples moments, the ground
//! commutator, and a fully iterated CCSDT ground and SDT excitation spectrum.
//! All exponentials run to nilpotence in the complete finite determinant block.
use std::collections::{BTreeMap, BTreeSet};

use super::{angular_matrix, bare_matrix, close, determinants, inner, mul_vec};
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use crate::dcb::ee_eom::{EeRoot, EeSector};
use crate::dcb::slater_oracle::{act, Oracle, Term};
use crate::linalg::{lu_solve_vec, matmul, matmul_tr_a, symmetric_eigen};
use colmat::{Col, Mat, Par};

/// The electron string tau produces an ascending canonical determinant on
/// the reference, up to its fermionic sign. Indices are electron bit positions.
#[derive(Clone)]
enum StringOp {
    Sd(Term),
    Triple([usize; 3], [usize; 3]),
}

impl StringOp {
    fn from_det(o: &Oracle, det: u32) -> Option<Self> {
        let hs: Vec<_> = o.core.iter().copied().filter(|i| det & (1 << i) == 0).collect();
        let ps: Vec<_> = o.virtuals.iter().copied().filter(|a| det & (1 << a) != 0).collect();
        match (hs.as_slice(), ps.as_slice()) {
            ([i], [a]) => Some(Self::Sd(Term::One(*a, *i))),
            ([i, j], [a, b]) => Some(Self::Sd(Term::Two(*a, *b, *i, *j))),
            ([i, j, k], [a, b, c]) => Some(Self::Triple([*i, *j, *k], [*a, *b, *c])),
            _ => None,
        }
    }

    fn apply(&self, det: u32) -> Option<(u32, f64)> {
        match *self {
            Self::Sd(term) => term.apply(det),
            Self::Triple([i, j, k], [a, b, c]) => {
                act(det, [(i, false), (j, false), (k, false), (c, true), (b, true), (a, true)])
            }
        }
    }

    // Entries of tau/<D|tau|0>, so its reference column has unit coefficient on D.
    fn links(&self, dets: &[u32], reference: u32) -> Vec<(usize, usize, f64)> {
        let (_, phase) = self.apply(reference).unwrap();
        dets.iter()
            .enumerate()
            .filter_map(|(col, &ket)| {
                let (bra, sign) = self.apply(ket)?;
                Some((dets.binary_search(&bra).unwrap(), col, phase * sign))
            })
            .collect()
    }
}

struct Block {
    dets: Vec<u32>,
    h: Mat<f64>,
    t12: Mat<f64>,
    hbar: Mat<f64>,
    max_rank: usize,
}

impl Block {
    fn new(cs: &CoulombSpace, o: &Oracle, parity: u8) -> Self {
        let dets = determinants(cs, o, 0, parity, u32::MAX);
        let h = bare_matrix(&dets, &dets, &o.hn, o.constant);
        let t12 = bare_matrix(&dets, &dets, &o.cluster, 0.);
        let max_rank = o.core.len().min(o.virtuals.len());
        let hbar = transform(&h, &t12, max_rank);
        Self { dets, h, t12, hbar, max_rank }
    }
}

fn transform(h: &Mat<f64>, t: &Mat<f64>, max_rank: usize) -> Mat<f64> {
    let identity = Mat::identity(h.nrows(), h.ncols());
    let (mut positive, mut negative) = (identity.clone(), identity.clone());
    let mut power = identity;
    let mut factorial = 1.0;
    for k in 1..=max_rank {
        power = matmul(t, &power);
        factorial *= k as f64;
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        for j in 0..power.ncols() {
            for i in 0..power.nrows() {
                let v = power[(i, j)] / factorial;
                positive[(i, j)] += v;
                negative[(i, j)] += sign * v;
            }
        }
    }
    matmul(&negative, &matmul(h, &positive))
}

struct GroundString {
    op: StringOp,
    row: usize,
    links: Vec<(usize, usize, f64)>,
}

fn cluster_matrix(n: usize, links: &[Vec<(usize, usize, f64)>], t: &[f64]) -> Mat<f64> {
    let mut matrix = Mat::zeros(n, n);
    for (l, &v) in links.iter().zip(t) {
        for &(i, j, sign) in l {
            matrix[(i, j)] += sign * v;
        }
    }
    matrix
}

struct Ground {
    energy: f64,
    residual: f64,
    odd_hbar: Mat<f64>,
}

// Newton in every even M=0 single, double and triple. The exact Jacobian
// column is [Hbar,tau_nu]|0>. Determinants above triples enter each transform.
fn solve_ccsdt(o: &Oracle, even: &Block, odd: &Block) -> Ground {
    let reference = even.dets.binary_search(&o.reference).unwrap();
    let strings: Vec<_> = even
        .dets
        .iter()
        .enumerate()
        .filter_map(|(row, &d)| {
            let op = StringOp::from_det(o, d)?;
            let links = op.links(&even.dets, o.reference);
            Some(GroundString { op, row, links })
        })
        .collect();
    let links: Vec<_> = strings.iter().map(|s| s.links.clone()).collect();
    let mut t: Vec<_> = strings.iter().map(|s| even.t12[(s.row, reference)]).collect();
    for _ in 0..16 {
        let cluster = cluster_matrix(even.dets.len(), &links, &t);
        let hbar = transform(&even.h, &cluster, even.max_rank);
        let r = Col::from_fn(strings.len(), |i| hbar[(strings[i].row, reference)]);
        let residual = r.iter().map(|x| x.abs()).fold(0.0, f64::max);
        if residual < 2e-14 {
            let odd_links: Vec<_> =
                strings.iter().map(|s| s.op.links(&odd.dets, o.reference)).collect();
            let odd_cluster = cluster_matrix(odd.dets.len(), &odd_links, &t);
            return Ground {
                energy: hbar[(reference, reference)],
                residual,
                odd_hbar: transform(&odd.h, &odd_cluster, odd.max_rank),
            };
        }
        let j = Mat::from_fn(strings.len(), strings.len(), |i, j| {
            let row = strings[i].row;
            hbar[(row, strings[j].row)]
                - strings[j]
                    .links
                    .iter()
                    .filter(|&&(bra, _, _)| bra == row)
                    .map(|&(_, ket, sign)| sign * hbar[(ket, reference)])
                    .sum::<f64>()
        });
        let step = lu_solve_vec(&j, &r).expect("singular determinant CCSDT amplitude Jacobian");
        for (x, dx) in t.iter_mut().zip(step.iter()) {
            *x -= dx;
        }
    }
    panic!("determinant CCSDT ground did not converge")
}

struct ExactRoot {
    omega: f64,
    vector: Vec<f64>,
}

// Project J with the spectrum of J_- J_+ at M=0. This also assigns J to
// triples, independently of the coupled singles/doubles used by production.
fn sdt_spectrum(
    cs: &CoulombSpace,
    o: &Oracle,
    odd: &Block,
    ground: &Ground,
    j: usize,
) -> Vec<ExactRoot> {
    let sdt = determinants(cs, o, 0, 1, 3);
    let m1 = determinants(cs, o, 2, 1, 3);
    let up: Vec<_> = o
        .orbitals
        .iter()
        .enumerate()
        .filter_map(|(p, from)| {
            let q = o
                .orbitals
                .iter()
                .position(|to| to.radial == from.radial && to.m2 == from.m2 + 2)?;
            let m = 0.5 * from.m2 as f64;
            Some((Term::One(q, p), ((from.j - m) * (from.j + m + 1.)).sqrt()))
        })
        .collect();
    let ladder = bare_matrix(&m1, &sdt, &up, 0.0);
    let (j2, u) = symmetric_eigen(&matmul_tr_a(&ladder, &ladder));
    let ids: Vec<_> =
        (0..j2.len()).filter(|&i| (j2[i] - (j * (j + 1)) as f64).abs() < 1e-9).collect();
    let angular = Mat::from_fn(sdt.len(), ids.len(), |i, k| u[(i, ids[k])]);
    let rows: Vec<_> = sdt.iter().map(|d| odd.dets.binary_search(d).unwrap()).collect();
    let jacobian = Mat::from_fn(sdt.len(), sdt.len(), |i, k| {
        ground.odd_hbar[(rows[i], rows[k])] - if i == k { ground.energy } else { 0. }
    });
    let projected = matmul_tr_a(&angular, &matmul(&jacobian, &angular));
    let eig = projected.eigen(Par::Seq).expect("determinant EOM-CCSDT diagonalization failed");
    (0..ids.len())
        .filter_map(|k| {
            let value = eig.S()[k];
            if value.im.abs() > 1e-10 {
                return None;
            }
            let col = eig.U().col(k);
            let pivot = (0..ids.len())
                .max_by(|&a, &b| col[a].norm_sqr().total_cmp(&col[b].norm_sqr()))
                .unwrap();
            let phase = col[pivot].conj() / col[pivot].norm();
            let coeff: Vec<_> = (0..ids.len()).map(|i| (col[i] * phase).re).collect();
            let mut v = mul_vec(&angular, &coeff);
            let norm = inner(&v, &v).sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
            for (&x, hx) in v.iter().zip(mul_vec(&jacobian, &v)) {
                close(hx, value.re * x, 1e-11, "literal CCSDT excitation residual");
            }
            let mut vector = vec![0.0; odd.dets.len()];
            for (&row, x) in rows.iter().zip(v) {
                vector[row] = x;
            }
            Some(ExactRoot { omega: value.re, vector })
        })
        .collect()
}

type Key = ([usize; 3], [usize; 3]);

struct Triple {
    key: Key,
    row: usize,
    phase: f64,
    gap: f64,
    op: StringOp,
}

fn triples(cs: &CoulombSpace, o: &Oracle, sector: &EeSector, block: &Block) -> Vec<Triple> {
    let spin = &sector.basis.spin;
    let energy = |p: usize| cs.orbs[o.orbitals[p].radial].energy_au;
    block
        .dets
        .iter()
        .enumerate()
        .filter_map(|(row, &det)| {
            let op = StringOp::from_det(o, det)?;
            let StringOp::Triple(h, p) = op else { return None };
            let hole = |i: usize| {
                spin.occ
                    .iter()
                    .position(|s| s.orb == o.orbitals[i].radial && s.m2 == o.orbitals[i].m2)
                    .unwrap()
            };
            let part = |i: usize| {
                spin.vir
                    .iter()
                    .position(|s| s.orb == o.orbitals[i].radial && s.m2 == o.orbitals[i].m2)
                    .unwrap()
            };
            let (_, phase) = op.apply(o.reference).unwrap();
            let gap = p.map(energy).iter().sum::<f64>() - h.map(energy).iter().sum::<f64>();
            let key = (h.map(hole), p.map(part));
            assert!(key.0.windows(2).all(|w| w[0] < w[1]) && key.1.windows(2).all(|w| w[0] < w[1]));
            Some(Triple { key, row, phase, gap, op })
        })
        .collect()
}

struct GroundTriples {
    amplitudes: BTreeMap<Key, (f64, f64)>,
    links: BTreeMap<Key, Vec<(usize, usize, f64)>>,
    commutator: Mat<f64>,
}

// F_N is diagonal, so it cannot connect a double to a triple. The normal-
// ordered V_N acting on T2|0> therefore shares this matrix element with H_N.
// T2 V_N |0> has excitation rank four. Thus the rank-three projection retains
// precisely the linked term in [V_N,T2]|0>.
fn ground_triples(o: &Oracle, even: &Block, odd: &Block, ground: &[Triple]) -> GroundTriples {
    let reference = even.dets.binary_search(&o.reference).unwrap();
    let t2: Vec<_> = even
        .dets
        .iter()
        .enumerate()
        .map(
            |(i, d)| {
                if (o.reference & !d).count_ones() == 2 {
                    even.t12[(i, reference)]
                } else {
                    0.
                }
            },
        )
        .collect();
    let vt2 = mul_vec(&even.h, &t2);
    let mut t3 = Mat::<f64>::zeros(odd.dets.len(), odd.dets.len());
    let mut amplitudes = BTreeMap::new();
    let mut links = BTreeMap::new();
    for t in ground {
        let coefficient = -vt2[t.row] / t.gap;
        amplitudes.insert(t.key, (t.gap, t.phase * coefficient));
        let mut entries = t.op.links(&odd.dets, o.reference);
        for (i, j, phase) in &mut entries {
            t3[(*i, *j)] += *phase * coefficient;
            // Undo determinant normalization for the canonical tau3 feedback.
            *phase *= t.phase;
        }
        links.insert(t.key, entries);
    }
    let commutator = matmul(&odd.hbar, &t3) - matmul(&t3, &odd.hbar);
    GroundTriples { amplitudes, links, commutator }
}

struct RootCheck<'a> {
    z: u32,
    j: usize,
    odd: &'a Block,
    odd_triples: &'a [Triple],
    ground_triples: &'a GroundTriples,
    angular: &'a Mat<f64>,
    exact: &'a [ExactRoot],
}

impl RootCheck<'_> {
    fn check(&self, sector: &EeSector, root: &EeRoot, root_index: usize) -> usize {
        let right = mul_vec(self.angular, &root.right);
        let left = mul_vec(self.angular, &root.left);
        close(inner(&left, &right), 1.0, 1e-12, "determinant left/right overlap");
        let hr = mul_vec(&self.odd.hbar, &right);
        let lh = mul_vec(&self.odd.hbar.transpose().to_owned(), &left);
        let mut expected = BTreeMap::new();
        for (&key, &(gap, t3)) in &self.ground_triples.amplitudes {
            let feedback = self.ground_triples.links[&key]
                .iter()
                .map(|&(i, j, s)| s * (lh[i] * right[j] - left[i] * hr[j]))
                .sum::<f64>();
            expected.insert(key, (gap, 0.0, 0.0, t3, feedback));
        }
        let mut star = 0.0;
        for t in self.odd_triples {
            let (m, n) = (hr[t.row] * t.phase, lh[t.row] * t.phase);
            expected.insert(t.key, (t.gap, m, n, 0., 0.));
            star += n * m / (root.omega - t.gap);
        }
        let direct = inner(&left, &mul_vec(&self.ground_triples.commutator, &right));
        let (production, moments) = sector.triples_with_diagnostics(root).unwrap();
        let mut err = [0.0_f64; 4];
        for moment in moments {
            let (gap, m, n, t3, feedback) = expected
                .remove(&(moment.holes, moment.particles))
                .expect("unexpected or duplicate production triple");
            let compare = |actual: f64, expected: f64, tol: f64, name: &str| {
                assert!((actual - expected).abs() < tol,
                    "{name} at Z={} J={} root={root_index} holes={:?} particles={:?}: production {actual:.15e}, literal {expected:.15e}, error {:.3e}",
                    self.z, self.j, moment.holes, moment.particles, actual - expected);
            };
            compare(moment.d3, gap, 1e-11, "canonical triple gap");
            compare(moment.right, m, 1e-11, "right triples moment");
            compare(moment.left, n, 1e-12, "left triples moment");
            compare(moment.t3, t3, 1e-11, "second-order ground triple");
            compare(moment.feedback, feedback, 1e-11, "ground triples commutator coefficient");
            err[3] = err[3].max((feedback - moment.feedback).abs());
            err[0] = err[0].max((m - moment.right).abs());
            err[1] = err[1].max((n - moment.left).abs());
            err[2] = err[2].max((t3 - moment.t3).abs());
        }
        assert!(expected.is_empty(), "production skipped {} triples", expected.len());
        close(production.delta_star, star, 1e-11, "literal EOM-CCSD* correction");
        close(production.delta_t3, direct, 1e-11, "literal ground T3 commutator correction");
        if root_index == 0 {
            let public = sector.triples(root).unwrap();
            close(public.delta_star, star, 1e-11, "public EOM-CCSD* correction");
            close(public.delta_t3, direct, 1e-11, "public ground triples correction");
        }
        if self.z == 2 {
            assert_eq!((production.delta_star, production.delta_t3), (0.0, 0.0));
        }
        // Track the same state by the largest full right-vector overlap within
        // its independently resolved J and parity. Require an unambiguous match.
        let mut matches: Vec<_> = self
            .exact
            .iter()
            .enumerate()
            .map(|(k, r)| (inner(&right, &r.vector).abs(), k))
            .collect();
        matches.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (overlap, k) = matches[0];
        assert!(
            overlap > 0.70 && matches.get(1).is_none_or(|r| overlap - r.0 > 0.10),
            "ambiguous determinant EOM-CCSDT assignment, overlaps {matches:?}"
        );
        let exact = self.exact[k].omega;
        let e = root.omega;
        if self.z == 2 {
            close(e, exact, 1e-11, "two-electron CCSD and CCSDT excitation energies");
        }
        eprintln!("EE_TRIPLES_ORACLE Z={} J={} odd root={root_index} triples={} ground_triples={} overlap={overlap:.9} omega={e:.14} star={star:.9e} direct={direct:.9e} omega_ccsdt={exact:.14} ccsd_error={:.9e} star_error={:.9e} star_direct_error={:.9e} max_right={:.3e} max_left={:.3e} max_t3={:.3e} max_feedback={:.3e} star_diff={:.3e} direct_diff={:.3e}",
            self.z, self.j, self.odd_triples.len(), self.ground_triples.amplitudes.len(),
            e-exact,e+star-exact,e+star+direct-exact,err[0],err[1],err[2],err[3],
            (production.delta_star-star).abs(),(production.delta_t3-direct).abs());
        k
    }
}

pub(super) fn check(z: u32, cs: &CoulombSpace, cc: &CcsdCore, o: &Oracle) {
    let even = Block::new(cs, o, 0);
    let odd = Block::new(cs, o, 1);
    let ground = solve_ccsdt(o, &even, &odd);
    eprintln!("EE_TRIPLES_GROUND Z={z} electrons={} virtuals={} even_dim={} odd_dim={} E_CCSD={:.14} E_CCSDT={:.14} residual={:.3e}",
        o.core.len(),o.virtuals.len(),even.dets.len(),odd.dets.len(),cc.e_corr_core_au,ground.energy,ground.residual);
    let s = EeSector::new(cs, cc, 1, 1).unwrap();
    let ground_triples = ground_triples(o, &even, &odd, &triples(cs, o, &s, &even));
    let odd_triples = triples(cs, o, &s, &odd);
    assert_eq!(odd_triples.is_empty(), z == 2);
    if z > 2 {
        assert!(ground_triples.amplitudes.values().any(|v| v.1.abs() > 1e-12));
    }
    for j in [0, 1, 2] {
        let sector = s.with_symmetry(j, 1).unwrap();
        let nroots = sector.dimension().min(if j == 1 { 2 } else { 1 });
        if nroots == 0 {
            continue;
        }
        let exact = sdt_spectrum(cs, o, &odd, &ground, j);
        let angular = angular_matrix(o, &sector, &odd.dets);
        let check = RootCheck {
            z,
            j,
            odd: &odd,
            odd_triples: &odd_triples,
            ground_triples: &ground_triples,
            angular: &angular,
            exact: &exact,
        };
        let mut matched = BTreeSet::new();
        for (k, root) in sector.solve(nroots, 1e-12).unwrap().iter().enumerate() {
            assert!(matched.insert(check.check(&sector, root, k)), "duplicate SDT root assignment");
        }
    }
}
