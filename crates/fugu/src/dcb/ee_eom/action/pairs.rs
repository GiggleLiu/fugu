//! Scalar two-body vertices in normalized antisymmetric radial pairs of given K and parity.
//! Each magnetic pair projects onto a short list of these channels through CG coefficients.

use super::integrals::{phase, SpinIntegrals};
use crate::angular::clebsch_gordan;
use crate::dcb::ip_ccsd::Recoupling;
use crate::linalg::{matmul, matmul_add};
use crate::par::*;
use colmat::Mat;

pub(super) const HH: usize = 0;
pub(super) const OV: usize = 1;
pub(super) const VV: usize = 2;

#[derive(Clone, Copy)]
struct Pair(usize, usize);

#[derive(Clone, Copy)]
pub(super) struct Component {
    pub(super) channel: usize,
    pub(super) row: usize,
    pub(super) weight: f64,
}

pub(super) struct Channel {
    pub(super) t: Mat<f64>,
    pub(super) oovv: Mat<f64>,
    pub(super) hh: Mat<f64>,
    pub(super) vv: Mat<f64>,
    pub(super) ov_hh: Mat<f64>,
    pub(super) hh_ov: Mat<f64>,
    pub(super) ov_vv: Mat<f64>,
    pub(super) vv_ov: Mat<f64>,
}

pub(super) struct Vertices {
    pub(super) channels: Vec<Channel>,
    // Both pair orders refer to the canonical p<q entry.
    pub(super) components: Vec<Vec<Component>>,
    n: usize,
}

fn norm(p: usize, q: usize) -> f64 {
    if p == q {
        std::f64::consts::FRAC_1_SQRT_2
    } else {
        1.
    }
}

struct Ring {
    out: Vec<usize>,
    ph: Vec<usize>,
    values: Mat<f64>,
}

/// Contract the internal time-reversed (n,f) lines once in particle-hole rank k.
fn rings(v: &SpinIntegrals<'_>) -> Vec<Ring> {
    let cs = v.cs;
    let nr = cs.orbs.len();
    let is_ph = |p: usize, q: usize, k: usize, par: usize| {
        let (p, q) = (&cs.orbs[p], &cs.orbs[q]);
        (p.l + q.l) % 2 == par && (p.j - q.j).abs() <= k as f64 && k as f64 <= p.j + q.j
    };
    (0..2 * (cs.k_max + 1))
        .into_par_iter()
        .map(|channel| {
            let (k, par) = (channel / 2, channel % 2);
            let mut outputs = Vec::new();
            let mut particle_holes = Vec::new();
            let mut out = vec![usize::MAX; nr * nr];
            let mut ph = out.clone();
            for p in 0..nr {
                for q in 0..nr {
                    if !is_ph(p, q, k, par) {
                        continue;
                    }
                    if cs.orbs[p].is_core == cs.orbs[q].is_core {
                        out[p * nr + q] = outputs.len();
                        outputs.push(Pair(p, q));
                    } else if !cs.orbs[p].is_core {
                        ph[p * nr + q] = particle_holes.len();
                        particle_holes.push(Pair(p, q));
                    }
                }
            }
            let coul = Mat::from_fn(outputs.len(), particle_holes.len(), |a, b| {
                let Pair(p, r) = outputs[a];
                let Pair(f, n) = particle_holes[b];
                phase(cs.orbs[n].j - cs.orbs[f].j + k as f64) / (2 * k + 1) as f64
                    * v.core.hbar.t1_coul.x_tilde_k(cs, k, p, n, r, f)
            });
            let t = Mat::from_fn(particle_holes.len(), particle_holes.len(), |a, b| {
                let Pair(f, n) = particle_holes[a];
                let Pair(q, s) = particle_holes[b];
                v.core.core.t2_tilde.get(k, v.pos[s], v.pos[n], v.pos[q], v.pos[f])
            });
            Ring { out, ph, values: matmul(&coul, &t) }
        })
        .collect()
}

struct Builder<'a, 'b> {
    v: &'a SpinIntegrals<'b>,
    racah: Recoupling,
    rings: Vec<Ring>,
}

impl Builder<'_, '_> {
    fn pair_value(&self, rank: usize, left: Pair, right: Pair, t2: bool) -> f64 {
        let Pair(p, q) = left;
        let Pair(r, s) = right;
        let v = self.v;
        let cs = v.cs;
        let direct = |r: usize, s: usize| {
            self.racah
                .coefficients(cs, [p, q, r, s], rank)
                .iter()
                .enumerate()
                .filter(|(_, w)| **w != 0.)
                .map(|(k, w)| {
                    w * if t2 {
                        v.core.core.t2_tilde.get(k, v.pos[r], v.pos[s], v.pos[p], v.pos[q])
                    } else {
                        v.core.hbar.t1_coul.x_k(k, p, q, r, s)
                    }
                })
                .sum::<f64>()
        };
        let mut g = direct(r, s);
        if !t2 {
            g -= phase(cs.orbs[r].j + cs.orbs[s].j - rank as f64) * direct(s, r);
        }
        g
    }

    fn ring(&self, rank: usize, p: usize, q: usize, r: usize, s: usize) -> f64 {
        // Outside legs of the Coulomb vertex are (p,r), and those of T2 are (q,s).
        let cs = self.v.cs;
        let n = cs.orbs.len();
        let par = (cs.orbs[p].l + cs.orbs[r].l) % 2;
        self.racah
            .coefficients(cs, [p, q, r, s], rank)
            .iter()
            .enumerate()
            .filter(|(_, w)| **w != 0.)
            .map(|(k, w)| {
                let b = &self.rings[2 * k + par];
                let (x, y) = (b.out[p * n + r], b.ph[q * n + s]);
                if x == usize::MAX || y == usize::MAX {
                    0.
                } else {
                    w * b.values[(x, y)]
                }
            })
            .sum()
    }

    fn build(&self, rank: usize, pairs: &[Vec<Pair>; 3]) -> Channel {
        let cs = self.v.cs;
        let core = self.v.core;
        let pos = &self.v.pos;
        let nv = cs.virt_indices.len();
        let block = |l: usize, r: usize, amp: bool| {
            Mat::from_fn(pairs[l].len(), pairs[r].len(), |a, b| {
                let left = pairs[l][a];
                let right = pairs[r][b];
                self.pair_value(rank, left, right, amp)
                    * norm(left.0, left.1)
                    * norm(right.0, right.1)
            })
        };
        let t = block(VV, HH, true);
        let oovv = block(HH, VV, false);
        let hh_ov = block(HH, OV, false);
        let ov_vv = block(OV, VV, false);
        let mut hh = block(HH, HH, false);
        let mut vv = block(VV, VV, false);
        matmul_add(&mut hh, 1., &oovv, &t);
        matmul_add(&mut vv, 1., &t, &oovv);

        // Lift F onto both lines of the antisymmetrized pair. This sums the
        // four F R2 substitutions in the same ladder GEMMs as W R2.
        for (class, sign, matrix) in [(HH, -1., &mut hh), (VV, 1., &mut vv)] {
            for (row, &Pair(p, q)) in pairs[class].iter().enumerate() {
                for (col, &Pair(r, s)) in pairs[class].iter().enumerate() {
                    let one = |r, s| {
                        (if q == s { self.v.radial_f(p, r) } else { 0. })
                            + (if p == r { self.v.radial_f(q, s) } else { 0. })
                    };
                    let exchange = phase(cs.orbs[r].j + cs.orbs[s].j - rank as f64);
                    matrix[(row, col)] +=
                        sign * norm(p, q) * norm(r, s) * (one(r, s) - exchange * one(s, r));
                }
            }
        }

        let mut ov_hh = block(OV, HH, false);
        matmul_add(&mut ov_hh, 1., &ov_vv, &t);
        for (row, &Pair(m, b)) in pairs[OV].iter().enumerate() {
            for (col, &Pair(i, j)) in pairs[HH].iter().enumerate() {
                let exchange = phase(cs.orbs[i].j + cs.orbs[j].j - rank as f64);
                let mut add = self.ring(rank, m, b, i, j) - exchange * self.ring(rank, m, b, j, i);
                for &e in cs.virt_by_kap.get(&cs.orbs[m].kappa).into_iter().flatten() {
                    add += core.hbar.f_ar[pos[m] * nv + pos[e]]
                        * self.pair_value(rank, Pair(e, b), Pair(i, j), true);
                }
                ov_hh[(row, col)] += norm(i, j) * add;
            }
        }
        let mut vv_ov = block(VV, OV, false);
        matmul_add(&mut vv_ov, 1., &t, &hh_ov);
        for (row, &Pair(a, b)) in pairs[VV].iter().enumerate() {
            for (col, &Pair(j, e)) in pairs[OV].iter().enumerate() {
                // Both ring lines have been reversed to place the Coulomb vertex first.
                let exchange = phase(cs.orbs[a].j + cs.orbs[b].j - rank as f64);
                let ket_exchange = phase(cs.orbs[j].j + cs.orbs[e].j - rank as f64);
                let mut add = ket_exchange
                    * (exchange * self.ring(rank, b, a, e, j) - self.ring(rank, a, b, e, j));
                for &m in cs.core_by_kap.get(&cs.orbs[e].kappa).into_iter().flatten() {
                    add -= core.hbar.f_ar[pos[m] * nv + pos[e]]
                        * self.pair_value(rank, Pair(a, b), Pair(j, m), true);
                }
                vv_ov[(row, col)] += norm(a, b) * add;
            }
        }
        Channel { t, oovv, hh, vv, ov_hh, hh_ov, ov_vv, vv_ov }
    }
}

impl Vertices {
    pub(super) fn new(v: &SpinIntegrals<'_>) -> Self {
        let cs = v.cs;
        let nr = cs.orbs.len();
        let n = v.spins.len();
        let blocks = 2 * (cs.k_max + 1);
        let mut channels: Vec<[Vec<Pair>; 3]> = (0..blocks).map(|_| Default::default()).collect();
        let mut index = vec![usize::MAX; blocks * nr * nr];
        let ids: Vec<_> = cs.core_indices.iter().chain(&cs.virt_indices).copied().collect();
        for (ip, &p) in ids.iter().enumerate() {
            for &q in &ids[ip..] {
                let (op, oq) = (&cs.orbs[p], &cs.orbs[q]);
                let par = (op.l + oq.l) % 2;
                let class = (!op.is_core as usize) + (!oq.is_core as usize);
                for k in (op.j - oq.j).abs() as usize..=(op.j + oq.j) as usize {
                    if p == q && k % 2 == 1 {
                        continue;
                    }
                    let c = 2 * k + par;
                    index[(c * nr + p) * nr + q] = channels[c][class].len();
                    channels[c][class].push(Pair(p, q));
                }
            }
        }
        let mut components = vec![Vec::new(); n * (n - 1) / 2];
        for q in 0..n {
            for p in 0..q {
                let (s, t) = (v.spins[p], v.spins[q]);
                let (op, oq) = (&cs.orbs[s.orb], &cs.orbs[t.orb]);
                let m = (s.m2 + t.m2) / 2;
                let par = (op.l + oq.l) % 2;
                for k in (m.unsigned_abs() as usize).max((op.j - oq.j).abs() as usize)
                    ..=(op.j + oq.j) as usize
                {
                    let channel = 2 * k + par;
                    let row = index[(channel * nr + s.orb) * nr + t.orb];
                    if row == usize::MAX {
                        continue;
                    }
                    let weight = clebsch_gordan(
                        op.j,
                        0.5 * s.m2 as f64,
                        oq.j,
                        0.5 * t.m2 as f64,
                        k as f64,
                        m as f64,
                    ) / norm(s.orb, t.orb);
                    if weight != 0. {
                        components[q * (q - 1) / 2 + p].push(Component { channel, row, weight });
                    }
                }
            }
        }
        let builder = Builder { v, racah: Recoupling::new(cs), rings: rings(v) };
        let channels =
            channels.par_iter().enumerate().map(|(c, p)| builder.build(c / 2, p)).collect();
        Self { channels, components, n }
    }

    pub(super) fn projection(&self, p: usize, q: usize) -> &[Component] {
        debug_assert!(p < q && q < self.n);
        &self.components[q * (q - 1) / 2 + p]
    }
}
