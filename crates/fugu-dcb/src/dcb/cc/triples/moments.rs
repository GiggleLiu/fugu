//! Rank-lowering blocks of H̄ and the connected ground-state V T₂ numerator.
//! A scalar two-electron vertex either fills two holes, or replaces one line
//! of a double by an antisymmetric pair and a hole. Fractional parentage
//! accounts for every choice of the removed line in an equivalent subshell.

use super::basis::{Peel, Triple};
use crate::angular::wigner6j;
use crate::dcb::cc::basis::{Basis, Double, Single};
use crate::dcb::cc::dea::FastMap;
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::tensor::{hat, lift, pair_norm, phase};

#[derive(Clone, Copy)]
struct Exposed {
    orbital: usize,
    pair_rank: usize,
    value: f64,
    index: usize,
}

// Key: two untouched lines and their coupled rank, then the spectator
// remaining after one line has been removed from the opposite pair.
type OpenPairs = FastMap<[usize; 4], Vec<Exposed>>;

#[derive(Default)]
struct Channels {
    particle: OpenPairs,
    hole: OpenPairs,
    doubles: FastMap<Double, usize>,
    singles: FastMap<Single, usize>,
}

impl Channels {
    fn insert(&mut self, h: &RadialHBar<'_>, d: Double, index: usize) {
        self.doubles.insert(d, index);
        let expose = |rows: &mut OpenPairs, [u, v, j]: [usize; 3], [a, b, k]: [usize; 3]| {
            rows.entry([u, v, j, b]).or_default().push(Exposed {
                orbital: a,
                pair_rank: k,
                value: 1. / pair_norm(a, b),
                index,
            });
            if a != b {
                let exchange = -phase(h.cs.orbs[a].j + h.cs.orbs[b].j - k as f64);
                rows.entry([u, v, j, a]).or_default().push(Exposed {
                    orbital: b,
                    pair_rank: k,
                    value: exchange,
                    index,
                });
            }
        };
        expose(&mut self.particle, [d.i, d.j, d.jh], [d.a, d.b, d.jp]);
        expose(&mut self.hole, [d.a, d.b, d.jp], [d.i, d.j, d.jh]);
    }
}

#[derive(Clone, Copy)]
struct Parents<'a> {
    p: &'a Peel,
    h: &'a Peel,
    particle_j: f64,
    hole_j: f64,
}

impl<'a> Parents<'a> {
    fn reverse(self) -> Self {
        Self { p: self.h, h: self.p, particle_j: self.hole_j, hole_j: self.particle_j }
    }

    fn double(self) -> Double {
        Double { a: self.p.p, b: self.p.q, jp: self.p.j, i: self.h.p, j: self.h.q, jh: self.h.j }
    }
}

pub(in crate::dcb::cc) struct Deexcitation<'h, 'a> {
    hbar: &'h RadialHBar<'a>,
    channels: Channels,
    k: f64,
}

// The strictly bare pair vertex (the orbital T₁ transformation is absent).
pub(in crate::dcb::cc) fn bare(h: &RadialHBar<'_>, j: usize, [p, q, r, s]: [usize; 4]) -> f64 {
    let o = &h.cs.orbs;
    let allowed = |a: usize, b: usize| {
        let (ja, jb) = (o[a].j, o[b].j);
        (ja - jb).abs() <= j as f64 && j as f64 <= ja + jb && (a != b || j.is_multiple_of(2))
    };
    if !allowed(p, q) || !allowed(r, s) || !(o[p].l + o[q].l + o[r].l + o[s].l).is_multiple_of(2) {
        return 0.;
    }

    let direct = |u, v| {
        h.ladders
            .coefficients([p, q, u, v], j)
            .iter()
            .enumerate()
            .filter(|(_, w)| **w != 0.)
            .map(|(k, w)| w * h.cs.x_k(k, p, q, u, v))
            .sum::<f64>()
    };
    let exchange = -phase(h.cs.orbs[r].j + h.cs.orbs[s].j - j as f64);
    pair_norm(p, q) * pair_norm(r, s) * (direct(r, s) + exchange * direct(s, r))
}

impl Deexcitation<'_, '_> {
    fn substitutions(
        &self,
        parents: Parents<'_>,
        holes: bool,
        bare_v: bool,
        mut w6_cache: Option<&mut FastMap<u64, f64>>,
        emit: &mut impl FnMut(usize, f64),
    ) {
        let v = self.hbar;
        let rows = if holes { &self.channels.hole } else { &self.channels.particle };
        let Parents { p, h, particle_j: s, hole_j: t } =
            if holes { parents.reverse() } else { parents };
        let Some(row) = rows.get(&[h.p, h.q, h.j, p.spectator]) else { return };
        let (i, c) = (h.spectator, p.spectator);
        let (ji, jc) = (v.cs.orbs[i].j, v.cs.orbs[c].j);
        let (jp, bh) = (p.j as f64, h.j as f64);
        let ji2 = (2.0 * ji).round() as u8;
        let jc2 = (2.0 * jc).round() as u8;
        let s2 = (2.0 * s).round() as u8;
        for &Exposed { orbital: e, pair_rank, value, index } in row {
            let a = pair_rank as f64;
            let je = v.cs.orbs[e].j;
            if (a - ji).abs() > s || a + ji < s || (ji - je).abs() > jp || ji + je < jp {
                continue;
            }
            let g = match (holes, bare_v) {
                (false, false) if p.j > v.cs.k_max => v.ladders.g(p.j, i, e, p.p, p.q),
                (true, false) if p.j > v.cs.k_max => -v.ladders.g(p.j, p.p, p.q, i, e),
                (false, false) => v.mixed.g_ov_vv(p.j, i, e, p.p, p.q),
                (true, false) => -v.mixed.g_hh_vo(p.j, p.p, p.q, i, e),
                (false, true) => bare(v, p.j, [p.p, p.q, i, e]),
                (true, true) => -bare(v, p.j, [i, e, p.p, p.q]),
            };
            if g != 0. {
                let w6 = match w6_cache.as_deref_mut() {
                    Some(cache) => {
                        let key = u64::from_le_bytes([
                            ji2,
                            (2.0 * je).round() as u8,
                            p.j as u8,
                            jc2,
                            s2,
                            pair_rank as u8,
                            0,
                            0,
                        ]);
                        *cache.entry(key).or_insert_with(|| wigner6j(ji, je, jp, jc, s, a))
                    }
                    None => wigner6j(ji, je, jp, jc, s, a),
                };
                // Embed the double as an operator on (pair, spectator i),
                // then recouple ((ec)A i)S to ((ie)P c)S at the interaction.
                let recouple = phase(2. * ji + je + jc + a) * hat(jp) * hat(a) * w6;
                // Transposing a rank-K unit tensor in the hole block
                // contributes the reduced-matrix-element phase on each side.
                let exchange = if holes { phase(s - t + a - bh) } else { 1. };
                emit(index, value * g * exchange * recouple * lift(a, bh, ji, s, t, self.k));
            }
        }
    }

    fn scalar_vertices(&self, x: Parents<'_>, emit: &mut impl FnMut(usize, f64)) {
        let v = self.hbar;
        let Parents { p, h, particle_j: s, hole_j: t } = x;
        let (i, a) = (h.spectator, p.spectator);
        let (jp, jh) = (p.j as f64, h.j as f64);
        let (ja, ji) = (v.cs.orbs[a].j, v.cs.orbs[i].j);
        if let Some(&index) = self.channels.singles.get(&Single { i, a }) {
            if p.j == h.j {
                // The single is active. Reverse the coupling order of the
                // spectator pair on each side before applying its scalar V.
                emit(
                    index,
                    v.ladders.oovv(p.j, h.p, h.q, p.p, p.q)
                        * phase(jp + ja - s + jh + ji - t)
                        * lift(ja, ji, jp, s, t, self.k),
                );
            }
        }
        if let Some(&index) = self.channels.doubles.get(&x.double()) {
            if v.cs.orbs[i].kappa == v.cs.orbs[a].kappa {
                emit(index, v.f(i, a) * lift(jp, jh, ji, s, t, self.k));
            }
        }
    }

    fn visit(
        &self,
        p: &Triple,
        h: &Triple,
        bare_v: bool,
        mut w6_cache: Option<&mut FastMap<u64, f64>>,
        mut emit: impl FnMut(usize, f64),
    ) {
        let (s, t) = (0.5 * f64::from(p.j2), 0.5 * f64::from(h.j2));
        if self.k < (s - t).abs() || self.k > s + t {
            return;
        }
        for pp in &p.peel {
            for hh in &h.peel {
                let parents = Parents { p: pp, h: hh, particle_j: s, hole_j: t };
                let weight = pp.weight * hh.weight;
                let mut add = |d, v| emit(d, weight * v);
                self.substitutions(parents, false, bare_v, w6_cache.as_deref_mut(), &mut add);
                self.substitutions(parents, true, bare_v, w6_cache.as_deref_mut(), &mut add);
                if !bare_v {
                    self.scalar_vertices(parents, &mut add);
                }
            }
        }
    }

    /// Accumulate H̄_SD,3 times one normalized triples coefficient into the
    /// SD residual. Uses the same radial matrix elements as the left moment.
    pub(in crate::dcb::cc) fn scatter(
        &self,
        p: &Triple,
        h: &Triple,
        coefficient: f64,
        rhs: &mut [f64],
    ) {
        if coefficient != 0. {
            self.visit(p, h, false, None, |d, w| rhs[d] += coefficient * w);
        }
    }

    /// Cached variant of [`Self::scatter`] reusing a caller-owned `wigner6j` cache.
    pub(in crate::dcb::cc) fn scatter_cached(
        &self,
        p: &Triple,
        h: &Triple,
        coefficient: f64,
        rhs: &mut [f64],
        w6_cache: &mut FastMap<u64, f64>,
    ) {
        if coefficient != 0. {
            self.visit(p, h, false, Some(w6_cache), |d, w| rhs[d] += coefficient * w);
        }
    }
}

impl<'h, 'a> Deexcitation<'h, 'a> {
    pub(in crate::dcb::cc) fn new(h: &'h RadialHBar<'a>, b: &Basis) -> Self {
        Self::new_filtered(h, b, true, |_| true)
    }

    /// Build a deexcitation map retaining only `singles` (when `include_singles`) and
    /// `doubles` matching `keep_double` (used for exact downstream projection filtering).
    pub(in crate::dcb::cc) fn new_filtered(
        h: &'h RadialHBar<'a>,
        b: &Basis,
        include_singles: bool,
        keep_double: impl Fn(&Double) -> bool,
    ) -> Self {
        let mut channels = Channels::default();
        if include_singles {
            channels.singles.extend(b.singles.iter().copied().zip(0..));
        }
        for (index, &d) in b.doubles.iter().enumerate() {
            if keep_double(&d) {
                channels.insert(h, d, b.singles.len() + index);
            }
        }
        Self { hbar: h, channels, k: b.k as f64 }
    }
}

/// ⟨L₁+L₂|H̄|3⟩. T₂ increases the excitation rank by two, so its
/// commutators cannot enter either rank-lowering block.
pub(in crate::dcb::cc) struct LeftMoments<'h, 'a> {
    projector: Deexcitation<'h, 'a>,
    amplitudes: Vec<f64>,
}

impl<'h, 'a> LeftMoments<'h, 'a> {
    pub(in crate::dcb::cc) fn new(h: &'h RadialHBar<'a>, b: &Basis, x: &[f64]) -> Self {
        assert_eq!(x.len(), b.singles.len() + b.doubles.len());
        Self { projector: Deexcitation::new(h, b), amplitudes: x.to_vec() }
    }

    pub(in crate::dcb::cc) fn value(&self, p: &Triple, h: &Triple) -> f64 {
        let mut value = 0.;
        self.projector.visit(p, h, false, None, |d, w| value += self.amplitudes[d] * w);
        value
    }
}

/// ⟨3|(V T₂)connected|0⟩ in the same triple basis as the EE moments.
pub(in crate::dcb::cc) struct GroundMoments<'h, 'a>(LeftMoments<'h, 'a>);

impl<'h, 'a> GroundMoments<'h, 'a> {
    pub(in crate::dcb::cc) fn new(h: &'h RadialHBar<'a>) -> Self {
        let b = Basis::new(h.cs, 0, 0);
        let mut amplitudes = vec![0.; b.singles.len()];
        amplitudes.extend(
            b.doubles.iter().map(|d| hat(d.jp as f64) * h.ladders.t2(d.jp, d.a, d.b, d.i, d.j)),
        );
        Self(LeftMoments { projector: Deexcitation::new(h, &b), amplitudes })
    }

    pub(in crate::dcb::cc) fn value(&self, p: &Triple, h: &Triple) -> f64 {
        let mut value = 0.;
        self.0.projector.visit(p, h, true, None, |d, w| value += self.0.amplitudes[d] * w);
        value
    }
}
