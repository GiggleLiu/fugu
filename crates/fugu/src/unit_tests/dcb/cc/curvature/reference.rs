//! Independent radial contraction used by the unit tests.
use super::super::basis::{Double, Single};
use super::*;
type Quartet = [usize; 4];
const PERMUTATIONS: [([usize; 3], f64); 6] = [
    ([0, 1, 2], 1.),
    ([1, 0, 2], -1.),
    ([0, 2, 1], -1.),
    ([2, 0, 1], 1.),
    ([1, 2, 0], 1.),
    ([2, 1, 0], -1.),
];

#[derive(Clone, Copy)]
struct Product {
    p: [usize; 3],
    h: [usize; 3],
    jp: [i32; 2],
    jh: [i32; 2],
    value: f64,
}

#[derive(Clone, Copy)]
struct ScalarPair {
    rank: i32,
    lambda: f64,
    g: f64,
}

type OpenPair = HashMap<[usize; 3], Vec<(usize, i32, f64)>>;

struct Vertices<'a, 's> {
    sector: &'s Sector<'a>,
    j2: Vec<i32>,
    l1: HashMap<(usize, usize), (f64, f64)>,
    scalar: HashMap<Quartet, Vec<ScalarPair>>,
    particles: OpenPair,
    holes: OpenPair,
}

impl<'a, 's> Vertices<'a, 's> {
    fn new(sector: &'s Sector<'a>, lambda: &[f64]) -> Self {
        let cs = sector.space();
        let j2: Vec<_> = cs.orbs.iter().map(|o| (2.0 * o.j) as i32).collect();
        let b = &sector.basis;
        let mut l1 = HashMap::new();
        for (s, &l) in b.singles.iter().zip(lambda) {
            l1.insert((s.i, s.a), (l, hat(j2[s.i]) * sector.hbar.f(s.i, s.a)));
        }
        let mut scalar = HashMap::<Quartet, Vec<ScalarPair>>::new();
        let mut particles = OpenPair::new();
        let mut holes = OpenPair::new();
        for (d, &l) in b.doubles.iter().zip(&lambda[b.singles.len()..]) {
            let norm = pair_norm(d.i, d.j) * pair_norm(d.a, d.b);
            let rank = 2 * d.jh as i32;
            let g = hat(rank) * sector.hbar.ladders.oovv(d.jh, d.i, d.j, d.a, d.b);
            scalar.entry([d.a, d.b, d.i, d.j]).or_default().push(ScalarPair {
                rank,
                lambda: l * norm,
                g: g * norm,
            });
            // Expose d in Λ[jk,dc]. Bose coupling of the untouched pair
            // stays normalized, including its equivalent-orbital factor.
            let expose = |table: &mut OpenPair, fixed: [usize; 2], u: usize, v: usize| {
                let l = l * pair_norm(fixed[0], fixed[1]);
                table.entry([fixed[0], fixed[1], v]).or_default().push((
                    u,
                    rank,
                    l / pair_norm(u, v),
                ));
                if u != v {
                    let sign = -phase(cs.orbs[u].j + cs.orbs[v].j - d.jh as f64);
                    table.entry([fixed[0], fixed[1], u]).or_default().push((v, rank, l * sign));
                }
            };
            expose(&mut particles, [d.i, d.j], d.a, d.b);
            expose(&mut holes, [d.a, d.b], d.i, d.j);
        }
        Self { sector, j2, l1, scalar, particles, holes }
    }

    fn admissible(&self, ids: [usize; 3]) -> bool {
        (0..ids.len())
            .all(|i| ids[..i].iter().filter(|&&q| q == ids[i]).count() <= self.j2[ids[i]] as usize)
    }

    // Project Λ2 times a mixed two-body vertex onto ((ab)P c)S, ((jk)J i)S.
    // Coupling ((i d)P c)S to (i (d c)J)S sums the substituted radial d line.
    fn substitutions(
        &self,
        r: &mut Racah,
        p: [usize; 3],
        h: [usize; 3],
        s: i32,
        swapped: bool,
        mut emit: impl FnMut(&mut Racah, [i32; 2], [i32; 2], f64),
    ) {
        let [a, b, c] = p;
        let [j, k, i] = h;
        let table = if swapped { &self.holes } else { &self.particles };
        let Some(row) = table.get(&[j, k, c]) else { return };
        let j2 = |p| self.j2[p];
        let (ja, jb, jc, ji) = (j2(a), j2(b), j2(c), j2(i));
        let low = (ja - jb).abs().max((s - jc).abs());
        let high = (ja + jb).min(s + jc);
        for &(d, jh, l) in row {
            if (jh - ji).abs() > s || jh + ji < s {
                continue;
            }
            for jp in (low..=high).step_by(2) {
                if a == b && jp % 4 != 0 {
                    continue;
                }
                let rank = (jp / 2) as usize;
                let g = if swapped {
                    -self.sector.hbar.mixed.g_hh_vo(rank, a, b, i, d)
                } else {
                    self.sector.hbar.mixed.g_ov_vv(rank, i, d, a, b)
                };
                if g == 0.0 {
                    continue;
                }
                let six = r.six([ji, j2(d), jp, jc, s, jh]);
                let value = sign_twice(2 * ji + j2(d) + jc + jh)
                    * hat(jp)
                    * hat(s)
                    * six
                    * pair_norm(a, b)
                    * l
                    * g;
                let (pr, hr) = ([jp, jc], [jh, ji]);
                if swapped {
                    emit(r, hr, pr, value);
                } else {
                    emit(r, pr, hr, value);
                }
            }
        }
    }

    fn contract(&self, r: &mut Racah, t: Product) -> f64 {
        if t.value == 0.0 || !self.admissible(t.p) || !self.admissible(t.h) {
            return 0.;
        }
        let (pj, hj) = (t.p.map(|p| self.j2[p]), t.h.map(|h| self.j2[h]));
        let lo = (t.jp[0] - t.jp[1]).abs().max((t.jh[0] - t.jh[1]).abs());
        let hi = (t.jp[0] + t.jp[1]).min(t.jh[0] + t.jh[1]);
        let mut total = 0.;
        for s in (lo..=hi).step_by(2) {
            let x = t.value * r.product(t.jp, t.jh, 2, s);
            if x == 0.0 {
                continue;
            }
            for (pp, psign) in PERMUTATIONS {
                let p = pp.map(|k| t.p[k]);
                if p[0] > p[1] {
                    continue;
                }
                for (hp, hsign) in PERMUTATIONS {
                    let h = hp.map(|k| t.h[k]);
                    if h[0] > h[1] {
                        continue;
                    }
                    let mut add = |r: &mut Racah, pr: [i32; 2], hr: [i32; 2], v: f64| {
                        if v != 0.0 {
                            total += x
                                * psign
                                * hsign
                                * v
                                * r.overlap(pj, t.jp[0], pr[0], s, pp)
                                * r.overlap(hj, t.jh[0], hr[0], s, hp);
                        }
                    };
                    let lhs = self.scalar.get(&[p[0], p[1], h[0], h[1]]);
                    if let (Some(a), Some(&(ls, fs))) = (lhs, self.l1.get(&(h[2], p[2]))) {
                        for d in a {
                            let ranks = [d.rank, self.j2[p[2]]];
                            let w = r.product(ranks, ranks, 0, s);
                            add(r, ranks, ranks, w * (d.lambda * fs + d.g * ls));
                        }
                    }
                    self.substitutions(r, p, h, s, false, &mut add);
                    self.substitutions(r, h, p, s, true, &mut add);
                }
            }
        }
        total
    }
}

struct WeightedDouble {
    d: Double,
    x: f64,
    y: f64,
}

pub(super) fn triples(
    even: &Sector<'_>,
    odd: &Sector<'_>,
    lambda: &[f64],
    x: &[f64],
    y: &[f64],
) -> f64 {
    let v = Vertices::new(even, lambda);
    let b = &odd.basis;
    let doubles: Vec<_> = b
        .doubles
        .iter()
        .zip(x[b.singles.len()..].iter().zip(&y[b.singles.len()..]))
        .filter_map(|(&d, (&a, &b))| {
            let norm = pair_norm(d.i, d.j) * pair_norm(d.a, d.b);
            (a != 0.0 || b != 0.0).then_some(WeightedDouble { d, x: a * norm, y: b * norm })
        })
        .collect();

    let run_chunk = |chunk: &[WeightedDouble]| -> f64 {
        let mut local = Racah::default();
        let mut sum = 0.0;
        for first in chunk {
            let d1 = first.d;
            for (&Single { i, a }, (&sx, &sy)) in b.singles.iter().zip(x.iter().zip(y)) {
                let value = first.x * sy + first.y * sx;
                if value == 0.0 {
                    continue;
                }
                let term = Product {
                    p: [d1.a, d1.b, a],
                    h: [d1.i, d1.j, i],
                    jp: [2 * d1.jp as i32, v.j2[a]],
                    jh: [2 * d1.jh as i32, v.j2[i]],
                    value,
                };
                sum += v.contract(&mut local, term);
            }
        }
        sum
    };
    let chunk_sums: Vec<f64> = doubles.chunks(128).map(run_chunk).collect();
    chunk_sums.into_iter().sum()
}
