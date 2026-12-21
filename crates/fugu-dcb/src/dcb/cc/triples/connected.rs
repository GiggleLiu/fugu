//! Connected right moments and core-response overlaps for both sectors.
use super::magnetic::{accumulate, coupled, coupling, Magnetic, Multiplet};
use super::wick::{self, Amplitudes, Cuts, Lines, Terms, Vertex};
use super::{parity_energy, CoreTriplesState};
use crate::dcb::cc::hbar::RadialHBar;
use anyhow::{ensure, Result};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::collections::HashMap;

pub(super) struct Sd {
    pub single: Amplitudes,
    pub double: Amplitudes,
}

impl Sd {
    pub fn new() -> Self {
        Self { single: Amplitudes::new(), double: Amplitudes::new() }
    }
}

pub(super) struct Contractions {
    pub magnetic: Magnetic,
    pub particles: Vec<Multiplet>,
    pub holes: Vec<Multiplet>,
    t2: Terms,
    t3: Terms,
    dt: Sd,
    core_energy_relax: f64,
    g: Terms,
    #[cfg(test)]
    f: Vec<Vertex>,
    down: Vec<Vertex>,
    up: Vec<Vertex>,
}

fn vertices(m: &Magnetic, h: &RadialHBar<'_>, destroy: usize) -> Vec<Vertex> {
    let mut values = HashMap::new();
    m.vertex_blocks(h, destroy, |block| {
        for v in block {
            wick::add_vertex(&mut values, v);
        }
    });
    wick::combined(values).collect()
}

impl Contractions {
    pub fn new(h: &RadialHBar<'_>, core: &CoreTriplesState) -> Self {
        let magnetic = Magnetic::new(h);
        let particles: Vec<_> = core.particles.iter().map(|p| magnetic.triple(p)).collect();
        let holes: Vec<_> = core.holes.iter().map(|q| magnetic.triple(q)).collect();
        let mut t2 = Amplitudes::new();
        let mut t3 = Amplitudes::new();
        let mut dt = Sd::new();
        for (&s, &v) in core.scalar.singles.iter().zip(&core.dt) {
            accumulate(&magnetic.orbital(s.a), &magnetic.orbital(s.i), 0, 0, v, &mut dt.single);
        }
        for (index, d) in core.scalar.doubles.iter().enumerate() {
            let p = magnetic.pair(d.a, d.b, d.jp);
            let q = magnetic.pair(d.i, d.j, d.jh);
            accumulate(&p, &q, 0, 0, core.t2[index], &mut t2);
            if let Some(&v) = core.dt.get(core.scalar.singles.len() + index) {
                accumulate(&p, &q, 0, 0, v, &mut dt.double);
            }
        }
        for (holes, block) in holes.iter().zip(&core.t3) {
            for &(p, v) in block {
                accumulate(&particles[p], holes, 0, 0, v, &mut t3);
            }
        }
        let g = vertices(&magnetic, h, 4).into_iter().map(|v| (v.destroy, v.value)).collect();
        #[cfg(test)]
        let f = magnetic.pair_deexcitation(h);
        let down = vertices(&magnetic, h, 3);
        let up = vertices(&magnetic, h, 1);
        Self {
            magnetic,
            particles,
            holes,
            t2: wick::ordered(t2),
            t3: wick::ordered(t3),
            dt,
            core_energy_relax: core.core_energy_relax,
            g,
            #[cfg(test)]
            f,
            down,
            up,
        }
    }

    pub fn right(&self, h: &RadialHBar<'_>, r: &Sd) -> Amplitudes {
        let single = wick::ordered(r.single.clone());
        let double = wick::ordered(r.double.clone());
        let r1 = Cuts::new(&single, 1);
        let r2 = Cuts::new(&double, 2);
        let t1 = Cuts::new(&self.t2, 1);
        let t2 = Cuts::new(&self.t2, 2);
        let mut out = Amplitudes::new();
        let mut add = |v: Vertex| *out.entry(v.create).or_default() += v.value;

        // The dressed three-creation vertex contracts a single line of R₂.
        let r_one = Cuts::new(&double, 1);
        for &v in &self.up {
            wick::attach(v, &r_one, 1, &mut add);
        }

        // All other connected terms can be gathered into an operator with
        // one destruction line. Its final contraction is a derivative of T₂.
        let mut intermediate = HashMap::new();
        let mut collect = |v| wick::add_vertex(&mut intermediate, v);
        for &v in &self.down {
            wick::attach(v, &r2, 2, &mut collect);
        }
        self.magnetic.vertex_blocks(h, 2, |block| {
            for v in block {
                wick::attach(v, &r1, 1, &mut collect);
            }
        });

        // In the quadratic term R₁ consumes one or two lines of V_oovv.
        // The remaining lines attach to both T₂ factors. For the 2+1
        // partition the two assignments cancel the exponential's 1/2.
        let r_two = Cuts::new(&single, 2);
        let mut one = HashMap::new();
        let mut two = HashMap::new();
        for &(destroy, value) in &self.g {
            let v = Vertex { create: Lines::default(), destroy, value };
            wick::attach(v, &r1, 1, |u| wick::add_vertex(&mut one, u));
            wick::attach(v, &r_two, 2, |mut u| {
                u.value *= 0.5;
                wick::add_vertex(&mut two, u);
            });
        }
        for v in wick::combined(one) {
            wick::attach(v, &t2, 2, &mut collect);
        }
        for v in wick::combined(two) {
            wick::attach(v, &t1, 1, &mut collect);
        }
        for v in wick::combined(intermediate) {
            wick::attach(v, &t1, 1, &mut add);
        }
        out
    }

    /// Apply the transpose of the rank-lowering blocks. Their vertices are
    /// direct fractional-parentage contractions in magnetic coordinates.
    #[cfg(test)]
    pub fn left(&self, l: &Sd) -> Amplitudes {
        let single = wick::ordered(l.single.clone());
        let double = wick::ordered(l.double.clone());
        let cuts = Cuts::new(&double, 1);
        let mut out = Amplitudes::new();
        for &v in &self.down {
            wick::attach(
                Vertex { create: v.destroy, destroy: v.create, value: v.value },
                &cuts,
                1,
                |v| *out.entry(v.create).or_default() += v.value,
            );
        }
        wick::wedge_add(&self.g, &single, &mut out);
        for v in &self.f {
            for &(x, l) in &double {
                if let Some((lines, sign)) = v.destroy.wedge(x) {
                    *out.entry(lines).or_default() += v.value * l * sign;
                }
            }
        }
        out
    }

    pub fn shift_ground(&self, r: &Sd, l: &Sd) -> (f64, f64) {
        if self.t3.is_empty() && self.dt.double.is_empty() {
            return (0., 0.);
        }
        let np = self.magnetic.np;
        let l2 = wick::ordered(l.double.clone());
        (
            wick::overlap(&self.g, &l2, &wick::ordered(r.single.clone()), &self.t3, np),
            wick::overlap(
                &self.g,
                &l2,
                &wick::ordered(r.double.clone()),
                &wick::ordered(self.dt.double.clone()),
                np,
            ),
        )
    }

    pub fn relaxed(&self, r: &Sd) -> Amplitudes {
        let mut out = Amplitudes::new();
        wick::wedge_add(
            &wick::ordered(self.dt.single.clone()),
            &wick::ordered(r.double.clone()),
            &mut out,
        );
        wick::wedge_add(
            &wick::ordered(self.dt.double.clone()),
            &wick::ordered(r.single.clone()),
            &mut out,
        );
        out
    }
}

/// The EA numerator and denominator are block diagonal in the external
/// radial shells. Completeness at fixed M allows the Schur sum to be evaluated
/// directly in magnetic components, including the projection onto total J.
#[cfg(test)]
pub(super) fn ea_shifts(
    h: &RadialHBar<'_>,
    c: &Contractions,
    r: &Sd,
    l: &Sd,
    energy: f64,
) -> Result<(f64, f64, f64)> {
    let left = wick::ordered(c.left(l));
    let right = c.right(h, r);
    let relaxed = c.relaxed(r);
    let groups: Vec<_> = left.chunk_by(|a, b| a.0.tail(3) == b.0.tail(3)).collect();
    #[cfg(not(target_arch = "wasm32"))]
    let iter = groups.par_iter();
    #[cfg(target_arch = "wasm32")]
    let iter = groups.iter();
    let blocks: Vec<Result<_>> = iter
        .map(|group| {
            let (mut star, mut relax) = (0., 0.);
            for &(lines, left) in *group {
                let value = left * right.get(&lines).copied().unwrap_or_default();
                if value != 0. {
                    let gap = c.magnetic.gap(lines);
                    ensure!(energy != gap, "singular excited triples denominator");
                    star += value / (energy - gap);
                }
                relax += left * relaxed.get(&lines).copied().unwrap_or_default();
            }
            Ok((star, relax))
        })
        .collect();
    c.finish(r, l, blocks)
}

/// Project the EE right moment and ground response into each coupled channel.
pub(super) fn ee_shifts(
    core: &CoreTriplesState,
    h: &RadialHBar<'_>,
    c: &Contractions,
    r: &Sd,
    l: &Sd,
    sector: Sector<'_>,
) -> Result<(f64, f64, f64)> {
    let right = c.right(h, r);
    let relaxed = c.relaxed(r);
    let projection = 0;
    let mut p_ranks = std::collections::BTreeMap::new();
    let mut h_ranks = std::collections::BTreeMap::new();
    for p in &c.particles {
        p_ranks.entry(p.j).or_insert(p);
    }
    for row in sector.rows {
        h_ranks.entry(row.j2).or_insert(row.state);
    }
    let mut weights = HashMap::new();
    for (&jp, p) in &p_ranks {
        for (&jh, h) in &h_ranks {
            weights.insert((jp, jh), coupling(p, h, sector.k, projection));
        }
    }
    let groups: Vec<_> = sector.rows.chunk_by(|a, b| a.shells == b.shells).collect();
    #[cfg(not(target_arch = "wasm32"))]
    let iter = groups.par_iter();
    #[cfg(target_arch = "wasm32")]
    let iter = groups.iter();
    let blocks: Vec<Result<(f64, f64)>> = iter
        .map(|group| {
            let mut star = 0.;
            let mut relax = 0.;
            for row in *group {
                for (i, (p, &(parity, energy))) in
                    core.particles.iter().zip(&core.particles_energies).enumerate()
                {
                    if parity ^ row.parity != sector.parity
                        || (p.j2 - row.j2).abs() > sector.k
                        || sector.k > p.j2 + row.j2
                    {
                        continue;
                    }
                    let left = sector.left.value(p, &core.holes[row.index]);
                    if left == 0. {
                        continue;
                    }
                    let mut rhs = 0.;
                    let mut dt = 0.;
                    coupled(
                        &c.particles[i],
                        row.state,
                        projection,
                        &weights[&(p.j2, row.j2)],
                        |lines, w| {
                            rhs += w * right.get(&lines).copied().unwrap_or_default();
                            dt += w * relaxed.get(&lines).copied().unwrap_or_default();
                        },
                    );
                    let value = left * rhs;
                    if value != 0. {
                        let gap = energy - row.energy;
                        ensure!(sector.energy != gap, "singular excited triples denominator");
                        star += value / (sector.energy - gap);
                    }
                    relax += left * dt;
                }
            }
            Ok((star, relax))
        })
        .collect();
    c.finish(r, l, blocks)
}

impl Contractions {
    fn finish(&self, r: &Sd, l: &Sd, blocks: Vec<Result<(f64, f64)>>) -> Result<(f64, f64, f64)> {
        let (direct, relax_four) = self.shift_ground(r, l);
        let (mut star, mut relax) = (0., 0.);
        for block in blocks {
            let (x, y) = block?;
            star += x;
            relax += y;
        }
        relax += relax_four - self.core_energy_relax;
        ensure!((star + direct + relax).is_finite(), "nonfinite connected triples shift");
        Ok((star, direct, relax))
    }
}

pub(super) struct HoleRow<'a> {
    pub state: &'a Multiplet,
    pub shells: &'a [usize],
    pub parity: usize,
    pub energy: f64,
    pub j2: i32,
    pub index: usize,
}

pub(super) fn ee_holes<'a>(
    h: &RadialHBar<'_>,
    core: &'a CoreTriplesState,
    c: &'a Contractions,
) -> Vec<HoleRow<'a>> {
    core.holes
        .iter()
        .zip(&c.holes)
        .enumerate()
        .map(|(index, (q, state))| {
            let (parity, energy) = parity_energy(h.cs, q);
            HoleRow { state, shells: &q.shells, parity, energy, j2: q.j2, index }
        })
        .collect()
}

pub(super) struct Sector<'a> {
    pub rows: &'a [HoleRow<'a>],
    pub k: i32,
    pub parity: usize,
    pub energy: f64,
    pub left: &'a super::LeftMoments<'a, 'a>,
}
