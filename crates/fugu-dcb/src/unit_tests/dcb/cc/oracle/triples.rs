//! Literal finite determinant exponentials for perturbative triples and iterative EE-EOM-CCSDT.

use super::*;
use crate::dcb::cc::triples::basis::{triples, Triple};
use crate::dcb::cc::triples::moments::{GroundMoments, LeftMoments};
use crate::dcb::cc::EeRoot;
use crate::dcb::slater_oracle::act;
use crate::linalg::axpy_mat;

/// Excitation string normalized to produce a positive canonical determinant from the reference.
struct StringOp {
    holes: u32,
    particles: u32,
    reference_sign: f64,
}

impl StringOp {
    fn new(reference: u32, det: u32) -> Self {
        let mut op =
            Self { holes: reference & !det, particles: det & !reference, reference_sign: 1. };
        let (out, phase) = op.apply(reference).unwrap();
        assert_eq!(out, det);
        op.reference_sign = phase;
        op
    }

    fn apply(&self, mut det: u32) -> Option<(u32, f64)> {
        if self.holes & det != self.holes || self.particles & det != 0 {
            return None;
        }
        let mut phase = 0;
        let mut holes = self.holes;
        while holes != 0 {
            let bit = holes & holes.wrapping_neg();
            phase += (det & (bit - 1)).count_ones();
            det ^= bit;
            holes ^= bit;
        }
        let mut particles = self.particles;
        while particles != 0 {
            let bit = 1 << (31 - particles.leading_zeros());
            phase += (det & (bit - 1)).count_ones();
            det ^= bit;
            particles ^= bit;
        }
        Some((
            det,
            if phase.is_multiple_of(2) { self.reference_sign } else { -self.reference_sign },
        ))
    }
}

struct DeterminantBlock {
    dets: Vec<u32>,
    rank: Vec<u32>,
    gap: Vec<f64>,
    h: Mat<f64>,
    /// For every excitation operator, store its nonzero determinant matrix elements.
    links: Vec<Vec<(usize, usize, f64)>>,
}

impl DeterminantBlock {
    fn new(cs: &CoulombSpace, o: &Oracle, dets: Vec<u32>, ops: &[StringOp]) -> Self {
        let h = normal_hamiltonian(cs, o, &dets);
        let rank = dets.iter().map(|d| (o.reference & !d).count_ones()).collect();
        let gap = dets
            .iter()
            .map(|d| {
                o.orbitals
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        let delta = f64::from((d >> i) & 1) - f64::from((o.reference >> i) & 1);
                        delta * cs.orbs[s.radial].energy_au
                    })
                    .sum()
            })
            .collect();
        let links = ops
            .iter()
            .map(|op| {
                dets.iter()
                    .enumerate()
                    .filter_map(|(col, &d)| {
                        let (bra, sign) = op.apply(d)?;
                        Some((dets.binary_search(&bra).unwrap(), col, sign))
                    })
                    .collect()
            })
            .collect();
        Self { dets, rank, gap, h, links }
    }

    fn cluster(&self, amplitudes: &[f64]) -> Mat<f64> {
        let mut t = Mat::zeros(self.dets.len(), self.dets.len());
        for (&v, links) in amplitudes.iter().zip(&self.links) {
            for &(row, col, phase) in links {
                t[(row, col)] += v * phase;
            }
        }
        t
    }

    fn similarity(&self, amplitudes: &[f64]) -> Mat<f64> {
        let t = self.cluster(amplitudes);
        let n = self.dets.len();
        let mut power = Mat::identity(n, n);
        let mut pos = power.clone();
        let mut neg = power.clone();
        let mut factorial = 1.;
        for k in 1..=*self.rank.iter().max().unwrap() {
            power = matmul(&power, &t);
            factorial *= f64::from(k);
            axpy_mat(&mut pos, 1. / factorial, &power);
            axpy_mat(&mut neg, (-1_f64).powi(k as i32) / factorial, &power);
        }
        matmul(&neg, &matmul(&self.h, &pos))
    }
}

struct GroundResponse {
    direct: Mat<f64>,
    relax: Mat<f64>,
    energy_change: f64,
}

struct Ground {
    even: DeterminantBlock,
    odd: DeterminantBlock,
    ref_row: usize,
    sdt: Vec<usize>,
    ccsd: Vec<f64>,
    even_hbar: Mat<f64>,
    odd_hbar: Mat<f64>,
}

impl Ground {
    fn new(cs: &CoulombSpace, o: &Oracle) -> Self {
        let even_dets = determinants(cs, o, 0, 0, u32::MAX);
        let ref_row = even_dets.binary_search(&o.reference).unwrap();
        let sdt: Vec<_> = even_dets
            .iter()
            .enumerate()
            .filter(|(_, d)| (1..=3).contains(&(o.reference & !**d).count_ones()))
            .map(|(i, _)| i)
            .collect();
        let ops: Vec<_> = sdt.iter().map(|&i| StringOp::new(o.reference, even_dets[i])).collect();
        let odd = DeterminantBlock::new(cs, o, determinants(cs, o, 0, 1, u32::MAX), &ops);
        let even = DeterminantBlock::new(cs, o, even_dets, &ops);
        let on_ref = apply(&o.cluster, &State::from([(o.reference, 1.)]));
        let ccsd: Vec<_> = sdt.iter().map(|&i| *on_ref.get(&even.dets[i]).unwrap_or(&0.)).collect();
        let even_hbar = even.similarity(&ccsd);
        let odd_hbar = odd.similarity(&ccsd);
        Self { even, odd, ref_row, sdt, ccsd, even_hbar, odd_hbar }
    }

    /// Derivative of the projected residual with respect to excited determinant amplitudes.
    fn jacobian(&self, hbar: &Mat<f64>, keep: &[usize]) -> Mat<f64> {
        let mut jac = Mat::from_fn(keep.len(), keep.len(), |i, j| {
            hbar[(self.sdt[keep[i]], self.sdt[keep[j]])]
        });
        for (j, &excitation) in keep.iter().enumerate() {
            for &(i, k, sign) in &self.even.links[excitation] {
                if let Ok(target) = keep.binary_search_by_key(&i, |&ix| self.sdt[ix]) {
                    jac[(target, j)] -= sign * hbar[(k, self.ref_row)];
                }
            }
        }
        jac
    }

    fn iterative_sdt(&self) -> (Mat<f64>, f64) {
        let mut t = self.ccsd.clone();
        let keep: Vec<_> = (0..t.len()).collect();
        for _ in 0..15 {
            let hbar = self.even.similarity(&t);
            let residual = Col::from_fn(t.len(), |i| hbar[(self.sdt[i], self.ref_row)]);
            if residual.iter().all(|r| r.abs() < 3e-14) {
                return (self.odd.similarity(&t), hbar[(self.ref_row, self.ref_row)]);
            }
            let delta = lu_solve_vec(&self.jacobian(&hbar, &keep), &residual).unwrap();
            for (ti, &di) in t.iter_mut().zip(delta.iter()) {
                *ti -= di;
            }
        }
        panic!("determinant ground CCSDT equations did not converge");
    }

    fn ground_numerator(&self) -> Vec<f64> {
        let mut doubles = vec![0.; self.even.dets.len()];
        for (&row, &amplitude) in self.sdt.iter().zip(&self.ccsd) {
            if self.even.rank[row] == 2 {
                doubles[row] = amplitude;
            }
        }
        // The canonical Fock operator is diagonal. H_N acting on T2|0>
        // in a triple bra thus retains only the connected V_N T2 contraction.
        mul_vec(&self.even.h, &doubles)
    }

    fn ground_amplitudes(&self) -> (Vec<f64>, Vec<f64>) {
        let vt2 = self.ground_numerator();
        let t3: Vec<_> = self
            .sdt
            .iter()
            .map(|&i| if self.even.rank[i] == 3 { -vt2[i] / self.even.gap[i] } else { 0. })
            .collect();
        let sd: Vec<_> =
            (0..self.sdt.len()).filter(|&k| self.even.rank[self.sdt[k]] <= 2).collect();
        let source = commutator(&self.even_hbar, &self.even.cluster(&t3));
        let rhs = Col::from_fn(sd.len(), |i| -source[(self.sdt[sd[i]], self.ref_row)]);
        let relax = lu_solve_vec(&self.jacobian(&self.even_hbar, &sd), &rhs).unwrap();
        let mut delta_t = vec![0.; self.sdt.len()];
        for (&i, &x) in sd.iter().zip(relax.iter()) {
            delta_t[i] = x;
        }
        (t3, delta_t)
    }

    fn ground_triples(&self) -> GroundResponse {
        let (t3, delta_t) = self.ground_amplitudes();
        let direct = commutator(&self.odd_hbar, &self.odd.cluster(&t3));
        let relax = commutator(&self.odd_hbar, &self.odd.cluster(&delta_t));
        let relax_even = commutator(&self.even_hbar, &self.even.cluster(&delta_t));
        GroundResponse { direct, relax, energy_change: relax_even[(self.ref_row, self.ref_row)] }
    }

    fn term_a(&self, l: &[f64], r: &[f64], omega: f64) -> f64 {
        let hl = mul_vec(&self.odd_hbar.transpose().to_owned(), l);
        let hr = mul_vec(&self.odd_hbar, r);
        (0..l.len())
            .filter(|&i| self.odd.rank[i] == 3)
            .map(|i| hl[i] * hr[i] / (omega - self.odd.gap[i]))
            .sum()
    }
}

fn commutator(h: &Mat<f64>, t: &Mat<f64>) -> Mat<f64> {
    matmul(h, t) - matmul(t, h)
}

/// Resolve J in the full SDT excitation space by diagonalizing the literal J₋J₊.
fn angular_sdt(
    cs: &CoulombSpace,
    o: &Oracle,
    block: &DeterminantBlock,
    j: f64,
    parity: u8,
) -> Mat<f64> {
    let electrons = block.dets[0].count_ones();
    let attachment = electrons - o.reference.count_ones();
    let max_holes = 3 - attachment;
    let sdt: Vec<_> = (0..block.dets.len()).filter(|&i| block.rank[i] <= max_holes).collect();
    let dets: Vec<_> = sdt.iter().map(|&i| block.dets[i]).collect();
    let up: Vec<_> = o
        .orbitals
        .iter()
        .enumerate()
        .filter_map(|(p, from)| {
            let q = o
                .orbitals
                .iter()
                .position(|to| to.radial == from.radial && to.m2 == from.m2 + 2)?;
            let m = 0.5 * f64::from(from.m2);
            Some((Term::One(q, p), ((from.j - m) * (from.j + m + 1.)).sqrt()))
        })
        .collect();
    let raised =
        electron_determinants(cs, o, electrons, 2 + attachment as i32, Some(parity), max_holes);
    let ladder = bare_matrix(&raised, &dets, &up, 0.);
    let (jj, vectors) = symmetric_eigen(&matmul_tr_a(&ladder, &ladder));
    let m = 0.5 * attachment as f64;
    let target = j * (j + 1.) - m * (m + 1.);
    let cols: Vec<_> = (0..jj.len()).filter(|&i| (jj[i] - target).abs() < 1e-8).collect();
    let mut u = Mat::zeros(block.dets.len(), cols.len());
    for (row, &i) in sdt.iter().enumerate() {
        for (col, &k) in cols.iter().enumerate() {
            u[(i, col)] = vectors[(row, k)];
        }
    }
    u
}

struct IterativeRoot {
    omega: f64,
    vector: Vec<f64>,
}

fn iterative_roots(hbar: &Mat<f64>, energy: f64, u: &Mat<f64>) -> Vec<IterativeRoot> {
    let h = matmul_tr_a(u, &matmul(hbar, u));
    let eig = h.eigen(Par::Seq).unwrap();
    (0..u.ncols())
        .filter(|&k| eig.S()[k].im.abs() < 1e-10)
        .map(|k| {
            let col = eig.U().col(k);
            let pivot = (0..col.nrows())
                .max_by(|&a, &b| col[a].norm_sqr().total_cmp(&col[b].norm_sqr()))
                .unwrap();
            let phase = col[pivot].conj() / col[pivot].norm();
            let coeff: Vec<_> = (0..col.nrows()).map(|i| (col[i] * phase).re).collect();
            let mut vector = mul_vec(u, &coeff);
            let norm = inner(&vector, &vector).sqrt();
            for x in &mut vector {
                *x /= norm;
            }
            IterativeRoot { omega: eig.S()[k].re - energy, vector }
        })
        .collect()
}

struct Comparison {
    j: usize,
    index: usize,
    omega: f64,
    a: f64,
    direct: f64,
    relax: f64,
    ground_change: f64,
    sdt: f64,
    overlap: f64,
}

fn compare_sector(
    ground: &Ground,
    o: &Oracle,
    sector: &EeSector,
    roots: &[EeRoot],
    response: &GroundResponse,
    sdt: &[IterativeRoot],
) -> Vec<Comparison> {
    let u = angular_matrix(o, sector, &ground.odd.dets);
    let rights: Vec<_> = roots.iter().map(|root| mul_vec(&u, &root.right)).collect();
    // Doubles- and triples-dominated states can interleave in energy. Assign
    // unique SDT partners by descending overlap in each angular-momentum sector.
    let mut pairs: Vec<_> = rights
        .iter()
        .enumerate()
        .flat_map(|(i, r)| {
            sdt.iter().enumerate().map(move |(k, other)| (inner(r, &other.vector).abs(), i, k))
        })
        .collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut taken = vec![false; sdt.len()];
    let mut partners = vec![None; roots.len()];
    for (overlap, i, k) in pairs {
        if !taken[k] && partners[i].is_none() {
            partners[i] = Some((k, overlap));
            taken[k] = true;
        }
    }
    roots
        .iter()
        .enumerate()
        .map(|(index, root)| {
            let l = mul_vec(&u, &root.left);
            let r = &rights[index];
            let (k, overlap) = partners[index].expect("each SD root needs one real SDT partner");
            let a = ground.term_a(&l, r, root.omega);
            let direct = inner(&l, &mul_vec(&response.direct, r));
            let relax = inner(&l, &mul_vec(&response.relax, r)) - response.energy_change;
            Comparison {
                j: sector.inner.basis.k,
                index,
                omega: root.omega,
                a,
                direct,
                relax,
                ground_change: response.energy_change,
                sdt: sdt[k].omega,
                overlap,
            }
        })
        .collect()
}

fn fixture(z: u32, mass: u32) -> (CoulombSpace, CcsdCore) {
    make_fixture(z, mass, -2)
}

fn make_fixture(z: u32, mass: u32, omitted_virtual: i32) -> (CoulombSpace, CcsdCore) {
    let mut config = DcbConfig::coulomb_only(z, Some(mass), 0);
    config.n_spans = 14;
    config.r_max = 22.;
    config.l_max = 1;
    let mut df = DiracFockAtom::solve(config);
    assert!(df.scf_converged);
    let freeze = (z == 12).then(|| {
        // Freeze Mg 1s and 2s. The selected 3p fine-structure shell
        // and 4s leave either four or six virtual magnetic orbitals.
        df.spectrum.remove(&omitted_virtual);
        let orbital = |l| df.core_orbitals.iter().find(|o| o.n == 2 && o.l == l).unwrap().energy_au;
        0.5 * (orbital(0) + orbital(1))
    });
    let cfg = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 1,
        n_virt_per_kappa: 1,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 250,
        tol: 1e-14,
        mixing: 0.6,
        core_min_energy_au: freeze,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &cfg);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.is_converged());
    (cs, cc)
}

fn compare_atom(
    z: u32,
    mass: u32,
    mut check: impl FnMut(&EeSector, &[EeRoot], &[Comparison]),
) -> Vec<Comparison> {
    let (cs, cc) = fixture(z, mass);
    let o = Oracle::new(&cs, &cc);
    let ground = Ground::new(&cs, &o);
    close(
        ground.even_hbar[(ground.ref_row, ground.ref_row)],
        cc.e_corr_core_au,
        1e-13,
        "CCSD energy",
    );
    for &i in &ground.sdt {
        if ground.even.rank[i] <= 2 {
            close(ground.even_hbar[(i, ground.ref_row)], 0., 1e-12, "CCSD residual");
        }
    }
    let response = ground.ground_triples();
    let (sdt_hbar, energy) = ground.iterative_sdt();
    let mut all = Vec::new();
    let base = EeSector::new(&cs, &cc, 0, 1).unwrap();
    for j in 0..=2 {
        let sector = base.with_symmetry(j, 1).unwrap();
        let roots = sector.solve(sector.dimension(), 1e-12).unwrap();
        assert!(!roots.is_empty(), "expected odd roots for Z={z} J={j}");
        let u = angular_sdt(&cs, &o, &ground.odd, j as f64, 1);
        let sdt = iterative_roots(&sdt_hbar, energy, &u);
        let rows = compare_sector(&ground, &o, &sector, &roots, &response, &sdt);
        for row in &rows {
            let corrected = row.omega + row.a + row.direct + row.relax;
            eprintln!(
                "TRIPLES Z={z} J={} root={} CCSD={:.12e} A={:.12e} direct={:.12e} relax={:.12e} dE0={:.12e} corrected={:.12e} SDT={:.12e} CCSD-SDT={:.6e} corrected-SDT={:.6e} overlap={:.6}",
                row.j, row.index, row.omega, row.a, row.direct, row.relax, row.ground_change,
                corrected, row.sdt, row.omega - row.sdt, corrected - row.sdt, row.overlap
            );
            assert!(corrected.is_finite() && row.sdt.is_finite());
            assert!(
                row.overlap > 0.9,
                "ambiguous SD to SDT match at Z={z}, J={j}, root {}",
                row.index
            );
        }
        check(&sector, &roots, &rows);
        all.extend(rows);
    }
    all
}

#[test]
fn test_helium_triples_vanish_and_iterative_sdt_recovers_all_root_energies() {
    for r in compare_atom(2, 4, |_, _, _| {}) {
        assert_eq!([r.a, r.direct, r.relax, r.ground_change], [0.; 4]);
        close(r.omega, r.sdt, 1e-12, "He SDT excitation energy");
    }
}

#[test]
fn test_beryllium_triples_all_odd_roots_and_iterative_sdt() {
    let rows = compare_atom(4, 9, |_, _, _| {});
    assert!(rows.iter().any(|r| r.a.abs() > 1e-12));
    assert!(rows.iter().any(|r| r.direct.abs() > 1e-12));
    assert!(rows.iter().any(|r| r.relax.abs() > 1e-12));
}

#[test]
fn test_magnesium_triples_all_odd_roots_and_iterative_sdt() {
    let rows = compare_atom(12, 24, |_, _, _| {});
    assert!(rows.iter().any(|r| r.j == 2 && r.a.abs() > 1e-12));
    assert!(rows.iter().any(|r| r.direct.abs() > 1e-12));
    assert!(rows.iter().any(|r| r.relax.abs() > 1e-12));
}

/// Magnetic wave function of a normalized triple, resolved by occupied bits and M.
fn expand_triple(cs: &CoulombSpace, o: &Oracle, t: &Triple) -> Vec<(u32, i32, f64)> {
    let mut out = std::collections::BTreeMap::new();
    for p in &t.peel {
        let orbs = [p.p, p.q, p.spectator];
        let js = orbs.map(|s| cs.orbs[s].j);
        let spin = |orb| o.orbitals.iter().enumerate().filter(move |(_, s)| s.radial == orb);
        for (a, oa) in spin(orbs[0]) {
            for (b, ob) in spin(orbs[1]) {
                let ma = f64::from(oa.m2) / 2.;
                let mb = f64::from(ob.m2) / 2.;
                let j = p.j as f64;
                let cg = clebsch_gordan(js[0], ma, js[1], mb, j, ma + mb);
                for (c, oc) in spin(orbs[2]) {
                    if let Some((bits, sign)) = act(0, [(c, true), (b, true), (a, true)]) {
                        let m2 = oa.m2 + ob.m2 + oc.m2;
                        let total = f64::from(t.j2) / 2.;
                        let mc = f64::from(oc.m2) / 2.;
                        let cg3 = clebsch_gordan(j, ma + mb, js[2], mc, total, ma + mb + mc);
                        let norm = (1. + f64::from(p.p == p.q)).sqrt();
                        *out.entry((bits, m2)).or_insert(0.) +=
                            sign * p.weight * cg * cg3 / (3. * norm);
                    }
                }
            }
        }
    }
    out.into_iter().filter(|(_, v)| v.abs() > 1e-14).map(|((bits, m2), v)| (bits, m2, v)).collect()
}

struct TripleColumn {
    p: usize,
    h: usize,
    weights: Vec<(usize, f64)>,
}

struct TripleColumns {
    p: Vec<Triple>,
    h: Vec<Triple>,
    entries: Vec<TripleColumn>,
}

impl TripleColumns {
    fn new(cs: &CoulombSpace, o: &Oracle, j: usize, parity: u8, dets: &[u32]) -> Self {
        let p = triples(cs, &cs.virt_indices);
        let h = triples(cs, &cs.core_indices);
        let p_spin: Vec<_> = p.iter().map(|t| expand_triple(cs, o, t)).collect();
        let h_spin: Vec<_> = h.iter().map(|t| expand_triple(cs, o, t)).collect();
        let mut entries = Vec::new();
        for (a, particle) in p.iter().enumerate() {
            for (i, hole) in h.iter().enumerate() {
                let l: usize =
                    particle.shells.iter().chain(&hole.shells).map(|&k| cs.orbs[k].l).sum();
                let jp = 0.5 * f64::from(particle.j2);
                let jh = 0.5 * f64::from(hole.j2);
                if l % 2 != parity as usize || (j as f64) < (jp - jh).abs() || j as f64 > jp + jh {
                    continue;
                }
                let mut weights = Vec::new();
                for &(pm, m2, pv) in &p_spin[a] {
                    let m = f64::from(m2) / 2.;
                    let phase = (-1_f64).powi((jh - m).round() as i32);
                    let cg = clebsch_gordan(jp, m, jh, -m, j as f64, 0.);
                    for &(hm, mh, hv) in &h_spin[i] {
                        if mh == m2 {
                            let det = (o.reference ^ hm) | pm;
                            let row = dets.binary_search(&det).unwrap();
                            let phase_ref = StringOp::new(o.reference, det).reference_sign;
                            weights.push((row, phase_ref * phase * cg * pv * hv));
                        }
                    }
                }
                close(weights.iter().map(|(_, x)| x * x).sum(), 1., 1e-12, "coupled triple norm");
                entries.push(TripleColumn { p: a, h: i, weights });
            }
        }
        Self { p, h, entries }
    }

    fn check(&self, target: &[f64], method: impl Fn(&Triple, &Triple) -> f64, label: &str) -> f64 {
        let mut worst = 0_f64;
        for c in &self.entries {
            let (p, h) = (&self.p[c.p], &self.h[c.h]);
            let exact: f64 = c.weights.iter().map(|&(i, w)| w * target[i]).sum();
            let actual = method(p, h);
            let err = (actual - exact).abs();
            worst = worst.max(err);
            assert!(err < 1e-12,
                "{label} p={:?} Jp2={} h={:?} Jh2={} actual={actual:.14e} oracle={exact:.14e} error={err:.3e}",
                p.shells, p.j2, h.shells, h.j2);
        }
        worst
    }
}

#[test]
fn test_coupled_triples_ground_numerator_matches_each_determinant_channel() {
    for (z, mass) in [(4, 9), (12, 24)] {
        let (cs, cc) = fixture(z, mass);
        let o = Oracle::new(&cs, &cc);
        let g = Ground::new(&cs, &o);
        let sector = EeSector::new(&cs, &cc, 0, 0).unwrap();
        let columns = TripleColumns::new(&cs, &o, 0, 0, &g.even.dets);
        let radial = GroundMoments::new(&sector.inner.hbar);
        let worst = columns.check(&g.ground_numerator(), |p, h| radial.value(p, h), "scalar V T2");
        eprintln!("Z={z} scalar V T2 maximum channel error {worst:.12e} Ha");
    }
}

#[test]
fn test_coupled_triples_left_vertex_matches_each_determinant_channel() {
    for (z, mass) in [(4, 9), (12, 24)] {
        let (cs, cc) = fixture(z, mass);
        let o = Oracle::new(&cs, &cc);
        let g = Ground::new(&cs, &o);
        let base = EeSector::new(&cs, &cc, 0, 1).unwrap();
        for j in 0..=2 {
            let sector = base.with_symmetry(j, 1).unwrap();
            let columns = TripleColumns::new(&cs, &o, j, 1, &g.odd.dets);
            let u = angular_matrix(&o, &sector, &g.odd.dets);
            let exact = matmul(&g.odd_hbar.transpose().to_owned(), &u);
            let mut worst = 0_f64;
            for k in 0..sector.dimension() {
                let mut left = vec![0.; sector.dimension()];
                left[k] = 1.;
                let radial = LeftMoments::new(&sector.inner.hbar, &sector.inner.basis, &left);
                let target: Vec<_> = (0..exact.nrows()).map(|i| exact[(i, k)]).collect();
                worst = worst.max(columns.check(
                    &target,
                    |p, h| radial.value(p, h),
                    &format!("Z={z} J={j} SD[{k}] Hbar triples"),
                ));
            }
            eprintln!("Z={z} J={j} left triples maximum channel error {worst:.12e} Ha");
        }
    }
}

#[test]
fn test_radial_triples_corrections_match_literal_commutators_and_schur_sum() {
    let mut worst = [0_f64; 4];
    for (z, mass) in [(2, 4), (4, 9), (12, 24)] {
        compare_atom(z, mass, |sector, roots, rows| {
            let mut errors = [0_f64; 4];
            for (root, oracle) in roots.iter().zip(rows) {
                let radial = sector.triples(root).unwrap();
                let reference = [
                    oracle.a,
                    oracle.direct,
                    oracle.relax,
                    oracle.a + oracle.direct + oracle.relax,
                ];
                let actual = [radial.star, radial.ground_direct, radial.ground_relax, radial.total];
                if z == 2 {
                    assert_eq!(actual, [0.; 4], "He has no triple determinants");
                }
                for ((out, v), exact) in errors.iter_mut().zip(actual).zip(reference) {
                    assert!(v.is_finite());
                    *out = out.max((v - exact).abs());
                }
            }
            eprintln!(
                "Z={z} J={} triples max absolute errors [A, direct, relax, total] = {errors:?}",
                sector.inner.basis.k
            );
            for (out, err) in worst.iter_mut().zip(errors) {
                *out = out.max(err);
            }
        });
    }
    for (&err, label) in worst.iter().zip(["A", "direct", "relax", "total"]) {
        close(err, 0., 1e-12, label);
    }
}

#[test]
fn test_magnesium_star_matches_rank_five_determinant_exponential() {
    // Keep Mg 2p and 3s holes, 3p3/2 and 4s virtuals. Five independent
    // holes and particles can coexist in this expanded active space.
    let (cs, cc) = make_fixture(12, 24, 1);
    let o = Oracle::new(&cs, &cc);
    assert_eq!((o.core.len(), o.virtuals.len()), (8, 6));
    let sector = EeSector::new(&cs, &cc, 0, 1).unwrap();
    let roots = sector.solve(sector.dimension(), 1e-12).unwrap();
    let root = roots.last().unwrap();
    let sd = determinants(&cs, &o, 0, 1, 2);
    let u = angular_matrix(&o, &sector, &sd);
    let state = |x| sd.iter().copied().zip(mul_vec(&u, x)).collect::<State>();
    let right = exponential(&o.cluster, &state(&root.right), o.reference, 5);
    assert!(right
        .iter()
        .any(|(&mask, &w)| (o.reference & !mask).count_ones() == 5 && w.abs() > 1e-20));
    let left = exponential(&o.minus_adjoint, &state(&root.left), o.reference, 2);
    let h = |v: &State| {
        let mut out = apply(&o.hn, v);
        for (&d, &w) in v {
            *out.entry(d).or_default() += o.constant * w;
        }
        out
    };
    let td: Vec<_> = o.minus_adjoint.iter().map(|&(op, w)| (op, -w)).collect();
    let mt: Vec<_> = o.cluster.iter().map(|&(op, w)| (op, -w)).collect();
    let hl = exponential(&td, &h(&left), o.reference, 4);
    let hr = exponential(&mt, &h(&right), o.reference, 3);
    let mut star = 0.;
    for (&mask, &w) in &hr {
        if (o.reference & !mask).count_ones() == 3 {
            let gap: f64 = o
                .orbitals
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    (f64::from((mask >> i) & 1) - f64::from((o.reference >> i) & 1))
                        * cs.orbs[s.radial].energy_au
                })
                .sum();
            star += w * hl.get(&mask).copied().unwrap_or_default() / (root.omega - gap);
        }
    }
    let radial = sector.triples(root).unwrap().star;
    eprintln!(
        "Mg rank-five sparse determinant A={star:.14e} Ha, radial error {:.12e} Ha",
        (radial - star).abs()
    );
    close(radial, star, 1e-12, "rank-five Mg star");
}

fn compare_attachment_triples(z: u32, mass: u32, active_electrons: u32) {
    use crate::dcb::all_order::solve_ccsd_valence;
    use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
    use crate::dcb::cc::ea::EaHamiltonian;
    use crate::dcb::cc::triples::CoreTriples;

    let (_, cs, cc, cfg) = super::ea::fixture(z, mass);
    let o = Oracle::new(&cs, &cc);
    assert_eq!(o.reference.count_ones(), active_electrons);
    let ground = Ground::new(&cs, &o);
    let ops: Vec<_> =
        ground.sdt.iter().map(|&i| StringOp::new(o.reference, ground.even.dets[i])).collect();
    let (t3, dt) = ground.ground_amplitudes();
    let base = EaHamiltonian::new(&cs, &cc, -1).unwrap();
    let core = CoreTriples::new(base.hbar.clone()).unwrap();
    for kappa in [-1, 1, -2] {
        let sector = base.with_symmetry(kappa).unwrap();
        let val = solve_ccsd_valence(&cs, &cc, cs.lowest_valence_idx(kappa).unwrap(), &cfg);
        let root = sector.root(&val).unwrap();
        let parity = (l_from_kappa(kappa) % 2) as u8;
        let dets = electron_determinants(&cs, &o, active_electrons + 1, 1, Some(parity), u32::MAX);
        let block = DeterminantBlock::new(&cs, &o, dets, &ops);
        let h = block.similarity(&ground.ccsd);
        let u = super::ea::coupled_columns(&o, &block.dets, &sector);
        let l = mul_vec(&u, &root.left);
        let r = mul_vec(&u, &root.right);
        let hl = mul_vec(&h.transpose().to_owned(), &l);
        let hr = mul_vec(&h, &r);
        let star: f64 = (0..r.len())
            .filter(|&i| block.rank[i] == 2)
            .map(|i| hl[i] * hr[i] / (root.energy - block.gap[i]))
            .sum();
        let direct = inner(&l, &mul_vec(&commutator(&h, &block.cluster(&t3)), &r));
        let relax_even = commutator(&ground.even_hbar, &ground.even.cluster(&dt));
        let ground_change = relax_even[(ground.ref_row, ground.ref_row)];
        let core_relax = core.ea_core_energy_relax(&base.hbar).unwrap();
        assert!(
            (core_relax - ground_change).abs() < 1e-14,
            "core_energy_relax mismatch: {core_relax:.15e} vs {ground_change:.15e}"
        );
        let relax = inner(&l, &mul_vec(&commutator(&h, &block.cluster(&dt)), &r)) - ground_change;
        let radial = sector.triples_with_core(&root, &core).unwrap();
        let actual = [radial.star, radial.ground_direct, radial.ground_relax, radial.total];
        let expected = [star, direct, relax, star + direct + relax];
        let errors = std::array::from_fn::<_, 4, _>(|i| (actual[i] - expected[i]).abs());
        assert!(errors.iter().all(|&e| e < 1e-14), "{errors:?}");
        assert!(star.abs() > 1e-12);
        if active_electrons == 2 {
            assert_eq!([direct, relax, radial.ground_direct, radial.ground_relax], [0.; 4]);
            let u = angular_sdt(&cs, &o, &block, j_from_kappa(kappa), parity);
            let sdt = iterative_roots(&h, ground.even_hbar[(ground.ref_row, ground.ref_row)], &u);
            let exact = sdt
                .iter()
                .max_by(|a, b| inner(&a.vector, &r).abs().total_cmp(&inner(&b.vector, &r).abs()))
                .unwrap();
            assert!(inner(&exact.vector, &r).abs() / inner(&r, &r).sqrt() > 0.99);
            let ccsd_error = (root.energy - exact.omega).abs();
            let corrected_error = (root.energy + radial.total - exact.omega).abs();
            eprintln!("EA CCSDT Z={z} kappa={kappa} CCSD={:.14e} CCSD+(T)={:.14e} CCSDT={:.14e} errors={ccsd_error:.6e}/{corrected_error:.6e}", root.energy, root.energy + radial.total, exact.omega);
        } else {
            assert!(direct.abs() > 1e-12 && relax.abs() > 1e-12);
        }
    }
}

#[test]
fn test_li7_attachment_triples_match_literal_determinants() {
    compare_attachment_triples(3, 7, 2);
}

#[test]
fn test_na23_attachment_triples_match_literal_determinants() {
    compare_attachment_triples(11, 23, 4);
}

#[test]
fn test_spherical_core_dt_matches_triple_basis_oracle() {
    use crate::dcb::cc::ea::EaHamiltonian;
    use crate::dcb::cc::triples::CoreTriples;

    let (_, cs, cc, _) = super::ea::fixture(11, 23);
    let base = EaHamiltonian::new(&cs, &cc, -1).unwrap();
    let core = CoreTriples::new(base.hbar.clone()).unwrap();
    let got = core.ea_core_dt(&base.hbar).unwrap();
    let want = core.state_dt(&base.hbar).unwrap();
    assert_eq!(got.len(), want.len());
    let max_err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    assert!(max_err < 1e-14, "core dT mismatch: max_err={max_err:.3e}");
}

#[test]
fn test_spherical_ea_triples_matches_magnetic_with_breit_recoil_qed() {
    use crate::dcb::all_order::{outer_core_energy_cutoff, solve_ccsd_valence};
    use crate::dcb::breit::BreitMode;
    use crate::dcb::cc::ea::EaHamiltonian;
    use crate::dcb::cc::triples::CoreTriples;
    use crate::dcb::qed::QedConfig;
    use crate::dcb::sms::RecoilMode;

    for (l_max, n_fno) in [(1usize, 0usize), (1usize, 2usize), (2usize, 1usize)] {
        let mut radial = DcbConfig::coulomb_only(11, Some(23), 1);
        radial.n_spans = 20;
        radial.r_max = 30.0;
        radial.l_max = l_max;
        radial.breit_mode = BreitMode::FullStaticBreit;
        radial.breit_in_scf = true;
        radial.recoil_mode = RecoilMode::RelativisticShabaev;
        radial.recoil_in_scf = true;
        radial.qed = QedConfig::default();
        radial.qed_in_scf = true;
        let df = DiracFockAtom::solve(radial);
        assert!(df.scf_converged);
        let (recoil_mode, recoil_mass_me) = df.correlated_recoil();
        let cfg = LccsdConfig {
            breit_mode: BreitMode::FullStaticBreit,
            recoil_mode,
            recoil_mass_me,
            l_max,
            n_virt_per_kappa: 1,
            k_max: 2 * l_max,
            kernel_rank_tol: 1e-13,
            max_iters: 160,
            tol: 1e-13,
            mixing: 0.55,
            core_min_energy_au: outer_core_energy_cutoff(&df, 1),
        };
        let cs = if n_fno > 0 {
            let fno = crate::dcb::fno::FnoConfig {
                l_max,
                n_virt_full_per_kappa: n_fno + 1,
                n_virt_keep_per_kappa: n_fno,
                core_min_energy_au: cfg.core_min_energy_au,
                kernel_rank_tol: cfg.kernel_rank_tol,
                compute_fno_mp2_diagnostics: false,
                ..Default::default()
            };
            crate::dcb::fno::build_fno_coulomb_space(&df, &fno).cs_fno
        } else {
            CoulombSpace::build(&df, &cfg)
        };
        let cc = solve_ccsd_core(&cs, &cfg);
        assert!(cc.core.final_residual <= cfg.tol);
        let base = EaHamiltonian::new(&cs, &cc, -1).unwrap();
        let core = CoreTriples::new(base.hbar.clone()).unwrap();
        for kappa in [-1, 1, -2] {
            let sector = base.with_symmetry(kappa).unwrap();
            let val = solve_ccsd_valence(&cs, &cc, cs.lowest_valence_idx(kappa).unwrap(), &cfg);
            let root = sector.root(&val).unwrap();
            let got = sector.triples_with_core(&root, &core).unwrap();
            let want = sector.triples_magnetic_oracle(&root, &core).unwrap();
            let actual = [got.star, got.ground_direct, got.ground_relax, got.total];
            let expected = [want.star, want.ground_direct, want.ground_relax, want.total];
            let errs = std::array::from_fn::<_, 4, _>(|i| (actual[i] - expected[i]).abs());
            assert!(
                errs.iter().all(|&e| e < 1e-13),
                "l_max={l_max} kappa={kappa} actual={actual:?} expected={expected:?} errs={errs:?}"
            );
            assert!(want.star.abs() > 1e-12);
            assert!(want.ground_direct.abs() > 1e-12);
            assert!(want.ground_relax.abs() > 1e-12);
        }
    }
}

#[test]
fn test_spherical_ea_triples_matches_magnetic_with_sms() {
    use crate::dcb::all_order::solve_ccsd_valence;
    use crate::dcb::cc::ea::EaHamiltonian;
    use crate::dcb::cc::triples::CoreTriples;

    let (df, cs_bare, cc_bare, cfg) = super::ea::fixture(11, 23);
    let bare_totals: Vec<f64> = {
        let base_bare = EaHamiltonian::new(&cs_bare, &cc_bare, -1).unwrap();
        let core_bare = CoreTriples::new(base_bare.hbar.clone()).unwrap();
        [-1, 1, -2]
            .into_iter()
            .map(|kappa| {
                let sector_bare = base_bare.with_symmetry(kappa).unwrap();
                let val_bare = solve_ccsd_valence(
                    &cs_bare,
                    &cc_bare,
                    cs_bare.lowest_valence_idx(kappa).unwrap(),
                    &cfg,
                );
                let root_bare = sector_bare.root(&val_bare).unwrap();
                sector_bare.triples_with_core(&root_bare, &core_bare).unwrap().total
            })
            .collect()
    };
    let cs = cs_bare.with_sms(&df, 0.05).unwrap();
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.core.final_residual <= cfg.tol);
    let base = EaHamiltonian::new(&cs, &cc, -1).unwrap();
    let core = CoreTriples::new(base.hbar.clone()).unwrap();
    let mut shifted = false;
    for (kappa, bare_total) in [-1, 1, -2].into_iter().zip(bare_totals) {
        let sector = base.with_symmetry(kappa).unwrap();
        let val = solve_ccsd_valence(&cs, &cc, cs.lowest_valence_idx(kappa).unwrap(), &cfg);
        let root = sector.root(&val).unwrap();
        let got = sector.triples_with_core(&root, &core).unwrap();
        let want = sector.triples_magnetic_oracle(&root, &core).unwrap();
        let actual = [got.star, got.ground_direct, got.ground_relax, got.total];
        let expected = [want.star, want.ground_direct, want.ground_relax, want.total];
        let errs = std::array::from_fn::<_, 4, _>(|i| (actual[i] - expected[i]).abs());
        assert!(
            errs.iter().all(|&e| e < 1e-13),
            "SMS kappa={kappa} actual={actual:?} expected={expected:?} errs={errs:?}"
        );
        if (got.total - bare_total).abs() > 1e-8 {
            shifted = true;
        }
        eprintln!("SMS kappa={kappa} d_total={:+.3e} errs={errs:?}", got.total - bare_total);
    }
    assert!(shifted);
}
