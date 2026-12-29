//! Radial contractions of ⟨L|H̄ Q(X R)⟩. The free coordinate can be an
//! attached-state bra, a core excitation, or an attached-state ket. Rows of
//! the interaction contain at most four radial orbitals.

mod diagrams;
mod quadruples;
pub(super) mod replace;

use super::field_products::{core_rows, ea_rows, scalar_rows};
use super::panels::{self, group, Group, Row, Shape, Tree};
use super::{longitudinal, EaHamiltonian};
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::sector_2p2h::Sector;
use crate::dcb::cc::tensor::{hat, pair_norm};
use crate::linalg::matvec;
use colmat::{Col, Mat};
use diagrams::{Diagram, Vertex};
use std::{collections::HashMap, sync::Arc};

type Rows = [Vec<Row>; 2];

/// The F and G rows are independent of attachment symmetry and frequency.
pub(in crate::dcb::cc) struct EaHRows {
    scalar: Rows,
    // vv-o and oo-v substitutions, respectively, with the incoming radial
    // orbital on the last axis of each vertex.
    mixed: Rows,
    diagrams: Vec<Diagram>,
    quad_cache: Option<quadruples::QuadCache>,
    mixed_cache: Option<replace::MixedCache>,
}

impl EaHRows {
    pub(in crate::dcb::cc) fn new(h: &RadialHBar<'_>) -> Self {
        let cs = h.cs;
        let capacity =
            |ids: &[usize]| ids.iter().map(|&p| (2. * cs.orbs[p].j + 1.) as usize).sum::<usize>();
        // n holes require n+1 particles in the attached sector.
        let max_holes =
            capacity(&cs.core_indices).min(capacity(&cs.virt_indices).saturating_sub(1));
        let diagrams = diagrams::diagrams(max_holes);
        let mixed = if diagrams.is_empty() {
            Default::default()
        } else {
            [mixed_rows(h, false), mixed_rows(h, true)]
        };
        let mixed_cache = (!diagrams.is_empty()).then(|| replace::MixedCache::new(h));
        let scalar = scalar_rows(h);
        let quad_diag = Diagram { vertex: Vertex::Scalar(1), left: 1, field: 1, right: 1 };
        let quad_cache =
            diagrams.contains(&quad_diag).then(|| quadruples::QuadCache::new(h, &scalar[1]));
        Self { scalar, mixed, diagrams, quad_cache, mixed_cache }
    }
}

fn mixed_rows(h: &RadialHBar<'_>, hole: bool) -> Vec<Row> {
    let cs = h.cs;
    let (same, other) = if hole {
        (&cs.core_indices, &cs.virt_indices)
    } else {
        (&cs.virt_indices, &cs.core_indices)
    };
    let leaf = |p: usize| Shape::orbital(cs.orbs[p].kappa, cs.orbs[p].is_core);
    let build = |incoming: &[usize]| {
        let mut rows = Vec::new();
        let mut shapes = HashMap::new();
        for &d in incoming {
            let jd = cs.orbs[d].j;
            for (start, &a) in same.iter().enumerate() {
                for &b in &same[start..] {
                    let (ja, jb) = (cs.orbs[a].j, cs.orbs[b].j);
                    for &i in other {
                        if !(cs.orbs[a].l + cs.orbs[b].l + cs.orbs[i].l + cs.orbs[d].l)
                            .is_multiple_of(2)
                        {
                            continue;
                        }
                        let ji = cs.orbs[i].j;
                        let low = (ja - jb).abs().max((jd - ji).abs()) as usize;
                        let high = (ja + jb).min(jd + ji) as usize;
                        for p in (low..=high).filter(|p| a != b || p.is_multiple_of(2)) {
                            let g = match (hole, p > cs.k_max) {
                                (true, false) => h.mixed.g_hh_vo(p, a, b, i, d),
                                (true, true) => h.ladders.g(p, a, b, i, d),
                                (false, false) => -h.mixed.g_ov_vv(p, i, d, a, b),
                                (false, true) => -h.ladders.g(p, i, d, a, b),
                            };
                            if g == 0. {
                                continue;
                            }
                            let key = ([a, b, i, d].map(|q| cs.orbs[q].kappa), p);
                            let angular = shapes.entry(key).or_insert_with(|| {
                                let pair = Shape::pair(leaf(a), leaf(b), 2 * p as i32);
                                Shape::pair(pair, leaf(i), (2. * jd) as i32)
                            });
                            rows.push(Row {
                                ids: [a, b, i, d],
                                angular: angular.clone(),
                                weight: hat(p as f64) / hat(jd) * pair_norm(a, b) * g,
                                index: rows.len(),
                            });
                        }
                    }
                }
            }
        }
        rows
    };
    // Partition the incoming radial index. Concatenation preserves the same
    // vertex order for every Rayon pool size and on the serial wasm path.
    let chunk = same.len().div_ceil(4).max(1);
    #[cfg(not(target_arch = "wasm32"))]
    let batches: Vec<_> = {
        use rayon::prelude::*;
        same.par_chunks(chunk).map(build).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let batches: Vec<_> = same.chunks(chunk).map(build).collect();
    let mut rows = Vec::with_capacity(batches.iter().map(Vec::len).sum());
    for mut batch in batches {
        for row in &mut batch {
            row.index += rows.len();
        }
        rows.append(&mut batch);
    }
    rows
}

fn weighted(rows: &Rows, amplitudes: &[f64]) -> Rows {
    rows.each_ref().map(|part| {
        part.iter()
            .filter(|r| amplitudes[r.index] != 0.)
            .map(|r| {
                let mut row = r.clone();
                row.weight *= amplitudes[r.index];
                row
            })
            .collect()
    })
}

const LEFT: usize = 0;
const FIELD: usize = 1;
const RIGHT: usize = 2;
const H: usize = 3;

/// Cached sparse `core_rows(core, x)` representation for `EaHProduct::apply_drive_direct`.
pub(in crate::dcb::cc) struct CoreFieldRows([Vec<Row>; 2]);

impl CoreFieldRows {
    pub(in crate::dcb::cc) fn new(core: &Sector<'_>, x: &[f64]) -> Self {
        Self(core_rows(core, x))
    }
}

pub(in crate::dcb::cc) struct EaHProduct {
    h: Arc<EaHRows>,
    left: Rows,
    core: Rows,
    ket: Rows,
    fixed_ket: bool,
    dims: [usize; 3],
    out: i32,
    component: f64,
}

impl EaHProduct {
    #[cfg(test)]
    pub(super) fn new(
        bra: &EaHamiltonian<'_>,
        core: &Sector<'_>,
        ket: &EaHamiltonian<'_>,
        right: &[f64],
    ) -> Self {
        Self::with_rows(bra, core, ket, right, Arc::new(EaHRows::new(&bra.hbar)))
    }

    pub(in crate::dcb::cc) fn with_rows(
        bra: &EaHamiltonian<'_>,
        core: &Sector<'_>,
        ket: &EaHamiltonian<'_>,
        right: &[f64],
        h: Arc<EaHRows>,
    ) -> Self {
        debug_assert_eq!(bra.hbar.key, core.hbar.key);
        debug_assert_eq!(bra.hbar.key, ket.hbar.key);
        let dims = [bra.dimension(), core.basis.diagonal.len(), ket.dimension()];
        let left = ea_rows(bra, &vec![1.; dims[LEFT]]);
        let field = core_rows(core, &vec![1.; dims[FIELD]]);
        let ket_rows = if right.is_empty() {
            ea_rows(ket, &vec![1.; dims[RIGHT]])
        } else {
            ea_rows(ket, right)
        };
        let out = 2 * bra.kappa.abs() - 1;
        let component = longitudinal(2 * core.basis.k as i32, 2 * ket.kappa.abs() - 1, out);
        Self {
            h,
            left,
            core: field,
            fixed_ket: !right.is_empty(),
            ket: ket_rows,
            dims,
            out,
            component,
        }
    }

    /// Bind the free radial indices according to each exterior diagram.
    fn terms(
        &self,
        left: &Rows,
        field: &Rows,
        right: &Rows,
        mut visit: impl FnMut([&[Group]; 4], Diagram, &Tree, &Tree),
    ) {
        if self.component == 0. {
            return;
        }
        let ket = Tree::pair(Tree::factor(FIELD), Tree::factor(RIGHT), self.out);
        fn grouped(parts: &Rows) -> [Vec<Group<'_>>; 2] {
            parts.each_ref().map(|r| group(r))
        }
        let left = grouped(left);
        let field = grouped(field);
        let right = grouped(right);
        let scalar = grouped(&self.h.scalar);
        let mixed = grouped(&self.h.mixed);
        for &d in &self.h.diagrams {
            let (bra, vertex) = match d.vertex {
                Vertex::Scalar(k) => {
                    (Tree::pair(Tree::factor(H), Tree::factor(LEFT), self.out), &scalar[k])
                }
                Vertex::Replace(slot) => {
                    (Tree::replace(LEFT, slot, H), &mixed[usize::from(slot == 2)])
                }
            };
            let factors =
                [&left[d.left][..], &field[d.field][..], &right[d.right][..], &vertex[..]];
            if factors.iter().all(|f| !f.is_empty()) {
                visit(factors, d, &bra, &ket);
            }
        }
    }

    pub(in crate::dcb::cc) fn gradient(&self, left: &[f64]) -> Vec<f64> {
        assert_eq!(left.len(), self.dims[LEFT]);
        assert!(self.fixed_ket || self.dims[RIGHT] == 0);
        let bra = weighted(&self.left, left);
        self.vector(&bra, &self.core, FIELD)
    }

    /// Stream `⟨L_i|H̄ Q(X_α R)⟩` for a single field vector without allocating a dense map.
    pub(in crate::dcb::cc) fn apply_drive(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.dims[FIELD]);
        assert!(self.fixed_ket || self.dims[RIGHT] == 0);
        self.vector(&self.left, &weighted(&self.core, x), LEFT)
    }

    /// Stream `⟨L_i|H̄ Q(X_α R)⟩` without building or cloning unweighted `core_rows(core, 1)`.
    pub(in crate::dcb::cc) fn apply_drive_direct(
        bra: &EaHamiltonian<'_>,
        core: &Sector<'_>,
        ket: &EaHamiltonian<'_>,
        right: &[f64],
        x: &[f64],
        pre_x_rows: Option<&CoreFieldRows>,
        h: Arc<EaHRows>,
    ) -> Vec<f64> {
        debug_assert_eq!(bra.hbar.key, core.hbar.key);
        debug_assert_eq!(bra.hbar.key, ket.hbar.key);
        let out_dim = bra.dimension();
        let out_j2 = 2 * bra.kappa.abs() - 1;
        let component = longitudinal(2 * core.basis.k as i32, 2 * ket.kappa.abs() - 1, out_j2);
        let mut result = vec![0.; out_dim];
        if component == 0. || out_dim == 0 {
            return result;
        }
        assert_eq!(x.len(), core.basis.diagonal.len());
        assert_eq!(right.len(), ket.dimension());
        let prof = crate::dcb::cc::sdt::sdt_prof();
        let t_start = prof.then(std::time::Instant::now);
        let left = ea_rows(bra, &vec![1.; out_dim]);
        let ket_rows = ea_rows(ket, right);
        let owned_field;
        let field: &Rows = match pre_x_rows {
            Some(pre) => &pre.0,
            None => {
                owned_field = core_rows(core, x);
                &owned_field
            }
        };
        let t_rows = prof.then(std::time::Instant::now);
        let (contribs, grp_ms, diag_ms) = Self::eval_vector_parts(
            &h,
            &left,
            field,
            &ket_rows,
            core.basis.k,
            out_j2,
            LEFT,
            out_dim,
            prof,
        );
        for values in contribs {
            for (y, v) in result.iter_mut().zip(values) {
                *y += component * v;
            }
        }
        if let (Some(ts), Some(tr)) = (t_start, t_rows) {
            let total_ms = ts.elapsed().as_secs_f64() * 1e3;
            if total_ms > 100.0 {
                eprintln!(
                    "[sdt-prof] t0_sub rows={:.1} grp={grp_ms:.1} quad={:.1} vp1={:.1} vh1={:.1} vp2={:.1} vh2={:.1} sc={:.1} total={total_ms:.1}",
                    tr.duration_since(ts).as_secs_f64() * 1e3,
                    diag_ms[0],
                    diag_ms[1],
                    diag_ms[2],
                    diag_ms[3],
                    diag_ms[4],
                    diag_ms[5],
                );
            }
        }
        result
    }

    /// Stream `⟨L|H̄ Q(X_α R_i)⟩` for a fixed bra and single field vector without allocating a dense map.
    pub(in crate::dcb::cc) fn apply_ket(&self, left: &[f64], x: &[f64]) -> Vec<f64> {
        assert_eq!(left.len(), self.dims[LEFT]);
        assert_eq!(x.len(), self.dims[FIELD]);
        assert!(!self.fixed_ket);
        let bra = weighted(&self.left, left);
        self.vector(&bra, &weighted(&self.core, x), RIGHT)
    }

    fn vector(&self, left: &Rows, field: &Rows, out: usize) -> Vec<f64> {
        let mut result = vec![0.; self.dims[out]];
        if self.component == 0. {
            return result;
        }
        let k_val = (self.out as usize) / 2;
        let _ = k_val;
        // Extract tensor rank `K` from `core` (or `self.core` rows).
        let rank_k = self.core[0]
            .first()
            .map(|r| match r.angular {
                Shape::Coupled(_, j2) => (j2 / 2) as usize,
                _ => 0,
            })
            .or_else(|| {
                self.core[1].first().map(|r| match r.angular {
                    Shape::Coupled(_, j2) => (j2 / 2) as usize,
                    _ => 0,
                })
            })
            .unwrap_or(0);
        let (contribs, _, _) = Self::eval_vector_parts(
            &self.h,
            left,
            field,
            &self.ket,
            rank_k,
            self.out,
            out,
            result.len(),
            false,
        );
        for values in contribs {
            for (y, v) in result.iter_mut().zip(values) {
                *y += self.component * v;
            }
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_vector_parts(
        h: &EaHRows,
        left: &Rows,
        field: &Rows,
        ket: &Rows,
        rank_k: usize,
        out_j2: i32,
        out: usize,
        out_len: usize,
        prof: bool,
    ) -> (Vec<Vec<f64>>, f64, [f64; 6]) {
        let ket_tree = Tree::pair(Tree::factor(FIELD), Tree::factor(RIGHT), out_j2);
        let t_grp = prof.then(std::time::Instant::now);
        let mut need_sc = [false; 2];
        let mut need_l = [false; 2];
        let mut need_f = [false; 2];
        let mut need_r = [false; 2];
        for d in &h.diagrams {
            if left[d.left].is_empty() || field[d.field].is_empty() || ket[d.right].is_empty() {
                continue;
            }
            if let Vertex::Scalar(k) = d.vertex {
                if !(k == 1 && d.left == 1 && d.field == 1 && d.right == 1) {
                    need_sc[k] = true;
                    need_l[d.left] = true;
                    need_f[d.field] = true;
                    need_r[d.right] = true;
                }
            }
        }
        let scalar_groups: [Vec<Group<'_>>; 2] =
            std::array::from_fn(|i| if need_sc[i] { group(&h.scalar[i]) } else { Vec::new() });
        let left_groups: [Vec<Group<'_>>; 2] =
            std::array::from_fn(|i| if need_l[i] { group(&left[i]) } else { Vec::new() });
        let field_groups: [Vec<Group<'_>>; 2] =
            std::array::from_fn(|i| if need_f[i] { group(&field[i]) } else { Vec::new() });
        let right_groups: [Vec<Group<'_>>; 2] =
            std::array::from_fn(|i| if need_r[i] { group(&ket[i]) } else { Vec::new() });
        let grp_ms = t_grp.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        let eval_diag = |d: &Diagram| -> Option<(usize, f64, Vec<f64>)> {
            if left[d.left].is_empty() || field[d.field].is_empty() || ket[d.right].is_empty() {
                return None;
            }
            let t0 = prof.then(std::time::Instant::now);
            let (bucket, values) = timed!(
                format_args!("ham panel {d:?}"),
                match d.vertex {
                    Vertex::Scalar(1) if d.left == 1 && d.field == 1 && d.right == 1 => (
                        0usize,
                        quadruples::apply(
                            [&left[1], &field[1], &ket[1], &h.scalar[1]],
                            out,
                            out_len,
                            h.quad_cache.as_ref(),
                        ),
                    ),
                    Vertex::Replace(0) => {
                        let mc = h.mixed_cache.as_ref()?;
                        let b = if d.field == 0 { 1usize } else { 3usize };
                        (
                            b,
                            replace::apply_vp(
                                mc,
                                &left[d.left],
                                &field[d.field],
                                &ket[d.right],
                                d.field,
                                rank_k,
                                out,
                                out_len,
                            ),
                        )
                    }
                    Vertex::Replace(1) => return None,
                    Vertex::Replace(2) => {
                        let mc = h.mixed_cache.as_ref()?;
                        let b = if d.field == 0 { 2usize } else { 4usize };
                        (
                            b,
                            replace::apply_vh(
                                mc,
                                &left[d.left],
                                &field[d.field],
                                &ket[d.right],
                                d.field,
                                rank_k,
                                out,
                                out_len,
                            ),
                        )
                    }
                    Vertex::Scalar(k) => {
                        let sc = &scalar_groups[k];
                        if sc.is_empty() {
                            return None;
                        }
                        let bra_tree = Tree::pair(Tree::factor(H), Tree::factor(LEFT), out_j2);
                        let factors = [
                            &left_groups[d.left][..],
                            &field_groups[d.field][..],
                            &right_groups[d.right][..],
                            &sc[..],
                        ];
                        (
                            5usize,
                            panels::contract_groups(&factors, &bra_tree, &ket_tree, out, out_len),
                        )
                    }
                    Vertex::Replace(_) => unreachable!(),
                }
            );
            let ms = t0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
            Some((bucket, ms, values))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let raw: Vec<(usize, f64, Vec<f64>)> = {
            use rayon::prelude::*;
            let (heavy, light): (Vec<_>, Vec<_>) = h
                .diagrams
                .iter()
                .partition(|d| matches!(d.vertex, Vertex::Replace(_) | Vertex::Scalar(1)));
            let mut out_raw: Vec<(usize, f64, Vec<f64>)> =
                light.into_par_iter().filter_map(eval_diag).collect();
            // Cap concurrent memory-intensive diagrams (`Replace`, quadruples) at 2 regardless of core count.
            for pair in heavy.chunks(2) {
                match pair {
                    [a, b] => {
                        let (ra, rb) = rayon::join(|| eval_diag(a), || eval_diag(b));
                        if let Some(v) = ra {
                            out_raw.push(v);
                        }
                        if let Some(v) = rb {
                            out_raw.push(v);
                        }
                    }
                    [a] => {
                        if let Some(v) = eval_diag(a) {
                            out_raw.push(v);
                        }
                    }
                    _ => unreachable!(),
                }
            }
            out_raw
        };
        #[cfg(target_arch = "wasm32")]
        let raw: Vec<(usize, f64, Vec<f64>)> = h.diagrams.iter().filter_map(eval_diag).collect();
        let mut diag_ms = [0.0; 6];
        let mut contribs = Vec::with_capacity(raw.len());
        for (b, ms, v) in raw {
            diag_ms[b] += ms;
            contribs.push(v);
        }
        (contribs, grp_ms, diag_ms)
    }

    #[cfg(test)]
    pub(super) fn vector_replace_only(
        &self,
        left_amps: &[f64],
        field_amps: &[f64],
        out: usize,
        is_vh: bool,
        field_order: usize,
    ) -> Vec<f64> {
        let left = weighted(&self.left, left_amps);
        let field = weighted(&self.core, field_amps);
        let mc = self.h.mixed_cache.as_ref().expect("mixed_cache present");
        let rank_k = self.core[0]
            .first()
            .map(|r| match r.angular {
                Shape::Coupled(_, j2) => (j2 / 2) as usize,
                _ => 0,
            })
            .or_else(|| {
                self.core[1].first().map(|r| match r.angular {
                    Shape::Coupled(_, j2) => (j2 / 2) as usize,
                    _ => 0,
                })
            })
            .unwrap_or(0);
        if is_vh {
            replace::apply_vh(
                mc,
                &left[1],
                &field[field_order],
                &self.ket[1 - field_order],
                field_order,
                rank_k,
                out,
                self.dims[out],
            )
        } else {
            replace::apply_vp(
                mc,
                &left[1],
                &field[field_order],
                &self.ket[1 - field_order],
                field_order,
                rank_k,
                out,
                self.dims[out],
            )
        }
    }

    #[cfg(test)]
    pub(super) fn vector_panels_replace_only(
        &self,
        left_amps: &[f64],
        field_amps: &[f64],
        out: usize,
        is_vh: bool,
        field_order: usize,
    ) -> Vec<f64> {
        let left = weighted(&self.left, left_amps);
        let field = weighted(&self.core, field_amps);
        let mut result = vec![0.; self.dims[out]];
        self.terms(&left, &field, &self.ket, |groups, d, b, k| {
            if let Vertex::Replace(slot) = d.vertex {
                if d.field == field_order && ((is_vh && slot == 2) || (!is_vh && slot < 2)) {
                    let vals = panels::contract_groups(&groups, b, k, out, result.len());
                    for (y, v) in result.iter_mut().zip(vals) {
                        *y += v;
                    }
                }
            }
        });
        result
    }

    /// ⟨L_i|H̄ Q(X_α R)⟩, reusable for either signed field at each frequency.
    pub(in crate::dcb::cc) fn into_drive(self) -> LinearMap {
        assert!(self.fixed_ket || self.dims[RIGHT] == 0);
        self.into_map(LEFT)
    }

    /// ⟨L|H̄ Q(X_α R_i)⟩ for a fixed bra. This orientation multiplies a
    /// driven attachment ket in the mixed derivative of the total energy.
    pub(in crate::dcb::cc) fn into_ket(mut self, left: &[f64]) -> LinearMap {
        assert_eq!(left.len(), self.dims[LEFT]);
        assert!(!self.fixed_ket);
        self.left = weighted(&self.left, left);
        self.into_map(RIGHT)
    }

    fn into_map(self, ea: usize) -> LinearMap {
        let dims = [self.dims[ea], self.dims[FIELD]];
        // Native frequency scans retain up to 32 MiB per orientation.
        // Keep the smaller working set in a wasm linear memory.
        let cache_bytes = if cfg!(target_arch = "wasm32") { 8 << 20 } else { 32 << 20 };
        #[cfg(any(test, feature = "benchmark-timing"))]
        if std::env::var_os("FUGU_EA_TIMING").is_some() {
            eprintln!("EA_MAP {dims:?} cap_bytes={cache_bytes}");
        }
        // For larger bases, bind X first and contract directly to the EA row.
        if dims[0].saturating_mul(dims[1]) > cache_bytes / size_of::<f64>() {
            return LinearMap::Streaming(Box::new(self), ea);
        }
        let quad_diag = Diagram { vertex: Vertex::Scalar(1), left: 1, field: 1, right: 1 };
        let mut has_quad = false;
        let mut matrix = Mat::zeros(dims[0], dims[1]);
        self.terms(&self.left, &self.core, &self.ket, |groups, d, b, k| {
            if d == quad_diag {
                has_quad = true;
                return;
            }
            let rows = [&self.left[d.left], &self.core[d.field], &self.ket[d.right]];
            // A diagram occupies a rectangle of singles or doubles on each
            // open axis. Allocate and reduce only its active rectangle.
            let outputs = [ea, FIELD];
            let offsets = outputs.map(|f| rows[f].first().unwrap().index);
            let shape = outputs.map(|f| rows[f].last().unwrap().index - rows[f][0].index + 1);
            let contribution = panels::contract_block(&groups, b, k, outputs, offsets, shape);
            let mut block =
                matrix.as_mut().submatrix_mut(offsets[0], offsets[1], shape[0], shape[1]);
            block += contribution * colmat::Scale(self.component);
        });
        let quad = has_quad.then(|| {
            Box::new(quadruples::QuadrupleMap::new(
                self.left,
                self.core,
                self.ket,
                self.h.clone(),
                ea,
                dims[0],
                self.component,
            ))
        });
        LinearMap::Dense(matrix, quad)
    }
}

pub(in crate::dcb::cc) enum LinearMap {
    Dense(Mat<f64>, Option<Box<quadruples::QuadrupleMap>>),
    Streaming(Box<EaHProduct>, usize),
}

impl LinearMap {
    pub(in crate::dcb::cc) fn apply(&self, x: &[f64]) -> Vec<f64> {
        match self {
            Self::Dense(m, quad) => {
                assert_eq!(m.ncols(), x.len());
                let mut out: Vec<f64> =
                    matvec(m, &Col::from_fn(x.len(), |i| x[i])).iter().copied().collect();
                if let Some(q) = quad {
                    q.apply(x, &mut out);
                }
                out
            }
            Self::Streaming(p, ea) => {
                assert_eq!(p.dims[FIELD], x.len());
                p.vector(&p.left, &weighted(&p.core, x), *ea)
            }
        }
    }
}
