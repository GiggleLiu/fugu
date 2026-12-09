//! Eliminate the summed vertices of one reduced exchange diagram by GEMM.
//! Each edge indexes the radial orbitals shared by its endpoints. Keep the
//! free vertices outside the contraction and gather the result at their
//! normalized basis coordinates.
use super::{Group, Output, Port};
use crate::linalg::{mat_to_col_vec, matmul};
use colmat::Mat;
use std::collections::BTreeMap;

struct Axis {
    orbitals: Vec<usize>,
}

struct Panel {
    axes: Vec<usize>,
    data: Vec<f64>,
}

fn volume(axes: &[usize], lines: &[Axis]) -> usize {
    axes.iter().map(|&e| lines[e].orbitals.len()).product()
}

fn strides(axes: &[usize], lines: &[Axis]) -> Vec<usize> {
    let mut size = 1;
    axes.iter()
        .map(|&e| {
            let s = size;
            size *= lines[e].orbitals.len();
            s
        })
        .collect()
}

impl Panel {
    fn from_group(group: &Group<'_>, axes: &[usize], lines: &[Axis]) -> Self {
        let stride = strides(axes, lines);
        let mut data = vec![0.; volume(axes, lines)];
        for r in &group.rows {
            let index = axes.iter().zip(&r.ids).zip(&stride).try_fold(0, |n, ((&e, id), s)| {
                Some(n + lines[e].orbitals.binary_search(id).ok()? * s)
            });
            if let Some(i) = index {
                data[i] += r.weight;
            }
        }
        Self { axes: axes.to_vec(), data }
    }

    // Offsets for a compound row or column in a permutation of the axes.
    fn offsets(&self, requested: &[usize], lines: &[Axis]) -> Vec<usize> {
        let strides = strides(&self.axes, lines);
        let mut offset = Vec::with_capacity(volume(requested, lines));
        offset.push(0);
        for e in requested {
            let step = strides[self.axes.iter().position(|a| a == e).unwrap()];
            let n = offset.len();
            for i in 1..lines[*e].orbitals.len() {
                for k in 0..n {
                    offset.push(offset[k] + i * step);
                }
            }
        }
        offset
    }

    fn matrix(&self, rows: &[usize], cols: &[usize], lines: &[Axis]) -> Mat<f64> {
        let r = self.offsets(rows, lines);
        let c = self.offsets(cols, lines);
        Mat::from_fn(r.len(), c.len(), |i, j| self.data[r[i] + c[j]])
    }

    fn contract(&self, b: &Self, lines: &[Axis]) -> Self {
        let (shared, mut a): (Vec<_>, Vec<_>) =
            self.axes.iter().copied().partition(|e| b.axes.contains(e));
        let cols: Vec<_> = b.axes.iter().copied().filter(|e| !self.axes.contains(e)).collect();
        let product = matmul(&self.matrix(&a, &shared, lines), &b.matrix(&shared, &cols, lines));
        a.extend(cols);
        Self { axes: a, data: mat_to_col_vec(&product) }
    }
}

#[derive(Clone)]
struct Gather {
    index: usize,
    weight: f64,
    shared: usize,
    // Five vertices with two free leave at most three independent components.
    offsets: [usize; 4],
}

fn gather(
    group: &Group<'_>,
    axes: &[usize],
    components: &[Panel],
    lines: &[Axis],
    shared: &[usize],
) -> Vec<Gather> {
    let common = strides(shared, lines);
    let mut layout = vec![(0, 0); axes.len()];
    let shared_slot = components.len();
    for (i, &e) in shared.iter().enumerate() {
        layout[axes.iter().position(|&v| v == e).unwrap()] = (shared_slot, common[i]);
    }
    for (k, c) in components.iter().enumerate() {
        for (&e, s) in c.axes.iter().zip(strides(&c.axes, lines)) {
            if let Some(slot) = axes.iter().position(|&v| v == e) {
                layout[slot] = (k, s);
            }
        }
    }
    group
        .rows
        .iter()
        .filter_map(|r| {
            let mut offsets = [0; 4];
            let mut key = 0;
            for ((&e, &id), &(k, s)) in axes.iter().zip(&r.ids).zip(&layout) {
                let i = lines[e].orbitals.binary_search(&id).ok()?;
                if k == shared_slot {
                    key += s * i;
                } else {
                    offsets[k] += s * i;
                }
            }
            Some(Gather { index: r.index, weight: r.weight, shared: key, offsets })
        })
        .collect()
}

pub(super) fn accumulate(groups: &[&Group], edges: &[(Port, Port)], factor: f64, out: &mut Output) {
    let p = out.primary;
    // With at most one non-scalar block, the cut is a scaled radial vector.
    let mut variable = groups.iter().enumerate().filter(|(_, g)| g.rows.len() > 1);
    let f = variable.next().map_or(p, |(f, _)| f);
    if variable.next().is_none() {
        let fixed = groups
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != f)
            .fold(factor, |w, (_, g)| w * g.rows[0].weight);
        for &row in &groups[f].rows {
            let entry = |i: usize| if i == f { row } else { groups[i].rows[0] };
            if edges.iter().all(|&((a, i), (b, j))| entry(a).ids[i] == entry(b).ids[j]) {
                let col = out.secondary.map_or(0, |s| entry(s).index);
                out.values[(entry(p).index - out.offsets[0], col - out.offsets[1])] +=
                    fixed * row.weight;
            }
        }
        return;
    }
    let mut axes: Vec<_> = groups.iter().map(|g| vec![usize::MAX; g.domains.len()]).collect();
    let lines: Vec<_> = edges
        .iter()
        .enumerate()
        .map(|(e, &((a, i), (b, j)))| {
            axes[a][i] = e;
            axes[b][j] = e;
            Axis {
                orbitals: groups[a].domains[i]
                    .intersection(&groups[b].domains[j])
                    .copied()
                    .collect(),
            }
        })
        .collect();
    if lines.iter().any(|l| l.orbitals.is_empty()) {
        return;
    }
    let mut work: Vec<_> = groups
        .iter()
        .enumerate()
        .filter(|&(f, _)| f != p && Some(f) != out.secondary)
        .map(|(f, g)| Panel::from_group(g, &axes[f], &lines))
        .collect();
    loop {
        // Minimize the size of the next cut, then the GEMM work. Leave
        // disconnected vertices separate instead of taking outer products.
        let mut best = None;
        for (i, a) in work.iter().enumerate() {
            for (j, b) in work.iter().enumerate().skip(i + 1) {
                if !a.axes.iter().any(|e| b.axes.contains(e)) {
                    continue;
                }
                let internal = a
                    .axes
                    .iter()
                    .filter(|e| b.axes.contains(e))
                    .map(|&e| lines[e].orbitals.len())
                    .product::<usize>();
                let size = (a.data.len() / internal) * (b.data.len() / internal);
                let cost = (size, size.saturating_mul(internal), i, j);
                if best.is_none_or(|c| cost < c) {
                    best = Some(cost);
                }
            }
        }
        let Some((_, _, i, j)) = best else {
            break;
        };
        let b = work.swap_remove(j);
        let a = work.swap_remove(i);
        work.push(a.contract(&b, &lines));
    }
    let shared = out.secondary.map_or_else(Vec::new, |s| {
        axes[p].iter().copied().filter(|e| axes[s].contains(e)).collect()
    });
    let rows = gather(groups[p], &axes[p], &work, &lines, &shared);
    if let Some(s) = out.secondary {
        let mut columns = BTreeMap::<usize, Vec<Gather>>::new();
        for c in gather(groups[s], &axes[s], &work, &lines, &shared) {
            columns.entry(c.shared).or_default().push(c);
        }
        for row in rows {
            if let Some(cols) = columns.get(&row.shared) {
                for col in cols {
                    let value = work
                        .iter()
                        .enumerate()
                        .fold(factor * row.weight * col.weight, |w, (i, c)| {
                            w * c.data[row.offsets[i] + col.offsets[i]]
                        });
                    out.values[(row.index - out.offsets[0], col.index - out.offsets[1])] += value;
                }
            }
        }
    } else {
        for row in rows {
            let value = work
                .iter()
                .enumerate()
                .fold(factor * row.weight, |w, (i, c)| w * c.data[row.offsets[i]]);
            out.values[(row.index, 0)] += value;
        }
    }
}
