//! Eliminate the summed vertices of one reduced exchange diagram by GEMM.
//! Each edge indexes the radial orbitals shared by its endpoints. Keep the
//! free vertices outside the contraction and gather the result at their
//! normalized basis coordinates.
use super::{Domain, Group, Output, Port};
use crate::linalg::{mat_to_col_vec, matmul};
use colmat::Mat;

#[derive(Default)]
struct Axis {
    first: usize,
    words: Vec<(u64, usize)>,
    len: usize,
}

impl Axis {
    fn intersect(&mut self, a: &Domain, b: &Domain) {
        let (first, words) = a.intersection(b);
        self.first = first;
        self.words.clear();
        self.len = 0;
        for word in words {
            self.words.push((word, self.len));
            self.len += word.count_ones() as usize;
        }
    }

    #[inline]
    fn index(&self, id: usize) -> Option<usize> {
        let &(word, start) = self.words.get((id / 64).checked_sub(self.first)?)?;
        let bit = 1u64 << (id % 64);
        (word & bit != 0).then(|| start + (word & (bit - 1)).count_ones() as usize)
    }
}

struct Panel {
    axes: Vec<usize>,
    data: Vec<f64>,
}

fn volume(axes: &[usize], lines: &[Axis]) -> usize {
    axes.iter().map(|&e| lines[e].len).product()
}

fn strides<'a>(axes: &'a [usize], lines: &'a [Axis]) -> impl Iterator<Item = usize> + 'a {
    let mut size = 1;
    axes.iter().map(move |&e| {
        let s = size;
        size *= lines[e].len;
        s
    })
}

impl Panel {
    fn from_group(group: &Group<'_>, axes: &[usize], lines: &[Axis]) -> Self {
        let mut stride = [0; 4];
        for (s, step) in stride.iter_mut().zip(strides(axes, lines)) {
            *s = step;
        }
        let mut data = vec![0.; volume(axes, lines)];
        for r in &group.rows {
            let index = axes
                .iter()
                .zip(&r.ids)
                .zip(stride)
                .try_fold(0, |n, ((&e, &id), s)| Some(n + lines[e].index(id)? * s));
            if let Some(i) = index {
                data[i] += r.weight;
            }
        }
        Self { axes: axes.to_vec(), data }
    }

    // Offsets for a compound row or column in a permutation of the axes.
    fn offsets(&self, requested: &[usize], lines: &[Axis]) -> Vec<usize> {
        let strides: Vec<_> = strides(&self.axes, lines).collect();
        let mut offset = Vec::with_capacity(volume(requested, lines));
        offset.push(0);
        for e in requested {
            let step = strides[self.axes.iter().position(|a| a == e).unwrap()];
            let n = offset.len();
            for i in 1..lines[*e].len {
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

struct Gather {
    index: usize,
    weight: f64,
    shared: usize,
    // Five vertices with two free leave at most three independent components.
    offsets: [usize; 4],
}

fn gather<'a>(
    group: &'a Group<'a>,
    axes: &'a [usize],
    components: &[Panel],
    lines: &'a [Axis],
    shared: &[usize],
) -> impl DoubleEndedIterator<Item = Gather> + 'a {
    let mut layout = [(0, 0); 4];
    let shared_slot = components.len();
    for (&e, s) in shared.iter().zip(strides(shared, lines)) {
        layout[axes.iter().position(|&v| v == e).unwrap()] = (shared_slot, s);
    }
    for (k, c) in components.iter().enumerate() {
        for (&e, s) in c.axes.iter().zip(strides(&c.axes, lines)) {
            if let Some(slot) = axes.iter().position(|&v| v == e) {
                layout[slot] = (k, s);
            }
        }
    }
    group.rows.iter().filter_map(move |r| {
        let mut offsets = [0; 4];
        let mut key = 0;
        for ((&e, &id), &(k, s)) in axes.iter().zip(&r.ids).zip(&layout) {
            let i = lines[e].index(id)?;
            if k == shared_slot {
                key += s * i;
            } else {
                offsets[k] += s * i;
            }
        }
        Some(Gather { index: r.index, weight: r.weight, shared: key, offsets })
    })
}

#[derive(Default)]
pub(super) struct Workspace {
    lines: [Axis; 10],
    // Flat bins indexed by the compound coordinate of the shared axes.
    heads: Vec<usize>,
    columns: Vec<(Gather, usize)>,
}

impl Workspace {
    pub(super) fn accumulate(
        &mut self,
        groups: &[&Group],
        edges: &[(Port, Port)],
        factor: f64,
        out: &mut Output,
    ) {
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
        let mut axes = [[usize::MAX; 4]; 5];
        let lines = &mut self.lines[..edges.len()];
        for (e, &((a, i), (b, j))) in edges.iter().enumerate() {
            axes[a][i] = e;
            axes[b][j] = e;
            lines[e].intersect(&groups[a].domains[i], &groups[b].domains[j]);
            if lines[e].len == 0 {
                return;
            }
        }
        let mut work: Vec<_> = groups
            .iter()
            .enumerate()
            .filter(|&(f, _)| f != p && Some(f) != out.secondary)
            .map(|(f, g)| Panel::from_group(g, &axes[f][..g.domains.len()], lines))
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
                        .map(|&e| lines[e].len)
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
            work.push(a.contract(&b, lines));
        }
        let row_axes = &axes[p][..groups[p].domains.len()];
        if let Some(s) = out.secondary {
            let col_axes = &axes[s][..groups[s].domains.len()];
            let mut shared = [0; 4];
            let mut n = 0;
            for &e in row_axes.iter().filter(|e| col_axes.contains(e)) {
                shared[n] = e;
                n += 1;
            }
            let shared = &shared[..n];
            self.heads.resize(volume(shared, lines), usize::MAX);
            self.heads.fill(usize::MAX);
            self.columns.clear();
            // Prepend in reverse so each bin preserves the vertex's row order.
            for col in gather(groups[s], col_axes, &work, lines, shared).rev() {
                let head = &mut self.heads[col.shared];
                self.columns.push((col, *head));
                *head = self.columns.len() - 1;
            }
            for row in gather(groups[p], row_axes, &work, lines, shared) {
                let mut index = self.heads[row.shared];
                while let Some((col, next)) = self.columns.get(index) {
                    let value = work
                        .iter()
                        .enumerate()
                        .fold(factor * row.weight * col.weight, |w, (i, c)| {
                            w * c.data[row.offsets[i] + col.offsets[i]]
                        });
                    out.values[(row.index - out.offsets[0], col.index - out.offsets[1])] += value;
                    index = *next;
                }
            }
        } else {
            for row in gather(groups[p], row_axes, &work, lines, &[]) {
                let value = work
                    .iter()
                    .enumerate()
                    .fold(factor * row.weight, |w, (i, c)| w * c.data[row.offsets[i]]);
                out.values[(row.index, 0)] += value;
            }
        }
    }
}
