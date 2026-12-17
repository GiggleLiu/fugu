//! Reduced tensor contractions for the attachment derivatives. A diagram
//! fixes the routing of its particle and hole lines between angular blocks.
//! Only the small input vertices carry radial indices. Each internal radial
//! cut sums the common indices of two vertices in a matrix product.
mod angular;
mod radial;

use angular::{Recoupler, Spin};
use colmat::Mat;
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Shape {
    Orbital(i32, bool),
    Coupled(Arc<(Shape, Shape)>, i32),
}

impl Shape {
    pub(super) fn orbital(kappa: i32, hole: bool) -> Self {
        Self::Orbital(kappa, hole)
    }
    pub(super) fn pair(a: Self, b: Self, rank: i32) -> Self {
        Self::Coupled(Arc::new((a, b)), rank)
    }
    fn leaves(&self, keys: &mut Vec<Shell>) {
        match self {
            Self::Orbital(k, h) => keys.push((*k, *h)),
            Self::Coupled(pair, _) => {
                pair.0.leaves(keys);
                pair.1.leaves(keys);
            }
        }
    }
    fn antisymmetric_pairs(&self, start: usize, pairs: &mut Vec<(usize, usize)>) -> usize {
        match self {
            Self::Orbital(_, _) => start + 1,
            Self::Coupled(children, j) => {
                if matches!((&children.0,&children.1),(Self::Orbital(a,x),Self::Orbital(b,y)) if a==b && x==y)
                    && j % 4 == 0
                {
                    pairs.push((start, start + 1));
                }
                let next = children.0.antisymmetric_pairs(start, pairs);
                children.1.antisymmetric_pairs(next, pairs)
            }
        }
    }
    fn spin(&self, r: &mut Recoupler, visit: &mut impl FnMut(&mut Recoupler, i32) -> Spin) -> Spin {
        match self {
            Self::Orbital(k, _) => visit(r, 2 * k.abs() - 1),
            Self::Coupled(pair, j) => {
                let a = pair.0.spin(r, visit);
                let b = pair.1.spin(r, visit);
                r.couple(a, b, *j)
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct Row {
    pub(super) ids: [usize; 4],
    pub(super) angular: Shape,
    pub(super) weight: f64,
    pub(super) index: usize,
}

// A reduced vertex carries at most four radial labels. Keep short vertices
// inline too, since a large mixed vertex contains millions of these rows.
pub(super) fn radial_ids<const N: usize>(ids: [usize; N]) -> [usize; 4] {
    let mut slots = [usize::MAX; 4];
    slots[..N].copy_from_slice(&ids);
    slots
}

pub(super) enum Tree {
    Factor(usize),
    Pair(Box<(Tree, Tree)>, i32),
    Replace(usize, usize, usize),
}

impl Tree {
    pub(super) fn factor(f: usize) -> Self {
        Self::Factor(f)
    }
    pub(super) fn pair(a: Self, b: Self, j: i32) -> Self {
        Self::Pair(Box::new((a, b)), j)
    }
    pub(super) fn replace(f: usize, slot: usize, v: usize) -> Self {
        Self::Replace(f, slot, v)
    }
    fn factors(&self, fs: &mut Vec<usize>) {
        match self {
            Self::Factor(f) => fs.push(*f),
            Self::Pair(p, _) => {
                p.0.factors(fs);
                p.1.factors(fs);
            }
            Self::Replace(f, _, v) => {
                fs.push(*f);
                fs.push(*v);
            }
        }
    }
    fn layout(&self, groups: &[&[Group]], ports: &mut Vec<Port>, internal: &mut Vec<(Port, Port)>) {
        let size = |f: usize| groups[f][0].shells.len();
        match self {
            Self::Factor(f) => ports.extend((0..size(*f)).map(|s| (*f, s))),
            Self::Pair(p, _) => {
                p.0.layout(groups, ports, internal);
                p.1.layout(groups, ports, internal);
            }
            Self::Replace(f, slot, v) => {
                for s in 0..size(*f) {
                    if s == *slot {
                        ports.extend((0..size(*v)).map(|i| (*v, i)));
                        internal.push(((*f, s), (*v, size(*v))));
                    } else {
                        ports.push((*f, s));
                    }
                }
            }
        }
    }
    fn spin(
        &self,
        r: &mut Recoupler,
        blocks: &[&Group],
        labels: &mut impl Iterator<Item = usize>,
    ) -> Spin {
        match self {
            Self::Factor(f) => {
                blocks[*f].shape.spin(r, &mut |r, j| r.line(labels.next().unwrap(), j))
            }
            Self::Pair(p, j) => {
                let a = p.0.spin(r, blocks, labels);
                let b = p.1.spin(r, blocks, labels);
                r.couple(a, b, *j)
            }
            Self::Replace(f, slot, v) => {
                let mut i = 0;
                blocks[*f].shape.spin(r, &mut |r, j| {
                    i += 1;
                    if i == slot + 1 {
                        blocks[*v].shape.spin(r, &mut |r, k| r.line(labels.next().unwrap(), k))
                    } else {
                        r.line(labels.next().unwrap(), j)
                    }
                })
            }
        }
    }
}

type Port = (usize, usize);
type Shell = (i32, bool);

// Orbital ids are shared across vertices. Keep only the occupied range of
// words, so groups at high orbital ids cost the same as low-lying groups.
#[derive(Clone, Default)]
struct Domain {
    first: usize,
    words: Vec<u64>,
}

impl Domain {
    fn insert(&mut self, id: usize) {
        self.insert_word(id / 64, 1 << (id % 64));
    }

    fn insert_word(&mut self, index: usize, bits: u64) {
        if self.words.is_empty() {
            self.first = index;
        } else if index < self.first {
            let shift = self.first - index;
            let old_len = self.words.len();
            self.words.resize(old_len + shift, 0);
            self.words.copy_within(..old_len, shift);
            self.words[..shift].fill(0);
            self.first = index;
        }
        let index = index - self.first;
        if index >= self.words.len() {
            self.words.resize(index + 1, 0);
        }
        self.words[index] |= bits;
    }

    fn intersection<'a>(&'a self, other: &'a Self) -> (usize, impl Iterator<Item = u64> + 'a) {
        let first = self.first.max(other.first);
        let a = self.words.get(first - self.first..).unwrap_or_default();
        let b = other.words.get(first - other.first..).unwrap_or_default();
        (first, a.iter().zip(b).map(|(a, b)| a & b))
    }

    fn intersects(&self, other: &Self) -> bool {
        self.intersection(other).1.any(|word| word != 0)
    }

    fn union_with(&mut self, other: &Self) {
        for (i, &word) in other.words.iter().enumerate() {
            self.insert_word(other.first + i, word);
        }
    }

    fn len(&self) -> usize {
        self.words.iter().map(|word| word.count_ones() as usize).sum()
    }
}

pub(super) struct Group<'a> {
    shape: &'a Shape,
    shells: Vec<Shell>,
    rows: Vec<&'a Row>,
    // The last slot of a substitution vertex is the incoming orbital.
    domains: Vec<Domain>,
    twins: Vec<(usize, usize)>,
}

pub(super) fn group(rows: &[Row]) -> Vec<Group<'_>> {
    let mut blocks = BTreeMap::new();
    for row in rows.iter().filter(|r| r.weight != 0.) {
        let b = blocks.entry(&row.angular).or_insert_with(|| {
            let mut shells = Vec::new();
            row.angular.leaves(&mut shells);
            Group {
                shape: &row.angular,
                shells,
                rows: vec![],
                twins: Vec::new(),
                domains: vec![
                    Domain::default();
                    row.ids.iter().take_while(|&&p| p != usize::MAX).count()
                ],
            }
        });
        for (d, &i) in b.domains.iter_mut().zip(&row.ids) {
            d.insert(i);
        }
        b.rows.push(row);
    }
    blocks
        .into_values()
        .map(|mut g| {
            g.shape.antisymmetric_pairs(0, &mut g.twins);
            g.twins.retain(|&(i, j)| g.rows.iter().all(|r| r.ids[i] == r.ids[j]));
            g
        })
        .collect()
}

struct Side {
    factors: Vec<usize>,
    ports: Vec<Port>,
    // All choices here are angular channels, independent of radial dimension.
    choices: BTreeMap<Vec<Shell>, Vec<Vec<usize>>>,
}
impl Side {
    fn new(
        tree: &Tree,
        groups: &[&[Group]],
        capacity: &BTreeMap<Shell, usize>,
        ordered: bool,
        order: Option<&[usize]>,
        links: &mut Vec<(Port, Port)>,
    ) -> Self {
        let mut side = Self { factors: Vec::new(), ports: Vec::new(), choices: BTreeMap::new() };
        tree.factors(&mut side.factors);
        let start = links.len();
        tree.layout(groups, &mut side.ports, links);
        let mut choices = vec![0; groups.len()];
        let mut index = vec![0; side.factors.len()];
        loop {
            for (&f, &i) in side.factors.iter().zip(&index) {
                choices[f] = i;
            }
            // An incoming line and its replacement have the same j and
            // radial orbital. Domain intersection also tests parity.
            if links[start..].iter().all(|&((a, s), (b, t))| {
                groups[a][choices[a]].domains[s].intersects(&groups[b][choices[b]].domains[t])
            }) {
                let mut key: Vec<_> =
                    side.ports.iter().map(|&(f, s)| groups[f][choices[f]].shells[s]).collect();
                let mut sorted = key.clone();
                sorted.sort_unstable();
                if sorted.chunk_by(|a, b| a == b).all(|run| run.len() <= capacity[&run[0]]) {
                    if let Some(order) = order {
                        for (&i, &shell) in order.iter().zip(&key) {
                            sorted[i] = shell;
                        }
                        key = sorted;
                    } else if !ordered {
                        key = sorted;
                    }
                    side.choices.entry(key).or_default().push(index.clone());
                }
            }
            let mut carry = true;
            for (i, &f) in index.iter_mut().zip(&side.factors) {
                *i += 1;
                if *i < groups[f].len() {
                    carry = false;
                    break;
                }
                *i = 0;
            }
            if carry {
                break;
            }
        }
        side
    }
}

// An equal-orbital, even-J pair is invariant under the signed interchange
// of its two lines. Pick one routing per equivalence class. A ket pair
// joined to the same bra pair has only two distinct routings in total.
struct IdenticalPairs {
    first: [usize; 8],
    second: u16,
}
impl IdenticalPairs {
    fn new(ports: &[Port], blocks: &[&Group]) -> Self {
        let mut first = std::array::from_fn(|i| i);
        let mut second = 0;
        for (i, &(f, s)) in ports.iter().enumerate() {
            for &(a, b) in &blocks[f].twins {
                if a == s {
                    if let Some(j) = ports.iter().position(|&p| p == (f, b)) {
                        first[j] = i;
                        second |= 1 << j;
                    }
                }
            }
        }
        Self { first, second }
    }
    fn multiplicity(&self, ket: &Self, map: &[usize]) -> usize {
        let mut seen = 0u16;
        for &i in map {
            if self.first[i] != i && seen & (1 << self.first[i]) == 0 {
                return 0;
            }
            seen |= 1 << i;
        }
        let mut powers = self.second.count_ones();
        let mut second = ket.second;
        while second != 0 {
            let b = second.trailing_zeros() as usize;
            let a = ket.first[b];
            second &= second - 1;
            let (u, v) = (self.first[map[a]], self.first[map[b]]);
            if u > v {
                return 0;
            }
            powers += u32::from(u != v);
        }
        1 << powers
    }
}

fn permutations(allowed: &[u16], used: u16, order: &mut [usize], visit: &mut impl FnMut(&[usize])) {
    let depth = used.count_ones() as usize;
    if depth == allowed.len() {
        visit(order);
        return;
    }
    let mut candidates = allowed[depth] & !used;
    while candidates != 0 {
        let i = candidates.trailing_zeros() as usize;
        let bit = 1 << i;
        candidates ^= bit;
        order[depth] = i;
        permutations(allowed, used | bit, order, visit);
    }
}

struct Output {
    primary: usize,
    secondary: Option<usize>,
    offsets: [usize; 2],
    values: Mat<f64>,
}

fn evaluate(
    groups: &[&[Group]],
    bra: &Tree,
    ket: &Tree,
    routing: Option<&[usize]>,
    mut output: Output,
) -> Mat<f64> {
    if groups.iter().any(|g| g.is_empty()) {
        return output.values;
    }
    let mut shells = BTreeMap::<Shell, Domain>::new();
    for g in groups.iter().flat_map(|g| g.iter()) {
        for (&s, ids) in g.shells.iter().zip(&g.domains) {
            shells.entry(s).or_default().union_with(ids);
        }
    }
    let capacity = shells
        .into_iter()
        .map(|(s, ids)| (s, ids.len() * 2 * s.0.unsigned_abs() as usize))
        .collect();
    let mut internal = Vec::new();
    let left = Side::new(bra, groups, &capacity, routing.is_some(), None, &mut internal);
    let right = Side::new(ket, groups, &capacity, routing.is_some(), routing, &mut internal);
    let n = left.ports.len();
    debug_assert_eq!(n, right.ports.len());
    // Keep the same angular partition and summation order on every target.
    // Each worker owns its recoupling cache and output accumulator.
    const BATCHES: usize = 32;
    let mut batches: [Vec<_>; BATCHES] = Default::default();
    let mut cost = [0usize; BATCHES];
    for (signature, bra_choices) in &left.choices {
        let Some(ket_choices) = right.choices.get(signature) else {
            continue;
        };
        let multiplicity = if routing.is_some() {
            1
        } else {
            signature
                .chunk_by(|a, b| a == b)
                .map(|run| (1..=run.len()).product::<usize>())
                .product::<usize>()
        };
        for a in bra_choices {
            let i = (0..BATCHES).min_by_key(|&i| cost[i]).unwrap();
            batches[i].push((a, ket_choices.as_slice()));
            cost[i] += ket_choices.len() * multiplicity;
        }
    }
    let fixed_edges: Vec<_> = internal
        .iter()
        .copied()
        .chain(routing.into_iter().flatten().zip(&right.ports).map(|(&i, &p)| (left.ports[i], p)))
        .collect();
    let [rows, cols] = [output.values.nrows(), output.values.ncols()];
    let (primary, secondary, offsets) = (output.primary, output.secondary, output.offsets);
    let accumulate = |batch: &Vec<(&Vec<usize>, &[Vec<usize>])>| {
        if batch.is_empty() {
            return None;
        }
        let mut output = Output { primary, secondary, offsets, values: Mat::zeros(rows, cols) };
        let mut recoupler = Recoupler::worker();
        let mut radial = radial::Workspace::default();
        let mut blocks = groups.iter().map(|g| &g[0]).collect::<Vec<_>>();
        // At most five vertices with four ports each, paired by the edges.
        let mut edges = [((0, 0), (0, 0)); 10];
        edges[..internal.len()].copy_from_slice(&internal);
        let edges = &mut edges[..internal.len() + n];
        for &(a, ket_choices) in batch {
            for (&f, &i) in left.factors.iter().zip(a) {
                blocks[f] = &groups[f][i];
            }
            let bra_pairs = IdenticalPairs::new(&left.ports, &blocks);
            let mut target = bra.spin(&mut recoupler, &blocks, &mut (0..n));
            for b in ket_choices {
                if recoupler.reset_if_full() {
                    target = bra.spin(&mut recoupler, &blocks, &mut (0..n));
                }
                for (&f, &i) in right.factors.iter().zip(b) {
                    blocks[f] = &groups[f][i];
                }
                if let Some(map) = routing {
                    if fixed_edges[internal.len()..].iter().all(|&((a, s), (b, t))| {
                        blocks[a].domains[s].intersects(&blocks[b].domains[t])
                    }) {
                        let source = ket.spin(&mut recoupler, &blocks, &mut map.iter().copied());
                        let factor = recoupler.overlap(target, source);
                        if factor != 0. {
                            radial.accumulate(&blocks, &fixed_edges, factor, &mut output);
                        }
                    }
                    continue;
                }
                let mut allowed = [0u16; 8];
                for (mask, &(k, t)) in allowed.iter_mut().zip(&right.ports) {
                    for (i, &(l, s)) in left.ports.iter().enumerate() {
                        let valid = blocks[k].shells[t] == blocks[l].shells[s]
                            && blocks[k].domains[t].intersects(&blocks[l].domains[s]);
                        *mask |= u16::from(valid) << i;
                    }
                }
                let allowed = &allowed[..n];
                if allowed.contains(&0) {
                    continue;
                }
                let ket_pairs = IdenticalPairs::new(&right.ports, &blocks);
                permutations(allowed, 0, &mut [0; 8][..n], &mut |map| {
                    let count = bra_pairs.multiplicity(&ket_pairs, map);
                    if count == 0 {
                        return;
                    }
                    let source = ket.spin(&mut recoupler, &blocks, &mut map.iter().copied());
                    let factor = count as f64 * recoupler.overlap(target, source);
                    if factor == 0. {
                        return;
                    }
                    for (edge, (&i, &p)) in
                        edges[internal.len()..].iter_mut().zip(map.iter().zip(&right.ports))
                    {
                        *edge = (left.ports[i], p);
                    }
                    radial.accumulate(&blocks, edges, factor, &mut output);
                });
            }
        }
        Some(output.values)
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        // Bound the live partial matrices without changing their summation order.
        let bytes = rows.saturating_mul(cols).saturating_mul(size_of::<f64>());
        let wave = ((128 << 20) / bytes.max(1)).clamp(1, BATCHES);
        for batches in batches.chunks(wave) {
            let partials: Vec<_> = batches.par_iter().map(accumulate).collect();
            for part in partials.into_iter().flatten() {
                output.values += part;
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    for part in batches.iter().filter_map(accumulate) {
        output.values += part;
    }
    output.values
}

pub(super) fn contract(
    factors: &[&[Row]],
    bra: &Tree,
    ket: &Tree,
    output: usize,
    len: usize,
) -> Vec<f64> {
    let grouped: Vec<_> = factors.iter().map(|r| group(r)).collect();
    let blocks: Vec<_> = grouped.iter().map(Vec::as_slice).collect();
    contract_groups(&blocks, bra, ket, output, len)
}

pub(super) fn contract_groups(
    groups: &[&[Group]],
    bra: &Tree,
    ket: &Tree,
    output: usize,
    len: usize,
) -> Vec<f64> {
    vector(groups, bra, ket, None, output, len)
}

pub(super) fn vector(
    groups: &[&[Group]],
    bra: &Tree,
    ket: &Tree,
    routing: Option<&[usize]>,
    output: usize,
    len: usize,
) -> Vec<f64> {
    let matrix = evaluate(
        groups,
        bra,
        ket,
        routing,
        Output { primary: output, secondary: None, offsets: [0; 2], values: Mat::zeros(len, 1) },
    );
    crate::linalg::mat_to_col_vec(&matrix)
}

pub(super) fn contract_matrix(
    factors: &[&[Row]],
    bra: &Tree,
    ket: &Tree,
    outputs: [usize; 2],
    dims: [usize; 2],
) -> Mat<f64> {
    let grouped: Vec<_> = factors.iter().map(|r| group(r)).collect();
    let blocks: Vec<_> = grouped.iter().map(Vec::as_slice).collect();
    contract_block(&blocks, bra, ket, outputs, [0; 2], dims)
}

pub(super) fn contract_block(
    groups: &[&[Group]],
    bra: &Tree,
    ket: &Tree,
    outputs: [usize; 2],
    offsets: [usize; 2],
    dims: [usize; 2],
) -> Mat<f64> {
    evaluate(
        groups,
        bra,
        ket,
        None,
        Output {
            primary: outputs[0],
            secondary: Some(outputs[1]),
            offsets,
            values: Mat::zeros(dims[0], dims[1]),
        },
    )
}
