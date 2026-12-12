use fugu_cli::datasheet::rydberg::rydberg_series;

fn main() {
    let cache = fugu::core_df::default_cache_dir();
    for sp in ["87Rb", "88Sr", "171Yb", "138Ba"] {
        let t0 = std::time::Instant::now();
        let data = fugu::load_atom(sp).unwrap();
        let t = rydberg_series(&data, cache.as_deref(), 1).unwrap();
        for tb in &t {
            let bad: Vec<_> = tb
                .rows
                .iter()
                .filter(|r| {
                    r.omitted.iter().any(|o| o.0 != "alpha_static_au" && !o.1.contains("hyperfine"))
                })
                .map(|r| (r.n, r.omitted[0].clone()))
                .take(2)
                .collect();
            eprintln!("  {sp} {} rows={} bad={bad:?}", tb.series, tb.rows.len());
        }
        let cells: usize = t.iter().flat_map(|t| &t.rows).map(|r| r.cells.len()).sum();
        let omit: Vec<_> = t
            .iter()
            .flat_map(|t| t.rows.iter().flat_map(|r| r.omitted.iter().map(|o| o.0.clone())))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        eprintln!(
            "{sp}: {:.1}s tables={} cells={cells} omitted_kinds={omit:?}",
            t0.elapsed().as_secs_f64(),
            t.len()
        );
    }
}
