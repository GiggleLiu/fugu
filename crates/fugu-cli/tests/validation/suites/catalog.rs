use std::path::PathBuf;

use serde_json::Value;

use crate::command::run_json;

fn export_dir(tag: &str, species: &str, n_step: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fugu-catalog-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let summary = run_json(&[
        "catalog-export",
        "--species",
        species,
        "--n-step",
        n_step,
        "--out-dir",
        dir.to_str().unwrap(),
    ]);
    assert_eq!(summary["species_count"].as_u64(), Some(species.split(',').count() as u64));
    dir
}

fn read_json(path: &std::path::Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn collect_cells<'a>(v: &'a Value, out: &mut Vec<&'a Value>) {
    match v {
        Value::Object(m) => {
            if m.contains_key("key") && m.get("json_path").is_some_and(|p| p != "") {
                out.push(v);
            } else {
                m.values().for_each(|x| collect_cells(x, out));
            }
        }
        Value::Array(a) => a.iter().for_each(|x| collect_cells(x, out)),
        _ => {}
    }
}

fn lookup<'a>(v: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(v, |cur, seg| match seg.parse::<usize>() {
        Ok(i) if cur.is_array() => cur.get(i),
        _ => cur.get(seg),
    })
}

#[test]
#[ignore = "requires full Rb and Sr catalog exports"]
fn test_catalog_cells_reproduce_via_cli() {
    let dir = export_dir("repro", "87Rb,88Sr", "10");
    let mut picked: Vec<Value> = Vec::new();
    for name in ["87Rb", "88Sr"] {
        let sheet = read_json(&dir.join(format!("{name}.json")));
        let mut cells = Vec::new();
        collect_cells(&sheet, &mut cells);
        // Deterministic, evenly spread sample of at most 6 cells per species.
        let step = cells.len().div_ceil(6).max(1);
        picked.extend(cells.iter().step_by(step).map(|c| (*c).clone()));
        if name == "88Sr" {
            // A reviewer flagged this one: the sheet and `fugu pol` must solve the same CI problem.
            let key = "pol.5_1S0.alpha_scalar_au@1064";
            let c = cells.iter().find(|c| c["key"] == key).expect("88Sr 1064 nm alpha");
            if !picked.iter().any(|p| p["key"] == key && p["cmd"] == c["cmd"]) {
                picked.push((*c).clone());
            }
        }
    }
    assert!(picked.len() >= 10 && picked.len() <= 13, "{} cells", picked.len());
    for c in &picked {
        let cmd = c["cmd"].as_str().unwrap();
        let args: Vec<&str> = cmd.split(' ').skip(1).filter(|a| *a != "--json").collect();
        let out = run_json(&args);
        let path = c["json_path"].as_str().unwrap();
        let got = lookup(&out, path)
            .and_then(Value::as_f64)
            .unwrap_or_else(|| panic!("{cmd}: no number at {path}"));
        let want = c["value"].as_f64().unwrap();
        assert!(
            (got - want).abs() <= 1e-9 * want.abs().max(1.0),
            "{} via `{cmd}`: sheet {want} vs CLI {got}",
            c["key"]
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
