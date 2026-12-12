use std::{fs, path::Path};

use serde_json::Value;

use crate::command::run_json;

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn test_catalog_export_writes_schema_and_omitted_sections() {
    let dir = std::env::temp_dir().join(format!("fugu-catalog-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let summary = run_json(&[
        "catalog-export",
        "--species",
        "1H",
        "--n-step",
        "35",
        "--out-dir",
        dir.to_str().unwrap(),
    ]);
    assert_eq!(summary["species_count"], 1);

    let bundle = read_json(&dir.join("catalog.json"));
    assert_eq!(bundle["schema"], "datasheet-v1");
    assert!(bundle["commit"].as_str().is_some_and(|commit| !commit.is_empty()));
    assert!(bundle["generated"].as_str().is_some_and(|date| date.ends_with('Z')));
    assert_eq!(bundle["species"].as_array().unwrap().len(), 1);

    let sheet = read_json(&dir.join("1H.json"));
    for section in ["header", "levels", "transitions", "polarizability", "rydberg", "pair_curve"] {
        assert!(sheet.get(section).is_some(), "missing {section}");
    }
    assert!(sheet["levels"].as_array().unwrap().is_empty());
    let why = &sheet["section_omitted"];
    assert!(why["levels"].as_str().unwrap().contains("no quantum-defect data"), "{why}");
    assert!(why["transitions"].as_str().is_some_and(|s| !s.is_empty()), "{why}");
    assert!(why["rydberg"].as_str().is_some_and(|s| !s.is_empty()), "{why}");

    for table in ["levels", "transitions", "polarizability", "rydberg"] {
        let csv = fs::read_to_string(dir.join(format!("1H-{table}.csv"))).unwrap();
        assert!(csv.lines().next().unwrap().contains("json_path,omitted_reason"));
    }
    fs::remove_dir_all(&dir).unwrap();
}
