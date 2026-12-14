use super::*;

#[test]
fn test_csv_field_quotes_commas_quotes_and_newlines() {
    assert_eq!(csv_field("plain"), "plain");
    assert_eq!(csv_field("a, b"), "\"a, b\"");
    assert_eq!(csv_field("say \"hi\""), "\"say \"\"hi\"\"\"");
    assert_eq!(csv_field("x\ny"), "\"x\ny\"");
}

#[test]
fn test_utc_now_has_iso_shape() {
    let t = utc_now();
    assert_eq!(t.len(), 20);
    assert!(t.ends_with('Z') && &t[4..5] == "-" && &t[10..11] == "T");
}

#[test]
fn test_export_cores_only_writes_one_valence_cores_without_sheets() {
    let dir = std::env::temp_dir().join(format!("fugu-cores-only-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let species = vec!["1H".to_string(), "88Sr".to_string()];
    let (cores_dir, count) = export_cores_only(&dir, &species, None).unwrap();
    assert_eq!(cores_dir, dir.join("cores"));
    assert_eq!(count, 1);
    assert!(cores_dir.join("core_v2_z1_n175_r55.json").is_file());
    assert!(!dir.join("catalog.json").exists());
    assert!(!dir.join("1H.json").exists());
    assert!(!dir.join("88Sr.json").exists());
    let _ = std::fs::remove_dir_all(&dir);
}
