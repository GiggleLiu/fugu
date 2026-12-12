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
