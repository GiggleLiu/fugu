use crate::command::{assert_error, run_json};

#[test]
#[ignore = "requires a high-n Rb lifetime and a heavy Yb ion core"]
fn test_lifetime_rates_sum_to_totals() {
    let (species, state) = ("87Rb", "70S1/2");
    let result = run_json(&["lifetime", species, state, "--temp", "300"]);
    let channels = result["top_channels"].as_array().unwrap();
    assert!(channels.len() > 10, "{species} {state}");
    for (prefix, field) in [("spontaneous", "rate_radiative_s_inv"), ("bbr_", "rate_bbr_s_inv")] {
        let sum: f64 = channels
            .iter()
            .filter(|channel| channel["kind"].as_str().unwrap().starts_with(prefix))
            .map(|channel| channel["rate_s_inv"].as_f64().unwrap())
            .sum();
        let total = result[field].as_f64().unwrap();
        assert!(
            (sum - total).abs() <= 1e-12 * total,
            "{species} {state} {field}: {sum} vs. {total}"
        );
    }
    assert_error(
        &["--json", "lifetime", "171Yb+", "2D5/2", "--temp", "0"],
        "no decay channel in the model for this state",
    );
}
