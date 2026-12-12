use crate::command::run_json;

#[test]
fn test_lifetime_hydrogen_spontaneous_channel_sums_to_total() {
    let result = run_json(&["lifetime", "1H", "2P3/2", "--temp", "0"]);
    let channels = result["top_channels"].as_array().unwrap();
    assert_eq!(channels.len(), 1);
    assert_eq!(channels[0]["final_state"], "1S1/2");
    assert_eq!(channels[0]["kind"], "spontaneous");
    assert_eq!(channels[0]["rate_s_inv"], result["rate_radiative_s_inv"]);
    assert_eq!(result["rate_bbr_s_inv"], 0.0);
}
