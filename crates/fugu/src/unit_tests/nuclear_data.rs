use super::*;
#[test]
fn test_strontium_87_has_a_negative_moment_and_spin_nine_halves() {
    let sr = NuclearData::get(38, 87).unwrap();
    assert_eq!(sr.spin.value, 4.5);
    assert_eq!(sr.parity, "+");
    let moment = sr.mu_n.as_ref().unwrap();
    assert!(moment.value < 0.0);
    assert!(moment.sigma.is_some());
    assert!(!moment.printed.is_empty());
    assert!(!moment.locator.is_empty());
    assert!(!moment.source.is_empty());
}

#[test]
fn test_isotope_outside_the_table_is_absent() {
    assert!(NuclearData::get(55, 135).is_none());
}

#[test]
fn test_a_spin_zero_isotope_has_no_moments() {
    let sr = NuclearData::get(38, 88).unwrap();
    assert_eq!(sr.spin.value, 0.0);
    assert!(sr.mu_n.is_none());
    assert!(sr.q_barn.is_none());
}

#[test]
fn test_natural_abundance_includes_its_printed_uncertainty() {
    let abundance = NuclearData::get(3, 7).unwrap().abundance_percent.as_ref().unwrap();
    assert_eq!(abundance.value, 95.15);
    assert_eq!(abundance.sigma, Some(1.71));
    assert_eq!(NuclearData::get(11, 23).unwrap().abundance_percent.as_ref().unwrap().sigma, None);
}
