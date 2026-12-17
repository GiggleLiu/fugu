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

#[test]
fn test_potassium_quadrupole_moments_match_pyykko_2018_and_ratios() {
    let q39 = NuclearData::get(19, 39).unwrap().q_barn.as_ref().unwrap().value;
    let q40 = NuclearData::get(19, 40).unwrap().q_barn.as_ref().unwrap().value;
    let q41 = NuclearData::get(19, 41).unwrap().q_barn.as_ref().unwrap().value;
    assert!((q39 - 0.0603).abs() < 1e-6, "39K Q_barn = {q39}");
    assert!((q40 - (-0.0750)).abs() < 1e-6, "40K Q_barn = {q40}");
    assert!((q41 - 0.0734).abs() < 1e-6, "41K Q_barn = {q41}");
    // Isotopic ratios measured independently by atomic-beam / molecular spectroscopy.
    assert!(((q40 / q39) - (-1.2438)).abs() < 0.01);
    assert!(((q41 / q39) - 1.2173).abs() < 0.01);
}

#[test]
fn test_nuclear_moments_satisfy_spin_selection_and_physical_bounds() {
    for row in NuclearData::records() {
        let i = row.spin.value;
        assert!(
            i >= 0.0 && (2.0 * i - (2.0 * i).round()).abs() < 1e-12,
            "bad spin on {}",
            row.isotope
        );
        if i == 0.0 {
            assert!(row.mu_n.is_none(), "spin-0 {} must not carry mu_N", row.isotope);
        } else if let Some(mu) = &row.mu_n {
            assert!(
                mu.value.is_finite() && mu.value != 0.0 && mu.value.abs() < 10.0,
                "unphysical mu_N={} on {}",
                mu.value,
                row.isotope
            );
        }
        if i < 1.0 {
            assert!(row.q_barn.is_none(), "I<1 {} must not carry Q_barn", row.isotope);
        } else if let Some(q) = &row.q_barn {
            // Light/sd-shell nuclei (Z <= 20) have |Q| <= 0.35 b; deformed lanthanides/actinides <= 5 b.
            let q_cap = if row.z <= 20 { 0.35 } else { 5.0 };
            assert!(
                q.value.is_finite() && q.value != 0.0 && q.value.abs() <= q_cap,
                "Q_barn={} on {} (Z={}) exceeds physical sanity cap {q_cap} b (possible 10x decimal error)",
                q.value,
                row.isotope,
                row.z
            );
            assert!(
                q.sigma.is_some_and(|s| s > 0.0 && s.is_finite()),
                "Q_barn on {} must include positive uncertainty",
                row.isotope
            );
        }
    }
}
