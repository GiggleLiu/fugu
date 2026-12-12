use fugu::nuclear_data::NuclearData;

#[test]
#[ignore = "Masses differ for 1H, 6Li, 7Li, 9Be+, 23Na, 24Mg, 24Mg+, 39K, 40K, 41K, 40Ca, 40Ca+, 85Rb, 87Rb, 84Sr, 86Sr, 87Sr, 88Sr, 88Sr+, 133Cs, 138Ba, 138Ba+, 171Yb, 171Yb+, 172Yb, 173Yb, 174Yb and 223Fr. Spins agree."]
fn test_legacy_atom_masses_and_spins_match_the_nuclear_table() {
    let mut differences = Vec::new();
    for atom in fugu::list_atoms().unwrap() {
        let mass_number =
            atom.species.split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap();
        let Some(record) = NuclearData::get(atom.atomic_number(), mass_number) else {
            differences.push(format!("{} has no nuclear record", atom.species));
            continue;
        };
        for (field, atom_value, nuclear_value) in [
            ("mass (u)", atom.mass_amu.value, record.mass_u.value),
            ("spin", atom.nuclear_spin_i.value, record.spin.value),
        ] {
            if atom_value != nuclear_value {
                differences
                    .push(format!("{} {field}: {atom_value} vs {nuclear_value}", atom.species));
            }
        }
    }
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}

#[test]
#[ignore = "The 212Fr uncertainty differs, and 4He, 64Zn, 114Cd, 197Au, 200Hg, 226Ra and 238U are absent."]
fn test_legacy_charge_radii_match_the_nuclear_table() {
    use fugu::dcb::nucleus::{default_mass_number, default_r_rms_fm, default_r_rms_unc_fm};

    // All explicitly tabulated pairs and all None (default-mass) aliases.
    let explicit = [
        (3, 6),
        (19, 40),
        (19, 41),
        (20, 48),
        (37, 85),
        (38, 87),
        (56, 137),
        (70, 171),
        (70, 173),
        (87, 210),
        (87, 212),
        (87, 221),
    ];
    let defaults = [1, 2, 3, 4, 11, 12, 19, 20, 30, 37, 38, 48, 55, 56, 70, 79, 80, 87, 88, 92];
    let isotopes = explicit
        .map(|(z, a)| (z, Some(a)))
        .into_iter()
        .chain(defaults.into_iter().flat_map(|z| [(z, None), (z, Some(default_mass_number(z)))]));
    let mut differences = Vec::new();
    for (z, a) in isotopes {
        let mass = a.unwrap_or_else(|| default_mass_number(z));
        let record = NuclearData::get(z, mass).and_then(|record| record.r_rms_fm.as_ref());
        let old = (Some(default_r_rms_fm(z, a)), default_r_rms_unc_fm(z, a));
        let new = (record.map(|r| r.value), record.and_then(|r| r.sigma));
        if old != new {
            differences.push(format!("Z={z} A={mass} (requested {a:?}): {old:?} vs {new:?}"));
        }
    }
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}
