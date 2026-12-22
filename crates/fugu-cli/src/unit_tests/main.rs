use super::*;

#[test]
fn test_dcb_dispersion_defaults_preserve_other_modes() {
    let basis = |flags: &[&str]| {
        let cli = Cli::try_parse_from([&["fugu", "dcb", "--z", "2"][..], flags].concat()).unwrap();
        let Commands::Dcb { l_max, n_virt, .. } = cli.command else { unreachable!() };
        (l_max, n_virt)
    };
    let standard = (DcbConfig::COMMAND_L_MAX, DcbConfig::COMMAND_N_VIRT);
    assert_eq!(basis(&[]), standard);
    assert_eq!(basis(&["--ccsdpt"]), standard);
    assert_eq!(basis(&["--ccsdpt", "--c6"]), standard);
    assert_eq!(basis(&["--cc"]), (3, 4));
    assert_eq!(basis(&["--cc", "--dea"]), (4, 4));
    assert_eq!(basis(&["--cc", "--c6"]), (2, 12));
    assert_eq!(basis(&["--cc", "--c6", "--l-max", "3", "--n-virt", "4"]), (3, 4));
}
