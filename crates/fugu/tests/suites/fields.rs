use super::rel_err;
use fugu::constants::{B_AU_GAUSS, G_S, HA_TO_MHZ, MU_B_MHZ_PER_G};
use fugu::{compute_zeeman_map, load_atom, AlkaliAtom};

#[test]
fn test_zeeman_s_state_analytic_shifts() {
    let h = AlkaliAtom::new(load_atom("1H").unwrap()).unwrap();
    let b_g = 1000.0;
    let result = compute_zeeman_map(&h, 2, 0, 0.5, 0.5, 0.0, b_g, 2, 0);
    assert_eq!(result.basis_size, 1);
    let point = result.points.last().unwrap();
    let linear = MU_B_MHZ_PER_G * G_S * 0.5 * b_g;
    // For hydrogen 2s, <r²> = 42 a0² and <sin²(theta)> = 2/3.
    let diamagnetic = (b_g / B_AU_GAUSS).powi(2) * 42.0 / 12.0 * HA_TO_MHZ;
    assert!(rel_err(point.linear_shift_mhz, linear) < 0.002);
    assert!(rel_err(point.diamagnetic_shift_mhz, diamagnetic) < 0.005);
}
