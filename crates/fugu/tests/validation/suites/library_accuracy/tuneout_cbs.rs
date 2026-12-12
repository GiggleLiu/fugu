use super::tuneout_cbs_sweep::run_grid;
use super::tuneout_support::tuneout_measurements::measurements;
use anyhow::Result;
use fugu::dcb::all_order::PrincipalCcMethod;

#[test]
#[ignore = "three-species 44-span SDpT with 16 FNOs per partial wave"]
fn test_cbs_sdpt_resolved_targets() -> Result<()> {
    let residuals = run_grid(&[(5, 16, true)], &[PrincipalCcMethod::Sdpt], 44)?;
    let limits_pm = [Some(1.), None, None];
    assert_eq!(residuals.len(), limits_pm.len());
    for ((m, residual), limit) in measurements().into_iter().zip(residuals).zip(limits_pm) {
        let Some(limit) = limit else { continue };
        assert!(
            residual.abs() <= limit,
            "{} residual {residual:+.6} pm exceeds {limit} pm",
            m.species
        );
    }
    Ok(())
}
