# Isotope shifts implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `fugu transition 86Sr ...` returns the measured isotope shift with its uncertainty and source, says so when no data exists, and a computed mass-shift and field-shift track is scored against the same measurements before it is ever used.

**Architecture:** Part A is data and plumbing. Atom records gain measured level shifts relative to a reference isotope, and the transition output reports the shift as its own field. Part B is a research track. It computes field-shift and mass-shift constants per level with the four-component CI by finite differences and scores them against the frozen table. Part B changes no default.

**Tech Stack:** Rust workspace (`crates/fugu`, `crates/fugu-cli`), `atoms/*.json`, `serde`. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-08-divalent-low-n-e1-and-isotope-shifts-design.md`. Read sections 1, 2 (decisions 9 and 10), 4 and 5.

## Global constraints

- Read `AGENTS.md` first. Run `make check` before every commit. Do not loosen tolerances. Do not edit `benchmarks/precision_rows.json`.
- Work in a git worktree on branch `isotope-shifts` created from `main`.
- Every measured number comes from spec section 4, copied digit for digit, with its citation string.
- Shifts are `nu(A) - nu(reference)`, in MHz. 87Sr values are centre-of-gravity shifts and the output says so.
- A level with no listed shift keeps the reference energy and the output carries a caveat. Nothing is interpolated or estimated in Part A.
- Part B stops at its report. A computed shift never replaces a measured one and never becomes a default in this plan.
- Part B depends on `solve_low_n_e1` from plan `2026-12-08-divalent-low-n-e1.md` Task 2. Part A does not.

## Review focus

1. A user compares two isotopes by subtracting two `frequency_ghz` values and loses the kHz digits. Expected: the shift is a separate field taken from the table, never from a subtraction of energies. Test in Task 2.
2. An atom file lists a shift for a label that the level table does not contain. Expected: load error naming the label. Test in Task 1.
3. A transition where only one level has a listed shift. Expected: no shift reported, caveat names the level without data. Test in Task 2.
4. A user-supplied `--atom-file` without the new block. Expected: loads as before. Test in Task 1.
5. 87Sr hyperfine structure moves real lines by gigahertz. Expected: the output caveat says the shift is for the centre of gravity. Test in Task 2.

## File structure

| File | Responsibility |
|---|---|
| `crates/fugu/src/atoms.rs` | `IsotopeShiftTable`, loading and validation |
| `atoms/84Sr.json`, `atoms/86Sr.json`, `atoms/87Sr.json` | measured level shifts |
| `crates/fugu/src/divalent.rs` | `transition_isotope_shift` |
| `crates/fugu-cli/src/main.rs` | output fields, `fugu dcb --divalent-isotope-shift` |
| `crates/fugu/src/dcb/isotope_shift.rs` (new, Part B) | field-shift and mass-shift constants per level |
| `crates/fugu/src/dcb/nucleus.rs` (Part B) | radii for 84Sr and 86Sr |
| `benchmarks/sr_isotope_shift_referee.json` (new) | the frozen table of spec section 4 |
| `crates/fugu/tests/isotope_shifts.rs` (new) | tests for both parts |
| `docs/superpowers/reports/2026-12-08-sr-isotope-shift-referee.md` (new, Part B) | measured scores |

---

## Part A: measured shifts

### Task 1: schema and data

**Files:**
- Modify: `crates/fugu/src/atoms.rs`, `atoms/84Sr.json`, `atoms/86Sr.json`, `atoms/87Sr.json`
- Create: `crates/fugu/tests/isotope_shifts.rs`

**Interfaces:**
- Produces:

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IsotopeLevelShift { pub mhz: f64, pub sigma_mhz: f64, pub source: String }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IsotopeShiftTable {
    pub reference_species: String,              // "88Sr"
    pub reference_level: String,                // "5_1S0", shift zero by definition
    #[serde(default)] pub centre_of_gravity: bool,
    pub levels_mhz: BTreeMap<String, IsotopeLevelShift>,   // keyed by low-n label
}
// AtomData gains:  #[serde(default)] pub isotope_shifts: Option<IsotopeShiftTable>
```

Level shifts to enter, relative to `5_1S0` of the same isotope. Source strings: `"arXiv:2507.10487v2 Table N"` with the table number from spec section 4.

| Label | 84Sr | 86Sr | 87Sr |
|---|---|---|---|
| `5_3P0` | -349.656(10) | -162.939(11) | -62.188134004(10) |
| `5_3P1` | -351.496(5) | -163.8174(2) | -62.186(12) |
| `5_3P2` | | | -62.91(4) |
| `5_1P1` | -275(3) | -126(2) | -47(2) |
| `6_3S1` | | | -54.90(30), from `5_3P0` plus the 679 nm shift +7.29(30) |

`87Sr.json` sets `centre_of_gravity: true`. The `5_1P1` source strings add `"weighted mean of inconsistent data"`.

Validation in the loader: every key of `levels_mhz` must exist in `mqdt.low_n_levels_cm`, `reference_level` must exist with energy 0, `sigma_mhz > 0`. A violation is a load error that names the label.

Loading does not alter `low_n_levels_cm`. Level energies stay those of the reference isotope. The shift is carried separately (see Task 2).

- [ ] **Step 1: Write the failing tests.**

```rust
#[test] fn sr86_table_loads_with_four_levels()        // 5_3P0, 5_3P1, 5_1P1 present; 5_3P1.mhz == -163.8174, sigma 0.0002
#[test] fn sr87_is_centre_of_gravity_and_has_3s1()     // centre_of_gravity; 6_3S1.mhz == -54.90, sigma 0.30
#[test] fn sr88_has_no_table()                         // isotope_shifts.is_none()
#[test] fn unknown_label_is_a_load_error()             // JSON with "9_3P1" -> Err containing "9_3P1"
#[test] fn atom_file_without_block_still_loads()       // serialise 88Sr, drop the key, parse -> Ok
```

- [ ] **Step 2: Run** `cargo test --release -p fugu --test isotope_shifts`. Expected: compile error.
- [ ] **Step 3: Implement** the types, the loader validation and the three JSON edits.
- [ ] **Step 4: Run** the same command. Expected: 5 tests pass.
- [ ] **Step 5: Commit** `feat(atoms): measured isotope level shifts for 84Sr, 86Sr and 87Sr`.

### Task 2: report the shift on transitions

**Files:**
- Modify: `crates/fugu/src/divalent.rs`, `crates/fugu-cli/src/main.rs`, `crates/fugu/tests/isotope_shifts.rs`, `docs/manual.typ`

**Interfaces:**
- Consumes: `IsotopeShiftTable`.
- Produces:

```rust
#[derive(Debug, Clone, Serialize)]
pub struct TransitionIsotopeShift {
    pub reference_species: String,
    pub shift_mhz: f64,          // nu(A) - nu(ref) for upper minus lower level
    pub sigma_mhz: f64,          // quadrature of the two level sigmas
    pub sources: Vec<String>,
    pub centre_of_gravity: bool,
}
impl DivalentAtom {
    /// Ok(None) for the reference isotope. Err(caveat) when a level has no listed shift.
    pub fn transition_isotope_shift(&self, lv1: &DivalentLevel, lv2: &DivalentLevel)
        -> Result<Option<TransitionIsotopeShift>, String>;
}
```

CLI `transition` JSON gains `isotope_shift` (the struct) or `isotope_shift_caveat` (string `"no isotope-shift data for level <label> of <species>; frequency is that of <reference>"`). `frequency_ghz` becomes reference frequency plus shift when the shift is known. The text output prints one extra line with shift, sigma and reference.

Sigma rule: the two level shifts of 87Sr `6_3S1` and `5_3P0` share the 698 nm measurement, so quadrature overstates nothing of note at 0.30 MHz. Use plain quadrature and do not model correlations.

- [ ] **Step 1: Write the failing tests.**

```rust
#[test] fn sr86_689_shift()            // 5_1S0 -> 5_3P1: -163.8174, sigma 0.0002
#[test] fn sr86_clock_shift()          // 5_1S0 -> 5_3P0: -162.939, sigma 0.011
#[test] fn sr87_679_shift()            // 5_3P0 -> 6_3S1: +7.29 within 0.01, centre_of_gravity true
#[test] fn sr84_461_shift()            // 5_1S0 -> 5_1P1: -275, sigma 3
#[test] fn sr88_reports_no_shift()     // Ok(None)
#[test] fn missing_level_is_a_caveat() // 86Sr 5_3P0 -> 6_3S1: Err containing "6_3S1"
#[test] fn cli_json_shift_field()      // binary: transition 86Sr 5_1S0 5_3P1 --json has isotope_shift.shift_mhz == -163.8174
                                       // and frequency_ghz differs from the 88Sr value by -0.1638174 within 1e-7
#[test] fn cli_json_caveat_field()     // binary: transition 86Sr 5_3P0 6_3S1 --json has isotope_shift_caveat, same frequency as 88Sr
```

- [ ] **Step 2: Run**, expect failures. **Step 3: Implement.** **Step 4: Run**, expect 8 passes.
- [ ] **Step 5: Manual.** Add a section "Isotope shifts" to `docs/manual.typ`: the sign convention, the centre-of-gravity note, the caveat behaviour, one worked example for 86Sr at 689 nm.
- [ ] **Step 6: Run** `make check`. Expected: exit 0.
- [ ] **Step 7: Commit** `feat(divalent): report measured isotope shifts on transitions`.

---

## Part B: computed shifts (research track, scored, not wired)

Physics. The shift of a level between isotopes A and A' is

```
delta E = (K_NMS + K_SMS) * (1/M_A - 1/M_A') + F * (<r^2>_A - <r^2>_A')
```

For the 689 nm line and 86 against 88 the normal mass shift is -63.1 MHz of the measured -163.8 MHz (spec section 4), so the specific mass shift and the field shift carry more than half.

### Task 3: field-shift constant per level

**Files:**
- Create: `crates/fugu/src/dcb/isotope_shift.rs`
- Modify: `crates/fugu/src/dcb/nucleus.rs`, `crates/fugu/src/dcb/mod.rs`, `crates/fugu/src/lib.rs`, `crates/fugu/tests/isotope_shifts.rs`

**Interfaces:**
- Consumes: `LowNE1Config`, the state identification of `solve_low_n_e1` (expose its DF, engine and sector step as `pub(crate) fn solve_low_n_states(z, a, r_rms_fm: Option<f64>, levels, cfg) -> Result<Vec<LowNState>, String>` and make `solve_low_n_e1` call it), `NuclearModel::fermi_with_diffuseness`, `default_r_rms_fm`.
- Produces:

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LevelFieldShift { pub label: String, pub f_mhz_per_fm2: f64 }   // relative to the ground level

pub fn compute_field_shift_constants(
    z: u32, mass_number: u32,
    low_n_levels_cm: &BTreeMap<String, f64>,
    cfg: &LowNE1Config, delta_r_fm: f64,          // 0.02
) -> Result<Vec<LevelFieldShift>, String>;
```

Method: centred finite difference. Solve at `r_rms +- delta_r_fm` on the same radial grid (`DiracFockAtom::solve_on_grid`, as `compute_nuclear_radius_sensitivity` in `sigma_inf.rs` does), take `F = d(E_level - E_ground) / d<r^2>` with `<r^2> = r_rms^2`.

`nucleus.rs`: add Angeli and Marinova 2013 radii and uncertainties for 84Sr and 86Sr to `default_r_rms_fm` and `default_r_rms_unc_fm`. Use the values in spec section 6, digit for digit.

- [ ] **Step 1: Write the failing tests.**

```rust
#[test] fn field_shift_is_linear_in_delta_r()     // F at delta 0.01 and 0.02 agree within 1 %
#[test] fn field_shift_sign_for_s_electron_loss()  // F(5_3P0) and F(5_3P1) negative: removing 5s density lowers the transition frequency
                                                   // for the larger nucleus; and |F(5_3P1) - F(5_3P0)| / |F(5_3P0)| < 0.02
#[test] fn point_nucleus_is_rejected()             // NuclearModel::Point -> Err
#[test] fn am2013_has_sr84_and_sr86()
```

- [ ] **Step 2: Run**, expect failures. **Step 3: Implement.** **Step 4: Run.** Expected: 4 tests pass.
- [ ] **Step 5: Commit** `feat(dcb): field-shift constants for low-n divalent levels by finite difference`.

### Task 4: mass-shift constants per level

**Files:**
- Modify: `crates/fugu/src/dcb/isotope_shift.rs`, `crates/fugu/src/dcb/ci_mbpt.rs`, `crates/fugu/tests/isotope_shifts.rs`

**Interfaces:**
- Consumes: `sigma_sms_matrix(df, kappa, n_br, mass_number_amu)` in `dcb/breit.rs` for the core-valence part, `DivalentCiSpace`, `solve_sector_with_v12`.
- Produces:

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LevelMassShift { pub label: String, pub k_nms_ghz_amu: f64, pub k_sms_ghz_amu: f64 }

pub fn compute_mass_shift_constants(
    z: u32, mass_number: u32,
    low_n_levels_cm: &BTreeMap<String, f64>,
    cfg: &LowNE1Config, lambda: f64,              // 1.0e-3
) -> Result<Vec<LevelMassShift>, String>;
```

Method.
- Normal mass shift from the measured transition energy with the non-relativistic scaling, `K_NMS = -nu * m_e` in the units above. State in the rustdoc that the relativistic correction is omitted.
- Specific mass shift by finite field. Add `lambda * sum_{i<j} p_i . p_j` to the Hamiltonian and take `K_SMS = dE/dlambda` by centred difference. Two pieces enter. The core-valence exchange piece is the one-body matrix `sigma_sms_matrix` added to each kappa block before the Brueckner step. The valence-valence piece is a rank-1 two-body operator. Add an optional extra two-body term to `DivalentCiSpace` through a new field `extra_rank1: Option<(f64, Mat<f64>)>` holding `lambda` and the reduced one-body matrix of the nabla operator between Brueckner orbitals, and include it in `v_anti_j` as a `k = 1` product term. Use the non-relativistic form of `p` on the large components. State that in the rustdoc.

- [ ] **Step 1: Write the failing tests.**

```rust
#[test] fn he_sms_matches_known_values()
       // Z = 2, no core: only the valence-valence term. Mass-polarisation expectation values
       // <p1.p2> for He 1s2 1S, 1s2s 3S, 1s2p 3P, 1s2p 1P from spec section 6. Tolerance 2 %,
       // and 0.0005 a.u. absolute for 1s2s 3S, whose value is small.
#[test] fn sms_is_linear_in_lambda()          // lambda 5e-4 and 1e-3 agree within 0.5 %
#[test] fn lambda_zero_reproduces_energies()  // extra_rank1 = Some((0.0, m)) gives bitwise the energies of None
#[test] fn nms_constant_reproduces_63_mhz()   // 689 nm, 86 vs 88, masses from the atom files: -63.1 within 0.1 MHz
```

- [ ] **Step 2: Run**, expect failures. **Step 3: Implement.** **Step 4: Run.** Expected: 4 tests pass.
- [ ] **Step 5: Commit** `feat(dcb): mass-shift constants for low-n divalent levels by finite field`.

### Task 5: score against the frozen table, then stop

**Files:**
- Create: `benchmarks/sr_isotope_shift_referee.json`, `docs/superpowers/reports/2026-12-08-sr-isotope-shift-referee.md`
- Modify: `crates/fugu-cli/src/main.rs`, `crates/fugu/tests/isotope_shifts.rs`

**Interfaces:**
- Consumes: Tasks 3 and 4, atom masses from `atoms/*.json`, radii from `default_r_rms_fm` and `default_r_rms_unc_fm`.
- Produces: CLI `fugu dcb --z 38 --divalent-isotope-shift --isotopes 84,86,87 --reference 88 --json`, printing per level `F`, `K_NMS`, `K_SMS`, and per line and isotope the three terms, their sum, and the uncertainty from the radii.

`benchmarks/sr_isotope_shift_referee.json` holds every cell of the spec section 4 table with `line`, `isotope`, `shift_mhz`, `sigma_mhz`, `source`, `gated` (true for 689 nm and 698 nm of 84Sr and 86Sr).

- [ ] **Step 1: Write the tests.**

```rust
#[test] fn referee_file_matches_atom_files()   // each level shift in atoms/8xSr.json equals the referee cell it derives from
#[test] fn gated_cells_report_a_verdict()      // for each gated cell compute |calc/ref - 1|, the radius-propagated
                                               // uncertainty, and a verdict in {pass, fail, inconclusive}; the test asserts
                                               // only that all four verdicts are produced and finite
#[test] fn king_plot_slope()                   // report F(698)/F(689); assert it lies in 0.9..1.1
```

- [ ] **Step 2: Run** the tests and the CLI. Save the JSON under `docs/superpowers/reports/data/`.
- [ ] **Step 3: Write the report.** One table: line, isotope, measured, NMS, SMS, field shift, sum, radius uncertainty, deviation, verdict. One line stating which term dominates the deviation. No tuning, no prose beyond the numbers.
- [ ] **Step 4: Run** `make check`. Expected: exit 0.
- [ ] **Step 5: Commit** `test(dcb): score computed Sr isotope shifts against measurement`.
- [ ] **Step 6: Stop and hand back.** Wiring computed shifts into any default is a separate decision.

## Self-review notes

- Spec decision 9 maps to Tasks 1 and 2, decision 10 to Tasks 3 to 5.
- The nuclear radii and the helium reference values are in spec section 6.
- Not covered, by design: hyperfine structure of 87Sr, shifts of the ionisation limit and of Rydberg series, isotopes of other elements.
