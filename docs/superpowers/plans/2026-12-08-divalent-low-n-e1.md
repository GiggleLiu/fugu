# Low-lying divalent line strengths implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `fugu transition` and `fugu lifetime` return correct E1 strengths and lifetimes for low-lying levels of Mg, Ca, Sr and Ba, computed by the four-component two-electron CI, and say so when a query is outside any validated method.

**Architecture:** One new module computes the reduced E1 matrix element between any two CI sector eigenstates with the RPA-dressed, Brueckner-normalised one-body dipole that `dcb/ci_mbpt.rs` already builds. A table builder maps catalogued low-n labels to CI roots and stores all allowed amplitudes. `DivalentAtom::reduced_e1` dispatches by validity domain. The Coulomb integral keeps the Rydberg domain.

**Tech Stack:** Rust workspace (`crates/fugu`, `crates/fugu-cli`), `colmat`, `serde`, `rayon` via `crate::par`. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-08-divalent-low-n-e1-and-isotope-shifts-design.md`. Read sections 1, 2, 3 and 5 before any task.

## Global constraints

- Read `AGENTS.md` first. Run `make check` before every commit. Do not loosen any existing tolerance. Do not add, drop or edit rows of `benchmarks/precision_rows.json`.
- Work in a git worktree on branch `divalent-low-n-e1` created from `main`. Do not touch the shared main tree.
- Do not fabricate numbers. Every reference value in a test comes from spec section 3, copied digit for digit.
- The gates of spec section 3 are frozen. If a gate fails, stop, write the measured values into the report of Task 3 and hand back. Do not tune `DivalentCiConfig`, scale factors or tolerances to pass.
- No literature amplitude is added to the source. `low_lying_resonance_e1` is not extended.
- Frozen-core species only (Z = 12, 20, 38, 56). Z = 30, 48, 70, 80 return the out-of-domain label in this plan.
- One prescription for all species. No per-species branch in the new module.
- Tests that run the engine pass `cache_dir = None` or a temporary directory. No test reads `~/.cache`.
- Method tags follow `AGENTS.md`: the CI path is `ab_initio`, the Coulomb path `semi_empirical`.

## Review focus

1. A label maps to the wrong CI root (for example `4_3D1` and `6_3S1` share `J = 1`, even parity). Expected: identification by energy with a uniqueness check, and an error when ambiguous. Test in Task 2.
2. The sign of an amplitude flips between runs because eigenvector signs are arbitrary. Expected: polarizability sums and lifetimes use squares only, and `reduced_e1` documents that the sign is a convention fixed by Task 2. Test in Task 2.
3. A query between a low-lying level and a Rydberg level silently returns a Coulomb value with a 5 % error bar. Expected: value unchanged, uncertainty absent, caveat "model discrepancy unquantified". Test in Task 5.
4. A data-free build (`--no-default-features`) or `DivalentAtom::new_data_free` has no catalog labels. Expected: CI energies are used for the rate and the provenance says spectrum-free. Test in Task 4.
5. The first query takes about 35 s and a second process recomputes it. Expected: disk cache hit under 1 s, and a corrupt cache file is ignored and rewritten. Test in Task 4.

## File structure

| File | Responsibility |
|---|---|
| `crates/fugu/src/dcb/divalent_e1.rs` (new) | general two-electron reduced E1, label to root mapping, amplitude table, cache |
| `crates/fugu/src/dcb/ci_mbpt.rs` | visibility changes only: `Rpa4cValenceDipoleCache`, `build_brueckner_z_norm`, `build_two_elec_dipole_vec_4c` become `pub(crate)` |
| `crates/fugu/src/dcb/mod.rs`, `crates/fugu/src/lib.rs` | register and re-export |
| `crates/fugu/src/divalent.rs` | domain dispatch in `reduced_e1`, `provenance_for_e1` |
| `crates/fugu/src/uncertainty.rs` | honest uncertainty for the three domains |
| `crates/fugu-cli/src/main.rs` | `fugu dcb --divalent-e1`, method and caveat fields on `transition` and `lifetime` |
| `benchmarks/divalent_low_n_e1_referee.json` (new) | the frozen referee rows of spec section 3 |
| `crates/fugu/tests/divalent_low_n_e1.rs` (new) | referee and dispatch tests |
| `docs/superpowers/reports/2026-12-08-divalent-low-n-e1-referee.md` (new) | measured scores, written in Task 3 |

---

### Task 1: reduced E1 between two CI eigenstates

**Files:**
- Create: `crates/fugu/src/dcb/divalent_e1.rs`
- Modify: `crates/fugu/src/dcb/ci_mbpt.rs` (visibility of the three items above), `crates/fugu/src/dcb/mod.rs`

**Interfaces:**
- Consumes: `CiValenceOrbital` (fields `j`, `l`, `kappa`), `CiSectorSolution { j_tot, parity, csfs, energies_au, eigvecs }`, `crate::angular::wigner6j`, `phase_f`, the one-body matrix `d1: &Mat<f64>` from `Rpa4cValenceDipoleCache::build_dipole_matrix`.
- Produces:

```rust
/// <Psi_f(J_f), root_f || D^(1) || Psi_i(J_i), root_i> in e a0, same reduced-matrix-element
/// convention as `build_two_elec_dipole_vec_4c`.
pub(crate) fn reduced_e1_between(
    orbs: &[CiValenceOrbital],
    sol_f: &CiSectorSolution, root_f: usize,
    sol_i: &CiSectorSolution, root_i: usize,
    d1: &Mat<f64>,
) -> f64;
```

Starting formula for one CSF pair, with `eta = 1/sqrt(2)` for a doubly occupied pair and 1 otherwise, `k = 1`:

```
<{ab}J || T || {cd}J'> = eta_ab eta_cd sqrt((2J+1)(2J'+1)) *
    [ R(a,b;c,d) - (-1)^(jc+jd-J') R(a,b;d,c)
      - (-1)^(ja+jb-J) R(b,a;c,d) + (-1)^(ja+jb+jc+jd-J-J') R(b,a;d,c) ]
R(x,y;z,w) = delta(y,w) (-1)^(jx+jy+J'+k) sixj{jx J jy; J' jz k} <x||t||z>
```

This follows Edmonds 7.1.7 for `|{ab}J> = N[|a(1)b(2)J> - (-1)^(ja+jb-J)|b(1)a(2)J>]`. The CSF phase convention of `DivalentCiSpace` decides the final signs. The two tests below decide. If they disagree with the formula, the tests win.

- [ ] **Step 1: Write the failing tests** in `#[cfg(test)] mod tests` of `divalent_e1.rs`. Build the small He space used by the existing test near `ci_mbpt.rs:4150` (`DcbConfig::standard(2, Some(4), 2)`, `l_max = 4`, `n_orb_per_kappa = 12`, sigma terms off) and a bare one-body dipole from `Rpa4cSolution::reduced_matrix_element`.

```rust
#[test]
fn matches_existing_j0_to_j1_routine() {
    // for roots 0..3 of (0,+) and roots 0..5 of (1,-):
    // |reduced_e1_between(..) - dot(build_two_elec_dipole_vec_4c(..), eigvec_f)| < 1e-12
}
#[test]
fn matches_m_scheme_oracle_for_all_sector_pairs() {
    // sectors (1,+)<->(0,-), (1,+)<->(1,-), (1,+)<->(2,-), (2,+)<->(1,-), (2,+)<->(2,-)
    // oracle: expand each CSF in Slater determinants with clebsch_gordan, apply the q = 0
    // component of the one-body operator, divide by the Wigner-Eckart coefficient.
    // every CSF-pair element agrees to 1e-11
}
#[test]
fn hermitian_conjugate_relation_holds() {
    // d(f,i) == (-1)^(J_f - J_i) * d(i,f) to 1e-12
}
#[test]
fn forbidden_pairs_vanish() {
    // same parity, or |J_f - J_i| > 1, or J_f = J_i = 0 gives exactly 0.0
}
```

- [ ] **Step 2: Run** `cargo test --release -p fugu divalent_e1 -- --nocapture`. Expected: compile error, `reduced_e1_between` not found.
- [ ] **Step 3: Implement** `reduced_e1_between`. Loop over CSF pairs with a per-orbital index of the initial CSFs, as `build_two_elec_dipole_vec_4c` does, so the cost is linear in the number of non-zero one-body elements.
- [ ] **Step 4: Run** the same command. Expected: 4 tests pass.
- [ ] **Step 5: Commit** `feat(dcb): general two-electron reduced E1 between CI sector eigenstates`.

### Task 2: amplitude table for the low-lying levels

**Files:**
- Modify: `crates/fugu/src/dcb/divalent_e1.rs`, `crates/fugu/src/lib.rs`

**Interfaces:**
- Consumes: Task 1; `DiracFockAtom::solve`, `SigmaInfEngine::build`, `DivalentCiSpace::build`, `solve_sector`, `brueckner_spinors`, `build_brueckner_z_norm`, `Rpa4cSolution::solve(df, 1, omega)`, `Rpa4cValenceDipoleCache`.
- Produces:

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LowNE1Config {
    pub r_max: f64,            // 26.0
    pub n_spans: usize,        // 36
    pub l_max: usize,          // 6
    pub n_orb_per_kappa: usize,// 12
    pub n_roots_per_sector: usize, // 6
    pub dress_rpa: bool,       // true
    pub brueckner_z_norm: bool,// true
    pub id_tolerance_cm: f64,  // 800.0
    pub estimate_spread: bool, // false; when true, a second solve at (34.0, 44, 14) fills basis_spread_rel
}
impl Default for LowNE1Config { /* the values above; remaining DF and sigma settings exactly
    as the `--divalent-clock` branch of crates/fugu-cli/src/main.rs builds them */ }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LowNState {
    pub label: Option<String>,   // catalog label such as "6_3S1", None when unlabelled
    pub j: usize, pub parity: usize, pub root: usize,
    pub e_ci_cm: f64,            // CI excitation energy above the lowest (0,+) root
    pub e_ref_cm: Option<f64>,   // catalog energy when labelled
    pub dominant_l: (usize, usize), pub dominant_weight: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LowNE1Table {
    pub z: u32, pub mass_number: u32, pub config: LowNE1Config,
    pub states: Vec<LowNState>,
    /// (index_lower, index_upper, reduced E1 in e a0, signed)
    pub amplitudes: Vec<(usize, usize, f64)>,
    /// largest relative change of a labelled amplitude between the two basis sizes, None when not estimated
    pub basis_spread_rel: Option<f64>,
}
impl LowNE1Table {
    pub fn amplitude(&self, label_a: &str, label_b: &str) -> Option<f64>;
    pub fn state(&self, label: &str) -> Option<&LowNState>;
}
pub fn solve_low_n_e1(
    z: u32, mass_number: u32,
    low_n_levels_cm: Option<&BTreeMap<String, f64>>,
    cfg: &LowNE1Config,
) -> Result<LowNE1Table, String>;
```

Rules the implementer cannot infer:
- Sectors solved: `(J, parity)` for `J = 0..=3`, both parities.
- Label to root: parse `n_(2S+1)LJ` to `(J, parity = L mod 2)`. Among the lowest `n_roots_per_sector` roots of that sector choose the one whose `e_ci_cm` is nearest to the catalog energy. Fail with `Err("state identification failed for <label>: ...")` when the nearest root is farther than `id_tolerance_cm`, when two labels choose the same root, or when the second-nearest root is closer than twice the nearest distance.
- Without a catalog (`None`), states are unlabelled and all `n_roots_per_sector` roots are kept.
- RPA frequency: one static solve, `omega = 0`. Task 3 measures the change from dressing at the transition frequency and reports it.
- Sign convention: after diagonalisation, flip each eigenvector so its largest-magnitude CSF coefficient is positive. Document this in the rustdoc of `LowNE1Table`.
- Z in {30, 48, 70, 80} returns `Err("open-core species are outside the validated domain of the low-n E1 table")`.

- [ ] **Step 1: Write the failing tests** in `crates/fugu/tests/divalent_low_n_e1.rs`.

```rust
fn sr_table() -> &'static LowNE1Table { /* OnceLock; solve_low_n_e1(38, 88, Some(&levels), &default) */ }

#[test]
fn sr_resonance_line_matches_clock_solver() {
    // d = table.amplitude("5_1S0","5_1P1"); r = solve_divalent_clock_4c(..) with the same DF/sigma config
    // (d.abs() - r.d_1s0_1p1_au).abs() < 1e-6
}
#[test]
fn sr_all_eleven_catalog_labels_are_identified_once() {
    // 11 labelled states, 11 distinct (j, parity, root)
    // "6_3S1" has dominant_l == (0,0); "4_3D1" has dominant_l == (0,2); both are J=1, parity 0
}
#[test]
fn identification_fails_loudly_on_a_wrong_energy() {
    // copy the catalog, set "6_3S1" to 24000.0 -> Err containing "state identification failed for 6_3S1"
}
#[test]
fn dressing_and_normalisation_matter() {
    // negative control: dress_rpa=false and brueckner_z_norm=false changes |d(5_1S0,5_1P1)| by more than 1 %
}
#[test]
fn eigenvector_sign_convention_is_stable() {
    // two solves give bitwise-equal signs for every stored amplitude
}
#[test]
fn open_core_species_are_rejected() { /* z = 70 -> Err containing "outside the validated domain" */ }
#[test]
fn spread_is_none_unless_requested() { /* default config -> basis_spread_rel.is_none() */ }
```

- [ ] **Step 2: Run** `cargo test --release -p fugu --test divalent_low_n_e1`. Expected: compile error.
- [ ] **Step 3: Implement** `LowNE1Config`, `LowNState`, `LowNE1Table`, `solve_low_n_e1`. Re-export all four from `lib.rs`.
- [ ] **Step 4: Run** the same command. Expected: 7 tests pass. Note the wall time of `sr_table()` in the commit message.
- [ ] **Step 5: Commit** `feat(dcb): low-n divalent E1 amplitude table from four-component CI`.

### Task 3: score against the frozen referee, then stop

**Files:**
- Create: `benchmarks/divalent_low_n_e1_referee.json`, `docs/superpowers/reports/2026-12-08-divalent-low-n-e1-referee.md`
- Modify: `crates/fugu-cli/src/main.rs`, `crates/fugu/tests/divalent_low_n_e1.rs`

**Interfaces:**
- Consumes: `solve_low_n_e1`, `LowNE1Table`.
- Produces: CLI `fugu dcb --z <Z> --mass-number <A> --divalent-e1 [--atom <species>] [--r-max R --n-spans N --n-orb K] --json`, printing the `LowNE1Table` plus, when `--atom` supplies catalog energies, a `rates` list `{upper, lower, a_s_inv, omega_source}` with `A = 2.0261e-6 * sigma_cm^3 * d^2 / (2 J_upper + 1)` and `sigma_cm` from the catalog. Check the constant against `compute_lifetime` in `divalent.rs` and reuse that function's constant, not this literal.

`benchmarks/divalent_low_n_e1_referee.json` holds one object per row of spec section 3 with fields `id`, `species`, `quantity`, `reference`, `sigma`, `kind`, `gate_rel` (null for report-only rows), `source`. Copy the values from the spec. Rows `sr_1p1_1d2` and `sr_1d2_beta` carry `"confirm_source": true`.

- [ ] **Step 1: Write the referee tests.** They read the JSON file, so the numbers live in one place.

```rust
#[test] fn referee_resonance_lines_mg_ca_sr_ba()   // gated rows *_1s0_1p1: |calc/ref - 1| <= gate_rel
#[test] fn referee_sr_intercombination_line()       // sr_1s0_3p1, gate 0.20
#[test] fn referee_sr_3s1_lifetime()                // sr_3s1_tau: tau from the three 3S1->3PJ amplitudes
                                                    // and catalog energies, gate 0.05
#[test] fn referee_report_only_rows_are_finite()    // every report-only row yields a finite positive number
```

- [ ] **Step 2: Run** `cargo test --release -p fugu --test divalent_low_n_e1 referee -- --nocapture`. Record pass or fail of each gate. A failing gate is a result, not a bug to fix here.
- [ ] **Step 3: Convergence ladder.** Run the CLI for Sr at `(r_max, n_spans, n_orb)` = `(26, 36, 12)`, `(34, 44, 14)`, `(42, 52, 16)`, and once at `(26, 36, 12)` with the RPA solved at each transition frequency (add a hidden flag `--rpa-at-transition`). Save the four JSON files under `docs/superpowers/reports/data/`.
- [ ] **Step 4: Write the report.** One table per species: row id, reference, calculated, relative deviation, gate, verdict. One table for the ladder: each Sr amplitude and each `e_ci_cm` at the three sizes and the frequency-dressed variant. State the largest effective quantum number `nu` whose amplitudes change by less than 1 % between the last two sizes. State the class RMS deviation of gated rows. No prose conclusions beyond these numbers.
- [ ] **Step 5: Commit** `test(dcb): frozen referee for low-n divalent E1 and measured scores`.
- [ ] **Step 6: Stop and hand back.** The reviewer decides from the report which classes are wired in Task 4. A class whose gate failed is not wired.

### Task 4: domain dispatch in `DivalentAtom`

**Files:**
- Modify: `crates/fugu/src/divalent.rs`, `crates/fugu/src/dcb/divalent_e1.rs`, `crates/fugu/tests/divalent_low_n_e1.rs`

**Interfaces:**
- Consumes: `solve_low_n_e1`, `LowNE1Table`, `CalculationProvenance::{pure_ab_initio, measured_assisted, published_reference}`.
- Produces:

```rust
// dcb/divalent_e1.rs
pub fn solve_low_n_e1_cached(
    z: u32, mass_number: u32,
    low_n_levels_cm: Option<&BTreeMap<String, f64>>,
    cfg: &LowNE1Config, cache_dir: Option<&Path>,
) -> Result<LowNE1Table, String>;   // file divalent_low_n_e1_v1_z{Z}_a{A}_{fnv1a of cfg+levels}.json

// divalent.rs
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum E1Domain { PublishedReference, LowNCi, RydbergCoulomb, OutOfDomain }

impl DivalentAtom {
    pub fn with_low_n_e1_cache_dir(self, dir: Option<PathBuf>) -> Self;
    pub fn e1_domain(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> E1Domain;
    pub fn low_n_e1_table(&self) -> Option<&LowNE1Table>;   // lazy, OnceLock, None on Err
}
```

Dispatch order in `reduced_e1`:
1. selection rules fail: `0.0` (unchanged).
2. `low_lying_resonance_e1` returns a value: that value (unchanged), domain `PublishedReference`.
3. both levels are catalog low-n labels, the class passed Task 3, and the table has the pair: table amplitude, domain `LowNCi`.
4. neither level is a catalog low-n label: Coulomb integral (unchanged), domain `RydbergCoulomb`.
5. otherwise: Coulomb integral (unchanged value), domain `OutOfDomain`.

`provenance_for_e1` returns `measured_assisted(PureAbInitio, ..)` with note `"four-component CI + Sigma_1 + Sigma_2(RPA) amplitude, measured transition energy"` for `LowNCi`, and adds note `"Coulomb approximation outside its validated domain; model discrepancy unquantified"` for `OutOfDomain`. In a data-free atom the `LowNCi` rate uses `e_ci_cm` and the provenance is `pure_ab_initio`.

`E1Domain::LowNCi` is only reachable for Z in {12, 20, 38, 56}. `DivalentAtom::new` sets the cache dir to the directory `solve_divalent_ci_rpa_cached` callers already use in the CLI. `new_data_free` sets `None`.

- [ ] **Step 1: Write the failing tests.**

```rust
#[test] fn sr_3s1_lifetime_through_the_public_api()   // DivalentAtom::new(load_atom("88Sr")).with_low_n_e1_cache_dir(None)
                                                       // compute_lifetime(6,0,1,1.0,0.0).tau_radiative_us*1e3 within 5 % of 13.89
#[test] fn sr_domains()        // (5_3P0,6_3S1) LowNCi; (5_1S0,5_1P1) PublishedReference;
                               // (5_3P2, 7_3S1) OutOfDomain; (40_3S1, 41_3P0) RydbergCoulomb
#[test] fn rydberg_and_published_values_are_bitwise_unchanged()
       // negative control: reduced_e1 for (5_1S0,5_1P1), (5_1S0,5_3P1), (5_3P2,7_3S1), (40_3S1,41_3P0)
       // equals the literals printed by the current main (capture them before editing: 5.248, 0.158, ...)
#[test] fn sr_1d2_lifetime_is_finite()                // compute_lifetime(4,2,0,2.0,0.0) finite and positive
#[test] fn cache_roundtrip_and_corruption()           // tempdir: second call < 1 s and equal table;
                                                       // truncate the file -> recomputed, file rewritten
#[test] fn data_free_atom_uses_ci_energies()          // new_data_free: provenance input_mode == SpectrumFree
#[test] fn yb_low_n_pair_is_out_of_domain()           // 174Yb (6_3P0, 7_3S1) -> OutOfDomain
```

- [ ] **Step 2: Run** the test file. Expected: compile errors for `E1Domain`.
- [ ] **Step 3: Implement.** Add the `OnceLock<Option<LowNE1Table>>` and the cache-dir field to `DivalentAtom`. Do not change `radial_e1_rydberg` or any caller's signature.
- [ ] **Step 4: Run** `cargo test --release -p fugu --test divalent_low_n_e1` and `cargo test --release -p fugu --test roadmap_targets`. Expected: all pass, no existing test edited.
- [ ] **Step 5: Run** `make check`. Expected: exit 0.
- [ ] **Step 6: Commit** `fix(divalent): low-n E1 from four-component CI with explicit validity domains`.

### Task 5: uncertainty and CLI labels

**Files:**
- Modify: `crates/fugu/src/uncertainty.rs`, `crates/fugu-cli/src/main.rs`, `crates/fugu/tests/divalent_low_n_e1.rs`, `docs/manual.typ`

**Interfaces:**
- Consumes: `DivalentAtom::e1_domain`, `LowNE1Table`, `TransitionUncertainty`.
- Produces: `divalent_single_photon_drive_unc` gains a parameter `domain: E1Domain` and an optional `ci_spread_rel: Option<f64>`. `transition` and `lifetime` JSON gain `e1_domain` and `method` (`"ab_initio"` or `"semi_empirical"`).

Uncertainty by domain, replacing `let rel = 0.05` for E1:
- `PublishedReference`: `reduced_e1_ea0_unc` from a new small table of published sigmas keyed like the lookup. Sr: 0.006 for the 461 nm line, 0.00015 for 689 nm (spec section 3). Species with no sigma in the spec: `None` with caveat `"published value, uncertainty not tabulated"`.
- `LowNCi`: `ci_spread_rel` times the value, where the spread is the relative change between the two largest ladder sizes of Task 3, which Task 2 stores in `LowNE1Table::basis_spread_rel` when `LowNE1Config::estimate_spread` is set (false in tests, true in the CLI). `basis` string: `"4c CI+Sigma_1+Sigma_2(RPA); basis spread; referee class RMS <x> %"` with the number from the Task 3 report.
- `RydbergCoulomb`: unchanged.
- `OutOfDomain`: `reduced_e1_ea0_unc = None`, `omega_rabi_mhz_unc = None`, `caveat = Some("model discrepancy unquantified")`.

- [ ] **Step 1: Write the failing tests.**

```rust
#[test] fn out_of_domain_has_no_sigma_and_a_caveat()   // (5_3P2, 7_3S1)
#[test] fn published_sr_lines_carry_published_sigma()   // 0.006 and 0.00015
#[test] fn low_n_ci_basis_string_names_the_method()     // contains "4c CI"
#[test] fn cli_transition_json_has_domain_and_method()  // run the binary: 88Sr 5_3P0 6_3S1 -> "low_n_ci", "ab_initio"
```

- [ ] **Step 2: Run**, expect failures. **Step 3: Implement.** **Step 4: Run**, expect pass.
- [ ] **Step 5: Manual.** In `docs/manual.typ`, add a short section "Validity domains for divalent E1" with the dispatch table of Task 4 and one example each. Build with the repository's doc target.
- [ ] **Step 6: Run** `make check`. Expected: exit 0.
- [ ] **Step 7: Commit** `feat(uncertainty): domain-aware divalent E1 uncertainty and CLI labels`.

## Self-review notes

- Spec decisions 1 to 8 map to Tasks 1 to 5. Decision 5's branch `sr-triplet-e1-reference` is left unmerged and can be deleted after Task 4.
- Spec rows `sr_1p1_1d2` and `sr_1d2_beta` need their source confirmed before Task 3 step 1.
- Not covered, by design: open-core species, low-n to Rydberg amplitudes (labelled only), E2 and M1 decay of 1D2.
