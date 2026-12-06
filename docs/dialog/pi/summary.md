# Conversation analysis summary: pi

## Overview

- **Sessions analyzed (human):** 7
- **Sessions skipped as automated:** 0
- **Combined human user messages:** 17

### Sessions by topic

| Topic | Sessions | Human turns | Status |
|---|---:|---:|---|
| `research` | 4 | 11 | Analyzed |
| `project-setup` | 2 | 5 | Analyzed |
| `paper-review` | 1 | 1 | Analyzed |

## Aggregate dimension distributions

### Bloom cognitive level (`bloom:`)

| Tag | Count | Share |
|---|---:|---:|
| `remember` | 1 | 5.9% |
| `understand` | 6 | 35.3% |
| `apply` | 2 | 11.8% |
| `analyze` | 4 | 23.5% |
| `evaluate` | 3 | 17.6% |
| `create` | 1 | 5.9% |

### Question depth tier (`depth:` level)

| Tag | Count | Share |
|---|---:|---:|
| `intermediate` | 10 | 58.8% |
| `deep` | 7 | 41.2% |

### Question depth category (`depth:` full)

| Tag | Count | Share |
|---|---:|---:|
| `intermediate/definition` | 4 | 23.5% |
| `deep/instrumental` | 3 | 17.6% |
| `intermediate/comparison` | 2 | 11.8% |
| `intermediate/feature-specification` | 2 | 11.8% |
| `deep/judgmental` | 2 | 11.8% |
| `intermediate/quantification` | 2 | 11.8% |
| `deep/expectational` | 1 | 5.9% |
| `deep/causal-consequent` | 1 | 5.9% |

### Paul and Elder reasoning probe (`probe:`)

| Tag | Count | Share |
|---|---:|---:|
| `none` | 13 | 76.5% |
| `clarification` | 1 | 5.9% |
| `assumption-probe` | 1 | 5.9% |
| `implication` | 2 | 11.8% |

### Walton presupposition quality (`presup:`)

| Tag | Count | Share |
|---|---:|---:|
| `sound` | 16 | 94.1% |
| `ambiguous` | 1 | 5.9% |

### Long and Sato discourse function (`discourse:`)

| Tag | Count | Share |
|---|---:|---:|
| `referential` | 11 | 64.7% |
| `indirect-request` | 4 | 23.5% |
| `clarification-request` | 1 | 5.9% |
| `confirmation-check` | 1 | 5.9% |

### Graesser generation mechanism (`mechanism:`)

| Tag | Count | Share |
|---|---:|---:|
| `knowledge-deficit` | 9 | 52.9% |
| `action-coordination` | 3 | 17.6% |
| `common-ground` | 2 | 11.8% |
| `debugging` | 1 | 5.9% |
| `exploration` | 1 | 5.9% |
| `conversation-control` | 1 | 5.9% |

## Per-topic breakdown

| Topic | Turns | Top Bloom levels | Deep share | Top mechanisms |
|---|---:|---|---:|---|
| `research` | 11 | `understand` (4), `analyze` (3), `evaluate` (2) | 36.4% | `knowledge-deficit` (5), `common-ground` (2), `action-coordination` (1) |
| `project-setup` | 5 | `apply` (2), `understand` (2), `evaluate` (1) | 60.0% | `knowledge-deficit` (3), `action-coordination` (2) |
| `paper-review` | 1 | `analyze` (1) | 0.0% | `knowledge-deficit` (1) |

## Presupposition issues found

| Session | Turn | Issue | Prompt excerpt | Note |
|---|---:|---|---|---|
| `2026-12-05T00-48` | 1 | `ambiguous` | what is the precision of line structure obtainined with ab. initio method in this package, how does it compare with ARC? | 'line structure' is ambiguous between fine-structure splitting and spectral-line/transition energies, causing the assistant to assume fine-structure splitting and compare the wrong quantity (clarified in turn 2). |

## Top patterns

Pi functioned as a fast, independent side-channel across 7 short sessions (17 human turns total): quick definitions (`what is MQDT?`, `what is BBR-PI`), repo housekeeping (`rydberg-autoresearch` GitHub sync and cross-repo status), and adversarial cross-checks against the main Antigravity thread. That cross-check pattern stands out in `knowledge-deficit` (52.9%) and `referential` (64.7%) shares; the December 5 Pi interrogation on whether ab initio Ritz hits 10^-6 directly fed back into Antigravity turn 242 and triggered the MR-RPA and direct Bloch R-matrix push.
