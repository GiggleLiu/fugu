# Can the catalog support independent Ritz fits?

The [catalog plan](../plans/2026-12-10-catalog-from-database-1.md) calls for holding out whole papers when fitting series without published coefficients. At revision `723f606`, no existing alkali isotope and series combination met that condition in the local data.

| Catalog combinations | Published quantum-defect rows identified | Usable primary levels |
| ---: | --- | --- |
| 46 | No | None |
| 20 | Yes | None |
| 4 | Yes | 62 levels in total |

The four populated series are the P doublets of potassium-39 and caesium-133. Each potassium series has 15 levels. The caesium series have 15 and 17 levels. In each case a single paper supplies the levels and the catalog ionization threshold. Holding out that paper would leave no training levels and would also reuse the held-out threshold. Six older potassium entries appear as secondary quotations. Verify the original paper and energy convention before treating these as independent inputs.

## Reproduce

From the repository root run the following commands.

```sh
python3 -m unittest pages.tests.test_audit_ritz_holdout pages.tests.test_build_catalog_energies
python3 tools/audit_ritz_holdout.py
```

The JSON lists row IDs by source, candidate folds, disqualification reasons and excluded inputs. The scope is the existing alkali catalog with identifiable ground states and series metadata. A missing series outside that inventory requires separate review.

The audit requires a primary DOI or arXiv identifier, a citation and a locator. Version aliases stay together. Conflicting identifiers on a normalized citation block a split. Confirm preprint and journal identities manually before fitting. For a prospective two-parameter fit, the screen requires at least three distinct training principal quantum numbers to leave a residual degree of freedom. The paper used for the threshold cannot judge the fit. A within-paper split cannot demonstrate independence across sources.

No coefficients, thresholds, anchors or scores were changed.
