# Data sources, split identifiers and licensing

## Scope of the release

The [MIT license](LICENSE) applies to original software in this repository. Upstream software retains its own terms, including the [Apache-2.0 notice for the historical verl patch](cloud/stage250/NOTICE.md).

We release our original contributions to the split manifests in `splits/`, the evaluation data in `results/` and the root [Croissant metadata](croissant.json) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) to the extent we hold rights in them. See [the data license](LICENSE-DATA.txt). Credit **FinConserve-RL contributors (2026), FinConserve-RL split identifiers and evaluation statistics, version 1.0.0**, retain the license link and indicate any changes. This grant does not cover third-party materials or impose restrictions on public-domain facts.

This release contains identifiers, evaluation statistics, scores and code. The source 10-K filings, PWBM tables, questions, gold answers, evidence documents, model generations and weights are excluded. Download the source material separately under each provider's terms.

## Upstream sources

| Source used | Terms and attribution | Processing in this study |
| --- | --- | --- |
| [Penn Wharton Budget Model, Corporate Effective Tax Rates](https://budgetmodel.wharton.upenn.edu/data-interactives/corporate-effective-tax-rates/), initial release 0.1.0 | The [PWBM license](https://budgetmodel.wharton.upenn.edu/data-interactives/corporate-effective-tax-rates/docs/license_citation.html) waives any rights arising from the compilation under CC0 1.0. This statement is limited to compilation rights. | Use [etr_published.parquet](https://pwbm-website-data.s3.us-east-1.amazonaws.com/etr/production/etr_published.parquet) with the exact [recorded digest](records/cohort.json). The [0.2.0 changelog](https://budgetmodel.wharton.upenn.edu/data-interactives/corporate-effective-tax-rates/docs/changelog.html) records file replacement and revisions to filings and labels. |
| [GGLabYale, Fin-RATE](https://huggingface.co/datasets/GGLabYale/Fin-RATE/tree/284b1b4f6cd1e58574f1f1d17c29b35c6aa72cce) | [Dataset card at the study revision](https://huggingface.co/datasets/GGLabYale/Fin-RATE/blob/284b1b4f6cd1e58574f1f1d17c29b35c6aa72cce/README.md) declares MIT. Individual source documents may carry other rights. | From 143 LT-QA candidates, exclude 15 without a unique issuer mapping. Score 128 questions on 29 issuers. Strict extraction and extraction including prose are separate protocols. |
| [TAT-QA, ACL 2021](https://aclanthology.org/2021.acl-long.254/) | The [pinned README, License section](https://github.com/NExTplusplus/TAT-QA/blob/870accc41953dcde885aabeb963d94aabdc0fbc3/README.md#license) specifies CC BY 4.0 for the dataset. | Select arithmetic test questions with finite numeric targets and a prompt fitting the model context. Retain 699 questions on 276 tables. |
| [SEC issuer mapping](https://www.sec.gov/files/company_tickers.json) | Obtain the file from the SEC in accordance with its [access guidance](https://www.sec.gov/about/webmaster-frequently-asked-questions). | Match Fin-RATE issuers. The exact derived cohort is verified even if the mapping has been updated. |

## Construction and verification

1. Run [the data steps](REPRODUCE.md) on the pinned inputs. [The builder](src/inspect_and_build_data.py) retains complete consolidated four-quarter reconciliations with consistent numeric fields, a statutory anchor and at least two non-Federal detail rows. It chooses the last eligible filing per issuer and year, and pairs consecutive fiscal years only.
2. Remove leading zeros from the issuer CIK. Treat the first eight hexadecimal digits of the MD5 digest of the normalized CIK as an integer and take its remainder modulo ten. Buckets 0–6 form the training split, 7 the validation split, and 8–9 the test split. This is a deterministic group assignment.
3. [Wharton membership](splits/wharton.csv) contains 19,695 train, 2,371 validation and 5,492 test pairs, from 2,362, 293 and 662 disjoint issuers respectively. [Transfer membership](splits/transfer.csv) describes the two external evaluation cohorts. Of 29 Fin-RATE issuers, 16 appear in the Wharton training set and 13 do not. Zero-shot refers to the external task. The external results include an issuer-overlap breakdown.
4. The two files share the fields `dataset`, `split`, `item_key` and `cluster_key`. The last two are deterministic SHA-256 hex digests over UTF-8 strings of the form `namespace/value`. The item namespace is `wharton`, `finrate` or `tatqa`. The input is the original `CIK_previousYear_currentYear` pair ID or source question ID. Issuer groups use `cik/` followed by the decimal CIK without leading zeros. TAT-QA groups use `table/` followed by the table UID. These keys permit matching against independently obtained inputs. They are pseudonymous and can be recomputed from the source data.
5. Rows are sorted by dataset, split and digest. These identifiers are independent of the row indices in the score Parquet. Do not join the files by row position. For Wharton, derive both the item key and the score row index from the same processed test file using [split_ids.py](scripts/split_ids.py) and [export_scores.py](scripts/export_scores.py).

From the repository root, run the first command for a standalone check. The second compares every key to a completed local experiment. The third writes a new copy into an unused directory.

```bash
python -m scripts.split_ids
python -m scripts.split_ids --run "$RUN"
python -m scripts.split_ids --run "$RUN" --out "$RUN/derived/splits"
```

The Croissant 1.0 descriptor uses relative file paths. Download or clone the repository before loading it. It describes the two split manifests, full Wharton summaries, paired contrasts and transfer results. Its generator checks every CSV checksum and loads all five record sets using `mlcroissant==1.1.1`. See [validation commands](REPRODUCE.md).
