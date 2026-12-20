# Table index

Every table and figure of the submitted PDF, and every result that appears only in
the author response, with the script that produces it and the rows of
`outputs/reported_values.csv` that hold its values.

`outputs/reported_values.csv` columns: `section, table_id, row, column, value,
source_file`. The locator is a filter on them. Example:

```bash
awk -F, '$1=="s4_coherence" && $2 ~ /Tab. 9/' outputs/reported_values.csv
```

| paper section | table or figure | what | script | where the values are | rows |
|---|---|---|---|---|---|
| 3 | Tab. 2 | text length by granularity | `analysis/s3_benchmark/length/body_length.py` | `outputs/reported_values.csv` | `section = s3_benchmark`, table_id = Tab. 2 / response body-only compression |
| 3 | Tab. 3 | dataset overview | `analysis/s3_benchmark/corpus/split.py` | `data/scizoom_metadata.csv` | all 44,946 rows |
| 3 | Tab. A15, A16, A17, A18 | paper counts, era split, metadata, keywords | `analysis/s3_benchmark/corpus/split.py` | `data/scizoom_metadata.csv` | all 44,946 rows |
| 4.1-4.3 | Tab. 4 | main results, six systems x three granularities | `analysis/s4_results/generation/benchmark_run.py then analysis/s4_results/generation/benchmark_score.py then analysis/s4_results/aggregate/fair_comparison.py` | `outputs/reported_values.csv` | `section = s4_main_results`, table_id = Tab. 4 / Tab. A2, row contains condition=T0 |
| 4.1-4.3 | Tab. 4 by provenance | Contributions split author-written / model-written | `analysis/s4_results/aggregate/provenance.py` | `outputs/reported_values.csv` | `section = s4_main_results`, table_id = Tab. 4 by target provenance / Tab. 6 |
| 4.1-4.3 | Tab. 6 | author-written against model-written targets | `analysis/s4_results/aggregate/provenance.py` | `outputs/reported_values.csv` | `section = s4_main_results`, table_id = Tab. 4 by target provenance / Tab. 6 |
| 4.1-4.3 | Tab. A2 | input-construction conditions | `analysis/s4_results/generation/generate.py then analysis/s4_results/aggregate/fair_comparison.py` | `outputs/reported_values.csv` | `section = s4_main_results`, table_id = Tab. 4 / Tab. A2, row contains condition=T1..T5 |
| 4.1-4.3 | Tab. A3 | non-LLM baselines and the extractive oracle | `analysis/s4_results/aggregate/fair_comparison_from_existing.py` | `outputs/reported_values.csv` | `section = s4_main_results`, table_id = Tab. A3 |
| 4.1-4.3 | Tab. A4 | fine-tuned LED | `analysis/s4_results/led/train.py then analysis/s4_results/led/infer.py` | `outputs/reported_values.csv` | `section = s4_main_results`, table_id = Tab. A4 |
| 4.1-4.3 | Tab. A7 | output factual consistency | `analysis/s4_results/aggregate/provenance.py` | `outputs/reported_values.csv` | `section = s4_main_results`, table_id = Tab. A7 |
| 4.1-4.3 | Tab. A20-A22 | domain-specific metrics | `analysis/s4_results/generation/score_generations.py` | `outputs/reported_values.csv` | `section = s4_main_results`, table_id = Tab. 4 / Tab. A2, column in meteor, bertscore |
| 4.4 | Tab. 5 | human evaluation of model-written contributions | `analysis/s4_validation/audit/sample.py then analysis/s4_validation/audit/agreement.py` | `outputs/reported_values.csv` | `section = s4_validation`, table_id = Tab. 5 |
| 4.4 | Tab. 5 agreement | kappa, weighted kappa, Gwet's AC1 | `analysis/s4_validation/audit/agreement.py` | `outputs/reported_values.csv` | `section = s4_validation`, table_id = Tab. 5 agreement |
| 4.4 | Tab. A6 | contribution span removed from the input | `analysis/s4_validation/coverage/generate.py then analysis/s4_validation/coverage/aggregate.py` | `outputs/reported_values.csv` | `section = s4_validation`, table_id = Tab. A6 |
| 4.4 | Tab. A12 | coverage of the author list | `analysis/s4_validation/coverage/score.py then analysis/s4_validation/coverage/aggregate.py` | `outputs/reported_values.csv` | `section = s4_validation`, table_id = Tab. A12 |
| 4.4 | Tab. A14 | target verification with MiniCheck | `analysis/s4_validation/audit/agreement.py` | `outputs/items/audit_items.csv` | all 18 rows |
| 4.5 | Tab. 8 | formulaic trigrams | `analysis/s4_findings/linguistic/trigram_splithalf.py` | `outputs/reported_values.csv` | `section = s4_linguistic`, table_id = Tab. 8 |
| 4.5 | Tab. A8 | style-to-score regression | `analysis/s4_findings/linguistic/style_regression.py` | `outputs/reported_values.csv` | `section = s4_linguistic`, table_id = Tab. A8 |
| 4.5 | Tab. A9 | within-earlier-period placebo contrast | `analysis/s4_findings/linguistic/linguistic.py` | `outputs/reported_values.csv` | `section = s4_linguistic`, table_id = Tab. A9 / response effect sizes |
| 4.5 | Tab. A24 | per-venue linguistic shift | `analysis/s4_findings/linguistic/linguistic.py` | `outputs/reported_values.csv` | `section = s4_linguistic`, table_id = Tab. A24 |
| 4.5 | Appendix lexicons | the 36 hedging terms and the 35 formulaic phrases | `analysis/s4_findings/linguistic/linguistic_published.py` | `outputs/items/lexicons.csv` | all rows, column list |
| 4.6 | Tab. 7 | cross-level entailment | `analysis/s4_findings/coherence/hierarchy.py then analysis/s4_findings/coherence/hierarchy_aggregate.py` | `outputs/reported_values.csv` | `section = s4_coherence`, table_id = Tab. 7 / Tab. A5 / Tab. A23 |
| 4.6 | Tab. A5 | cascaded against joint generation | `analysis/s4_findings/coherence/hierarchy_aggregate.py` | `outputs/reported_values.csv` | `section = s4_coherence`, table_id = Tab. 7 / Tab. A5 / Tab. A23 |
| 4.6 | Tab. A23 | abstract-to-contribution entailment | `analysis/s4_findings/coherence/entailment_crosslevel.py` | `outputs/reported_values.csv` | `section = s4_coherence`, table_id = Tab. 7 / Tab. A5 / Tab. A23, row contains direction=abs2contrib |
| 4.6 | Tab. 9 | cross-granularity retrieval, author targets | `analysis/s4_findings/coherence/retrieval.py` | `outputs/reported_values.csv` | `section = s4_coherence`, table_id = Tab. 9 / Tab. A25, row contains contrib_source=rule_validated |
| 4.6 | Tab. A25 | retrieval on model-written targets | `analysis/s4_findings/coherence/retrieval.py` | `outputs/reported_values.csv` | `section = s4_coherence`, table_id = Tab. 9 / Tab. A25, row contains contrib_source=llm_generated |
| 4.6 | Tab. 10 | embedding similarity | `analysis/s4_findings/coherence/retrieval.py` | `outputs/reported_values.csv` | `section = s4_coherence`, table_id = Tab. 10 |
| 4.6 | Fig. 4 | UMAP of the three granularities | `analysis/s4_findings/coherence/retrieval.py` | `outputs/reported_values.csv` | `section = s4_coherence`, table_id = Tab. 10, the similarity values behind the figure |
| 4.7 | Tab. A13, A19 | era analysis, and the full cross-era table | `analysis/s4_findings/era/era.py` | `outputs/reported_values.csv` | `section = s4_era`, table_id = Tab. A13 / Tab. A19 |
| response | format pass rates per attempt | how often the published run needed a retry | `analysis/s4_results/aggregate/fair_comparison_from_existing.py` | `outputs/reported_values.csv` | `section = s4_main_results`, table_id = response format pass by attempt |
| response | ranking stability | Kendall tau against the published order | `analysis/s4_results/aggregate/fair_comparison.py` | `outputs/reported_values.csv` | `section = s4_main_results`, table_id = response ranking stability |
| response | coverage ceiling | what the Stage-3 input can entail at all | `analysis/s4_validation/controls/baseline_aggregate.py` | `outputs/reported_values.csv` | `section = s4_validation`, table_id = response coverage ceiling |
| response | list similarity | author list against regenerated list | `analysis/s4_validation/controls/listsim.py` | `outputs/reported_values.csv` | `section = s4_validation`, table_id = response list similarity |
| response | blinded package composition | venue x era x arm counts only | `analysis/s4_validation/audit/package.py` | `outputs/reported_values.csv` | `section = s4_validation`, table_id = response blinded package composition |
| response | body-only compression | ratios over the body rather than full_text | `analysis/s3_benchmark/length/body_length.py then analysis/s3_benchmark/length/body_length_validate.py` | `outputs/reported_values.csv` | `section = s3_benchmark`, table_id = response heuristic validation, and column ratio_body_over_* |
| response | zero-occurrence share | abstracts containing none of the phrases | `analysis/s4_findings/linguistic/linguistic_extra.py` | `outputs/reported_values.csv` | `section = s4_linguistic`, table_id = response zero-occurrence share |
| response | acceptance-matched era contrast | era effect on accepted papers only | `analysis/s4_findings/linguistic/linguistic.py` | `outputs/reported_values.csv` | `section = s4_linguistic`, table_id = response acceptance-matched era |
| response | topic share and claim markers | LLM-topic share, era effect by stratum | `analysis/s4_findings/linguistic/style_regression.py` | `outputs/reported_values.csv` | `section = s4_linguistic`, table_id = response topic share, response era by topic and claims |
| response | trigram selection on disjoint halves | held-out rate ratios and the in-sample inflation | `analysis/s4_findings/linguistic/trigram_splithalf.py` | `outputs/reported_values.csv` | `section = s4_linguistic`, table_id = Tab. 8, Tab. 8 by venue |
| response | gallery-size sweep | which gallery reproduces the published R@1 | `analysis/s4_findings/coherence/retrieval.py --gallery-sweep` | `outputs/reported_values.csv` | `section = s4_coherence`, table_id = Tab. 9 gallery-size sweep |
| response | reading the whole paper | four input conditions for a current model | `analysis/s4_findings/response/bodies.py then analysis/s4_findings/response/crosslevel.py then analysis/s4_findings/response/aggregate.py` | `outputs/reported_values.csv` | `section = response`, all four table_ids |
| response | the protocol as run | what the published zero-shot run actually did | `analysis/s4_results/generation/protocol_as_run.py` | `docs/PROTOCOL_AS_RUN.md` | all sections |
| response | condition inventory | every condition and where its files live | `analysis/common/conditions.py` | `outputs/reported_values.csv` | `section = s4_main_results`, table_id = response condition inventory |

## Item-level files

In `outputs/items/`, five files, kept only where the item list is itself the claim.

| file | what |
|---|---|
| `outputs/items/audit_items.csv` | every item either annotator rated Partially supported, and every item the automatic checker calls unsupported. The `type` column says which list a row comes from |
| `outputs/items/trigrams_selected.csv` | the 100 formulaic trigrams selected on each disjoint half, before and after the topic filter. The `half` and `filter` columns say which ranking a row belongs to |
| `outputs/items/lexicons.csv` | both lexicons as literals, with the match rule for each entry |
| `outputs/items/reference_heuristic_sample.csv` | the 100 papers hand-checked for the reference-section heuristic |
| `outputs/items/contradiction_cases.csv` | the contradiction pairs behind the cross-level consistency numbers |

## Running a section

```bash
export SCIZOOM_ROOT=/path/to/a/working/directory
bash scripts/reproduce.sh s4_linguistic              # one section
bash scripts/reproduce.sh all                        # every CPU step
bash scripts/reproduce.sh s4_coherence --show-gpu    # the GPU stages, not run
```

The section names `reproduce.sh` takes are the paper's sections, which are also the
`section` column of `outputs/reported_values.csv`. They do not map one-to-one onto
the `analysis/` directories, which group those sections five or fewer to a folder:

| reproduce.sh section | code lives in |
|---|---|
| `s3_benchmark` | `analysis/s3_benchmark/` |
| `s4_main_results` | `analysis/s4_results/` |
| `s4_validation` | `analysis/s4_validation/` |
| `s4_linguistic` | `analysis/s4_findings/linguistic/` |
| `s4_coherence` | `analysis/s4_findings/coherence/` |
| `s4_era` | `analysis/s4_findings/era/` |
| `response` | `analysis/s4_findings/response/` |

