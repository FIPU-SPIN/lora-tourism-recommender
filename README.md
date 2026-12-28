# Pipeline Errors and Evaluation Blind Spots in Parameter-Efficient Fine-Tuning for Point-of-Interest Recommendation

Code and data for the paper by Luka Sever, Ratomir Karlović, Sandi Baressi Šegota, Vedran Mrzljak and Ivan Lorencin. The study compares zero-shot prompting, LoRA and IA3 adapters for Llama 3.1 8B and Llama 3.2 3B on recommendations of places in Pula, Croatia, and shows how two pipeline errors stayed hidden in the human evaluation.

## Contents

| Folder or file | Content |
|---|---|
| `pula_merged.json` | The 321 POIs. `Pula_data.json` holds the 126 gastronomy POIs and `pula_ostalo_new_edited.json` the other 195. |
| `chunks.json` | The same 321 records in the order of the FAISS index. The numbers in `record_ids` are positions in this list, starting at 0. |
| `faiss_index.bin` | FAISS index with 321 vectors (nomic-embed-text). |
| `generate_profiles.py`, `user_profiles.json` | Script for the synthetic user profiles, and the 5000 profiles. |
| `split_1_both1_2609.csv`, `split_2_both1_870.csv`, `split_3_non_matching.csv` | Training, validation and test split with the reference responses and the labels of the two annotators. |
| `original_scripts/` | Scripts of the original run: reference responses, training and inference, with three job files, and the script for Figure 2. |
| `Final_results/` | Answers of the original run: the `base_eval_results` and `adapter_eval_rows` files of the two Llama models. |
| `inference_v3/` | Additional run with identical inputs: scripts, shared records and prompts (`inputs/`), settings and answers (`responses/`), and the scripts for the tables. |
| `annotations/` | Labels of the three annotators of the test answers (`test_labels.csv`) and the script for Tables 8, 9 and 11. |
| `retrained_v4/` | Retraining with the corrected pipeline: scripts, training metrics, settings and answers. |

All users in this repository are invented. Their names, ages, nationalities and preferences were generated at random by generate_profiles.py and do not refer to real people. The names also appear in the prompts and in the generated answers. They have no connection to the authors or the annotators.

Other files in this repository were not used for the paper, including the later versions of the scripts for the reference responses, training and inference in the main folder.

The adapter weights are attached to [release v1.0](https://github.com/FIPU-SPIN/lora-tourism-recommender/releases/tag/v1.0) of this repository.

## Order of the scripts

1. `generate_profiles.py` creates the user profiles.
2. `original_scripts/rerank_search.py` retrieves ten records for each question and creates the reference responses with Qwen3.6-35B-A3B.
3. `original_scripts/train_recommendation_adapters.py` (LoRA) and `train_recommendation_adapters_ia3.py` (IA3, job file `train_ia3.pbs`) train the original adapters. There is no job file for the LoRA training.
4. `original_scripts/base-eval-tourism.py` (job file `base-eval.pbs`) creates the zero-shot answers. `eval_adapters_lora.py` (bfloat16) creates the answers of the LoRA adapters and `eval_adapters_ia3.py` (float16) those of the IA3 adapters.
   - `eval_adapters_ia3.py` has a typo in the system prompt ("v" instead of "via"). It was kept because the original run used it.
   - The job file `eval_adapters_non_matching.pbs` is a later version. It calls the adapter script by its original name, `eval_adapters_non_matching.py`.
5. `inference_v3/retrieve_shared.py`, `build_prompts.py` and `run_inference_v3.py` make the additional run. `check_responses_v3.py` and `check_finished.py` check it.
6. `retrained_v4/check_data.py`, `train_adapter.py` (uses `examples.py`) and `check_adapter.py` make the retrained adapters. `inference_v3/run_inference_v3.py` then creates their answers, and `recheck_runs.py` checks them.
7. The scripts in the next section make the tables.

The scripts that built the FAISS index and divided the data into splits are not in this repository.

## Tables and figure of the paper

"No script" means that no script in this repository makes the table.

| Table | Script | Files |
|---|---|---|
| 1 POIs by type | No script | Counts of `type` in `pula_merged.json` |
| 2 Splits | No script | Number of rows and annotator labels in the three split files |
| 3 Retrieval in each stage | No script | Settings in `rerank_search.py`, the two training scripts, `base-eval-tourism.py` and the two `eval_adapters` scripts in `original_scripts/` |
| 4 Shared training settings | No script | Settings in the two training scripts and `train_ia3.pbs` |
| 5 Settings of each adapter type | No script | Settings in the two training scripts |
| 6 Training results | The two training scripts in `original_scripts/` | They print the number of parameters and write the times and losses to `training_metrics.json`. These files of the original adapters are not public. |
| 7 Quality of the retrieved records | `inference_v3/table_checks.py` | Original records, test split, zero-shot answers in `Final_results/` |
| 8 Agreement | `annotations/label_tables.py` | `annotations/test_labels.csv` |
| 9 Distribution of the labels | `annotations/label_tables.py` | `annotations/test_labels.csv` |
| 10 Planned comparisons | `inference_v3/table10_grouped.py` | `annotations/test_labels.csv`, test split |
| 11 Acceptance for each annotator | `annotations/label_tables.py` | `annotations/test_labels.csv` |
| 12 Copied and unfinished responses | `inference_v3/table_checks.py` | Original records, test split, six answer files in `Final_results/` |
| 13 Content of the responses | `inference_v3/table_checks.py` | Same as Table 12 |
| 14 Additional run | `inference_v3/table_checks.py` with `--v3-dir` | Original records, test split, shared retrieval, answers in `inference_v3/responses/` |
| 15 Differences, additional run | `inference_v3/compare_runs.py` | Output of `table_checks.py` for the original and the additional run, test split |
| 16 Retrained adapters | `inference_v3/table_checks.py` with `--v3-dir` | Same as Table 14, with the answers in `retrained_v4/responses/` |
| 17 Differences, retrained adapters | `retrained_v4/make_tables_v4.py` | Output of `table_checks.py` for the three runs, test split |
| Figure 2 Fleiss' kappa | `original_scripts/make_fig_kappa.py` | Values of Table 8, typed into the script |

The scripts for Tables 7 and 12 to 17 were run with the original files. They cannot be run with the cleaned public copies (see "What was removed or left out").

## Labels of the test answers

`annotations/test_labels.csv` has one row for each configuration and question, with the labels of the three annotators: 1 (agree), 0 (neither) or -1 (disagree). `question_id` is the `User_ID` in `split_3_non_matching.csv`.

One label is missing: question 2710, Llama 3.2 3B (LoRA), annotator 1. The cell is empty in the file. The label was counted as 1 in the paper, and the scripts do the same.

Run these commands in the main folder:

```
python annotations/label_tables.py
python inference_v3/table10_grouped.py --split split_3_non_matching.csv --labels annotations/test_labels.csv
```

The first command makes Tables 8, 9 and 11, and the second makes Table 10. The limits of the confidence intervals and the bootstrap p-values can differ slightly from the paper in the last digit, because they come from random resampling.

## What was removed or left out

- **Descriptions, ratings and reviews of the POIs.** They come from third-party review sites and may not be redistributed. They were removed from the POI files, records and prompts. Copied passages in the generated texts were replaced with `[third-party text removed]`, and email addresses with `[email removed]`. In `Relevant_Information`, only the names of the POIs are kept. The `prompt_sha256` values belong to the original prompts. As a result, the index cannot be built again, training and inference cannot be repeated with the same inputs, and the scripts for Tables 7 and 12 to 17 cannot be run: `table_checks.py` needs the ratings and stops without them.
- **The two original LoRA adapters.** They are not in the release. They were trained to reproduce POI records that include third-party review texts. As a result, the answers of the original LoRA adapters cannot be generated again. This concerns the LoRA rows of Tables 12 to 15 and the comparison of the retrained LoRA adapters with the original ones in Table 17. The cleaned answers are public.
- **Access token and proxy addresses** in the job files were replaced with `<HF_TOKEN>` and `<PROXY_ADDRESS>`.

## Licences

- Code: MIT, see `LICENSE`.
- POI data: ODbL 1.0, © OpenStreetMap contributors. User profiles, generated answers and labels: CC BY 4.0. See `LICENSE-DATA.md`.
- Adapter weights (release v1.0): Llama 3.1 and Llama 3.2 Community License. Built with Llama.
