# DCR Refinement — Replication Package

This repository contains a Python implementation of DCR graph refinement, the authored benchmark, and records from the experiments comparing Direct, Single-agent, and Three-role editing. The verifier checks DCR execution, protected rules, test scenarios, and reachable states.

| Experiment | Material | Archived scale |
|---|---|---:|
| Three-method comparison | 30 authored cases, evenly split across clear, ambiguous, and conflicting requests | 180 method runs |
| First-round edit comparison | 16 local-model derivatives and 14 authored cases | 120 method runs |
| Check and repair | Frozen first-turn candidates from the clear-case ablation | 19 available candidates |
| External base graphs | Two upstream DCR graphs, six authored requests | 18 method runs |
| Runtime exceptions | Synthetic paired-order scenarios | 20 checkpoints, 60 policy decisions |
| BPI Challenge 2019 | Purchase-item event sequences, aggregated counts, and configured graphs | 168,180 eligible items, 500 stratified traces |

## Review the archived results

- [Thirty benchmark cases](benchmark/novel30.json) contain the starting graphs, requests, simulated replies where applicable, and offline scoring targets. The runner in `novel_thirty_experiment.py` uses the same cases from `novel_thirty_cases.py`.
- [Main run records](dcr_refinement/results/three_arm_prompt_20261110T151646Z_d129e49b/summary.json) and [experiment manifest](dcr_refinement/results/three_arm_prompt_20261110T151646Z_d129e49b/manifest.json) provide per-run outcomes, response counts, timings, and model settings. The `recorded_api_responses` field counts response artifacts from the original run, including replies before a run error. Archived correctness totals were **36/60**, **40/60**, and **48/60**, respectively.
- [First-round edit results](benchmark/first_round_results.json) use neutral case identifiers. The original local inputs and their graph fragments require a separately authorized copy of `data/normal`.
- [External results](outputs/dcr_experiments_20261201/public_results.json), [runtime results](outputs/dcr_runtime_20261201/runtime_results.json), and [BPI results](outputs/dcr_bpi2019_20261201/bpi_results.json) contain the remaining evaluation records.

## Reproduce locally

Run the commands from the repository root with Python 3.11 or newer. The experiment runners use the standard library.

```sh
python -m unittest discover -s dcr_refinement/tests
python outputs/dcr_runtime_20261201/run_replay.py
python outputs/dcr_bpi2019_20261201/run_bpi.py evaluate
python -m dcr_refinement.verification_feedback_study --gate-only --output reproduced
```

BPI `evaluate` uses the included compact screening results and saved configured graphs. For fresh screening, download the official XES and run `python outputs/dcr_bpi2019_20261201/run_bpi.py screen --log PATH_TO_XES` first. Screening rewrites the local screening file. The released screening file replaces source-linked case hashes with sequential IDs and retains event ordering and counts.

To rebuild the paper tables and heatmap, install `requirements-figures.txt` and run the following commands. The archived graphics used Windows Arial and Times New Roman. Other systems use ReportLab's built-in fonts when these fonts are unavailable.

```sh
python -m pip install -r requirements-figures.txt
python outputs/dcr_paper_tables_20261203/build_tables.py
python outputs/dcr_experiments_20261201/build_results.py
```

## Run the model-backed experiments

Set your own `DEEPSEEK_API_KEY` in the environment. The archived API identifier is `deepseek-flash`. The recorded settings were temperature 0, maximum output length 4096 tokens, thinking disabled, and a 90-second timeout. A live rerun can differ from the archived records and incurs API charges.

```sh
python -m dcr_refinement.novel_thirty_experiment --comparison-only --repetitions 2 --output reproduced
python -m dcr_refinement.verification_feedback_study --output reproduced
```

For the external base-graph experiment, download the ZIP from the [upstream DCR repository](https://github.com/lindner-jonas/discovery_DCR_from_Text/archive/refs/heads/main.zip). The preparation command checks the source XML files against the hashes in the archived protocol and reconstructs the benchmark locally. The second command runs the resulting six tasks.

```sh
python outputs/dcr_experiments_20261201/run_public.py --prepare --archive PATH_TO_ZIP
python outputs/dcr_experiments_20261201/run_public.py
```

## Data sources and licenses

- Original Python code, authored DCR benchmark, and original documentation are available under the [MIT License](LICENSE). The scopes of the third-party sources below are separate.
- The two external reference graphs are Expense Handling and Design Approval from [Lindner and López-Acosta, *Discovering Declarative Processes in Textual Descriptions using Large Language Models*](https://orbit.dtu.dk/en/publications/discovering-declarative-processes-in-textual-descriptions-using-l/). The release provides screening metadata, authored tasks, and results. Obtain the baseline graph XML from the [upstream gold standard](https://github.com/lindner-jonas/discovery_DCR_from_Text/tree/main/2_Gold_Standard).
- BPI Challenge 2019 is by Boudewijn van Dongen (2019), [4TU.ResearchData](https://data.4tu.nl/articles/dataset/BPI_Challenge_2019/12715853), DOI [10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The release includes derived sequences and counts after eligibility screening and activity coding. Download the full XES from the original record.
