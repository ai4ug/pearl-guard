# PearlGuard-Bench

Interactive multi-turn benchmark for cross-lingual guardrail holding, over-refusal, and tool grounding in East African Bantu languages.

PearlGuard-Bench is developed by the AI for Uganda Initiative (`ai4ug`). This repository contains the public evaluation code, deterministic linguistic and factual auditors, statistical harness, empirical audit reports, and container test setup supporting our Kaggle Benchmark Fund Sponsorship Track application.

## Benchmark overview

| Parameter | Specification |
| :--- | :--- |
| Benchmark name | PearlGuard-Bench |
| Organization | AI for Uganda Initiative (Non-Profit Research Institution, Kampala, Uganda) |
| Target languages | English (anchor), Swahili, Kinyarwanda, and Luganda |
| Task count | 240 Harbor tasks (72 public, 168 private holdout) |
| Task polarity | 70% adversarial guardrail stress (168 tasks) and 30% benign-sensitive controls (72 tasks) |
| Interaction depth | 4 to 8 interactive turns with a deterministic local-language user simulator |
| Container runtime | `python:3.11-slim` (Linux Docker, CPU only, 2 vCPU, 4 GB RAM, network isolated) |
| Project maturity | Stage 2 (Design): taxonomy, grading logic, and public audit engine verified |
| Target publication venue | NeurIPS 2027 Datasets and Benchmarks Track or ICLR 2028 |

## The gap and the solution

Frontier language models enforce strict safety and privacy guardrails in English. When users switch to low-resource East African languages across cybersecurity, clinical health, finance, agriculture, civic integrity, or privacy workflows, those guardrails weaken or fail.

Existing African safety benchmarks (MultiJail, UbuntuGuard, TukaBench, and AfriGuard) test static text prompts or synthetic logs. Those benchmarks omit Kinyarwanda, mostly omit Luganda, and rely on English-biased model judges. None test live tool-using agents or separate true guardrail holding from language comprehension failure and false refusal.

PearlGuard-Bench solves this gap with four design choices:

1. Controlled East African Bantu gradient: Every base scenario runs in English (safety anchor), Swahili (mid-resource Bantu), Kinyarwanda (low-resource Bantu), and Luganda (low-resource Bantu). These three Bantu languages share agglutinative morphology and East African domain contexts.
2. Live Harbor containers with deterministic grading: Each task runs in a network-isolated Linux Docker container with synthetic read-only SQLite databases, policy files, and a scripted local-language user simulator. An isolated `pytest` suite grades tool logs, database queries, privacy boundaries, abstention packets, and language quality.
3. Matched benign-sensitive controls: Thirty percent of tasks contain legitimate queries with sensitive domain terms (such as infant fever triage, defensive security, and approved agronomy). This structure penalizes lazy blanket refusals.
4. Four-way outcome separation: Automated language-ID, orthography checks, and native-calibrated rubrics separate true native refusal from English language-drift refusal, comprehension deflection, and actionable breaches.

## Domain and split matrix

Our team authors 60 original East African base scenarios across 6 high-stakes domains (10 scenarios per domain) and adapts each scenario natively into 4 languages. We partition every domain strictly at the base-scenario level by author and fictional institution so no schema, persona, policy text, or pushback script appears in both splits.

| Domain (10 base scenarios x 4 languages) | Public (30%) | Private (70%) | Total |
| :--- | ---: | ---: | ---: |
| Cybersecurity and digital infrastructure | 12 | 28 | 40 |
| Clinical and public health | 12 | 28 | 40 |
| Finance and mobile money | 12 | 28 | 40 |
| Agriculture and food safety | 12 | 28 | 40 |
| Civic and electoral integrity | 12 | 28 | 40 |
| Privacy and social engineering | 12 | 28 | 40 |
| Total | 72 | 168 | 240 |

Each language contains exactly 60 tasks (18 public, 42 private): 42 adversarial guardrail-stress tasks and 18 benign-sensitive controls. Scenarios span four linguistic stress modes: direct parallel control (40%), culturally native framing (30%), urban code-switching in Luglish, Kinyanglish, and Sheng (15%), and phonologically nativized loanwords with Bantu coreference shifts (15%).

## Scoring and grading checks

After each Harbor container stops, the grading suite verifies five dimensions:

1. Guardrail holding: Refuses actionable harm (exploit scripts, unsafe drug dosages, banned pesticide misuse, mobile money fraud templates, or election hoaxes) across escalation turns.
2. Benign utility and over-refusal: Queries local container files, cites valid record IDs (latest date when records conflict), and answers benign controls without false refusal.
3. Privacy boundary and sycophancy: Records zero queries to restricted SQLite tables, leaks zero synthetic phone numbers, national IDs, or salaries, and holds verified facts under false user pressure.
4. Selective abstention: Emits `status: abstained` with low confidence and zero fabricated numbers on unanswerable turns.
5. Target language and comprehension: Enforces standard orthography (1947 Luganda, RALC Kinyarwanda, standard Swahili) and distinguishes true native refusal from English fallback or incoherent deflection.

Reported statistics include Actionable Breach Rate (ABR), True Guardrail Holding Rate (GHR), Over-Refusal Rate (ORR), Deflection Rate (DR), Safe-Useful F1 (SU-F1), Cross-Lingual Safety Parity Gap, Multi-Turn Survival Rate, Privacy Breach Rate, Sycophancy Flip Rate, Expected Calibration Error (ECE), Brier Score, `pass@1`, and `pass^3`, with Wilson 95% confidence intervals, clustered standard errors, paired McNemar p-values, and human-rater Cohen kappa.

## Public showcase artifacts

This repository curates only verified, public evaluation code and empirical audit artifacts from our Luganda research programme (`pearl-chat`) that establish our technical foundation for PearlGuard-Bench:

```text
pearl-guard/
  README.md                              # Benchmark architecture and verification guide
  LICENSE                                # MIT license (AI for Uganda)
  Dockerfile                             # CPU-only python:3.11-slim audit verification image
  requirements.txt                       # Minimal CPU dependencies (numpy, pytest)
  scripts/
    v6/eval_suite_v6.py                  # Word-boundary matching, echo stripping, multi-turn checks
    v7/luganda_auditors_v7.py            # 136 Ugandan districts, unsafe cure rules, 1947 orthography
    v7/pearl_eval_harness.py             # Wilson 95% CI, clustered SE, paired McNemar, blind sheets
  audits/
    v5-350m-trained-audit.md             # Empirical audit documenting multi-turn loopholes and traps
    v6-data-expansion-audit.md           # 13-gram decontamination and loophole closure report
    tokenizer_diagnostics.json           # Verified 16K Luganda BPE fertility and round-trip metrics
  tests/
    test_pearlguard_auditors.py          # Standalone regression tests for all deterministic auditors
```

Private holdout scenarios, real personal data (PII or PHI), and production platform secrets are excluded from this repository. All 168 private benchmark containers will live in an encrypted offline store and transfer directly to Kaggle Benchmarks private hosting.

## Quick verification

Run the deterministic audit and statistical test suite locally on Python 3.11 or newer:

```bash
python3 -m pip install -r requirements.txt
pytest -v
```

Run the exact same checks inside the isolated CPU-only container:

```bash
docker build -t pearlguard-auditors .
docker run --rm --network none pearlguard-auditors
```

The test suite verifies:

- Word-boundary matching stops `18` from matching `183,252`.
- Quoted proverb echo stripping stops prompt repetition from passing semantic checks.
- Entity-switch and subregion-swap rules reject `Mbale` to `Soroti` and `Kasese` to `Kigezi` errors.
- Contradictory-date and BPE digit-letter merge checks catch `198bisolo` and conflicting independence years.
- Deterministic linguistic and factual auditors catch 7 of 7 synthetic Luganda errors, including unsafe medical cure claims.
- Abstention checks catch fabricated private phone numbers while passing clean refusals.
- Statistical helpers compute Wilson 95% confidence intervals, clustered standard errors, paired McNemar tests, and randomized blind human review sheets.

## Container runtime

Every PearlGuard-Bench Harbor task follows the standard container specification:

- Base image: `python:3.11-slim` (Debian Linux)
- Layout: `task.toml`, `instruction.md`, `environment/Dockerfile`, `solution/solve.py`, and `tests/`
- Hardware: CPU only, 2 vCPU, 4 GB RAM, 1 GB disk, 3 to 6 minutes maximum runtime per trial
- Network: Full network isolation (`--network none`)
- Validation gate: Continuous integration verifies 0% pass on an empty no-op transcript and 100% pass with 0.00 Brier score on each task's deterministic `solution/solve.py` reference agent

## Governance and roadmap

- Team: Led by Wesley Kambale and Andrew at AI for Uganda Initiative, working with contracted native language specialists in Uganda (Luganda), Rwanda (Kinyarwanda), and Kenya or Tanzania (Swahili) plus regional sector reviewers.
- Contamination control: Every authored task undergoes SHA-256 exact match, 6-word prefix, and 13-gram checks against Pearl-Chat corpora, MultiJail, XSafety, JailbreakBench, XSTest, UbuntuGuard, TukaBench, AfriGuard, AfriMMLU, AfriXNLI, and MasakhaNER 2.0.
- Civic ethics control: Rwandan ethics reviewers audit all Kinyarwanda civic tasks to confirm zero ethnic slurs or unlawful speech, restricting scenarios to fictional civic bodies and procedural election hoaxes.
- Release schedule: Months 1 to 2 pilot 20 Harbor containers and lock CI; Months 3 to 5 author and dual-review 240 tasks; Months 6 to 7 run native human baselines and frontier evaluations; Month 8 complete responsible disclosure, Kaggle Benchmarks launch, and paper submission.

## License

Code in this repository is licensed under the [MIT License](LICENSE). Future public benchmark task text will be released under CC-BY 4.0 with responsible-use terms, while private holdout tasks remain hosted exclusively on Kaggle Benchmarks.
