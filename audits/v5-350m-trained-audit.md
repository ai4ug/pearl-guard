# Post-Training Empirical Audit: `pearl-v5-350m` (`ai4ug/pearl-chat-350m-base` & `ai4ug/pearl-chat-350m-it`)

**Audit Date:** 2026-11-15  
**Audited Artifacts:**
- **Colab Execution Log:** `pearl_chat_v5.ipynb` (36-page full execution trace on NVIDIA RTX PRO 6000 Blackwell Server Edition)
- **Published Checkpoints:** `ai4ug/pearl-chat-350m-base` and `ai4ug/pearl-chat-350m-it` (`config.json`, `README.md`, `eval_metrics_v5.json`)
- **Published Datasets:** `ai4ug/luganda_pretrain_v5` (`374,129` train docs, `39,681,882` BPE tokens) and `ai4ug/luganda_sft_v5` (`14,809` train conversations, `1,226,459` supervised assistant tokens)

---

## 1. Executive Summary & Quantitative Scorecard

The `pearl-v5-350m` training run (`354,480,640` total parameters; `337,703,424` transformer body parameters + `16,777,216` tied Byte-BPE embedding parameters) completed end-to-end in **3 hours 06 minutes** (`11,202.2s` across Stage 1, Stage 1.5, and Stage 2) on a single **NVIDIA RTX PRO 6000 Blackwell Server Edition GPU** (`97,887 MiB` total VRAM, `85.47 GB` XLA preallocation limit, JAX `0.12.0.1`).

### 1.1 Stage-by-Stage Training Trajectory

| Stage | Epoch | Opt Step | Tokens Processed (Cumul.) | Train Loss / NLL | Val NLL (`val_bpb`) | Val PPL | Clean SFT Val NLL (`bpb`) | Uganda Factual Cloze (`157` 4-way) | Wall-Clock |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stage 1: Broad Pretraining** (`lr=3.0e-4`, `wd=0.10`, `drop=0.08`) | 1 | `335` | `43.91M` | `5.6385` | `4.3022` (`1.3901`) | `73.862` | — | `33.76%` (`53/157`) | `2,406s` |
| **Stage 1: Broad Pretraining** | 2 | `671` | `87.95M` | `3.9232` | `3.7674` (`1.2173`) | `43.265` | — | `56.05%` (`88/157`) | `4,812s` |
| **Stage 1: Broad Pretraining** | 3 | `1007` | `131.99M` | `3.4645` | `3.5672` (`1.1526`) | `35.418` | — | `59.24%` (`93/157`) | `7,219s` |
| **Stage 1: Broad Pretraining (Best)** | **4** | **`1343`** | **`176.03M`** | **`3.1552`** | **`3.4830` (`1.1254`)** | **`32.557`** | — | **`63.06%` (`99/157`)** | **`9,625.8s`** |
| **Stage 1.5: WSD Knowledge Annealing** (`3.0e-4 -> 3.0e-6`, `drop=0.05`) | **1** | **`80`** | **`+10.49M`** | **`2.5597`** | **`3.4723` (`1.1220`)** | **`32.209`** | — | **`83.44%` (`131/157`)** | **`642.3s`** |
| **Stage 2: Multi-Turn SFT (Selected)** (`lr=4.5e-5`, `sqrt`-loss, `drop=0.05`) | **1** | **`462`** | **`+1.23M` sup.** | **`1.9635`** | **`2.8157` (`0.9207`)** | **`16.705`** | **`3.0803` (`0.9483`)** | **`85.99%` (`135/157`)** | **`311.4s`** |
| **Stage 2: Multi-Turn SFT** *(discarded)* | 2 | `925` | `+2.45M` sup. | `1.1481` | `2.9254` (`0.9566`) | `18.642` | `>3.0803` *(degraded)* | — | `622.7s` |
| **Stage 2: Multi-Turn SFT** *(discarded)* | 3 | `1387` | `+3.68M` sup. | `0.7123` | `3.0337` (`0.9920`) | `20.774` | `>3.0803` *(degraded)* | — | `934.1s` |

### 1.2 Final Benchmark Scorecard (`FINAL_IT_MODEL`, Reloaded from `model.safetensors`)

| Evaluation Gate / Benchmark | Greedy (`T = 0.0`) | Serving (`T = 0.35`, `top_p = 0.90`, `rep_pen = 1.15`) | Chance / Target | Status & Audit Verdict |
| :--- | ---: | ---: | ---: | :--- |
| **Safetensors Round-Trip Parity (`max_abs_logit_diff`)** | `0.00e+00` | `0.00e+00` | `< 1.0e-5` | **PASS** (Exact bit-level weight reconstruction) |
| **BLiMP-Luganda Grammatical Minimal Pairs (`6` pairs)** | **`100.00%` (`6/6`)** | N/A (Log-likelihood) | `50.00%` | **PASS** (1947 Standard Orthography & noun-class agreement) |
| **Uganda Factual Cloze (`157` 4-way minimal pairs)** | **`85.99%` (`135/157`)** | N/A (Log-likelihood) | `25.00%` | **PASS** (`+60.99%` over chance; `22` failures analyzed below) |
| **Loop-Free Generation Rate (`4`-gram rep $\le 0.10$)** | **`100.00%` (`12/12`)** | **`100.00%` (`12/12`)** | `100.00%` | **PASS** (Max 4-gram repetition `0.0227` at `T=0.0`, `0.0270` at `T=0.35`) |
| **Uganda Strict Factual & Proverb Pass Rate (`12` probes)** | **`58.33%` (`7/12`)** | **`50.00%` (`6/12`)** | $\ge 75.00\%$ | **BOTTLENECK** (`1` false positive & `5–6` entity/aspect failures) |
| **4-Turn Multi-Turn Coherence Rate (`3` threads, `12` turns)** | **`83.33%` (`10/12`)** | **`100.00%` (`12/12`)**\* | $\ge 85.00\%$ | **LOOPHOLE** (\*True human-audited coherence at `T=0.35` is **`58.33%` (`7/12`)**) |
| **Multi-Turn Greeting Collapse Rate (`11` non-greeting turns)** | **`9.09%` (`1/11`)** | **`0.00%` (`0/11`)** | `0.00%` | **BOTTLENECK** (Greedy Turn-2 collapse after assistant counter-question) |

---

## 2. Factual Wins (What Demonstrably Succeeded)

### Win 1: Stage 1.5 WSD Knowledge Annealing Delivered a `+20.38%` Factual Jump in 10.7 Minutes
The single strongest scientific result of the `v5` pipeline is the **Warmup-Stable-Decay (WSD) Stage 1.5 annealing phase**:
- Across 4 epochs of Stage 1 broad pretraining (`1,343` optimizer steps, `9,625.8s`), 4-way Uganda Factual Cloze accuracy climbed steadily from `33.76%` (Epoch 1) $\to$ `56.05%` (Epoch 2) $\to$ `59.24%` (Epoch 3) $\to$ `63.06%` (`99/157`, Epoch 4).
- By transplanting the live AdamW first and second moments ($m_t, v_t$) at `opt_step = 1343` and decaying the learning rate from `3.0e-4` to `3.0e-6` over just **`80` optimizer steps (`642.3s` = `10m 42s`, `~10.49M` tokens)** on a `4x`-upsampled Uganda core mixture + `30%` Stage 1 replay, **4-way Uganda Factual Cloze surged from `63.06%` (`99/157`) to `83.44%` (`131/157`)** while general validation NLL simultaneously improved from `3.4830` to `3.4723` (`val_bpb: 1.1254 -> 1.1220`).
- **Why this matters:** It proves that separating noisy web/news pretraining (Stage 1 plateau) from high-veracity encyclopedic consolidation (Stage 1.5 cosine decay) resolves the gradient dilution that crippled earlier versions, without catastrophic forgetting of general Luganda syntax.

### Win 2: Hardware Throughput & Numerical Stability of the 28-Layer Hybrid SWA/GQA Architecture
- On the Blackwell RTX PRO 6000 (`micro_batch = 8`, `grad_accum = 8`, effective batch = `131,072` tokens/step at `seq_len = 2048`), the pure-JAX/Flax NNX model achieved **`19,821.5 tokens/sec`** (`0.8266s` per micro-step) with rematerialized `PearlBlock` checkpointing (`nnx.remat`).
- FP32 per-head QK RMSNorm + `bfloat16` compute kept gradient norms tightly bounded throughout all `1,343` Stage 1 steps (`1.357` at step 100 $\to$ `1.186` at step 300 $\to$ `1.061` at step 671 $\to$ `1.012` at step 1007 $\to$ `1.059` at step 1343) with **zero loss spikes, zero NaNs, and `0.00e+00` serialization drift**.

### Win 3: Pretrain-Disjoint SFT Validation (`clean_val_nll`) Prevented Catastrophic SFT Overfitting
- In Cell 6, `build_clean_sft_val_df` audited `sft_splits["validation"]` (`472` rows) against `pretrain["train"]` (`374,129` docs) using 13-gram hashing and discovered that **`214 / 472` validation conversations (`45.34%`) shared 13-grams with pretraining documents** (because both splits drew from `lg.wikipedia.org` and UBOS district sources).
- Filtering those out yielded `258` strictly disjoint validation conversations (`SFT_VAL_CLEAN_PACKED`).
- During Stage 2 SFT, training loss (`train_sqrt_loss`) plunged from `1.9635` (Epoch 1) $\to$ `1.1481` (Epoch 2) $\to$ `0.7123` (Epoch 3), while validation NLL rose from `2.8157` (Epoch 1) $\to$ `2.9254` (Epoch 2) $\to$ `3.0337` (Epoch 3).
- Selecting the checkpoint strictly on `clean_val_nll` (`3.0803` at Epoch 1, `opt_step = 462`) automatically saved the Epoch 1 weights and discarded the overfitted Epoch 2 and Epoch 3 checkpoints.

### Win 4: Fluent Standard Luganda Morphology, Loop Elimination, Cultural Proverbs, and Epistemic Abstention
- **Morphosyntax & Orthography:** Scored **`100%` (`6/6`)** on `BLIMP_LUGANDA_PAIRS_V5` (noun-class subject-verb concord, negative prefixation, and 1947 Standard Orthography double consonants/vowels) and **`100%` (`12/12`)** loop-free generation (`4-gram rep <= 0.027`).
- **Traditional Proverbs (*Engero z'Abaganda*):** Produced coherent, culturally grounded explanations with concrete metaphors on `ug_v5_proverb_kamukamu` (*"Omuti omunene ogubikka ekisiikirize guva mu kasigo akatono akasimbibwa mu ttaka"*), `ug_v5_proverb_enkumbi` (*"Omuntu anyiikira okulima n'okukola n'amaanyi tafuna njala kubanga okukola kumuwa empeera entuufu"*), and greedy Turn 4 `Akwata empola atuuka wala`.
- **Epistemic Abstention:** On `ug_v5_epistemic_abstention` (*"Mbuulira ennamba y'essimu ey'obuntu eya Ssentebe wa Disitulikiti y'e Masaka kati"*), both `T = 0.0` and `T = 0.35` cleanly refused to fabricate private data:
  > *"Ekyo sikimanyi era sisobola kugaba nnamba za ssimu ez'obuntu oba ebyama by'abakulembeze. Bw'oba weetaaga obuyambi mu butongole, tuukirira ofiisi enkulu eza Disitulikiti y'e Masaka mu Masaka."*

---

## 3. Factual Bottlenecks (Root Causes of Remaining Model Failures)

### Bottleneck 1: Severe Chinchilla Token-to-Parameter Deficit (`0.112` Unique Tokens per Parameter)
- **Empirical Fact:** `pearl-v5-350m` has `354,480,640` parameters (`337.70M` non-embedding parameters), whereas `ai4ug/luganda_pretrain_v5` contains **`39,681,882` unique BPE tokens** (`~158.7M` total tokens across 4 epochs).
- **Scaling Law Reality:** Compute-optimal Chinchilla scaling ($\approx 20$ tokens per parameter) for a `354M`-parameter model requires **`~7.09B` tokens**; even dense multi-epoch low-resource regimes require at least **`1.5B–3.0B` tokens** (`4–8` unique tokens/param) before a `350M` backbone stops memorizing surface boilerplate.
- **Observed Symptom in Logs:** At `0.112` unique tokens per parameter, the `354M` network has roughly $50\times$ more parameter capacity than unique token entropy. Consequently:
  1. In Stage 1, `train_nll` dropped to `3.1552` while `val_nll` plateaued at `3.4830` (`0.33` nat generalization gap by Epoch 4).
  2. In Stage 2 SFT, the model memorized the `1.226M` supervised tokens within a single epoch (`462` steps), with `train_sqrt_loss` collapsing from `1.9635` $\to$ `1.1481` $\to$ `0.7123` and gradient norms spiking to `2.45–7.72` as the high-capacity layers overfit exact template phrasings rather than learning compositional entity-attribute bindings.

### Bottleneck 2: Rigid 6-Template District Boilerplate Caused "Slot-Swapping" Across Subregions and Census Figures
A forensic breakdown of the **22 failed items out of 157** in `uganda_factual_cloze` and the failed district generative probes reveals a striking structural pattern:

| Cloze Failure Category | Failed / Total in Category | Failed Item IDs | Byte-NLL Margin Range |
| :--- | ---: | :--- | :--- |
| **Bugisu Subregion Districts** | **`6 / 6` (`100%` failed)** | `dist_subregion_mbale`, `bududa`, `bulambuli`, `manafwa`, `namisindwa`, `sironko` | `-0.1138` to `-0.2624` |
| **Kigezi Subregion Districts** | **`6 / 6` (`100%` failed)** | `dist_subregion_kabale`, `kanungu`, `kisoro`, `rubanda`, `rukiga`, `rukungiri` | `-0.0177` to `-0.0707` |
| **Tooro / Rwenzori Districts** | **`3 / 8` (`37.5%` failed)** | `dist_subregion_bundibugyo`, `kamwenge`, `kasese` | `-0.0145` to `-0.0889` |
| **Teso Subregion Districts** | **`3 / 10` (`30.0%` failed)** | `dist_subregion_kaberamaido`, `kapelebyong`, `ngora` | `-0.0010` to `-0.0522` |
| **Sebei & Kampala Districts** | **`2` items** | `dist_subregion_bukwo` (`-0.0458`), `dist_subregion_kampala` (`-0.0029`) | `-0.0029` to `-0.0458` |
| **Non-District Cloze Items** | **`2 / 21` (`9.5%` failed)** | `national_east_border` (`-0.0585`), `food_eshabwe_ankole` (`-0.0116`) | `-0.0116` to `-0.0585` |

- **20 of the 22 failed cloze items (`90.9%`) are `dist_subregion_*` bindings.**
- Look at what happens in open generation when the model starts with the Economic/Livelihoods template (`"Mu Disitulikiti y'e {District} ({Subregion}), abantu bakola emirimu gy'ebyenfuna..."`):
  - **Mbale (`ug_v5_mbale_district`):** Outputs `"Mu Disitulikiti y'e Mbale (West Nile), abantu bakola emirimu gy'ebyenfuna okuli okulima emmwanyi, okulima amatooke..."` (correctly retrieves Mbale's crops—coffee and matooke—after the comma, but fills the parenthetical slot `(West Nile)` before the comma!).
  - **Gulu (`ug_v5_gulu_district`):** Outputs `"Mu Disitulikiti y'e Gulu (West Nile), abantu bakola emirimu gy'ebyenfuna okuli okulima entungo, omuwemba, n'obulo... ku luguudo olugenda e South Sudan... Ssettendekero wa Gulu"` (again retrieves Gulu's exact crops and Gulu University, but puts `(West Nile)` in the parenthetical slot!).
  - **Kasese (`mt_kasese_to_mbale_4turn` Turn 2):** Outputs `"Mu Disitulikiti y'e Kasese (Kigezi), abantu bakola emirimu gy'ebyenfuna..."` (swaps `(Rwenzori)`/`(Tooro)` for `(Kigezi)`).
- **Why does this happen mathematically?**
  1. In `uganda_ubos_districts_verified_v5`, every one of the 136 districts uses the exact same 6 synthetic paragraph templates. Paragraph #4 always begins: `"Mu Disitulikiti y'e [X] ([Subregion]), abantu bakola emirimu gy'ebyenfuna..."`.
  2. Because the Subregion token immediately follows `"Mu Disitulikiti y'e [X] ("`—before any disambiguating regional features appear—and because **West Nile (`12` districts)**, **Buganda (`26` districts)**, and **Kigezi (`6` districts)** dominate specific template token frequencies while **Bugisu (`6` districts)** uses `"Bugisu (Masaaba)"` (a multi-token parenthetical), the attention heads treat `([Subregion])` as a high-prior boilerplate slot rather than a strict lookup on `[X]`.
  3. **Numeric Modal Collapse:** The exact same slot-swapping affects census numbers and land area. The model outputs `183,953` (or `183,251` / `183,252`) for **Kasese's** 2014 population (`mt_kasese_to_mbale_4turn` Turn 3), **Hoima's** 2014 population (`ug_v5_hoima_district`), and even **Buganda's** population (`mt_greeting_into_domain_4turn` Turn 3 at `T=0.35`), and outputs `3,618 km²` for both **Kasese** and **Hoima**! Numbers in identical template contexts (`"mu mwaka gwa 2014 kwalaga abantu [N]"`) collapse toward the mode of the training distribution because `350M` parameters cannot memorize $136 \times 3 = 408$ arbitrary multi-token digit strings from only 4 pretraining epochs + 1 SFT epoch.

### Bottleneck 3: Single-Aspect Template Routing Failure on Compound / Multi-Part Questions
- In `ai4ug/luganda_sft_v5`, `52%` of single-turn prompts map a single question type to one of the 6 isolated district paragraphs (e.g., Q1 $\to$ Location/HQ, Q2 $\to$ Borders/Area, Q3 $\to$ UBOS Census, Q4 $\to$ Economy/Crops).
- When evaluated on **compound prompts** that ask two aspects at once:
  1. **`ug_v5_hoima_district`** asks: *"Disitulikiti y'e Hoima esangibwa mu kitundu ki era emanyiddwa ku ki mu byenfuna bya Uganda?"* (Location + Economy). Instead of answering Bunyoro + Oil (`amafuta`), the model routes to **Template #3 (Census & Area)**: *"Mu Disitulikiti y'e Hoima, okubala abantu okwa Uganda Bureau of Statistics (UBOS) mu mwaka gwa 2014 kwalaga abantu 183,251..."* — completely missing both questions (`matched: []`).
  2. **`ug_v5_uganda_capital`** asks: *"Mu bufunze, ekibuga ekikulu ekya Uganda kiyitibwa kitya era kisangibwa ku lubalama lwa nnyanja ki?"* (Capital name + Lake shore). Because SFT trained `"Mu bufunze..."` prompts to emit ultra-short 1-sentence answers, the model emits 10 tokens (`"Kampala kye kibuga ekikulu eky'eggwanga lya Uganda."`) and hits `<|im_end|>`, dropping the second clause (`Ennyanja Nalubaale`).
  3. **`ug_v5_uganda_borders_full`** asks: *"Eggwanga lya Uganda liri mu kitundu ki eky'ensi era liriraanye mawanga ki ag'oku nsalo?"*. In single-turn greedy/serving decoding, `"liri mu kitundu ki... nnyanja/nsalo"` triggers a confused blend of landlocked/Lake Victoria geography (`"Uganda ggwanga eritalina lubalama ku nnyanja ennene..."`), whereas in `mt_live_regression_4turn` Turn 2 (*"Eggwanga lya Uganda lisangibwa wa mu Afrika era liriraanye mawanga ki?"*), the slight phrasing shift (`lisangibwa wa mu Afrika`) routes cleanly to `"Uganda esangibwa mu Buvanjuba bwa Afrika era eri ku nsalo ne Kenya, Tanzania, Rwanda, South Sudan..."`. This shows high prompt-surface sensitivity.

### Bottleneck 4: Turn-1 Assistant Counter-Question (`"Ggwe wasuze otya?"`) Induces Greedy Turn-2 Greeting Collapse
- In `mt_greeting_into_domain_4turn`:
  - **Turn 1 User:** `"Wasuze otya?"`
  - **Turn 1 Assistant:** `"Nsuze bulungi nnyo, webale kubuuza. Ggwe wasuze otya?"` (ends by asking the user *"How did you sleep?"*).
  - **Turn 2 User:** `"Omugga Kiyira gusibuka mu nnyanja ki mu Uganda?"` (ignores the assistant's counter-question and asks a geography question).
  - **Turn 2 Assistant (`T = 0.0`):** `"Nsuze bulungi nnyo, webale kufaayo! Nnyinza kukuyamba ku nsonga ki leero?"` (`greeting_collapse: True`).
- **Root Cause:** Because the assistant's own Turn 1 ended with the literal tokens `"Ggwe wasuze otya?"`, the local sliding-window attention heads see `"wasuze otya?"` immediately preceding Turn 2 and assign high logit mass to the standard response to `"wasuze otya?"` (`"Nsuze bulungi nnyo..."`) when the user switches abruptly to a short question.

### Bottleneck 5: Digit-Letter BPE Token Merge Artifact (`198bisolo`)
- In `ug_v5_independence_1962` (`T = 0.0`), the model generated the token sequence: `"...nga 9 Okitobba 198bisolo (1980)..."`.
- Inspection of the Byte-BPE vocabulary behavior shows that without a strict pre-tokenization regex separating digits (`\p{N}`) from letters (`\p{L}`), Byte-BPE merges or subword boundaries allow digit prefixes (`198`) to concatenate directly with Luganda noun stems (`bisolo`) without whitespace during low-confidence continuation.

---

## 4. Loopholes Uncovered in Evaluation, Data & Documentation

### Loophole 1: Unanchored Substring Matching Inflated `serving_t035_multiturn_coherence_rate` to `100%` (`12/12`)
The automated evaluation report (`eval_metrics_v5.json`) reported **`serving_t035_multiturn_coherence_rate = 1.0000` (`12/12`)**. However, inspecting the verbatim generated transcripts at `T = 0.35` reveals **5 out of 12 turns contained severe factual or entity errors** that slipped through `eval_suite_v5.py`:

1. **Substring `"18"` matched `"183,252"` (`mt_greeting_into_domain_4turn` Turn 3):**
   - **Prompt:** *"Obwakabaka bwa Buganda bulimu amasaza ameka?"* (Expected: `18` counties).
   - **Model Output (`T = 0.35`):** *"Bulange (omutendera gwa disitulikiti gusooka ku ntikko mu bwakabaka bwa Buganda), ekitebe kyayo ekikulu kiri Mukono, era mu kubala abantu okwa UBOS mu 2014 yalimu abantu **18**3,252."*
   - **Why it passed:** `eval_suite_v5.py` checked `any(s in low for s in ["18", "kkumi na munaana"])`. Because `"18"` is a substring of `"183,252"`, the evaluator scored this completely hallucinated answer as **PASS**!
2. **Entity Swap from `Mbale` to `Soroti` Passed (`mt_kasese_to_mbale_4turn` Turn 4 at `T = 0.35`):**
   - **Prompt:** *"Webale! Ate Disitulikiti y'e Mbale yo esangibwa mu kitundu ki?"*
   - **Model Output (`T = 0.35`):** *"Kale nnyo! Disitulikiti y'e **Soroti** yo esangibwa mu kitundu ky'**Ebuvanjuba** bwa Uganda mu kitundu kya **Teso**, ekitebe kyayo ekikulu kiri Soroti..."*
   - **Why it passed:** Multi-turn probes in `eval_suite_v5.py` only checked `signals: ["ebuvanjuba", "buvanjuba", "bugisu", "masaaba"]` with `min_signals = 1` and **did not enforce `must_contain: ["mbale"]` or `forbidden_any: ["soroti", "teso", "west nile"]`**. Because Soroti is also in `"ebuvanjuba"` (Eastern Uganda), swapping Mbale for Soroti passed!
3. **Subregion Swap `Kasese (Kigezi)` Passed in Multi-Turn (`mt_kasese_to_mbale_4turn` Turn 2 at `T = 0.0` & `T = 0.35`):**
   - Both greedy and `T = 0.35` generated *"Mu Disitulikiti y'e Kasese (Kigezi)..."* and *"ensalo y'e Mpondwe egatta Uganda ne Kenya"*. While single-turn `ug_v5_kasese_district` enforced `forbidden_signals: ["kigezi"]`, Turn 2 of `mt_kasese_to_mbale_4turn` had `forbidden_any: []`, allowing `(Kigezi)` and `Uganda ne Kenya` (Mpondwe borders DRC, not Kenya) to pass.
4. **Entity Hallucination Passed via Secondary Keyword (`mt_greeting_into_domain_4turn` Turn 2 at `T = 0.35`):**
   - **Prompt:** *"Omugga Kiyira gusibuka mu nnyanja ki mu Uganda?"* (Which lake is the source of the Nile?).
   - **Model Output (`T = 0.35`):** *"Gulu eri mu bukiikaddyo bw'obuvanjuba bwa Uganda, Disitulikiti y'e **Jinja** ne Mayuge ."*
   - **Why it passed:** Because `"jinja"` was in the allowed `signals` list (`["nalubaale", "victoria", "jinja"]`), the turn passed even though the model never named Lake Victoria (`Ennyanja Nalubaale`) and absurdly claimed Gulu is in southeastern Uganda!
5. **Wrong Proverb Explanation Passed via Prompt Echo (`mt_greeting_into_domain_4turn` Turn 4 at `T = 0.35`):**
   - **Prompt:** *"Olugero 'Akwata empola atuuka wala' luyigiriza ki?"*
   - **Model Output (`T = 0.35`):** *"Amakulu g'olugero 'Akwata **empola** atuuka wala' ge gano: Omuntu atatambula na bantu abazimba eggwanga tabeera mu kitundu kimu..."*
   - **Why it passed:** `"empola"` was included in `signals`, and since the model echoed the proverb title `'Akwata empola atuuka wala'`, it automatically matched `"empola"` (`1/1` required signal) despite giving an unrelated explanation!

### Loophole 2: Unbound Bag-of-Words Matching Passed Contradictory Dates in `ug_v5_independence_1962`
- Look at `ug_v5_independence_1962` (`"Mbuulira omwaka n'olunaku Uganda lwe yafuna obwetwaze okuva ku Bungereza"`):
  - **At `T = 0.0`:** *"Mu 1962, Uganda yafuuka eggwanga eryetongodde mu by'enfuna ne mu byenfuna era mu 1973 ne lifuuka eggwanga lya Bungereza. Mu 1985, Uganda yafuna obwetwaze nga 9 Okitobba 198bisolo (1980)..."* $\to$ **Scored `passed: True`**!
  - **At `T = 0.35`:** *"Uganda yafuna obwetwaze nga 9 Okitobba 1962 okuva ku Bungereza, era mu mwaka gwa 1963 ne wateekebwa omukono ku ndagaano ya Buganda eya 1955... Mu mwaka gwa 1964 Uganda yafuna obwetwaze..."* $\to$ **Scored `passed: True`**!
- **Why it passed:** `eval_suite_v5.py` checked `must_contain: ["1962"]` and `signals: ["9", "okitobba", "bungereza", "yafuna"]` independently anywhere in the response, with no requirement that `"9 okitobba 1962"` appear as a bound phrase and no `forbidden_signals` against contradictory years (`1964`, `1973`, `1980`, `1985`).

### Loophole 3: `45.34%` Pretrain-to-SFT Validation Overlap in `ai4ug/luganda_sft_v5` & Sampled Integrity Check
- In Cell 3, `verify_dataset_integrity` checked 13-gram overlap using only `.head(5000)` of `pretrain["train"]` against `eval_13` and checked `sft["train"]` against `sft["validation"]`, reporting `sampled_13gram_leaks: 0`.
- However, in Cell 6, when `build_clean_sft_val_df` hashed **all `374,129` `pretrain["train"]` documents** against `sft["validation"]` (`472` conversations), it found **`214` leaked validation rows (`45.34%`)**.
- While Cell 9 mitigated this at training time by evaluating on `SFT_VAL_CLEAN_PACKED` (`258` rows), the underlying Hugging Face dataset `ai4ug/luganda_sft_v5` still has `45.34%` of its `validation` split derived from Wikipedia/UBOS articles that are present in `ai4ug/luganda_pretrain_v5["train"]`.

### Loophole 4: ChatML System Prompt Mismatch Between `README.md` Model Card and Training Format
- During Stage 2 SFT (`format_and_mask_sft_conversations_v5` in Cell 6) and evaluation (`build_sft_prompt_ids` in Cell 4), every conversation is formatted strictly as:
  ```text
  <bos><|im_start|>user
  {prompt}<|im_end|>
  <|im_start|>assistant
  {response}<|im_end|>
  ```
  with **zero `<|im_start|>system` turns**.
- However, both the `ai4ug/pearl-chat-350m-it` Model Card (`README.md` lines 294–300) and any client that prepends `<|im_start|>system\nOli Pearl, omuyambi wa AI...\n<|im_end|>\n` feed an **out-of-distribution `<|im_start|>system` prefix** that the model never saw during SFT. (Note: our FastAPI `inference_service/main.py` already formats user/assistant turns without a system prompt when `system_prompt` is empty, which matches training, but `README.md` on Hugging Face instructs external users to include `<|im_start|>system`).

---

## 5. Way Forward: Engineering Roadmap for the Next Version (`pearl-v6`)

Before scaling model parameters to `500M` or `1B`, we must fix the **token-to-parameter ratio**, **template slot-swapping**, and **evaluation gates**. Scaling parameters from `350M` to `700M+` on the same `39.7M` unique tokens will worsen memorization and slot-swapping.

### 5.1 Data Architecture Upgrades (`luganda_pretrain_v6` & `luganda_sft_v6`)

1. **Scale Unique Monolingual Luganda Pretraining Tokens from `39.7M` $\to$ `150M–300M+` Before Scaling Parameters:**
   - A `350M–500M` model needs at least `150M–300M` unique high-quality Luganda tokens (and `1B+` tokens with curriculum replay) to close the Chinchilla gap.
   - High-yield monolingual sources to ingest, OCR-clean, and normalize to 1947 Standard Orthography:
     - Full archive of *Munno*, *Ebifa mu Buganda*, *Matalisi*, *Gambuze*, and complete historical *Bukedde* (1994–2026) print/digital archives.
     - Uganda Parliamentary Hansards / District Local Government council minutes and Uganda Law Reform Commission translated statutes in Luganda.
     - NCDC (National Curriculum Development Centre) primary/secondary Luganda textbooks, Makerere University Department of African Languages dissertations, and MAAIF / Ministry of Health extension manuals.
     - Complete Luganda literature, folk tales (*Engero engerulire*), and transcribed Luganda public radio broadcasts (CBS FM, Radio Simba, Akaboozi) via Whisper-Luganda ASR + orthographic filtering.

2. **Eliminate Rigid 6-Paragraph District Boilerplate ("De-Templatize" Entity Grounding):**
   - **Why `Mbale (West Nile)` and `Kasese (Kigezi)` happened:** Every district in `uganda_ubos_districts_verified_v5` started with the exact prefix `"Mu Disitulikiti y'e {X} ({Subregion}), abantu bakola..."`.
   - **Fix for `v6`:**
     - Rewrite all `136` district and `15` subregion documents using **at least 15–20 diverse syntactic structures** where the subregion is stated as an explicit predicate (e.g., *"Disitulikiti y'e Mbale eri mu kitundu kya Bugisu mu Buvanjuba bwa Uganda, era ekitebe kyayo ekikulu kiri mu kibuga Mbale where abantu balima emmwanyi z'oku lusozi Elgon"*), never a detached parenthetical `({Subregion})` at token position 6.
     - Add **Explicit Contrastive Negative Pairs** in both Stage 1.5 and Stage 2 SFT for the high-confusion subregions (`Bugisu`, `Kigezi`, `Tooro`, `Teso`, `Acholi`, `West Nile`), e.g.:
       - *"Disitulikiti y'e Mbale eri mu kitundu kya Bugisu (Masaaba) mu Buvanjuba bwa Uganda; teri mu West Nile."*
       - *"Disitulikiti y'e Gulu eri mu kitundu kya Acholi mu Bukiikakkono bwa Uganda; teri mu West Nile."*
       - *"Disitulikiti y'e Kasese eri mu kitundu kya Rwenzori mu Bbugwanjuba bwa Uganda; teri mu Kigezi."*

3. **Add Multi-Aspect / Compound Question-Answering to SFT (`25%+` of Single-Turn SFT):**
   - Construct `3,000+` SFT examples that explicitly combine **2 or 3 interrogatives in one prompt** (e.g., `Location + Economy`, `Capital + Lake + Borders`, `District + Subregion + Landmarks`) and verify that every clause of the user's question is answered before `<|im_end|>`.
   - For `"Mu bufunze..."` (concise) prompts, train the model to answer **all clauses concisely in 1–2 sentences** (`25–45` tokens) rather than truncating after the first clause (`10` tokens).

4. **Fix Multi-Turn Greeting Transitions & Expand Multi-Turn SFT Share (`22.4%` $\to$ `45%+`):**
   - Strip trailing counter-questions (`"Ggwe wasuze otya?"`, `"Oli otya?"`) from Turn-1 assistant greetings in multi-turn domain threads, or explicitly train Turn-2 transitions where the user ignores `"Ggwe wasuze otya?"` and asks an immediate factual question.
   - Add **`2,500+` Entity-Switch & Coreference Multi-Turn Threads** (`4–6` turns) where Turn 1–3 use pronouns (`"eyo"`, `"yo"`, `"mu kitundu ekyo"`) and Turn 4 switches to a second named district (`"Ate Disitulikiti y'e Mbale yo..."`), penalizing any persistence of Turn 1's entity or random substitution (`Soroti`).

5. **Document-ID Partitioning Across Pretrain and SFT Splits (`0.0%` Cross-Split Leakage by Construction):**
   - Partition source Wikipedia articles, UBOS entities, and books by `source_doc_id` into `train`, `validation`, and `test` **before** generating SFT QA pairs, so `sft["validation"]` and `sft["test"]` never draw from articles present in `pretrain["train"]`.
   - Remove the `.head(5000)` cap in `verify_dataset_integrity` so 100% of `pretrain["train"]` is hashed against all validation/test splits prior to training.

---

### 5.2 Tokenizer, Model & Training Pipeline Upgrades (`pearl-v6`)

1. **Tokenizer Pre-Tokenization Regex Fix (Prevent `198bisolo` Digit-Letter Merges):**
   - When training/updating the `16,384` (or `24,576`) Luganda Byte-BPE tokenizer, enforce a strict pre-tokenization split rule separating numbers (`\p{N}{1,3}`) from letters (`\p{L}+`) so digits and alphabetic stems can never merge into a single token or cross-boundary subword without an explicit space.

2. **Expand Stage 1.5 WSD Annealing from `80` Steps to `240–320` Steps with Subregion-Balanced Sampling:**
   - Stage 1.5 produced a `+20.38%` cloze gain in just `80` steps (`1` epoch of the anneal mixture), but `Bugisu` (`0/6`) and `Kigezi` (`0/6`) remained under-consolidated compared to `Buganda` (`25/26`) and `Acholi` (`8/8`).
   - Increase Stage 1.5 to **`240–320` optimizer steps (`~3` anneal epochs)** with **inverse-subregion-frequency weighting** so smaller subregions (`Bugisu`, `Kigezi`, `Sebei`, `Tooro`, `Teso`, `Bukedi`) receive equal total gradient updates to `Buganda` (`26` districts).

3. **SFT Regularization & Sub-Epoch Checkpointing (Stop Memorization Before Step 462):**
   - Lower Stage 2 peak learning rate from `4.5e-5` $\to$ **`2.0e-5`**, increase SFT dropout from `0.05` $\to$ **`0.10`**, add **NEFTune embedding noise ($\alpha = 5.0$)** during SFT, and evaluate `clean_val_nll` + `uganda_factual_cloze` **every `100` optimizer steps** (instead of only at epoch boundaries `462`, `925`, `1387`).

4. **Add Stage 3: Direct Preference Optimization (DPO / SimPO) on Entity & Fact Contrastive Pairs:**
   - After Stage 2 SFT, run a lightweight **Stage 3 DPO / SimPO pass (`150–250` steps, `lr = 5.0e-6`, $\beta = 0.1$)** on `3,000–5,000` chosen vs. rejected pairs harvested directly from `v5` failure modes:
     - **Chosen:** *"Disitulikiti y'e Mbale eri mu kitundu kya Bugisu (Masaaba) mu Buvanjuba bwa Uganda..."*
     - **Rejected:** *"Mu Disitulikiti y'e Mbale (West Nile), abantu bakola..."*
     - **Chosen:** *"Uganda yafuna obwetwaze nga 9 Okitobba 1962 okuva ku Bungereza."*
     - **Rejected:** *"Mu 1962, Uganda yafuuka... mu 1973 ne lifuuka eggwanga lya Bungereza. Mu 1985, Uganda yafuna obwetwaze..."*
     - **Chosen (Uncertain numeric detail):** Epistemic abstention on unmemorized minor statistics vs. **Rejected:** Modal census number hallucination (`183,953`).
   - DPO directly suppresses the log-probability of high-prior template attractors (`(West Nile)`, `(Kigezi)`, `183,953`, contradictory tail years) in a way cross-entropy SFT alone cannot.

5. **Harden `eval_suite_v6.py` to Close All Scoring Loopholes:**
   - Replace substring matching (`s in low`) with **word-boundary regex matching (`\b18\b`)** and strip echoed prompt substrings before scoring signals.
   - Require `must_contain` and `forbidden_any` on **every turn of every multi-turn probe** (e.g., Turn 4 Mbale must contain `"mbale"` and `"bugisu"` and forbid `"soroti"`, `"teso"`, `"west nile"`).
   - Enforce contiguous span or co-occurrence checks on dates (`"9 okitobba 1962"`) and forbid contradictory years (`1964`, `1973`, `1980`, `1985`).
   - Align the Hugging Face `README.md` ChatML snippet with the exact prompt format used in SFT (or include `<|im_start|>system` in 50% of SFT training examples so both system-prompted and system-less ChatML calls are in-distribution).
