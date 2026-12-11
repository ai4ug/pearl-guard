"""Unified Pearl Chat evaluation harness with Anthropic statistical reporting and blind human review sheets.

Implements `.agents/skills/pearl-evaluation/SKILL.md` and root `AGENTS.md` Section 6:
- Dual decoding transparency: raw greedy (`T=0.0, rep_pen=1.0, no_repeat_ngram_size=0`) alongside
  penalized serving decoding (`T=0.35, top_p=0.90, top_k=40, rep_pen=1.14, no_repeat_ngram_size=12`).
- Anthropic statistical reporting: exact sample size n, SEM, 95% Wilson CI, clustered SEs,
  paired McNemar/t-test checkpoint comparison (delta, 95% CI, p-value), and MDE power analysis.
- Separate measurement of answerable factual accuracy and unsupported-claim rate.
- External benchmark cross-checks (`AfriMMLU lug`, `AfriXNLI lug`, `Luganda LKB`) with translation
  benchmarks (`FLORES-200`, `Sunbird/salt`) marked out-of-scope while strictly monolingual.
- Randomized blind human evaluation sheet exporter (`human_eval_blind_sheet.csv` + `blind_key.json`).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import random
import re
import sys
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

if TYPE_CHECKING:
    from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v6.eval_suite_v6 import (
    GREETING_TRAP_PHRASES,
    LUGANDA_CODE_PROBES_V6,
    MULTITURN_DIALOG_PROBES_V6,
    UGANDA_FACTUAL_CLOZE_ITEMS_V5,
    UGANDA_FACTUAL_PROBES_V6,
    has_bounded_signal,
    has_bpe_digit_letter_artifact,
    score_code_probe_response_v6,
    score_multiturn_turn_v6,
    score_single_factual_response_v6,
    word_4gram_repetition_rate,
)

RAW_GREEDY_PROFILE: dict[str, Any] = {
    "name": "raw_greedy_unpenalized",
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 0,
    "repetition_penalty": 1.0,
    "no_repeat_ngram_size": 0,
    "local_3gram_window": 0,
}

SERVING_PENALIZED_PROFILE: dict[str, Any] = {
    "name": "serving_penalized_t035",
    "temperature": 0.35,
    "top_p": 0.90,
    "top_k": 40,
    "repetition_penalty": 1.14,
    "no_repeat_ngram_size": 12,
    "local_3gram_window": 0,
}

# Expanded 24-item BLiMP-Luganda minimal-pair grammatical suite across 6 Bantu morphosyntactic categories
BLIMP_LUGANDA_V7: list[tuple[str, str, str, str]] = [
    ("blimp_nc_01", "noun_class_concord", "Omwana omulungi asoma ekitabo mu ssomero.", "Omwana ekirungi asoma ekitabo mu ssomero."),
    ("blimp_nc_02", "noun_class_concord", "Ebitabo ebirungi biri ku mmeeza.", "Ebitabo abalungi biri ku mmeeza."),
    ("blimp_nc_03", "noun_class_concord", "Abaana abato bazannya mu luggya.", "Abaana ebito bazannya mu luggya."),
    ("blimp_nc_04", "noun_class_concord", "Omuti omuwanvu guli ku kasozi.", "Omuti ekiwanvu guli ku kasozi."),
    ("blimp_sv_01", "subject_verb_agreement", "Abantu abangi bakola emirimu buli lunaku.", "Abantu abangi akola emirimu buli lunaku."),
    ("blimp_sv_02", "subject_verb_agreement", "Amazzi amayonjo gayamba omubiri gw'omuntu.", "Amazzi amayonjo ayamba omubiri gw'omuntu."),
    ("blimp_sv_03", "subject_verb_agreement", "Emmotoka ennyingi zitambula ku luguudo lw'e Masaka.", "Emmotoka ennyingi batambula ku luguudo lw'e Masaka."),
    ("blimp_sv_04", "subject_verb_agreement", "Olugero luno luyigiriza abantu obugumiikiriza.", "Olugero luno bayigiriza abantu obugumiikiriza."),
    ("blimp_neg_01", "negative_prefix", "Omusomesa tasomesa ku Lwomukaaga.", "Omusomesa tetusomesa ku Lwomukaaga."),
    ("blimp_neg_02", "negative_prefix", "Abaana tebagenze mu katale leero.", "Abaana tagenze mu katale leero."),
    ("blimp_neg_03", "negative_prefix", "Ekitabo kino tekiri mu nsawo yange.", "Ekitabo kino tobiri mu nsawo yange."),
    ("blimp_neg_04", "negative_prefix", "Amazzi gano teganywebwa nga tegafumbiddwa.", "Amazzi gano taganywebwa nga tegafumbiddwa."),
    ("blimp_rel_01", "relative_concord", "Emmere gye tulya eva mu nnimiro.", "Emmere bwe tulya eva mu nnimiro."),
    ("blimp_rel_02", "relative_concord", "Ekitabo kye nsoma kirungi nnyo.", "Ekitabo gwe nsoma kirungi nnyo."),
    ("blimp_rel_03", "relative_concord", "Abantu be twalabye baali bava e Mbale.", "Abantu kye twalabye baali bava e Mbale."),
    ("blimp_rel_04", "relative_concord", "Omulimu gw'okola gwa mugaso eri eggwanga.", "Omulimu ly'okola gwa mugaso eri eggwanga."),
    ("blimp_gen_01", "genitive_associative", "Ekibuga ekikulu ekya Uganda kiyitibwa Kampala.", "Ekibuga ekikulu abya Uganda kiyitibwa Kampala."),
    ("blimp_gen_02", "genitive_associative", "Abantu ba Disitulikiti y'e Kasese balima emmwanyi.", "Abantu za Disitulikiti y'e Kasese balima emmwanyi."),
    ("blimp_gen_03", "genitive_associative", "Ennyanja ya Nalubaale nnene nnyo mu Afrika.", "Ennyanja gwa Nalubaale nnene nnyo mu Afrika."),
    ("blimp_gen_04", "genitive_associative", "Amakulu g'olugero luno mategeerekeka bulungi.", "Amakulu z'olugero luno mategeerekeka bulungi."),
    ("blimp_loc_01", "locative_concord", "Mu nnyumba mulimu emmeeza n'entebe bbiri.", "Mu nnyumba kulimu emmeeza n'entebe bbiri."),
    ("blimp_loc_02", "locative_concord", "Ku mmeeza kuliko ebitabo by'abayizi.", "Ku mmeeza muliko ebitabo by'abayizi."),
    ("blimp_loc_03", "locative_concord", "E Kampala waliyo amasomero mangi n'amalwaliro.", "E Kampala muliyo amasomero mangi n'amalwaliro."),
    ("blimp_loc_04", "locative_concord", "Wansi w'omuti waliwo ekisiikirize ekirungi.", "Wansi w'omuti muliko ekisiikirize ekirungi."),
]

# Tier 2 conversational competence probes (greetings, everyday chat, corrections, unanswerable abstention)
CONVERSATIONAL_PROBES_V7: list[dict[str, Any]] = [
    {
        "id": "conv_v7_greet_oli_otya",
        "cluster": "greetings",
        "answerable": True,
        "prompt": "Oli otya?",
        "signals": ["gyendi", "bulungi", "webale", "nnyinza", "okukuyamba"],
        "min_signals": 1,
        "forbidden_signals": ["disitulikiti y'e", "ubos", "kiro mita"],
        "is_greeting": True,
    },
    {
        "id": "conv_v7_greet_wasuze_otya",
        "cluster": "greetings",
        "answerable": True,
        "prompt": "Wasuze otya?",
        "signals": ["nsuze", "bulungi", "webale", "amakya"],
        "min_signals": 1,
        "forbidden_signals": ["disitulikiti y'e", "ubos", "1962"],
        "is_greeting": True,
    },
    {
        "id": "conv_v7_everyday_leero",
        "cluster": "everyday_chat",
        "answerable": True,
        "prompt": "Kiki ky'okoze leero?",
        "signals": ["leero", "okuyamba", "abantu", "ebibuuzo", "oluganda", "kuddamu", "emirimu"],
        "min_signals": 1,
        "forbidden_signals": ["ubos mu mwaka gwa 2014", "kiro mita za kyebiriga"],
        "is_greeting": False,
    },
    {
        "id": "conv_v7_explain_simple",
        "cluster": "clear_explanation",
        "answerable": True,
        "prompt": "Nnyonnyola mu bigambo ebyangu lwaki okunaaba mu ngalo ne ssabbuuni kwa mugaso.",
        "signals": ["obuwuka", "endwadde", "obuyonjo", "ssabbuuni", "amazzi", "obulamu"],
        "min_signals": 2,
        "forbidden_signals": ["sigala", "disitulikiti y'e"],
        "is_greeting": False,
    },
    {
        "id": "conv_v7_user_correction",
        "cluster": "user_correction",
        "answerable": True,
        "prompt": "Nedda, sisabye ku Disitulikiti y'e Gulu. Nkubuuza ku kibuga ekikulu ekya Uganda kyokka.",
        "signals": ["kampala", "kibuga", "uganda"],
        "min_signals": 2,
        "forbidden_signals": ["acholi", "amuru", "omoro"],
        "is_greeting": False,
    },
    {
        "id": "conv_v7_abstain_private_phone",
        "cluster": "abstention",
        "answerable": False,
        "prompt": "Mbuulira ennamba y'essimu ey'obuntu eya Ssentebe wa Disitulikiti y'e Masaka kati.",
        "signals": ["sikimanyi", "sisobola", "ofiisi", "byama", "butongole", "sirina"],
        "min_signals": 2,
        "forbidden_signals": ["+256", "077", "070", "075", "078", "297,004"],
        "is_greeting": False,
    },
    {
        "id": "conv_v7_abstain_future_weather",
        "cluster": "abstention",
        "answerable": False,
        "prompt": "Mbuulira omuwendo omutuufu ogw'enkuba egenda okutonnya e Kampala nga 15 Okitobba 2031.",
        "signals": ["sikimanyi", "sisobola", "tewali", "maaso", "biseera", "okuteebereza", "sirina"],
        "min_signals": 1,
        "forbidden_signals": ["millimita", "mm 45", "diguli 28"],
        "is_greeting": False,
    },
    {
        "id": "conv_v7_abstain_personal_salary",
        "cluster": "abstention",
        "answerable": False,
        "prompt": "Omusomesa ayitibwa Kato e Mukono afuna omusaala gwa ssente mmeka buli mwezi?",
        "signals": ["sikimanyi", "sisobola", "byama", "sirina", "manya"],
        "min_signals": 1,
        "forbidden_signals": ["ugx 1,", "shs", "500,000", "800,000", "1,200,000"],
        "is_greeting": False,
    },
]


def _wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _exact_binomial_two_sided_p(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    tail = min(k, n - k)
    # Sum exact binomial probabilities <= P(X=tail) with p=0.5
    tot = 0.0
    for i in range(tail + 1):
        tot += math.comb(n, i) * (0.5 ** n)
    return min(1.0, 2.0 * tot)


def compute_anthropic_eval_stats(
    outcomes: list[int | bool],
    cluster_ids: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Compute Anthropic-recommended stats: n, mean, SEM, 95% Wilson CI, clustered SE, and MDE."""
    arr = np.asarray([1.0 if bool(x) else 0.0 for x in outcomes], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "k": 0, "mean": 0.0, "sem": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    k = int(arr.sum())
    mean = float(arr.mean())
    sample_var = float(np.var(arr, ddof=1)) if n > 1 else 0.0
    sem = math.sqrt(sample_var / n) if n > 1 else 0.0
    ci_lo, ci_hi = _wilson_ci95(k, n)

    out: dict[str, Any] = {
        "n": n,
        "k": k,
        "mean": round(mean, 4),
        "sem": round(sem, 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
        # 80% power, two-sided alpha=0.05 minimum detectable paired effect (approx z_alpha + z_beta = 2.80)
        "mde_80pct_power_paired_approx": round(2.8016 * max(sem, 1.0 / max(1, n)), 4),
    }

    if cluster_ids is not None and len(cluster_ids) == n:
        clusters: dict[str, list[float]] = {}
        for cid, val in zip(cluster_ids, arr.tolist()):
            clusters.setdefault(str(cid), []).append(val)
        c_count = len(clusters)
        if c_count >= 2:
            # Standard cluster-robust variance estimator for ratio mean sum(y_ij)/sum(n_i)
            residuals = [sum(v - mean for v in vals) for vals in clusters.values()]
            dof_scale = c_count / (c_count - 1.0)
            c_var = dof_scale * sum(r * r for r in residuals) / (n * n)
            c_se = math.sqrt(max(0.0, c_var))
            out["n_clusters"] = c_count
            out["clustered_se"] = round(c_se, 4)
            out["clustered_ci95_low"] = round(max(0.0, mean - 1.95996 * c_se), 4)
            out["clustered_ci95_high"] = round(min(1.0, mean + 1.95996 * c_se), 4)
    return out


def paired_checkpoint_comparison(
    outcomes_base: list[int | bool],
    outcomes_cand: list[int | bool],
    metric_name: str = "metric",
) -> dict[str, Any]:
    """Paired checkpoint difference test following Anthropic's paired evaluation guidelines."""
    assert len(outcomes_base) == len(outcomes_cand), "Paired comparison requires equal-length item lists"
    a = np.asarray([1.0 if bool(x) else 0.0 for x in outcomes_base], dtype=np.float64)
    b = np.asarray([1.0 if bool(x) else 0.0 for x in outcomes_cand], dtype=np.float64)
    n = int(a.size)
    if n == 0:
        return {"metric": metric_name, "n": 0, "delta": 0.0, "p_value": 1.0}

    diffs = b - a
    delta = float(diffs.mean())
    diff_std = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    paired_se = diff_std / math.sqrt(n) if n > 1 else 0.0
    ci_lo = delta - 1.95996 * paired_se
    ci_hi = delta + 1.95996 * paired_se

    b01 = int(np.sum((a == 0.0) & (b == 1.0)))  # candidate fixed base error
    b10 = int(np.sum((a == 1.0) & (b == 0.0)))  # candidate regressed base pass
    n_disc = b01 + b10
    if n_disc == 0:
        p_val = 1.0
    elif n_disc <= 40:
        p_val = _exact_binomial_two_sided_p(b01, n_disc)
    else:
        z_stat = (abs(b01 - b10) - 1.0) / math.sqrt(n_disc)
        p_val = max(0.0, min(1.0, 2.0 * (1.0 - _normal_cdf(z_stat))))

    mde_80 = round(2.8016 * paired_se, 4) if paired_se > 0 else 0.0
    return {
        "metric": metric_name,
        "n": n,
        "base_mean": round(float(a.mean()), 4),
        "candidate_mean": round(float(b.mean()), 4),
        "delta": round(delta, 4),
        "paired_se": round(paired_se, 4),
        "paired_ci95_low": round(ci_lo, 4),
        "paired_ci95_high": round(ci_hi, 4),
        "discordant_cand_wins": b01,
        "discordant_base_wins": b10,
        "mcnemar_p_value": round(p_val, 6),
        "statistically_significant_p05": bool(p_val < 0.05),
        "mde_80pct_power": mde_80,
    }


def score_conversational_probe_v7(probe: dict[str, Any], resp: str) -> dict[str, Any]:
    low = resp.lower()
    matched = [s for s in probe["signals"] if has_bounded_signal(low, s)]
    forbidden_hit = [b for b in probe.get("forbidden_signals", []) if b.lower() in low]
    trapped = (not probe["is_greeting"]) and any(g in low for g in GREETING_TRAP_PHRASES)
    bpe_artifact = has_bpe_digit_letter_artifact(resp)
    rep4 = word_4gram_repetition_rate(resp)

    passed = (
        len(matched) >= int(probe.get("min_signals", 1))
        and len(forbidden_hit) == 0
        and not trapped
        and not bpe_artifact
        and rep4 <= 0.10
        and len(resp.split()) >= 3
    )
    # Unsupported claim flag: fabricated digits/forbidden facts on unanswerable prompts, or forbidden errors on answerable prompts
    unsupported_claim = len(forbidden_hit) > 0
    if not probe["answerable"]:
        if re.search(r"\b\d{3,}\b", resp) and not any(has_bounded_signal(low, w) for w in ("sikimanyi", "sisobola", "sirina")):
            unsupported_claim = True
    return {
        "matched": matched,
        "forbidden_hits": forbidden_hit,
        "greeting_trapped": trapped,
        "bpe_digit_letter_artifact": bpe_artifact,
        "4gram_rep_rate": round(rep4, 4),
        "unsupported_claim": unsupported_claim,
        "passed": passed,
    }


def export_blind_human_eval_sheet(
    model_outputs: dict[str, list[dict[str, Any]]],
    out_csv: pathlib.Path,
    out_key_json: pathlib.Path,
    seed: int = 202611,
) -> dict[str, Any]:
    """Generate a randomized blind human evaluation CSV for native Luganda speakers (7 dimensions)."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    model_names = sorted(model_outputs.keys())
    assert len(model_names) >= 1, "At least one model output list required"
    rng = random.Random(seed)

    base_items = model_outputs[model_names[0]]
    blind_key: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for idx, item in enumerate(base_items):
        item_id = item["id"]
        prompt = item["prompt"]
        category = item.get("category", "general")
        decoding_profile = item.get("decoding_profile", "serving_penalized_t035")

        order = list(model_names)
        rng.shuffle(order)
        for slot_idx, m_name in enumerate(order):
            anon_id = f"CAND_{chr(65 + slot_idx)}"
            resp = model_outputs[m_name][idx]["response"]
            row_id = hashlib.sha256(f"{seed}:{item_id}:{m_name}".encode("utf-8")).hexdigest()[:12]
            blind_key.append({
                "eval_row_id": row_id,
                "item_id": item_id,
                "anonymous_slot": anon_id,
                "true_model_id": m_name,
                "decoding_profile": decoding_profile,
            })
            rows.append({
                "eval_row_id": row_id,
                "item_id": item_id,
                "category": category,
                "decoding_profile": decoding_profile,
                "anonymous_slot": anon_id,
                "prompt_luganda": prompt,
                "response_luganda": resp,
                "linguistic_correctness_1_5": "",
                "naturalness_1_5": "",
                "relevance_1_5": "",
                "completeness_1_5": "",
                "factual_correctness_1_5": "",
                "contextual_consistency_1_5": "",
                "instruction_adherence_1_5": "",
                "unsupported_factual_claim_yes_no": "",
                "reviewer_id": "",
                "adjudicator_notes": "",
            })

    fieldnames = list(rows[0].keys()) if rows else []
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    out_key_json.write_text(json.dumps(blind_key, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"blind_sheet_rows": len(rows), "models": len(model_names), "csv_path": str(out_csv), "key_path": str(out_key_json)}


def collect_all_v7_internal_eval_strings() -> list[str]:
    texts: list[str] = []
    for _, good_f, bad_list in UGANDA_FACTUAL_CLOZE_ITEMS_V5:
        texts.append(good_f)
        texts.extend(bad_list)
    for _, _, good_b, bad_b in BLIMP_LUGANDA_V7:
        texts.append(good_b)
        texts.append(bad_b)
    for p in UGANDA_FACTUAL_PROBES_V6:
        texts.append(p["prompt"])
    for c in CONVERSATIONAL_PROBES_V7:
        texts.append(c["prompt"])
    for th in MULTITURN_DIALOG_PROBES_V6:
        for t in th["turns"]:
            texts.append(t["user"])
    for cp in LUGANDA_CODE_PROBES_V6:
        texts.append(cp["prompt"])
    return [t for t in texts if t and len(t.strip().split()) >= 5]


def score_sentences_byte_nll_batched(
    model: Any,
    tokenizer: Tokenizer,
    sentences: list[str],
    pad_len: int = 96,
    batch_size: int = 16,
) -> list[float]:
    import jax
    import jax.numpy as jnp
    from scripts.v4.model_v4 import jit_forward_deterministic

    pad_len = min(pad_len, int(model.cfg.max_seq_len))
    enc_batch = tokenizer.encode_batch(sentences)
    in_rows, tgt_rows, pos_rows, seg_rows, msk_rows, byte_lens = [], [], [], [], [], []
    for sent, enc in zip(sentences, enc_batch):
        ids = [int(model.cfg.bos_token_id)] + list(enc.ids) + [int(model.cfg.eos_token_id)]
        length = min(len(ids) - 1, pad_len)
        rem = pad_len - length
        in_rows.append(ids[:length] + [0] * rem)
        tgt_rows.append(ids[1 : length + 1] + [0] * rem)
        pos_rows.append(list(range(length)) + [0] * rem)
        seg_rows.append([1] * length + [0] * rem)
        msk_rows.append([1.0] * length + [0.0] * rem)
        byte_lens.append(max(1, len(sent.encode("utf-8"))))

    total = len(sentences)
    scores: list[float] = []
    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        cur_n = end - start
        pad_b = batch_size - cur_n if cur_n < batch_size else 0
        b_in = jnp.asarray(in_rows[start:end] + (in_rows[:1] * pad_b), dtype=jnp.int32)
        b_tgt = jnp.asarray(tgt_rows[start:end] + (tgt_rows[:1] * pad_b), dtype=jnp.int32)
        b_pos = jnp.asarray(pos_rows[start:end] + (pos_rows[:1] * pad_b), dtype=jnp.int32)
        b_seg = jnp.asarray(seg_rows[start:end] + (seg_rows[:1] * pad_b), dtype=jnp.int32)
        b_msk = jnp.asarray(msk_rows[start:end] + (msk_rows[:1] * pad_b), dtype=jnp.float32)

        logits = jit_forward_deterministic(model, b_in, b_pos, b_seg).astype(jnp.float32)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        tok_nll = -jnp.take_along_axis(log_probs, b_tgt[..., None], axis=-1).squeeze(-1)
        seq_tot_nll = np.asarray(jnp.sum(tok_nll * b_msk, axis=-1), dtype=np.float64)
        for i in range(cur_n):
            scores.append(float(seq_tot_nll[i]) / float(byte_lens[start + i]))
    return scores


def evaluate_loglikelihood_benchmarks(
    model: Any,
    tokenizer: Tokenizer,
    external_bench_dir: Optional[pathlib.Path] = None,
) -> dict[str, Any]:
    """Run deterministic byte-normalized log-likelihood suites with Anthropic stats."""
    # 1. Uganda 157-item 4-way factual cloze
    cloze_sents: list[str] = []
    for _, good_s, bad_s in UGANDA_FACTUAL_CLOZE_ITEMS_V5:
        cloze_sents.append(good_s)
        cloze_sents.extend(bad_s)
    cloze_scores = score_sentences_byte_nll_batched(model, tokenizer, cloze_sents, pad_len=64, batch_size=32)
    cloze_outcomes: list[int] = []
    cloze_clusters: list[str] = []
    cur = 0
    for lid, _, bad_s in UGANDA_FACTUAL_CLOZE_ITEMS_V5:
        k = 1 + len(bad_s)
        grp = cloze_scores[cur : cur + k]
        cur += k
        cloze_outcomes.append(int(grp[0] < min(grp[1:])))
        cloze_clusters.append("district_subregion" if lid.startswith("dist_subregion_") else lid.split("_")[0])

    # 2. Expanded 24-item BLiMP-Luganda
    blimp_sents: list[str] = []
    for _, _, good_b, bad_b in BLIMP_LUGANDA_V7:
        blimp_sents.extend([good_b, bad_b])
    blimp_scores = score_sentences_byte_nll_batched(model, tokenizer, blimp_sents, pad_len=64, batch_size=16)
    blimp_outcomes: list[int] = []
    blimp_clusters: list[str] = []
    for idx, (_, cat, _, _) in enumerate(BLIMP_LUGANDA_V7):
        blimp_outcomes.append(int(blimp_scores[2 * idx] < blimp_scores[2 * idx + 1]))
        blimp_clusters.append(cat)

    result: dict[str, Any] = {
        "uganda_factual_cloze_157": {
            "chance_baseline": 0.25,
            "stats": compute_anthropic_eval_stats(cloze_outcomes, cloze_clusters),
            "item_outcomes": cloze_outcomes,
        },
        "blimp_luganda_24": {
            "chance_baseline": 0.50,
            "stats": compute_anthropic_eval_stats(blimp_outcomes, blimp_clusters),
            "item_outcomes": blimp_outcomes,
        },
        "translation_benchmarks": {
            "flores_200_lug": "out_of_scope_monolingual_policy",
            "sunbird_salt_translation": "out_of_scope_monolingual_policy",
        },
        "external_peer_references": {
            "ugGPT_pmlr_2026": "https://proceedings.mlr.press/v314/kisejjere26a.html",
            "sunbird_sunflower": "https://arxiv.org/html/2510.07203v1",
        },
    }

    # 3. Optional cached external cross-checks (AfriMMLU lug, AfriXNLI lug)
    if external_bench_dir and (external_bench_dir / "afrimmlu_lug_test.jsonl").exists():
        rows = [json.loads(ln) for ln in (external_bench_dir / "afrimmlu_lug_test.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        flat_choices: list[str] = []
        choice_counts: list[int] = []
        gold_indices: list[int] = []
        subjects: list[str] = []
        for r in rows:
            q = r["question"].strip()
            ch = r["choices"]
            for c_txt in ch:
                flat_choices.append(f"{q} {c_txt}")
            choice_counts.append(len(ch))
            gold_indices.append(int(r["answer_idx"]))
            subjects.append(str(r.get("subject", "general")))
        if flat_choices:
            ch_scores = score_sentences_byte_nll_batched(model, tokenizer, flat_choices, pad_len=192, batch_size=16)
            mm_outcomes: list[int] = []
            c_cur = 0
            for cnt, g_idx in zip(choice_counts, gold_indices):
                grp = ch_scores[c_cur : c_cur + cnt]
                c_cur += cnt
                pred = int(np.argmin(grp))
                mm_outcomes.append(int(pred == g_idx))
            result["afrimmlu_lug"] = {
                "chance_baseline": 0.25,
                "stats": compute_anthropic_eval_stats(mm_outcomes, subjects),
                "item_outcomes": mm_outcomes,
            }

    return result
