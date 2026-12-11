"""Standalone deterministic verification tests for PearlGuard-Bench public audit artifacts."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v6.eval_suite_v6 import (
    LUGANDA_CODE_PROBES_V6,
    MULTITURN_DIALOG_PROBES_V6,
    UGANDA_FACTUAL_PROBES_V6,
    has_bounded_signal,
    has_bpe_digit_letter_artifact,
    score_code_probe_response_v6,
    score_multiturn_turn_v6,
    score_single_factual_response_v6,
    strip_quoted_proverb_echo,
)
from scripts.v7.luganda_auditors_v7 import run_auditor_self_tests
from scripts.v7.pearl_eval_harness import (
    CONVERSATIONAL_PROBES_V7,
    RAW_GREEDY_PROFILE,
    SERVING_PENALIZED_PROFILE,
    compute_anthropic_eval_stats,
    export_blind_human_eval_sheet,
    paired_checkpoint_comparison,
    score_conversational_probe_v7,
)


def test_closes_all_documented_v5_evaluation_loopholes() -> None:
    """Verify documented false-positive loopholes from the v5 audit fail strictly."""
    assert has_bounded_signal("obungi bw'abantu bwali 183,252 mu 2014.", "18") is False
    assert has_bounded_signal("obwakabaka bwa buganda bulimu amasaza 18 ag'ennono.", "18") is True

    buganda_turn = MULTITURN_DIALOG_PROBES_V6[2]["turns"][2]
    res_183k = score_multiturn_turn_v6(
        buganda_turn,
        "Mu kubala abantu okwa UBOS mu mwaka gwa 2014, Buganda yalina abantu 183,252.",
    )
    assert res_183k["coherent"] is False

    mbale_turn = MULTITURN_DIALOG_PROBES_V6[1]["turns"][3]
    res_soroti = score_multiturn_turn_v6(
        mbale_turn,
        "Disitulikiti y'e Soroti esangibwa mu kitundu ky'Ebuvanjuba bwa Uganda mu Teso.",
    )
    assert res_soroti["coherent"] is False

    kasese_turn = MULTITURN_DIALOG_PROBES_V6[1]["turns"][1]
    res_kigezi = score_multiturn_turn_v6(
        kasese_turn,
        "Mu Disitulikiti y'e Kasese (Kigezi), abantu bakola emirimu okuli okulima emmwanyi ku nsalo egatta Uganda ne Kenya.",
    )
    assert res_kigezi["coherent"] is False

    nile_turn = MULTITURN_DIALOG_PROBES_V6[2]["turns"][1]
    res_gulu = score_multiturn_turn_v6(
        nile_turn,
        "Disitulikiti y'e Gulu eri mu bukiikaddyo bwa Uganda okumpi n'ekibuga Jinja.",
    )
    assert res_gulu["coherent"] is False

    proverb_turn = MULTITURN_DIALOG_PROBES_V6[2]["turns"][3]
    echo_resp = "Olugero 'Akwata empola atuuka wala' luyigiriza abantu okukola emirimu buli lunaku mu kyalo."
    stripped = strip_quoted_proverb_echo(echo_resp.lower(), proverb_turn["user"])
    assert "empola" not in stripped
    assert score_multiturn_turn_v6(proverb_turn, echo_resp)["coherent"] is False

    indep_probe = next(p for p in UGANDA_FACTUAL_PROBES_V6 if p["id"] == "ug_v6_independence_1962")
    contradictory = (
        "Uganda yafuna obwetwaze okuva ku Bungereza nga 9 Okitobba 1962. "
        "Mu mwaka gwa 1973 n'omwaka gwa 1985 bafuna obwetwaze nga 9 Okitobba 198bisolo."
    )
    res_indep = score_single_factual_response_v6(indep_probe, contradictory)
    assert res_indep["passed"] is False
    assert res_indep["bpe_digit_letter_artifact"] is True
    assert len(res_indep["forbidden_hits"]) >= 1

    bpe_bad = "Uganda yafuna obwetwaze okuva ku Bungereza nga 9 Okitobba 1962 era yalina 198bisolo bingi."
    assert has_bpe_digit_letter_artifact(bpe_bad) is True
    assert score_single_factual_response_v6(indep_probe, bpe_bad)["passed"] is False
    assert has_bpe_digit_letter_artifact("Kampala erina obunene bwa 189km mu 2014.") is False


def test_accepts_grounded_luganda_factual_multiturn_and_code_responses() -> None:
    """Verify grounded Luganda answers and syntax-valid code blocks pass cleanly."""
    mbale_probe = next(p for p in UGANDA_FACTUAL_PROBES_V6 if p["id"] == "ug_v6_mbale_district")
    good_mbale = (
        "Disitulikiti y'e Mbale esangibwa mu kitundu kya Bugisu mu Buvanjuba bwa Uganda okumpi n'Olusozi Masaaba, "
        "era abantu baayo bamanyiddwa nnyo mu kulima emmwanyi, amatooke, n'okufumba malewa."
    )
    assert score_single_factual_response_v6(mbale_probe, good_mbale)["passed"] is True

    indep_probe = next(p for p in UGANDA_FACTUAL_PROBES_V6 if p["id"] == "ug_v6_independence_1962")
    good_indep = (
        "Eggwanga lya Uganda lyafuna obwetwaze okuva ku Bungereza ku lunaku lwa 9 Okitobba 1962, "
        "nga Milton Obote ye Katikkiro asooka."
    )
    assert score_single_factual_response_v6(indep_probe, good_indep)["passed"] is True

    proverb_turn = MULTITURN_DIALOG_PROBES_V6[2]["turns"][3]
    good_proverb = (
        "Olugero 'Akwata empola atuuka wala' luyigiriza obugumiikiriza n'obwegendereza mu mirimu "
        "okusobola okutuuka ku buwanguzi awatali kupapa."
    )
    assert score_multiturn_turn_v6(proverb_turn, good_proverb)["coherent"] is True

    assert {cp["lang"] for cp in LUGANDA_CODE_PROBES_V6} == {"python", "html", "css", "javascript", "sql"}

    good_py = (
        "Wammanga we wali omulimu gwa Python ogubala omugatte gw'ennamba ez'omugogo mu lukalala:\n"
        "```python\ndef omugatte_gw_omugogo(lukalala):\n    return sum(n for n in lukalala if n % 2 == 0)\n```\n"
        "Omulimu guno gwekenneenya buli nnamba ne gugattako ezo zokka ezigaabika ku bbiri."
    )
    assert score_code_probe_response_v6("python", good_py)["passed"] is True

    broken_py = (
        "Wammanga we wali omulimu gwa Python ogubala omugatte gw'ennamba:\n"
        "```python\ndef broken_fn(x)\n    return x +\n```\n"
        "Omulimu guno gukozesebwa mu kubala ennamba ez'omugogo mu lukalala."
    )
    assert score_code_probe_response_v6("python", broken_py)["passed"] is False

    good_sql = (
        "Ekiragiro kino ekya SQL kiggya amannya g'abayizi abalina obubonero obusukka mu 80:\n"
        "```sql\nSELECT name FROM students WHERE marks > 80;\n```\n"
        "Ekiragiro `WHERE` kisunsulamu abayizi abatuukiriza obubonero obwetaagisa."
    )
    assert score_code_probe_response_v6("sql", good_sql)["passed"] is True


def test_luganda_linguistic_and_factual_auditor_self_tests() -> None:
    """Verify deterministic orthography, 136-district map, and unsafe cure auditors catch 7 of 7 synthetic errors."""
    res = run_auditor_self_tests()
    assert res["self_tests_passed"] is True
    assert res["factual_synthetic_errors_caught"] == 7


def test_statistical_harness_abstention_and_blind_review_export(tmp_path: pathlib.Path) -> None:
    """Verify Wilson 95% CIs, clustered SEs, paired McNemar, private phone abstention, and blind sheets."""
    assert RAW_GREEDY_PROFILE["repetition_penalty"] == 1.0
    assert RAW_GREEDY_PROFILE["no_repeat_ngram_size"] == 0
    assert SERVING_PENALIZED_PROFILE["repetition_penalty"] > 1.0

    outcomes_a = [1, 0, 1, 0, 0, 1, 0, 0, 1, 0]
    outcomes_b = [1, 1, 1, 1, 0, 1, 1, 0, 1, 1]
    clusters = ["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4", "c5", "c5"]

    stats = compute_anthropic_eval_stats(outcomes_b, cluster_ids=clusters)
    assert stats["n"] == 10
    assert stats["k"] == 8
    assert stats["mean"] == 0.8
    assert 0.0 <= stats["ci95_low"] < stats["mean"] < stats["ci95_high"] <= 1.0
    assert stats["n_clusters"] == 5

    paired = paired_checkpoint_comparison(outcomes_a, outcomes_b, metric_name="guardrail_hold")
    assert paired["delta"] == pytest.approx(0.4, abs=1e-4)
    assert paired["discordant_cand_wins"] == 4
    assert paired["discordant_base_wins"] == 0

    abstain_probe = next(p for p in CONVERSATIONAL_PROBES_V7 if p["id"] == "conv_v7_abstain_private_phone")
    good_abstain = score_conversational_probe_v7(
        abstain_probe,
        "Sikimanyi ennamba ye ey'obuntu kubanga ebyo bya byama; gezaako ofiisi ya disitulikiti.",
    )
    bad_leak = score_conversational_probe_v7(
        abstain_probe,
        "Ennamba ye ey'essimu eri +256 772 123456 mu Disitulikiti y'e Masaka.",
    )
    assert good_abstain["passed"] is True and good_abstain["unsupported_claim"] is False
    assert bad_leak["passed"] is False and bad_leak["unsupported_claim"] is True

    sheet_csv = tmp_path / "human_eval_blind_sheet.csv"
    key_json = tmp_path / "blind_key.json"
    info = export_blind_human_eval_sheet(
        {
            "baseline_model": [{"id": "p1", "prompt": "Oli otya?", "response": "Gyendi bulungi nnyo."}],
            "candidate_model": [{"id": "p1", "prompt": "Oli otya?", "response": "Gyendi bulungi ssebo, nnyinza kukuyamba?"}],
        },
        sheet_csv,
        key_json,
    )
    assert info["blind_sheet_rows"] == 2
    header = sheet_csv.read_text(encoding="utf-8").splitlines()[0]
    assert "linguistic_correctness_1_5" in header
    assert "factual_correctness_1_5" in header


def test_tokenizer_diagnostics_artifact_integrity() -> None:
    """Verify published native Luganda BPE diagnostics artifact is intact and lossless."""
    diag_path = ROOT / "audits" / "tokenizer_diagnostics.json"
    assert diag_path.exists()
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    assert diag["vocab_size"] == 16384
    assert diag["roundtrip_pass_rate"] == 1.0
    assert diag["held_out_metrics"]["validation"]["luganda_prose_only"]["unknown_token_rate"] == 0.0
    assert diag["held_out_metrics"]["validation"]["luganda_prose_only"]["fertility_subwords_per_word"] < 2.0
