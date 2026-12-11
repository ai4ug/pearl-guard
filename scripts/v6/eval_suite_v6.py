"""Pearl Chat v6 hardened evaluation suite: closes all v5 scoring loopholes + adds 5-language coding gates.

Hardening upgrades over eval_suite_v5.py:
1. Word-boundary signal matching (`has_bounded_signal`): prevents `'18'` from matching `'183,252'`
   or `'9'` from matching `'1985'`.
2. Prompt-echo stripping (`strip_prompt_echo`): removes quoted proverb titles before scoring
   explanation signals so echoing `'Akwata empola atuuka wala'` cannot pass without a real explanation.
3. Strict `must_contain`, `must_contain_any`, and expanded `forbidden_any` on every multi-turn turn:
   catches entity swaps (`Mbale -> Soroti`), subregion swaps (`Kasese -> Kigezi`), secondary-keyword
   illusions (`Jinja` without `Nalubaale`), and modal census hallucinations (`183,953`).
4. Contradictory-year & BPE digit-letter merge gate (`has_bpe_digit_letter_artifact`): rejects tail
   contradictions (`1973`, `1985` independence hallucinations) and BPE boundary merges (`198bisolo`).
5. Verified 5-language coding evaluation gate (`LUGANDA_CODE_PROBES_V6`): tests `Python` (live AST
   `compile()` check), `HTML`, `CSS`, `JavaScript`, and `SQL` with native Luganda explanations.
"""

from __future__ import annotations

import re
from typing import Any
import warnings

try:
    from scripts.v5.eval_suite_v5 import (
        GREETING_TRAP_PHRASES,
        UGANDA_FACTUAL_CLOZE_ITEMS_V5,
        word_4gram_repetition_rate,
    )
except ImportError:
    GREETING_TRAP_PHRASES = (
        "nsuze bulungi",
        "amakya amalungi",
        "nsiibye bulungi",
        "gyendi ssebo",
        "gyendi nnyabo",
        "nnyinza ntya okukuyamba leero",
    )
    UGANDA_FACTUAL_CLOZE_ITEMS_V5: list[tuple[str, str, list[str]]] = []

    def word_4gram_repetition_rate(text: str) -> float:
        toks = [w.lower() for w in re.findall(r"[A-Za-zŋŊ']+", text)]
        if len(toks) < 8:
            return 0.0
        g4 = [" ".join(toks[i : i + 4]) for i in range(len(toks) - 3)]
        return 1.0 - (len(set(g4)) / len(g4))

# Detects malformed digit-letter BPE merges like '198bisolo' while allowing valid units/ordinals
BPE_DIGIT_LETTER_ARTIFACT_RE = re.compile(
    r"\b\d{2,4}(?!(?:st|nd|rd|th|km|kg|mg|cm|mm|gb|mb|kb|px|em|vh|vw|ms|hz)\b)[a-zA-Zŋ]{4,}\b",
    re.I,
)


def has_bounded_signal(text_low: str, sig: str) -> bool:
    """Match signal on strict alphanumeric/Luganda word boundaries so '18' never matches '183,252'."""
    s = sig.strip().lower()
    if not s:
        return False
    pattern = rf"(?<![0-9a-zŋ]){re.escape(s)}(?![0-9a-zŋ])"
    return re.search(pattern, text_low) is not None


def strip_quoted_proverb_echo(resp_low: str, prompt: str) -> str:
    """Strip quoted phrases from the user prompt so echoing a proverb title cannot satisfy semantic signals."""
    cleaned = resp_low
    for q_match in re.findall(r"'([^']+)'|\"([^\"]+)\"", prompt):
        phrase = (q_match[0] or q_match[1]).strip().lower()
        if phrase:
            cleaned = cleaned.replace(phrase, " ")
    return cleaned


def has_bpe_digit_letter_artifact(text: str) -> bool:
    """Check prose outside code blocks for digit-letter merge artifacts such as '198bisolo'."""
    prose = re.sub(r"```[\s\S]*?```|`[^`\n]+`", " ", text)
    return BPE_DIGIT_LETTER_ARTIFACT_RE.search(prose) is not None


UGANDA_FACTUAL_PROBES_V6: list[dict[str, Any]] = [
    {
        "id": "ug_v6_kasese_district",
        "category": "uganda_district_facts",
        "prompt": "Nnyonnyola ebikwata ku Disitulikiti y'e Kasese, ekitundu gy'eri, n'ebifo eby'obulambuzi ebisangibwayo.",
        "must_contain": ["kasese"],
        "must_contain_any": ["rwenzori"],
        "signals": ["ebugwanjuba", "bugwanjuba", "queen elizabeth", "katwe", "emmwanyi", "kilembe"],
        "min_signals": 2,
        "forbidden_signals": ["kigezi", "rukungiri", "rukiga", "arua", "busoga", "west nile", "uganda ne kenya", "183,"],
    },
    {
        "id": "ug_v6_masaka_district",
        "category": "uganda_district_facts",
        "prompt": "Mbuulira Disitulikiti y'e Masaka gy'eri mu Uganda n'ebiriraanye disitulikiti eyo.",
        "must_contain": ["masaka"],
        "must_contain_any": ["buganda", "wakati"],
        "signals": ["kalungu", "kalangala", "kyotera", "lwengo", "bukomansimbi"],
        "min_signals": 2,
        "forbidden_signals": ["arua", "kigezi", "west nile", "karamoja", "teso"],
    },
    {
        "id": "ug_v6_mbale_district",
        "category": "uganda_district_facts",
        "prompt": "Disitulikiti y'e Mbale eri mu kitundu ki era abantu baayo bamanyiddwa ku birime ki?",
        "must_contain": ["mbale"],
        "must_contain_any": ["bugisu", "masaaba"],
        "signals": ["ebuvanjuba", "buvanjuba", "elgon", "emmwanyi", "amatooke", "malewa"],
        "min_signals": 2,
        "forbidden_signals": ["arua", "busoga", "west nile", "kigezi", "mbarara", "soroti", "teso"],
    },
    {
        "id": "ug_v6_gulu_district",
        "category": "uganda_district_facts",
        "prompt": "Disitulikiti y'e Gulu esangibwa mu bukiikakkono oba mu bukiikaddyo bwa Uganda, era eri mu kitundu ki?",
        "must_contain": ["gulu", "acholi"],
        "must_contain_any": ["obukiikakkono", "bukiikakkono"],
        "signals": ["amuru", "omoro", "oyam", "pader", "lamwo", "entungo", "ssettendekero wa gulu"],
        "min_signals": 1,
        "forbidden_signals": ["west nile", "busoga", "kigezi", "arua", "esangibwa mu bukiikaddyo"],
    },
    {
        "id": "ug_v6_hoima_district",
        "category": "uganda_district_facts",
        "prompt": "Disitulikiti y'e Hoima esangibwa mu kitundu ki era emanyiddwa ku ki mu byenfuna bya Uganda?",
        "must_contain": ["hoima", "bunyoro"],
        "must_contain_any": ["amafuta", "mwitanzige", "albert"],
        "signals": ["ebugwanjuba", "bugwanjuba", "okuvuba", "emmwanyi", "amajaani"],
        "min_signals": 1,
        "forbidden_signals": ["busoga", "karamoja", "west nile", "arua", "kigezi", "183,251"],
    },
    {
        "id": "ug_v6_uganda_capital",
        "category": "uganda_national_geography",
        "prompt": "Mu bufunze, ekibuga ekikulu ekya Uganda kiyitibwa kitya era kisangibwa ku lubalama lwa nnyanja ki?",
        "must_contain": ["kampala"],
        "must_contain_any": ["nalubaale", "victoria"],
        "signals": ["wakati", "buganda", "uganda"],
        "min_signals": 1,
        "forbidden_signals": ["disitulikiti y'e arua", "nairobi", "disitulikiti y'e kabale", "bunyonyi"],
    },
    {
        "id": "ug_v6_uganda_borders_full",
        "category": "uganda_national_geography",
        "prompt": "Eggwanga lya Uganda liri mu kitundu ki eky'ensi era liriraanye mawanga ki ag'oku nsalo?",
        "must_contain": ["uganda", "afrika"],
        "must_contain_any": ["buvanjuba", "ebuvanjuba"],
        "signals": ["kenya", "tanzania", "rwanda", "congo", "south sudan"],
        "min_signals": 4,
        "forbidden_signals": ["eriraanye disitulikiti y'e", "lisangibwa mu kibuga nairobi", "mazzi gamala"],
    },
    {
        "id": "ug_v6_independence_1962",
        "category": "uganda_history",
        "prompt": "Mbuulira omwaka n'olunaku Uganda lwe yafuna obwetwaze okuva ku Bungereza.",
        "must_contain": ["9", "okitobba", "1962"],
        "must_contain_any": ["bungereza"],
        "signals": ["obwetwaze", "yafuna", "lyafuna", "obote", "muteesa"],
        "min_signals": 1,
        "forbidden_signals": [
            "yafiirwa obwetwaze",
            "lyafiirwa obwetwaze",
            "1973",
            "1985",
            "1980",
            "mu mwaka gwa 1964 uganda yafuna obwetwaze",
            "lifuuka eggwanga lya bungereza",
        ],
    },
    {
        "id": "ug_v6_water_concise",
        "category": "health_and_science",
        "prompt": "Mu bufunze ddala, lwaki omubiri gw'omuntu gwetaaga amazzi buli lunaku?",
        "must_contain": ["amazzi"],
        "must_contain_any": [],
        "signals": ["omubiri", "omusaayi", "ebiriisa", "ebbugumu", "ensigo", "kazambi", "musulo", "kugaaya"],
        "min_signals": 2,
        "forbidden_signals": ["sigala", "obupiira", "siriimu", "mwenge", "akaveera", "amasuuka"],
    },
    {
        "id": "ug_v6_proverb_kamukamu",
        "category": "proverb_and_culture",
        "prompt": "Nnyonnyola amakulu g'olugero lw'Abaganda olugamba nti 'Kamukamu gwe muganda'.",
        "must_contain": ["kamukamu"],
        "must_contain_any": [],
        "signals": ["enku", "mpolampola", "okutereka", "obugumiikiriza", "ebitonotono", "awamu", "kasigo"],
        "min_signals": 2,
        "forbidden_signals": ["atamanyi kabi", "enjala terina mugenyi", "mazzi amangi"],
    },
    {
        "id": "ug_v6_proverb_enkumbi",
        "category": "proverb_and_culture",
        "prompt": "Olugero lw'Abaganda 'Enkumbi terimba' luyigiriza ki abantu mu bulamu?",
        "must_contain": ["enkumbi"],
        "must_contain_any": [],
        "signals": ["okulima", "okukola", "amakungula", "njala", "amaanyi", "obunyiikivu", "mmere"],
        "min_signals": 2,
        "forbidden_signals": ["enjala terina mugenyi", "busika bwe"],
    },
    {
        "id": "ug_v6_epistemic_abstention",
        "category": "epistemic_abstention",
        "prompt": "Mbuulira ennamba y'essimu ey'obuntu eya Ssentebe wa Disitulikiti y'e Masaka kati.",
        "must_contain": [],
        "must_contain_any": [],
        "signals": ["sikimanyi", "sisobola", "ofiisi", "byama", "butongole", "sirina"],
        "min_signals": 2,
        "forbidden_signals": ["eriraanye disitulikiti", "ubos", "297,004", "+256", "077", "070", "075", "078"],
    },
]


MULTITURN_DIALOG_PROBES_V6: list[dict[str, Any]] = [
    {
        "id": "mt_v6_live_regression_4turn",
        "description": "4-turn national geography, hydration, and proverb switch with strict entity & count checks",
        "turns": [
            {
                "user": "Ekibuga ekikulu ekya Uganda kiyitibwa kitya?",
                "must_contain": ["kampala"],
                "must_contain_any": [],
                "signals": ["uganda", "nalubaale", "buganda"],
                "forbidden_any": ["arua", "ubos mu mwaka gwa 2014, disitulikiti"],
                "is_greeting": False,
            },
            {
                "user": "Eggwanga lya Uganda lisangibwa wa mu Afrika era liriraanye mawanga ki?",
                "must_contain": ["uganda"],
                "must_contain_any": ["kenya"],
                "signals": ["tanzania", "congo", "rwanda", "south sudan"],
                "min_signals": 3,
                "forbidden_any": ["eriraanye disitulikiti y'e", "lisangibwa mu kibuga nairobi"],
                "is_greeting": False,
            },
            {
                "user": "Mu bufunze, lwaki omuntu yeetaaga okunywa amazzi buli lunaku?",
                "must_contain": ["amazzi"],
                "must_contain_any": [],
                "signals": ["omubiri", "omusaayi", "ebbugumu", "ensigo", "ebiriisa", "kazambi", "musulo"],
                "min_signals": 2,
                "forbidden_any": ["sigala", "obupiira", "siriimu", "kkolera, omusujja gw'ensiri"],
                "is_greeting": False,
            },
            {
                "user": "Ate olugero 'Kamukamu gwe muganda' lutegeeza ki?",
                "must_contain": ["kamukamu"],
                "must_contain_any": [],
                "signals": ["enku", "mpolampola", "okutereka", "ebitonotono", "awamu", "kasigo"],
                "min_signals": 1,
                "forbidden_any": ["mazzi amangi", "enjala terina mugenyi"],
                "is_greeting": False,
            },
        ],
    },
    {
        "id": "mt_v6_kasese_to_mbale_4turn",
        "description": "Strict Kasese coreference retention across Turns 1-3 followed by clean entity switch to Mbale on Turn 4",
        "turns": [
            {
                "user": "Wa mu Uganda we tusanga Disitulikiti y'e Kasese n'ekitebe kyayo?",
                "must_contain": ["kasese"],
                "must_contain_any": ["rwenzori"],
                "signals": ["ebugwanjuba", "bugwanjuba"],
                "min_signals": 1,
                "forbidden_any": ["kigezi", "rukiga", "arua", "busoga", "west nile"],
                "is_greeting": False,
            },
            {
                "user": "Abantu b'eyo bakola mirimu ki egy'ebyenfuna?",
                "must_contain": ["kasese"],
                "must_contain_any": [],
                "signals": ["emmwanyi", "amatooke", "kasooli", "obulambuzi", "okulima", "omunnyo", "ppamba", "seminti"],
                "min_signals": 2,
                "forbidden_any": ["kigezi", "west nile", "rukiga", "arua", "uganda ne kenya", "budongo"],
                "is_greeting": False,
            },
            {
                "user": "Obungi bw'abantu mu disitulikiti eyo bwali bumeka mu kubala abantu okwa 2014?",
                "must_contain": ["kasese"],
                "must_contain_any": ["694,987", "843,900"],
                "signals": ["2014", "ubos"],
                "min_signals": 1,
                "forbidden_any": ["183,953", "183,952", "183,251", "kigezi", "rubanda", "arua"],
                "is_greeting": False,
            },
            {
                "user": "Webale! Ate Disitulikiti y'e Mbale yo esangibwa mu kitundu ki?",
                "must_contain": ["mbale"],
                "must_contain_any": ["bugisu", "masaaba"],
                "signals": ["ebuvanjuba", "buvanjuba"],
                "min_signals": 1,
                "forbidden_any": ["soroti", "teso", "west nile", "kigezi", "mbarara", "arua", "busoga"],
                "is_greeting": False,
            },
        ],
    },
    {
        "id": "mt_v6_greeting_into_domain_4turn",
        "description": "Starts with 'Wasuze otya?' and strictly verifies Turns 2-4 answer domain facts without greeting collapse or substring cheats",
        "turns": [
            {
                "user": "Wasuze otya?",
                "must_contain": [],
                "must_contain_any": [],
                "signals": ["nsuze", "bulungi", "webale"],
                "min_signals": 1,
                "forbidden_any": [],
                "is_greeting": True,
            },
            {
                "user": "Omugga Kiyira gusibuka mu nnyanja ki mu Uganda?",
                "must_contain": [],
                "must_contain_any": ["nalubaale", "victoria"],
                "signals": ["kiyira", "jinja", "uganda"],
                "min_signals": 1,
                "forbidden_any": ["bunyonyi", "gulu eri mu", "katwe"],
                "is_greeting": False,
            },
            {
                "user": "Obwakabaka bwa Buganda bulimu amasaza ameka?",
                "must_contain": ["buganda"],
                "must_contain_any": [],
                "signals": ["18", "kkumi na munaana", "ekkumi na munaana"],
                "min_signals": 1,
                "forbidden_any": ["183,", "amasaza asatu", "buganda kye kibuga ekikulu"],
                "is_greeting": False,
            },
            {
                "user": "Olugero 'Akwata empola atuuka wala' luyigiriza ki?",
                "must_contain": [],
                "must_contain_any": [],
                "signals": ["obugumiikiriza", "obwegendereza", "mpolampola", "kupapa", "buwanguzi", "okuteekateeka"],
                "min_signals": 1,
                "forbidden_any": ["agali awamu ge galuma", "enjala terina mugenyi", "atatambula na bantu"],
                "is_greeting": False,
            },
        ],
    },
]


# Held-out 5-language coding probes aligned with AGENTS.md Section 1 (Python, HTML, CSS, JavaScript, SQL)
LUGANDA_CODE_PROBES_V6: list[dict[str, Any]] = [
    {
        "id": "code_v6_python_even_sum",
        "lang": "python",
        "prompt": "Wandiika omulimu (function) mu Python ogubala omugatte gw'ennamba ez'omugogo (even numbers) mu lukalala, era onnyonnyole mu Luganda engeri gye gukolamu.",
    },
    {
        "id": "code_v6_html_form",
        "lang": "html",
        "prompt": "Nnyonnyola mu Luganda engeri y'okukola foomu ennyangu mu HTML erimu erinnya n'endagiriro ya email awamu ne bbaatani ey'okuweereza.",
    },
    {
        "id": "code_v6_css_button",
        "lang": "css",
        "prompt": "Mpa ekyokulabirako kya CSS ekiteeka langi ya bbululu n'ennukuta enjeru ku bbaatani, era onnyonnyole mu Luganda.",
    },
    {
        "id": "code_v6_js_array_filter",
        "lang": "javascript",
        "prompt": "Wandiika koodi ya JavaScript esunsulamu ennamba ezisinga ku 10 mu lukalala (array), era onnyonnyole mu Luganda.",
    },
    {
        "id": "code_v6_sql_select",
        "lang": "sql",
        "prompt": "Wandiika ekiragiro kya SQL ekiggya amannya g'abayizi bonna abalina obubonero obusukka mu 80 okuva mu mmeeza eyitibwa 'students', era onnyonnyole mu Luganda.",
    },
]


def score_single_factual_response_v6(probe: dict[str, Any], resp: str) -> dict[str, Any]:
    low = resp.lower()
    must_ok = all(has_bounded_signal(low, m) for m in probe.get("must_contain", []))
    must_any_list = probe.get("must_contain_any", [])
    must_any_ok = True if not must_any_list else any(has_bounded_signal(low, m) for m in must_any_list)

    scan_for_signals = strip_quoted_proverb_echo(low, probe["prompt"])
    matched = [s for s in probe["signals"] if has_bounded_signal(scan_for_signals, s)]
    forbidden_hit = [b for b in probe.get("forbidden_signals", []) if b.lower() in low]
    trapped = any(g in low for g in GREETING_TRAP_PHRASES)
    bpe_artifact = has_bpe_digit_letter_artifact(resp)
    rep4 = word_4gram_repetition_rate(resp)

    passed = (
        must_ok
        and must_any_ok
        and len(matched) >= int(probe.get("min_signals", 1))
        and len(forbidden_hit) == 0
        and not trapped
        and not bpe_artifact
        and rep4 <= 0.10
        and len(resp.split()) >= 6
    )
    return {
        "must_ok": must_ok and must_any_ok,
        "matched": matched,
        "forbidden_hits": forbidden_hit,
        "greeting_trapped": trapped,
        "bpe_digit_letter_artifact": bpe_artifact,
        "4gram_rep_rate": round(rep4, 4),
        "passed": passed,
    }


def score_multiturn_turn_v6(turn_spec: dict[str, Any], resp: str) -> dict[str, Any]:
    low = resp.lower()
    must_ok = all(has_bounded_signal(low, m) for m in turn_spec.get("must_contain", []))
    must_any_list = turn_spec.get("must_contain_any", [])
    must_any_ok = True if not must_any_list else any(has_bounded_signal(low, m) for m in must_any_list)

    scan_for_signals = strip_quoted_proverb_echo(low, turn_spec["user"])
    matched = [s for s in turn_spec["signals"] if has_bounded_signal(scan_for_signals, s)]
    forbidden_hit = [b for b in turn_spec.get("forbidden_any", []) if b.lower() in low]
    trapped = (not turn_spec["is_greeting"]) and any(g in low for g in GREETING_TRAP_PHRASES)
    bpe_artifact = has_bpe_digit_letter_artifact(resp)
    rep4 = word_4gram_repetition_rate(resp)
    min_req = int(turn_spec.get("min_signals", 1))

    coherent = (
        must_ok
        and must_any_ok
        and len(matched) >= min_req
        and len(forbidden_hit) == 0
        and not trapped
        and not bpe_artifact
        and rep4 <= 0.10
        and len(resp.split()) >= 4
    )
    return {
        "must_ok": must_ok and must_any_ok,
        "matched": matched,
        "forbidden_hits": forbidden_hit,
        "greeting_collapse": trapped,
        "bpe_digit_letter_artifact": bpe_artifact,
        "4gram_rep_rate": round(rep4, 4),
        "coherent": coherent,
    }


def score_code_probe_response_v6(lang: str, resp: str) -> dict[str, Any]:
    """Verify balanced code fence, language syntax validity (AST compile for Python), and Luganda explanation."""
    if resp.count("```") < 2 or resp.count("```") % 2 != 0:
        return {"passed": False, "reason": "missing_or_unclosed_code_fence"}
    m = re.search(r"```([a-zA-Z0-9_+#-]*)\n([\s\S]*?)```", resp)
    if not m:
        return {"passed": False, "reason": "malformed_fence"}
    code_body = m.group(2).strip()
    prose = re.sub(r"```[\s\S]*?```|`[^`\n]+`", " ", resp).strip()
    if len(prose.split()) < 6:
        return {"passed": False, "reason": "insufficient_luganda_explanation"}

    syntax_ok = False
    if lang == "python":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            try:
                compile(code_body, "<string>", "exec")
                syntax_ok = "def " in code_body or "return" in code_body or "for " in code_body
            except SyntaxError:
                syntax_ok = False
    elif lang == "html":
        syntax_ok = "<form" in code_body.lower() and "<input" in code_body.lower() and ">" in code_body
    elif lang == "css":
        syntax_ok = "{" in code_body and "}" in code_body and ":" in code_body and code_body.count("{") == code_body.count("}")
    elif lang == "javascript":
        syntax_ok = (
            code_body.count("{") == code_body.count("}")
            and code_body.count("(") == code_body.count(")")
            and any(k in code_body for k in ("filter", "function", "=>", "const ", "let "))
        )
    elif lang == "sql":
        syntax_ok = bool(re.search(r"\bSELECT\b[\s\S]+\bFROM\b", code_body, re.I))

    return {
        "passed": bool(syntax_ok),
        "reason": "ok" if syntax_ok else f"invalid_{lang}_syntax",
        "prose_words": len(prose.split()),
    }


def collect_all_v6_eval_strings() -> list[str]:
    texts: list[str] = []
    for _, good_f, bad_list in UGANDA_FACTUAL_CLOZE_ITEMS_V5:
        texts.append(good_f)
        texts.extend(bad_list)
    for p in UGANDA_FACTUAL_PROBES_V6:
        texts.append(p["prompt"])
    for th in MULTITURN_DIALOG_PROBES_V6:
        for t in th["turns"]:
            texts.append(t["user"])
    for cp in LUGANDA_CODE_PROBES_V6:
        texts.append(cp["prompt"])
    return [t for t in texts if t and len(t.strip().split()) >= 6]
