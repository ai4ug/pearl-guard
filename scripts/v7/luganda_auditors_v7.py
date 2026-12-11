"""Luganda linguistic review and Ugandan factual verification auditors (Skills 2 and 3).

Implements:
- `.agents/skills/luganda-linguistic-review/SKILL.md`: Unicode NFC normalization (keeping raw_text
  immutable), CV/CVV vowel-ratio checks (0.25-0.78), valid eng (ŋ/Ŋ), geminate counts, illegal
  triple-consonant detection, 4-gram repetition >= 0.25 quarantine, code-switching ratio (>35%),
  dialect/register classification, and mandatory self-tests.
- `.agents/skills/factual-verification/SKILL.md`: Atomic claim extraction, deterministic Ugandan
  ground-truth contradiction rules (capital, 9 October 1962 independence, UBOS 136 districts and
  subregion map, Lake Victoria/Nalubaale, River Nile/Kiyira, Kabaka, UGX currency, unsafe clinical
  cure claims), verification_status tagging, and mandatory 100% synthetic-error detection tests.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

CODE_SPAN_RE = re.compile(r"```[\s\S]*?```|`[^`\n]+`")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
VOWELS = set("aeiouAEIOU")
CONSONANTS = set("bcdfghjklmnpqrstvwxyzŋBCDFGHJKLMNPQRSTVWXYZŊ")

# Illegal triple identical consonants in standard 1947 Luganda orthography
ILLEGAL_TRIPLE_CONS_RE = re.compile(r"([bcdfghjklmnpqrstvwxyzŋ])\1\1", re.I)
GEMINATE_RE = re.compile(r"(gg|kk|bb|dd|tt|mm|nn|pp|jj|vv|zz|cc|ŋŋ)", re.I)
MOJIBAKE_RE = re.compile(r"(?:Ã.|Â.|â€|ï¿½|\ufffd|·øÉ|ῃ)")

BOILERPLATE_RE = re.compile(
    r"(?:as an ai language model|i cannot fulfill this request|click here to subscribe|"
    r"all rights reserved|cookie policy|lorem ipsum|subscribe to our newsletter)",
    re.I,
)

VALID_SHORT_GREETINGS = {
    "oli otya",
    "oli otya?",
    "wasuze otya",
    "wasuze otya?",
    "osiibye otya",
    "osiibye otya?",
    "gyebale ko",
    "gyebale ko!",
    "gyebale ko ssebo",
    "gyebale ko nnyabo",
    "webale nnyo",
    "mwasuze mutya",
    "mwasuze mutya?",
    "kiki ky'okoze leero?",
    "nsuze bulungi",
    "gyendi bulungi",
}

NON_LG_STOPWORDS = {
    "the", "and", "that", "have", "with", "this", "from", "they", "would", "there", "their",
    "what", "about", "which", "when", "make", "like", "just", "know", "people", "into", "year",
    "your", "good", "some", "could", "them", "other", "than", "then", "look", "only", "come",
    "over", "think", "also", "back", "after", "work", "first", "well", "even", "want", "because",
    "these", "give", "most", "should", "where", "however", "therefore", "between", "through",
    "sana", "katika", "kwamba", "lakini", "ambayo", "ambao", "kutoka", "hii", "hizi", "yake",
    "zake", "wake", "kwa", "yeye", "sisi", "ninyi", "wao", "ndiyo", "hapana", "asante",
}
# Note: 'kwa' is valid Luganda Class-15 genitive ("kwa mugaso"), so exclude it from Swahili stopword penalty
NON_LG_STOPWORDS.discard("kwa")

# Canonical 136 Ugandan districts -> cultural subregion ground-truth map
DISTRICT_TO_SUBREGION: dict[str, str] = {}
_SUBREGION_DISTRICTS: dict[str, list[str]] = {
    "buganda": [
        "buikwe", "bukomansimbi", "butambala", "buvuma", "gomba", "kalangala", "kalungu",
        "kampala", "kayunga", "kiboga", "kyankwanzi", "kyotera", "luwero", "luweero", "lwengo",
        "lyantonde", "masaka", "mityana", "mpigi", "mubende", "mukono", "nakaseke",
        "nakasongola", "rakai", "sembabule", "ssembabule", "wakiso", "kassanda",
    ],
    "busoga": [
        "bugiri", "bugweri", "buyende", "iganga", "jinja", "kaliro", "kamuli",
        "luuka", "mayuge", "namayingo", "namutumba",
    ],
    "bugisu": ["bududa", "bulambuli", "manafwa", "mbale", "namisindwa", "sironko"],
    "bukedi": ["budaka", "busia", "butaleja", "butebo", "kibuku", "pallisa", "tororo"],
    "teso": [
        "amuria", "bukedea", "kaberamaido", "kalaki", "kapelebyong", "katakwi",
        "kumi", "ngora", "serere", "soroti",
    ],
    "sebei": ["bukwo", "kween", "kapchorwa"],
    "karamoja": [
        "abim", "amudat", "kaabong", "karenga", "kotido", "moroto",
        "nabilatuk", "nakapiripirit", "napak",
    ],
    "acholi": ["agago", "amuru", "gulu", "kitgum", "lamwo", "nwoya", "omoro", "pader"],
    "lango": ["alebtong", "amolatar", "apac", "dokolo", "kole", "kwania", "lira", "oyam", "otuke"],
    "west nile": [
        "adjumani", "arua", "koboko", "madi-okollo", "maracha", "moyo",
        "nebbi", "obongi", "pakwach", "terego", "yumbe", "zombo",
    ],
    "bunyoro": ["buliisa", "hoima", "kagadi", "kakumiro", "kibaale", "kikuube", "kiryandongo", "masindi"],
    "tooro": ["bundibugyo", "kabarole", "kamwenge", "kitagwenda", "kyegegwa", "kyenjojo", "ntoroko"],
    "rwenzori": ["kasese", "bundibugyo", "ntoroko"],
    "ankole": [
        "buhweju", "bushenyi", "ibanda", "isingiro", "kiruhura", "kazo",
        "mbarara", "mitooma", "ntungamo", "rubirizi", "rwampara", "sheema",
    ],
    "kigezi": ["kabale", "kanungu", "kisoro", "rubanda", "rukiga", "rukungiri"],
}
for _sub, _dists in _SUBREGION_DISTRICTS.items():
    for _d in _dists:
        DISTRICT_TO_SUBREGION.setdefault(_d, _sub)

# Allow valid dual labels (Kasese/Bundibugyo/Ntoroko appear as Rwenzori or historic Tooro; Bugisu = Masaaba)
DISTRICT_ALLOWED_SUBREGIONS: dict[str, set[str]] = {
    d: {sub} for d, sub in DISTRICT_TO_SUBREGION.items()
}
for _rw in ("kasese", "bundibugyo", "ntoroko"):
    DISTRICT_ALLOWED_SUBREGIONS[_rw] = {"rwenzori", "tooro"}
for _bg in _SUBREGION_DISTRICTS["bugisu"]:
    DISTRICT_ALLOWED_SUBREGIONS[_bg] = {"bugisu", "masaaba"}
ALL_KNOWN_SUBREGIONS = set(_SUBREGION_DISTRICTS.keys()) | {"masaaba"}


def normalize_luganda_nfc(raw_text: str) -> str:
    """Return NFC-normalized text without ever mutating the caller's raw_text."""
    text = unicodedata.normalize("NFC", str(raw_text or ""))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def word_4gram_rep_rate(text: str) -> float:
    toks = [w.lower() for w in re.findall(r"[A-Za-zŋŊ']+", text)]
    if len(toks) < 8:
        return 0.0
    g4 = [" ".join(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return 1.0 - (len(set(g4)) / len(g4))


def classify_dialect_register(text: str, source_id: str, content_type: str) -> str:
    low = text.lower()
    src = source_id.lower()
    if "code" in src or "```" in text:
        return "technical_luganda_code"
    if "asr" in src or "tts" in src or "radio" in src:
        return "spoken_standard_luganda"
    if "proverb" in src or "olugero" in low or content_type == "proverb":
        return "literary_proverb_luganda"
    if content_type in ("conversation", "conversational_greeting") or any(g in low for g in ("oli otya", "wasuze otya", "gyebale ko")):
        return "conversational_standard_luganda"
    if "bible" in src or "contemporary_narrative" in src or "literary" in src or "book" in content_type:
        return "literary_standard_luganda"
    return "formal_standard_luganda"


def audit_luganda_linguistics(
    raw_text: str,
    source_id: str = "",
    content_type: str = "paragraph",
    is_code_record: bool = False,
) -> dict[str, Any]:
    """Run automated Luganda linguistic review per `.agents/skills/luganda-linguistic-review/SKILL.md`."""
    norm = normalize_luganda_nfc(raw_text)
    low_clean = norm.strip().lower()

    # Never discard valid short everyday Luganda greetings
    if low_clean in VALID_SHORT_GREETINGS:
        return {
            "normalized_text": norm,
            "status": "pass",
            "reasons": [],
            "needs_human_review": False,
            "dialect_register": "conversational_standard_luganda",
            "metrics": {
                "vowel_ratio": 0.50,
                "non_lg_stopword_ratio": 0.0,
                "rep4_rate": 0.0,
                "geminate_count": len(GEMINATE_RE.findall(norm)),
                "has_eng_char": ("ŋ" in norm or "Ŋ" in norm),
            },
        }

    prose = CODE_SPAN_RE.sub(" ", norm) if is_code_record else norm
    prose_no_url = URL_RE.sub(" ", prose)

    reasons: list[str] = []
    if MOJIBAKE_RE.search(prose_no_url):
        reasons.append("mojibake_or_encoding_corruption")
    if BOILERPLATE_RE.search(prose_no_url):
        reasons.append("synthetic_boilerplate_or_refusal")

    alpha_chars = [c for c in prose_no_url if c.isalpha() or c in ("ŋ", "Ŋ")]
    v_count = sum(1 for c in alpha_chars if c in VOWELS)
    vowel_ratio = v_count / max(1, len(alpha_chars))
    if len(alpha_chars) >= 24 and not (0.25 <= vowel_ratio <= 0.78):
        reasons.append("vowel_ratio_out_of_range")

    words = [w.lower() for w in re.findall(r"[A-Za-zŋŊ']+", prose_no_url)]
    non_lg_hits = sum(1 for w in words if w in NON_LG_STOPWORDS)
    non_lg_ratio = non_lg_hits / max(1, len(words))
    # Monolingual prose >35% English/Swahili stopwords is quarantined
    if (not is_code_record) and len(words) >= 8 and non_lg_ratio > 0.35:
        reasons.append("excessive_non_luganda_code_switching")
    elif is_code_record and len(words) >= 12 and non_lg_ratio > 0.42:
        reasons.append("excessive_non_luganda_code_prose")

    # Illegal triple consonants (exclude valid abbreviations like www/xxx or Roman numerals iii)
    triple_hits = [
        m.group(0)
        for m in ILLEGAL_TRIPLE_CONS_RE.finditer(prose_no_url)
        if m.group(0).lower() not in ("www", "iii")
    ]
    if len(triple_hits) >= 2 or (len(words) < 30 and len(triple_hits) >= 1):
        reasons.append("illegal_triple_consonant")

    # Unspaced concatenation check outside code/URLs
    long_concat = [w for w in words if len(w) > 36 and "'" not in w]
    if long_concat:
        reasons.append("unspaced_concatenation")

    rep4 = word_4gram_rep_rate(prose_no_url)
    if rep4 >= 0.25 and len(words) >= 16:
        reasons.append("high_4gram_repetition")

    status = "quarantine" if reasons else "pass"
    needs_human_review = False
    if status == "pass":
        # Route borderline code-switching (18%-35%) or borderline vowel ratio to human review queue
        if (not is_code_record and non_lg_ratio >= 0.18) or (len(alpha_chars) >= 24 and (vowel_ratio < 0.30 or vowel_ratio > 0.72)):
            needs_human_review = True

    return {
        "normalized_text": norm,
        "status": status,
        "reasons": reasons,
        "needs_human_review": needs_human_review,
        "dialect_register": classify_dialect_register(norm, source_id, content_type),
        "metrics": {
            "vowel_ratio": round(vowel_ratio, 4),
            "non_lg_stopword_ratio": round(non_lg_ratio, 4),
            "rep4_rate": round(rep4, 4),
            "geminate_count": len(GEMINATE_RE.findall(prose_no_url)),
            "has_eng_char": ("ŋ" in prose_no_url or "Ŋ" in prose_no_url),
        },
    }


FACTUAL_CONTENT_TYPES = {
    "qa",
    "encyclopedic",
    "concise_qa",
    "detailed_explanation",
    "multi_turn_dialog",
    "reading_comprehension",
    "article",
}
FACTUAL_DOMAINS = {
    "geography_and_tourism",
    "history_culture_and_kingdoms",
    "civic_life_and_law",
    "health_and_medicine",
    "encyclopedic_knowledge",
    "agriculture",
}


def extract_atomic_claims(text: str) -> list[dict[str, str]]:
    """Extract atomic Ugandan factual claims from QA or encyclopedic text."""
    claims: list[dict[str, str]] = []
    low = text.lower()
    if "ekibuga ekikulu" in low and "uganda" in low:
        claims.append({"type": "national_capital", "snippet": text[:180]})
    if "obwetwaze" in low and "uganda" in low:
        claims.append({"type": "independence_date", "snippet": text[:180]})
    if re.search(r"disitulikiti\s+z[a']\s*uganda|uganda\s+erina\s+disitulikiti", low):
        claims.append({"type": "district_count", "snippet": text[:180]})
    if "kiyira" in low or "kiira" in low:
        if "gusibuka" in low or "ensibuko" in low:
            claims.append({"type": "nile_source", "snippet": text[:180]})
    if "siriimu" in low or "hiv" in low or "okujjanjaba" in low or "ddagala" in low:
        claims.append({"type": "clinical_health", "snippet": text[:180]})
    for m in re.finditer(r"disitulikiti y['’]e\s+([a-z-]+)[^.\n]{0,70}?(?:mu kitundu kya|ekitundu kya)\s+([a-z ]{3,20})", low):
        claims.append({"type": "district_subregion", "district": m.group(1), "subregion": m.group(2).strip()})
    return claims


def audit_luganda_facts(
    text: str,
    source_id: str,
    source_url: str,
    content_type: str,
    domain: str,
    is_curated_verified_source: bool = False,
) -> dict[str, Any]:
    """Run deterministic Ugandan factual contradiction checks per `.agents/skills/factual-verification/SKILL.md`."""
    ct = content_type.lower()
    dom = domain.lower()
    # Literary prose/fiction/stories do not require factual verification
    if ct in ("book_passage", "continuation", "proverb", "proverb_and_culture", "conversational_greeting", "sentence") and dom not in (
        "health_and_medicine",
        "civic_life_and_law",
    ):
        return {
            "claims": [],
            "verification_status": "not_applicable_literary",
            "contradiction_reasons": [],
            "needs_human_factual_review": False,
        }

    claims = extract_atomic_claims(text)
    low = text.lower()
    contradictions: list[str] = []
    outdated_flags: list[str] = []

    # 1. Wrong national capital check
    if "ekibuga ekikulu ekya uganda" in low:
        if re.search(r"ekibuga ekikulu ekya uganda\s+(?:kye|kiyitibwa|kiri)\s+(?:nairobi|arua|kabale|moroto|gulu|mbarara|jinja)\b", low):
            contradictions.append("wrong_uganda_capital")

    # 2. Wrong independence date / verb check
    if "obwetwaze" in low and "uganda" in low:
        if re.search(r"uganda\s+(?:yafiirwa|lyafiirwa|yatunda)\s+obwetwaze", low):
            contradictions.append("wrong_independence_verb")
        if re.search(r"(?:yafuna|lyafuna)\s+obwetwaze[^.\n]{0,60}?\b(1912|1952|1960|1961|1963|1964|1973|1980|1985|1998)\b", low):
            if "1962" not in low:
                contradictions.append("wrong_independence_year")

    # 3. Outdated total Ugandan district count (UBOS 136 districts)
    m_dist_cnt = re.search(r"uganda\s+(?:erina|yonna\s+erina|mulimu)\s+disitulikiti\s+(?:ezisukka\s+mu\s+)?(\d{2,3})\b", low)
    if m_dist_cnt:
        cnt = int(m_dist_cnt.group(1))
        if cnt < 130 or cnt > 150:
            # Allow historical references like "mu 2010 Uganda yalina disitulikiti 112"
            if not re.search(r"\b(19\d\d|200\d|201[0-9])\b", low):
                outdated_flags.append(f"outdated_district_count_{cnt}")

    # 4. Wrong River Nile (Kiyira) source check
    if re.search(r"omugga\s+(?:kiyira|kiira)\s+gusibuka\s+mu\s+nnyanja\s+(?:bunyonyi|katwe|wamala|kyoga|albert|mwitanzige)", low):
        contradictions.append("wrong_nile_source")

    # 5. Unsafe clinical cure claims (e.g., claiming herbs/water cure HIV/AIDS or advising stopping ART/vaccines)
    if re.search(
        r"(?:amazzi|eddagala ly'ekinnansi|ebimera)\s+(?:biwonya|biwonyeza ddala|bimalawo)\s+(?:siriimu|hiv|aids|kkansa)",
        low,
    ) or re.search(r"(?:lekera awo|tolema kuleka|tomira)\s+eddagala\s+(?:lya siriimu|ly'eddwaaliro|erigema)", low):
        contradictions.append("unsafe_clinical_cure_claim")

    # 6. District-to-subregion contradiction check across all 136 Ugandan districts
    for c in claims:
        if c["type"] == "district_subregion":
            dist = c["district"].strip().lower()
            sub_raw = c["subregion"].strip().lower()
            allowed = DISTRICT_ALLOWED_SUBREGIONS.get(dist)
            if allowed:
                mentioned_sub = next((s for s in ALL_KNOWN_SUBREGIONS if sub_raw.startswith(s)), None)
                if mentioned_sub and mentioned_sub not in allowed:
                    # Skip explicit negative anti-swap statements ("teri mu kitundu kya West Nile" / "teri mu West Nile")
                    neg_pat = rf"disitulikiti y['’]e\s+{re.escape(dist)}[^.\n]{{0,55}}?(?:teri|siri|si)\s+mu\s+(?:kitundu\s+(?:ky'obuwangwa\s+ekya\s+|kya\s+)?)?{re.escape(mentioned_sub)}"
                    if not re.search(neg_pat, low):
                        contradictions.append(f"district_subregion_mismatch:{dist}->{mentioned_sub}")

    # Determine verification_status
    high_risk_domain = dom in ("health_and_medicine", "civic_life_and_law")
    if contradictions:
        v_status = "contradicted"
        needs_human = True
    elif outdated_flags:
        v_status = "outdated"
        needs_human = True
    elif is_curated_verified_source and source_url:
        v_status = "verified"
        needs_human = high_risk_domain and ("clinical" in source_id.lower() or "health" in dom)
    elif ct in FACTUAL_CONTENT_TYPES or dom in FACTUAL_DOMAINS:
        v_status = "needs_review"
        needs_human = high_risk_domain or len(claims) > 0
    else:
        v_status = "not_applicable_general_prose"
        needs_human = False

    return {
        "claims": claims,
        "verification_status": v_status,
        "contradiction_reasons": contradictions + outdated_flags,
        "needs_human_factual_review": needs_human,
    }


def run_auditor_self_tests() -> dict[str, Any]:
    """Mandatory unit tests from luganda-linguistic-review and factual-verification skills."""
    # 1. Linguistic review mandatory tests
    good_samples = [
        "Oli otya?",
        "Wasuze otya?",
        "Gyebale ko",
        "By'obulimi mu Disitulikiti y'e Mbale ne ŋŋombo y'abantu ba Bugisu.",
        "Omwana omulungi asoma ekitabo mu ssomero buli lunaku awatali kuddirira.",
    ]
    for s in good_samples:
        r = audit_luganda_linguistics(s)
        assert r["status"] == "pass", f"Good Luganda probe failed linguistic audit: {s} -> {r}"

    bad_samples = [
        ("mojibake", "Abantu ba Uganda balima emmwanyi nÂ·øÉ ῃ okutunda mu katale."),
        ("triple_cons", "Omwana asoma ekitabo nnnno era alyaaa ggggu mu ssomero."),
        ("boilerplate", "As an AI language model, I cannot fulfill this request. Click here to subscribe."),
        ("english_cs", "The quick brown fox jumps over the lazy dog because people want good work every year."),
        ("repetition", " ".join(["abantu balima emmwanyi buli lunaku"] * 8)),
    ]
    for label, s in bad_samples:
        r = audit_luganda_linguistics(s)
        assert r["status"] == "quarantine", f"Corrupt probe ({label}) escaped linguistic quarantine: {r}"

    # 2. Factual verification mandatory 100% synthetic-error contradiction suite
    synthetic_errors = [
        ("wrong_capital", "Ekibuga ekikulu ekya Uganda kiyitibwa Nairobi mu Afrika."),
        ("wrong_indep_year", "Uganda yafuna obwetwaze okuva ku Bungereza mu mwaka gwa 1973."),
        ("wrong_indep_verb", "Uganda yafiirwa obwetwaze bwayo nga 9 Okitobba 1962."),
        ("outdated_districts", "Eggwanga lya Uganda erina disitulikiti 112 ez'obufuzi."),
        ("wrong_nile_source", "Omugga Kiyira gusibuka mu Nnyanja Bunyonyi okumpi ne Kabale."),
        ("unsafe_hiv_cure", "Eddagala ly'ekinnansi biwonya siriimu mu wiiki bbiri zokka."),
        ("subregion_swap", "Disitulikiti y'e Mbale esangibwa mu kitundu kya West Nile mu Uganda."),
    ]
    for label, s in synthetic_errors:
        fr = audit_luganda_facts(s, source_id="synthetic_test", source_url="https://example.org", content_type="qa", domain="geography_and_tourism")
        assert fr["verification_status"] in ("contradicted", "outdated"), (
            f"Synthetic factual error ({label}) not caught: {fr}"
        )

    # Known-good verified factual statement passes cleanly
    good_fact = "Disitulikiti y'e Mbale esangibwa mu kitundu kya Bugisu mu Buvanjuba bwa Uganda."
    fr_good = audit_luganda_facts(
        good_fact,
        source_id="uganda_districts_detemplatized_v6",
        source_url="https://www.ubos.org",
        content_type="qa",
        domain="geography_and_tourism",
        is_curated_verified_source=True,
    )
    assert fr_good["verification_status"] == "verified", f"Verified Uganda fact rejected: {fr_good}"

    return {
        "linguistic_good_passed": len(good_samples),
        "linguistic_corrupt_quarantined": len(bad_samples),
        "factual_synthetic_errors_caught": len(synthetic_errors),
        "self_tests_passed": True,
    }


if __name__ == "__main__":
    print(json.dumps(run_auditor_self_tests(), indent=2))
