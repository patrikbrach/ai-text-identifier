"""Rule catalogue: the single source of truth for every lexical/markup signal.

Every pattern here is written in the regex subset shared by Python's ``re``
(compiled with ``re.ASCII``) and Google RE2, so the *same string* runs in
Python and in BigQuery ``REGEXP_EXTRACT_ALL``. Constraints enforced by tests:

* no look-arounds, no back-references, no possessive quantifiers
* only non-capturing groups ``(?:...)`` (BigQuery rejects >1 capture group)
* the pattern must not match the empty string
* flags are not inlined; use ``case_sensitive`` / ``multiline`` on the Rule

Sources (see BEST_OF.md for links):
  WIKI     Wikipedia:Signs of AI writing (WikiProject AI Cleanup)
  HUMANIZER blader/humanizer (patterns distilled from WIKI)
  SLOPTRIM seyedehsanhadi/sloptrim (71-pattern catalogue, measured FP rates)
  ANTISLOP machina-exm/anti-slop (WIKI + Pangram regex set)
  FEEDHIVE FeedHive/ai-slop-detector (120 patterns)
  PANGRAM  Pangram Labs guide to AI writing patterns
"""

from __future__ import annotations

from dataclasses import dataclass, field

APOS = "['’]"  # straight or curly apostrophe

# Tier -> (points the first time a rule fires, points per hit for density)
TIERS: dict[str, tuple[float, float]] = {
    "decisive": (20.0, 3.0),  # near-zero false positives in human text
    "strong": (10.0, 1.6),
    "medium": (5.0, 1.0),
    "soft": (2.0, 0.5),
    "info": (0.0, 0.0),  # reported, never scored (register/style, high FP)
}


@dataclass(frozen=True)
class Rule:
    id: str
    category: str
    tier: str
    pattern: str
    description: str
    sources: tuple[str, ...] = field(default=("WIKI",))
    case_sensitive: bool = False
    multiline: bool = False


def alt(*words: str) -> str:
    """Non-capturing alternation."""
    return "(?:" + "|".join(words) + ")"


def wb(*words: str) -> str:
    """Word-bounded alternation."""
    return r"\b" + alt(*words) + r"\b"


# ---------------------------------------------------------------------------
# AI vocabulary (density-scored, not per-rule). Era-variable: words rise and
# fall with model releases, so only a dense cluster moves the score.
# ---------------------------------------------------------------------------
AI_VOCABULARY: tuple[str, ...] = (
    # WIKI "AI vocabulary" (2023-2025 era) via HUMANIZER / SLOPTRIM
    "additionally", r"align(?:s|ed)? with", "bolster(?:s|ed|ing)?", "crucial(?:ly)?",
    "delv(?:e|es|ed|ing)", "enduring", "enhanc(?:e|es|ed|ing|ement)", "foster(?:s|ed|ing)?",
    "garner(?:s|ed|ing)?", "interplay", "intricac(?:y|ies)", "intricate(?:ly)?",
    "meticulous(?:ly)?", "pivotal", "showcas(?:e|es|ed|ing)", "tapestr(?:y|ies)",
    "testament", "underscor(?:e|es|ed|ing)", "vibrant(?:ly)?", "valuable",
    # PANGRAM / ANTISLOP overrepresented words
    "multifaceted", "seamless(?:ly)?", "groundbreaking", "transformative",
    "unleash(?:es|ed|ing)?", "elucidat(?:e|es|ed|ing)", "reverberat(?:e|es|ed|ing)",
    "intertwin(?:e|es|ed|ing)", r"embark(?:s|ed|ing)? on", "empower(?:s|ed|ing|ment)?",
    "elevat(?:e|es|ed|ing)", "indelibl[ey]", "poignant(?:ly)?", "tireless(?:ly)?",
    "commendable", "invaluable", "exemplif(?:y|ies|ied|ying)", "underpin(?:s|ned|ning)?",
    "reimagin(?:e|es|ed|ing)", "nuanced", "resonat(?:e|es|ed|ing)", "realm",
    "beacon", "holistic(?:ally)?", "synerg(?:y|ies|istic)", "paradigm",
    "myriad", "plethora", "unwavering", "ever-evolving", "bustling", "captivating",
    "noteworthy", "paramount", "harness(?:es|ed|ing)?", "leverag(?:e|es|ed|ing)",
    "navigat(?:e|es|ed|ing)", "robust(?:ly|ness)?", "furthermore", "moreover",
    "comprehensive", "unparalleled", "profound(?:ly)?", "kaleidoscop(?:e|ic)",
    "symphony", "labyrinth(?:ine)?", "enigmatic", "whimsical",
)

VOCAB_PATTERN = wb(*AI_VOCABULARY)

# ---------------------------------------------------------------------------
# Per-rule signals
# ---------------------------------------------------------------------------
RULES: tuple[Rule, ...] = (
    # ---------------- decisive: leftovers of the chat machinery ------------
    Rule(
        "chatbot_citation_markup", "machine_artifact", "decisive",
        alt(
            r"\bciteturn\d", r"\bturn\d+(?:search|view|news|fetch|image|file)\d+",
            r"\boaicite\b", r"\boai_citation\b", r"\bcontentreference\[",
            r"\[\d+†(?:source|l\d)", "【\\d+†", r"\bfilecite\b", r"\bnavlist\b",
        ),
        "Citation/tool tokens leaked from ChatGPT-style interfaces (turn0search0, oaicite, contentReference).",
        ("WIKI", "SLOPTRIM"),
    ),
    Rule(
        "ai_tracking_param", "machine_artifact", "decisive",
        r"\butm_source=" + alt(
            r"chatgpt\.com", "openai", r"perplexity(?:\.ai)?", r"claude\.ai",
            r"gemini\.google\.com", r"copilot\.microsoft\.com", "chat-gpt",
        ),
        "Links copied out of a chatbot carry its utm_source.",
        ("WIKI", "SLOPTRIM"),
    ),
    Rule(
        "ai_self_reference", "chatbot_residue", "decisive",
        alt(
            r"\bas an ai(?: language)? model\b", r"\bas a large language model\b",
            r"\bas an ai(?:,| assistant\b| developed by)", r"\bi(?:" + APOS + r"m| am) an ai\b",
            r"\bi(?:" + APOS + r"m| am) just an ai\b",
        ),
        "Model refers to itself as an AI.",
        ("WIKI",),
    ),
    Rule(
        "knowledge_cutoff", "chatbot_residue", "decisive",
        alt(
            r"\b(?:as of|up to|since) my (?:last |latest )?(?:knowledge|training)(?: cutoff| update| data)?\b",
            r"\bmy (?:knowledge|training data) (?:cutoff|only goes|extends|is current)\b",
            r"\bi (?:don" + APOS + r"t|do not|cannot|can" + APOS + r"t) (?:browse|access) the (?:internet|web)\b",
            r"\bas of my last (?:update|training)\b",
            r"\breal-time (?:information|data) (?:is not|isn" + APOS + r"t) available to me\b",
        ),
        "Knowledge-cutoff disclaimers.",
        ("WIKI", "HUMANIZER"),
    ),
    Rule(
        "chatbot_wrapper", "chatbot_residue", "decisive",
        alt(
            r"\bi hope this (?:helps|information helps|clarifies)\b",
            r"\b(?:certainly|of course|sure|absolutely)! here(?:" + APOS + r"s| is| are)\b",
            r"\bwould you like me to\b",
            r"\blet me know if you(?:" + APOS + r"d| would) like me to\b",
            r"\bhere(?:" + APOS + r"s| is) (?:a|an|the|your) (?:revised|rewritten|polished|refined|updated|improved) (?:version|draft)\b",
            r"\bi(?:" + APOS + r"m| am) (?:sorry|unable)[^.\n]{0,40}\b(?:can" + APOS + r"t|cannot|unable to) (?:assist|help|provide|fulfill|comply)\b",
            r"\bas requested, here\b",
        ),
        "Greeting/offer/closing of a chat reply left in the text.",
        ("WIKI", "HUMANIZER", "SLOPTRIM"),
    ),
    Rule(
        "sycophancy", "chatbot_residue", "decisive",
        alt(
            r"\b(?:great|excellent|fantastic|good|wonderful) question\b",
            r"\byou(?:" + APOS + r"re| are) (?:absolutely|completely|totally) right\b",
            r"\bwhat a (?:great|wonderful|fascinating|thoughtful) (?:question|idea)\b",
        ),
        "Servile praise of the prompt.",
        ("HUMANIZER", "SLOPTRIM"),
    ),
    Rule(
        "placeholder_text", "machine_artifact", "decisive",
        alt(
            r"\[(?:your|insert|recipient(?:" + APOS + r"s)?|client(?:" + APOS + r"s)?|company(?:" + APOS + r"s)?) [a-z][a-z ]{1,25}\]",
            r"\[(?:insert|add) [^\]\n]{1,40}\]",
            r"\[[a-z][a-z ]{1,25} here\]",
            r"\[(?:name|date|location|address|email|phone number|website|company name|product name|your name)\]",
        ),
        "Unfilled template slots ([Your Name], [Insert date]).",
        ("WIKI", "SLOPTRIM"),
    ),
    # ---------------- strong: rhetorical tells ------------------------------
    Rule(
        "knowledge_gap_hedge", "hedging", "strong",
        alt(
            r"\b(?:specific )?(?:details|information) (?:about|on|regarding) [^.\n]{1,60}(?:is|are) (?:limited|scarce|not (?:widely |readily |publicly |extensively )?(?:available|documented))\b",
            r"\bnot (?:widely|extensively|readily|publicly) (?:documented|available|disclosed|reported)\b",
            r"\bmaintains? a low (?:public )?profile\b",
            r"\bbased on (?:the )?available (?:information|sources|data)\b",
            r"\bin the (?:provided|available) (?:sources|information|text)\b",
            r"\bkeeps? (?:his|her|their) personal (?:life|details) private\b",
        ),
        "Admits missing sources, then fills the gap (WIKI: knowledge-cutoff / speculation).",
        ("WIKI", "HUMANIZER"),
    ),
    Rule(
        "significance_inflation", "puffery", "strong",
        alt(
            r"\b(?:stands|serves) as (?:a|an) (?:testament|reminder|symbol|beacon|example|cornerstone)\b",
            r"\b(?:is|was|remains|stands) a testament to\b",
            r"\bplay(?:s|ed|ing)? (?:a|an) (?:vital|crucial|pivotal|key|significant|instrumental|central|integral) role\b",
            r"\bmark(?:s|ed|ing)? (?:a|an) (?:pivotal|significant|major|turning|key|crucial|important) (?:moment|point|milestone|shift|step|chapter)\b",
            r"\bsetting the stage for\b", r"\bpaving the way for\b",
            r"\b(?:enduring|lasting) (?:legacy|impact|influence|testament)\b",
            r"\bindelible mark\b", r"\bevolving landscape\b",
            r"\breflect(?:s|ing)? (?:a )?broader\b",
            r"\bunderscor(?:es|ed|ing) (?:the|its|their) (?:importance|significance|need|role)\b",
            r"\bleft an indelible\b", r"\bdeeply rooted\b",
        ),
        "Undue emphasis on symbolism, legacy and importance (WIKI).",
        ("WIKI", "HUMANIZER", "SLOPTRIM"),
    ),
    Rule(
        "superficial_ing_tail", "puffery", "strong",
        r", " + alt(
            "highlighting", "underscoring", "emphasizing", "emphasising", "showcasing",
            "reflecting", "symbolizing", "symbolising", "signaling", "signifying",
            "reinforcing", "illustrating", "cementing", "solidifying", "contributing to",
            "fostering", "cultivating", "encompassing", "embodying",
        ) + r" (?:the|its|their|a|an|how|his|her|this|both)\b",
        "Participle tail bolted onto a fact to sound analytical (WIKI: superficial analyses).",
        ("WIKI", "HUMANIZER", "ANTISLOP"),
    ),
    Rule(
        "canonical_slop_phrase", "puffery", "strong",
        alt(
            r"\bin today" + APOS + r"?s (?:fast-paced|rapidly evolving|ever-changing|digital|modern|interconnected|competitive) (?:world|landscape|era|age|environment|economy)\b",
            r"\bunlock(?:s|ing)? the (?:full |true )?(?:potential|power)\b",
            r"\bharness(?:es|ing)? the (?:full )?power\b",
            r"\bnavigat(?:e|es|ing) the (?:complexities|intricacies|challenges|nuances)\b",
            r"\bstay(?:ing)? ahead of the curve\b",
            r"\btake (?:it|your [a-z]+) to the next level\b",
            r"\bwhether you(?:" + APOS + r"re| are) a (?:seasoned|beginner|novice|pro|first-time)\b",
            r"\bembark(?:s|ing)? on a journey\b", r"\brich tapestry\b",
            r"\ba (?:deep|closer) dive into\b",
            r"\blet" + APOS + r"?s (?:dive|delve) (?:in|into|deeper)\b",
            r"\bin the realm of\b", r"\ba treasure trove of\b",
            r"\bthe world of [a-z]+ is\b", r"\bgame[- ]changer\b",
        ),
        "Multi-word templates near-absent from edited human prose.",
        ("SLOPTRIM", "ANTISLOP", "FEEDHIVE", "PANGRAM"),
    ),
    Rule(
        "promotional_tone", "puffery", "strong",
        alt(
            r"\bnestled (?:in|within|among|between)\b", r"\bin the heart of\b",
            r"\bboasts (?:a|an|over|more than|some)\b",
            r"\b(?:breathtaking|must-visit|picturesque|awe-inspiring)\b",
            r"\brich (?:cultural |historical |architectural )?(?:heritage|history|tradition)\b",
            r"\bdiverse (?:array|range|tapestry) of\b",
            r"\bcommitment to (?:excellence|quality|innovation|sustainability)\b",
            r"\bnatural beauty\b", r"\bstunning (?:views|scenery|natural)\b",
        ),
        "Travel-brochure / advertising register (WIKI: promotional language).",
        ("WIKI", "HUMANIZER", "SLOPTRIM"),
    ),
    Rule(
        "challenges_and_outlook", "structure", "strong",
        alt(
            r"\bdespite (?:these|its|their|such|the) challenges\b",
            r"\bcontinues? to thrive\b",
            r"\bthe future (?:looks|remains|is) (?:bright|promising)\b",
            r"\bexciting times (?:lie )?ahead\b",
            r"\bchallenges and (?:future|opportunities|prospects|legacy)\b",
            r"\bfuture (?:outlook|prospects|directions)\b",
        ),
        "Formulaic 'Challenges' / 'Future outlook' close (WIKI).",
        ("WIKI", "HUMANIZER"),
    ),
    Rule(
        "staged_signposting", "structure", "medium",
        alt(
            r"\blet" + APOS + r"?s (?:explore|break (?:this|it) down|take a (?:closer )?look|unpack)\b",
            r"\bhere" + APOS + r"?s what you need to know\b", r"\bwithout further ado\b",
            r"\bhere" + APOS + r"?s the (?:thing|kicker|catch)\b", r"\blet that sink in\b",
            r"\bread that again\b", r"\bthe (?:real|key) question is\b",
            r"\bat (?:its|their) core\b", r"\bat the heart of (?:this|the matter|it)\b",
        ),
        "Announces the point instead of making it.",
        ("HUMANIZER", "SLOPTRIM", "ANTISLOP"),
    ),
    # ---------------- medium ---------------------------------------------
    Rule(
        "negative_parallelism", "rhetoric", "medium",
        alt(
            r"\bnot (?:just|only|merely|simply) [^.!?\n]{2,60}?,? but (?:also |rather )?",
            r"\bit" + APOS + r"?s not (?:just |only |merely )?(?:about )?[^.!?\n]{2,60}?[,;:—–] ?it" + APOS + r"?s\b",
            r"\bless about [^.!?\n]{2,40}?,? (?:and )?more about\b",
            r"\bno [a-z]+, just [a-z]+\b",
        ),
        "'Not only X but Y' / 'It's not X, it's Y' (WIKI). Common in human rhetoric too.",
        ("WIKI", "HUMANIZER", "ANTISLOP"),
    ),
    Rule(
        "copula_avoidance", "rhetoric", "strong",
        alt(
            r"\b(?:serves|stands|functions|acts) as (?:a|an|the)\b",
            r"\brepresents a (?:major|key|significant|pivotal|crucial|fundamental)\b",
        ),
        "'serves as' / 'stands as' instead of 'is' (WIKI: avoidance of basic copulatives).",
        ("WIKI", "ANTISLOP"),
    ),
    Rule(
        "important_to_note", "hedging", "medium",
        alt(
            r"\bit(?:" + APOS + r"s| is) (?:important|worth|crucial|essential|vital) to (?:note|remember|consider|mention|highlight|recognize)\b",
            r"\bit(?:" + APOS + r"s| is) worth noting\b",
        ),
        "Didactic 'it's important to note' (WIKI).",
        ("WIKI", "ANTISLOP"),
    ),
    Rule(
        "summary_opener", "structure", "soft",
        r"(?:^|[.!?] )(?:in conclusion|in summary|to summarize|to sum up|overall|ultimately|in essence),",
        "Section-closing summary connectors (WIKI: section summaries).",
        ("WIKI", "ANTISLOP"),
        multiline=True,
    ),
    Rule(
        "vague_attribution", "hedging", "medium",
        alt(
            r"\b(?:experts|observers|critics|scholars|analysts) (?:argue|believe|note|say|suggest|have (?:noted|cited|pointed))\b",
            r"\bindustry (?:reports|observers|insiders) (?:suggest|note|say|indicate)\b",
            r"\bit is widely (?:believed|regarded|recognized|acknowledged|considered)\b",
            r"\bsome (?:critics|experts|observers) (?:argue|say|believe|suggest)\b",
            r"\bstudies (?:suggest|show|have shown)\b",
        ),
        "Weasel attributions (WIKI: vague attributions of opinion).",
        ("WIKI", "SLOPTRIM", "ANTISLOP"),
    ),
    Rule(
        "inline_header_list", "markup", "medium",
        r"^[ \t]*(?:[-*•]|\d+\.) \*\*[^*\n]{1,60}:?\*\*:?",
        "Bullet list where every item starts with a bold label (WIKI: formatting).",
        ("WIKI", "HUMANIZER", "SLOPTRIM"),
        multiline=True,
    ),
    Rule(
        "markdown_heading", "markup", "medium",
        r"^#{1,6} [^\n]+",
        "Markdown headings in what should be plain text / wikitext (WIKI).",
        ("WIKI",),
        multiline=True,
    ),
    Rule(
        "title_case_heading", "markup", "medium",
        r"^#{1,6} (?:[A-Z][a-z]+ ){2,}(?:[A-Z][a-z]+|And|Of|The)\b",
        "Headings with Every Main Word Capitalized (WIKI).",
        ("WIKI", "HUMANIZER"),
        case_sensitive=True, multiline=True,
    ),
    Rule(
        "didactic_disclaimer", "hedging", "medium",
        alt(
            r"\b(?:always )?consult (?:with )?(?:a|your) (?:qualified |licensed )?(?:professional|doctor|physician|healthcare provider|financial advisor|attorney|lawyer)\b",
            r"\bthis (?:information )?(?:is|should) not (?:be )?(?:intended as|considered|construed as) (?:medical|legal|financial|professional) advice\b",
        ),
        "Safety/advice disclaimers typical of assistant output.",
        ("WIKI",),
    ),
    Rule(
        "invisible_characters", "machine_artifact", "medium",
        "[​‌‍⁠﻿­ ]",
        "Zero-width / narrow no-break spaces. Paste artifacts; not proof of source.",
        ("SLOPTRIM",),
        case_sensitive=True,
    ),
    # ---------------- soft -------------------------------------------------
    Rule(
        "bold_emphasis", "markup", "soft",
        r"\*\*[^*\n]{2,60}\*\*",
        "Markdown bold used as decoration (WIKI: excessive boldface).",
        ("WIKI", "HUMANIZER"),
    ),
    Rule(
        "emoji_decoration", "markup", "soft",
        "[\U0001f300-\U0001faff☀-➿⭐✅❌]",
        "Emoji bullets/headings (WIKI).",
        ("WIKI", "HUMANIZER"),
        case_sensitive=True,
    ),
    Rule(
        "stiff_connector", "rhetoric", "soft",
        r"(?:^|[.!?] )(?:additionally|furthermore|moreover|consequently|notably|importantly|that said|that being said),",
        "Essay connectors opening a sentence.",
        ("ANTISLOP", "PANGRAM"),
        multiline=True,
    ),
    Rule(
        "rule_of_three", "rhetoric", "info",
        r"\b[a-z]{4,15}, [a-z]{4,15},? and [a-z]{4,15}\b",
        "Adjective/noun triads (WIKI: rule of three). Fired on more human than AI docs in our eval: report only.",
        ("WIKI", "HUMANIZER", "ANTISLOP"),
    ),
    # ---------------- info (reported, not scored) ---------------------------
    Rule(
        "curly_quotes", "typography", "info",
        "[“”]",
        "Curly double quotes. SLOPTRIM measured them in 68.7% of human documents: report only.",
        ("WIKI", "SLOPTRIM"),
        case_sensitive=True,
    ),
    Rule(
        "em_dash", "typography", "info",
        alt("—", r" -- "),
        "Em dashes. Report only: newsroom humans use more of them than current models (WIKI: weak alone).",
        ("WIKI", "HUMANIZER"),
        case_sensitive=True,
    ),
    Rule(
        "hedge_stacking", "hedging", "info",
        alt(r"\bcould potentially\b", r"\bmight arguably\b", r"\bmay potentially\b", r"\bpossibly could\b"),
        "Stacked qualifiers. Ordinary in formal prose: report only.",
        ("HUMANIZER", "SLOPTRIM"),
    ),
)

RULES_BY_ID: dict[str, Rule] = {r.id: r for r in RULES}
assert len(RULES_BY_ID) == len(RULES), "duplicate rule id"
