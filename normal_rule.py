"""
Normal/abnormal rule, version 2 (sentence level).

Version 1 called an impression normal if it STARTED with a "nothing acute" phrase and had at most
8 words. Manual review of the 54 LoRA "misses" showed two failure modes:
  - normal impressions with several negations (> 8 words) or unlisted phrasings
    ("Negative for acute...", "Clear lungs", "Stable appearance of the chest", "No evidence of active disease")
  - short predictions that start "No acute..." and then add a finding ("... 2. Hyperexpanded lungs, COPD")

Version 2 splits the impression into sentences and calls it normal only if EVERY sentence is a
negation or an explicitly normal statement.
"""
import re

# a sentence that opens with a negation states the absence of disease
NEGATION_START = re.compile(
    r"^(no|negative for|without|there is no|there are no|there is not|not)\b"
)
# whole-sentence normal statements (after normalisation)
NORMAL_SENTENCE = re.compile(
    r"^("
    r"(the )?lungs? (are |is )?(grossly |otherwise )?clear( bilaterally)?"
    r"|clear lungs?( bilaterally)?"
    r"|continued clear lungs"
    r"|normal chest( x| xray| x ray| radiograph| radiographs| exam| examination)?"
    r"|negative chest( x| xray| x ray| radiograph)?"
    r"|unremarkable( chest)?( radiographs? of the chest| exam| examination| study)?"
    r"|stable appearance of the chest( without acute abnormality)?"
    r"|(mildly )?limited study with lungs grossly clear"
    r"|normal"
    r")$"
)
# sentences that carry no clinical content (section labels, caveats)
NEUTRAL_SENTENCE = re.compile(r"^(chest|chest radiograph|please note\b.*|comparison\b.*)$")


def _sentences(text):
    t = str(text).lower()
    t = re.sub(r"\bxxxx\b", " ", t)                  # de-identification token
    t = re.sub(r"\b\d+\s*[.)]\s", ". ", t)           # list numbering "1. " -> sentence break
    parts = re.split(r"[.;]", t)
    out = []
    for p in parts:
        p = re.sub(r"[^a-z ]", " ", p)
        p = re.sub(r"\s+", " ", p).strip()
        p = re.sub(r"^(otherwise|also|and)\s+", "", p)
        if p:
            out.append(p)
    return out


def sentence_is_normal(s):
    return bool(NEGATION_START.match(s) or NORMAL_SENTENCE.match(s) or NEUTRAL_SENTENCE.match(s))


def is_normal(impression):
    sents = _sentences(impression)
    clinical = [s for s in sents if not NEUTRAL_SENTENCE.match(s)]
    return bool(clinical) and all(sentence_is_normal(s) for s in sents)


# ---------------------------------------------------------------- version 1, kept for the before/after comparison
_V1 = re.compile(
    r"^(no acute|normal chest|negative chest|no active|no evidence of acute|"
    r"no radiographic evidence of acute|no acute cardiopulmonary|unremarkable|no significant)"
)


def is_normal_v1(impression):
    t = re.sub(r"[^a-z ]", " ", str(impression).lower())
    t = re.sub(r"\s+", " ", t).strip()
    return bool(_V1.match(t)) and len(t.split()) <= 8
