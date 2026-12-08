"""
NLP module for DocExplorer
--------------------------
Basic NLP features applied to extracted document text:

1. Word Frequency Analysis   – most common meaningful words
2. Keyword Extraction        – top TF-IDF-style important terms
3. Sentence Tokenisation     – split text into individual sentences
4. Text Summarisation        – extractive summary (top-scored sentences)
5. Readability Score         – Flesch Reading Ease
6. Part-of-Speech Tagging    – count nouns, verbs, adjectives, etc.
7. Named Entity Recognition  – detect PERSON / ORG / PLACE-like phrases
8. Language Detection        – guess document language from character patterns
9. Sentiment Analysis        – simple positive / negative / neutral score
10. Unique Vocabulary Size   – lexical richness metric

All features use only Python's standard library — no external NLP packages
required, so it works right away without any extra pip install.
"""

import re
import math
import string
from collections import Counter

# ---------------------------------------------------------------------------
# Stop-words (English) — words we ignore in frequency / keyword analysis
# ---------------------------------------------------------------------------
STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "not",
    "no", "nor", "so", "yet", "both", "either", "neither", "each", "few",
    "more", "most", "other", "some", "such", "than", "too", "very", "just",
    "as", "this", "that", "these", "those", "it", "its", "i", "my", "we",
    "our", "you", "your", "he", "she", "his", "her", "they", "their",
    "what", "which", "who", "whom", "how", "when", "where", "why", "all",
    "also", "into", "over", "after", "before", "between", "about", "up",
    "out", "then", "there", "here", "s", "t", "re", "ve", "ll", "d",
}

# ---------------------------------------------------------------------------
# Positive / Negative word lists for sentiment analysis
# ---------------------------------------------------------------------------
POSITIVE_WORDS = {
    "good", "great", "excellent", "wonderful", "amazing", "fantastic",
    "positive", "success", "successful", "best", "better", "improve",
    "improved", "improvement", "effective", "efficient", "benefit",
    "beneficial", "perfect", "outstanding", "remarkable", "innovative",
    "clear", "easy", "helpful", "useful", "strong", "powerful", "fast",
    "accurate", "reliable", "safe", "secure", "happy", "love", "like",
    "win", "winning", "gain", "profit", "growth", "increase",
}

NEGATIVE_WORDS = {
    "bad", "poor", "terrible", "awful", "horrible", "negative", "fail",
    "failure", "worst", "worse", "problem", "issue", "error", "bug",
    "difficult", "hard", "slow", "inaccurate", "unreliable", "unsafe",
    "insecure", "sad", "hate", "dislike", "lose", "loss", "decline",
    "decrease", "risk", "danger", "critical", "severe", "broken",
    "wrong", "mistake", "fault", "defect", "lack", "missing",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_tokens(text: str) -> list[str]:
    """Lowercase, remove punctuation, split into words, drop stop-words."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return [w for w in text.split() if w and w not in STOP_WORDS and len(w) > 2]


def _sentences(text: str) -> list[str]:
    """Split text into sentences using punctuation boundaries."""
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in raw if len(s.strip()) > 20]


# ---------------------------------------------------------------------------
# 1. Word Frequency
# ---------------------------------------------------------------------------

def word_frequency(text: str, top_n: int = 15) -> list[dict]:
    """
    Count how often each meaningful word appears.
    Returns the top_n words with their counts and a percentage bar width.
    """
    tokens = _clean_tokens(text)
    if not tokens:
        return []
    counts = Counter(tokens)
    total  = sum(counts.values())
    max_c  = counts.most_common(1)[0][1]
    return [
        {
            "word":    word,
            "count":   count,
            "percent": round(count / total * 100, 2),
            "bar":     round(count / max_c * 100),   # for a visual progress bar
        }
        for word, count in counts.most_common(top_n)
    ]


# ---------------------------------------------------------------------------
# 2. Keyword Extraction  (TF-IDF approximation on a single document)
# ---------------------------------------------------------------------------

def extract_keywords(text: str, top_n: int = 10) -> list[dict]:
    """
    Score words using Term Frequency × log(1 + 1/document_frequency_proxy).
    Since we have one document, document frequency is approximated by
    treating each sentence as a mini-document.
    """
    sents  = _sentences(text)
    tokens = _clean_tokens(text)
    if not tokens or not sents:
        return []

    tf  = Counter(tokens)
    n   = len(sents)
    df  = Counter()
    for s in sents:
        present = set(_clean_tokens(s))
        for w in present:
            df[w] += 1

    scores = {}
    for word, freq in tf.items():
        idf = math.log(1 + n / (1 + df.get(word, 1)))
        scores[word] = round(freq * idf, 4)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [{"keyword": w, "score": s} for w, s in ranked[:top_n]]


# ---------------------------------------------------------------------------
# 3. Sentence Tokenisation
# ---------------------------------------------------------------------------

def tokenise_sentences(text: str) -> dict:
    """Return individual sentences and basic stats."""
    sents = _sentences(text)
    lengths = [len(s.split()) for s in sents]
    return {
        "sentences":    sents,
        "total":        len(sents),
        "avg_length":   round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "longest":      max(lengths, default=0),
        "shortest":     min(lengths, default=0),
    }


# ---------------------------------------------------------------------------
# 4. Extractive Text Summarisation
# ---------------------------------------------------------------------------

def summarise(text: str, num_sentences: int = 5) -> dict:
    """
    Score every sentence by how many top-keywords it contains,
    then pick the highest-scoring ones (preserving original order).
    """
    sents    = _sentences(text)
    keywords = {kw["keyword"] for kw in extract_keywords(text, top_n=20)}

    if not sents:
        return {"summary": text[:500], "sentences_used": 0, "total_sentences": 0}

    scores = []
    for i, s in enumerate(sents):
        words = set(_clean_tokens(s))
        score = len(words & keywords)
        scores.append((score, i, s))

    scores.sort(key=lambda x: x[0], reverse=True)
    top = sorted(scores[:num_sentences], key=lambda x: x[1])   # restore order

    return {
        "summary":          " ".join(s for _, _, s in top),
        "sentences_used":   len(top),
        "total_sentences":  len(sents),
    }


# ---------------------------------------------------------------------------
# 5. Readability Score  (Flesch Reading Ease)
# ---------------------------------------------------------------------------

def readability_score(text: str) -> dict:
    """
    Flesch Reading Ease:
      206.835 − 1.015 × (words/sentences) − 84.6 × (syllables/words)

    Score interpretation:
      90–100  Very Easy   (5th grade)
      70–90   Easy
      60–70   Standard
      50–60   Fairly Difficult
      30–50   Difficult
      0–30    Very Confusing
    """
    sents  = _sentences(text)
    words  = re.findall(r"\b[a-zA-Z]+\b", text)
    if not sents or not words:
        return {"score": 0, "level": "N/A", "avg_sentence_length": 0, "avg_syllables": 0}

    def syllable_count(word):
        word = word.lower()
        vowels = "aeiouy"
        count = 0
        prev_vowel = False
        for ch in word:
            is_vowel = ch in vowels
            if is_vowel and not prev_vowel:
                count += 1
            prev_vowel = is_vowel
        if word.endswith("e") and count > 1:
            count -= 1
        return max(1, count)

    total_syl = sum(syllable_count(w) for w in words)
    asl = len(words) / len(sents)              # avg sentence length
    asw = total_syl / len(words)               # avg syllables per word

    score = round(206.835 - 1.015 * asl - 84.6 * asw, 1)
    score = max(0, min(100, score))

    if score >= 90:   level = "Very Easy"
    elif score >= 70: level = "Easy"
    elif score >= 60: level = "Standard"
    elif score >= 50: level = "Fairly Difficult"
    elif score >= 30: level = "Difficult"
    else:             level = "Very Confusing"

    return {
        "score":               score,
        "level":               level,
        "avg_sentence_length": round(asl, 1),
        "avg_syllables":       round(asw, 2),
    }


# ---------------------------------------------------------------------------
# 6. Part-of-Speech Tagging  (rule-based approximation)
# ---------------------------------------------------------------------------

def pos_tag(text: str) -> dict:
    """
    Approximate POS tagging using suffix patterns:
      -ing  → Verb (gerund / present participle)
      -ed   → Verb (past tense)
      -ly   → Adverb
      -ion  → Noun
      -ment → Noun
      -ness → Noun
      -ity  → Noun
      -ous  → Adjective
      -ful  → Adjective
      -less → Adjective
      -al   → Adjective
      else  → Other
    """
    words  = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    counts = Counter({"Verb": 0, "Noun": 0, "Adverb": 0, "Adjective": 0, "Other": 0})
    tagged = []

    for w in words:
        if w.endswith(("ing",)):
            pos = "Verb"
        elif w.endswith(("ed",)) and len(w) > 4:
            pos = "Verb"
        elif w.endswith(("ly",)):
            pos = "Adverb"
        elif w.endswith(("ion", "ment", "ness", "ity", "ism")):
            pos = "Noun"
        elif w.endswith(("ous", "ful", "less", "al", "ive", "ic")):
            pos = "Adjective"
        else:
            pos = "Other"
        counts[pos] += 1
        tagged.append({"word": w, "pos": pos})

    total = len(words) or 1
    distribution = {pos: {"count": c, "percent": round(c / total * 100, 1)}
                    for pos, c in counts.items()}
    # Return sample + distribution (don't flood with every word)
    return {"distribution": distribution, "sample": tagged[:30]}


# ---------------------------------------------------------------------------
# 7. Named Entity Recognition  (pattern-based)
# ---------------------------------------------------------------------------

def named_entities(text: str) -> dict:
    """
    Detect likely named entities using capitalisation and context patterns.
    Categories: PERSON, ORGANISATION, PLACE, DATE, NUMBER
    (Approximate — works without spaCy or NLTK.)
    """
    entities = {"PERSON": [], "ORGANISATION": [], "PLACE": [], "DATE": [], "NUMBER": []}

    # Dates
    date_pat = re.findall(
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
        r"Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b"
        r"|\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b"
        r"|\b\d{4}\b",
        text,
    )
    entities["DATE"] = list(dict.fromkeys(date_pat))[:10]

    # Numbers (quantities)
    num_pat = re.findall(r"\b\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|thousand|%|percent))?\b", text)
    entities["NUMBER"] = list(dict.fromkeys(num_pat))[:10]

    # Capitalised multi-word phrases → possible PERSON / ORG / PLACE
    cap_phrases = re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", text)
    place_hints  = {"city", "river", "lake", "mountain", "street", "avenue", "road",
                    "country", "state", "district", "region", "ocean", "sea", "park"}
    org_hints    = {"inc", "ltd", "llc", "corp", "university", "institute", "college",
                    "department", "ministry", "company", "group", "association", "committee"}

    for phrase in dict.fromkeys(cap_phrases):
        lower = phrase.lower()
        if any(h in lower for h in place_hints):
            entities["PLACE"].append(phrase)
        elif any(h in lower for h in org_hints):
            entities["ORGANISATION"].append(phrase)
        else:
            entities["PERSON"].append(phrase)

    # Cap each list
    for key in ("PERSON", "ORGANISATION", "PLACE"):
        entities[key] = entities[key][:10]

    total = sum(len(v) for v in entities.values())
    return {"entities": entities, "total_found": total}


# ---------------------------------------------------------------------------
# 8. Language Detection
# ---------------------------------------------------------------------------

def detect_language(text: str) -> dict:
    """
    Guess the language using common function-word fingerprints.
    Supports: English, French, Spanish, German, Portuguese, Dutch.
    Falls back to 'Unknown'.
    """
    sample = text[:2000].lower()
    markers = {
        "English":    ["the", "is", "are", "this", "that", "with", "from", "have"],
        "French":     ["le", "la", "les", "est", "avec", "dans", "pour", "qui"],
        "Spanish":    ["el", "la", "los", "las", "es", "con", "para", "que"],
        "German":     ["die", "der", "das", "ist", "mit", "für", "und", "oder"],
        "Portuguese": ["os", "as", "para", "com", "uma", "não", "que", "são"],
        "Dutch":      ["de", "het", "een", "van", "in", "is", "dat", "zijn"],
    }
    scores = {}
    words  = sample.split()
    for lang, words_list in markers.items():
        scores[lang] = sum(words.count(w) for w in words_list)

    best_lang  = max(scores, key=scores.get)
    best_score = scores[best_lang]
    detected   = best_lang if best_score > 3 else "Unknown"
    confidence = "High" if best_score > 10 else "Medium" if best_score > 3 else "Low"
    return {"language": detected, "confidence": confidence, "scores": scores}


# ---------------------------------------------------------------------------
# 9. Sentiment Analysis
# ---------------------------------------------------------------------------

def sentiment_analysis(text: str) -> dict:
    """
    Score the overall tone of the text as Positive / Negative / Neutral.
    Uses a simple lexicon lookup (no ML model needed).
    """
    tokens = re.findall(r"\b[a-z]+\b", text.lower())
    pos    = sum(1 for t in tokens if t in POSITIVE_WORDS)
    neg    = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    total  = pos + neg or 1

    score  = round((pos - neg) / total * 100, 1)   # -100 … +100

    if score > 10:   label = "Positive"
    elif score < -10: label = "Negative"
    else:             label = "Neutral"

    return {
        "label":          label,
        "score":          score,          # +100 = very positive, -100 = very negative
        "positive_hits":  pos,
        "negative_hits":  neg,
        "confidence":     "High" if abs(score) > 30 else "Medium" if abs(score) > 10 else "Low",
    }


# ---------------------------------------------------------------------------
# 10. Vocabulary Richness
# ---------------------------------------------------------------------------

def vocabulary_richness(text: str) -> dict:
    """
    Lexical diversity = unique words / total words  (Type-Token Ratio, TTR).
    Also reports total tokens and unique types.
    """
    tokens  = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    types   = set(tokens)
    total   = len(tokens)
    unique  = len(types)
    ttr     = round(unique / total * 100, 2) if total else 0.0

    if ttr > 70:   richness = "Very Rich"
    elif ttr > 50: richness = "Rich"
    elif ttr > 30: richness = "Moderate"
    else:          richness = "Repetitive"

    return {
        "total_words":   total,
        "unique_words":  unique,
        "ttr_percent":   ttr,
        "richness":      richness,
    }


# ---------------------------------------------------------------------------
# Main entry point — run all analyses on a DocumentText instance
# ---------------------------------------------------------------------------

def analyse(document_text_instance) -> dict:
    """
    Run all 10 NLP analyses on a DocumentText object.
    Pass an instance of app.models.DocumentText.
    Returns a dict with all results.
    """
    text = document_text_instance.full_text or ""
    if not text.strip():
        return {"error": "No text available for NLP analysis."}

    return {
        "word_frequency":    word_frequency(text),
        "keywords":          extract_keywords(text),
        "sentences":         tokenise_sentences(text),
        "summary":           summarise(text),
        "readability":       readability_score(text),
        "pos_tags":          pos_tag(text),
        "entities":          named_entities(text),
        "language":          detect_language(text),
        "sentiment":         sentiment_analysis(text),
        "vocabulary":        vocabulary_richness(text),
    }
