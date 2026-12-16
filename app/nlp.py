"""
NLP engine for DocExplorer
==========================
Every feature here is a classic NLP / information-retrieval technique that runs
offline (no API key). Each function says which technique it uses.

Pipeline:  pages -> sentences -> tokens -> (stopwords, stems) -> features

  Keywords        TF-IDF (1-2 word n-grams)
  Summary         TextRank  (TF-IDF cosine graph + PageRank), extractive
  Topics          LDA topic modelling (bag-of-words)
  Top words       Stopword removal + Porter stemming
  Sentiment       VADER lexicon + rules
  Entities        spaCy NER if installed, else a rule-based fallback
  Search          TF-IDF passage ranking with cosine similarity (stemmed)
  Quiz            Cloze generation: TF-IDF keyword + best sentence + distractors
  Similar docs    TF-IDF document vectors + cosine similarity
  Readability     Flesch Reading Ease, Flesch-Kincaid grade
"""
import math
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache

import networkx as nx
import numpy as np
from django.utils.html import escape
from nltk.stem import PorterStemmer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import (
    CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer,
)
from sklearn.metrics.pairwise import cosine_similarity
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_stemmer = PorterStemmer()
_vader = SentimentIntensityAnalyzer()
STOP = set(ENGLISH_STOP_WORDS)
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-']+")
WORD_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b"
MAX_SENTENCES = 1500          # keep the heavy maths fast on very long files
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“(\[])')


# ───────────────────────── text preparation ─────────────────────────

@lru_cache(maxsize=50000)
def _stem(word):
    return _stemmer.stem(word)


def _content_tokens(text):
    out = []
    for t in TOKEN_RE.findall(text):
        t = t.lower().strip("-'")
        if len(t) > 2 and t not in STOP:
            out.append(t)
    return out


def stem_analyzer(text):
    """Tokenise -> drop stopwords -> Porter-stem. Used for search."""
    return [_stem(t) for t in _content_tokens(text)]


def sentences_from_pages(pages):
    """Split pages into sentences, remembering the page of each one."""
    out = []
    for p in pages:
        text = re.sub(r"\s+", " ", p.get("text", "") or "").strip()
        for s in _SENT_SPLIT.split(text):
            s = s.strip()
            if len(s.split()) >= 5:
                out.append({"text": s, "page": p.get("page", 1)})
    return out


def _cap(sents):
    if len(sents) <= MAX_SENTENCES:
        return sents
    return sents[:: math.ceil(len(sents) / MAX_SENTENCES)]


# ───────────────────────── statistics & readability ─────────────────────────

def _syllables(word):
    word = word.lower()
    count, prev = 0, False
    for ch in word:
        vowel = ch in "aeiouy"
        if vowel and not prev:
            count += 1
        prev = vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def basic_stats(sents, full_text):
    words = TOKEN_RE.findall(full_text)
    n_words, n_sents = max(len(words), 1), max(len(sents), 1)
    syl = sum(_syllables(w) for w in words)
    asl, asw = n_words / n_sents, syl / n_words
    flesch = max(0, min(100, round(206.835 - 1.015 * asl - 84.6 * asw, 1)))
    grade = max(0, round(0.39 * asl + 11.8 * asw - 15.59, 1))
    for limit, name in [(90, "Very easy"), (70, "Easy"), (60, "Standard"),
                        (50, "Fairly difficult"), (30, "Difficult"), (0, "Very difficult")]:
        if flesch >= limit:
            level = name
            break
    unique = len({w.lower() for w in words})
    return {
        "words": len(full_text.split()),
        "sentences": len(sents),
        "avg_sentence_len": round(asl, 1),
        "unique_words": unique,
        "diversity": round(unique / n_words * 100, 1),
        "reading_minutes": max(1, math.ceil(len(full_text.split()) / 200)),
        "flesch": flesch,
        "level": level,
        "grade": grade,
    }


# ───────────────────────── word frequency (stemmed) ─────────────────────────

def top_words(text, n=15):
    counts, forms = Counter(), defaultdict(Counter)
    for t in _content_tokens(text):
        s = _stem(t)
        counts[s] += 1
        forms[s][t] += 1
    if not counts:
        return []
    biggest = counts.most_common(1)[0][1]
    return [{
        "word": forms[s].most_common(1)[0][0],
        "count": c,
        "variants": len(forms[s]),
        "bar": round(c / biggest * 100),
    } for s, c in counts.most_common(n)]


# ───────────────────────── TF-IDF keywords ─────────────────────────

def keywords(sents, n=12):
    texts = [s["text"] for s in sents]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                          token_pattern=WORD_PATTERN, sublinear_tf=True)
    try:
        X = vec.fit_transform(texts)
    except ValueError:
        return []
    scores = np.asarray(X.sum(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    chosen = []
    for i in scores.argsort()[::-1]:
        term = terms[i]
        if any(term in c["keyword"].split() for c in chosen if " " in c["keyword"]):
            continue   # unigram already covered by a chosen bigram
        chosen.append({"keyword": term, "score": round(float(scores[i]), 2)})
        if len(chosen) == n:
            break
    return chosen


# ───────────────────────── TextRank summary ─────────────────────────

def summarise(sents, n=5):
    work = _cap(sents)
    if len(work) <= n:
        return {"sentences": work, "total": len(sents)}
    try:
        X = TfidfVectorizer(stop_words="english").fit_transform([s["text"] for s in work])
        sim = cosine_similarity(X)
        np.fill_diagonal(sim, 0)
        graph = nx.from_numpy_array(sim)
        rank = nx.pagerank(graph, weight="weight", max_iter=200)
    except (ValueError, nx.PowerIterationFailedConvergence):
        return {"sentences": work[:n], "total": len(sents)}
    best = sorted(sorted(rank, key=rank.get, reverse=True)[:n])   # keep document order
    return {"sentences": [work[i] for i in best], "total": len(sents)}


# ───────────────────────── LDA topics ─────────────────────────

def topics(sents, k=4, words=6):
    sents = _cap(sents)
    chunks = [" ".join(s["text"] for s in sents[i:i + 4]) for i in range(0, len(sents), 4)]
    if len(chunks) < 6:
        return []
    k = min(k, max(2, len(chunks) // 4))
    try:
        vec = CountVectorizer(stop_words="english", token_pattern=WORD_PATTERN,
                              min_df=2 if len(chunks) >= 10 else 1, max_df=0.9)
        X = vec.fit_transform(chunks)
        if X.shape[1] < k * 3:
            return []
        lda = LatentDirichletAllocation(n_components=k, random_state=42, max_iter=30)
        share = lda.fit_transform(X).mean(axis=0)
    except ValueError:
        return []
    terms = vec.get_feature_names_out()
    out = []
    for i, comp in enumerate(lda.components_):
        out.append({"id": i + 1,
                    "words": [terms[j] for j in comp.argsort()[::-1][:words]],
                    "share": round(float(share[i]) * 100)})
    return sorted(out, key=lambda t: -t["share"])


# ───────────────────────── VADER sentiment ─────────────────────────

def sentiment(sents):
    scored = [(_vader.polarity_scores(s["text"])["compound"], s) for s in sents]
    comp = [c for c, _ in scored]
    avg = sum(comp) / len(comp)
    pos = sum(c >= 0.05 for c in comp)
    neg = sum(c <= -0.05 for c in comp)
    neu = len(comp) - pos - neg
    pct = lambda x: round(x / len(comp) * 100)
    best, worst = max(scored, key=lambda x: x[0]), min(scored, key=lambda x: x[0])
    return {
        "label": "Positive" if avg >= 0.05 else "Negative" if avg <= -0.05 else "Neutral",
        "score": round(avg, 3),
        "pos": pct(pos), "neu": 100 - pct(pos) - pct(neg), "neg": pct(neg),
        "most_positive": best[1] if best[0] >= 0.05 else None,
        "most_negative": worst[1] if worst[0] <= -0.05 else None,
    }


# ───────────────────────── named entities ─────────────────────────

_spacy_nlp, _spacy_tried = None, False
_SPACY_LABELS = {"PERSON": "People", "ORG": "Organisations", "GPE": "Places",
                 "LOC": "Places", "DATE": "Dates", "EVENT": "Events",
                 "PRODUCT": "Products", "LAW": "Laws"}


def _get_spacy():
    global _spacy_nlp, _spacy_tried
    if not _spacy_tried:
        _spacy_tried = True
        try:
            import spacy
            _spacy_nlp = spacy.load("en_core_web_sm")
        except Exception:
            _spacy_nlp = None
    return _spacy_nlp


def entities(text):
    nlp = _get_spacy()
    groups = defaultdict(Counter)
    if nlp is not None:
        for ent in nlp(text[:100000]).ents:
            label = _SPACY_LABELS.get(ent.label_)
            if label and len(ent.text.strip()) > 1:
                groups[label][ent.text.strip()] += 1
        method = "spaCy named-entity recogniser (en_core_web_sm)"
    else:
        dates = re.findall(
            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}"
            r"|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b(?:19|20)\d{2}\b", text)
        groups["Dates"].update(dates)
        for phrase in re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", text):
            groups["Names & terms"][phrase] += 1
        method = ("Rule-based fallback (capitalised phrases and date patterns). "
                  "Install spaCy for real NER - see README.")
    out = [{"label": label, "items": [{"text": t, "count": c} for t, c in cnt.most_common(8)]}
           for label, cnt in groups.items() if cnt]
    return {"method": method, "groups": out}


# ───────────────────────── passage search ─────────────────────────

def _passages(sents, size=3, stride=2):
    out = []
    for i in range(0, max(len(sents) - size + 1, 1), stride):
        window = sents[i:i + size]
        out.append({"start": i, "end": i + len(window),
                    "page": window[0]["page"],
                    "text": " ".join(s["text"] for s in window)})
    return out


def _highlight(text, stems):
    out, last = [], 0
    for m in TOKEN_RE.finditer(text):
        out.append(escape(text[last:m.start()]))
        word = m.group(0)
        hit = _stem(word.lower().strip("-'")) in stems
        out.append(f"<mark>{escape(word)}</mark>" if hit else escape(word))
        last = m.end()
    out.append(escape(text[last:]))
    return "".join(out)


def search(pages, query, top=3):
    """Rank passages against the question by TF-IDF cosine similarity."""
    sents = sentences_from_pages(pages)
    if not sents or not query.strip():
        return []
    passages = _passages(sents)
    vec = TfidfVectorizer(analyzer=stem_analyzer, sublinear_tf=True)
    try:
        X = vec.fit_transform([p["text"] for p in passages])
        sims = cosine_similarity(vec.transform([query]), X).ravel()
    except ValueError:
        return []
    stems, used, results = set(stem_analyzer(query)), set(), []
    for i in sims.argsort()[::-1]:
        if sims[i] <= 0 or len(results) == top:
            break
        p = passages[i]
        span = set(range(p["start"], p["end"]))
        if span & used:
            continue
        used |= span
        results.append({"page": p["page"], "text": p["text"],
                        "html": _highlight(p["text"], stems),
                        "score": round(float(sims[i]) * 100)})
    return results


# ───────────────────────── auto quiz (cloze) ─────────────────────────

def make_quiz(sents, n=8, seed=0):
    """Fill-in-the-blank MCQs: blank out an important word in its best sentence."""
    sents = _cap(sents)
    vec = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z]{4,}\b",
                          sublinear_tf=True)
    try:
        X = vec.fit_transform([s["text"] for s in sents]).tocsc()
    except ValueError:
        return []
    terms = vec.get_feature_names_out()
    order = np.asarray(X.sum(axis=0)).ravel().argsort()[::-1][:70]
    pool = [terms[i] for i in order[:40]]
    rng, used, questions = random.Random(seed), set(), []
    for col in order:
        term = terms[col]
        pat = re.compile(r"\b" + re.escape(term) + r"\b", re.I)
        cands = [i for i, s in enumerate(sents)
                 if i not in used and 8 <= len(s["text"].split()) <= 35
                 and len(pat.findall(s["text"])) == 1]
        if not cands:
            continue
        best = max(cands, key=lambda i: X[i, col])
        text = sents[best]["text"].lower()
        distractors = [t for t in pool if t != term and t not in text
                       and _stem(t) != _stem(term) and abs(len(t) - len(term)) <= 4]
        if len(distractors) < 3:
            continue
        options = rng.sample(distractors, 3) + [term]
        rng.shuffle(options)
        used.add(best)
        questions.append({
            "idx": best,
            "question": pat.sub("_____", sents[best]["text"]),
            "options": options,
            "answer": options.index(term),
            "page": sents[best]["page"],
        })
        if len(questions) == n:
            break
    return sorted(questions, key=lambda q: q["idx"])


# ───────────────────────── document similarity ─────────────────────────

def similar_documents(target_pk, items, top=5):
    """items: [{'pk', 'title', 'text'}]. Cosine similarity of TF-IDF vectors."""
    if len(items) < 2:
        return []
    try:
        X = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(
            [i["text"] for i in items])
    except ValueError:
        return []
    pos = next((n for n, i in enumerate(items) if i["pk"] == target_pk), None)
    if pos is None:
        return []
    sims = cosine_similarity(X[pos], X).ravel()
    ranked = [(items[n], s) for n, s in enumerate(sims) if n != pos and s >= 0.05]
    ranked.sort(key=lambda x: -x[1])
    return [{"pk": d["pk"], "title": d["title"], "score": round(float(s) * 100)}
            for d, s in ranked[:top]]


# ───────────────────────── entry point ─────────────────────────

def analyse(pages):
    sents = sentences_from_pages(pages)
    if len(sents) < 3:
        return {"error": "Not enough text to analyse (need at least 3 sentences)."}
    full = " ".join(s["text"] for s in sents)
    work = _cap(sents)
    return {
        "stats": basic_stats(sents, full),
        "summary": summarise(sents),
        "keywords": keywords(work),
        "top_words": top_words(full),
        "topics": topics(sents),
        "sentiment": sentiment(sents),
        "entities": entities(full),
        "quiz": make_quiz(sents),
    }
