"""Optional AI answers using Google's free Gemini API (standard library only).

Set GEMINI_API_KEY in .env to switch it on. Without a key, the app still works:
the Ask tab just shows the best-matching passages from the NLP search.

The model is found automatically (Google retires model names over time).
To force one, set GEMINI_MODEL in .env.
"""
import json
import os
import re
import urllib.error
import urllib.request

BASE = "https://generativelanguage.googleapis.com/v1beta"
_found_model = None


def enabled():
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def _call(url, key, body=None):
    req = urllib.request.Request(
        url, data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.load(r)


def _pick_model(models):
    """Newest plain 'flash' model that can generate text (stable before preview)."""
    best, best_rank = None, None
    for m in models:
        name = m.get("name", "").removeprefix("models/")
        if "generateContent" not in m.get("supportedGenerationMethods", []):
            continue
        match = re.fullmatch(r"gemini-(\d+(?:\.\d+)?)-flash(-[\w.]+)?", name)
        if not match or any(x in name for x in ("lite", "image", "tts", "live", "audio", "exp", "thinking")):
            continue
        rank = (float(match.group(1)), "preview" not in name, name)
        if best_rank is None or rank > best_rank:
            best, best_rank = name, rank
    return best


def _find_model(key):
    global _found_model
    if _found_model is None:
        data = _call(f"{BASE}/models?pageSize=200", key)
        _found_model = _pick_model(data.get("models", []))
    return _found_model


def _generate(model, key, prompt):
    data = _call(f"{BASE}/models/{model}:generateContent", key,
                 {"contents": [{"parts": [{"text": prompt}]}]})
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError):
        reason = (data.get("promptFeedback", {}).get("blockReason")
                  or (data.get("candidates") or [{}])[0].get("finishReason") or "empty reply")
        raise EmptyAnswer(reason)


class EmptyAnswer(Exception):
    pass


def _google_message(e):
    """Pull Google's own error text out of an HTTP error."""
    try:
        return json.load(e).get("error", {}).get("message", "")[:200]
    except Exception:
        return ""


def ask(question, passages):
    """Answer using ONLY the retrieved passages. Returns (answer, error)."""
    global _found_model
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        return None, "No GEMINI_API_KEY set."
    context = "\n\n".join(f"[Page {p['page']}] {p['text']}" for p in passages)
    prompt = (
        "Answer the question using ONLY the context below. Mention page numbers. "
        "If the answer is not in the context, say you could not find it.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    try:
        configured = os.getenv("GEMINI_MODEL", "").strip()
        model = configured or _found_model or _find_model(key)
        if not model:
            return None, "No Gemini text model is available for this key."
        try:
            return _generate(model, key, prompt), None
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            _found_model = None            # model name retired: look up a current one
            model = _find_model(key)
            if not model:
                return None, "No Gemini text model is available for this key."
            return _generate(model, key, prompt), None
    except urllib.error.HTTPError as e:
        hint = {400: "The key looks invalid.", 403: "The key is not allowed to use this API.",
                429: "Free limit reached. Wait a minute and try again."}.get(e.code, "")
        return None, f"AI service returned error {e.code}. {hint} {_google_message(e)}".strip()
    except EmptyAnswer as e:
        return None, f"Google returned no answer ({e}). Try rewording the question."
    except urllib.error.URLError as e:
        return None, f"Cannot reach Google: {e.reason}"
    except TimeoutError:
        return None, "Google did not reply in time. Try again."
    except Exception as e:
        return None, f"Unexpected error: {type(e).__name__}: {str(e)[:150]}"
