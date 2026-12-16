<div align="center">

# 📄 DocExplorer

**Upload a PDF or Word file. Get a summary, keywords, topics, sentiment, a searchable Q&A and an auto-made quiz.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Django](https://img.shields.io/badge/Django-5.0-092E20?logo=django&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-NLP-F7931E?logo=scikitlearn&logoColor=white)
![Offline](https://img.shields.io/badge/NLP-runs%20offline-2ea44f)

</div>

---

## 📸 Screenshots

| Upload & dashboard | Document analysis |
|:---:|:---:|
| ![Dashboard](docs/screenshots/screenshot-1.png) | ![Analysis](docs/screenshots/screenshot-2.png) |

---

## ✨ What it does

Every upload is read, cleaned and analysed with classic NLP techniques. **No API key is needed**, and everything runs on your own computer.

| Tab | What you get |
|---|---|
| **Summary** | The 5 most important sentences, word and sentence counts, reading time, readability level |
| **Insights** | Keywords, most-used words, hidden topics, and similar documents you uploaded |
| **Tone & Entities** | Positive / neutral / negative split, plus people, organisations, places and dates |
| **Ask** | Type a question and get the best-matching passages with page numbers and highlighted words |
| **Quiz** | Auto-generated fill-in-the-blank multiple-choice questions with scoring |

Plus **Preview**, **By Page** and **Full Text** views of the extracted text.

---

## 🧠 NLP techniques used

All the code is in [`app/nlp.py`](app/nlp.py).

| Feature | Technique |
|---|---|
| Preprocessing | Regex tokenizer, stopword removal, Porter stemming |
| Keywords | TF-IDF with 1–2 word n-grams |
| Summary | **TextRank**: sentence-similarity graph + PageRank (extractive) |
| Topics | **Latent Dirichlet Allocation (LDA)** |
| Sentiment | **VADER** lexicon and rules |
| Entities | **spaCy** named-entity recognition, with a rule-based fallback |
| Ask / search | Passage retrieval: TF-IDF + cosine similarity on word stems |
| Quiz | Cloze generation from top TF-IDF terms, keyword distractors |
| Similar documents | TF-IDF document vectors + cosine similarity |
| Readability | Flesch Reading Ease, Flesch-Kincaid grade |

---

## 🚀 Quick start (Windows)

```bash
git clone https://github.com/SaiGadwe/docexplorer.git
cd docexplorer

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python manage.py migrate
python manage.py runserver
```

Open **http://127.0.0.1:8000**, register an account, upload a file and open it.

<details>
<summary><b>Troubleshooting</b></summary>

- **Port 8000 is busy** (or you see `{"detail":"Not Found"}`): run `python manage.py runserver 8001` and open port 8001.
- **PowerShell blocks `activate`**: run `Set-ExecutionPolicy -Scope Process Bypass`, then activate again.
- **`no such table`**: run `python manage.py migrate`.
- **No topics shown**: topic modelling needs about 25+ sentences.

</details>

On Mac or Linux, activate with `source venv/bin/activate`.

---

## 🔧 Optional extras

**Better entity recognition (spaCy)**
```bash
pip install -r requirements-spacy.txt
```
Without it, the app still works and uses simple pattern matching for entities.

**AI written answers in the Ask tab (free Gemini key)**
1. Create a key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env`.
3. Put the key after `GEMINI_API_KEY=` in **`.env`** (never in `.env.example`, which is public).
4. Restart the server and use the **Search + AI answer** button.

**Run the tests**
```bash
python manage.py test
```

---

## 🗂️ Project structure

```
docexplorer/
├── manage.py
├── requirements.txt          # core packages
├── requirements-spacy.txt    # optional: real NER
├── .env.example              # copy to .env
├── docexplorer_lite/         # Django settings and URLs
├── app/
│   ├── nlp.py                # all NLP techniques
│   ├── llm.py                # optional Gemini answers
│   ├── extraction.py         # PDF / DOCX text extraction
│   ├── views.py  models.py  forms.py  tests.py
│   └── migrations/
├── templates/                # pages (document page + NLP tabs)
└── static/css/
```

---

## ⚠️ Limitations

- Scanned (image-only) PDFs have no text to read, because there is no OCR.
- The summary copies existing sentences; it does not rewrite them.
- Quiz wrong options are other keywords, so some are easy to spot.
- Rule-based and statistical methods are approximate. Check important results by hand.

---

<div align="center">

Built with Django and scikit-learn by [@SaiGadwe](https://github.com/SaiGadwe)

</div>
