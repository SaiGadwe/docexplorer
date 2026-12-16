import io
import tempfile

import docx
from django.contrib.auth.models import User
from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase, override_settings

from . import nlp
from .models import Document

ML = [
    "Machine learning is a field of artificial intelligence that learns patterns from data.",
    "A neural network is built from layers of connected artificial neurons.",
    "Training a neural network means adjusting weights to reduce the prediction error.",
    "Overfitting happens when a model memorises the training data and fails on new data.",
    "Regularisation and dropout are common techniques that reduce overfitting in neural networks.",
    "Supervised learning uses labelled data to train a classification or regression model.",
    "Unsupervised learning finds clusters and structure in data without any labels.",
    "Gradient descent is the optimisation algorithm that updates the weights during training.",
    "The learning rate controls how large each gradient descent step is during training.",
    "Cross validation estimates how well a trained model will generalise to unseen data.",
]
CANTEEN = [
    "The college canteen serves breakfast and lunch to hundreds of students every day.",
    "Students place an order online before the lunch break to avoid a long queue.",
    "The canteen manager receives each order and prepares the food in advance.",
    "Payment can be made through the online wallet or in cash at the counter.",
    "The menu changes every week and includes vegetarian meals and snacks.",
    "Fresh vegetables and groceries are delivered to the canteen kitchen each morning.",
    "A pre-order system reduces food waste because the kitchen knows the demand early.",
    "Students rate every meal, and the manager reads the feedback to improve the menu.",
    "The queue at the counter was terrible last year, but the new system is great.",
    "Cleanliness inspections of the kitchen are done by the college staff every month.",
]
LIBRARY = [
    "The college library opened a new reading hall for students preparing for exams.",
    "Members can borrow up to four books for two weeks from the library counter.",
    "The librarian catalogues every new book and journal in the digital database.",
    "Silent study zones are available on the second floor of the library building.",
    "Late returns are charged a small fine for each day after the due date.",
    "The library also offers free access to online journals and research papers.",
    "Students can reserve a seat in the reading hall using the library application.",
    "Old newspapers and magazines are stored in the archive room for reference.",
    "The library staff organise a book fair once every year during the winter.",
    "Photocopy and printing services are available near the library entrance.",
]
TEXT = " ".join(ML + CANTEEN + LIBRARY)
PAGES = [{"page": 1, "text": " ".join(ML + CANTEEN)}, {"page": 2, "text": " ".join(LIBRARY)}]


class NLPEngineTests(SimpleTestCase):
    def setUp(self):
        self.a = nlp.analyse(PAGES)

    def test_all_sections_present(self):
        for key in ("stats", "summary", "keywords", "top_words", "topics",
                    "sentiment", "entities", "quiz"):
            self.assertIn(key, self.a)
        self.assertEqual(self.a["stats"]["sentences"], 30)

    def test_summary_is_five_sentences_in_order(self):
        sents = self.a["summary"]["sentences"]
        self.assertEqual(len(sents), 5)
        positions = [TEXT.index(s["text"]) for s in sents]
        self.assertEqual(positions, sorted(positions))

    def test_keywords_and_topics(self):
        self.assertTrue(self.a["keywords"])
        self.assertTrue(self.a["topics"])
        self.assertAlmostEqual(sum(t["share"] for t in self.a["topics"]), 100, delta=4)

    def test_stemming_merges_word_forms(self):
        rows = nlp.top_words("Training trains trained a model. Train the model to train.")
        row = next(r for r in rows if r["word"] in ("train", "training", "trained", "trains"))
        self.assertGreaterEqual(row["variants"], 3)

    def test_search_finds_right_passage_and_page(self):
        r = nlp.search(PAGES, "how does overfitting happen in neural networks")
        self.assertTrue(r)
        self.assertIn("overfitting", r[0]["text"].lower())
        self.assertEqual(r[0]["page"], 1)
        self.assertIn("<mark>", r[0]["html"])
        r2 = nlp.search(PAGES, "library fine for late returns")
        self.assertEqual(r2[0]["page"], 2)

    def test_search_escapes_html(self):
        pages = [{"page": 1, "text": "Neural <script>alert(1)</script> networks learn from data. " * 5}]
        for r in nlp.search(pages, "neural networks"):
            self.assertNotIn("<script>", r["html"])

    def test_quiz_questions_are_valid(self):
        quiz = self.a["quiz"]
        self.assertGreaterEqual(len(quiz), 3)
        for q in quiz:
            self.assertEqual(len(set(q["options"])), 4)
            self.assertIn("_____", q["question"])
            self.assertNotIn(q["options"][q["answer"]], q["question"].lower().split())

    def test_sentiment(self):
        s = nlp.sentiment(nlp.sentences_from_pages(
            [{"page": 1, "text": "This is a wonderful, excellent and amazing result. "
                                 "That was a terrible, awful and horrible failure. "
                                 "The table has four columns and three rows."}]))
        self.assertEqual(s["pos"] + s["neu"] + s["neg"], 100)
        self.assertIsNotNone(s["most_positive"])
        self.assertIsNotNone(s["most_negative"])

    def test_similar_documents(self):
        items = [{"pk": 1, "title": "ML", "text": " ".join(ML)},
                 {"pk": 2, "title": "ML 2", "text": " ".join(ML[:6]) + " Deep learning uses data."},
                 {"pk": 3, "title": "Canteen", "text": " ".join(CANTEEN)}]
        res = nlp.similar_documents(1, items)
        self.assertEqual(res[0]["pk"], 2)

    def test_too_short_text(self):
        self.assertIn("error", nlp.analyse([{"page": 1, "text": "Hi there."}]))
        self.assertIn("error", nlp.analyse([]))


@override_settings(MEDIA_ROOT=tempfile.mkdtemp(), ALLOWED_HOSTS=["testserver"])
class ViewTests(TestCase):
    def setUp(self):
        cache.clear()
        self.user = User.objects.create_user("a", password="x" * 10)
        self.client.force_login(self.user)

    def upload(self, text, title="t"):
        d = docx.Document()
        d.add_paragraph(text)
        buf = io.BytesIO()
        d.save(buf)
        self.client.post("/upload/", {"title": title,
                                      "file": SimpleUploadedFile(f"{title}.docx", buf.getvalue())})
        return Document.objects.get(title=title)

    def test_detail_shows_all_tabs(self):
        doc = self.upload(TEXT)
        html = self.client.get(f"/doc/{doc.pk}/").content.decode()
        for word in ("Summary", "Insights", "Tone &amp; Entities", "Ask", "Quiz", "TextRank", "LDA"):
            self.assertIn(word, html)

    def test_ask_tab_opens_with_results(self):
        doc = self.upload(TEXT)
        html = self.client.get(f"/doc/{doc.pk}/", {"q": "gradient descent learning rate"}).content.decode()
        self.assertIn("<mark>", html)
        self.assertIn('const startTab = "ask"', html)

    def test_empty_document_does_not_crash(self):
        doc = self.upload("")
        r = self.client.get(f"/doc/{doc.pk}/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Not enough text", r.content.decode())

    def test_similar_documents_listed(self):
        a = self.upload(" ".join(ML), "ml_one")
        self.upload(" ".join(ML[:7]) + " Deep learning needs lots of data.", "ml_two")
        self.upload(" ".join(CANTEEN), "canteen")
        html = self.client.get(f"/doc/{a.pk}/").content.decode()
        self.assertIn("ml_two", html)
        self.assertIn("% similar", html)

    def test_other_users_cannot_open_document(self):
        doc = self.upload(TEXT)
        self.client.force_login(User.objects.create_user("b", password="x" * 10))
        self.assertEqual(self.client.get(f"/doc/{doc.pk}/").status_code, 404)
