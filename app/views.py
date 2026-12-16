import os, json
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from .models import Document, DocumentText
from .forms import RegisterForm, UploadForm
import logging
from django.core.cache import cache
from . import nlp, llm
from .extraction import extract

logger = logging.getLogger(__name__)

NLP_TABS = [('summary', 'Summary'), ('insights', 'Insights'), ('tone', 'Tone & Entities'),
            ('ask', 'Ask'), ('quiz', 'Quiz')]


# ── Auth ──────────────────────────────────────────────────────────────────────

def register(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        form = RegisterForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, 'Account created! Welcome.')
            return redirect('dashboard')
    else:
        form = RegisterForm()
    return render(request, 'app/register.html', {'form': form})


# ── Dashboard ─────────────────────────────────────────────────────────────────

@login_required
def dashboard(request):
    docs = Document.objects.filter(owner=request.user)
    return render(request, 'app/dashboard.html', {
        'docs': docs,
        'doc_count': docs.count(),
    })


# ── Upload ────────────────────────────────────────────────────────────────────

@login_required
def upload(request):
    if request.method == 'POST':
        form = UploadForm(request.POST, request.FILES)
        if form.is_valid():
            doc           = form.save(commit=False)
            doc.owner     = request.user
            f             = request.FILES['file']
            ext           = os.path.splitext(f.name)[1].lower().lstrip('.')
            doc.file_type = Document.TYPE_PDF if ext == 'pdf' else Document.TYPE_DOCX
            doc.file_size = f.size
            doc.save()

            ok = extract(doc)
            if ok:
                messages.success(request,
                    f'"{doc.title}" uploaded — {doc.page_count} page(s), '
                    f'{doc.text.word_count:,} words.')
            else:
                messages.warning(request,
                    f'"{doc.title}" uploaded but text extraction failed.')
            return redirect('dashboard')
        messages.error(request, 'Please fix the errors below.')
    else:
        form = UploadForm()
    return render(request, 'app/upload.html', {'form': form})


# ── Detail ────────────────────────────────────────────────────────────────────

@login_required
def doc_detail(request, pk):
    doc = get_object_or_404(Document, pk=pk, owner=request.user)
    ctx = {'nlp_tabs': NLP_TABS, 'doc': doc, 'pages': [], 'analysis': None, 'q': '', 'results': [],
           'similar': [], 'ai_answer': None, 'ai_error': None,
           'ai_enabled': llm.enabled(), 'active_tab': ''}
    if doc.status == Document.STATUS_READY:
        try:
            dt = doc.text
            pages = json.loads(dt.pages_json or '[]')
        except (DocumentText.DoesNotExist, json.JSONDecodeError):
            dt, pages = None, []
        ctx['pages'] = pages
        if dt:
            key = f'nlp:{doc.pk}:{len(dt.full_text)}:{dt.word_count}'
            analysis = cache.get(key)
            if analysis is None:
                try:
                    analysis = nlp.analyse(pages)
                    cache.set(key, analysis, 3600)
                except Exception:
                    logger.exception('NLP analysis failed for doc %s', doc.pk)
                    analysis = {'error': 'Analysis failed for this file.'}
            ctx['analysis'] = analysis

            others = DocumentText.objects.filter(
                document__owner=request.user, document__status=Document.STATUS_READY
            ).select_related('document')
            items = [{'pk': o.document_id, 'title': o.document.title, 'text': o.full_text}
                     for o in others if o.full_text.strip()]
            ctx['similar'] = nlp.similar_documents(doc.pk, items)

            q = request.GET.get('q', '').strip()[:300]
            if q:
                ctx['q'] = q
                ctx['active_tab'] = 'ask'
                ctx['results'] = nlp.search(pages, q)
                if ctx['results'] and request.GET.get('ai'):
                    ctx['ai_answer'], ctx['ai_error'] = llm.ask(q, ctx['results'])
    return render(request, 'app/detail.html', ctx)


# ── Re-extract ────────────────────────────────────────────────────────────────

@login_required
def doc_reextract(request, pk):
    doc = get_object_or_404(Document, pk=pk, owner=request.user)
    if request.method == 'POST':
        ok = extract(doc)
        if ok:
            messages.success(request, 'Text re-extracted successfully.')
        else:
            messages.error(request, 'Extraction failed again. Check the file.')
    return redirect('doc_detail', pk=pk)


# ── Delete ────────────────────────────────────────────────────────────────────

@login_required
def doc_delete(request, pk):
    doc = get_object_or_404(Document, pk=pk, owner=request.user)
    if request.method == 'POST':
        title = doc.title
        if doc.file and os.path.isfile(doc.file.path):
            os.remove(doc.file.path)
        doc.delete()
        messages.success(request, f'"{title}" deleted.')
        return redirect('dashboard')
    return render(request, 'app/delete.html', {'doc': doc})
