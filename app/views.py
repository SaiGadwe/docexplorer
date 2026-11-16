import os, json
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from .models import Document, DocumentText
from .forms import RegisterForm, UploadForm
from .extraction import extract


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
    doc   = get_object_or_404(Document, pk=pk, owner=request.user)
    pages = []
    if doc.status == Document.STATUS_READY:
        try:
            pages = json.loads(doc.text.pages_json or '[]')
        except (DocumentText.DoesNotExist, json.JSONDecodeError):
            pages = []
    return render(request, 'app/detail.html', {'doc': doc, 'pages': pages})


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
