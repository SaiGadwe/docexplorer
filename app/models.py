import os
from django.db import models
from django.contrib.auth.models import User
from django.utils import timezone


def upload_path(instance, filename):
    return f"docs/{instance.owner.id}/{filename}"


class Document(models.Model):
    STATUS_PENDING    = 'pending'
    STATUS_PROCESSING = 'processing'
    STATUS_READY      = 'ready'
    STATUS_FAILED     = 'failed'
    STATUS_CHOICES = [
        (STATUS_PENDING,    'Pending'),
        (STATUS_PROCESSING, 'Processing'),
        (STATUS_READY,      'Ready'),
        (STATUS_FAILED,     'Failed'),
    ]

    TYPE_PDF  = 'pdf'
    TYPE_DOCX = 'docx'
    TYPE_CHOICES = [(TYPE_PDF, 'PDF'), (TYPE_DOCX, 'DOCX')]

    owner       = models.ForeignKey(User, on_delete=models.CASCADE, related_name='documents')
    title       = models.CharField(max_length=255)
    file        = models.FileField(upload_to=upload_path)
    file_type   = models.CharField(max_length=10, choices=TYPE_CHOICES)
    file_size   = models.PositiveIntegerField()          # bytes
    page_count  = models.PositiveIntegerField(null=True, blank=True)
    status      = models.CharField(max_length=20, choices=STATUS_CHOICES, default=STATUS_PENDING)
    uploaded_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ['-uploaded_at']

    def __str__(self):
        return self.title

    @property
    def size_display(self):
        s = self.file_size
        for unit in ['B', 'KB', 'MB']:
            if s < 1024:
                return f"{s:.1f} {unit}"
            s /= 1024
        return f"{s:.1f} GB"

    @property
    def icon(self):
        return 'bi-file-earmark-pdf text-danger' if self.file_type == 'pdf' \
               else 'bi-file-earmark-word text-primary'

    @property
    def badge(self):
        return {
            self.STATUS_PENDING:    'bg-secondary',
            self.STATUS_PROCESSING: 'bg-warning text-dark',
            self.STATUS_READY:      'bg-success',
            self.STATUS_FAILED:     'bg-danger',
        }.get(self.status, 'bg-secondary')


class DocumentText(models.Model):
    document    = models.OneToOneField(Document, on_delete=models.CASCADE, related_name='text')
    full_text   = models.TextField(blank=True)
    pages_json  = models.TextField(blank=True, default='[]')   # [{page, text}, ...]
    word_count  = models.PositiveIntegerField(default=0)
    extracted_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Text: {self.document.title}"

    def preview(self, n=800):
        return self.full_text[:n]
