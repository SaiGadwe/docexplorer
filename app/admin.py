from django.contrib import admin
from .models import Document, DocumentText

@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display  = ('title', 'owner', 'file_type', 'size_display', 'status', 'page_count', 'uploaded_at')
    list_filter   = ('status', 'file_type')

@admin.register(DocumentText)
class DocumentTextAdmin(admin.ModelAdmin):
    list_display = ('document', 'word_count', 'extracted_at')
