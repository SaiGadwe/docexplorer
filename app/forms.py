import os
from django import forms
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User
from .models import Document

MAX_MB = 20


class RegisterForm(UserCreationForm):
    email = forms.EmailField(required=True)

    class Meta:
        model  = User
        fields = ('username', 'email', 'password1', 'password2')

    def clean_email(self):
        email = self.cleaned_data['email']
        if User.objects.filter(email=email).exists():
            raise forms.ValidationError('Email already registered.')
        return email

    def save(self, commit=True):
        u = super().save(commit=False)
        u.email = self.cleaned_data['email']
        if commit:
            u.save()
        return u


class UploadForm(forms.ModelForm):
    class Meta:
        model  = Document
        fields = ('title', 'file')
        widgets = {
            'title': forms.TextInput(attrs={'placeholder': 'e.g. Leave Policy 2024'}),
        }

    def clean_file(self):
        f = self.cleaned_data.get('file')
        if not f:
            raise forms.ValidationError('Please select a file.')
        ext = os.path.splitext(f.name)[1].lower().lstrip('.')
        if ext not in ('pdf', 'docx'):
            raise forms.ValidationError('Only PDF and DOCX files are allowed.')
        if f.size > MAX_MB * 1024 * 1024:
            raise forms.ValidationError(f'File exceeds {MAX_MB} MB limit.')
        return f
