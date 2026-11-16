from django.contrib import admin
from django.urls import path
from django.contrib.auth import views as auth_views
from django.conf import settings
from django.conf.urls.static import static
from app import views

urlpatterns = [
    path('admin/', admin.site.urls),

    # Auth
    path('register/', views.register,  name='register'),
    path('login/',    auth_views.LoginView.as_view(template_name='app/login.html'),  name='login'),
    path('logout/',   auth_views.LogoutView.as_view(), name='logout'),

    # App
    path('',                           views.dashboard,        name='dashboard'),
    path('upload/',                    views.upload,           name='upload'),
    path('doc/<int:pk>/',              views.doc_detail,       name='doc_detail'),
    path('doc/<int:pk>/delete/',       views.doc_delete,       name='doc_delete'),
    path('doc/<int:pk>/reextract/',    views.doc_reextract,    name='doc_reextract'),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL,  document_root=settings.MEDIA_ROOT)
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)
