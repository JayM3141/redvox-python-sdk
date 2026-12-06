from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('', include('viewer.urls')),
] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

if settings.DEBUG:
    def trigger_error(request):
        return 1 / 0
    urlpatterns.append(path('sentry-debug/', trigger_error))
