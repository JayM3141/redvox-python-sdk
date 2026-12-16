from pathlib import Path
import os
import importlib.util
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SECRET_KEY = os.getenv('SECRET_KEY', 'django-insecure-j!4o^k=8soabd0wgid(fnw_3x^n9^307t8rexarueb82#ttoc2')

DEBUG = os.getenv('DEBUG', 'True').lower() in ('true', '1', 'yes')

ALLOWED_HOSTS = [h.strip() for h in os.getenv('ALLOWED_HOSTS', '*').split(',') if h.strip()]

INSTALLED_APPS = [
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'rest_framework',
    'drf_yasg',
    'viewer',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
    'viewer.profile_settings.UnifiedRedVoxProfileMiddleware',
]

if importlib.util.find_spec('whitenoise') is not None:
    INSTALLED_APPS.insert(3, 'whitenoise.runserver_nostatic')
    MIDDLEWARE.insert(1, 'whitenoise.middleware.WhiteNoiseMiddleware')

ROOT_URLCONF = 'redvox_gui.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
                'viewer.profile_settings.profile_context',
            ],
        },
    },
]

WSGI_APPLICATION = 'redvox_gui.wsgi.application'

# Unified persistent data directory for standalone single-container execution (e.g. REDVOX_DATA_DIR=/data)
_data_dir_env = os.getenv('REDVOX_DATA_DIR', '').strip()
DATA_DIR = Path(_data_dir_env) if _data_dir_env else BASE_DIR
if _data_dir_env:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

# Database configuration (PostgreSQL via DATABASE_URL or SQLite fallback)
database_url = os.getenv('DATABASE_URL', '').strip()
if database_url:
    from urllib.parse import urlparse
    parsed_db = urlparse(database_url)
    db_engine = 'django.db.backends.postgresql'
    if 'sqlite' in parsed_db.scheme:
        db_engine = 'django.db.backends.sqlite3'
    elif 'mysql' in parsed_db.scheme:
        db_engine = 'django.db.backends.mysql'

    DATABASES = {
        'default': {
            'ENGINE': db_engine,
            'NAME': parsed_db.path[1:] if parsed_db.path and not parsed_db.scheme.startswith('sqlite') else (parsed_db.path or str(DATA_DIR / 'db.sqlite3')),
            'USER': parsed_db.username or '',
            'PASSWORD': parsed_db.password or '',
            'HOST': parsed_db.hostname or '',
            'PORT': str(parsed_db.port or '5432') if parsed_db.port else '',
        }
    }
else:
    DATABASES = {
        'default': {
            'ENGINE': 'django.db.backends.sqlite3',
            'NAME': DATA_DIR / 'db.sqlite3',
        }
    }

SESSION_ENGINE = 'django.contrib.sessions.backends.file'
SESSION_FILE_PATH = DATA_DIR / 'sessions'
os.makedirs(SESSION_FILE_PATH, exist_ok=True)

LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_I18N = True
USE_TZ = True

STATIC_URL = '/static/'
STATIC_ROOT = BASE_DIR / 'staticfiles'
STATICFILES_DIRS = [
    BASE_DIR / 'viewer' / 'static',
]

MEDIA_URL = '/media/'
_media_root_env = os.getenv('REDVOX_MEDIA_ROOT', '').strip()
MEDIA_ROOT = Path(_media_root_env) if _media_root_env else (DATA_DIR / 'media')
SERVE_MEDIA = os.getenv('SERVE_MEDIA', 'True' if DEBUG else 'False').lower() in ('true', '1', 'yes')

FILE_UPLOAD_MAX_MEMORY_SIZE = 52428800
DATA_UPLOAD_MAX_MEMORY_SIZE = 52428800

_default_csrf_origins = [
    'http://127.0.0.1:8000',
    'http://localhost:8000',
    'http://127.0.0.1:8080',
    'http://localhost:8080',
    'https://*.up.railway.app',
    'https://*.railway.app',
    'https://*.replit.dev',
    'https://*.kirk.replit.dev',
    'https://*.repl.co',
]
_railway_public_domain = os.getenv('RAILWAY_PUBLIC_DOMAIN', '').strip()
if _railway_public_domain:
    _default_csrf_origins.append(f'https://{_railway_public_domain}')
_extra_csrf_origins = [o.strip() for o in os.getenv('CSRF_TRUSTED_ORIGINS', '').split(',') if o.strip()]
CSRF_TRUSTED_ORIGINS = list(dict.fromkeys(_default_csrf_origins + _extra_csrf_origins))
SECURE_PROXY_SSL_HEADER = ('HTTP_X_FORWARDED_PROTO', 'https')
USE_X_FORWARDED_HOST = True
SECURE_CONTENT_TYPE_NOSNIFF = True
X_FRAME_OPTIONS = 'SAMEORIGIN'

# Enforce HTTPS cookie security automatically behind Railway TLS termination (or FORCE_HTTPS=1)
_force_https = os.getenv('FORCE_HTTPS', '0').lower() in ('true', '1', 'yes')
if not DEBUG and (_railway_public_domain or _force_https):
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True
if _force_https and not DEBUG:
    SECURE_SSL_REDIRECT = True
    SECURE_REDIRECT_EXEMPT = [r'^api/info/$']

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

LOGIN_URL = '/accounts/login/'
LOGIN_REDIRECT_URL = '/settings/'
LOGOUT_REDIRECT_URL = '/'

SWAGGER_SETTINGS = {
    'USE_SESSION_AUTH': False,
    'SECURITY_DEFINITIONS': {
        'RedVoxTokenAuth': {
            'type': 'apiKey',
            'name': 'X-RedVox-Auth-Token',
            'in': 'header',
        },
    },
    'DOC_EXPANSION': 'list',
    'DEEP_LINKING': True,
    'PERSIST_AUTH': True,
}

# Cache settings (Redis only when REDIS_URL is configured; instant LocMemCache fallback in standalone mode)
redis_url = os.getenv('REDIS_URL', '').strip()
if redis_url and importlib.util.find_spec('django_redis') is not None:
    CACHES = {
        "default": {
            "BACKEND": "django_redis.cache.RedisCache",
            "LOCATION": redis_url,
            "OPTIONS": {
                "CLIENT_CLASS": "django_redis.client.DefaultClient",
                "IGNORE_EXCEPTIONS": True,
            }
        }
    }
else:
    CACHES = {
        "default": {
            "BACKEND": "django.core.cache.backends.locmem.LocMemCache",
            "LOCATION": "redvox-nextgen-cache",
        }
    }

# Celery Configuration (enabled automatically when CELERY_BROKER_URL or REDIS_URL is provided)
_celery_broker_env = os.getenv('CELERY_BROKER_URL', '').strip()
CELERY_ENABLED = bool(_celery_broker_env or redis_url)
CELERY_BROKER_URL = _celery_broker_env or redis_url or 'redis://127.0.0.1:6379/0'
CELERY_RESULT_BACKEND = os.getenv('CELERY_RESULT_BACKEND', '').strip() or redis_url or 'redis://127.0.0.1:6379/0'
CELERY_ACCEPT_CONTENT = ['json']
CELERY_TASK_SERIALIZER = 'json'
CELERY_RESULT_SERIALIZER = 'json'
CELERY_TIMEZONE = TIME_ZONE

# Passive Automatic RedVox Ingestion Service settings
PASSIVE_INGEST_ENABLED = os.getenv('REDVOX_PASSIVE_INGEST_ENABLED', '0').lower() in ('true', '1', 'yes')
PASSIVE_INGEST_POLL_SECONDS = max(10, int(os.getenv('REDVOX_PASSIVE_POLL_SECONDS', '60')))
CELERY_BEAT_SCHEDULE = {
    'redvox-passive-station-poll': {
        'task': 'viewer.tasks.passive_ingest_poll_task',
        'schedule': float(PASSIVE_INGEST_POLL_SECONDS),
    },
}

# Optional Sentry Monitoring (opt-in via SENTRY_DSN + ENABLE_SENTRY=true)
sentry_dsn = os.getenv('SENTRY_DSN', '').strip()
if sentry_dsn and os.getenv('ENABLE_SENTRY', 'False').lower() in ('true', '1', 'yes'):
    try:
        import sentry_sdk
        from sentry_sdk.integrations.django import DjangoIntegration
        sentry_sdk.init(
            dsn=sentry_dsn,
            integrations=[DjangoIntegration()],
            send_default_pii=False,
            traces_sample_rate=float(os.getenv('SENTRY_TRACES_SAMPLE_RATE', '0.2')),
        )
    except Exception:
        pass

