"""
Tests for OpenTelemetry tracing helpers, Railway HTTPS/CSRF configuration,
and container entrypoint instrumentation wiring.
"""

from pathlib import Path

from django.conf import settings
from django.test import SimpleTestCase

from .telemetry import start_span


class RedVoxTelemetryAndRailwayConfigTests(SimpleTestCase):
    def test_start_span_context_manager_and_exception_propagation(self):
        with start_span("test.unit_span", kind="internal", attributes={"test.key": "ok", "test.count": 2}) as span:
            span.set_attribute("test.after", True)

        with self.assertRaises(RuntimeError):
            with start_span("test.error_span", kind="consumer"):
                raise RuntimeError("boom")

    def test_railway_https_and_csrf_trusted_origins_configured(self):
        self.assertEqual(settings.SECURE_PROXY_SSL_HEADER, ("HTTP_X_FORWARDED_PROTO", "https"))
        self.assertTrue(getattr(settings, "USE_X_FORWARDED_HOST", False))
        self.assertIn("https://*.up.railway.app", settings.CSRF_TRUSTED_ORIGINS)
        self.assertIn("https://*.railway.app", settings.CSRF_TRUSTED_ORIGINS)

    def test_entrypoint_and_dockerfile_use_opentelemetry_instrument_without_hardcoded_endpoints(self):
        repo_root = Path(settings.REPO_ROOT)
        dockerfile = (repo_root / "Dockerfile").read_text(encoding="utf-8")
        entrypoint = (repo_root / "docker" / "entrypoint.sh").read_text(encoding="utf-8")

        self.assertIn("opentelemetry-distro", dockerfile)
        self.assertIn("opentelemetry-exporter-otlp", dockerfile)
        self.assertIn("opentelemetry-instrumentation-sqlite3", dockerfile)
        self.assertIn("opentelemetry-instrumentation-psycopg2", dockerfile)
        self.assertIn("opentelemetry-bootstrap -a install", dockerfile)
        self.assertIn('DJANGO_SETTINGS_MODULE="redvox_gui.settings"', dockerfile)
        self.assertIn("exec opentelemetry-instrument", entrypoint)

        # Railway injects these dynamically on deploy — never hardcode them
        for forbidden in (
            "OTEL_EXPORTER_OTLP_ENDPOINT=",
            "OTEL_EXPORTER_OTLP_HEADERS=",
            "OTEL_SERVICE_NAME=",
        ):
            self.assertNotIn(forbidden, dockerfile)
            self.assertNotIn(forbidden, entrypoint)
