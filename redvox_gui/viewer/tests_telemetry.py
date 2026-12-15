"""
Tests for OpenTelemetry tracing helpers, Railway HTTPS/CSRF configuration,
and container entrypoint instrumentation wiring.
"""

import importlib.util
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
        entrypoint_path = repo_root / "docker" / "entrypoint.sh"
        if not entrypoint_path.exists():
            entrypoint_path = Path("/entrypoint.sh")
        self.assertTrue(entrypoint_path.exists(), f"Missing entrypoint script at {entrypoint_path}")
        entrypoint = entrypoint_path.read_text(encoding="utf-8")
        self.assertIn("exec opentelemetry-instrument", entrypoint)

        dockerfile_path = repo_root / "Dockerfile"
        files_to_check = [entrypoint]
        if dockerfile_path.exists():
            dockerfile = dockerfile_path.read_text(encoding="utf-8")
            self.assertIn("opentelemetry-distro", dockerfile)
            self.assertIn("opentelemetry-exporter-otlp", dockerfile)
            self.assertIn("opentelemetry-instrumentation-sqlite3", dockerfile)
            self.assertIn("opentelemetry-instrumentation-psycopg2", dockerfile)
            self.assertIn("opentelemetry-bootstrap -a install", dockerfile)
            self.assertIn('DJANGO_SETTINGS_MODULE="redvox_gui.settings"', dockerfile)
            files_to_check.append(dockerfile)

        # Railway injects these dynamically on deploy — never hardcode them
        for content in files_to_check:
            for forbidden in (
                "OTEL_EXPORTER_OTLP_ENDPOINT=",
                "OTEL_EXPORTER_OTLP_HEADERS=",
                "OTEL_SERVICE_NAME=",
            ):
                self.assertNotIn(forbidden, content)

        # Verify OpenTelemetry driver instrumentations are installed when running with OTel SDK
        if importlib.util.find_spec("opentelemetry.distro") is not None:
            for mod in (
                "opentelemetry.instrumentation.django",
                "opentelemetry.instrumentation.sqlite3",
                "opentelemetry.instrumentation.requests",
                "opentelemetry.instrumentation.urllib3",
            ):
                self.assertIsNotNone(importlib.util.find_spec(mod), f"Missing OTel instrumentation: {mod}")
