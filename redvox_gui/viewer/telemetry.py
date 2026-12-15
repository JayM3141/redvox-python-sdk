"""
Lightweight OpenTelemetry tracing helpers for RedVox Next-Gen.

Designed to work seamlessly with ``opentelemetry-instrument`` on Railway (reading
``OTEL_EXPORTER_OTLP_*``, ``OTEL_SERVICE_NAME``, and ``OTEL_SERVICE_VERSION`` from
the runtime environment without hardcoding any endpoint, protocol, or headers) while
remaining a zero-overhead no-op when OpenTelemetry is not installed.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

try:
    from opentelemetry import trace as _otel_trace
    from opentelemetry.trace import SpanKind as _SpanKind, Status as _Status, StatusCode as _StatusCode

    OTEL_AVAILABLE = True
except Exception:  # noqa: BLE001
    _otel_trace = None
    _SpanKind = None
    _Status = None
    _StatusCode = None
    OTEL_AVAILABLE = False


class _NoOpSpan:
    """Fallback span object when OpenTelemetry API is unavailable."""

    def set_attribute(self, key: str, value: Any) -> None:
        return None

    def add_event(self, name: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        return None

    def record_exception(self, exception: BaseException) -> None:
        return None


_KIND_MAP = {
    "internal": "INTERNAL",
    "server": "SERVER",
    "client": "CLIENT",
    "producer": "PRODUCER",
    "consumer": "CONSUMER",
}


def _safe_attr_value(val: Any) -> Any:
    if isinstance(val, (bool, int, float, str)):
        return val
    return str(val)


@contextmanager
def start_span(
    name: str,
    *,
    tracer_name: str = "redvox.viewer",
    kind: str = "internal",
    attributes: Optional[Dict[str, Any]] = None,
) -> Iterator[Any]:
    """Start an OpenTelemetry span around an application unit of work or background job."""
    if not OTEL_AVAILABLE or _otel_trace is None:
        yield _NoOpSpan()
        return

    tracer = _otel_trace.get_tracer(tracer_name)
    span_kind = getattr(_SpanKind, _KIND_MAP.get(kind.lower(), "INTERNAL"), _SpanKind.INTERNAL)
    safe_attrs = (
        {str(k): _safe_attr_value(v) for k, v in attributes.items() if v is not None}
        if attributes
        else None
    )
    with tracer.start_as_current_span(name, kind=span_kind, attributes=safe_attrs) as span:
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            if _Status is not None and _StatusCode is not None:
                span.set_status(_Status(_StatusCode.ERROR, str(exc)))
            raise
