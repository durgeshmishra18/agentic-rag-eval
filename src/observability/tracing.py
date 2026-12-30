"""OpenTelemetry tracing setup with optional Arize Phoenix and OTLP HTTP export."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.trace import Span, Status, StatusCode, Tracer

from src.config import Settings
from src.observability.logging import get_logger

logger = get_logger(__name__)

_TRACING_INITIALIZED = False


def configure_tracing(settings: Settings) -> TracerProvider | None:
    """Initialize global OpenTelemetry TracerProvider idempotently."""
    global _TRACING_INITIALIZED
    if not settings.otel_enabled:
        return None
    if _TRACING_INITIALIZED:
        provider = trace.get_tracer_provider()
        return provider if isinstance(provider, TracerProvider) else None

    resource = Resource.create(
        {
            "service.name": settings.otel_service_name,
            "service.version": "0.1.0",
            "deployment.environment": settings.app_env,
        }
    )

    provider = TracerProvider(resource=resource)

    # Optional Arize Phoenix integration
    if settings.phoenix_enabled:
        try:
            from phoenix.otel import register  # type: ignore[import-not-found]

            phoenix_provider = register(
                project_name=settings.phoenix_project_name,
                endpoint=settings.phoenix_collector_endpoint,
                set_global_tracer_provider=True,
            )
            _TRACING_INITIALIZED = True
            logger.info(
                "phoenix_tracing_enabled",
                extra={
                    "endpoint": settings.phoenix_collector_endpoint,
                    "project": settings.phoenix_project_name,
                },
            )
            return phoenix_provider  # type: ignore[return-value]
        except ImportError:
            logger.warning(
                "phoenix_package_missing_falling_back_to_otlp",
                extra={"endpoint": settings.phoenix_collector_endpoint},
            )
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            exporter = OTLPSpanExporter(endpoint=settings.phoenix_collector_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))

    # Optional OTLP HTTP exporter
    if settings.otel_exporter_otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        exporter = OTLPSpanExporter(endpoint=settings.otel_exporter_otlp_endpoint)
        provider.add_span_processor(BatchSpanProcessor(exporter))
        logger.info(
            "otlp_exporter_enabled",
            extra={"endpoint": settings.otel_exporter_otlp_endpoint},
        )

    if settings.otel_console_export:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)
    _TRACING_INITIALIZED = True
    logger.info("otel_tracing_configured", extra={"service": settings.otel_service_name})
    return provider


def reset_tracing_state() -> None:
    """Reset initialization guard (useful in isolated tests)."""
    global _TRACING_INITIALIZED
    _TRACING_INITIALIZED = False


def get_tracer(name: str) -> Tracer:
    """Get an OpenTelemetry tracer for the given module name."""
    return trace.get_tracer(name)


@contextmanager
def traced_span(
    name: str,
    *,
    tracer_name: str = "agentic_rag",
    attributes: dict[str, Any] | None = None,
) -> Iterator[Span]:
    """Context manager creating a span with safe attribute setting and error recording."""
    tracer = get_tracer(tracer_name)
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for key, value in attributes.items():
                if value is None:
                    continue
                if isinstance(value, (str, bool, int, float)):
                    span.set_attribute(key, value)
                else:
                    span.set_attribute(key, str(value))
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise
