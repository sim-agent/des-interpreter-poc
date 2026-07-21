"""Phoenix tracing helpers."""

from phoenix.otel import register


def get_phoenix_tracer(project_name: str = "des-interpreter-llm"):
    """Create a Phoenix/OpenTelemetry tracer provider for evaluation spans."""

    provider = register(
        project_name=project_name,
        endpoint="http://localhost:6006/v1/traces",
        batch=True,
        auto_instrument=False,
        set_global_tracer_provider=False,
    )
    return provider, provider.get_tracer(__name__)
