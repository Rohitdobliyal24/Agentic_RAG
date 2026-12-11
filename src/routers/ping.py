from fastapi import APIRouter
from sqlalchemy import text

from ..dependencies import CacheDep, DatabaseDep, LangfuseDep, OpenSearchDep, SettingsDep
from ..schemas.api.health import HealthResponse, ServiceStatus
from ..services.openai_llm.client import OpenAILLMClient

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(
    settings: SettingsDep,
    database: DatabaseDep,
    opensearch_client: OpenSearchDep,
    cache_client: CacheDep,
    langfuse_tracer: LangfuseDep,
) -> HealthResponse:
    """Comprehensive health check endpoint for monitoring and load balancer probes.

    :returns: Service health status with version and connectivity checks
    :rtype: HealthResponse
    """
    services = {}
    overall_status = "ok"

    def _check_service(name: str, check_func, *args, **kwargs):
        """Helper to standardize service health checks."""
        try:
            if kwargs.get("is_async"):
                return check_func(*args)
            result = check_func(*args)
            services[name] = result
            if result.status != "healthy":
                nonlocal overall_status
                overall_status = "degraded"
        except Exception as e:
            services[name] = ServiceStatus(status="unhealthy", message=str(e))
            overall_status = "degraded"

    # Database check
    def _check_database():
        with database.get_session() as session:
            session.execute(text("SELECT 1"))
        return ServiceStatus(status="healthy", message="Connected successfully")

    # OpenSearch check
    def _check_opensearch():
        if not opensearch_client.health_check():
            return ServiceStatus(status="unhealthy", message="Not responding")
        stats = opensearch_client.get_index_stats()
        return ServiceStatus(
            status="healthy",
            message=f"Index '{stats.get('index_name', 'unknown')}' with {stats.get('document_count', 0)} documents",
        )

    def _check_redis():
        if cache_client is None:
            return ServiceStatus(status="unhealthy", message="Cache client is not initialized")
        if not cache_client.redis.ping():
            return ServiceStatus(status="unhealthy", message="Redis PING returned false")
        return ServiceStatus(status="healthy", message="Connected successfully")

    # Run synchronous checks
    _check_service("database", _check_database)
    _check_service("opensearch", _check_opensearch)
    _check_service("redis", _check_redis)

    if langfuse_tracer is not None and langfuse_tracer.client is not None:
        services["langfuse"] = ServiceStatus(status="enabled", message="Tracing client initialized")
    else:
        services["langfuse"] = ServiceStatus(
            status="disabled",
            message="Tracing client is not initialized (credentials may be missing or initialization failed)",
        )

    # OpenAI API health check llm_client.health_check()
    try:
        llm_client = OpenAILLMClient(settings)
        openai_health = await llm_client.health_check()
        services["openai"] = ServiceStatus(status=openai_health["status"], message=openai_health["message"])
        if openai_health["status"] != "healthy":
            overall_status = "degraded"
    except Exception as e:
        services["openai"] = ServiceStatus(status="unhealthy", message=str(e))
        overall_status = "degraded"

    return HealthResponse(
        status=overall_status,
        version=settings.app_version,
        environment=settings.environment,
        service_name=settings.service_name,
        services=services,
    )
