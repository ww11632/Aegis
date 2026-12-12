"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from aegis.agents.faq import FAQAgent
from aegis.agents.recommendation import RecommendationAgent
from aegis.agents.supervisor import Supervisor
from aegis.api.routes import router
from aegis.config import settings
from aegis.harness.permissions import ApprovalStore
from aegis.llm import LLMClient, build_llm_client
from aegis.memory.session import InMemorySessionStore, PgSessionStore, SessionStore
from aegis.rag.embeddings import build_embedder
from aegis.rag.retriever import Retriever
from aegis.rag.vector_store import PgVectorStore
from aegis.tools.mcp_client import ProductCatalogClient
from aegis.verify import Policy, find_conflicts, load_policy

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class Runtime:
    """Resources owned by the application for its lifetime."""

    supervisor: Supervisor
    llm: LLMClient
    sessions: SessionStore
    approvals: ApprovalStore
    store: PgVectorStore | None = None
    policy: Policy | None = None
    catalog: ProductCatalogClient | None = None
    session_store_pg: PgSessionStore | None = None

    async def aclose(self) -> None:
        if self.catalog is not None:
            await self.catalog.close()
        if self.store is not None:
            await self.store.close()
        if self.session_store_pg is not None:
            await self.session_store_pg.close()


async def build_runtime() -> Runtime:
    """Wire up the agent graph and its backing resources.

    A missing database or catalog server degrades the affected agent rather than
    failing startup: the trace records that the answer was ungrounded, which is more
    useful in development than a service that refuses to boot.
    """
    llm = build_llm_client()

    retriever = None
    store = None
    try:
        embedder = build_embedder()
        store = await PgVectorStore.connect(dim=embedder.dim)
        await store.setup()
        indexed = await store.count()
        retriever = Retriever(embedder, store)
        logger.info("RAG ready — %d chunks indexed, embedder=%s", indexed, embedder.name)
        if indexed == 0:
            logger.warning("Knowledge base is empty — run: python -m aegis.rag.ingest")
    except Exception:
        logger.exception("RAG unavailable — FAQ answers will not be grounded")
        if store is not None:
            await store.close()
            store = None

    # Session memory degrades the same way retrieval does: without a database the service
    # still answers, it just forgets between restarts.
    sessions: SessionStore = InMemorySessionStore()
    session_store_pg: PgSessionStore | None = None
    try:
        session_store_pg = await PgSessionStore.connect()
        await session_store_pg.setup()
        sessions = session_store_pg
        logger.info("Session memory ready — PostgreSQL")
    except Exception:
        logger.exception("Session memory unavailable — falling back to in-process memory")
        session_store_pg = None

    catalog: ProductCatalogClient | None = ProductCatalogClient()
    try:
        await catalog.start()
        logger.info("MCP catalog ready — %s", catalog.server_info)
    except Exception:
        logger.exception("MCP catalog unavailable — recommendations will not use the catalog")
        catalog = None

    policy = load_eligibility_policy()

    supervisor = Supervisor(
        llm,
        {
            "faq": FAQAgent(llm, retriever=retriever),
            "recommendation": RecommendationAgent(llm, catalog=catalog, policy=policy),
        },
    )
    return Runtime(
        supervisor=supervisor,
        llm=llm,
        sessions=sessions,
        approvals=ApprovalStore(),
        store=store,
        policy=policy,
        catalog=catalog,
        session_store_pg=session_store_pg,
    )


def load_eligibility_policy() -> Policy | None:
    """Load the policy and statically check it before it gates a single request.

    A malformed policy stops startup: recommending without the gate someone configured is
    worse than not starting. Findings (an unreachable product, a dead rule) are logged,
    not fatal — the gate still fails closed for whatever they affect.
    """
    if not settings.eligibility_policy:
        logger.warning("No eligibility policy configured — recommendations are not verified")
        return None
    policy = load_policy(settings.eligibility_policy)
    findings = find_conflicts(policy)
    for finding in findings:
        log = logger.error if finding.severity == "error" else logger.warning
        log("Eligibility policy %s: %s", policy.label, finding.message)
    logger.info(
        "Eligibility policy ready — %s, %d product(s), %d finding(s)",
        policy.label, len(policy.products), len(findings),
    )
    return policy


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle hooks."""
    logger.info(
        "Aegis starting up — provider=%s model=%s", settings.llm_provider, settings.gemini_model
    )
    runtime = await build_runtime()
    app.state.runtime = runtime
    app.state.supervisor = runtime.supervisor
    app.state.llm = runtime.llm
    app.state.sessions = runtime.sessions
    app.state.approvals = runtime.approvals
    app.state.policy = runtime.policy
    yield
    logger.info("Aegis shutting down")
    await runtime.aclose()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Multi-agent GenAI system with RAG, MCP tools, and semantic guardrails.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
