import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from desk.agent import Decision, DeskAgent, Intent, ReleaseLookup, local_model
from desk.search import E5, RunbookIndex, Team
from desk.store import Conflict, RequestStore

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "desk" / "static"
LOG = logging.getLogger(__name__)
bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class Actor:
    team: Team
    approver: bool


ACTORS = {
    "demo-birch-desk": Actor("birch", False),
    "demo-birch-approver": Actor("birch", True),
    "demo-cedar-desk": Actor("cedar", False),
    "demo-cedar-approver": Actor("cedar", True),
}


def actor(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> Actor:
    identity = ACTORS.get(credentials.credentials) if credentials else None
    if identity is None:
        raise HTTPException(401, "Use one of the local demo accounts.", headers={"WWW-Authenticate": "Bearer"})
    return identity


CurrentActor = Annotated[Actor, Depends(actor)]
EventId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,80}$")]
Message = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=800)]


class Intake(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: EventId
    intent: Intent = "question"
    message: Message


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    approve: bool


@dataclass(frozen=True)
class Runtime:
    agent: DeskAgent
    store: RequestStore


@asynccontextmanager
async def local_runtime():
    model = local_model(os.environ.get("DESK_MODEL_URL", "http://127.0.0.1:8081/v1"))
    state = ROOT / ".local" / "state"
    index = RunbookIndex(state / "qdrant", ROOT / "data" / "runbooks.json", E5(ROOT / ".local" / "models"))
    try:
        with httpx.Client(
            timeout=8, follow_redirects=False,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "knowledge-request-desk"},
        ) as client:
            yield Runtime(DeskAgent(model, index, ReleaseLookup(client)), RequestStore(state / "desk.sqlite3"))
    finally:
        index.close()


def create_app(runtime: Runtime | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if runtime is not None:
            app.state.runtime = runtime
            yield
        else:
            async with local_runtime() as resources:
                app.state.runtime = resources
                yield

    app = FastAPI(title="Knowledge Request Desk", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(
            STATIC / "index.html",
            headers={
                "Content-Security-Policy": "default-src 'self'; base-uri 'none'; frame-ancestors 'none'",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/requests")
    def list_requests(request: Request, current: CurrentActor):
        return request.app.state.runtime.store.list(current.team)

    @app.get("/api/requests/{identifier}")
    def get_request(identifier: str, request: Request, current: CurrentActor):
        item = request.app.state.runtime.store.get(current.team, identifier)
        if item is None:
            raise HTTPException(404, "Request not found.")
        return item

    @app.post("/api/requests")
    def submit(intake: Intake, request: Request, current: CurrentActor):
        resources: Runtime = request.app.state.runtime
        try:
            claim = resources.store.claim(current.team, intake.event_id, intake.message, intake.intent)
        except Conflict as error:
            raise HTTPException(409, str(error)) from error
        item = claim.item
        if claim.lease is not None:
            try:
                result = resources.agent.run(intake.message, current.team, intake.intent)
            except Exception:
                LOG.warning("Intake processing failed for %s", item["id"], exc_info=True)
                result = Decision("failed", "The desk could not process this request. Retry the same event.")
            item = resources.store.complete(item["id"], claim.lease, result)
        response_codes = {"processing": 202, "failed": 503}
        return JSONResponse(item, status_code=response_codes.get(item["status"], 200))

    @app.post("/api/requests/{identifier}/review")
    def review(identifier: str, decision: Review, request: Request, current: CurrentActor):
        if not current.approver:
            raise HTTPException(403, "An approver must review this ticket.")
        try:
            item = request.app.state.runtime.store.review(current.team, identifier, decision.approve)
        except Conflict as error:
            raise HTTPException(409, str(error)) from error
        if item is None:
            raise HTTPException(404, "Request not found.")
        return item

    return app
