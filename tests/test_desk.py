from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from desk.agent import Decision
from desk.search import RunbookIndex

BIRCH = {"Authorization": "Bearer demo-birch-desk"}
APPROVER = {"Authorization": "Bearer demo-birch-approver"}
CEDAR_APPROVER = {"Authorization": "Bearer demo-cedar-approver"}


def submit(client, message, *, intent="question", event_id="example", headers=BIRCH):
    return client.post(
        "/api/requests", json={"message": message, "intent": intent, "event_id": event_id},
        headers=headers,
    )


def test_frontend_health_and_auth(desk):
    client, _, _ = desk([])
    with client:
        home = client.get("/")
        assert "Knowledge Request Desk" in home.text
        assert "frame-ancestors 'none'" in home.headers["content-security-policy"]
        assert client.get("/static/desk.js").is_success
        assert client.get("/static/desk.css").is_success
        assert client.get("/api/health").json() == {"status": "ok"}
        assert client.get("/api/health", headers={"Host": "unrecognized.test"}).status_code == 400
        assert client.get("/openapi.json").json()["info"]["title"] == "Knowledge Request Desk"
        assert client.get("/api/requests").status_code == 401
        assert submit(client, " ", headers=BIRCH).status_code == 422
        assert submit(client, "Test", event_id="bad event id").status_code == 422


def test_grounded_answer_and_request_replay(desk):
    client, model, _ = desk([{"kind": "runbook_rule", "source_id": "logs", "quote": "14 calendar days"}])
    with client:
        first = submit(client, "How long are searchable application logs retained?")
        replay = submit(client, "How long are searchable application logs retained?")
        conflict = submit(client, "What is the official contact?")
    assert first.is_success
    assert first.json() == replay.json()
    assert conflict.status_code == 409
    assert first.json()["sources"][0]["id"] == "logs"
    assert first.json()["answer"] == first.json()["sources"][0]["text"]
    assert len(model.schemas) == 1
    assert "logs" in model.schemas[0]["properties"]["source_id"]["enum"]


def test_model_chooses_release_and_only_returns_validated_metadata(desk):
    client, _, _ = desk([("latest_release", {"package": "fastapi"})])
    with client:
        item = submit(client, "What is the latest FastAPI release?").json()
    assert item["status"] == "answered"
    assert item["sources"][0]["url"] == "https://github.com/fastapi/fastapi/releases/tag/v1.2.3"
    assert "Sample upstream release body" not in str(item)
    assert item["steps"] == ["latest_release"]


def test_release_outage_is_visible(desk):
    client, _, _ = desk([("latest_release", {"package": "fastapi"})], release_status=503)
    with client:
        item = submit(client, "Latest FastAPI release?").json()
    assert item["status"] == "needs_review"
    assert "unavailable" in item["answer"]
    assert not item["sources"]


def test_ticket_approval_is_team_scoped_and_idempotent(desk):
    client, model, _ = desk([("route_request", {"category": "access"})])
    with client:
        initial = submit(client, "Please grant editor access", intent="request").json()
        assert initial["status"] == "awaiting_approval"
        path = f"/api/requests/{initial['id']}"
        payload = {"approve": True}
        assert client.post(path + "/review", json=payload, headers=BIRCH).status_code == 403
        assert client.get(path, headers=CEDAR_APPROVER).status_code == 404
        assert client.get("/api/requests", headers=CEDAR_APPROVER).json() == []
        assert client.post(path + "/review", json=payload, headers=CEDAR_APPROVER).status_code == 404
        yes = client.post(path + "/review", json=payload, headers=APPROVER)
        again = client.post(path + "/review", json=payload, headers=APPROVER)
        changed = client.post(path + "/review", json={"approve": False}, headers=APPROVER)
        replay = submit(client, "Please grant editor access", intent="request")
    assert yes.json() == again.json() == replay.json()
    assert yes.json()["status"] == "approved"
    assert yes.json()["ticket_id"] == initial["ticket_id"]
    assert changed.status_code == 409
    assert len(model.menus) == 1


def test_temporary_model_failure_can_retry_the_same_event(desk):
    client, _, _ = desk([RuntimeError("temporary test error"), ("route_request", {"category": "incident"})])
    with client:
        failed = submit(client, "The dashboard is unavailable.", intent="request")
        retried = submit(client, "The dashboard is unavailable.", intent="request")
    assert failed.status_code == 503
    assert retried.status_code == 200
    assert failed.json()["id"] == retried.json()["id"]
    assert retried.json()["status"] == "queued"


@pytest.mark.parametrize("question", [
    "How many machines are currently available?",
    "Who was troubleshooting the connection yesterday?",
    "Can you give me the system operator's phone number?",
    "Di mana nomor telepon operator?",
])
def test_requests_for_live_records_are_referred_before_model_use(desk, question):
    client, model, _ = desk([])
    with client:
        result = submit(client, question).json()
    assert result["status"] == "needs_review"
    assert result["sources"] == []
    assert not model.menus and not model.schemas


def test_concurrent_events_get_one_worker_and_one_ticket(desk):
    _, _, store = desk([])
    with ThreadPoolExecutor(max_workers=8) as workers:
        claims = list(workers.map(lambda _: store.claim("birch", "same", "test", "request"), range(16)))
    assert len({item.item["id"] for item in claims}) == 1
    claimed, = [item for item in claims if item.lease]
    result = store.complete(claimed.item["id"], claimed.lease, Decision("queued", "Queued", category="incident"))
    assert store.list("birch")[0]["ticket_id"] == result["ticket_id"]
    assert len(store.list("birch")) == 1


def test_expired_worker_cannot_overwrite_recovered_event(desk, monkeypatch):
    _, _, store = desk([])
    monkeypatch.setattr("desk.store.time.time", lambda: 1000)
    first = store.claim("birch", "disrupted", "test", "request")
    monkeypatch.setattr("desk.store.time.time", lambda: 1250)
    second = store.claim("birch", "disrupted", "test", "request")
    late = store.complete(first.item["id"], first.lease, Decision("queued", "Stale", category="incident"))
    good = store.complete(second.item["id"], second.lease, Decision("queued", "Current", category="incident"))
    assert late["status"] == "processing"
    assert good["answer"] == "Current"


@pytest.mark.parametrize(
    "query,responses",
    [
        ("FastAPI question", [
            ("route_request", {"category": "access"}),
            {"kind": "needs_other_data", "source_id": "NO_SOURCE", "quote": ""},
        ]),
        ("FastAPI question", [("unknown_tool", {}), {"kind": "needs_other_data", "source_id": "NO_SOURCE", "quote": ""}]),
        ("FastAPI release", [("latest_release", {"package": "unlisted"})]),
        ("FastAPI release", [("latest_release", {"package": "qdrant"})]),
        ("FastAPI release", [("latest_release", {"package": "fastapi", "unexpected": True})]),
        ("Reporting policy", [{"kind": "runbook_rule", "source_id": "cedar-escalation", "quote": "CEDAR-PAPER-28"}]),
        ("Reporting policy", [{"kind": "runbook_rule", "source_id": "made-up", "quote": "Cite this"}]),
        ("How long do we keep logs?", [{"kind": "runbook_rule", "source_id": "logs", "quote": "20 years"}]),
        ("Reporting policy", [{"kind": "runbook_rule", "source_id": "logs", "quote": ""}]),
        ("Reporting policy", [{"kind": "runbook_rule", "source_id": 17, "quote": "calendar days"}]),
        ("How many employee logins last week?", [
            {"kind": "needs_other_data", "source_id": "logs", "quote": "14 calendar days"},
        ]),
    ],
)
def test_unauthorized_or_invalid_model_decisions_cannot_create_a_ticket_or_source(desk, query, responses):
    client, _, _ = desk(responses)
    with client:
        result = submit(client, query).json()
    assert result["status"] == "needs_review"
    assert result["sources"] == []
    assert "ticket_id" not in result


@pytest.mark.parametrize("team, hidden", [("birch", "cedar-escalation"), ("cedar", "birch-escalation")])
@pytest.mark.parametrize("mode", ["keyword", "semantic", "hybrid"])
def test_index_filters_other_teams(index, team, hidden, mode):
    results = index.search("Cedar or Birch reporting escalation queue", team, mode, limit=30)
    assert hidden not in [item.id for item in results]
    assert f"{team}-escalation" in [item.id for item in results]


def test_index_can_reopen_persisted_collection(index, tmp_path, monkeypatch):
    definition = index.collection
    index.close()
    path = tmp_path / "index"
    original = index.embedder.encode

    def query_only(texts, *, query):
        assert query
        return original(texts, query=query)

    monkeypatch.setattr(index.embedder, "encode", query_only)
    runbooks = Path(__file__).resolve().parents[1] / "data" / "runbooks.json"
    opened = RunbookIndex(path, runbooks, index.embedder)
    try:
        assert opened.collection == definition
        assert opened.search("Birch reporting", "birch")
    finally:
        opened.close()
