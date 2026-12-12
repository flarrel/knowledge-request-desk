import hashlib
from collections import deque
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from desk.agent import DeskAgent, ReleaseLookup
from desk.api import Runtime, create_app
from desk.search import RunbookIndex, WORDS
from desk.store import RequestStore

ROOT = Path(__file__).resolve().parents[1]


class TestEmbedder:
    size = 48
    version = "test-words-v1"

    def encode(self, texts, *, query):
        vectors = []
        for text in texts:
            vector = [0.0] * self.size
            for token in WORDS.findall(text.casefold()):
                slot = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big") % self.size
                vector[slot] += 1.0
            vectors.append(vector)
        return vectors


class ScriptedModel:
    def __init__(self, calls):
        self.calls = deque(calls)
        self.menus = []

    def bind_tools(self, tools, *, tool_choice):
        self.menus.append([tool.name for tool in tools])
        return self

    def invoke(self, messages):
        call = self.calls.popleft()
        if isinstance(call, Exception):
            raise call
        return AIMessage(content="", tool_calls=[
            {"id": "simulated-call", "name": call[0], "args": call[1], "type": "tool_call"}
        ])


@pytest.fixture
def index(tmp_path):
    db = RunbookIndex(tmp_path / "index", ROOT / "data" / "runbooks.json", TestEmbedder())
    yield db
    db.close()


@pytest.fixture
def desk(tmp_path, index):
    clients = []
    store = RequestStore(tmp_path / "desk.sqlite3")

    def make(calls, release_status=200):
        def respond(request):
            assert request.method == "GET"
            assert request.url == "https://api.github.com/repos/fastapi/fastapi/releases/latest"
            return httpx.Response(release_status, json={"tag_name": "v1.2.3", "body": "Sample upstream release body"})

        model = ScriptedModel(calls)
        upstream = httpx.Client(transport=httpx.MockTransport(respond))
        clients.append(upstream)
        agent = DeskAgent(model, index, ReleaseLookup(upstream))
        return TestClient(create_app(Runtime(agent, store))), model, store

    yield make
    for client in clients:
        client.close()
