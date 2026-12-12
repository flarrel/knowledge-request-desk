import hashlib
import json
import math
import re
import threading
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import onnxruntime as ort
from qdrant_client import QdrantClient, models
from tokenizers import Tokenizer

Team = Literal["birch", "cedar"]
SearchMode = Literal["keyword", "semantic", "hybrid"]
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
COLLECTION_PREFIX = "runbooks_"


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    team: str
    text: str

    def searchable_text(self) -> str:
        return f"{self.title}. {self.text}"


class Embedder(Protocol):
    size: int
    version: str

    def encode(self, texts: list[str], *, query: bool) -> list[list[float]]: ...


class E5:
    size = 384
    version = "multilingual-e5-small-int8-47e7f55"

    def __init__(self, model_dir: Path):
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_dir / "e5.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {item.name for item in self.session.get_inputs()}

    def encode(self, texts: list[str], *, query: bool) -> list[list[float]]:
        prefix = "query: " if query else "passage: "
        tokens = self.tokenizer.encode_batch([prefix + text for text in texts])
        mask = np.asarray([token.attention_mask for token in tokens], dtype=np.int64)
        inputs = {
            "attention_mask": mask,
            "input_ids": np.asarray([token.ids for token in tokens], dtype=np.int64),
            "token_type_ids": np.asarray([token.type_ids for token in tokens], dtype=np.int64),
        }
        output = self.session.run(None, {k: v for k, v in inputs.items() if k in self.input_names})[0]
        vectors = (output * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return (vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)).tolist()


def load_runbooks(path: Path) -> list[Passage]:
    records = json.loads(path.read_text(encoding="utf-8"))
    passages = [Passage(**record) for record in records]
    if not passages or len({item.id for item in passages}) != len(passages):
        raise ValueError("Runbooks must have unique IDs and contain at least one passage.")
    if any(item.team not in {"shared", "birch", "cedar"} for item in passages):
        raise ValueError("Unknown runbook team.")
    return passages


def keyword_scores(question: str, passages: list[Passage]) -> list[str]:
    terms = set(WORDS.findall(question.casefold()))
    documents = [Counter(WORDS.findall(item.searchable_text().casefold())) for item in passages]
    lengths = [sum(document.values()) for document in documents]
    average = sum(lengths) / len(lengths)
    weights = {}
    for term in terms:
        frequency = sum(term in document for document in documents)
        weights[term] = math.log1p((len(documents) - frequency + 0.5) / (frequency + 0.5))

    scores = []
    for item, document, length in zip(passages, documents, lengths, strict=True):
        denominator = 1.2 * (0.25 + 0.75 * length / average)
        score = sum(
            weights[term] * document[term] * 2.2 / (document[term] + denominator)
            for term in terms
            if term in document
        )
        if score:
            scores.append((score, item.id))
    return [item for _, item in sorted(scores, key=lambda pair: (-pair[0], pair[1]))]


class RunbookIndex:
    def __init__(self, path: Path, runbooks: Path, embedder: Embedder):
        self.embedder = embedder
        self.passages = {item.id: item for item in load_runbooks(runbooks)}
        self.lock = threading.Lock()
        digest = hashlib.sha256(runbooks.read_bytes() + embedder.version.encode()).hexdigest()[:16]
        self.collection = COLLECTION_PREFIX + digest
        path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(path))
        try:
            self._sync()
        except Exception:
            self.close()
            raise

    def _sync(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=self.embedder.size, distance=models.Distance.COSINE),
            )
        if self.client.count(self.collection, exact=True).count != len(self.passages):
            passages = list(self.passages.values())
            vectors = self.embedder.encode([item.searchable_text() for item in passages], query=False)
            self.client.upsert(
                self.collection,
                [
                    models.PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"desk:runbook:{item.id}")),
                        vector=vector,
                        payload={"source": item.id, "team": item.team},
                    )
                    for item, vector in zip(passages, vectors, strict=True)
                ],
            )
        for collection in self.client.get_collections().collections:
            if collection.name.startswith(COLLECTION_PREFIX) and collection.name != self.collection:
                self.client.delete_collection(collection.name)

    def search(
        self, question: str, team: Team, mode: SearchMode = "hybrid", limit: int = 5
    ) -> list[Passage]:
        visible = [item for item in self.passages.values() if item.team in ("shared", team)]
        if mode == "keyword":
            return [self.passages[item] for item in keyword_scores(question, visible)[:limit]]
        matches = self.semantic_matches(question, team, max(10, limit))
        if mode == "semantic":
            return [passage for passage, _ in matches[:limit]]
        dense = [passage.id for passage, _ in matches]

        # Reciprocal rank fusion compares the two rankings without treating scores as comparable.
        fused: Counter[str] = Counter()
        for ranking, weight in ((dense, 2.0), (keyword_scores(question, visible)[:10], 1.0)):
            for rank, item in enumerate(ranking, start=1):
                fused[item] += weight / (10 + rank)
        return [self.passages[item] for item, _ in fused.most_common(limit)]

    def semantic_matches(
        self, question: str, team: Team, limit: int = 5
    ) -> list[tuple[Passage, float]]:
        with self.lock:
            vector = self.embedder.encode([question], query=True)[0]
            results = self.client.query_points(
                self.collection,
                query=vector,
                query_filter=models.Filter(
                    must=[models.FieldCondition(key="team", match=models.MatchAny(any=["shared", team]))]
                ),
                limit=limit,
                with_payload=True,
            ).points
        return [
            (self.passages[str(point.payload["source"])], point.score)
            for point in results if point.payload
        ]

    def close(self) -> None:
        self.client.close()
