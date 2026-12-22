"""SQLite cache of immutable, seeded sampling requests."""

import gzip
import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from tinker_workflows.training.backend import FixedPolicySampler, Rollout, SamplingParams


def _request_json(request: dict) -> str:
    return json.dumps(request, sort_keys=True)


def _request_hash(request_json: str) -> str:
    return hashlib.sha256(request_json.encode()).hexdigest()


class RolloutCache:
    def __init__(self, database: Path, model: str):
        self.database = database
        self.model = model
        database.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS rollouts (
                    request_hash TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    request TEXT NOT NULL,
                    rollout BLOB NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database, timeout=30)

    def _get(self, request_json: str) -> Rollout | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT request, rollout FROM rollouts WHERE request_hash = ?",
                (_request_hash(request_json),),
            ).fetchone()
        if row is None:
            return None
        if row[0] != request_json:
            raise ValueError("Cached request does not match its hash")
        return Rollout(**json.loads(gzip.decompress(row[1])))

    def _store(self, request_json: str, result: Rollout) -> None:
        payload = gzip.compress(json.dumps(asdict(result), allow_nan=False).encode(), compresslevel=3)
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT OR IGNORE INTO rollouts (request_hash, model_id, request, rollout) VALUES (?, ?, ?, ?)",
                (_request_hash(request_json), self.model, request_json, payload),
            )

    async def sample(self, sampler: FixedPolicySampler | None, prompt: list[int], params: SamplingParams) -> Rollout:
        if params.seed is None:
            raise ValueError("Cached draws require an explicit seed")
        request_json = _request_json(dict(model=self.model, prompt=prompt, parameters=asdict(params)))
        cached = self._get(request_json)
        if cached is not None:
            return cached
        if sampler is None:
            raise FileNotFoundError(f"Missing cached draw: {_request_hash(request_json)}")
        result = await sampler.sample_one(prompt, params)
        self._store(request_json, result)
        # A concurrent writer may already have stored this request.
        cached = self._get(request_json)
        assert cached is not None
        return cached


def iter_rollouts(database: Path):
    """Yield cached requests and rollouts from an existing database."""
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for request, rollout in conn.execute("SELECT request, rollout FROM rollouts"):
            yield json.loads(request), Rollout(**json.loads(gzip.decompress(rollout)))
