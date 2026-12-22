"""One immutable, compressed record per exact seeded sampling request."""

import gzip
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from tinker_workflows.training.backend import FixedPolicySampler, Rollout, SamplingParams


class RolloutCache:
    def __init__(self, directory: Path, model: str):
        self.directory = directory
        self.model = model

    async def sample(self, sampler: FixedPolicySampler | None, prompt: list[int], params: SamplingParams) -> Rollout:
        if params.seed is None:
            raise ValueError("Cached draws require an explicit seed")
        # Default filters were implicit in the first version of the cache.
        parameters = asdict(params)
        if params.top_p == 1.0 and params.top_k == -1:
            del parameters["top_p"], parameters["top_k"]
        request = dict(model=self.model, prompt=prompt, parameters=parameters)
        key = json.dumps(request, sort_keys=True).encode()
        path = self.directory / (hashlib.sha256(key).hexdigest() + ".json.gz")
        if path.exists():
            with gzip.open(path) as stream:
                record = json.load(stream)
            if json.dumps(record["request"], sort_keys=True).encode() != key:
                raise ValueError(f"Cache request mismatch: {path}")
            return Rollout(**record["rollout"])

        if sampler is None:
            raise FileNotFoundError(f"Missing cached draw: {path}")
        self.directory.mkdir(parents=True, exist_ok=True)
        result = await sampler.sample_one(prompt, params)
        payload = json.dumps(dict(request=request, rollout=asdict(result)), allow_nan=False).encode()
        with NamedTemporaryFile(dir=self.directory, delete=False) as stream:
            stream.write(gzip.compress(payload, compresslevel=3))
        Path(stream.name).replace(path)
        return result
