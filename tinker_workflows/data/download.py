"""Read small public benchmark files and verify the exact experimental snapshot."""

from hashlib import sha256
from urllib.request import urlopen


def read_verified(url: str, digest: str) -> str:
    with urlopen(url, timeout=30) as response:
        data = response.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Benchmark checksum mismatch for {url}")
    return data.decode("utf-8")
