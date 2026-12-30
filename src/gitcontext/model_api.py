import json
import math
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ModelAPI:
    def __init__(self):
        self.base_url = os.getenv("GITCONTEXT_MODEL_URL", "http://localhost:11434/v1").rstrip("/")
        self.api_key = os.getenv("GITCONTEXT_MODEL_API_KEY")
        self.embedding_model = os.getenv("GITCONTEXT_EMBEDDING_MODEL", "nomic-embed-text")
        self.chat_model = os.getenv("GITCONTEXT_CHAT_MODEL", "qwen2.5-coder:3b")

    def post(self, endpoint: str, data: dict):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(f"{self.base_url}/{endpoint}", json.dumps(data).encode(), headers)
        try:
            with urlopen(request, timeout=120) as response:
                return json.load(response)
        except HTTPError as error:
            raise RuntimeError(f"model API returned HTTP {error.code} for {endpoint}; check the model name and credentials") from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"could not reach the model API at {self.base_url}: {error}") from error

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.post("embeddings", {"model": self.embedding_model, "input": texts})
        try:
            items = sorted(response["data"], key=lambda item: item["index"])
            if [item["index"] for item in items] != list(range(len(texts))):
                raise ValueError("embedding indexes do not match inputs")
            vectors = [[float(value) for value in item["embedding"]] for item in items]
            if len({len(vector) for vector in vectors}) != 1 or not all(
                vector and all(math.isfinite(value) for value in vector) and any(vector) for vector in vectors
            ):
                raise ValueError("invalid embedding vectors")
            return vectors
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError("model API returned invalid embeddings") from error

    def complete(self, system: str, data: dict) -> str:
        response = self.post("chat/completions", {
            "model": self.chat_model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
            ],
        })
        try:
            content = response["choices"][0]["message"]["content"]
            if isinstance(content, str) and content.strip():
                return content.strip()
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("model API returned an invalid chat response") from error
        raise RuntimeError("model API returned an empty chat response")
