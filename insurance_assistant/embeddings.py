"""Cloudflare Workers AI Embeddings wrapper implementing LangChain's Embeddings interface."""

import httpx
from langchain_core.embeddings import Embeddings
from insurance_assistant import config
from insurance_assistant.logger import get_logger

logger = get_logger(__name__)


class CloudflareWorkersAIEmbeddings(Embeddings):
    """LangChain-compatible embedding client backed by Cloudflare Workers AI."""

    def __init__(
        self,
        account_id: str | None = None,
        api_token: str | None = None,
        model_name: str | None = None,
        batch_size: int = 32,
        timeout: float = 30.0,
    ):
        self.account_id = account_id or config.CLOUDFLARE_ACCOUNT_ID
        self.api_token = api_token or config.CLOUDFLARE_API_TOKEN
        self.model_name = model_name or config.embedding_model_name
        self.batch_size = batch_size
        self.timeout = timeout
        self.url = (
            f"https://api.cloudflare.com/client/v4/accounts/"
            f"{self.account_id}/ai/run/{self.model_name}"
        )

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Send a single batch of texts to Cloudflare Workers AI and return embedding vectors."""
        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }
        response = httpx.post(
            self.url,
            headers=headers,
            json={"text": texts},
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Cloudflare Workers AI embedding failed ({response.status_code}): {response.text}"
            )
        payload = response.json()
        vectors = payload.get("result", {}).get("data")
        if not payload.get("success", False) or not isinstance(vectors, list):
            raise RuntimeError(f"Unexpected Cloudflare embedding response: {payload}")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents in batches."""
        if not texts:
            return []
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            all_vectors.extend(self._embed_batch(batch))
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        vectors = self._embed_batch([text])
        return vectors[0]


def get_embedding_model() -> Embeddings:
    """Return the configured Cloudflare Workers AI embedding model."""
    logger.info("Initializing embedding model: %s", config.embedding_model_name)
    return CloudflareWorkersAIEmbeddings()
