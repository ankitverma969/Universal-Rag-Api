"""Local cross-encoder reranker for multilingual queries and document passages."""

import asyncio
import logging
import math
import re
from typing import Any

from universal_rag.core.errors import EmbeddingError
from universal_rag.schemas.query import RetrievedChunk
from universal_rag.services.retrieval.base import BaseReranker

logger = logging.getLogger(__name__)


class LocalCrossEncoderReranker(BaseReranker):
    """Local, lazy-loaded multilingual cross-encoder reranker (e.g., Qwen/Qwen3-Reranker-0.6B).

    Supports English, Hindi, and Hinglish. In tests and mock mode, uses deterministic
    token-overlap and semantic proxy scoring.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-Reranker-0.6B",
        device: str = "cpu",
        offline: bool = False,
        cache_dir: str | None = None,
        max_candidates: int = 50,
        fallback_to_retrieval: bool = True,
        mock_mode: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.offline = offline
        self.cache_dir = cache_dir
        self.max_candidates = max_candidates
        self.fallback_to_retrieval = fallback_to_retrieval
        self.mock_mode = mock_mode

        self._model: Any = None
        self._tokenizer: Any = None
        self._is_loaded: bool = False

    def load_model(self) -> None:
        """Lazily load the cross-encoder model and tokenizer if not in mock mode."""
        if self._is_loaded:
            return

        if self.mock_mode:
            logger.info("Initializing LocalCrossEncoderReranker in mock/deterministic mode.")
            self._is_loaded = True
            return

        try:
            import torch  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoConfig,
                AutoModelForCausalLM,
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )

            kwargs: dict[str, Any] = {"local_files_only": self.offline}
            if self.cache_dir:
                kwargs["cache_dir"] = self.cache_dir

            logger.info(
                "Loading cross-encoder model '%s' on %s (offline=%s)",
                self.model_id,
                self.device,
                self.offline,
            )
            config = AutoConfig.from_pretrained(self.model_id, **kwargs)
            self._is_causal_lm = any(
                "CausalLM" in arch for arch in getattr(config, "architectures", [])
            )
            padding_side = "left" if self._is_causal_lm else "right"
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, padding_side=padding_side, **kwargs
            )
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token

            if self._is_causal_lm:
                model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
                self._token_true_id = self._tokenizer.convert_tokens_to_ids("yes")
                self._token_false_id = self._tokenizer.convert_tokens_to_ids("no")
            else:
                model = AutoModelForSequenceClassification.from_pretrained(self.model_id, **kwargs)
                if model.config.pad_token_id is None:
                    model.config.pad_token_id = self._tokenizer.pad_token_id

            model_any: Any = model
            self._model = model_any.to(self.device).eval()
            self._torch = torch
            self._is_loaded = True
        except Exception as exc:
            if self.offline:
                logger.error(
                    "Offline loading failed for reranker model '%s': %s",
                    self.model_id,
                    exc,
                )
                raise EmbeddingError(
                    f"Reranker model '{self.model_id}' weights are not available in offline cache: {exc}",
                    details={"model_id": self.model_id, "offline": self.offline, "error": str(exc)},
                ) from exc
            logger.warning(
                "Live transformers/torch could not load reranker '%s': %s. Operating in mock/interface mode.",
                self.model_id,
                exc,
            )
            self.mock_mode = True
            self._is_loaded = True

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        limit: int = 5,
    ) -> list[RetrievedChunk]:
        """Rerank candidate chunks according to cross-encoder score."""
        reranked, _ = await self.rerank_with_status(query, chunks, limit)
        return reranked

    async def rerank_with_status(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        limit: int = 5,
    ) -> tuple[list[RetrievedChunk], bool]:
        """Rerank candidate chunks, returning (reranked_chunks, fallback_used).

        Returns:
            tuple[list[RetrievedChunk], bool]: (sorted_chunks, fallback_used)
        """
        if not chunks:
            return [], False

        # Validate candidate count
        if len(chunks) > self.max_candidates:
            logger.warning(
                "Candidate count %d exceeds max_candidates %d; truncating candidate pool.",
                len(chunks),
                self.max_candidates,
            )
            candidates = chunks[: self.max_candidates]
        else:
            candidates = list(chunks)

        try:
            if not self._is_loaded:
                self.load_model()

            scores = await asyncio.to_thread(
                self._compute_scores, query, [c.content for c in candidates]
            )

            scored_candidates: list[RetrievedChunk] = []
            for chunk, score in zip(candidates, scores, strict=True):
                # Preserve original retrieval score in dense_score if not already set
                dense_score = chunk.dense_score if chunk.dense_score is not None else chunk.score
                sparse_score = chunk.sparse_score

                cloned = chunk.model_copy(
                    update={
                        "score": round(score, 4),
                        "rerank_score": round(score, 4),
                        "dense_score": dense_score,
                        "sparse_score": sparse_score,
                    }
                )
                scored_candidates.append(cloned)

            # Sort descending by rerank score
            scored_candidates.sort(key=lambda c: c.score, reverse=True)

            # Assign new sequential ranks
            for idx, c in enumerate(scored_candidates[:limit], start=1):
                c.rank = idx

            return scored_candidates[:limit], False

        except Exception as exc:
            logger.error("Reranking failed for model '%s': %s", self.model_id, exc)
            if self.fallback_to_retrieval:
                logger.info("Falling back to original retrieval ranking as configured.")
                # Return top `limit` original candidates with rank reset
                fallback_results: list[RetrievedChunk] = []
                for idx, c in enumerate(candidates[:limit], start=1):
                    cloned = c.model_copy(update={"rank": idx})
                    fallback_results.append(cloned)
                return fallback_results, True
            raise

    def _compute_scores(self, query: str, texts: list[str]) -> list[float]:
        """Compute cross-encoder scores for (query, text) pairs."""
        if not texts:
            return []

        # If live transformer model is loaded:
        if self._model is not None and self._tokenizer is not None:
            if getattr(self, "_is_causal_lm", False):
                task_prompt = (
                    "Given a web search query, retrieve relevant passages that answer the query"
                )
                prefix = (
                    "<|im_start|>system\n"
                    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
                    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
                    "<|im_start|>user\n"
                )
                suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                prefix_tokens = self._tokenizer.encode(prefix, add_special_tokens=False)
                suffix_tokens = self._tokenizer.encode(suffix, add_special_tokens=False)

                formatted = [
                    f"<Instruct>: {task_prompt}\n<Query>: {query}\n<Document>: {text}"
                    for text in texts
                ]
                inputs = self._tokenizer(
                    formatted,
                    padding=False,
                    truncation="longest_first",
                    return_attention_mask=False,
                    max_length=512,
                )
                for i, ele in enumerate(inputs["input_ids"]):
                    inputs["input_ids"][i] = prefix_tokens + ele + suffix_tokens
                inputs = self._tokenizer.pad(inputs, padding=True, return_tensors="pt").to(
                    self.device
                )

                with self._torch.no_grad():
                    batch_scores = self._model(**inputs).logits[:, -1, :]
                    true_vector = batch_scores[:, self._token_true_id]
                    false_vector = batch_scores[:, self._token_false_id]
                    stacked = self._torch.stack([false_vector, true_vector], dim=1)
                    log_probs = self._torch.nn.functional.log_softmax(stacked, dim=1)
                    scores = log_probs[:, 1].exp().tolist()
                return [float(s) for s in scores]

            pairs = [[query, text] for text in texts]
            inputs = self._tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            with self._torch.no_grad():
                logits = self._model(**inputs).logits
                if logits.shape[-1] == 1:
                    raw_scores = logits.squeeze(-1).cpu().tolist()
                else:
                    # Multi-class: take positive class logit or softmax
                    raw_scores = (
                        self._torch.nn.functional.softmax(logits, dim=-1)[:, 1].cpu().tolist()
                    )

            if isinstance(raw_scores, float):
                raw_scores = [raw_scores]
            return [float(s) for s in raw_scores]

        # In mock or test mode: deterministic multilingual token-overlap & lexical scoring
        return self._mock_score_pairs(query, texts)

    def _mock_score_pairs(self, query: str, texts: list[str]) -> list[float]:
        """Deterministic lexical + position matching for test environments."""

        def tokenize(t: str) -> list[str]:
            return [w for w in re.findall(r"\w+", t.lower()) if len(w) > 1]

        q_tokens = set(tokenize(query))
        scores: list[float] = []

        for text in texts:
            t_tokens = tokenize(text)
            if not t_tokens or not q_tokens:
                scores.append(0.1)
                continue

            matches = sum(1 for token in t_tokens if token in q_tokens)
            overlap = matches / (len(q_tokens) + math.log(len(t_tokens) + 1))
            # Scale to realistic cross-encoder logit/probability [0.05, 0.99]
            score = 1.0 / (1.0 + math.exp(-3.0 * (overlap - 0.5)))
            scores.append(round(score, 4))

        return scores
