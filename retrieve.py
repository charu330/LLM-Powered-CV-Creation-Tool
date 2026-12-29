"""LlamaIndex retrieval: which of the candidate's OWN facts best evidence each requirement of the job?

Every summary sentence / bullet becomes a LlamaIndex TextNode in a VectorStoreIndex; every job requirement is run as a
query through the index's retriever. A fact's relevance is its best similarity to any requirement. Retrieval only ranks
and selects (bullet order, summary order, what is dropped to fit one page, the evidence table in the changes file). It
never writes text, so it cannot invent anything. If LlamaIndex or the embedding model is unavailable, callers fall back to
the job-word overlap and say so."""
import hashlib
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import config

_WORD = re.compile(r"[a-z0-9+#]+")


def _bow_vector(text: str, dim: int = 256) -> List[float]:
    """Offline embedding: hashed, normalised bag of word stems (dim 256)."""
    v = [0.0] * dim
    for w in _WORD.findall(text.lower()):
        if len(w) > 2:
            v[int(hashlib.md5(w[:6].encode()).hexdigest(), 16) % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def make_embedding(name: str, host: str):
    """`bow` = offline hashed bag-of-words (no model needed); anything else is an Ollama embedding model."""
    if name == "bow":
        from llama_index.core.base.embeddings.base import BaseEmbedding

        class BagOfWordsEmbedding(BaseEmbedding):
            """LlamaIndex embedding model that needs no download (for --embed-model bow)."""
            def _get_query_embedding(self, query: str) -> List[float]:
                """Embed a query with the offline bag-of-words vector."""
                return _bow_vector(query)

            def _get_text_embedding(self, text: str) -> List[float]:
                """Embed a document with the offline bag-of-words vector."""
                return _bow_vector(text)

            async def _aget_query_embedding(self, query: str) -> List[float]:
                return _bow_vector(query)

        return BagOfWordsEmbedding(model_name="bag-of-words")
    from llama_index.embeddings.ollama import OllamaEmbedding
    return OllamaEmbedding(model_name=name, base_url=host, query_instruction="search_query: ",
                           text_instruction="search_document: ")


def _cos(a: List[float], b: List[float]) -> float:
    """Cosine similarity of two vectors."""
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def requirements(jd: Dict[str, Any], cap: int = 24) -> List[str]:
    """The job's responsibilities and skills as a de-duplicated list of retrieval queries."""
    seen, out = set(), []
    for r in (jd.get("responsibilities", []) + jd.get("required_skills", []) + jd.get("preferred_skills", [])):
        r = str(r).strip()
        if r and r.lower() not in seen:
            seen.add(r.lower())
            out.append(r)
    return out[:cap]


class Retrieval:
    """LlamaIndex index over the candidate's own lines plus the job requirements used as queries."""
    def __init__(self, embed_model, jd: Dict[str, Any]):
        self.embed = embed_model
        self.queries = requirements(jd)
        if not self.queries:
            raise ValueError("job description has no requirements to retrieve for")
        self.qvecs = [self.embed.get_query_embedding(q) for q in self.queries]
        self.index = None
        self.nodes: List[Tuple[str, str]] = []                      # (text, where)
        self.best: Dict[str, Tuple[float, str]] = {}                # text -> (similarity, closest requirement)
        self.evidence: Dict[str, List[Tuple[float, str, str]]] = {}   # requirement -> [(sim, text, where)] top 3

    def index_facts(self, facts: List[Tuple[str, str]]) -> None:
        """facts = [(text, where)], one per summary sentence / bullet. Builds the VectorStoreIndex and runs every
        requirement through its retriever."""
        from llama_index.core import VectorStoreIndex
        from llama_index.core.schema import TextNode
        facts = [(t, w) for t, w in facts if t and t.strip()]
        if not facts:                                               # nothing to index (empty CV): keep scores empty
            self.nodes, self.best, self.evidence = [], {}, {}
            return
        self.nodes = facts
        nodes = [TextNode(text=t, metadata={"where": w}) for t, w in facts]
        self.index = VectorStoreIndex(nodes, embed_model=self.embed, show_progress=False)
        retriever = self.index.as_retriever(similarity_top_k=len(nodes))
        self.best, self.evidence = {}, {}
        for q in self.queries:
            hits = retriever.retrieve(q)
            self.evidence[q] = [(float(h.score or 0.0), h.node.get_content(), h.node.metadata.get("where", ""))
                                for h in hits[:3]]
            for h in hits:
                s, text = float(h.score or 0.0), h.node.get_content()
                if text not in self.best or s > self.best[text][0]:
                    self.best[text] = (s, q)

    def score(self, text: str) -> Tuple[float, str]:
        """(similarity of the best-matching requirement, that requirement). Texts that were not indexed (for example a
        bullet edited later in review mode) are embedded and compared directly with the same metric."""
        if text in self.best:
            return self.best[text]
        try:
            v = self.embed.get_text_embedding(text)
        except Exception:
            return 0.0, ""
        sims = [_cos(v, qv) for qv in self.qvecs]
        i = max(range(len(sims)), key=lambda k: sims[k])
        self.best[text] = (sims[i], self.queries[i])
        return self.best[text]


def build(embed_name: str, host: str, jd: Dict[str, Any]) -> Tuple[Optional[Retrieval], str]:
    """(retrieval, note). retrieval is None when LlamaIndex or the embedding model cannot be used."""
    try:
        r = Retrieval(make_embedding(embed_name, host), jd)
        return r, "LlamaIndex + %s" % embed_name
    except Exception as exc:                                        # missing package, model not pulled, Ollama down
        return None, "retrieval off (%s: %s)" % (type(exc).__name__, str(exc)[:80])
