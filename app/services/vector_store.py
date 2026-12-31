"""Vector Store Adapter supporting ChromaDB (primary) and persisted local cosine index fallback."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import get_settings
from app.core.llm import cosine_similarity, llm_service

try:
    import chromadb  # type: ignore
except ImportError:  # pragma: no cover
    chromadb = None  # type: ignore


class VectorStoreService:
    """Unified semantic retrieval service with metadata filtering and hybrid reranking."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.backend = self._init_backend()
        self._local_path = Path(self.settings.LOCAL_VECTOR_PATH)
        self._local_records: List[Dict[str, Any]] = []
        if self.backend == "local":
            self._load_local()

    def _init_backend(self) -> str:
        pref = self.settings.VECTOR_STORE_BACKEND.lower()
        if pref in ("auto", "chroma") and chromadb is not None:
            try:
                Path(self.settings.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
                self._chroma_client = chromadb.PersistentClient(path=self.settings.CHROMA_PERSIST_DIR)
                self._collection = self._chroma_client.get_or_create_collection(
                    name="uit_university_knowledge",
                    metadata={"hnsw:space": "cosine"},
                )
                return "chroma"
            except Exception:
                if pref == "chroma":
                    raise
        return "local"

    def _load_local(self) -> None:
        if self._local_path.exists():
            try:
                data = json.loads(self._local_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    self._local_records = data
            except Exception:
                self._local_records = []

    def _save_local(self) -> None:
        self._local_path.parent.mkdir(parents=True, exist_ok=True)
        self._local_path.write_text(json.dumps(self._local_records, ensure_ascii=False), encoding="utf-8")

    def add_chunks(self, records: List[Dict[str, Any]]) -> None:
        """Upsert chunk records: [{id, text, metadata}]."""
        if not records:
            return
        embeddings = [llm_service.embed(r["text"]) for r in records]

        if self.backend == "chroma":
            ids = [r["id"] for r in records]
            docs = [r["text"] for r in records]
            metas = [self._sanitize_meta(r["metadata"]) for r in records]
            self._collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
            return

        by_id = {rec["id"]: rec for rec in self._local_records}
        for r, emb in zip(records, embeddings):
            by_id[r["id"]] = {
                "id": r["id"],
                "text": r["text"],
                "metadata": r["metadata"],
                "embedding": emb,
            }
        self._local_records = list(by_id.values())
        self._save_local()

    def delete_document(self, document_id: int) -> None:
        if self.backend == "chroma":
            try:
                self._collection.delete(where={"document_id": int(document_id)})
            except Exception:
                pass
            return
        self._local_records = [
            r for r in self._local_records if int(r.get("metadata", {}).get("document_id", -1)) != int(document_id)
        ]
        self._save_local()

    def count(self) -> int:
        if self.backend == "chroma":
            try:
                return int(self._collection.count())
            except Exception:
                return 0
        return len(self._local_records)

    def _sanitize_meta(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        clean: Dict[str, Any] = {}
        for k, v in meta.items():
            if v is None:
                continue
            if isinstance(v, (str, int, float, bool)):
                clean[k] = v
            else:
                clean[k] = str(v)
        return clean

    def _keyword_overlap(self, query: str, text: str) -> float:
        q_tokens = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2}
        if not q_tokens:
            return 0.0
        t_tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        overlap = q_tokens & t_tokens
        return len(overlap) / max(len(q_tokens), 1)

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0,
        optimized: bool = True,
        allowed_access: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Hybrid vector + keyword retrieval with access control & optional deduplication."""
        q_emb = llm_service.embed(query)
        candidates: List[Dict[str, Any]] = []

        if self.backend == "chroma":
            total_docs = self.count()
            if total_docs == 0:
                return []
            where: Optional[Dict[str, Any]] = None
            if filters:
                valid = {k: v for k, v in filters.items() if v is not None and v != ""}
                if len(valid) == 1:
                    where = valid
                elif len(valid) > 1:
                    where = {"$and": [{k: v} for k, v in valid.items()]}
            res = self._collection.query(
                query_embeddings=[q_emb],
                n_results=min(max(top_k * 3, 10), total_docs),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
            docs = (res.get("documents") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]
            ids = (res.get("ids") or [[]])[0]
            for cid, doc, meta, dist in zip(ids, docs, metas, dists):
                vec_score = max(0.0, 1.0 - float(dist))
                candidates.append({"id": cid, "text": doc, "metadata": meta or {}, "vec_score": vec_score})
        else:
            for rec in self._local_records:
                meta = rec.get("metadata") or {}
                if filters:
                    skip = False
                    for fk, fv in filters.items():
                        if fv is None or fv == "":
                            continue
                        if str(meta.get(fk, "")).lower() != str(fv).lower():
                            skip = True
                            break
                    if skip:
                        continue
                vec_score = max(0.0, cosine_similarity(q_emb, rec.get("embedding") or []))
                candidates.append({"id": rec["id"], "text": rec["text"], "metadata": meta, "vec_score": vec_score})

        results: List[Dict[str, Any]] = []
        for c in candidates:
            meta = c["metadata"]
            if allowed_access and meta.get("access_level", "public") not in allowed_access:
                continue
            kw_score = self._keyword_overlap(query, c["text"] + " " + str(meta.get("doc_title", "")))
            if optimized:
                # Hybrid weighting: semantic vector + exact domain term boost
                score = 0.58 * c["vec_score"] + 0.42 * kw_score
            else:
                score = c["vec_score"]
            if score < min_score and not (optimized and kw_score >= 0.45):
                continue
            results.append(
                {
                    "id": c["id"],
                    "text": c["text"],
                    "metadata": meta,
                    "score": round(float(score), 4),
                    "vector_score": round(float(c["vec_score"]), 4),
                    "keyword_score": round(float(kw_score), 4),
                }
            )

        results.sort(key=lambda x: x["score"], reverse=True)

        if optimized:
            # Lightweight MMR-style deduplication to prevent returning near-duplicate chunks
            deduped: List[Dict[str, Any]] = []
            seen_sigs = set()
            for r in results:
                sig = (r["metadata"].get("document_id"), r["metadata"].get("page_number"), r["text"][:80].lower())
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                deduped.append(r)
                if len(deduped) >= top_k:
                    break
            return deduped

        return results[:top_k]


vector_store = VectorStoreService()
