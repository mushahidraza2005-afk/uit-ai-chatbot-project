"""CLI script to compare UIT AI Companion performance BEFORE vs AFTER optimization."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.db.models import User  # noqa: E402
from app.db.seed import seed_database  # noqa: E402
from app.db.session import SessionLocal, init_db  # noqa: E402
from app.services.document_processor import reindex_all_documents  # noqa: E402
from app.services.optimization_service import run_optimization_comparison  # noqa: E402
from app.services.vector_store import vector_store  # noqa: E402


def main() -> None:
    init_db()
    db = SessionLocal()
    try:
        seed_database(db)
        if vector_store.count() == 0:
            reindex_all_documents(db)
        user = db.query(User).filter(User.role == "student").first() or db.query(User).first()
        assert user is not None, "No seeded user found."
        report = run_optimization_comparison(db, user)
        print("\n=== UIT AI Companion — Optimization Benchmark (Before vs After) ===")
        print("\nBaseline (Unoptimized):")
        print(json.dumps(report["baseline_summary"], indent=2))
        print("\nOptimized (Minimal Routing + Hybrid RAG + Semantic Cache + Prompt Pruning):")
        print(json.dumps(report["optimized_summary"], indent=2))
        print("\nImprovements:")
        print(json.dumps(report["improvements"], indent=2))
    finally:
        db.close()


if __name__ == "__main__":
    main()
