"""FER research comprehension system.

Modules:
    cache       — sha256-keyed disk cache for API calls
    llm_client  — cached model client (hosted provider or local)
    pdf_parser  — PDF -> sections + tables
    extractor   — schema-locked fact extraction with self-consistency
    embeddings  — local sentence-transformer index over sections
    citation_graph — in-corpus reference graph
    schema      — SQLite schema for facts.db
    router      — question -> tier classifier
    composer    — final answer assembly
    judge       — automated per-tier rubric scoring
    qa          — end-to-end pipeline
    solvers/    — one module per question tier
"""
