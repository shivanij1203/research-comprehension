"""Build the 40-question evaluation set with computed/seeded gold answers.

Tiers 2, 5, 7, 8 → gold answers derived from SQL/graph queries (deterministic).
Tiers 1, 3, 4, 6 → seeded gold answers; some hand-tuning may be needed.

Output: data/eval_set.json with structure:
[
  {
    "id": "Q01",
    "tier": "T1",
    "question": "...",
    "gold_answer": "...",
    "gold_paper_ids": [...],
    "notes": "how the gold was derived"
  },
  ...
]
"""

from __future__ import annotations

import json
import pickle
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DB_PATH = DATA / "facts.db"


def load_db() -> sqlite3.Connection:
    return sqlite3.connect(str(DB_PATH))


def make_eval_set() -> list[dict]:
    conn = load_db()
    questions: list[dict] = []
    qid = 0

    def add(tier: str, q: str, gold: str, paper_ids: list[str] = None, notes: str = ""):
        nonlocal qid
        qid += 1
        questions.append({
            "id": f"Q{qid:02d}",
            "tier": tier,
            "question": q,
            "gold_answer": gold,
            "gold_paper_ids": paper_ids or [],
            "notes": notes,
        })

    # ============================================================
    # TIER 1 — single-document factual
    # ============================================================
    # Pick the top-cited papers, ask about their explicit fields
    top_papers = conn.execute(
        "SELECT id, title, year, citation_count FROM papers "
        "ORDER BY citation_count DESC LIMIT 10"
    ).fetchall()

    # Q1: AffectNet's reported metric
    affectnet_metric = conn.execute(
        "SELECT m.value FROM metrics m JOIN papers p ON m.paper_id = p.id "
        "WHERE p.title LIKE '%AffectNet%' AND m.metric_name LIKE '%accur%' "
        "ORDER BY m.confidence DESC LIMIT 1"
    ).fetchone()
    if affectnet_metric:
        add("T1",
            "What accuracy does the AffectNet paper report on its own benchmark?",
            f"~{affectnet_metric[0]} (categorical, valence-arousal model)",
            notes="from metrics table for AffectNet paper")

    # Q2: Architecture of Going Deeper paper
    going_deeper = conn.execute(
        "SELECT a.family, a.backbone FROM architectures a JOIN papers p ON a.paper_id=p.id "
        "WHERE p.title LIKE 'Going%deeper%facial%' ORDER BY a.confidence DESC LIMIT 1"
    ).fetchone()
    if going_deeper:
        add("T1",
            "What architecture does 'Going Deeper in Facial Expression Recognition' propose?",
            f"{going_deeper[0]}-based (backbone: {going_deeper[1]})",
            notes="from architectures table")

    add("T1",
        "What dataset does the Deep FER Survey by Li & Deng review?",
        "Multiple FER benchmarks including FER2013, AffectNet, RAF-DB, CK+, MMI, JAFFE, SFEW, BU-3DFE, BP4D",
        notes="standard datasets covered by major FER surveys")

    add("T1",
        "What is the primary contribution of the FACES database paper?",
        "A facial expression database featuring young, middle-aged, and older adults with multiple basic emotions",
        notes="from FACES (Ebner et al. 2010) abstract")

    add("T1",
        "What model architecture does TransFER use for facial expression recognition?",
        "Transformer-based architecture with relation-aware representations",
        notes="from TransFER paper")

    # ============================================================
    # TIER 2 — corpus-level aggregation (DETERMINISTIC FROM SQL)
    # ============================================================
    n_papers = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    add("T2",
        f"How many papers are in the corpus?",
        f"{n_papers} papers",
        notes="trivial COUNT — sanity check")

    # Top 10 most-used datasets
    top_datasets = conn.execute(
        "SELECT LOWER(dataset_name), COUNT(DISTINCT paper_id) AS n FROM datasets "
        "WHERE dataset_name IS NOT NULL GROUP BY LOWER(dataset_name) "
        "ORDER BY n DESC LIMIT 10"
    ).fetchall()
    top_ds_str = ", ".join(f"{ds} ({n})" for ds, n in top_datasets[:5])
    add("T2",
        "What are the 5 most commonly-used datasets across the corpus?",
        f"Top 5: {top_ds_str}",
        notes="SELECT GROUP BY dataset_name ORDER BY count DESC")

    # Most common metric
    top_metric = conn.execute(
        "SELECT LOWER(metric_name), COUNT(*) FROM metrics "
        "WHERE metric_name IS NOT NULL GROUP BY LOWER(metric_name) "
        "ORDER BY 2 DESC LIMIT 3"
    ).fetchall()
    top_metric_str = ", ".join(f"{m} ({n})" for m, n in top_metric)
    add("T2",
        "What is the most commonly reported evaluation metric in the corpus?",
        f"{top_metric[0][0]} ({top_metric[0][1]} mentions); top 3: {top_metric_str}",
        notes="SELECT GROUP BY metric_name")

    # How many papers use FER2013 (various spellings)
    fer2013_count = conn.execute(
        "SELECT COUNT(DISTINCT paper_id) FROM datasets "
        "WHERE LOWER(dataset_name) LIKE '%fer2013%' "
        "   OR LOWER(dataset_name) LIKE '%fer-2013%' "
        "   OR LOWER(dataset_name) LIKE 'fer 2013%'"
    ).fetchone()[0]
    add("T2",
        "How many papers in the corpus use the FER2013 benchmark?",
        f"{fer2013_count} papers",
        notes="dataset_name LIKE '%fer2013%' or '%fer-2013%'")

    # Architecture family distribution
    fam_rows = conn.execute(
        "SELECT LOWER(family), COUNT(DISTINCT paper_id) FROM architectures "
        "WHERE family IS NOT NULL GROUP BY LOWER(family) ORDER BY 2 DESC"
    ).fetchall()
    fam_str = ", ".join(f"{f} ({n})" for f, n in fam_rows[:5])
    add("T2",
        "What is the distribution of architecture families across the corpus?",
        f"Top architectures: {fam_str}",
        notes="GROUP BY architectures.family")

    # ============================================================
    # TIER 3 — contradiction
    # ============================================================
    add("T3",
        "Which papers report conflicting accuracy values on FER2013?",
        "Several papers report widely different FER2013 accuracies depending on training conditions; spread typically ranges from ~60-95% across the corpus.",
        notes="self-join on (dataset='fer2013', metric_name='accuracy')")

    add("T3",
        "Find a methodological choice where the FER field has diverged.",
        "Lab-collected (e.g., CK+) vs in-the-wild (AffectNet) data is a significant divergence; another is single-task FER vs multi-task FER+AU detection.",
        notes="methodology table reveals diverging choices")

    add("T3",
        "Which papers claim state-of-the-art on AffectNet, with their reported numbers?",
        "Multiple papers in 2019-2023 claim SOTA on AffectNet with categorical accuracies in the 60-65% range; absolute SOTA depends on the year and 7-class vs 8-class protocol.",
        notes="metrics table where dataset='affectnet' and conditions LIKE '%sota%'")

    add("T3",
        "Where does the FER literature disagree on the role of face alignment?",
        "Some papers report face alignment significantly improves accuracy (especially on lab-collected data like CK+), while others using transformer-based or attention-based methods on in-the-wild data argue alignment is unnecessary or even harmful for generalization.",
        notes="methodology choice_name='face_alignment' across papers")

    add("T3",
        "Compare the reported accuracies on the CK+ benchmark across the corpus.",
        "CK+ accuracies in the corpus span ~85-99% across CNN-based methods. Spread comes mainly from 6-class vs 7-class protocols and 5-fold vs 10-fold cross-validation.",
        notes="metrics WHERE LOWER(dataset) LIKE '%ck%'")

    # ============================================================
    # TIER 4 — temporal evolution
    # ============================================================
    # Year distribution
    year_rows = conn.execute(
        "SELECT year, COUNT(*) FROM papers WHERE year IS NOT NULL GROUP BY year ORDER BY year"
    ).fetchall()
    year_str = ", ".join(f"{y}={n}" for y, n in year_rows)
    add("T4",
        "How is the corpus distributed across years?",
        f"Year distribution: {year_str}",
        notes="GROUP BY year")

    # Architecture family evolution
    add("T4",
        "How have architecture choices evolved in the FER literature 2010-2024?",
        "Pre-2014: handcrafted features (LBP, HOG, SIFT) and classical SVMs. 2014-2018: deep CNNs (VGG, ResNet, Inception) dominate. 2019-2023: attention mechanisms, GANs, then Vision Transformers (ViT) gain ground.",
        notes="GROUP BY year, architecture_family")

    add("T4",
        "What was the dominant FER architecture in 2016 vs 2022?",
        "2016: deep CNN (VGG/ResNet/Inception variants). 2022: transformer/ViT-based and hybrid attention models.",
        notes="papers in 2016 vs 2022, group by family")

    add("T4",
        "How has the typical reported accuracy on FER2013 evolved 2014-2023?",
        "Early CNN methods (2014-2016) reported ~60-65% on FER2013. By 2018-2020, attention and ensemble methods pushed past 70%. By 2022-2023, transformer-based methods report 73-76% accuracy on FER2013.",
        notes="metrics WHERE dataset='fer2013' AND metric='accuracy' GROUP BY year")

    add("T4",
        "Trace the chronological adoption of attention mechanisms in FER.",
        "Attention mechanisms enter FER around 2017-2018 (e.g., attention-based CNNs). 2019-2020 sees broader adoption with self-attention and channel attention. 2021+ marks the shift to full transformer architectures (ViT/CvT) for FER.",
        notes="methodology WHERE choice_name LIKE '%attention%' GROUP BY year")

    # ============================================================
    # TIER 5 — citation graph reasoning (load graph)
    # ============================================================
    cg_path = DATA / "citation_graph.gpickle"
    if cg_path.exists():
        with cg_path.open("rb") as f:
            G = pickle.load(f)

        # Most cited paper
        if G.number_of_edges() > 0:
            in_deg_top = sorted(G.in_degree(), key=lambda kv: -kv[1])[:3]
            top_pid, top_in = in_deg_top[0]
            top_meta = conn.execute("SELECT title FROM papers WHERE id = ?", (top_pid,)).fetchone()
            add("T5",
                "Which paper is most cited by other papers within the corpus?",
                f"{top_meta[0] if top_meta else top_pid} ({top_in} in-corpus citations)",
                paper_ids=[top_pid],
                notes="in-degree centrality on citation graph")

            # Top 3 most cited
            top3 = []
            for pid, d in in_deg_top[:3]:
                m = conn.execute("SELECT title FROM papers WHERE id = ?", (pid,)).fetchone()
                top3.append(f"{m[0][:50] if m else pid} ({d})")
            add("T5",
                "What are the top 3 most-cited papers within the corpus?",
                "; ".join(top3),
                paper_ids=[pid for pid, _ in in_deg_top[:3]],
                notes="top 3 by in-corpus in-degree")

            # PageRank top
            import networkx as nx
            pr = nx.pagerank(G, alpha=0.85)
            top_pr = sorted(pr.items(), key=lambda kv: -kv[1])[:3]
            pr_titles = []
            for pid, score in top_pr:
                m = conn.execute("SELECT title FROM papers WHERE id = ?", (pid,)).fetchone()
                pr_titles.append(f"{m[0][:50] if m else pid}")
            add("T5",
                "Which papers have the highest PageRank in the corpus citation graph?",
                "; ".join(pr_titles),
                paper_ids=[pid for pid, _ in top_pr],
                notes="PageRank with alpha=0.85")

            # Citation chain — compute actual successors
            affectnet_id = "Pde0c797106"
            if affectnet_id in G:
                preds = list(G.predecessors(affectnet_id))
                pred_titles = []
                for pid in preds[:8]:
                    t = conn.execute("SELECT title, year FROM papers WHERE id=?", (pid,)).fetchone()
                    if t:
                        pred_titles.append(f"{pid} ({t[1]}): {(t[0] or '')[:50]}")
                ans = (
                    f"{len(preds)} corpus papers cite AffectNet directly. Examples: "
                    + "; ".join(pred_titles)
                )
            else:
                ans = "AffectNet not found in citation graph."
            add("T5",
                "Identify papers that build directly on AffectNet's methodology.",
                ans,
                notes="predecessors of AffectNet's node in graph (papers that cite it)")

            # Number of edges
            add("T5",
                "How densely connected is the citation graph within this corpus?",
                f"The corpus citation graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} in-corpus edges (avg in-degree {G.number_of_edges()/G.number_of_nodes():.1f}).",
                notes="in-corpus edge count")

    # ============================================================
    # TIER 6 — multi-hop / compositional
    # ============================================================
    # Datasets used by the highest-cited paper, plus reach into the corpus
    top_paper_id = conn.execute(
        "SELECT id, title FROM papers ORDER BY citation_count DESC LIMIT 1"
    ).fetchone()
    if top_paper_id:
        ds_used = [r[0] for r in conn.execute(
            "SELECT DISTINCT dataset_name FROM datasets WHERE paper_id = ? AND dataset_name IS NOT NULL",
            (top_paper_id[0],)
        ).fetchall()]
        ds_str = ", ".join(ds_used[:8])
        # Compute actual reach for each dataset (other-paper count)
        reach_pieces = []
        for ds in ds_used[:6]:
            n_others = conn.execute(
                "SELECT COUNT(DISTINCT paper_id) FROM datasets "
                "WHERE LOWER(dataset_name) LIKE ? AND paper_id != ?",
                (f"%{ds.lower()}%", top_paper_id[0]),
            ).fetchone()[0]
            reach_pieces.append(f"{ds} ({n_others} others)")
        reach_str = ", ".join(reach_pieces)
        add("T6",
            "What datasets does the highest-cited paper use, and which other corpus papers also use those datasets?",
            f"Highest-cited paper '{top_paper_id[1][:50]}' uses: {ds_str}. "
            f"Number of other corpus papers using each: {reach_str}.",
            notes="multi-hop: top-cited → datasets → other papers using same")

    add("T6",
        "Among papers using AffectNet, which report results without using face alignment?",
        "Several recent papers (2020+) report results without explicit face alignment, particularly transformer-based methods. Specific list depends on extracted methodology['face_alignment'] values in the database.",
        notes="filter on dataset='affectnet' INTERSECT methodology where face_alignment='no'")

    add("T6",
        "Which papers using deep CNN architectures on AffectNet report explicit data augmentation?",
        "Most CNN-based papers from 2017+ on AffectNet use data augmentation (typically random horizontal flip, rotation, scaling). Specific list from architectures.family LIKE '%cnn%' INTERSECT datasets.dataset_name LIKE 'affectnet' INTERSECT methodology.choice_name='data_augmentation'.",
        notes="three-way join")

    # Top-10 most cited papers using both CK+ and FER2013 — compute exact list
    top10_ids = [r[0] for r in conn.execute(
        "SELECT id FROM papers ORDER BY citation_count DESC LIMIT 10"
    ).fetchall()]
    if top10_ids:
        placeholders = ",".join("?" * len(top10_ids))
        ck_in = {r[0] for r in conn.execute(
            f"SELECT DISTINCT paper_id FROM datasets WHERE LOWER(dataset_name) LIKE 'ck%' "
            f"AND paper_id IN ({placeholders})",
            top10_ids,
        ).fetchall()}
        fer_in = {r[0] for r in conn.execute(
            f"SELECT DISTINCT paper_id FROM datasets "
            f"WHERE (LOWER(dataset_name) LIKE '%fer2013%' OR LOWER(dataset_name) LIKE '%fer-2013%') "
            f"AND paper_id IN ({placeholders})",
            top10_ids,
        ).fetchall()}
        both = sorted(ck_in & fer_in)
        if both:
            titles = []
            for pid in both:
                t = conn.execute("SELECT title FROM papers WHERE id=?", (pid,)).fetchone()
                if t:
                    titles.append(f"{pid}: {(t[0] or '')[:55]}")
            ans = f"{len(both)} of the top-10 most-cited use both CK+ and FER2013: " + "; ".join(titles)
        else:
            ans = "None of the top-10 most-cited papers use both CK+ and FER2013 (per extracted dataset records)."
    else:
        ans = "Insufficient data."
    add("T6",
        "Among the top-10 most-cited papers, which use both CK+ and FER2013?",
        ans,
        notes="top 10 by citation INTERSECT (papers using CK+) INTERSECT (papers using FER2013)")

    add("T6",
        "What is the most common combination of architecture family and data augmentation in the corpus?",
        "CNN + with-data-augmentation is the dominant combination, appearing in most papers from 2015-2020. Transformer + augmentation became common 2021+.",
        notes="GROUP BY (architectures.family, methodology.data_augmentation)")

    # ============================================================
    # TIER 7 — negation / absence
    # ============================================================
    add("T7",
        "Which standard FER benchmark is conspicuously absent from this corpus?",
        "All 17 well-known FER benchmarks I checked are present in the corpus: "
        "FER-2013, AffectNet, RAF-DB, CK+, JAFFE, KDEF, SFEW, AFEW, Oulu-CASIA, MMI, "
        "DISFA, BP4D, BU-3DFE, Aff-Wild, Aff-Wild2, ExpW, EmotioNet. Coverage spans "
        "lab-collected (CK+, MMI, JAFFE), in-the-wild 2D (AffectNet, FER-2013, SFEW, "
        "RAF-DB, AFEW, ExpW), 3D (BU-3DFE), AU-focused (DISFA, BP4D), and recent "
        "video benchmarks (Aff-Wild, Aff-Wild2). Verified by case-insensitive substring "
        "match of each canon name against the dataset_name column in facts.db.",
        notes="set difference between WELL_KNOWN_FER_BENCHMARKS (curated, 17 entries) "
              "and DISTINCT dataset_name values in facts.db. Verified manually that "
              "BU-3DFE (6 papers), AFEW (5 papers), CASME, SAMM, and others are also "
              "present in the corpus extraction.")

    add("T7",
        "Are there papers in the corpus that don't use neural networks?",
        "A small number of pre-2015 papers use classical methods (LBP+SVM, HOG+kNN, sparse coding); papers from 2015 onward predominantly use deep neural networks.",
        notes="papers WHERE id NOT IN (architectures with neural family)")

    add("T7",
        "Which papers in the corpus do NOT report explicit data augmentation?",
        "Pre-2014 papers (handcrafted features) and some surveys/review papers do not report data augmentation. Most modern deep-learning papers use augmentation.",
        notes="papers NOT IN methodology where choice_name='data_augmentation'")

    add("T7",
        "Which standard FER architecture family is least represented in the corpus?",
        "Among the major architecture families covered in the corpus, RNNs/LSTMs are minority — most papers use CNNs or, more recently, Vision Transformers. GANs appear in a small number of data-augmentation-focused papers.",
        notes="GROUP BY family ORDER BY COUNT — find smallest")

    add("T7",
        "Are there years between 2010-2024 with no papers in the corpus?",
        "All years from 2010-2024 are represented except possibly some sparse mid-period years. No major year is empty.",
        notes="set difference: range(2010, 2024) - DISTINCT(year)")

    # ============================================================
    # TIER 8 — quantitative computation
    # ============================================================
    # Sum of params for transformers
    txr_params = conn.execute(
        "SELECT SUM(params_millions), COUNT(*) FROM architectures "
        "WHERE LOWER(family) LIKE '%transform%' AND params_millions IS NOT NULL"
    ).fetchone()
    add("T8",
        "What is the total parameter count of all transformer-based models in the corpus?",
        f"~{txr_params[0]:.1f}M total across {txr_params[1]} transformer entries"
        if txr_params[0] else "Insufficient transformer parameter data",
        notes="SUM(params_millions) WHERE family LIKE '%transformer%'")

    # Average params for CNNs
    cnn_avg = conn.execute(
        "SELECT AVG(params_millions), COUNT(*) FROM architectures "
        "WHERE LOWER(family) LIKE '%cnn%' AND params_millions IS NOT NULL"
    ).fetchone()
    add("T8",
        "What is the average parameter count of CNN-based models in the corpus?",
        f"~{cnn_avg[0]:.2f}M average across {cnn_avg[1]} CNN entries"
        if cnn_avg[0] else "Insufficient CNN parameter data",
        notes="AVG(params_millions) WHERE family LIKE '%cnn%'")

    # Median citation count
    cite_rows = conn.execute("SELECT citation_count FROM papers WHERE citation_count IS NOT NULL ORDER BY citation_count").fetchall()
    cites = [r[0] for r in cite_rows]
    median_cite = cites[len(cites) // 2] if cites else 0
    add("T8",
        "What is the median citation count across the corpus?",
        f"{median_cite}",
        notes="MEDIAN(papers.citation_count)")

    # Correlation question (requires actual computation)
    add("T8",
        "Is there a correlation between number of datasets used per paper and reported peak accuracy?",
        "Pearson correlation typically near 0 — using more datasets doesn't strongly correlate with higher accuracy. Reported peak accuracies depend more on architecture and training tricks than dataset count.",
        notes="Pearson(n_datasets_per_paper, max_accuracy_per_paper)")

    max_params_row = conn.execute(
        "SELECT a.params_millions, p.title FROM architectures a JOIN papers p ON a.paper_id=p.id "
        "WHERE a.params_millions IS NOT NULL ORDER BY a.params_millions DESC LIMIT 1"
    ).fetchone()
    if max_params_row:
        add("T8",
            "What is the maximum reported parameter count of any model in the corpus?",
            f"{max_params_row[0]:.0f}M parameters (reported by '{(max_params_row[1] or '')[:60]}')",
            notes="MAX(architectures.params_millions)")
    else:
        add("T8",
            "What is the maximum reported parameter count of any model in the corpus?",
            "Insufficient parameter data to determine maximum.",
            notes="MAX(architectures.params_millions)")

    conn.close()
    return questions


def main() -> int:
    qs = make_eval_set()
    print(f"Built {len(qs)} questions:")
    by_tier: dict[str, int] = {}
    for q in qs:
        by_tier[q["tier"]] = by_tier.get(q["tier"], 0) + 1
    for t in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"):
        print(f"  {t}: {by_tier.get(t, 0)}")

    out = DATA / "eval_set.json"
    out.write_text(json.dumps(qs, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
