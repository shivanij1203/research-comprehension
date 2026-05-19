"""Generate a markdown checklist of missing papers, grouped by publisher."""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
papers = json.loads((DATA / "missing_papers.json").read_text())

out = [
    "# Papers to source via USF library",
    "",
    f"**{len(papers)} papers** to download. Sorted by citation count desc within each publisher group.",
    "",
    "After downloading each PDF, save it anywhere (e.g., ~/Downloads), then:",
    "",
    "```bash",
    "cd ~/Documents/Shivani/Projects/fer-research-comprehension",
    "python3 scripts/add_paper.py <DOI-or-paper-id> <path-to-pdf>",
    "```",
    "",
    "Example:",
    "```bash",
    "python3 scripts/add_paper.py 10.1109/tvcg.2013.249 ~/Downloads/facewarehouse.pdf",
    "```",
    "",
    "---",
    "",
]

groups: dict[str, list] = {}
for p in papers:
    doi = (p.get("doi") or "").lower().replace("https://doi.org/", "")
    if doi.startswith("10.1109"):
        pub = "IEEE Xplore"
    elif doi.startswith("10.1007"):
        pub = "Springer"
    elif doi.startswith("10.1016"):
        pub = "Elsevier (ScienceDirect)"
    elif doi.startswith("10.1145"):
        pub = "ACM"
    elif doi.startswith("10.3390"):
        pub = "MDPI (often free direct)"
    elif doi.startswith("10.1037"):
        pub = "APA PsycNet"
    elif doi.startswith("10.1080") or doi.startswith("10.3109"):
        pub = "Taylor & Francis"
    elif doi.startswith("10.1017"):
        pub = "Cambridge"
    elif doi.startswith("10.4218"):
        pub = "ETRI Journal"
    elif doi.startswith("10.11834"):
        pub = "Chinese journal"
    else:
        pub = "Other / no DOI"
    groups.setdefault(pub, []).append(p)

publisher_order = [
    "IEEE Xplore", "Elsevier (ScienceDirect)", "Springer", "ACM",
    "MDPI (often free direct)", "APA PsycNet", "Taylor & Francis",
    "Cambridge", "ETRI Journal", "Chinese journal", "Other / no DOI",
]

for pub in publisher_order:
    if pub not in groups:
        continue
    plist = sorted(groups[pub], key=lambda p: -p.get("citation_count", 0))
    out.append(f"## {pub} ({len(plist)} papers)")
    out.append("")
    for p in plist:
        title = p.get("title") or ""
        doi = (p.get("doi") or "").replace("https://doi.org/", "")
        cc = p.get("citation_count", 0)
        pid = p.get("expected_paper_id", "")
        year = p.get("year", "")
        out.append(f"- [ ] **{title[:100]}** ({cc} cites, {year})")
        if doi:
            out.append(f"  - DOI: `{doi}`")
        out.append(f"  - paper_id: `{pid}`")
        out.append("")
    out.append("")

(DATA / "missing_papers_checklist.md").write_text("\n".join(out))
print(f"wrote {DATA / 'missing_papers_checklist.md'}")
print(f"  {len(papers)} papers across {len(groups)} publishers:")
for pub in publisher_order:
    if pub in groups:
        print(f"  {pub}: {len(groups[pub])}")
