"""Interactive sourcing helper.

Walks through the missing-papers list one at a time. For each:
  1. Prints title + DOI + clickable URL
  2. Waits for you to download the PDF (Enter when done)
  3. Auto-detects the newest PDF in ~/Downloads
  4. Validates title match → copies → updates manifest
  5. Moves to next paper

Type 'q' to quit, 's' to skip a paper without downloading.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from add_paper import find_most_recent_pdf, find_paper, first_page, title_overlap, MIN_TITLE_RATIO  # noqa: E402

DATA = ROOT / "data"


def _publisher_url(doi: str) -> str:
    """DOI URL — when clicked, redirects to publisher. Works through USF proxy
    if you're authenticated (which you are once you've used the library guide once)."""
    return f"https://doi.org/{doi}"


def _publisher_label(doi: str) -> str:
    if not doi:
        return "Unknown"
    if doi.startswith("10.1109"): return "IEEE Xplore"
    if doi.startswith("10.1016"): return "Elsevier (ScienceDirect)"
    if doi.startswith("10.1007"): return "Springer"
    if doi.startswith("10.1145"): return "ACM"
    if doi.startswith("10.3390"): return "MDPI (often free direct)"
    if doi.startswith("10.1037"): return "APA"
    if doi.startswith("10.1080") or doi.startswith("10.3109"): return "Taylor & Francis"
    if doi.startswith("10.1017"): return "Cambridge"
    return "Other"


def main() -> int:
    while True:
        missing = json.loads((DATA / "missing_papers.json").read_text())
        if not missing:
            print("\n🎉 No more papers to source!")
            return 0

        # Sort by citation count desc — work through highest-impact first
        missing.sort(key=lambda p: -p.get("citation_count", 0))
        n_total = len(missing)

        # Show top 5 upcoming
        print("\n" + "=" * 70)
        print(f"REMAINING: {n_total} papers")
        print("=" * 70)
        print("Up next:")
        for i, p in enumerate(missing[:5], 1):
            t = (p.get("title") or "")[:60]
            print(f"  {i}. [{p.get('citation_count')} cites] {t}")
        print()

        # Pick the first one
        current = missing[0]
        title = current.get("title", "")
        doi = (current.get("doi") or "").replace("https://doi.org/", "")
        cc = current.get("citation_count", 0)

        print(f"--- Working on: ---")
        print(f"  Title: {title}")
        print(f"  Citations: {cc}")
        print(f"  DOI: {doi}")
        print(f"  Publisher: {_publisher_label(doi)}")
        if doi:
            print(f"  Direct URL: {_publisher_url(doi)}")
        print()

        action = input(
            "Action: [d]ownload via DOI / [s]kip / [m]ark unobtainable / [q]uit: "
        ).strip().lower()

        if action == "q":
            print("exiting; remaining papers preserved in data/missing_papers.json")
            return 0

        if action == "s":
            # Move to end of list temporarily — does not modify missing_papers.json
            print("(skipping for this session — paper will appear next time you run)")
            # We don't have a way to track skips without modifying disk; for now, exit
            print("Tip: use 'm' to mark unobtainable so it doesn't reappear.")
            return 0

        if action == "m":
            # Remove from missing list (we accept that we can't get it)
            missing = [p for p in missing if p.get("expected_paper_id") != current.get("expected_paper_id")]
            (DATA / "missing_papers.json").write_text(json.dumps(missing, indent=2))
            print(f"  marked unobtainable; {len(missing)} papers still missing\n")
            continue

        # Default action 'd' — open URL and wait for PDF
        if doi:
            try:
                subprocess.run(["open", _publisher_url(doi)], check=False)
                print("  → opening DOI link in your browser")
            except Exception:
                pass

        input("\n  Once you've downloaded the PDF (saved to ~/Downloads), press ENTER... ")

        pdf_path = find_most_recent_pdf()
        if pdf_path is None:
            print("  ERROR: no PDF found in ~/Downloads. Skipping for now.")
            continue

        print(f"  detected: {pdf_path.name}")
        page_text = first_page(pdf_path)
        ratio = title_overlap(title, page_text)
        print(f"  title overlap: {ratio:.2f}")

        if ratio < MIN_TITLE_RATIO:
            print(f"  WARNING: low overlap ({ratio:.2f} < {MIN_TITLE_RATIO}). Wrong PDF?")
            ok = input("  accept anyway? [y/N]: ").strip().lower()
            if ok != "y":
                print("  skipped (not accepting low-confidence PDF)")
                continue

        # Use add_paper.py logic to actually copy + update manifest
        proc = subprocess.run(
            ["python3", str(ROOT / "scripts" / "add_paper.py"), doi or current.get("expected_paper_id"), str(pdf_path)],
            capture_output=True, text=True, cwd=str(ROOT),
        )
        if proc.returncode != 0:
            print(f"  add_paper.py failed: {proc.stderr}")
            continue
        print("  " + proc.stdout.replace("\n", "\n  ").rstrip())
        print()


if __name__ == "__main__":
    sys.exit(main())
