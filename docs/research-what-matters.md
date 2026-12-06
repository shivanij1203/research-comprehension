# What problem is worth solving? Research report

*Compiled 2026-12-01 · about 45 sources across three research passes · Confidence: medium-high on the gap, medium on demand size*

## Summary

Asking questions of your own documents, with cited answers, is now standard. NotebookLM, ChatGPT, Claude, Gemini, Acrobat and a dozen open-source tools all do it. So do summaries, comparison tables, PDF parsing, running locally, literature alerts and detecting **fake** references.

What nobody does well is check whether a **real** source actually supports the sentence that cites it. Citation errors are common and measured:
- 9.2% of citations were inaccurate in one audit of 7,438
- about 25% were wrong or misleading in top journals
- quotation accuracy has not improved over time

The pressure is growing too:
- ICLR 2026 desk-rejected papers with fabricated references
- arXiv now bans authors for unchecked AI content
- courts have issued more than 1,200 decisions involving AI-fabricated material

Existing tools stop at the easy layer. Reference checkers only confirm that a paper exists. scite labels citations by how *other* papers cite a work, not by what your sentence claims. SemanticCite, one of the few published systems that checks against full text, reports 66% accuracy. That figure comes from small fine-tuned models (4B and 8B), labels written by GPT-4.1 rather than people, and only 112 test examples, so it is a weak baseline, not a ceiling. Human-validated benchmarks for this task were released in 2026, so a small tool can prove it is better.

**Recommendation:** rebuild the project around a **citation check**:
- Give it a draft or manuscript plus the papers it cites.
- For every citing sentence, it finds the passage in the cited paper's full text.
- It labels the claim *supported*, *partly supported*, *overstated* or *not found*.
- It shows the exact sentence from the source.

This reuses the retrieval, citation and evaluation code the project already has. The search query simply becomes the citing sentence, limited to the cited document.

## 1. What's already commoditized (don't build these as the main idea)

| Capability | Who already does it well |
|---|---|
| Cited Q&A over uploads | NotebookLM, ChatGPT/Claude Projects, Gemini in Drive, Perplexity, Acrobat, Copilot, PaperQA2, AnythingLLM, Open WebUI, Kotaemon, RAGFlow |
| Summaries, audio/video overviews | NotebookLM (audio, video, mind maps, slides, flashcards) |
| Comparison tables across papers | Elicit (reports up to 80 papers), SciSpace, Consensus, Acrobat (10 contracts) |
| Parsing, OCR, tables | MinerU, Docling, Marker; OmniDocBench is near saturation |
| Fully local document chat | AnythingLLM, Open WebUI, Khoj, Kotaemon, PrivateGPT |
| MCP/API for agents | scite, Consensus, Elicit (Mar 2026) |
| Fake-reference detection | GPTZero (used by ICLR), scite Reference Check, CheckIfExist, many free checkers; legal: BriefCatch RealityCheck, CiteSentinel, Clearbrief |

## 2. Candidate problems, ranked

Scored on pain × frequency × how badly current tools serve it × solo-buildable in 4 to 6 weeks.

### 1. Does the cited source actually support this sentence? (pick this)

**Pain:**
- Real references often don't say what the citing sentence claims.
  - 9.2% of 7,438 citations were inaccurate, and the most common error was citing a finding the source never reported (38.4%) ([PMC8048031](https://pmc.ncbi.nlm.nih.gov/articles/PMC8048031)).
  - About 25% of citations in top journals are wrong or misleading ([Times Higher Education](https://timeshighereducation.com/news/quarter-citations-top-journals-wrong-or-misleading)).
  - A 2025 meta-analysis update found no improvement over time ([PMC12285159](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12285159/)).
- Researcher concern about AI inaccuracy rose from 51% to 64% in one year (Wiley ExplanAItions, n=2,430, [Oct 2025](https://newsroom.wiley.com/press-releases/press-release-details/2025/AI-Adoption-Jumps-to-84-Among-Researchers-as-Expectations-Undergo-Significant-Reality-Check/default.aspx)).

**Why now:**
- **Venues are punishing it.** ICLR 2026 desk-rejected papers with hallucinated references ([ICLR blog](https://blog.iclr.cc/2026/03/31/a-retrospective-on-the)). GPTZero found 100+ fabricated citations in 51 to 53 accepted NeurIPS 2025 papers ([Fortune](https://fortune.com/2026/01/21/neurips-ai-conferences-research-papers-hallucinations/); the vendor's own count).
- **arXiv now bans authors for unchecked AI content.** This comes from a single source ([SMU Libraries](https://library.smu.edu.sg/topics-insights/arxiv-tightens-policy-hallucinated-references-what-researchers-should-know-about)).
- **Courts:** more than 1,200 decisions involve AI-fabricated material, and a lawyer paid $109,700 in sanctions and costs in March 2026 ([NPR via TaxProf](https://taxprofblog.aals.org/?p=126761)).

**How well it's served:** poorly.
- Existence checkers "cannot confirm that a real paper supports the sentence citing it" ([SMU Libraries](https://library.smu.edu.sg/topics-insights/arxiv-tightens-policy-hallucinated-references-what-researchers-should-know-about)).
- scite works at the level of how other papers cite a work.
- SemanticCite, one of the few full-text systems, reaches about 66% on 4-class labels ([arXiv 2511.16198](https://arxiv.org/html/2511.16198v1)).
- Generic prompts miss overclaims, where the source is relevant but doesn't justify the claim's strength ([ForceBench, arXiv 2605.28044](https://arxiv.org/abs/2605.28044)).
- Even NotebookLM states things its sources don't say ([arXiv 2509.25498](https://arxiv.org/abs/2509.25498)).

**Solo-buildable:** yes. The project's retrieval, citation handling and evaluation harness carry over.

### 2. Comparing many similar documents side by side
- 5 insurance quotes, 20 vendor contracts, 30 papers' results.
- Copilot fails on even two-file comparisons in user reports (single forum thread, [Microsoft Tech Community](https://techcommunity.microsoft.com/discussions/microsoft365copilot/microsoft-365-copilot-giving-error-output-when-asking-to-compare-files/4460845)).
- Elicit, Acrobat and fynk sell this, which shows demand. The opening is **verifiable** cells, each linked to its quote.
- Medium-high buildability. A good *second* feature.

### 3. Private, local document work
- A federal court (US v. Heppner, SDNY, Feb 2026) held that documents a defendant made with a consumer AI tool weren't privileged ([Orrick](https://www.orrick.com/de-DE/Insights/2026/03/Court-Rules-AI-Conversations-Are-Not-Privileged-What-United-States-v-Heppner-Means-for-You)).
- Vendor surveys put the share of employees who admit entering sensitive data into AI at 38% to 57%.
- This space is crowded (Open WebUI, AnythingLLM, PrivateGPT). **A supporting feature, not the product**, but it fits #1 well, because unpublished manuscripts are confidential.

### 4. Systematic-review data extraction
- Independent tests show Elicit's quote and reasoning matches are weak in high-accuracy mode ([Cambridge](https://www.cambridge.org/core/product/C97DAEC70C3173A260F0B12E729E7250/core-reader); [Cochrane ESM](https://pmc.ncbi.nlm.nih.gov/articles/PMC12462964)).
- Crowded and paid ($49/month Elicit Pro). Overlaps with #1 if every cell must be verified.

### 5. Checking a document against a checklist or rules (RFPs, playbooks)
- Only vendor figures on time saved. Many funded competitors, and checklists are domain-specific. Skip.

### 6. Consumers decoding insurance policies and medical bills
- Big volume: OpenAI reports 1.5 to 2 million health-insurance messages a week ([Fortune](https://fortune.com/2026/01/07/chatgpt-healthcare-information-aca-subsidies-expiry/)).
- But distribution and liability are hard, and there's no evidence anyone would pay. Skip.

## 3. How it can be proven

Human-validated benchmarks for checking citations against full text appeared in 2026:
- CiteAudit ([arXiv 2602.23452](https://arxiv.org/abs/2602.23452))
- MisciteBench / BibAgent ([arXiv 2601.16993](https://arxiv.org/abs/2601.16993), 6,350 samples)
- ForceBench, for overclaims ([arXiv 2605.28044](https://arxiv.org/abs/2605.28044))
- Citation-Integrity, biomedical with gold evidence spans

The published number to beat is SemanticCite at about 66%. **Not yet checked:** the licences and test splits of these preprints. Check them before choosing one.

## 4. Conflict check (InnovateK12)

The citation check verifies a person's own writing against their sources. It does not answer metrics questions or rewrite text in plain language. It must not use confidence labels or an evidence drawer. Use verdict labels inline on the sentence, with the source passage shown in place.

## 5. Gaps in this research

- Reddit, Hacker News and review-site text could not be retrieved, so first-person complaints are thin.
- Several figures are single-source or vendor-reported (marked above).
- **Cheapest validation:** ask 5 to 10 PhD students and lab members whether they would run this before submitting, and what they would pay.
