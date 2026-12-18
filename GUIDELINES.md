# Computers & Security — Submission Guidelines
## Elsevier | ISSN: 0167-4048 | Impact Factor: ~4.8 (Q1, Scimago)
## Submission portal: https://www.editorialmanager.com/COSE

---

## 1. Scope

Computers & Security publishes research on all aspects of computer and information
security, including but not limited to:
- Intrusion detection and prevention systems
- Machine learning and AI for cybersecurity
- Network security, malware analysis, threat intelligence
- Privacy, cryptography, access control
- Security of IoT, cloud, and industrial control systems

**This paper fits squarely within scope** (ML/DL for IDS, 3 benchmark datasets).

---

## 2. Article Types

| Type | Description |
|---|---|
| **Research Paper** | Original empirical/theoretical contribution (primary target) |
| Survey/Review | Comprehensive literature survey |
| Short Communication | Brief novel findings, ~4 pages |

→ Submit as: **Research Paper**

---

## 3. Manuscript Length

- **No strict page limit**, but typical accepted length: **10,000–15,000 words** (body text)
- References, figures, and tables are additional
- Aim for ~12 pages in double-column final format (≈ 8,000–10,000 words body)

---

## 4. Structure (Required Sections)

1. **Title** — concise, informative, no abbreviations
2. **Author names and affiliations** — full institutional addresses
3. **Corresponding author** — email required
4. **Abstract** — 150–250 words, no citations, no abbreviations on first use
5. **Keywords** — 4–6 terms, separated by semicolons
6. **Highlights** — 3–5 bullet points, **max 85 characters each** (incl. spaces) — mandatory
7. **Introduction**
8. **Related Work / Literature Review**
9. **Methodology**
10. **Experimental Setup / Datasets**
11. **Results and Discussion**
12. **Conclusion**
13. **Declaration of Competing Interests** — mandatory, even if none
14. **Funding** — state source or "no funding"
15. **Data Availability Statement** — required
16. **CRediT Author Contributions** — mandatory (use CRediT taxonomy)
17. **References**

Optional: Appendices, Supplementary Material

---

## 5. Abstract Requirements

- 150–250 words
- Structured or unstructured (unstructured preferred for this journal)
- Must include: problem, method, datasets, key results, conclusion
- No references, no undefined abbreviations
- Stand-alone (readable without the paper)

---

## 6. Highlights (MANDATORY)

- 3–5 bullet points
- **Maximum 85 characters per bullet** (including spaces)
- Should capture the novel findings/contributions
- Format in the submission system (separate text box, not in the .tex file)
- Example format:
  ```
  • Multi-benchmark results reveal dataset-dependent model rankings
  • CNN-Attention hybrid outperforms LSTM on tabular network data
  • SHAP analysis reveals top intrusion discriminating features
  • Friedman test confirms statistically significant model differences
  • Autoencoder detects rare U2R and R2L zero-shot attacks
  ```

---

## 7. Keywords

- 4–6 keywords
- Avoid words already in the title
- Use established terms from the field
- Suggested: `Intrusion Detection System; Deep Learning; Attention Mechanism;
  SHAP Interpretability; Network Security; Benchmark Evaluation`

---

## 8. Citation & Reference Style

- **Numbered references** (Vancouver style) — cite as [1], [2], [1,3], [1–5]
- References numbered in order of appearance in text
- Use **elsarticle-num.bst** bibliography style ✓ (already downloaded)
- Format examples:
  - Journal: Author(s), Title, Journal, vol., no., pp., year.
  - Conference: Author(s), Title, in Proc. CONF, year, pp.
  - Book: Author(s), Title. Publisher, year.
- DOI should be included where available

---

## 9. Figures

- Minimum **300 DPI** for raster images (600 DPI preferred for line art)
- Acceptable formats: EPS, PDF, PNG, TIFF
- Figures must be **self-contained** (readable without text)
- Captions below figures, numbered sequentially (Fig. 1, Fig. 2, ...)
- Color figures are free online; check if print color is needed
- Our figures are in `results/` as 150 DPI PNG — **re-export at 300 DPI before submission**

---

## 10. Tables

- Captions above tables
- Numbered sequentially (Table 1, Table 2, ...)
- No vertical lines (Elsevier house style — horizontal rules only)
- Booktabs-style in LaTeX: `\toprule`, `\midrule`, `\bottomrule`

---

## 11. Mathematics

- All equations numbered
- Defined on first use
- Use standard LaTeX math environments

---

## 12. Ethics & Declarations (ALL MANDATORY)

### Declaration of Competing Interests
Required even if none:
> "The authors declare that they have no known competing financial interests or
> personal relationships that could have appeared to influence the work reported
> in this paper."

### Funding
> "This research received no specific grant from any funding agency in the public,
> commercial, or not-for-profit sectors."

### Data Availability
> "The datasets used in this study are publicly available:
> NSL-KDD: https://www.unb.ca/cic/datasets/nsl.html
> KDD Cup 1999: http://kdd.ics.uci.edu/databases/kddcup99/
> CIC-IDS 2017: https://www.unb.ca/cic/datasets/ids-2017.html
> Code is available at: [GitHub repo URL]"

### CRediT Author Contributions
Use the 14 CRediT roles. Required fields:
Conceptualization, Methodology, Software, Validation, Formal Analysis,
Investigation, Data Curation, Writing – Original Draft, Writing – Review & Editing,
Visualization, Supervision.

### Ethical Statement
> "This study used publicly available benchmark datasets containing simulated
> network traffic. No human subjects, personal data, or identifiable information
> were involved. Ethical approval was not required."

### AI Use Statement (NEW — required since 2024)
> "AI writing tools were used solely for language editing and formatting assistance.
> All experimental design, analysis, and scientific interpretations are the authors'
> own work."

---

## 13. Cover Letter (Required at Submission)

Must include:
- Journal name and article type
- 1 paragraph: what the paper does and why it's novel
- 1 sentence: confirmation not under review elsewhere
- Statement that all authors have approved the manuscript
- Corresponding author contact

Sample opening:
> "We submit our manuscript titled '...' for consideration as a Research Article
> in Computers & Security. This work compares a CNN--attention classifier with
> established tabular baselines on three benchmark datasets (NSL-KDD, KDD Cup
> 1999, and CIC-IDS 2017), with per-class analysis, matched repeated evaluation,
> and complementary normal-only and held-out-family protocols. The study shows
> where architectural complexity helps and where tree ensembles remain stronger."

---

## 14. Submission Checklist

- [ ] Title, abstract (150–250 words), keywords (4–6)
- [ ] Highlights (3–5 bullets, ≤85 chars each)
- [ ] All sections present (Intro through Conclusion)
- [ ] All figures ≥300 DPI
- [ ] Tables use horizontal rules only (no vertical lines)
- [ ] All references numbered and in order of appearance
- [ ] DOIs included in references where available
- [ ] Declaration of competing interests
- [ ] Funding statement
- [ ] Data availability statement
- [ ] CRediT author contributions
- [ ] Ethical statement
- [ ] AI use statement
- [ ] Cover letter
- [ ] Manuscript anonymised for double-blind review (remove author names/affiliations
      from the manuscript PDF — add via the submission system separately)

---

## 15. Double-Blind Review Policy

- Computers & Security uses **double-blind peer review**
- Remove all author names, affiliations, acknowledgements, and self-citations
  that could reveal identity from the manuscript PDF
- In LaTeX: use `\documentclass[review]{elsarticle}` for submission
- Author details entered separately in Editorial Manager

---

## 16. LaTeX Template

Files in `latex/elsarticle/`:
- **`elsarticle-template-num.tex`** — use this as base (numbered citations)
- **`elsarticle-num.bst`** — bibliography style
- Compile with: `pdflatex` → `bibtex` → `pdflatex` × 2

Submission class option:
```latex
\documentclass[review,12pt]{elsarticle}   % for submission (double-spaced)
\documentclass[final,5p,times,twocolumn]{elsarticle}  % for final accepted version
```



---
  5 Suggested Journals for the Benchmark Study

  Your paper (ML-based IDS, CNN+Attention, multi-dataset evaluation on NSL-KDD/KDD99/CICIDS2017, statistical testing) fits the Computers & Security / network
  security / applied ML intersection. All 5 are in your Scopus list:

  ---
  1. Computers & Security — Elsevier (your anchor choice)

  - CiteScore: 13.3 | Percentile: 99th (top 1%) | SJR: 1.445
  - The flagship applied security journal. Directly covers IDS, anomaly detection, network security with ML. Competitive but well-matched.

  ---
  2. Journal of Network and Computer Applications — Elsevier

  - CiteScore: 20.3 | Percentile: 98th | SJR: 1.972
  - Excellent fit — regularly publishes IDS/anomaly detection with deep learning on the same benchmark datasets you use. Slightly broader scope than C&S, which
  can help.

  ---
  3. Journal of Information Security and Applications — Elsevier

  - CiteScore: 10.0 | Percentile: 92nd | SJR: 0.932
  - Mid-tier, very IDS-friendly. Strong track record of publishing CNN/attention-based intrusion detection papers. Less competitive than C&S, good fallback.

  ---
  4. Cyber Security and Applications — KeAi/Elsevier

  - CiteScore: 12.1 | Percentile: 93rd | SJR: 1.168
  - Newer journal (open access), fast turnaround, dedicated entirely to cybersecurity including ML-based detection. Growing quickly in Scopus rankings.

  ---
  5. Digital Communications and Networks — KeAi/Elsevier

  - CiteScore: 12.5 | Percentile: 94th | SJR: 1.440
  - Network-focused, publishes ML-for-network-security regularly. Open access, good visibility, slightly easier to get into than C&S.

  ---
  Summary table

  ┌─────┬────────────────────────────────────────────────┬───────────┬────────────┬───────────┬────────────┐
  │  #  │                    Journal                     │ CiteScore │ Percentile │ Publisher │ Difficulty │
  ├─────┼────────────────────────────────────────────────┼───────────┼────────────┼───────────┼────────────┤
  │ 1   │ Computers & Security                           │ 13.3      │ 99th       │ Elsevier  │ High       │
  ├─────┼────────────────────────────────────────────────┼───────────┼────────────┼───────────┼────────────┤
  │ 2   │ Journal of Network & Computer Applications     │ 20.3      │ 98th       │ Elsevier  │ High       │
  ├─────┼────────────────────────────────────────────────┼───────────┼────────────┼───────────┼────────────┤
  │ 3   │ Journal of Information Security & Applications │ 10.0      │ 92nd       │ Elsevier  │ Medium     │
  ├─────┼────────────────────────────────────────────────┼───────────┼────────────┼───────────┼────────────┤
  │ 4   │ Cyber Security and Applications                │ 12.1      │ 93rd       │ KeAi      │ Medium     │
  ├─────┼────────────────────────────────────────────────┼───────────┼────────────┼───────────┼────────────┤
  │ 5   │ Digital Communications and Networks            │ 12.5      │ 94th       │ KeAi      │ Medium     │
  └─────┴────────────────────────────────────────────────┴───────────┴────────────┴───────────┴────────────┘

  Recommended submission order: Start with Computers & Security (best brand for IDS), then JNCA if rejected, then fall back to JISA or Cyber Security and
  Applications.