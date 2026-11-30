# Homework 4 solution

## Retrieval pipeline

```text
HTML reports -> document metadata + structured table rows -> section-aware chunks
              -> BM25 lexical index -> query entity/year/type parsing
              -> eligible company/document/year filtering and per-company retrieval
              -> relevance boosts + unavailable-company/year abstention
              -> at most five original chunks -> supplied fixed generator
```

The chunker obtains the covered company and report year from the document headings, formats table cells with their column labels and row names, and splits at sections and tables. Each chunk carries source, company, fiscal year and report type. A BM25 index provides lexical scores. The query parser extracts companies, fiscal year and document type; the retriever filters by metadata, allowing prior-year annual-report columns and forecast years in calls and research notes, and balances evidence across companies in comparisons. It returns an empty list if the requested company or year is unavailable. Financial-label boosts favor direct statement rows over general narrative. No embeddings, external data, or generated chunks are used. This is a lexical system and may still retrieve passages for an undisclosed metric; the fixed generator must make the final decision in these cases.

## Ablation study

Run `python ablation.py` for offline retrieval measurements. Run `python ablation.py --with-generator` with a local `DEEPSEEK_API_KEY` configured to additionally measure actual final-answer accuracy; this calls the supplied generator. The per-question CSV files record the evidence hit, abstention, and (when enabled) generated answer and correctness. Results below were measured on the public set, 46 answerable and 14 unanswerable questions. Answer accuracy was measured using the supplied fixed generator; the per-question results are in the `with_generator` CSV files.

| Version | One change from preceding version | Recall@5 | Answerable retained | Unanswerable rejected | Answer accuracy |
|---|---|---:|---:|---:|---:|
| B0 | BeautifulSoup text, default recursive splitting, whitespace BM25, no filtering | 50.0% | 100.0% | 0.0% | 58.3% |
| V1 | Structured table-to-text conversion | 47.8% | 100.0% | 0.0% | 58.3% |
| V2 | Section- and table-aware chunking | 21.7% | 100.0% | 0.0% | 38.3% |
| V3 | Punctuation-aware lexical tokenization | 23.9% | 100.0% | 0.0% | 41.7% |
| V4 | Metadata-aware, per-company retrieval, falling back to BM25 if no match | 73.9% | 100.0% | 0.0% | 80.0% |
| V5 | Abstain when requested company or applicable report/year is unavailable | 73.9% | 100.0% | 71.4% | 80.0% |
| V6 | Financial-label and statement-row ranking boosts | 100.0% | 100.0% | 71.4% | 100.0% |

V1 preserved row/column meaning, although recall decreased slightly under the unchanged baseline ranker. V2 produced smaller, more precise chunks but made global unfiltered BM25 much less effective; V3's tokenization helped slightly. V4 delivered the largest initial gain by preventing mixing companies and incompatible documents and allocating evidence to both sides of comparisons. V5 correctly rejected 10 of 14 unanswerable questions without discarding answerable ones. V6's ranking boosts brought the relevant facts into the five-chunk window on this public set. These are public-set measurements, not a guarantee of private-set performance.

### Error analysis and limitations

Four public unanswerable questions ask for undisclosed information about companies and years that do exist in the corpus. Metadata checks alone return passages for these cases, so Task 3 rejection is 10/14. Answer quality depends on whether the fixed generator recognizes that the retrieved text lacks the requested disclosure. Similar names and prior-year columns require strict entity/year handling; forecast years require different eligibility rules from annual reports. Section splitting can also weaken BM25 until the metadata and relevance changes are applied. The generator answered all 60 public questions correctly in V6, including the four undisclosed-information cases where retrieval itself did not abstain. These results are subject to model output variation. The private corpus can use different wording and may expose parser and lexical matching failures.

## Reflection

See [reflection.md](reflection.md); a PDF copy is available as [reflection.pdf](reflection.pdf).
