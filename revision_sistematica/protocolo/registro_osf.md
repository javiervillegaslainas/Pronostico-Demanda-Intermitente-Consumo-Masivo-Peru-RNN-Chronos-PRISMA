# Protocol registration (OSF)

Text of the protocol registered on OSF Registries with the *Generalized Systematic Review Registration* template (van den Akker et al., 2023; 65 fields).

> **Retrospective registration.** The search (2 December 2026), screening, full-text assessment, data extraction and quality assessment were completed before registration (fields 7 and 32).

- OSF registration DOI: **10.17605/OSF.IO/XXXXX** *(pending)*

## General information (fields 1–4)

| No. | Field | Content |
|---:|---|---|
| 1 | Title | Recurrent neural networks and time series foundation models for demand forecasting of fast-moving consumer goods: a systematic review |
| 2 | Contributors | Alex Javier Villegas Lainas (Universidad Nacional Mayor de San Marcos, Unidad de Posgrado de la Facultad de Ingeniería de Sistemas e Informática, Lima, Peru). [Advisor name, affiliation — pending]. |
| 3 | Subjects | Computer and information sciences; Artificial intelligence; Machine learning; Operations research; Supply chain management; Demand forecasting. |
| 4 | Tasks and roles | Alex Javier Villegas Lainas: conceptualization, search, screening, data extraction, quality assessment, synthesis and writing. [Advisor]: supervision and methodological review. A large language model (Claude, Anthropic) assisted the second screening phase and the preparation of data extraction and quality ratings; all its outputs were recorded with their justification and verified by the first author (see items 36–37 and 45–47). |

## Review methods (fields 5–20)

| No. | Field | Content |
|---:|---|---|
| 5 | Type of review | Systematic review with narrative synthesis (SWiM) and descriptive quantitative summary; no meta-analysis. Reported according to PRISMA 2020. |
| 6 | Review stages | Search; deduplication; two-phase title/abstract screening; full-text retrieval and assessment; data extraction; quality assessment; synthesis. |
| 7 | Current review stage | Retrospective registration. At the time of registration the search (2 December 2026), screening, full-text assessment, data extraction and quality assessment have been completed; the synthesis is being written up. |
| 8 | Start date | November 2026 |
| 9 | End date | Expected: December 2026 |
| 10 | Background | Demand forecasting at the stock-keeping-unit (SKU) level drives purchasing and inventory decisions in the distribution of fast-moving consumer goods (FMCG). In emerging markets such as Peru, distributors serve a fragmented traditional channel (small grocery stores and markets), and a large share of their SKUs shows intermittent demand. Recurrent neural networks (LSTM, GRU, DeepAR) and, since 2023, pretrained time series foundation models (Chronos, TimesFM, Moirai, TimeGPT, Lag-Llama) are increasingly proposed for this task. Existing reviews on AI for demand planning do not distinguish demand patterns, those on intermittent demand focus on spare parts, and reviews of foundation models do not address retail. No review crosses model family, demand pattern and FMCG sector, and evidence from Latin America is unknown. This review maps and appraises that evidence and identifies gaps to inform an applied case study with a Peruvian distributor. |
| 11 | Primary research question(s) | RQ3: How do time series foundation models perform compared with recurrent neural networks and classical statistical methods when forecasting the demand of consumer goods, particularly intermittent demand? |
| 12 | Secondary research question(s) | RQ1: How has research evolved (publication years, sectors, countries, datasets)? / RQ2: Which architectures, baselines (including methods for intermittent demand such as Croston, SBA and TSB) and evaluation metrics are used? / RQ4: What methodological, contextual and geographical gaps remain? |
| 13 | Expectations / hypotheses | Proposition P1: the literature contains no rigorous comparisons between time series foundation models and recurrent networks for intermittent FMCG demand, and no evidence from Peru. Success criterion: fewer than 10 % of the included studies combine baselines specific to intermittent demand with scaled error metrics, and none comes from Peru. |
| 14 | Dependent variable(s) / outcome(s) / main variables | Forecast accuracy as reported by each study (RMSE, MAE, MAPE, WAPE, MASE, RMSSE, quantile loss), inventory or service-level indicators when reported, and the best-performing model according to the authors. Study-level characteristics: year, country of first author, sector, dataset, granularity, horizon, treatment of intermittent demand. |
| 15 | Independent variable(s) / intervention(s) / treatment(s) | Forecasting model family: recurrent neural networks (RNN, LSTM, GRU, DeepAR, Seq2Seq/MQ-RNN) and foundation or large language models (Chronos, TimesFM, Moirai, TimeGPT, Lag-Llama, MOMENT, GPT-type models), compared with statistical baselines (ARIMA/SARIMA, ETS, Croston, SBA, TSB, naive), other machine learning models (gradient boosting, random forests) or each other. |
| 16 | Additional variable(s) / covariate(s) | Use of exogenous covariates (price, promotions, calendar), global versus local training, validation scheme (temporal hold-out, rolling origin, random split), statistical significance testing, and methodological quality score (Q1–Q5). |
| 17 | Software | Scopus web interface for searching; Microsoft Excel for the screening, extraction and quality sheets; Python 3 (pandas, matplotlib) for deduplication, keyword-rule screening, descriptive statistics and figures; Claude (Anthropic) as a screening and extraction assistant. |
| 18 | Funding | None. The review is part of a master’s thesis in Artificial Intelligence at Universidad Nacional Mayor de San Marcos. |
| 19 | Conflicts of interest | None declared. |
| 20 | Overlapping authorships | None. The reviewer is not an author of any of the screened studies. |

## Search strategy (fields 21–32)

| No. | Field | Content |
|---:|---|---|
| 21 | Databases | Scopus. |
| 22 | Interfaces | Scopus web interface (Elsevier), advanced search, fields TITLE-ABS-KEY. |
| 23 | Grey literature | Not searched. Only peer-reviewed journal articles and conference papers (including articles in press) were eligible. |
| 24 | Inclusion and exclusion criteria | Inclusion: IC1 journal article or conference paper published 2019–2026, in English or Spanish; IC2 forecasts demand or sales of consumer goods (retail, supermarkets, FMCG, food and beverages, non-hospital pharmacy, wholesale/retail distribution, e-commerce of consumer goods); IC3 uses a recurrent network (RNN, LSTM, GRU, DeepAR, Seq2Seq) or a foundation/language model (Chronos, TimesFM, Moirai, TimeGPT, Lag-Llama, GPT, etc.) as a proposed or compared forecasting model; IC4 primary study with empirical evaluation of the forecast. / Exclusion: E1 not about demand or sales forecasting; E2 demand that is not for consumer goods (energy, water, transport, etc.); E3 only statistical or operations-research methods; E4 language model used for a task other than forecasting; E5 sector other than consumer goods or unspecified (automotive, industrial spare parts, hospital care, manufacturing, durable goods, etc.); E6 not a demand-forecasting study (IoT or blockchain systems, prices, recommendations); E7 no recurrent network or foundation model used as a forecasting model; E8 review or other non-primary study. |
| 25 | Query strings | TITLE-ABS-KEY ( ( "demand forecast*" OR "sales forecast*" OR "demand predict*" OR "intermittent demand" OR "lumpy demand" OR "sporadic demand" OR "sparse demand" OR "spare parts" ) AND ( ( ( "LSTM" OR "long short-term memory" OR "GRU" OR "gated recurrent unit" OR "recurrent neural network*" OR "DeepAR" ) AND ( "retail" OR "consumer goods" OR "FMCG" OR "supply chain" OR "inventory" OR "distribution" OR "wholesale" OR "SKU" ) ) OR ( "intermittent demand" OR "lumpy demand" OR "sparse demand" ) OR ( "foundation model*" OR "TimeGPT" OR "Chronos" OR "TimesFM" OR "Lag-Llama" OR "Moirai" OR "MOMENT" OR "large language model*" OR "LLM*" OR "pretrained transformer*" OR "zero-shot" ) ) ) AND PUBYEAR > 2018 AND PUBYEAR < 2027 AND ( LIMIT-TO ( DOCTYPE , "ar" ) OR LIMIT-TO ( DOCTYPE , "cp" ) ) AND ( LIMIT-TO ( LANGUAGE , "English" ) OR LIMIT-TO ( LANGUAGE , "Spanish" ) ) AND NOT TITLE-ABS-KEY ( "landslide*" OR "remote sensing" OR "electricity" OR "electric load" OR "energy demand" OR "water demand" OR "traffic" ) / Run on 2 December 2026: 1161 records. |
| 26 | Search validation procedure | The string was refined in three iterations. An exploratory string returned 1827 records, about 550 of them on landslides and remote sensing. A stricter string returned 706 records but missed 45 relevant studies identified during exploration (mostly intermittent-demand studies without recurrent networks in the abstract). The final string returned 1161 records, contains all 706 records of the stricter version and recovered 10 of the 45 missed studies. |
| 27 | Other search strategies | Citation searching: 13 records identified from the studies missed by the stricter string that the final string did not retrieve were added as “records identified from other methods”, following PRISMA 2020. |
| 28 | Procedures to contact authors | Authors were not contacted. |
| 29 | Results of contacting authors | Not applicable. |
| 30 | Search expiration and repetition | The search date is 2 December 2026. If the review is submitted more than 12 months after this date, the search will be re-run with the same string and the new records will be screened with the same procedure. |
| 31 | Search strategy justification | Scopus indexes the main journals and conference proceedings in forecasting, operations research and computer science (IEEE, ACM, Elsevier, Springer, MDPI). The string combines a demand-forecasting term with three alternative conditions (recurrent network plus retail or supply-chain context; intermittent demand; foundation or language model) so that intermittent-demand and foundation-model studies are captured even without a recurrent network in the abstract. Explicit NOT terms remove frequent unrelated domains. |
| 32 | Miscellaneous search strategy details | This registration is retrospective: it is submitted after the search and screening had been completed (see item 7). Full-text retrieval relied on publisher websites, DOIs and open-access repositories (arXiv, HAL, institutional repositories); no institutional subscription was available. |

## Screening (fields 33–42)

| No. | Field | Content |
|---:|---|---|
| 33 | Screening stages | (1) Deduplication by DOI and normalized title (3 duplicates removed; 1158 records screened). (2) Phase 1: reproducible keyword rules on title, abstract and keywords applying E1–E4 (340 excluded). (3) Phase 2: abstract reading applying IC2–IC4 and E5–E8 (522 excluded). (4) Full-text retrieval (296 reports sought; 194 not retrieved) and full-text assessment of 102 reports (6 excluded; 96 included). The 13 records from citation searching followed stages 3–4 (12 excluded by sector; 1 not retrieved). |
| 34 | Screened fields / blinding | Title, abstract and author keywords in phases 1–2; full text in stage 4. Screening was not blinded to authors or journals. |
| 35 | Used exclusion criteria | E1–E4 in phase 1; E5–E8 in phase 2 and in full-text assessment (definitions in item 24). Only the first applicable criterion was recorded for each excluded record. |
| 36 | Screener instructions | Phase 2 was performed with the assistance of a large language model (Claude, Anthropic) that applied the written eligibility criteria to each abstract and recorded, for each decision, the criterion and the abstract fragment supporting it. The first author reviewed all inclusions and all uncertain cases. Records were also flagged as “priority” when they evaluated a foundation or language model or treated intermittent demand explicitly. |
| 37 | Screening reliability | The first author independently reviewed a random sample of 40 phase-2 decisions, stratified by decision and exclusion reason (16 inclusions and 24 exclusions covering E1–E8). For each record the reviewer read the title and abstract with the assisted decision hidden, applied the eligibility criteria and then compared that decision with the assisted one. Result: agreement on all 40 decisions; observed agreement = 100 % (95 % Clopper–Pearson CI: 91.2 %–100 %); Cohen’s kappa = 1.00. |
| 38 | Screening reconciliation procedure | Disagreements would have been resolved by re-reading the record against the criteria, with the human decision prevailing; none occurred in the validation sample. |
| 39 | Sampling and sample size | All records retrieved by the search were screened; no sampling was used except for the 40-record reliability sample. |
| 40 | Screening procedure justification | Keyword rules in phase 1 remove clearly out-of-scope records reproducibly. The assisted phase 2 makes it feasible for a single reviewer to screen more than 800 abstracts while keeping an auditable reason and supporting text for every decision; its reliability is estimated with the human-validated sample. |
| 41 | Data management and sharing | The screening sheet (all records, decisions, reasons and supporting fragments), the validation sample and the PRISMA flow diagram will be shared on this OSF project. |
| 42 | Miscellaneous screening details | 194 reports could not be retrieved (170 paywalled, 18 open-access downloads that could not be completed, 6 without DOI). They are reported as “reports not retrieved” in the PRISMA flow diagram and are not part of the synthesis. |

## Extraction (fields 43–51)

| No. | Field | Content |
|---:|---|---|
| 43 | Entities to extract | Standardized 27-field form: first author, year, title, source, DOI, country of first-author affiliation, sector or demand type, explicit treatment of intermittent demand, dataset, granularity, forecast horizon, models compared, use of a foundation model (and which), metrics, best model and reported result, reported improvement (%), normalized best-model family, limitations, quality indicators, basis of extraction (abstract or full text), and the five quality criteria Q1–Q5. |
| 44 | Extraction stages | Priority studies were extracted first, followed by the remaining included studies. Extraction was based on the full text. |
| 45 | Extractor instructions | The language model pre-filled the form from the full text following written definitions for each field; every pre-filled field was checked by the first author against the full text. |
| 46 | Extractor blinding | No blinding. |
| 47 | Extraction reliability | Every extracted record was verified by the first author. |
| 48 | Extraction reconciliation procedure | Discrepancies between the pre-filled form and the full text were corrected by the first author; the full text prevailed. |
| 49 | Extraction procedure justification | The fields cover the four review questions (production, methods, evaluation, gaps) and the items required by PRISMA 2020 and SWiM. |
| 50 | Data management and sharing | The extraction and quality sheets will be shared on this OSF project. |
| 51 | Miscellaneous extraction details | Highly relevant reports that could not be retrieved are mentioned only with what their abstract states, flagged with a dagger (†), and are not used for the conclusions. |

## Synthesis and quality assessment (fields 52–65)

| No. | Field | Content |
|---:|---|---|
| 52 | Planned data transformations | Model names normalized into families (LSTM, GRU, DeepAR, other RNN, CNN/TCN, Transformer, foundation/LLM, tree boosting, statistical, intermittent-demand methods); metrics grouped into scale-dependent, percentage and scaled metrics; sectors and countries harmonized. |
| 53 | Missing data | Unreported fields are coded as “not reported”; no imputation is performed. |
| 54 | Data validation | Frequencies were cross-checked between the extraction sheet and the figures and tables generated with Python. |
| 55 | Quality assessment | Five binary criteria adapted from PROBAST domains for machine-learning forecasting studies: Q1 data described and accessible; Q2 comparison with statistical or naive baselines; Q3 temporal validation without information leakage; Q4 scaled metric suitable for intermittent demand (e.g., MASE, RMSSE); Q5 significance tests or repeated runs. Score = number of criteria met: 4–5 high, 3 moderate, 0–2 low. |
| 56 | Synthesis plan | Narrative synthesis structured by review question following SWiM, complemented by frequencies and percentages (studies by year, country, sector, model family, baseline, metric, validation scheme and quality) and comparative tables of priority studies. No meta-analysis is planned because datasets, horizons and metrics are heterogeneous. |
| 57 | Criteria for conclusions / inference criteria | P1 is considered verified if fewer than 10 % of the included studies use baselines specific to intermittent demand together with scaled metrics and no study comes from Peru. Claims about model superiority are weighted by study quality. |
| 58 | Synthesist blinding | No blinding. |
| 59 | Synthesis reliability | Single synthesist; all counts are computed reproducibly from the shared extraction sheet. |
| 60 | Synthesis reconciliation procedure | Not applicable (single synthesist). |
| 61 | Publication bias analyses | No formal analysis (no meta-analysis). Two sources of bias are discussed qualitatively: the tendency of studies to declare their proposed model the best, and the restriction of the synthesis to retrievable (mostly open-access) reports. |
| 62 | Sensitivity analyses / robustness checks | Results are compared between high-quality studies and the rest, and between priority studies (foundation models or intermittent demand) and the rest. |
| 63 | Synthesis procedure justification | SWiM provides transparent reporting of syntheses without meta-analysis and is recommended by PRISMA 2020 when effect sizes cannot be pooled. |
| 64 | Synthesis data management and sharing | Analysis scripts, tables and figures will be shared on this OSF project and in the thesis repository. |
| 65 | Miscellaneous synthesis details | The review is the first phase of a master’s thesis; its gaps define the design of an applied case comparing classical methods, global LSTM/GRU and Chronos-Bolt on intermittent demand from a Peruvian FMCG distributor. |

Template: van den Akker, O. R., Peters, G.-J. Y., Bakker, C. J., et al. (2023). Increasing the transparency of systematic reviews: presenting a generalized registration form. *Systematic Reviews, 12*, 170. https://doi.org/10.1186/s13643-023-02281-7