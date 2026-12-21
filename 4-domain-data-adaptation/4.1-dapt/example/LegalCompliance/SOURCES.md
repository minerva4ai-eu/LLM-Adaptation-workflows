# Sources for the legal-compliance DAPT corpus

Target: ~450-500M domain tokens (EN+FR) + ~15% general replay. Token figures are the dataset cards' own counts
(their tokenizers differ from Qwen's): treat as +-30%. Real counts: `data/processed/legal/stats.json`.
Status: **tested** = covered by tests here, **verify** = depends on a live site / dataset layout I could not reach.

| Source | Role | ~Tokens | Licence | How | Status |
|---|---|---|---|---|---|
| AI Act, GDPR, LED, ePrivacy, DSA, DMA, Data Act, NIS2, CRA, PLD, Platform Work... (EN, + FR for 7) | domain x3 | ~3-5M | EUR-Lex reuse (attribution) | `celex` via Cellar API | downloader **tested**; CELEX ids from memory, a wrong id is reported not hidden |
| CJEU key judgments (Schrems II, SCHUFA, Dun & Bradstreet, Meta v BKartA...) | domain x3 | <1M | EUR-Lex reuse | `celex` | same |
| EC AI Act guidelines (AI-system definition, prohibited practices, GPAI) | domain x3 | <1M | EC reuse | `url` + `discover` | direct PDF url found online; discovery **verify** |
| EDPB guidelines / opinions | domain x3 | ~1-2M | EDPB notice | `discover` | **verify** layout + licence |
| CNIL web guidance | domain x2 | ~1M | **CC BY-ND 4.0** | `sitemap` | **verify**; ND = no derivatives: get legal advice before training |
| CNIL deliberations (DILA) | domain x2 | ~tens of M | Licence Ouverte 2.0 | `index` -> tar.gz XML | **verify** archive name + XML tags |
| EU legislation EN (Pile of Law `eurlex`) | domain | 401M (cap 200M) | CC BY-NC-SA 4.0 | HF stream | **verify** id / script-based loader |
| ECHR case law EN (`echr`) | domain | 28M | CC BY-NC-SA 4.0 | HF stream | verify |
| European Parliament EN (`euro_parl`) | domain | 71M (cap 25M) | CC BY-NC-SA 4.0 | HF stream | verify |
| EU legislation FR (MultiLegalPile `fr_legislation`, jurisdiction EU) | domain | up to 120M | CC BY-NC-SA 4.0 overall | HF stream + `where` | **verify** field name `jurisdiction` |
| Cour de cassation (CASS), Conseil d'Etat (JADE) | domain | 40M each (cap) | Licence Ouverte 2.0 | `index` -> tar.gz XML | verify |
| FineWeb-Edu (EN), FineWeb-2 `fra_Latn`, Wikipedia EN/FR | **replay** 40/30/15/15% | ~80M | ODC-By / CC BY-SA | HF stream, only as far as needed | verify ids |

Not included on purpose: US-centric legal text (Pile of Law US parts, 10x larger, off-target), the full MultiLegalPile
(689 GB, 24 languages), LEGI (huge, many duplicate article versions; add it by code if you need French codes).

## Licensing, in one paragraph
Pile of Law / MultiLegalPile are **non-commercial** (CC BY-NC-SA 4.0 overall; some subsets are more permissive), and
CNIL web text is **no-derivatives**. If the model will be used commercially, drop those sources (or use the
commercial variant of MultiLegalPile) and re-check the EU text-and-data-mining rules. This is not legal advice.

## Legislation changes over time
The AI Act is being amended in 2026 (a "Digital Omnibus" adds prohibitions applying from 2 Dec 2026), so a corpus of
original texts alone teaches a stale law. Add the consolidated versions / amending acts to the `celex` list, and keep the
publication date in the manifest: your evaluation must use the version in force on the scenario date.
