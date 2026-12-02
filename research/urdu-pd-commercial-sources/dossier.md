# Which Urdu book sources can we legally train a commercial OCR model on?

## Answer (confidence: medium-high on the negatives, medium on the positives)

**No new commercially clean bulk Urdu corpus was found.** The Urdu digital-library ecosystem is
overwhelmingly non-commercial or permission-gated:

- **Rekhta** — explicitly forbids redistribution, commercial use and automated access without written approval (c1-c3).
- **Ganjoor** — says it has *not* verified rights and that free access does **not** imply public domain (c6).
- **Panjab Digital Library** — requires custodian permission for "commercial or derivative use" and cannot grant it itself (c7).
- **urdusoftbooks.com** — CC BY-NC, non-commercial (c8).
- **LREC 2026 "Diachronic Urdu" corpus** (3.2 GB, 18th-19th c., the one genuinely new bulk Urdu OCR dataset) — **CC BY-NC-SA 4.0** (c9). Non-commercial.
- **HathiTrust** — forbids automated bulk download outside Hathifiles/Datasets, and its Data API is "not large-scale retrieval" (c4-c5).

What remains usable for a commercial model:

1. **archive.org public-domain items** — the source we already harvest (11,888 items). Right: per-item `rights` metadata, not the site licence. Caveat: `NOT_IN_COPYRIGHT` is a *possible status* flag, not a grant (c13).
2. **Wikisource** (CC BY-SA 4.0 for transcriptions, PD-only content) — legally clean, but small for Urdu.
3. **Scans of PD works are not themselves separately protected** in the US (Bridgeman line of reasoning, c11) or the EU (DSM Art. 14, c12), so a faithful scan of a pre-1929 book adds no new copyright — which is what makes archive.org PD scans defensible.

## Claims

| id | claim | source | confidence | status |
|---|---|---|---|---|
| c1 | Rekhta forbids redistribution without written authorisation | rekhta.org/CMS/Disclaimer | high | verified |
| c2 | Rekhta requires written approval for commercial use | same | high | verified |
| c3 | Rekhta forbids robots/spiders/offline readers | same | high | verified |
| c4 | HathiTrust forbids automated bulk download except Hathifiles/Datasets | hathitrust.org AUP | high | verified |
| c5 | HathiTrust Data API is burst-only, not for datasets | hathitrust.org data-api-v2.pdf | high | verified |
| c6 | Ganjoor has not verified rights; free access ≠ PD | ganjoor.net/faq?id=21 | high | verified |
| c7 | PDL needs custodian permission for commercial/derivative use | panjabdigilib.org/policy | high | verified |
| c8 | urdusoftbooks content is CC BY-NC | urdusoftbooks.com terms | high | verified |
| c9 | LREC 2026 Urdu corpus is CC BY-NC-SA 4.0 | github clekics/diachronic-urdu-corpus LICENSE | high | verified |
| c10 | Wikisource: contributions CC BY-SA 4.0, PD-only, no fair use | en.wikisource.org copyright policy | high | verified |
| c11 | Faithful scan of a PD work lacks US copyright originality | Bridgeman v Corel (Justia) | medium | single-source |
| c12 | EU: faithful reproductions of PD visual works unprotected | EUR-Lex 2019/790 recital 53 | high | single-source |
| c13 | archive.org NOT_IN_COPYRIGHT is a possible-status flag, not a grant | archive.org forum post | medium | single-source |

## Where sources disagree

- **"Public domain" vs "free to read".** Ganjoor and PDL both offer free access while disclaiming that access implies PD (c6, c7). Treating "free to view" as "free to train" is the single most common error in this space.
- **archive.org's own signals conflict.** The site licence says "public domain" per item, while its `rights` field is documented as a *possible* status and community threads note items with no flag at all (c13).

## What would change this answer

- A licence grant from Rekhta or PDL for commercial/derivative use (both explicitly invite a written request).
- A CC BY (not NC) Urdu OCR corpus of comparable size appearing.
- Evidence that a NC corpus's *licence* cannot reach a model trained on it would lower the stakes, but that is unresolved law, not a fact I can cite.

## Unknowns / could not verify

- **Wikimedia Commons** licence page could not be fetched (DNS failure twice); the Wikisource policy links to it and states the same free-licence-only rule, so the claim is inferred, not read.
- **National Library of Pakistan** digitisation project: news coverage confirms it exists (Arab News, 2025-04-02) but no terms page or bulk access was found.
- **Number of Urdu PD items on Wikisource**: not counted; likely small relative to archive.org.
- Saturation was **not** reached per the skill's criterion (3+ independent sources/facet). The negatives rest on the operators' own terms pages, which is the strongest possible evidence for "what this site permits", but they are single-domain by definition.

## Sources (verbatim quotes)

1. https://www.rekhta.org/CMS/Disclaimer — "You agree not to distribute in any medium any part of the Service or the Content without Rekhta’s prior written authorization."
2. https://www.rekhta.org/CMS/Disclaimer — "You agree not to use the Service for any of the following commercial uses unless you obtain Rekhta’s prior written approval"
3. https://www.rekhta.org/CMS/Disclaimer — "You agree not to use or launch any automated system, including without limitation, "robots," "spiders," or "offline readers,""
4. https://www.hathitrust.org/the-collection/terms-conditions/acceptable-use-policy/ — "Attempt by any means to automate download of material from HathiTrust or otherwise attempt to obtain material from HathiTrust in bulk"
5. https://www.hathitrust.org/sites/www.hathitrust.org/documents/hathitrust-data-api-v2.pdf — "The API is meant for burst activities and not large-scale retrieval of content (e.g., for datasets)."
6. https://ganjoor.net/faq?id=21 — "در هر شکل نمی‌توانید به اتکای دسترسی رایگان به داده‌های اثر از طریق گنجور فرض کنید اثر فاقد حق تألیف است"
7. https://panjabdigilib.org/policy — "Commercial or derivative use ... PDL facilitates the process but cannot grant such permissions itself."
8. https://www.urdusoftbooks.com/p/terms-of-use.html — "available under a Creative Commons Attribution Non-Commercial License"
9. https://github.com/clekics/diachronic-urdu-corpus — LICENSE file: "https://creativecommons.org/licenses/by-nc-sa/4.0/deed.en"
10. https://en.wikisource.org/wiki/Wikisource:Copyright_policy — "all user contributions to Wikisource are released under the Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)"
11. https://law.justia.com/cases/federal/district-courts/FSupp2/25/421/2325910/ — "whether copyright subsists in Bridgeman's transparencies is a question of United Kingdom law"
12. https://eur-lex.europa.eu/eli/dir/2019/790/oj/eng — "Certain reproductions of works of visual arts in the public domain should, therefore, not be protected by copyright or related rights."
13. https://archive.org/post/441525/no-info-about-copyright — "Possible copyright status: NOT_IN_COPYRIGHT"
