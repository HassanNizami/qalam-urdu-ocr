# Which Urdu book sources can we legally train a commercial OCR model on?

## Question
Find Urdu-language book sources (URLs) whose rights permit training a *proprietary* OCR model, and rank them by
(a) how many pre-1930 / public-domain Urdu books they hold, (b) whether their terms allow commercial use,
(c) whether they expose bulk access (API, dump, IIIF, MARC) rather than requiring human browsing.

## Why it matters now
The Pro tier makes no permissive-provenance claim, but a false provenance claim is off the table and a
public-domain source is still cheaper to defend than an unlicensed one. Our current harvest is archive.org-only
(11,888 items). Any source that is (i) genuinely PD, (ii) bulk-accessible and (iii) not archive.org is new value.

## Facets
f1  archive.org: what does its metadata/licence field actually say, and what is bulk-accessible (dumps, APIs)?
f2  Rekhta: what do its terms of use say about copying/scraping and commercial use?
f3  Ganjoor: licence and access model for Urdu/Persian poetry books.
f4  HathiTrust: PD determination method, full-text access rules, bulk/HTRC availability.
f5  Google Books: any API for full text of PD works? What do the terms allow?
f6  Wikimedia Commons / Wikisource (Urdu): licence terms, scale, and whether OCR training is permitted.
f7  Regional/Pakistani libraries and digital collections (Punjab Digital Library, National Library of Pakistan, Dar-ul-Ishaat, Bazm-e-Ilm-o-Fann, Urdu Academy): terms and access.
f8  Legal basis: does copyright subsist in a *scan* of a public-domain book (Bridgeman v Corel, UK/EU position)?
f9  Adversarial: which of these sources have restricted or taken down bulk use, or claim database rights over OCR?

## Source classes per facet
primary: terms-of-use pages, licence metadata, API docs, institutional policy
academic/legal: Bridgeman, UK IPO guidance on digitised PD works, EU DSM Art. 14
practitioner: OCR/ML datasets papers naming Urdu sources
adversarial: complaints, cease-and-desist reports, licence-changer announcements

## Falsifiers
- 'X is public domain' is falsified if X's terms forbid commercial use or X's works are merely PD in one jurisdiction.
- 'X is bulk-accessible' is falsified if the API/terms cap downloads or forbid automated retrieval.
- 'X adds new books' is falsified if the holdings are the same archive.org scans under a different portal.

## Out of scope
Paid commercial licensing deals; physical-only archives; non-Urdu scripts.
