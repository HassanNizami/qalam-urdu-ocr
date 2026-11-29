# Frozen ALTO split (documents track)

The `jugaadcolab/TrainingData` corpus has **9 volumes** under `ur/baseline/` (not 24k lines in
the converted subset; the README's 24k figure is the whole corpus, of which our converter produced
8,372 lines from 8 books). The split below is frozen before any documents claim.

| role | books | why |
|---|---|---|
| **test** | `phul_1910`, `vqait_e_hind_1864` | one late (1910) and one early (1864) volume, different printers; both were held out by the currently running fine-tune (which holds out the last 20 % of book names alphabetically), so that checkpoint has never seen them |
| **dev** | `khatun_1906_3_4` | periodical, 1906, between the test decades |
| **train** | `amrul_lughat_1891`, `azad_naseehat_1917`, `darbar_e_akbari_1922`, `fasana_ajaib_1864`, `hikayat_i_hind_1875`, `mha_aab_e_hyaat_1913` | remaining volumes |

## Contamination status

- The running fine-tune (`qalam-w48-ft`) trains on 8 books and holds out the alphabetically last
  two, which are exactly the two test books. So its checkpoint has **not** seen the test volumes and
  may be used as an initialisation.
- It **has** seen `khatun_1906_3_4`, the dev book. Any final documents model must therefore be
  retrained with `khatun` excluded from training; the current run is an init, not the final model.
- The same volume must not appear twice in the split under a different edition. Recorded check:
  no duplicate titles in the nine.

## Reporting rule

- Documents claim = historical printed Urdu (1860-1940), CER on these two held-out books.
- IIIT-Urdu (1,610 lines, CC BY 4.0, testing-only) is reported as an out-of-domain secondary number,
  published even if it loses.
- UTRSet-Real is internal only, because it is CC BY-NC and the release may be commercial.
- EasyOCR must be rerun on the full test books and the full IIIT split with the same scoring script
  before any comparison is printed. The 38.56 % figure is a 200-line sample, not a citable baseline.
