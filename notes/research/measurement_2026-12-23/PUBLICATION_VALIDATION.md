# Publication validation

The completed investigation had already received independent methods, code and results reviews for all three analyses. This publication pass checks that the public package preserves that work while making local paths explicit.

All 40 existing synthetic tests passed after the portability edits. Source comparison found no change to estimation, scoring, resampling, qualification or exclusion logic. Crafting metadata-only checks passed for all four models without decoding numerical scores; absent or invalid exclusion metadata was rejected. The revised core report generator reproduced the original Markdown and three PNG figures byte for byte. The three regenerated PDFs differed only in creation date; the published PDFs are the original files.

Independent publication review compared the package with the completed archive, checked the code changes and identified provenance fields containing local infrastructure information. The public copies replace only those path/hostname strings in the two affected metrics files. The crafting manifest uses a logical exclusion filename. The paired item table, threshold table, all scientific numerical fields and six figure files remain unchanged. The file map records original and public digests, rather than claiming path-adapted files have the original run hashes.

Historical reviews retain their original findings and qualifications. Local paths and coordination sentences are removed, and example commands now refer to explicit output and exclusion paths. Current reproduction instructions are in [PUBLIC_CODE_CHANGES.md](PUBLIC_CODE_CHANGES.md). The historical archive verification record is separate from the newly generated public checksums.

No new model calls, GPU runs, data collection or statistical contrasts were performed for publication. Full numerical analyses were not rerun: the completed and reviewed estimates are being published, with tests, metadata checks and figure regeneration validating the limited packaging changes.
