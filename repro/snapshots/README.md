# Pinned source snapshots of studies whose code is not on `main`

Six studies reported in the course report were developed on branches that were never merged into `main`, so the rest of this archive does not contain their exact code. Each file here is `git archive` of one commit, restricted to `wf/ scripts/ pace/ tests/ pyproject.toml README.md`, under a top folder `<study>-<commit>/`. They need no git: `tar -xzf repro/snapshots/<file> -C /tmp` and run from that folder (for example `cd /tmp/optionc-01cad81 && python -m wf.runs optionc_analysis`, given the run folders under its `runs/`). Do not mix a snapshot's `wf/` with the top-level `wf/` in one Python process; the per-item recompute scripts in `repro/secondary/` run snapshot code in a subprocess.

`design_notes/` holds each study's design note exactly as it stood at its freeze tag (and, for TextCraft round 3, at its final deviation tag); the copies under `notes/` on `main` may have been edited afterwards.

| File | Commit (tag) | What ran at it | Report |
| --- | --- | --- | --- |
| `families-waveb-de8312f.tar.gz` | `de8312f` (`families-waveb-design-refrozen-2026-11-25`) | wave B design as re-frozen before scoring; wave B scoring of every model except Gemma 4, and the serve2 rescorings of the five older references | Figure 4, lower half; Section 7 |
| `families-waveb-0ef4672.tar.gz` | `0ef4672` (`families-waveb-deviation-attn-float32-2026-11-25`) | wave B scoring of Gemma 4 under deviation D-B1 and the final analysis (CPU job 7370332) | Figure 4, lower half; Section 7 |
| `optionc-54cb71e.tar.gz` | `54cb71e` (`optionc-design-frozen-2026-11-22`) | Option C smoke and step-0 checks | Section 8 |
| `optionc-2a86683.tar.gz` | `2a86683` | Option C closed-loop runs (observation and yes/no readouts) and the main analysis | Section 8; Figure 5 rows 1–2, 9–10; Table 7 |
| `optionc-01cad81.tar.gz` | `01cad81` | Option C analysis including the argmax-rule run (job 7295370) | Section 8 |
| `tau-auth-f70b285.tar.gz` | `f70b285` (`tau-auth-design-frozen-2026-11-22`) | τ-bench authorization scoring and analysis | Section 6, "coherent inference" |
| `tau-auth-a70e652.tar.gz` | `a70e652` (`tau-auth-ext-llama32-2026-11-25`) | Llama-3.2-3B extension | Section 6 |
| `tau-families-a078a8d.tar.gz` | `a078a8d` (`tau-families-design-frozen-2026-11-23`) | τ-bench model families scoring and analysis | Section 7; Table 6, τ rows |
| `textcraft-r2-4ccf84b.tar.gz` | `4ccf84b` (`textcraft-r2-design-frozen-2026-11-23`) | TextCraft round 2 scoring and analysis | Section 7; Table 6 |
| `textcraft-r3-0d6f460.tar.gz` | `0d6f460` (`textcraft-r3-design-frozen-2026-11-23`) | TextCraft round 3 scoring | Section 7; Table 6 |
| `textcraft-r3-98dfbbf.tar.gz` | `98dfbbf` (`textcraft-r3-deviation-t1-2026-11-23`) | TextCraft round 3 thinking arm and Gemma-4-E4B extension | Table 6 (descriptive rows) |
| `textcraft-r3-f0ac203.tar.gz` | `f0ac203` (`textcraft-r3-deviation-g2a-2026-11-26`) | TextCraft round 3 final analysis | Section 7; Table 6 |

The commits, tags and branches are also in the public repository (`git fetch --tags`; branches `families-waveb`, `families-waveb-serve2-rescore`, `optionc`, `tau-auth`, `tau-families`, `textcraft-r2`, `textcraft-r3*`), but the snapshots make the archive self-contained. Checksums are in `repro/SHA256SUMS`.
