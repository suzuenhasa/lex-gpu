> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# lex-gpu

**Zero-dependency CUDA C++17 Historical Linguistics Engine for Global Phonetic Alignment, Cognate Detection, and Automated Sound-Law Discovery (inspired by `LingPy` / `LexStat`).**

## Why This Exists

Computational historical linguistics (e.g., `LingPy` / `LexStat`, List 2012) aligns IPA phonetic strings across hundreds to thousands of languages using articulatory Needleman–Wunsch dynamic programming and semantic-shuffled permutation nulls to separate true cognates and regular sound correspondences from chance similarity. Almost all existing tools run single-threaded on CPU.

`lex-gpu` moves the entire alignment + permutation-null + traceback sound-correspondence matrix onto GPU with zero external dependencies (0 compiler warnings):
- **Mode 0 (`lang_pair_lexstat_kernel`):** Evaluates all-vs-all language pairs across all concepts + $K$ semantic-shuffled null shifts simultaneously (`128` threads/pair), outputting matched similarity, null similarity, exact $Z$-score, and cognate fraction.
- **Mode 1 (`sound_law_matrix_kernel`):** Runs exact Needleman–Wunsch traceback in parallel to accumulate $32 \times 32$ attested vs. null phoneme-alignment counts and log-odds sound-law matrices $\text{LOD}(s_a \leftrightarrow s_b)$.

## Real Global Linguistics Benchmarks (Lexibank / CLDF)

| Dataset | Scope | Total Phonetic Alignments | `lex-gpu` (RTX 2070) | Throughput | CPU Parity / Speedup | Blind Accuracy |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: |
| **NorthEuraLex** | 107 Eurasian langs × 1,016 IPA concepts (5,671 pairs) | **63.38M** | **0.136 s** | **465.8M / s** | `max_err = 1.84e-08` (**17,318×** vs. CPU Python) | **AUROC = 0.9226** |
| **ASJP v20 Global** | 2,000 world langs across 266 families (1,999,000 pairs) | **999.50M** | **0.524 s** | **1.91 BILLION / s** | All-vs-all world sweep in half a second | **92.75%** 1-NN family recovery |
| **Automated Sound-Law Discovery** | 6 language pairs × 1,016 concepts + traceback | — | **0.0078 s** | — | Blindly rediscovered the **High German Consonant Shift** | `TH↔D (+3.71)`, `D↔T (+1.64)`, `W↔F (+1.64)`, `T↔TS (+1.43)`, `S↔Z (+1.11)` |

### Cross-Family Ancient Contact & Loanword Highlights (NorthEuraLex)
Blind semantic-vs-null $Z$-scores surfaced canonical historical contact corridors without prior family labels:
- **Western Farsi (IE) ↔ Northern Uzbek (Turkic):** `Z = +27.0`
- **Komi-Permyak (Uralic) ↔ Russian (IE):** `Z = +26.6`
- **North Azerbaijani (Turkic) ↔ Lezgian (Nakh-Daghestanian):** `Z = +24.5`
- **Bengali (IE) ↔ Malayalam (Dravidian):** `Z = +23.3`
- **Finnish (Uralic) ↔ Norwegian / Swedish / Danish / Icelandic / Latvian (IE):** `Z = +9.9 to +11.1`

## Build & Run
```bash
make ARCH=sm_75
python3 run_lex_gpu.py
```

## License
GNU General Public License v3.0 (GPL-3.0) — aligned with `lingpy/lingpy`.

## Interactive World & Eurasian Contact Map
Open [`global_language_contact_map.html`](global_language_contact_map.html) offline in any browser (zero external dependencies) to explore all **2,000 world languages** (266 families) and click any of the **107 Eurasian languages** to inspect GPU-discovered prehistoric core vs. loanword contact arcs.
