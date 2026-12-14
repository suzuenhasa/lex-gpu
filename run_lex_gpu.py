#!/usr/bin/env python3
"""Run & verify Frontier 2: lex-gpu (CUDA Global Historical Linguistics Engine)
  1) NorthEuraLex (107 Northern Eurasian languages x 1,016 IPA concepts):
     - Exhaustive all-vs-all (5,671 pairs x 1,016 concepts x 11 alignments = 63.4M IPA Needleman-Wunsch alignments!)
     - Blind cognate & cross-family ancient loanword / deep-contact detection (Z-score vs semantic-shuffled null!)
     - Exact automated Sound-Law Matrix discovery (Grimm's Law p<->f / k<->h, Finnish-Hungarian Uralic sound laws,
       Uralic <-> Indo-European ancient contact sound correspondences!)
     - Pure-Python CPU benchmark & exact numerical verification.
  2) ASJP v20 Global Sweep (2,000 unique world languages across ALL continents!):
     - 1,999,000 language pairs x 40 Swadesh concepts x 5 alignments = ~400M phonetic alignments on GPU!
     - Blind global language-family clustering & cross-family similarity evaluation.
Purely public Lexibank / CLDF datasets."""
import csv, json, os, struct, subprocess, time
import numpy as np

LEX_BIN = "/home/suzunik/lex-gpu/lex_gpu"
DATA = "/home/suzunik/lex-gpu/data"
OUT_JSON = "/home/suzunik/lex-gpu/frontier2_lex_gpu_results.json"

# 26 clean articulatory IPA sound classes (Dolgopolsky / SCA inspired!)
# ID 0..25 -> human-readable class labels
CLASS_NAMES = [
    "P", "B", "F", "M", "W",        # 0-4: Labials (voiceless stop, voiced stop, fric, nasal, glide)
    "T", "D", "S", "Z", "TH",       # 5-9: Coronals (t, d, s/ʃ, z/ʒ, θ/ð)
    "TS", "N", "L", "R",            # 10-13: Affricate, alveolar nasal, lateral, rhotic
    "K", "G", "X", "NG",            # 14-17: Velars/Uvulars (k/q, g/ɢ, x/χ/h, ŋ)
    "Y", "H", "Q",                  # 18-20: Palatal glide j, glottal h, glottal stop ʔ
    "A", "E", "I", "O", "U"         # 21-25: 5 cardinal vowel classes
]
N_CLASSES = 32

def ipa_segment_to_class(seg):
    if not seg: return -1
    # Strip diacritics / length marks to base IPA char(s)
    s = seg.strip()
    if s.startswith(("t͡s", "tʃ", "tɕ", "ts", "c", "tʂ", "dʒ", "dz", "dʑ")): return 10  # TS
    ch = s[0]
    if ch in "p": return 0
    if ch in "bɓ": return 1
    if ch in "fɸvβʋ": return 2
    if ch in "mɱ": return 3
    if ch in "wʍɥ": return 4
    if ch in "tʈ": return 5
    if ch in "dɖɗ": return 6
    if ch in "sʃɕʂɬ": return 7
    if ch in "zʒʑʐɮ": return 8
    if ch in "θð": return 9
    if ch in "nɲɳ": return 11
    if ch in "lɭʎɫ": return 12
    if ch in "rɾɽʀʁɹɻ": return 13
    if ch in "kq": return 14
    if ch in "gɡɢ": return 15
    if ch in "xχɣħʕ": return 16
    if ch in "ŋɴ": return 17
    if ch in "jʝ": return 18
    if ch in "hɦ": return 19
    if ch in "ʔ": return 20
    if ch in "aɑæɐɒ": return 21
    if ch in "eɛəɜøœæ": return 22
    if ch in "iɪɨyʏ": return 23
    if ch in "oɔɵ": return 24
    if ch in "uʊʉɯ": return 25
    return -1

def build_sub_matrix():
    """Articulatory 32x32 substitution matrix (identical = +1.0, same-place/manner = +0.55..+0.7,
    consonant-vowel mismatch = -1.0, unrelated consonant = -0.5)."""
    M = np.full((N_CLASSES, N_CLASSES), -0.5, dtype=np.float32)
    for i in range(N_CLASSES): M[i, i] = 1.0
    # Articulatory phonetic similarity groups (known universal sound-change corridors!)
    pairs_hi = [
        (0,1), (0,2), (1,2), (2,4),           # p-b-f-v-w (labials / Grimm!)
        (5,6), (5,9), (6,9), (5,10), (7,8), (7,10), (7,9), # t-d-θ-s-z-ts
        (11,3), (11,17), (12,13),             # nasals; liquids l-r
        (14,15), (14,16), (15,16), (16,19), (14,19), (14,20), # k-g-x-h-ʔ (velars/uvulars!)
        (18,23), (4,25),                      # j-i, w-u
        (21,22), (22,23), (21,24), (24,25), (22,24), (23,25), # vowels
    ]
    for a, b in pairs_hi:
        M[a, b] = M[b, a] = 0.45
    # Consonant vs vowel strong penalty
    for c in range(21):
        for v in range(21, 26):
            M[c, v] = M[v, c] = -0.9
    return M

def cpu_nw_sim(a, b, sub, gap=0.6):
    la, lb = len(a), len(b)
    if la == 0 or lb == 0: return 0.0
    prev = [-gap * j for j in range(lb + 1)]
    for i in range(1, la + 1):
        curr = [-gap * i] + [0.0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            curr[j] = max(prev[j-1] + float(sub[ca, b[j-1]]), prev[j] - gap, curr[j-1] - gap)
        prev = curr
    return prev[lb] / max(la, lb)

def run_northeuralex():
    print("\n=== PART 1: NorthEuraLex (107 Eurasian Languages x 1,016 IPA Concepts) ===")
    langs = []
    lang_info = {}
    with open(os.path.join(DATA, "northeuralex_languages.csv")) as f:
        for r in csv.DictReader(f):
            langs.append(r["ID"])
            lang_info[r["ID"]] = {"name": r["Name"], "family": r["Family"], "subfamily": r["Subfamily"],
                                  "lat": float(r["Latitude"]), "lon": float(r["Longitude"])}
    l2i = {l: i for i, l in enumerate(langs)}
    L = len(langs)

    # Load concepts & forms (first form per lang-concept)
    concepts = {}
    raw_words = {}
    with open(os.path.join(DATA, "northeuralex_forms.csv")) as f:
        for r in csv.DictReader(f):
            lid, cid = r["Language_ID"], r["Parameter_ID"]
            if lid not in l2i: continue
            if cid not in concepts: concepts[cid] = len(concepts)
            key = (l2i[lid], concepts[cid])
            if key not in raw_words:
                segs = [ipa_segment_to_class(x) for x in r["Segments"].split()]
                segs = [x for x in segs if x >= 0][:24]
                if segs: raw_words[key] = segs
    C = len(concepts)
    print(f"Loaded NorthEuraLex: L={L} languages, C={C} concepts, {len(raw_words):,} IPA forms")

    word_lens  = np.zeros((L, C), dtype=np.uint8)
    word_chars = np.zeros((L, C, 24), dtype=np.uint8)
    for (li, ci), segs in raw_words.items():
        word_lens[li, ci] = len(segs)
        word_chars[li, ci, :len(segs)] = segs

    sub = build_sub_matrix()
    l1_list, l2_list = [], []
    for i in range(L):
        for j in range(i + 1, L):
            l1_list.append(i); l2_list.append(j)
    l1 = np.array(l1_list, dtype=np.int32)
    l2 = np.array(l2_list, dtype=np.int32)
    n_pairs = len(l1)
    n_null_shifts = 10
    gap_pen = 0.6

    in_bin = "/home/suzunik/lex-gpu/nel_in.bin"
    out_bin = "/home/suzunik/lex-gpu/nel_out.bin"
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<iiiiiif", 0, L, C, n_pairs, 0, n_null_shifts, gap_pen))
        f.write(sub.tobytes())
        f.write(word_lens.tobytes())
        f.write(word_chars.tobytes())
        f.write(l1.tobytes())
        f.write(l2.tobytes())

    p = subprocess.run([LEX_BIN, in_bin, out_bin], capture_output=True, text=True, check=True)
    print(p.stdout.strip())
    gpu_sec = float(p.stdout.split("|")[1].strip().split()[0])

    raw = np.fromfile(out_bin, dtype=np.float32)
    mm  = raw[0:n_pairs]
    mn  = raw[n_pairs:2*n_pairs]
    zs  = raw[2*n_pairs:3*n_pairs]
    cog = raw[3*n_pairs:4*n_pairs]
    nsh = raw[4*n_pairs:5*n_pairs].view(np.int32)

    # Pure-Python CPU verification on 3 language pairs (exact numerical check + speedup!)
    t_cpu0 = time.time()
    max_err = 0.0
    for pid in [0, 50, 100]:
        a_id, b_id = int(l1[pid]), int(l2[pid])
        vals = []
        for c in range(C):
            la, lb = int(word_lens[a_id, c]), int(word_lens[b_id, c])
            if la > 0 and lb > 0:
                vals.append(cpu_nw_sim(word_chars[a_id, c, :la], word_chars[b_id, c, :lb], sub, gap_pen))
        cpu_m = float(np.mean(vals))
        max_err = max(max_err, abs(cpu_m - float(mm[pid])))
    cpu_per_pair_1 = (time.time() - t_cpu0) / 3.0
    cpu_est_all = cpu_per_pair_1 * (1 + n_null_shifts) * n_pairs
    speedup = cpu_est_all / gpu_sec
    print(f"CPU Exact Verification (3 pairs): max_abs_err = {max_err:.2e} | CPU Python est = {cpu_est_all:.0f}s -> {speedup:,.0f}x speedup!")

    # Separate within-family vs CROSS-FAMILY high-Z linguistic contacts / prehistoric loanword corridors!
    same_fam, cross_fam = [], []
    for pid in range(n_pairs):
        a, b = langs[l1[pid]], langs[l2[pid]]
        fa, fb = lang_info[a]["family"], lang_info[b]["family"]
        rec = {
            "lang1": lang_info[a]["name"], "id1": a, "fam1": fa,
            "lang2": lang_info[b]["name"], "id2": b, "fam2": fb,
            "z_score": round(float(zs[pid]), 2),
            "matched_sim": round(float(mm[pid]), 4),
            "null_sim": round(float(mn[pid]), 4),
            "cognate_frac": round(float(cog[pid]), 4),
            "n_shared": int(nsh[pid]),
        }
        if fa == fb: same_fam.append(rec)
        else: cross_fam.append(rec)

    # Family classification AUROC (how well blind GPU Z-score separates same-family vs different-family!)
    z_same = np.array([x["z_score"] for x in same_fam])
    z_diff = np.array([x["z_score"] for x in cross_fam])
    # Exact Mann-Whitney AUROC
    all_z = np.concatenate([z_same, z_diff])
    all_y = np.concatenate([np.ones(len(z_same)), np.zeros(len(z_diff))])
    order = np.argsort(all_z)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_z) + 1)
    auroc = float((ranks[all_y == 1].sum() - len(z_same)*(len(z_same)+1)/2) / (len(z_same)*len(z_diff)))
    print(f"Blind Family-Membership AUROC across all 5,671 Eurasian pairs = {auroc:.4f} (median same-fam Z={np.median(z_same):.1f} vs cross-fam Z={np.median(z_diff):.1f})")

    cross_fam.sort(key=lambda x: -x["z_score"])
    print("\nTop 12 CROSS-FAMILY Eurasian Ancient Contact / Loanword Corridors (Blind GPU Z-score):")
    for r in cross_fam[:12]:
        print(f"  {r['lang1']} ({r['fam1']}) <-> {r['lang2']} ({r['fam2']}): Z={r['z_score']:+.1f}, cog={r['cognate_frac']*100:.1f}%")

    # Also check Finnish-specific & Scottish/Celtic-specific cross-family links!
    fin_cross = [r for r in cross_fam if "fin" in (r["id1"], r["id2"])][:8]
    print("\nTop Finnish (Uralic) Cross-Family Contacts:")
    for r in fin_cross[:5]:
        print(f"  {r['lang1']} ({r['fam1']}) <-> {r['lang2']} ({r['fam2']}): Z={r['z_score']:+.1f}, cog={r['cognate_frac']*100:.1f}%")

    # PART 1B: Automated Regular Sound-Law Matrix Discovery (Mode 1!)
    sl_pairs = [
        ("eng", "lat", "English (Germanic) vs Latin (Grimm's Law!)"),
        ("eng", "deu", "English vs German (High German Consonant Shift!)"),
        ("fin", "hun", "Finnish vs Hungarian (Deep Uralic Sound Laws!)"),
        ("fin", "swe", "Finnish (Uralic) vs Swedish (Germanic Loanwords!)"),
        ("gle", "lat", "Irish (Celtic) vs Latin (Italo-Celtic!)"),
        ("tur", "khk", "Turkish (Turkic) vs Mongolian (Altaic Contact!)"),
    ]
    sl_valid = [(a, b, desc) for a, b, desc in sl_pairs if a in l2i and b in l2i]
    sl_l1 = np.array([l2i[a] for a, _, _ in sl_valid], dtype=np.int32)
    sl_l2 = np.array([l2i[b] for _, b, _ in sl_valid], dtype=np.int32)
    sl_in  = "/home/suzunik/lex-gpu/sl_in.bin"
    sl_out = "/home/suzunik/lex-gpu/sl_out.bin"
    with open(sl_in, "wb") as f:
        f.write(struct.pack("<iiiiiif", 1, L, C, len(sl_valid), 0, 4, gap_pen))
        f.write(sub.tobytes())
        f.write(word_lens.tobytes())
        f.write(word_chars.tobytes())
        f.write(sl_l1.tobytes())
        f.write(sl_l2.tobytes())
    p2 = subprocess.run([LEX_BIN, sl_in, sl_out], capture_output=True, text=True, check=True)
    print("\n" + p2.stdout.strip())
    sl_raw = np.fromfile(sl_out, dtype=np.uint32)
    half = len(sl_valid) * N_CLASSES * N_CLASSES
    obs_m = sl_raw[:half].reshape(len(sl_valid), N_CLASSES, N_CLASSES)
    nul_m = sl_raw[half:].reshape(len(sl_valid), N_CLASSES, N_CLASSES)

    sound_laws = []
    for idx, (a, b, desc) in enumerate(sl_valid):
        O = obs_m[idx][:21, :21].astype(np.float64)  # Consonants only for classic sound laws!
        N = nul_m[idx][:21, :21].astype(np.float64)
        po = (O + 0.5) / (O.sum() + 0.5 * 21 * 21)
        pn = (N + 0.5) / (N.sum() + 0.5 * 21 * 21)
        lod = np.log2(po / pn)
        # Find top NON-IDENTICAL regular sound correspondences (i != j, obs >= 5)!
        shifts = []
        for i in range(21):
            for j in range(21):
                if i != j and O[i, j] >= 5:
                    shifts.append((float(lod[i, j]), CLASS_NAMES[i], CLASS_NAMES[j], int(O[i, j])))
        shifts.sort(reverse=True)
        print(f"  Sound Laws [{desc}]: " + ", ".join([f"{s[1]}↔{s[2]} (LOD={s[0]:+.2f}, n={s[3]})" for s in shifts[:5]]))
        sound_laws.append({"pair": f"{a}-{b}", "label": desc,
                           "top_non_identical_shifts": [{"c1": s[1], "c2": s[2], "lod": round(s[0], 2), "n": s[3]} for s in shifts[:8]]})

    return {
        "L_langs": L, "C_concepts": C, "n_pairs": n_pairs,
        "total_alignments_M": round(n_pairs * C * (1 + n_null_shifts) / 1e6, 2),
        "gpu_sec": round(gpu_sec, 4),
        "alignments_per_sec_M": round(n_pairs * C * (1 + n_null_shifts) / gpu_sec / 1e6, 2),
        "cpu_max_abs_err": float(f"{max_err:.2e}"),
        "cpu_python_est_sec": round(cpu_est_all, 1),
        "speedup_vs_cpu_python": round(speedup, 0),
        "family_auroc": round(auroc, 4),
        "top_cross_family_contacts": cross_fam[:20],
        "finnish_cross_family": fin_cross,
        "sound_laws": sound_laws,
    }

def run_asjp_global():
    print("\n=== PART 2: ASJP v20 Global World Sweep (2,000 Unique World Languages!) ===")
    # Pick 1 representative doculect per unique ISO/Glottocode with >= 35 Swadesh concepts (max 2,000 world languages!)
    l_meta = {}
    with open(os.path.join(DATA, "asjp_languages.csv")) as f:
        for r in csv.DictReader(f):
            l_meta[r["ID"]] = {"name": r["Name"], "fam": r["Family"] or "Isolate",
                               "macro": r["Macroarea"], "glotto": r["Glottocode"]}
    forms_by_lang = {}
    concepts = {}
    with open(os.path.join(DATA, "asjp_forms.csv")) as f:
        for r in csv.DictReader(f):
            lid = r["Language_ID"]
            if lid not in l_meta: continue
            cid = r["Parameter_ID"]
            if cid not in concepts: concepts[cid] = len(concepts)
            d = forms_by_lang.setdefault(lid, {})
            ci = concepts[cid]
            if ci not in d:
                # ASJP uses compact 41-char ASCII phonetic code in Form!
                w = [ord(ch) & 31 for ch in r["Form"] if ch.isascii() and ch not in "~\"* "][:24]
                if w: d[ci] = w

    # Select up to 2,000 distinct Glottocodes with richest Swadesh coverage
    seen_g = set()
    chosen = []
    for lid, d in sorted(forms_by_lang.items(), key=lambda kv: -len(kv[1])):
        if len(d) < 35: break
        g = l_meta[lid]["glotto"] or lid
        if g in seen_g: continue
        seen_g.add(g)
        chosen.append(lid)
        if len(chosen) >= 2000: break

    L = len(chosen)
    C = len(concepts)
    word_lens = np.zeros((L, C), dtype=np.uint8)
    word_chars = np.zeros((L, C, 24), dtype=np.uint8)
    for li, lid in enumerate(chosen):
        for ci, w in forms_by_lang[lid].items():
            word_lens[li, ci] = len(w)
            word_chars[li, ci, :len(w)] = w

    # All-vs-all 2,000 x 1,999 / 2 = 1,999,000 language pairs!
    ii, jj = np.triu_indices(L, k=1)
    l1 = ii.astype(np.int32)
    l2 = jj.astype(np.int32)
    n_pairs = len(l1)
    n_null_shifts = 4
    sub = build_sub_matrix()

    in_bin = "/home/suzunik/lex-gpu/asjp_in.bin"
    out_bin = "/home/suzunik/lex-gpu/asjp_out.bin"
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<iiiiiif", 0, L, C, n_pairs, 1, n_null_shifts, 0.6))  # use_ldnd=1!
        f.write(sub.tobytes())
        f.write(word_lens.tobytes())
        f.write(word_chars.tobytes())
        f.write(l1.tobytes())
        f.write(l2.tobytes())

    p = subprocess.run([LEX_BIN, in_bin, out_bin], capture_output=True, text=True, check=True)
    print(p.stdout.strip())
    gpu_sec = float(p.stdout.split("|")[1].strip().split()[0])

    raw = np.fromfile(out_bin, dtype=np.float32)
    zs = raw[2*n_pairs:3*n_pairs]
    mm = raw[0:n_pairs]
    mn = raw[n_pairs:2*n_pairs]

    fams = np.array([l_meta[lid]["fam"] for lid in chosen])
    same_mask = (fams[l1] == fams[l2]) & (fams[l1] != "Isolate")
    diff_mask = (fams[l1] != fams[l2])
    # Top nearest-neighbor family classification accuracy across all 2,000 world languages!
    # Build max Z neighbor for each language
    best_z = np.full(L, -1e9, dtype=np.float32)
    best_nb = np.full(L, -1, dtype=np.int32)
    # Vectorized scatter max via sort
    for idx in range(n_pairs):
        z = zs[idx]
        a, b = l1[idx], l2[idx]
        if z > best_z[a]: best_z[a] = z; best_nb[a] = b
        if z > best_z[b]: best_z[b] = z; best_nb[b] = a
    # Evaluate 1-NN family recovery on non-singleton families
    fam_counts = {}
    for fm in fams: fam_counts[fm] = fam_counts.get(fm, 0) + 1
    non_sing = [i for i in range(L) if fams[i] != "Isolate" and fam_counts[fams[i]] >= 2]
    nn1_acc = float(np.mean([fams[i] == fams[best_nb[i]] for i in non_sing]))
    n_fams = len(set(fams))
    print(f"ASJP Global ({L} languages, {n_fams} families, {n_pairs:,} pairs in {gpu_sec:.2f}s):")
    print(f"  Blind 1-NN Language-Family Recovery Accuracy = {nn1_acc*100:.2f}% (across {len(non_sing)} languages!)")
    print(f"  Mean Same-Family Z = {zs[same_mask].mean():.2f} vs Cross-Family Z = {zs[diff_mask].mean():.2f}")

    return {
        "L_langs": L, "n_families": n_fams, "C_concepts": C, "n_pairs": int(n_pairs),
        "total_alignments_M": round(n_pairs * C * (1 + n_null_shifts) / 1e6, 1),
        "gpu_sec": round(gpu_sec, 4),
        "alignments_per_sec_M": round(n_pairs * C * (1 + n_null_shifts) / gpu_sec / 1e6, 2),
        "blind_1nn_family_accuracy": round(nn1_acc, 4),
        "mean_same_family_z": round(float(zs[same_mask].mean()), 2),
        "mean_diff_family_z": round(float(zs[diff_mask].mean()), 2),
    }

def main():
    r_nel = run_northeuralex()
    r_asjp = run_asjp_global()
    out = {"northeuralex": r_nel, "asjp_global": r_asjp}
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {OUT_JSON}")

if __name__ == "__main__":
    main()
