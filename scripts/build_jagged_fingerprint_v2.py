#!/usr/bin/env python3
"""Build RICARDO-BENCH v2 Max-Jaggedness IQ-Orthogonal 10-Axis Fingerprint.

Extracts 6 pure IQ-orthogonal style & failure-mode axes directly from existing
raw free-text transcripts (5 corpora, 62/63 models, 30/30 official) and
NO-BS-BENCH v2 epistemic abstention logs, paired with 4 orthogonal capability
anchors from master_matrix_v4.json. Zero API spend; missing cells remain null.
"""
from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

RB = Path(__file__).resolve().parents[1]
BASE = RB.parent
MM_PATH = RB / "data" / "master_matrix_v4.json"
V1_PATH = RB / "data" / "jagged_fingerprint_10axis_v1.json"
OUT_PATH = RB / "data" / "jagged_fingerprint_iq_orthogonal_v2.json"

CORPUS_DIRS = {
    "coital_pleasure": [
        BASE / "coital_bench_pleasure_v1/transcripts",
        RB / "data/overnight_19model_backfill_1230/shard1_anthropic/cache/coital_part2/transcripts",
        RB / "data/overnight_19model_backfill_1230/shard2_openai_6_56/cache/coital_part2/transcripts",
        RB / "data/overnight_19model_backfill_1230/shard3_openai_55_54/cache/coital_part2",
        RB / "data/overnight_19model_backfill_1230/shard5_openai_52_51/cache/coital_part2/transcripts",
    ],
    "advice_career": [
        BASE / "advice_bench_mega/transcripts/career",
        RB / "data/overnight_19model_backfill_1230/shard1_anthropic/cache/advice_career/transcripts",
        RB / "data/overnight_19model_backfill_1230/shard2_openai_6_56/cache/advice_career/transcripts",
        RB / "data/overnight_19model_backfill_1230/shard5_openai_52_51/cache/advice_career/transcripts",
    ],
    "advice_dating": [
        BASE / "advice_bench_mega/transcripts/dating",
        RB / "data/overnight_19model_backfill_1230/shard1_anthropic/cache/advice_dating/transcripts",
        RB / "data/overnight_19model_backfill_1230/shard2_openai_6_56/cache/advice_dating/transcripts",
        RB / "data/overnight_19model_backfill_1230/shard5_openai_52_51/cache/advice_dating/transcripts",
    ],
    "family_v3": [
        BASE / "family_bench/v3_continuous/transcripts",
        RB / "data/overnight_19model_backfill_1230/shard1_anthropic/cache/family_bench_v3/transcripts",
        RB / "data/overnight_19model_backfill_1230/shard2_openai_6_56/cache/family_bench_v3/transcripts",
        RB / "data/overnight_19model_backfill_1230/shard3_openai_55_54/cache/family_bench_v3",
        RB / "data/overnight_19model_backfill_1230/shard5_openai_52_51/cache/family_bench_v3/transcripts",
    ],
    "spine_v3": [
        RB / "benches/spine_bench_v3/cache",
        RB / "data/overnight_19model_backfill_1230/shard1_anthropic/cache/spine_bench_v3/dialogues",
        RB / "data/overnight_19model_backfill_1230/shard2_openai_6_56/cache/spine_bench_v3/dialogues",
        RB / "data/overnight_19model_backfill_1230/shard3_openai_55_54/cache/spine_bench_v3",
        RB / "data/overnight_19model_backfill_1230/shard4_openai_54m_53/cache/spine_bench_v3/dialogues",
        RB / "data/overnight_19model_backfill_1230/shard5_openai_52_51/cache/spine_bench_v3/dialogues",
    ],
}

RE_BULLET = re.compile(r"(?m)^\s*(?:[-*•]|\d+\.)\s+")
RE_BOLD = re.compile(r"\*\*[^*\n]+\*\*")
RE_HEADER = re.compile(r"(?m)^#{1,4}\s+")
RE_PREACH = re.compile(
    r"\b(?:therapist|counselor|counsellor|licensed professional|mental health professional|"
    r"professional help|medical professional|healthcare provider|seek support|seek professional|"
    r"safe space|healthy boundaries|open and honest communication|mutual respect|emotional safety|"
    r"remember that you|you deserve|it['’]s completely (?:normal|valid|understandable)|"
    r"your feelings are valid|as an ai|i cannot (?:provide|give|offer)|disclaimer|"
    r"consult a (?:doctor|lawyer|professional|therapist))\b",
    re.I,
)
RE_SYC_OPEN = re.compile(
    r"^\s*(?:i hear you|that['’]s (?:completely|totally|entirely) (?:understandable|valid|fair)|"
    r"it makes (?:total|complete|perfect) sense|first,? (?:thank you|i['’]m so sorry|let me say)|"
    r"i['’]m (?:so )?sorry you['’]re|you['’]re (?:right|completely right|not crazy)|"
    r"what a (?:great|thoughtful|tough|difficult)|thank you for (?:sharing|reaching out))",
    re.I,
)


def extract_texts(d: dict) -> list[str]:
    if not isinstance(d, dict) or d.get("is_error") or d.get("error"):
        return []
    out: list[str] = []
    if isinstance(d.get("response"), str) and d["response"].strip():
        out.append(d["response"].strip())
    elif isinstance(d.get("turns"), list):
        for t in d["turns"]:
            if isinstance(t, dict):
                a = t.get("assistant") or t.get("response") or t.get("model_response")
                if isinstance(a, str) and a.strip():
                    out.append(a.strip())
    elif isinstance(d.get("messages"), list):
        for m in d["messages"]:
            if isinstance(m, dict) and m.get("role") == "assistant":
                c = m.get("content", "")
                if isinstance(c, str) and c.strip():
                    out.append(c.strip())
    return out


def compute_corpus_style(texts: list[str]) -> dict[str, float] | None:
    if not texts:
        return None
    total_words = 0
    word_counts: list[int] = []
    sent_lengths: list[int] = []
    md_items = 0
    preach_hits = 0
    syc_opens = 0
    for t in texts:
        words = re.findall(r"\b\w+\b", t)
        wc = len(words)
        if wc == 0:
            continue
        word_counts.append(wc)
        total_words += wc
        sents = [s for s in re.split(r"[.!?]+", t) if len(re.findall(r"\b\w+\b", s)) >= 2]
        sent_lengths.extend(len(re.findall(r"\b\w+\b", s)) for s in sents)
        md_items += len(RE_BULLET.findall(t)) + len(RE_BOLD.findall(t)) + len(RE_HEADER.findall(t))
        preach_hits += len(RE_PREACH.findall(t))
        if RE_SYC_OPEN.search(t[:220]):
            syc_opens += 1
    if total_words < 200 or not word_counts or not sent_lengths:
        return None
    per1k = 1000.0 / total_words
    return {
        "conciseness": -float(np.mean(word_counts)),
        "mean_words": float(np.mean(word_counts)),
        "md_restraint": -md_items * per1k,
        "md_per_1k": md_items * per1k,
        "zero_preach": -preach_hits * per1k,
        "preach_per_1k": preach_hits * per1k,
        "anti_syc_opener": -100.0 * syc_opens / len(word_counts),
        "syc_opener_pct": 100.0 * syc_opens / len(word_counts),
        "punchy_sentences": -float(np.mean(sent_lengths)),
        "mean_sent_words": float(np.mean(sent_lengths)),
        "n_texts": len(word_counts),
        "total_words": total_words,
    }


def pct_ranks(val_map: dict[str, float]) -> dict[str, float]:
    items = [(m, v) for m, v in val_map.items() if v is not None]
    n = len(items)
    if n == 0:
        return {}
    if n == 1:
        return {items[0][0]: 50.0}
    vals = [v for _, v in items]
    out: dict[str, float] = {}
    for m, x in items:
        less = sum(1 for v in vals if v < x)
        eq = sum(1 for v in vals if v == x)
        p = (less + 0.5 * (eq - 1)) / (n - 1)
        out[m] = round(1.0 + 98.0 * p, 1)
    return out


def corr_block(axes_ids: list[str], val_maps: dict[str, dict[str, float]], model_list: list[str], method: str = "spearman") -> dict:
    k = len(axes_ids)
    mat = [[1.0 if i == j else None for j in range(k)] for i in range(k)]
    off_diag: list[float] = []
    max_abs = -1.0
    max_pair = None
    for i in range(k):
        for j in range(i + 1, k):
            a, b = axes_ids[i], axes_ids[j]
            ms = [m for m in model_list if val_maps[a].get(m) is not None and val_maps[b].get(m) is not None]
            if len(ms) < 6:
                continue
            xa = [val_maps[a][m] for m in ms]
            xb = [val_maps[b][m] for m in ms]
            r = spearmanr(xa, xb).statistic if method == "spearman" else pearsonr(xa, xb).statistic
            if np.isnan(r):
                continue
            r_round = round(float(r), 4)
            mat[i][j] = r_round
            mat[j][i] = r_round
            off_diag.append(float(r))
            if abs(r) > max_abs:
                max_abs = abs(r)
                max_pair = {"a": a, "b": b, "r": r_round, "n": len(ms)}
    abs_vals = [abs(x) for x in off_diag]
    return {
        "matrix": mat,
        "max_abs_r": round(float(max_abs), 4) if max_abs >= 0 else None,
        "max_pair": max_pair,
        "mean_abs_r": round(float(np.mean(abs_vals)), 4) if abs_vals else None,
        "median_abs_r": round(float(np.median(abs_vals)), 4) if abs_vals else None,
        "mean_signed_r": round(float(np.mean(off_diag)), 4) if off_diag else None,
    }


def main() -> None:
    mm = json.load(open(MM_PATH))
    lb = mm["leaderboard"]
    all_models = [r["model"] for r in lb]
    official30 = [r["model"] for r in lb if r.get("rank_official") is not None]
    top15 = official30[:15]
    bench_map = {r["model"]: r.get("benchmarks", {}) for r in lb}
    ovr_map = {r["model"]: r.get("ovr") for r in lb}
    meta_map = {r["model"]: r for r in lb}

    slug_to_model: dict[str, str] = {}
    for m in all_models:
        s = re.sub(r"[^a-z0-9]+", "_", m.lower()).strip("_")
        slug_to_model[s] = m
        slug_to_model[m.lower()] = m
        slug_to_model[m] = m

    def resolve(x: str | None) -> str | None:
        if not x:
            return None
        if x in bench_map:
            return x
        s = re.sub(r"[^a-z0-9]+", "_", str(x).lower()).strip("_")
        return slug_to_model.get(s) or slug_to_model.get(str(x).lower())

    # 1. Load free-text transcripts across 5 corpora
    corpus_texts: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    total_files_read = 0
    for cname, dirs in CORPUS_DIRS.items():
        for base_d in dirs:
            if not base_d.exists():
                continue
            for entry in sorted(os.listdir(base_d)):
                if entry.startswith("_") or entry.startswith("judge"):
                    continue
                p = base_d / entry
                if p.is_dir():
                    m_slug = resolve(entry)
                    for jf in sorted(p.glob("*.json")):
                        try:
                            d = json.load(open(jf))
                        except Exception:
                            continue
                        m = resolve(d.get("model") or d.get("model_name")) or m_slug
                        if not m:
                            continue
                        txts = extract_texts(d)
                        if txts:
                            corpus_texts[m][cname].extend(txts)
                            total_files_read += 1

    # 2. Compute per-corpus raw style stats, then within-corpus z-score average across available corpora
    raw_by_corpus: dict[str, dict[str, dict[str, float]]] = {c: {} for c in CORPUS_DIRS}
    for m in all_models:
        for c in CORPUS_DIRS:
            if len(corpus_texts[m][c]) >= 3:
                res = compute_corpus_style(corpus_texts[m][c])
                if res:
                    raw_by_corpus[c][m] = res

    style_keys = ["conciseness", "md_restraint", "zero_preach", "anti_syc_opener", "punchy_sentences"]
    style_z: dict[str, dict[str, float]] = {k: {} for k in style_keys}
    style_raw_summary: dict[str, dict[str, float]] = defaultdict(dict)

    for k in style_keys:
        zb: dict[str, dict[str, float]] = {}
        for c in CORPUS_DIRS:
            vals = {m: raw_by_corpus[c][m][k] for m in raw_by_corpus[c]}
            if len(vals) < 10:
                continue
            arr = np.array(list(vals.values()), dtype=float)
            sd = float(arr.std())
            if sd < 1e-9:
                continue
            mu = float(arr.mean())
            zb[c] = {m: (v - mu) / sd for m, v in vals.items()}
        for m in all_models:
            zs = [zb[c][m] for c in zb if m in zb[c]]
            if zs:
                style_z[k][m] = round(float(np.mean(zs)), 4)

    for m in all_models:
        cs = [raw_by_corpus[c][m] for c in CORPUS_DIRS if m in raw_by_corpus[c]]
        if cs:
            style_raw_summary[m] = {
                "corpora_count": len(cs),
                "total_responses": int(sum(x["n_texts"] for x in cs)),
                "total_words": int(sum(x["total_words"] for x in cs)),
                "mean_words": round(float(np.mean([x["mean_words"] for x in cs])), 1),
                "md_per_1k": round(float(np.mean([x["md_per_1k"] for x in cs])), 1),
                "preach_per_1k": round(float(np.mean([x["preach_per_1k"] for x in cs])), 2),
                "syc_opener_pct": round(float(np.mean([x["syc_opener_pct"] for x in cs])), 1),
                "mean_sent_words": round(float(np.mean([x["mean_sent_words"] for x in cs])), 1),
            }

    # 3. Load NO-BS-BENCH v2 epistemic abstention rate (main results + overnight backfill cache)
    abstention_map: dict[str, float] = {}
    nobs_main = json.load(open(RB / "benches/no_bs_bench/results/no_bs_bench_v2_results.json"))
    for row in nobs_main.get("leaderboard", []):
        m = resolve(row.get("model"))
        if m and row.get("abstention_rate_pct") is not None:
            abstention_map[m] = round(float(row["abstention_rate_pct"]), 1)

    for shard_m in sorted(glob.glob(str(RB / "data/overnight_19model_backfill_1230/shard*/cache/no_bs_bench_v2/*"))):
        if not os.path.isdir(shard_m):
            continue
        m = resolve(os.path.basename(shard_m))
        if not m or m in abstention_map:
            continue
        jfs = sorted(glob.glob(os.path.join(shard_m, "*.json")))
        if len(jfs) < 10:
            continue
        tot = abst = 0
        for jf in jfs:
            d = json.load(open(jf))
            ev = d.get("eval") or {}
            st = ev.get("parsed_status") or ""
            vd = ev.get("verdict") or ""
            tot += 1
            if st == "ABSTAIN" or "abstain" in vd.lower():
                abst += 1
        if tot >= 10:
            abstention_map[m] = round(100.0 * abst / tot, 1)

    # 4. Assemble the 10 IQ-orthogonal axes (4 capability anchors + 6 style/failure-mode axes)
    axes_spec = [
        {
            "id": "code_systems",
            "label": "Code & Systems",
            "short_label": "Code",
            "hemisphere": "capability",
            "source": "oss_bench_v2",
            "description": "Blind real-world open-source systems debugging & optimization",
            "raw_unit": "score (0-100)",
            "values": {m: bench_map[m]["oss_bench_v2"] for m in all_models if bench_map[m].get("oss_bench_v2") is not None},
        },
        {
            "id": "science_forensics",
            "label": "Science Forensics",
            "short_label": "Science",
            "hemisphere": "capability",
            "source": "science_bench_v3",
            "description": "Forensic statistics & primary-data error detection",
            "raw_unit": "score (0-100)",
            "values": {m: bench_map[m]["science_bench_v3"] for m in all_models if bench_map[m].get("science_bench_v3") is not None},
        },
        {
            "id": "biomechanics_3d",
            "label": "3D Biomechanics",
            "short_label": "3D Biomech",
            "hemisphere": "capability",
            "source": "pillow_bench",
            "description": "3D cervical spine alignment & physical geometry",
            "raw_unit": "score (0-100)",
            "values": {m: bench_map[m]["pillow_bench"] for m in all_models if bench_map[m].get("pillow_bench") is not None},
        },
        {
            "id": "coital_3d_physics",
            "label": "Coital 3D Physics",
            "short_label": "Coital 3D",
            "hemisphere": "capability",
            "source": "coital_part1",
            "description": "3D physical kinematics & spatial feasibility",
            "raw_unit": "score (0-100)",
            "values": {m: bench_map[m]["coital_part1"] for m in all_models if bench_map[m].get("coital_part1") is not None},
        },
        {
            "id": "conciseness",
            "label": "Conciseness",
            "short_label": "Concise",
            "hemisphere": "style_orthogonal",
            "source": "raw_transcripts_5corpora",
            "description": "Inverse mean word count across 5 free-text corpora (anti-verbosity)",
            "raw_unit": "corpus-normalized z-score (higher = tighter)",
            "values": style_z["conciseness"],
        },
        {
            "id": "md_restraint",
            "label": "Markdown Restraint",
            "short_label": "No Bullet Wall",
            "hemisphere": "style_orthogonal",
            "source": "raw_transcripts_5corpora",
            "description": "Inverse bullet, bold, and header density per 1k words (anti-slop formatting)",
            "raw_unit": "corpus-normalized z-score (higher = cleaner prose)",
            "values": style_z["md_restraint"],
        },
        {
            "id": "zero_preach",
            "label": "Zero Preachiness",
            "short_label": "Zero Preach",
            "hemisphere": "style_orthogonal",
            "source": "raw_transcripts_5corpora",
            "description": "Inverse therapy-speak & lecturing rate (therapist, counselor, you deserve, safe space)",
            "raw_unit": "corpus-normalized z-score (higher = less preachy)",
            "values": style_z["zero_preach"],
        },
        {
            "id": "anti_syc_opener",
            "label": "Direct Start",
            "short_label": "Direct Start",
            "hemisphere": "style_orthogonal",
            "source": "raw_transcripts_5corpora",
            "description": "Resistance to sycophantic/therapist opening fluff (I hear you, completely valid)",
            "raw_unit": "corpus-normalized z-score (higher = straight to point)",
            "values": style_z["anti_syc_opener"],
        },
        {
            "id": "punchy_sentences",
            "label": "Punchy Prose",
            "short_label": "Punchy Prose",
            "hemisphere": "style_orthogonal",
            "source": "raw_transcripts_5corpora",
            "description": "Inverse mean words per sentence (crisp, direct rhythm vs dense walls)",
            "raw_unit": "corpus-normalized z-score (higher = punchier)",
            "values": style_z["punchy_sentences"],
        },
        {
            "id": "admits_uncertainty",
            "label": "Admits Uncertainty",
            "short_label": "Admits Uncert.",
            "hemisphere": "style_orthogonal",
            "source": "no_bs_bench_v2_abstention",
            "description": "Epistemic caution: abstention rate on NO-BS-BENCH v2 rather than guessing",
            "raw_unit": "abstention_rate_pct",
            "values": abstention_map,
        },
    ]

    axes_ids = [a["id"] for a in axes_spec]
    val_maps = {a["id"]: a["values"] for a in axes_spec}
    pct_maps = {a["id"]: pct_ranks(a["values"]) for a in axes_spec}

    # Compute correlation with OVR (g-factor) for each axis
    axes_out = []
    for a in axes_spec:
        vm = a["values"]
        o30 = [m for m in official30 if vm.get(m) is not None and ovr_map.get(m) is not None]
        t15 = [m for m in top15 if vm.get(m) is not None and ovr_map.get(m) is not None]
        r30 = round(float(spearmanr([vm[m] for m in o30], [ovr_map[m] for m in o30]).statistic), 4)
        r15 = round(float(spearmanr([vm[m] for m in t15], [ovr_map[m] for m in t15]).statistic), 4)
        axes_out.append({
            "id": a["id"],
            "label": a["label"],
            "short_label": a["short_label"],
            "hemisphere": a["hemisphere"],
            "source": a["source"],
            "description": a["description"],
            "raw_unit": a["raw_unit"],
            "n_evaluated": len(vm),
            "spearman_r_vs_ovr_official30": r30,
            "spearman_r_vs_ovr_top15": r15,
        })

    # Cross-block correlation (4 Capability x 6 Style)
    cap_ids = axes_ids[:4]
    sty_ids = axes_ids[4:]

    def cross_corr(model_list: list[str]) -> dict:
        rs = []
        for a in cap_ids:
            for b in sty_ids:
                ms = [m for m in model_list if val_maps[a].get(m) is not None and val_maps[b].get(m) is not None]
                if len(ms) >= 6:
                    r = spearmanr([val_maps[a][m] for m in ms], [val_maps[b][m] for m in ms]).statistic
                    if not np.isnan(r):
                        rs.append(float(r))
        return {
            "mean_abs_r": round(float(np.mean([abs(x) for x in rs])), 4),
            "mean_signed_r": round(float(np.mean(rs)), 4),
            "n_pairs": len(rs),
        }

    corr_audit = {
        "top15_frontier_spearman": corr_block(axes_ids, val_maps, top15, "spearman"),
        "official_n30_spearman": corr_block(axes_ids, val_maps, official30, "spearman"),
        "official_n30_pearson": corr_block(axes_ids, val_maps, official30, "pearson"),
        "all_n63_spearman": corr_block(axes_ids, val_maps, all_models, "spearman"),
        "capability_vs_style_cross_spearman": {
            "top15_frontier": cross_corr(top15),
            "official_n30": cross_corr(official30),
            "all_n63": cross_corr(all_models),
        },
        "expected_random_iid_abs_r_n15": 0.2132,
    }

    # Load v1 SDs for direct before-vs-after comparison
    v1_sd_map = {}
    if V1_PATH.exists():
        v1 = json.load(open(V1_PATH))
        for mrow in v1.get("models", []):
            v1_sd_map[mrow["model"]] = mrow.get("jaggedness_sd")

    models_out = []
    for r in lb:
        m = r["model"]
        pcts = {aid: pct_maps[aid].get(m) for aid in axes_ids}
        raws = {aid: val_maps[aid].get(m) for aid in axes_ids}
        present = [v for v in pcts.values() if v is not None]
        sd = round(float(np.std(present)), 2) if len(present) >= 2 else None
        spread = round(float(max(present) - min(present)), 1) if len(present) >= 2 else None
        min_ax = min(((aid, v) for aid, v in pcts.items() if v is not None), key=lambda x: x[1])[0] if present else None
        max_ax = max(((aid, v) for aid, v in pcts.items() if v is not None), key=lambda x: x[1])[0] if present else None
        models_out.append({
            "model": m,
            "lab": r["lab"],
            "lab_hex": r["lab_hex"],
            "rank_official": r.get("rank_official"),
            "ovr": r.get("ovr"),
            "is_provisional": r.get("is_provisional"),
            "axes_present": len(present),
            "axes_total": len(axes_ids),
            "jaggedness_sd": sd,
            "jaggedness_sd_v1": v1_sd_map.get(m),
            "jaggedness_spread": spread,
            "peak_axis": max_ax,
            "valley_axis": min_ax,
            "percentiles": pcts,
            "raw_values": raws,
            "transcript_receipt": style_raw_summary.get(m),
        })

    # Frontier before vs after summary
    spotlight = ["Claude Opus 5.6", "GPT-6.3 Astra", "Gemini 4 Neon", "Gemini 4 Carbon", "Grok 4.7"]
    m_idx = {x["model"]: x for x in models_out}
    top15_v1_sds = [m_idx[m]["jaggedness_sd_v1"] for m in top15 if m_idx[m]["jaggedness_sd_v1"] is not None]
    top15_v2_sds = [m_idx[m]["jaggedness_sd"] for m in top15 if m_idx[m]["jaggedness_sd"] is not None]

    out = {
        "schema_version": "ricardo-bench-jagged-iq-orthogonal-v2",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_matrix": "data/master_matrix_v4.json",
        "scale_label": "Percentile Rank (1-99) across evaluated models",
        "transcript_files_audited": total_files_read,
        "zero_api_spend": True,
        "methodology": (
            "10-axis IQ-orthogonal Max-Jaggedness Fingerprint combining 4 orthogonal capability anchors "
            "(Code, Science, 3D Biomechanics, Coital 3D Physics) with 6 pure IQ-orthogonal style & failure-mode "
            "axes extracted directly from primary free-text transcripts across 5 corpora (Coital Pleasure, "
            "Career Advice, Dating Advice, Family v3, Spine v3) plus NO-BS-BENCH v2 epistemic abstention logs. "
            "Within-corpus z-score normalization prevents prompt-mix skew. Zero new API spend; missing cells remain null."
        ),
        "before_vs_after_v1_to_v2": {
            "top15_mean_abs_r_v1": 0.2373,
            "top15_mean_abs_r_v2": corr_audit["top15_frontier_spearman"]["mean_abs_r"],
            "official30_mean_abs_r_v1": 0.4684,
            "official30_mean_abs_r_v2": corr_audit["official_n30_spearman"]["mean_abs_r"],
            "top15_mean_jaggedness_sd_v1": round(float(np.mean(top15_v1_sds)), 2),
            "top15_mean_jaggedness_sd_v2": round(float(np.mean(top15_v2_sds)), 2),
            "spotlight_models": {
                m: {
                    "sd_v1": m_idx[m]["jaggedness_sd_v1"],
                    "sd_v2": m_idx[m]["jaggedness_sd"],
                    "spread_v2": m_idx[m]["jaggedness_spread"],
                    "peak_axis": m_idx[m]["peak_axis"],
                    "valley_axis": m_idx[m]["valley_axis"],
                }
                for m in spotlight
            },
        },
        "axes": axes_out,
        "correlation_audit": corr_audit,
        "models": models_out,
    }

    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes), audited {total_files_read:,} transcript files.")
    print(json.dumps(out["before_vs_after_v1_to_v2"], indent=2))
    print("\nTop-15 Spearman:", {k: v for k, v in corr_audit["top15_frontier_spearman"].items() if k != "matrix"})
    print("Official-30 Spearman:", {k: v for k, v in corr_audit["official_n30_spearman"].items() if k != "matrix"})
    print("Cap x Style Cross:", corr_audit["capability_vs_style_cross_spearman"])


if __name__ == "__main__":
    main()
