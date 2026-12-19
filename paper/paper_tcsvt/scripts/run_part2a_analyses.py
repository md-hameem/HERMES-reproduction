"""Deterministic CPU-only analyses for Part 2A / Commit 16 (zero GPU runs)."""

from __future__ import annotations

import csv
import json
import math
import pathlib
import random
import statistics
import sys
import zipfile
from collections import Counter
from types import SimpleNamespace

TCSVT_DIR = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = TCSVT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import streaming_memory_model as smm

MIB = 2**20
STAGES = smm.STAGES


def _eval_saturated_single(jb: dict, cal: dict) -> tuple[str, float, dict]:
    m = smm.MODELS[jb["model"]]
    F = int(jb["frames"])
    B = int(jb["budget"])
    p0 = int(jb["prefix"])
    Q_max = max(int(q) for _, q in jb["schedule"])
    logits, capture, share = smm.ARMS[jb["arm"]]
    copies = 1 if share else m.layers
    c = p0 + B
    l = p0 + B
    q_vis = 196 * F

    def pos(n: int) -> int:
        return 8 * m.layers * n

    def base(h: int) -> int:
        return m.weights + 4 * m.dim * h + 2 * m.layers * m.dim + 8 * 729

    def fwd(u: int, q: int, g: int, o: int, n: int, P: int) -> tuple[int, int]:
        k = u + q
        rm = 2 * q * (k + 1) if (q > 1 and u > 0) else 0
        mk = 2 * q * ((k + 8) // 8) * 8 if rm else 0
        att = 4 * q * m.hidden + 4 * k * m.hidden + mk
        mlp = 4 * q * m.hidden + 6 * q * m.mlp + mk
        pr = 6 * m.vocab * n
        Pp = max(P, g + q)
        mco = rm + mk if (mk != rm) else mk
        return base(copies * Pp) + o + max(att, mlp, pr, mco), Pp

    x = 2 * F * 3 * 384**2
    a = 2 * F * 729 * 1152
    mv = 2 * F * 729 * 4304
    y = 2 * q_vis * m.hidden
    z = 2 * F * 729 * m.hidden
    entry = base(copies * 32768) + pos(c) + m.kv * c + x
    st = {
        "vision_tower": entry + max((0 if capture else 25) * a + 2 * a + 2 * mv, (2 if capture else 28) * a),
        "projector_pool": entry + (1 if capture else 28) * a + max(2 * z, z + y),
    }
    k = c + q_vis
    st["chunk_prefill"], Pp = fwd(c, q_vis, l, pos(c) + x + y + m.kv * (c + k), 1 if logits else q_vis, 32768)
    st["compression"] = base(copies * Pp) + m.kv * k + pos(k) + m.kv * c + pos(k) + 2 * pos(c)
    st["qa_prefill"], Pp2 = fwd(c, Q_max, l, pos(c + Q_max) + 8 * Q_max + 2 * Q_max * m.hidden + m.kv * (2 * c + Q_max), Q_max, Pp)
    qd = 0
    Pqd = Pp2
    for step in range(16):
        u = c + Q_max + step
        val, Pqd = fwd(u, 1, l + Q_max + step, pos(u + 1) + 8 + 2 * m.hidden + m.kv * (c + 2 * u + 1) + 4 * m.vocab * (Q_max if step == 0 else 1), 1, Pqd)
        qd = max(qd, val)
    st["qa_decode"] = qd
    st_cal = {s: v / MIB + cal[s] for s, v in st.items()}
    ps = max(STAGES, key=lambda s: st_cal[s])
    return ps, st_cal[ps], st_cal


def _eval_factual_chunks_relocated_qa(jb: dict, cal: dict) -> tuple[str, float, dict]:
    sched = [(float(t), int(q)) for t, q in jb["schedule"]]
    m = smm.MODELS[jb["model"]]
    F = int(jb["frames"])
    B = int(jb["budget"])
    p0 = int(jb["prefix"])
    logits, capture, share = smm.ARMS[jb["arm"]]
    copies = 1 if share else m.layers
    widths = dict.fromkeys(STAGES, 0)
    cap = 32768
    phys = p0
    logi = p0
    cur = 0

    def pos(n: int) -> int:
        return 8 * m.layers * n

    def base(h: int) -> int:
        return m.weights + 4 * m.dim * h + 2 * m.layers * m.dim + 8 * 729

    def fwd(stage: str, u: int, q: int, start: int, ov: int, lr: int) -> None:
        nonlocal cap
        k = u + q
        rm = 2 * q * (k + 1) if q > 1 and u else 0
        mk = 2 * q * ((k + 8) // 8) * 8 if rm else 0
        att = 4 * q * m.hidden + 4 * k * m.hidden + mk
        mlp = 4 * q * m.hidden + 6 * q * m.mlp + mk
        pr = 6 * m.vocab * lr
        old = cap
        cap = max(cap, start + q)
        mco = rm + mk if mk != rm else mk
        widths[stage] = max(widths[stage], base(copies * cap) + ov + max(att, mlp, pr, mco))
        if cap > old:
            g = m.dim * (16 * cap + 4 * old)
            for b_i in range(1, copies + 1):
                widths[stage] = max(widths[stage], base(b_i * cap + (copies - b_i) * old) + ov + att + g)

    for t_k, _ in sched:
        stop = math.ceil(t_k / 2)
        while cur < stop:
            f = min(F, stop - cur)
            q = 196 * f
            x = 2 * f * 3 * 384**2
            a = 2 * f * 729 * 1152
            mv = 2 * f * 729 * 4304
            y = 2 * q * m.hidden
            z = 2 * f * 729 * m.hidden
            entry = base(copies * cap) + pos(phys) + m.kv * phys + x
            widths["vision_tower"] = max(widths["vision_tower"], entry + max((0 if capture else 25) * a + 2 * a + 2 * mv, (2 if capture else 28) * a))
            widths["projector_pool"] = max(widths["projector_pool"], entry + (1 if capture else 28) * a + max(2 * z, z + y))
            k = phys + q
            fwd("chunk_prefill", phys, q, logi, pos(phys) + x + y + m.kv * (phys + k), 1 if logits else q)
            logi += q
            ret = min(k, p0 + B)
            rst = k > ret and logi - 1 > 31744
            comp = base(copies * cap) + m.kv * k + pos(k)
            if k > ret:
                comp += m.kv * ret + pos(k) + 2 * pos(ret)
                if rst:
                    comp += 2 * ret * (m.hidden + 12 * m.dim + 3 * m.kv_heads * m.dim)
            widths["compression"] = max(widths["compression"], comp)
            logi = ret if rst else logi
            phys = ret
            cur += f
    for _, q_tok in sched:
        fwd("qa_prefill", phys, q_tok, logi, pos(phys + q_tok) + 8 * q_tok + 2 * q_tok * m.hidden + m.kv * (2 * phys + q_tok), q_tok)
        for step in range(16):
            cc = phys + q_tok + step
            fwd("qa_decode", cc, 1, logi + q_tok + step, pos(cc + 1) + 8 + 2 * m.hidden + m.kv * (phys + 2 * cc + 1) + 4 * m.vocab * (q_tok if step == 0 else 1), 1)
    st_cal = {s: v / MIB + cal[s] for s, v in widths.items()}
    ps = max(STAGES, key=lambda s: st_cal[s])
    return ps, st_cal[ps], st_cal


def _eval_sched(jb: dict, sched: list, cal: dict) -> tuple[str, float, dict]:
    ns = SimpleNamespace(model=jb["model"], frames=int(jb["frames"]), budget=int(jb["budget"]), arm=jb["arm"])
    st = {s: v / MIB + cal[s] for s, v in smm.stage_bytes(ns, sched, int(jb["prefix"])).items()}
    ps = max(STAGES, key=lambda s: st[s])
    return ps, st[ps], st


def main() -> None:
    lock = json.loads((TCSVT_DIR / "path_c_numbers_lock.json").read_text(encoding="utf-8"))
    cal = lock["baseline_32g"]["merged"]["calibration_offsets_mib"]
    z_c2 = REPO_ROOT / "evidence/archives/path-c-v3-2026-12-18/path_c2_untargeted.zip"
    rows = [r for r in lock["c2_unseen_generalization"]["rows"] if not r["cell"].startswith("ctrl")]

    jobs, attrs = {}, {}
    with zipfile.ZipFile(z_c2) as zf:
        for r in rows:
            c = r["cell"]
            jobs[c] = json.loads(zf.read(f"c2/c2-{c}-attribution/job.json"))
            attrs[c] = json.loads(zf.read(f"c2/c2-{c}-attribution/attempt1.json"))

    ab_results = {nm: {"hits": 0, "errs": [], "per_cell": {}} for nm in ("aware", "saturated", "factual_reloc", "uniform_perm", "blind_end")}
    clip_aware_hits, clip_blind_hits, clip_aware_errs = {}, {}, {}

    for r in rows:
        jb = jobs[r["cell"]]
        sched = [(float(t), int(q)) for t, q in jb["schedule"]]
        t_max = max(t for t, _ in sched)
        n_q = len(sched)

        aw_s, aw_p, _ = _eval_sched(jb, sched, cal)
        sa_s, sa_p, _ = _eval_saturated_single(jb, cal)
        fr_s, fr_p, _ = _eval_factual_chunks_relocated_qa(jb, cal)
        un_s, un_p, _ = _eval_sched(jb, [(t_max * (i + 1) / n_q, q) for i, (_, q) in enumerate(sched)], cal)
        bl_s, bl_p, _ = _eval_sched(jb, [(t_max, q) for _, q in sched], cal)

        for nm, ps, pk in (("aware", aw_s, aw_p), ("saturated", sa_s, sa_p),
                           ("factual_reloc", fr_s, fr_p), ("uniform_perm", un_s, un_p),
                           ("blind_end", bl_s, bl_p)):
            h = ps == r["measured_stage"]
            e = abs(pk - r["measured_peak_mib"])
            ab_results[nm]["hits"] += int(h)
            ab_results[nm]["errs"].append(e)
            ab_results[nm]["per_cell"][r["cell"]] = (ps, h, round(e, 2))

        smp = int(jb["sample"])
        clip_aware_hits.setdefault(smp, []).append(int(aw_s == r["measured_stage"]))
        clip_blind_hits.setdefault(smp, []).append(int(bl_s == r["measured_stage"]))
        clip_aware_errs.setdefault(smp, []).append(abs(aw_p - r["measured_peak_mib"]))

    print("=== DECOMPOSED ABLATIONS (72 C2 cells, frozen offsets) ===")
    for nm, d in ab_results.items():
        print(f"  {nm:15s}: {d['hits']}/72 ({100*d['hits']/72:.1f}%), MedAE={statistics.median(d['errs']):.2f}, MaxAE={max(d['errs']):.2f}")

    disc_cells = [
        "3-0.5b-f8-kv4000-all", "41-0.5b-f16-kv16000-all", "500-0.5b-f8-kv4000-all",
        "500-0.5b-f16-kv16000-all", "333-0.5b-f8-kv4000-all", "113-0.5b-f8-kv4000-all",
    ]
    print("\n=== 6 DISCORDANT CELLS ACROSS ABLATIONS ===")
    for c in disc_cells:
        parts = " | ".join(f"{nm}={ab_results[nm]['per_cell'][c][0][:2]}({'OK' if ab_results[nm]['per_cell'][c][1] else 'X'})" for nm in ("aware", "saturated", "factual_reloc", "uniform_perm", "blind_end"))
        print(f"  {c:26s}: {parts}")

    # 24-clip paired inference
    clips = sorted(clip_aware_hits.keys())
    diffs = [sum(clip_aware_hits[c]) / len(clip_aware_hits[c]) - sum(clip_blind_hits[c]) / len(clip_blind_hits[c]) for c in clips]
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n_pos = sum(1 for d in nonzero if d > 0)
    sign_p = min(1.0, 2.0 * sum(math.comb(len(nonzero), k) for k in range(min(n_pos, len(nonzero) - n_pos) + 1)) / (2**len(nonzero)))
    obs_sum = sum(nonzero)
    ext = sum(1 for mask in range(1 << len(nonzero)) if abs(sum(nonzero[i] if (mask & (1 << i)) else -nonzero[i] for i in range(len(nonzero)))) >= abs(obs_sum) - 1e-12)
    perm_p = ext / (1 << len(nonzero))

    # Duration-stratified clip bootstrap 95% CI (seed 20261217, 10000 resamples)
    # Infer strata from clip max duration t_max
    clip_dur = {int(jb["sample"]): max(float(t) for t, _ in jb["schedule"]) for jb in jobs.values()}
    strata = {"<180": [], "180-300": [], "300-600": [], ">=600": []}
    for c in clips:
        d = clip_dur[c]
        if d < 180:
            strata["<180"].append(c)
        elif d < 300:
            strata["180-300"].append(c)
        elif d < 600:
            strata["300-600"].append(c)
        else:
            strata[">=600"].append(c)
    rng = random.Random(20261217)
    boot_acc, boot_diff = [], []
    for _ in range(10000):
        samp = []
        for s_list in strata.values():
            if s_list:
                samp.extend(rng.choices(s_list, k=len(s_list)))
        boot_acc.append(statistics.mean(sum(clip_aware_hits[c]) / len(clip_aware_hits[c]) for c in samp))
        boot_diff.append(statistics.mean(sum(clip_aware_hits[c]) / len(clip_aware_hits[c]) - sum(clip_blind_hits[c]) / len(clip_blind_hits[c]) for c in samp))
    boot_acc.sort()
    boot_diff.sort()
    clip_meds = [statistics.median(clip_aware_errs[c]) for c in clips]
    print("\n=== 24-CLIP PAIRED INFERENCE ===")
    print(f"  clips={len(clips)}, expanded(5-cell)={sum(1 for c in clips if len(clip_aware_hits[c])==5)}, 2-cell={sum(1 for c in clips if len(clip_aware_hits[c])==2)}")
    print(f"  strata sizes: { {k: len(v) for k, v in strata.items()} }")
    print(f"  aware eq-clip={100*statistics.mean(sum(clip_aware_hits[c])/len(clip_aware_hits[c]) for c in clips):.2f}%, strat boot 95% CI=[{100*boot_acc[250]:.2f}%, {100*boot_acc[9750]:.2f}%]")
    print(f"  blind eq-clip={100*statistics.mean(sum(clip_blind_hits[c])/len(clip_blind_hits[c]) for c in clips):.2f}%, diff strat boot 95% CI=[{100*boot_diff[250]:.2f}, {100*boot_diff[9750]:.2f}] pp")
    print(f"  nonzero clips={len(nonzero)}, pos={n_pos}, neg={len(nonzero)-n_pos}, exact sign p={sign_p:.4f}, exact perm p={perm_p:.4f}")
    print(f"  error functionals: pooled_med={statistics.median(ab_results['aware']['errs']):.4f}, med_of_clip_meds={statistics.median(clip_meds):.4f}, mean_of_clip_meds={statistics.mean(clip_meds):.4f}")

    # 3-class macro recall & per-subarm oracle majority
    print("\n=== 3-CLASS MACRO RECALL & PER-SUBARM ORACLE ===")
    by_cls = {}
    for r in rows:
        ms = r["measured_stage"]
        by_cls.setdefault(ms, [0, 0])
        by_cls[ms][1] += 1
        by_cls[ms][0] += int(r["cal_pred_stage"] == ms)
    for s, (h, n) in sorted(by_cls.items()):
        print(f"  {s}: {h}/{n} ({100*h/n:.2f}%)")
    print(f"  3-class macro recall: {100*statistics.mean(h/n for h, n in by_cls.values()):.2f}%")
    sub_oracle = 0
    for grp in sorted(set((jobs[r["cell"]]["model"], int(jobs[r["cell"]]["frames"]), int(jobs[r["cell"]]["budget"]), jobs[r["cell"]]["arm"]) for r in rows)):
        sub = [r for r in rows if (jobs[r["cell"]]["model"], int(jobs[r["cell"]]["frames"]), int(jobs[r["cell"]]["budget"]), jobs[r["cell"]]["arm"]) == grp]
        maj = Counter(r["measured_stage"] for r in sub).most_common(1)[0]
        sub_oracle += maj[1]
        print(f"  subarm {grp}: n={len(sub)}, maj={maj[0]} ({maj[1]}/{len(sub)})")
    print(f"  per-subarm oracle majority: {sub_oracle}/72 ({100*sub_oracle/72:.2f}%)")

    # Early EOS check
    ans0 = attrs[rows[0]["cell"]].get("answers")
    print("\n=== EARLY EOS CHECK ===")
    print("  sample answers field type/len:", type(ans0).__name__, len(ans0) if isinstance(ans0, list) else None)
    if isinstance(ans0, list) and ans0 and isinstance(ans0[0], dict):
        print("  answer keys:", list(ans0[0].keys()))

    # StreamingBench exact video-clustered TOST
    print("\n=== STREAMINGBENCH VIDEO-CLUSTERED TOST ===")
    sb_csv = REPO_ROOT / "results/five_stage/full_benchmark_paired.csv"
    if not sb_csv.exists():
        matches = list(REPO_ROOT.rglob("full_benchmark_paired.csv"))
        sb_csv = matches[0] if matches else None
    print("  sb_csv:", sb_csv)
    if sb_csv and sb_csv.exists():
        with open(sb_csv, encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
        print("  rows:", len(reader), "cols:", list(reader[0].keys()))
        h_col = next(c for c in reader[0] if "hermes" in c.lower() and ("corr" in c.lower() or "ok" in c.lower() or "right" in c.lower() or "hit" in c.lower()))
        f_col = next(c for c in reader[0] if "fifo" in c.lower() and ("corr" in c.lower() or "ok" in c.lower() or "right" in c.lower() or "hit" in c.lower()))
        v_col = next(c for c in reader[0] if "video" in c.lower() or "sample" in c.lower() or "id" == c.lower())
        h_ok = [int(float(r[h_col])) for r in reader]
        f_ok = [int(float(r[f_col])) for r in reader]
        b = sum(1 for h, ff in zip(h_ok, f_ok) if h == 1 and ff == 0)
        c = sum(1 for h, ff in zip(h_ok, f_ok) if h == 0 and ff == 1)
        by_v = {}
        for r, h, ff in zip(reader, h_ok, f_ok):
            by_v.setdefault(r[v_col], []).append(h - ff)
        n_v = len(by_v)
        n_q = len(reader)
        mean_d = (sum(h_ok) - sum(f_ok)) / n_q
        # Cluster-robust SE for ratio mean_d = sum_v S_v / sum_v m_v
        S_v = [sum(vals) for vals in by_v.values()]
        m_v = [len(vals) for vals in by_v.values()]
        m_bar = sum(m_v) / n_v
        se_cr = math.sqrt(sum((s - mean_d * m) ** 2 for s, m in zip(S_v, m_v)) / (n_v * (n_v - 1) * m_bar**2))
        ci90 = (100 * (mean_d - 1.6448536 * se_cr), 100 * (mean_d + 1.6448536 * se_cr))
        print(f"  n_v={n_v}, n_q={n_q}, H_ok={sum(h_ok)}, F_ok={sum(f_ok)}, discordance H+F-={b}, H-F+={c}")
        print(f"  diff={100*mean_d:+.3f} pp, cluster SE={100*se_cr:.3f} pp, 90% CI=[{ci90[0]:+.3f}, {ci90[1]:+.3f}] pp")
        print(f"  TOST delta=1.50pp: {'PASS' if ci90[0] > -1.5 and ci90[1] < 1.5 else 'FAIL'}")
        print(f"  TOST delta=1.25pp: {'PASS' if ci90[0] > -1.25 and ci90[1] < 1.25 else 'FAIL'}")
        print(f"  videos with 6 Qs: {sum(1 for m in m_v if m == 6)}, 5 Qs: {sum(1 for m in m_v if m == 5)}")

    # B* - 1 and B* neighboring integer stage gaps for the 5 roots
    print("\n=== B* NEIGHBORING INTEGER STAGE GAPS ===")
    z_b32 = REPO_ROOT / "evidence/archives/streaming-memory-32g-2026-12-11/run.zip"
    z_pb = REPO_ROOT / "evidence/archives/path-b-32g-2026-12-13/path_b_32g_run.zip"
    roots = [
        ("0.5B/F8/245", z_b32, "run/cells/245-0.5b-f8-kv784-all/attribution/job.json", "0.5b", 8, 4529),
        ("0.5B/F16/245", z_b32, "run/cells/245-0.5b-f16-kv784-all/attribution/job.json", "0.5b", 16, 16335),
        ("7B/F8/245", z_pb, "245-7b-f8-kv4000-all-attribution/job.json", "7b", 8, 3774),
        ("7B/F16/245", z_b32, "run/cells/245-7b-f16-kv16000-all/attribution/job.json", "7b", 16, 8904),
        ("0.5B/F16/227", z_pb, "227-0.5b-f16-kv16000-all-attribution/job.json", "0.5b", 16, 18908),
    ]
    for lbl, zp, member, mod, fr, bstar in roots:
        with zipfile.ZipFile(zp) as zf:
            if member not in zf.namelist():
                print(f"  {lbl}: member missing ({member})")
                continue
            jb = json.loads(zf.read(member))
        sc = [tuple(x) for x in jb["schedule"]]
        pref = int(jb["prefix"])
        gaps = []
        for bv in (bstar - 1, bstar):
            ns = SimpleNamespace(model=mod, frames=fr, budget=bv, arm="all")
            st = {s: v / MIB + cal[s] for s, v in smm.stage_bytes(ns, sc, pref).items()}
            gaps.append(round(st["qa_decode"] - st["chunk_prefill"], 4))
        print(f"  {lbl:14s}: B*={bstar:5d} | gap(B*-1)={gaps[0]:+.4f} MiB, gap(B*)={gaps[1]:+.4f} MiB")

    # 30 Clip-453 calibration residuals
    print("\n=== 30 CLIP-453 CALIBRATION RESIDUALS ===")
    anchors = lock["baseline_32g"]["merged"]["anchors"]
    all_res = []
    stage_meds = {}
    for s in STAGES:
        vals = [round(a["observed_stages_MiB"][s] - a["prediction"]["stages_MiB"][s], 2) for a in anchors]
        stage_meds[s] = statistics.median(vals)
        all_res.extend(vals)
        print(f"  {s:16s}: {vals}  med={stage_meds[s]:.2f}")
    print(f"  Pooled median (30): {statistics.median(all_res):.2f}; Median of 6 stage meds: {statistics.median(stage_meds.values()):.3f}")


if __name__ == "__main__":
    main()
