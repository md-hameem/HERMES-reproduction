"""Round-2 evidence-bound CPU analyses and deterministic audit lock.

Run without arguments to build the lock/report from frozen receipts. --check
recomputes derived results and validates the recorded local timing observation
without measuring wall time again or writing files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "paper/paper_tcsvt"
LOCK = PAPER / "audit_round2_lock.json"
REPORT = ROOT / "docs/reports/2026-12-23_round2_audit_cpu_closure.md"
TOKEN_LENGTHS = PAPER / "streamingbench_2495_prompt_lengths.json"
sys.path.insert(0, str(ROOT / "scripts"))

def round2_replay(smm, job, schedule, offsets, suppress=False, relocate=False):
    """Replay the locked stage_bytes equations, optionally suppressing additive rotary scratch for every J."""
    m = smm.MODELS[job["model"]]
    logits, capture, share = smm.ARMS[job["arm"]]
    J = 1 if share else m.layers
    widths = dict.fromkeys(smm.STAGES, 0)
    peaks, growth_events = {}, []
    P = 32768
    physical = logical = int(job["prefix"])
    cursor = 0

    def pos(n):
        return 8*m.layers*n

    def base(rows):
        return m.weights + 4*m.dim*rows + 2*m.layers*m.dim + 8*729

    def record(stage, value, detail):
        if value > widths[stage]:
            widths[stage] = value
            peaks[stage] = {**detail, "bytes": value, "raw_mib": value/smm.MIB}

    def forward(stage, c, q, start, overhead, logit_rows):
        nonlocal P
        k = c + q
        raw_mask = 2*q*(k+1) if q > 1 and c else 0
        mask = 2*q*((k+8)//8)*8 if raw_mask else 0
        att = 4*q*m.hidden + 4*k*m.hidden + mask
        mlp = 4*q*m.hidden + 6*q*m.mlp + mask
        projection = 6*m.vocab*logit_rows
        mask_copy = raw_mask + mask if mask != raw_mask else mask
        old = P
        P = max(P, start+q)
        buffers = {"attention": att, "mlp": mlp, "projection": projection, "mask_copy": mask_copy}
        R = base(J*P) + overhead + max(buffers.values())
        terms = {"stage": stage, "cursor": cursor, "cutoff": cutoff, "c": c, "q": q, "k": k, "logical_start": start,
                 "old_P": old, "new_P": P, "J": J, "base_bytes": base(J*P), "overhead_bytes": overhead,
                 "buffers_bytes": buffers, "mask_raw_bytes": raw_mask, "mask_aligned_bytes": mask, "R_bytes": R,
                 "branch": "R"}
        record(stage, R, terms)
        if P > old:
            scratch = m.dim*(16*P+4*old)
            # For positive P'-P the frozen loop attains its maximum at b=J.
            gamma = base(J*P) + overhead + att + scratch
            info = {**terms, "Gamma_bytes": gamma, "scratch_bytes": scratch,
                    "Gamma_minus_R_bytes": gamma-R, "Gamma_minus_R_mib": (gamma-R)/smm.MIB,
                    "persistent_delta_bytes": 4*m.dim*J*(P-old), "branch": "Gamma"}
            growth_events.append(info)
            if not suppress:
                record(stage, gamma, info)

    def answer(question_tokens):
        q = question_tokens
        forward("qa_prefill", physical, q, logical, pos(physical+q)+8*q+2*q*m.hidden+m.kv*(2*physical+q), q)
        for step in range(16):
            c = physical+q+step
            forward("qa_decode", c, 1, logical+q+step, pos(c+1)+8+2*m.hidden+m.kv*(physical+2*c+1)+4*m.vocab*(q if step == 0 else 1), 1)

    for cutoff, question_tokens in schedule:
        stop = math.ceil(cutoff/2)
        while cursor < stop:
            f = min(int(job["frames"]), stop-cursor)
            q = 196*f
            x = 2*f*3*384**2
            a = 2*f*729*1152
            mv = 2*f*729*4304
            y = 2*q*m.hidden
            z = 2*f*729*m.hidden
            entry = base(J*P)+pos(physical)+m.kv*physical+x
            info = {"cursor": cursor, "cutoff": cutoff, "f": f, "c": physical, "P": P, "entry_bytes": entry}
            record("vision_tower", entry+max((0 if capture else 25)*a+2*a+2*mv,(2 if capture else 28)*a), info)
            record("projector_pool", entry+(1 if capture else 28)*a+max(2*z,z+y), info)
            k = physical+q
            forward("chunk_prefill",physical,q,logical,pos(physical)+x+y+m.kv*(physical+k),1 if logits else q)
            logical += q
            retained = min(k, int(job["prefix"])+int(job["budget"]))
            reset = k > retained and logical-1 > 31744
            comp = base(J*P)+m.kv*k+pos(k)
            reset_term = 0
            if k > retained:
                comp += m.kv*retained+pos(k)+2*pos(retained)
                if reset:
                    reset_term = 2*retained*(m.hidden+12*m.dim+3*m.kv_heads*m.dim)
                    comp += reset_term
            record("compression",comp,{"cursor":cursor,"cutoff":cutoff,"f":f,"k":k,"P":P,"logical_pre":logical,
                                      "retained":retained,"reset":reset,"reset_term_bytes":reset_term})
            logical = retained if reset else logical
            physical = retained
            cursor += f
        if not relocate:
            answer(question_tokens)
    if relocate:
        for cutoff, question_tokens in schedule:
            answer(question_tokens)
    stages = {s: widths[s]/smm.MIB+offsets[s] for s in smm.STAGES}
    return stages, peaks, growth_events



def r2_pct(values, quantiles=(.025, .975)):
    import numpy as np
    return [float(v) for v in np.quantile(values, quantiles)]


def r2_bootstrap(groups):
    """Fixed-seed cluster bootstrap, resampling entire clips."""
    import numpy as np
    values = np.array([statistics.mean(v) for v in groups.values()])
    sums = np.array([sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    indices = np.random.default_rng(20261223).integers(0, len(values), (10000, len(values)))
    return {"equal_clip_ci95": r2_pct(values[indices].mean(axis=1)),
            "cell_weighted_ci95": r2_pct(sums[indices].sum(axis=1)/counts[indices].sum(axis=1))}


def r2_score(stages, row):
    import streaming_memory_model as sm
    ordered = sorted(sm.STAGES, key=stages.get, reverse=True)
    peak = stages[ordered[0]]
    return {"winner": ordered[0], "peak_mib": peak, "hit": ordered[0] == row["meas_win"],
            "signed_error_mib": peak-row["meas_peak"], "margin_mib": peak-stages[ordered[1]],
            "stages_mib": stages}


def r2_summary(pairs):
    from build_part3_lock import wilson
    if not pairs:
        return {"n": 0, "hits": 0, "equal_clip_accuracy": None, "wilson95": None,
                "medae_mib": None, "maxae_mib": None}
    groups = defaultdict(list)
    errors = []
    for row, score in pairs:
        groups[row["job"]["sample"]].append(int(score["hit"]))
        errors.append(abs(score["signed_error_mib"]))
    hits = sum(map(sum, groups.values()))
    return {"n": len(pairs), "hits": hits, "equal_clip_accuracy": statistics.mean(map(statistics.mean, groups.values())),
            "wilson95": wilson(hits, len(pairs)), **r2_bootstrap(groups),
            "medae_mib": statistics.median(errors), "maxae_mib": max(errors)}


def r2_exact_p(b, c):
    n = b + c
    return min(1., 2*sum(math.comb(n, i) for i in range(min(b,c)+1))/2**n)


def r2_holm(results, field, raw_key="p_raw", adjusted_key="p_holm"):
    ordered = sorted(results, key=lambda item: results[item][field][raw_key])
    running = 0.
    for i, key in enumerate(ordered):
        target = results[key][field]
        running = max(running, min(1., (len(ordered)-i)*target[raw_key]))
        target[adjusted_key] = running


def r2_clip_permutation(groups):
    from itertools import product
    denominator = math.lcm(*(len(v) for v in groups.values()))
    values = [sum(v) * (denominator // len(v)) for v in groups.values() if sum(v)]
    observed = abs(sum(values))
    return sum(abs(sum(a*b for a,b in zip(signs,values))) >= observed
               for signs in product((-1,1), repeat=len(values))) / 2**len(values)


def r2_c2():
    import numpy as np
    import streaming_memory_model as sm
    import run_part2a_analyses as part2
    truth = round2_truth(ROOT)
    rows = truth[5:]
    c2 = rows[30:]
    assert len(rows)==102 and len(c2)==72
    offsets = json.loads((ROOT/"paper/numbers_lock.json").read_text(encoding="utf8"))["merged"]["calibration_offsets_mib"]
    modes, ledger = {}, {}
    for mode, suppress in (("gamma_zero",True),("gamma_enabled",False)):
        scores = {}
        for row in rows:
            j=row["job"]; cid=row["cell"]
            raw, peaks, growth = round2_replay(sm,j,j["schedule"],sm.ZERO,suppress)
            if not suppress:
                assert raw == j["raw"]["stages"], cid
            cal = {s: raw[s]+offsets[s] for s in sm.STAGES}
            scores[cid]={"raw":r2_score(raw,row),"cal":r2_score(cal,row)}
            if row["cohort"] == "c2":
                schedule=j["schedule"]; last=max(t for t,q in schedule)
                variants={"end_collapse":[(last,q) for t,q in schedule],
                          "uniform_cutoff":[(last*(i+1)/len(schedule),q) for i,(t,q) in enumerate(schedule)],
                          "factual_relocation":schedule}
                for name, variant in variants.items():
                    st=round2_replay(sm,j,variant,offsets,suppress,name=="factual_relocation")[0]
                    scores[cid][name]=r2_score(st,row)
                scores[cid]["saturated_proxy"]=r2_score(part2._eval_saturated_single(j,offsets)[2],row)
            if suppress:
                ledger[cid]={"model":j["model"],"clip":j["sample"],"cohort":row["cohort"],
                    "measured_peak_mib":row["meas_peak"],"measured_stage":row["meas_win"],
                    "measured_stages_mib":row["measured"],"peak_terms":peaks,
                    "growth":[{k:e[k] for k in ("stage","old_P","new_P","J","persistent_delta_bytes","scratch_bytes","Gamma_minus_R_bytes")} for e in growth]}
        suites={"c2":c2,"clip245":rows[:16],"path_b":rows[16:30],"all102":rows}
        metrics={}
        for cohort,suite in suites.items():
            metrics[cohort]={}
            for scoring in ("raw","cal"):
                pairs=[(r,scores[r["cell"]][scoring]) for r in suite]
                subsets={"overall":pairs, **{scale:[(r,s) for r,s in pairs if r["job"]["model"]==scale] for scale in ("0.5b","7b")}}
                for lo,hi,label in ((0,10,"[0,10)"),(10,25,"[10,25)"),(25,50,"[25,50)"),(50,float("inf"),">=50")):
                    subsets[label]=[(r,s) for r,s in pairs if lo<=s["margin_mib"]<hi]
                metrics[cohort][scoring]={name:r2_summary(part) for name,part in subsets.items()}
        qualified={}
        for scoring in ("raw","cal"):
            qualified[scoring]={}
            for scale in ("overall","0.5b","7b"):
                sub=[scores[r["cell"]][scoring] for r in c2 if scale=="overall" or r["job"]["model"]==scale]
                qualified[scoring][scale]={"n":len(sub),**{str(t):sum(s["hit"] and abs(s["signed_error_mib"])<=t for s in sub) for t in (10,25,50)}}
        comparisons={}
        for variant in ("end_collapse","uniform_cutoff","factual_relocation","saturated_proxy"):
            groups=defaultdict(list)
            for r in c2:
                ss=scores[r["cell"]]
                groups[r["job"]["sample"]].append(int(ss["cal"]["hit"])-int(ss[variant]["hit"]))
            clip_deltas=[statistics.mean(v) for v in groups.values()]
            cell_deltas=[d for v in groups.values() for d in v]
            tests={}
            for unit,ds in (("clip",clip_deltas),("cell",cell_deltas)):
                b=sum(d>0 for d in ds); c=sum(d<0 for d in ds)
                tests[unit]={"b":b,"c":c,"ties":len(ds)-b-c,"n":len(ds),"p_raw":r2_exact_p(b,c),"mean_delta":statistics.mean(ds)}
            tests["clip"]["permutation_p_raw"] = r2_clip_permutation(groups)
            comparisons[variant]={**tests,**r2_bootstrap(groups),
                "clip_deltas":{str(k):statistics.mean(v) for k,v in sorted(groups.items())},
                "ablation":r2_summary([(r,scores[r["cell"]][variant]) for r in c2])}
        for unit in ("clip","cell"):
            r2_holm(comparisons,unit)
        r2_holm(comparisons,"clip","permutation_p_raw","permutation_p_holm")
        matched=set(r["job"]["sample"] for r in c2 if r["job"]["model"]=="7b")
        assert len(matched)==8
        balanced={scale:r2_summary([(r,scores[r["cell"]]["cal"]) for r in c2 if r["job"]["sample"] in matched and r["job"]["model"]==scale]) for scale in ("0.5b","7b")}
        matched_pairs=[]
        for clip in sorted(matched):
            per_scale={}
            for scale in ("0.5b","7b"):
                vals=[scores[r["cell"]]["cal"] for r in c2 if r["job"]["sample"]==clip and r["job"]["model"]==scale]
                per_scale[scale]={"n":len(vals),"accuracy":statistics.mean(v["hit"] for v in vals),
                                  "medae_mib":statistics.median(abs(v["signed_error_mib"]) for v in vals)}
            matched_pairs.append({"clip":clip,"scales":per_scale,
                                  "7b_minus_0.5b_medae_mib":per_scale["7b"]["medae_mib"]-per_scale["0.5b"]["medae_mib"],
                                  "7b_minus_0.5b_accuracy":per_scale["7b"]["accuracy"]-per_scale["0.5b"]["accuracy"]})
        signed={}
        for scale in ("overall","0.5b","7b"):
            pairs=[(r,scores[r["cell"]]["cal"]) for r in c2 if scale=="overall" or r["job"]["model"]==scale]
            vals=[s["signed_error_mib"] for r,s in pairs]
            signed[scale]={"underpredict":sum(v<0 for v in vals),"overpredict":sum(v>0 for v in vals),"exact":sum(v==0 for v in vals),
                           "n":len(vals),"min":min(vals),"median":statistics.median(vals),"max":max(vals)}
        modes[mode]={"metrics":metrics,"magnitude_qualified":qualified,"schedule_comparisons":comparisons,
                     "matched_clip_scale":balanced,"matched_clip_pairs":matched_pairs,"signed_errors":signed,"cell_scores":scores}
    multiplicity=Counter(r["job"]["sample"] for r in c2)
    c2_path=ROOT/"evidence/archives/path-c-v3-2026-12-18/path_c2_untargeted.zip"
    from build_audit_closure import closure_member
    eos=[]; subarms=Counter()
    with zipfile.ZipFile(c2_path) as z:
        for r in c2:
            job = closure_member(z,"c2/c2-"+r["cell"]+"-attribution/job.json")
            subarms[job["subarm"]]+=1
            attempt_receipt=closure_member(z,"c2/c2-"+r["cell"]+"-attribution/receipt.json")
            guard_recovered=any(a["status"]!="ok" for a in attempt_receipt["attempts"])
            answers = r["lean"]["answers"]
            lengths = [len(a["tokens"]) for a in answers]
            assert len(lengths) == len(r["job"]["schedule"])
            assert [a["tokens"] for a in answers] == [a["tokens"] for a in r["attribution"]["answers"]]
            assert all(a["tokens"][-1] == 151645 for a in answers if len(a["tokens"]) < 16)
            eos.append({"cell":r["cell"],"clip":r["job"]["sample"],"subarm":job["subarm"],"event_count":len(lengths),
                        "tokens":lengths,"early_stops":sum(n<16 for n in lengths),"attribution_retry":guard_recovered})
    assert sum(r["event_count"] for r in eos)==360 and sum(r["early_stops"] for r in eos)==291
    initial=[r for r in eos if not r["attribution_retry"]]
    assert sum(r["event_count"] for r in initial)==350 and sum(r["early_stops"] for r in initial)==283
    eos_subarms = {subarm: {"n": sum(r["event_count"] for r in eos if r["subarm"] == subarm),
                            "early": sum(r["early_stops"] for r in eos if r["subarm"] == subarm)}
                   for subarm in sorted(subarms)}
    assert Counter(multiplicity.values())=={2:16,5:8}
    assert sorted(subarms.values())==[8,8,8,24,24]
    # Stage decomposition: exact byte accounting at the predicted peak in each arm.
    with zipfile.ZipFile(ROOT/"evidence/archives/part3_2026_12/path_d_g1_timing.zip") as z:
        jobs=json.loads(z.read("protocol.json"))["jobs"]["g1"]
        orders={}
        for tag in ("order20","order140"):
            j=next(j for j in jobs if j["id"]=="84-"+tag)
            r=json.loads(z.read(j["id"]+".json"))["result"]
            st,pk,growth=round2_replay(sm,j,j["schedule"],offsets)
            assert st==j["cal"]["stages"]
            win=r["winner"]; qd,cp=pk["qa_decode"],pk["chunk_prefill"]
            m=sm.MODELS[j["model"]]
            # The first-step carry can be identified from the overhead identity for q=1.
            c=qd["c"]; q=qd["q"]
            nonlogit=8*m.layers*(c+1)+8+2*m.hidden+m.kv*((int(j["prefix"])+int(j["budget"]))+2*c+1)
            carry=qd["overhead_bytes"]-nonlogit
            orders[tag]={"predicted_stages_mib":st,"measured_stages_mib":{s:r["stages"][s]["peak_allocated_MiB"] for s in sm.STAGES},
                         "winner":win,"predicted_peak_mib":max(st.values()),"measured_peak_mib":r["peak_allocated_MiB"],
                         "b_QD_bytes":qd["bytes"],"b_CP_bytes":cp["bytes"],"qd_peak_terms":qd,"cp_peak_terms":cp,
                         "qd_prompt_logit_carry_bytes":carry}
        a,b=orders["order20"],orders["order140"]; pred=a["predicted_peak_mib"]-b["predicted_peak_mib"]; meas=a["measured_peak_mib"]-b["measured_peak_mib"]
        order={"arms":orders,"predicted_delta_mib":pred,"measured_delta_mib":meas,"excess_mib":pred-meas,
               "raw_stage_gap_mib":(a["b_QD_bytes"]-b["b_CP_bytes"])/sm.MIB,
               "offset_QD_minus_CP_mib":offsets["qa_decode"]-offsets["chunk_prefill"],
               "QD_residual_mib":a["predicted_peak_mib"]-a["measured_peak_mib"],
               "CP_residual_mib":b["predicted_peak_mib"]-b["measured_peak_mib"],
               "QD20_minus_QD140_raw_mib":(a["b_QD_bytes"]-b["b_QD_bytes"])/sm.MIB,
               "QD20_minus_QD140_logit_carry_mib":(a["qd_prompt_logit_carry_bytes"]-b["qd_prompt_logit_carry_bytes"])/sm.MIB,
               "QD20_minus_QD140_other_bytes_mib":(a["b_QD_bytes"]-b["b_QD_bytes"]-a["qd_prompt_logit_carry_bytes"]+b["qd_prompt_logit_carry_bytes"])/sm.MIB,
               "note":"Residual difference is exact. Receipts do not attribute the measured remaining error to individual tensors."}
        assert math.isclose(order["raw_stage_gap_mib"]+order["offset_QD_minus_CP_mib"],pred)
    residual_rows=[]
    for r in c2:
        j=r["job"]; m=sm.MODELS[j["model"]]; score=modes["gamma_zero"]["cell_scores"][r["cell"]]["cal"]
        for stage in sm.STAGES:
            pk=ledger[r["cell"]]["peak_terms"][stage]
            residual_rows.append({"cell":r["cell"],"scale":j["model"],"stage":stage,"winner":score["winner"]==stage,
                "L":m.layers,"d":m.hidden,"kappa":m.kv,"k":pk.get("k",pk.get("c",0)+196*pk.get("f",0)),
                "pred_minus_meas_mib":score["stages_mib"][stage]-r["measured"][stage]})
    correlations={}
    for key,subset in (("all_winners",[r for r in residual_rows if r["winner"]]),("7b_winners",[r for r in residual_rows if r["winner"] and r["scale"]=="7b"]),
                       *((s,[r for r in residual_rows if r["stage"]==s]) for s in sm.STAGES)):
        y=[r["pred_minus_meas_mib"] for r in subset]
        correlations[key]={f:float(np.corrcoef([r[f] for r in subset],y)[0,1]) if len(set(r[f] for r in subset))>1 and len(set(y))>1 else None for f in ("L","d","kappa","k")}
    # Exact winning-stage peak residuals use lean measurements, distinct from
    # the stage-by-stage residuals against attribution measurements above.
    winner_rows = []
    for r in c2:
        cid = r["cell"]
        score = modes["gamma_zero"]["cell_scores"][cid]["cal"]
        peak = ledger[cid]["peak_terms"][score["winner"]]
        m = sm.MODELS[r["job"]["model"]]
        winner_rows.append({"cell": cid, "scale": r["job"]["model"], "stage": score["winner"],
                            "L": m.layers, "d": m.hidden, "kappa": m.kv,
                            "k": peak.get("k", peak.get("c", 0)),
                            "signed_error_mib": score["signed_error_mib"]})
    winner_correlations = {}
    for cohort, subset in (("all",winner_rows), ("7b",[r for r in winner_rows if r["scale"] == "7b"])):
        y = [r["signed_error_mib"] for r in subset]
        winner_correlations[cohort] = {f: float(np.corrcoef([r[f] for r in subset], y)[0,1])
                                       if len(set(r[f] for r in subset)) > 1 else None
                                       for f in ("L","d","kappa","k")}
    anchor_rows=[]
    for r in truth[:5]:
        j=r["job"]; pred=j["raw"]["stages"]
        anchor_rows.append({"cell":r["cell"],"measured_stages_mib":r["measured"],"raw_stages_mib":pred,
                            "measured_minus_raw_mib":{s:r["measured"][s]-pred[s] for s in sm.STAGES},
                            "analytical_peak_terms":round2_replay(sm,j,j["schedule"],sm.ZERO)[1]})
    return {"gamma_modes":modes,"design":{"multiplicities":dict(sorted(multiplicity.items())),"multiplicity_counts":dict(Counter(multiplicity.values())),
             "per_subarm":dict(sorted(subarms.items())),"matched_clips":sorted(matched)},
            "early_eos":{"n":360,"early":291,"initial_attribution_success":{"n":350,"early":283,"excluded_cells":[r["cell"] for r in eos if r["attribution_retry"]]},"per_subarm":eos_subarms,"per_cell":eos,"definition":"Generated token count strictly below 16, including terminal EOS. 283/350 reproducible by excluding the two initially guarded attribution cells; final 72-cell cohort has 291/360."},
            "g1_prompt_order":order,
            "diagnostics":{"stage_residuals":residual_rows,"correlations":correlations,"winning_stage_residuals":winner_rows,"winning_peak_correlations":winner_correlations,"anchor_offsets_mib":offsets,"anchor_rows":anchor_rows,
                "interpretation":"L, d and kappa are constant within scale and perfectly confounded across two scales. Correlation cannot identify a missing scale term. Offsets are measured-minus-modeled stage medians, not measured individual tensor compositions. Stage receipts identify peaks, not all live allocations."},
            "gamma_definition":"R retains Base(J P') including 4 d_h J (P'-P) persistent growth; the gamma_zero replay omits only the additional growth branch. Frozen offsets retained unchanged, so this is post-hoc sensitivity.",
            "ledger":ledger,"bootstrap":{"seed":20261223,"resamples":10000,"unit":"clip"},
            "holm_family":"Four ablations within each Gamma mode and experimental unit"}

def r2_timing_summary(samples):
    vals=[v/1e9 for v in samples]
    return {"n":len(vals), "min_s":min(vals), "median_s":statistics.median(vals),
            "p95_s":r2_pct(vals,(.95,))[0], "max_s":max(vals), "mean_s":statistics.mean(vals)}


def r2_local_timing(jobs):
    import os, platform, subprocess, time
    import streaming_memory_model as sm
    def run(selected):
        cells=[sm.Cell(*(j[k] for k in ("sample","model","frames","budget","arm"))) for j in selected]
        numbers=[]
        for i in range(10000):
            idx=i%len(cells)
            j=selected[idx]
            start=time.perf_counter_ns()
            sm.stage_bytes(cells[idx],j["schedule"],j["prefix"])
            numbers.append(time.perf_counter_ns()-start)
        return {"cells":[j["cell"] for j in selected],"samples_ns":numbers,"summary":r2_timing_summary(numbers)}
    try:
        model=subprocess.check_output(["powershell","-NoProfile","-Command","(Get-CimInstance Win32_Processor).Name"],text=True,timeout=20).strip() if platform.system()=="Windows" else next(l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name"))
    except (OSError, subprocess.SubprocessError, StopIteration):
        model=platform.processor()
    return {"cpu_model":model,"platform":platform.platform(),"python":platform.python_version(),
            "logical_cores":os.cpu_count(),"first_clip245":run(jobs[:1]),"all102_round_robin":run(jobs),
            "protocol":"10,000 uncached stage_bytes calls for first evaluation cell, and 10,000 round-robin calls distributed across all 102 evaluation cells. Cell creation, imports and I/O outside timing. Wall-clock samples are immutable local observations, not recomputed in --check."}


def r2_cpu_timing(prior):
    with zipfile.ZipFile(ROOT/"evidence/archives/part3_2026_12/path_d_30_faketensor.zip") as z:
        jobs=json.loads(z.read("protocol.json"))["jobs"]["cpu"][5:]
        cpu=json.loads(z.read("cpu.json"))["result"]
    out={}
    for method in ("analytical","fake"):
        r=cpu[method]
        vals={"cold_s":r["cold_process_s"],"batch_s":r["batch_wall_s"],"warm_median_s":statistics.median(c["warm_s"][1] for c in r["cells"])}
        out[method]={**vals,"printed_9sig":{k:format(v,".9g") for k,v in vals.items()},
                     "warm_repeats":r["warm_repeats"]}
    ratios={}
    for key in ("cold_s","batch_s","warm_median_s"):
        full=out["fake"][key]/out["analytical"][key]
        display=float(out["fake"]["printed_9sig"][key])/float(out["analytical"]["printed_9sig"][key])
        assert round(full,1)==round(display,1)
        ratios[key]={"full":full,"from_printed":display,"display_1dp":round(full,1)}
    obs=prior if prior is not None else r2_local_timing(jobs)
    for key,cells in (("first_clip245",jobs[:1]),("all102_round_robin",jobs)):
        run=obs[key]
        assert run["cells"]==[j["cell"] for j in cells]
        assert len(run["samples_ns"])==10000 and all(isinstance(v,int) and v>0 for v in run["samples_ns"])
        assert run["summary"]==r2_timing_summary(run["samples_ns"])
    return {"archived":out,"speedup":ratios,"local_observation":obs,
            "archived_cpu":cpu["cpu"],"hardware_match":False}


def r2_tokenizer():
    import os, re
    import streaming_memory_model as sm
    cache=Path(os.environ.get("HF_HUB_CACHE",os.environ.get("HUGGINGFACE_HUB_CACHE",str(Path(os.environ.get("HF_HOME",Path.home()/".cache/huggingface"))/"hub"))))
    model=cache/"models--llava-hf--llava-onevision-qwen2-0.5b-ov-hf"
    candidates=sorted(model.glob("snapshots/*/tokenizer.json"))
    if not candidates:
        return {"local_tokenizer_available":False,"n_expected":2495,"archived_lengths":175,
                "reason":"No tokenizer.json in the pinned OneVision Hugging Face model cache. Full token lengths deferred to Commit 32."},None
    from tokenizers import Tokenizer
    annotation=ROOT/"data/streamingbench/streamingbench_realtime.json"
    annotations=json.loads(annotation.read_text(encoding="utf8"))
    archive=json.loads((ROOT/"paper/paper_tcsvt/audit_closure_lock.json").read_text(encoding="utf8"))
    known=archive["c3"]["annotation_stats"]["tokenized_question_lengths_by_clip"] if "annotation_stats" in archive["c3"] else next(v["tokenized_question_lengths_by_clip"] for v in archive["c3"].values() if isinstance(v,dict) and "tokenized_question_lengths_by_clip" in v)
    assert sum(map(len,known.values()))==175
    for file in candidates:
        tokenizer=Tokenizer.from_file(str(file))
        data={str(int(re.search(r"sample_(\d+)_",r["video_path"])[1])):[len(tokenizer.encode(sm.prompt_text(q)).ids) for q in r["conversations"]] for r in annotations}
        if all(data[k]==v for k,v in known.items()):
            vals=[v for lens in data.values() for v in lens]
            assert len(vals)==2495
            result={"tokenizer_sha256":hashlib.sha256(file.read_bytes()).hexdigest(),"tokenizer_snapshot":file.parent.name,
                    "annotation_sha256":hashlib.sha256(annotation.read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
                    "n":len(vals),"verified_matches":175,"min":min(vals),"median":statistics.median(vals),
                    "p95":r2_pct(vals,(.95,))[0],"max":max(vals),"lengths_by_clip":data}
            return {"local_tokenizer_available":True,**{k:v for k,v in result.items() if k!="lengths_by_clip"}},result
    raise ValueError("Local tokenizer failed the required 175 archived prompt length matches")


# Round-2 items 1 and 2: archive truth, empirical regression and CPU calibration.
def round2_truth(root):
    """Return all 107 registered rows in anchor/sweep/Path B/C2 order."""
    import json
    import zipfile
    from contextlib import ExitStack
    from pathlib import Path

    root = Path(root)
    archives = root / 'evidence/archives'
    with ExitStack() as stack:
        def opened(name):
            return stack.enter_context(zipfile.ZipFile(archives / name))

        base = opened('streaming-memory-32g-2026-12-11/run.zip')
        complete = opened('streaming-memory-completion-32g-2026-12-11/completion_run.zip')
        path_b = opened('path-b-32g-2026-12-13/path_b_32g_run.zip')
        c2 = opened('path-c-v3-2026-12-18/path_c2_untargeted.zip')
        cpu = opened('part3_2026_12/path_d_30_faketensor.zip')
        plan = json.loads(cpu.read('protocol.json'))
        predictions = json.loads(cpu.read('cpu.json'))['result']['analytical']['cells']
        assert len(plan['jobs']['cpu']) == 107 and len(predictions) == 102

        def get(z, member):
            return json.loads(z.read(member))

        def attempt(z, prefix):
            rec = get(z, prefix + '/receipt.json')
            success = [i for i, a in enumerate(rec['attempts'], 1) if a['status'] == 'ok']
            assert len(success) == 1, prefix
            return get(z, prefix + f'/attempt{success[0]}.json')

        rows = []
        for index, frozen in enumerate(plan['jobs']['cpu']):
            cid = frozen['cell']
            cohort = 'anchor' if index < 5 else 'sweep' if index < 21 else 'extra' if index < 35 else 'c2'
            if index < 21:
                prefix = f'run/cells/{cid}/'
                attr_name = prefix + 'attribution/worker.json'
                attr_archive = base if attr_name in base.namelist() else complete
                attr = get(attr_archive, attr_name)
                original = get(attr_archive, prefix + 'attribution/job.json')
                lean_name = prefix + 'lean/worker.json'
                lean_archive = base if lean_name in base.namelist() else complete
                lean = get(lean_archive, lean_name)
                source = {'attribution': f'{Path(attr_archive.filename).name}:{attr_name}', 'lean': f'{Path(lean_archive.filename).name}:{lean_name}'}
            else:
                z, prefix = (path_b, cid) if cohort == 'extra' else (c2, f'c2/c2-{cid}')
                attr, lean = attempt(z, prefix + '-attribution'), attempt(z, prefix + '-lean')
                original = get(z, prefix + '-attribution/job.json')
                source = {'attribution': f'{Path(z.filename).name}:{prefix}-attribution', 'lean': f'{Path(z.filename).name}:{prefix}-lean'}
            assert attr['status'] == lean['status'] == 'ok' and attr['cell'] == lean['cell'] == cid
            measured = {s: part['peak_allocated_MiB'] for s, part in attr['stages'].items()}
            winner = max(measured, key=measured.get)
            rounded = predictions[index - 5] if index >= 5 else None
            if rounded is not None:
                assert rounded['cell'] == cid and winner == rounded['stage'], (cid, winner, rounded['stage'])
                assert abs(rounded['measured'] - lean['peak_allocated_MiB']) <= .005001, (cid, rounded['measured'], lean['peak_allocated_MiB'])
            rows.append({'job': {**original, **frozen}, 'cell': cid, 'cohort': cohort,
                         'measured': measured, 'meas_peak': lean['peak_allocated_MiB'], 'meas_win': winner,
                         'displayed_meas_peak': rounded['measured'] if rounded else None,
                         'attribution': attr, 'lean': lean, 'source': source})
    assert len({r['cell'] for r in rows}) == 107
    return rows


def _round2_stage_metrics(rows, predictions, direct=None):
    from collections import defaultdict
    from statistics import mean, median

    assert len(rows) == len(predictions) and rows
    by_clip, abs_errors, ledger = defaultdict(list), [], []
    for i, (row, pred) in enumerate(zip(rows, predictions)):
        winner = max(pred, key=pred.get)
        peak = pred[winner]
        hit = winner == row['meas_win']
        err = peak - row['meas_peak']
        abs_errors.append(abs(err))
        by_clip[row['job']['sample']].append(int(hit))
        ledger.append({'cell': row['cell'], 'measured_peak_mib': row['meas_peak'], 'measured_stage': row['meas_win'],
                       'predicted_peak_mib': peak, 'predicted_stage': winner, 'hit': hit,
                       'signed_error_mib': err, 'stages_mib': pred})
        if direct is not None:
            ledger[-1]['direct_peak_mib'] = direct[i]
            ledger[-1]['direct_signed_error_mib'] = direct[i] - row['meas_peak']
    result = {'n': len(rows), 'hits': sum(r['hit'] for r in ledger),
              'equal_clip_accuracy': mean(mean(v) for v in by_clip.values()),
              'medae_mib': median(abs_errors), 'maxae_mib': max(abs_errors), 'mean_ae_mib': mean(abs_errors),
              'rows': ledger}
    if direct is not None:
        errors = [abs(r['direct_signed_error_mib']) for r in ledger]
        result['direct_peak'] = {'medae_mib': median(errors), 'maxae_mib': max(errors), 'mean_ae_mib': mean(errors)}
    return result


def _round2_features(row, sm):
    """Known-schedule maxima from FIFO replay; use no measured target features."""
    from math import ceil

    j = row['job']
    model = sm.MODELS[j['model']]
    logits, capture, share = sm.ARMS[j['arm']]
    c = j['prefix']
    cursor = 0
    cmax, qmax = c, 0
    for cutoff, _ in j['schedule']:
        stop = ceil(cutoff / 2)
        while cursor < stop:
            f = min(j['frames'], stop-cursor)
            q = 196*f
            cmax, qmax = max(cmax, c), max(qmax, q)
            c = min(c+q, j['prefix']+j['budget'])
            cursor += f
        cmax = max(cmax, c)
    return [model.weights/sm.MIB, cmax, qmax, max(q for _, q in j['schedule']), int(logits), int(capture), 1 if share else model.layers]


def _round2_regression(rows, sm):
    """Linear/ridge empirical memory predictors with training-only feature scaling and CV."""
    import numpy as np
    from collections import defaultdict

    stages = tuple(sm.STAGES)
    all_features = ['W_MiB', 'c_max', 'q_max', 'Q_max', 'sigma_log', 'sigma_cap', 'J']
    rows = rows[5:]   # never train or score the five Clip-453 calibration anchors
    x = np.array([_round2_features(r, sm) for r in rows], dtype=float)
    y = np.array([[r['measured'][s] for s in stages] + [r['meas_peak']] for r in rows], dtype=float)
    clips = np.array([r['job']['sample'] for r in rows])
    scales = np.array([r['job']['model'] for r in rows])
    alpha_grid = (0.0001, 0.001, 0.01, 0.1, 1., 10., 100.)

    def fit_predict(train, test, cols, alpha):
        xt = x[np.ix_(train, cols)]
        mean = xt.mean(axis=0)
        sd = xt.std(axis=0)
        sd[sd == 0] = 1
        xt = (xt - mean) / sd
        xv = (x[np.ix_(test, cols)] - mean) / sd
        center = y[train].mean(axis=0)
        yt = y[train] - center
        if alpha == 0:
            w = np.linalg.lstsq(xt, yt, rcond=None)[0]
        else:
            w = np.linalg.solve(xt.T @ xt + alpha * np.eye(len(cols)), xt.T @ yt)
        return xv @ w + center, int(np.linalg.matrix_rank(xt)), w

    def cv(train, cols):
        unique = np.unique(clips[train])
        if len(unique) > 1:
            folds = [(train[clips[train] != clip], train[clips[train] == clip]) for clip in unique]
            kind = 'leave-training-clip-out'
        else:
            # Clip-245-only set has one clip; the only available training-only CV is cell-out.
            folds = [(np.delete(train, i), train[i:i+1]) for i in range(len(train))]
            kind = 'leave-training-cell-out (single training clip)'
        vals = {}
        for a in alpha_grid:
            vals[a] = float(np.mean([np.mean(np.abs(fit_predict(tr, va, cols, a)[0] - y[va])) for tr, va in folds]))
        return min(vals, key=vals.get), kind, {str(a): v for a, v in vals.items()}

    c2_ids = np.arange(30, 102)
    output = {}
    for family, cols in [('pooled', list(range(7))), ('per_scale_compact', [1, 2, 3])]:
        output[family] = {}
        for design in ('A_clip245', 'B_clip245_plus_pathB', 'C_c2_loco'):
            if design == 'A_clip245':
                outer = [(np.arange(16), c2_ids)]
            elif design == 'B_clip245_plus_pathB':
                outer = [(np.arange(30), c2_ids)]
            else:
                outer = [(c2_ids[clips[c2_ids] != c], c2_ids[clips[c2_ids] == c]) for c in np.unique(clips[c2_ids])]
            fit_groups = []
            for train, test in outer:
                if family == 'pooled':
                    fit_groups.append(('pooled', train, test))
                else:
                    for scale in sorted(set(scales[test])):
                        tr = train[scales[train] == scale]
                        te = test[scales[test] == scale]
                        assert len(tr) > 1
                        fit_groups.append((scale, tr, te))
            all_modes = {}
            # Reuse each CV result across the three model variants.
            cv_info = [cv(tr, cols) for _, tr, _ in fit_groups]
            for mode in ('linear', 'ridge_alpha_1', 'ridge_cv'):
                preds = np.full((102, len(stages) + 1), np.nan)
                ledger = []
                for (scale, train, test), (cv_alpha, cv_kind, cv_scores) in zip(fit_groups, cv_info):
                    alpha = 0. if mode == 'linear' else 1. if mode == 'ridge_alpha_1' else cv_alpha
                    pred, rank, _ = fit_predict(train, test, cols, alpha)
                    preds[test] = pred
                    ledger.append({'scale': scale, 'train_n': len(train), 'test_n': len(test),
                                   'train_clips': sorted(set(int(i) for i in clips[train])), 'test_clips': sorted(set(int(i) for i in clips[test])),
                                   'alpha': alpha, 'training_feature_rank': rank, 'cv_kind': cv_kind, 'cv_scores_mib': cv_scores if mode == 'ridge_cv' else None})
                assert np.all(np.isfinite(preds[c2_ids]))
                rounded = np.round(preds[c2_ids], 10)
                p = [dict(zip(stages, [float(v) for v in a[:-1]])) for a in rounded]
                direct = [float(v) for v in rounded[:, -1]]
                all_modes[mode] = _round2_stage_metrics([rows[i] for i in c2_ids], p, direct)
                all_modes[mode]['fits'] = ledger
            output[family][design] = all_modes
    overlap_b = sorted(set(clips[:30]) & set(clips[30:]))
    assert not overlap_b
    return {'features': all_features, 'compact_features': all_features[1:4],
            'feature_definitions': 'W frozen weight MiB; c_max maximum physical retained cache over all visual boundaries and before QA; q_max maximum actual visual chunk token count; Q_max maximum prompt length; sigma_log and sigma_cap binary optimization indicators; J number of distinct RoPE tables. All derive from frozen job schedule and model, with no measured information.',
            'method': 'OLS minimum-norm least squares and ridge on training-only standardized predictors, unpenalized intercept. Six separate stage targets plus independently fit lean peak target. CV selects alpha minimizing mean fold MAE across all seven targets, with leave-training-clip-out whenever at least two training clips; Clip 245 alone uses leave-training-cell-out. C2 LOCO CV is nested entirely inside each training fold; pooled coefficients are rank-deficient when optimization indicators coincide. The compact per-scale model uses three slopes plus intercept.',
            'training_test_clip_overlap_B': [int(i) for i in overlap_b], 'alpha_grid': list(alpha_grid),
            'designs': {'A': 16, 'B': 30, 'C': '24 clip-held-out folds'},
            'features_ledger': [{'cell': row['cell'], **dict(zip(all_features, _round2_features(row, sm)))} for row in rows],
            'results': output}


def _round2_cpu_calibration(root, rows, sm):
    import json
    import zipfile
    from statistics import median, mean

    zpath = root/'evidence/archives/part3_2026_12/path_d_30_faketensor.zip'
    with zipfile.ZipFile(zpath) as z:
        receipt = json.loads(z.read('cpu.json'))['result']
        anchor_offsets = {m: json.loads(z.read(m + '-offsets.json')) for m in ('analytical', 'fake')}
    eval_rows, c2_rows = rows[5:], rows[35:]
    stages = tuple(sm.STAGES)
    outcomes = {}
    predsets = {}
    # Use the archived exact raw/calibrated values for the original analytical and FakeTensor methods.
    for label, method in [('analytical_gamma_enabled', 'analytical'), ('fake', 'fake')]:
        a = receipt[method]['cells']
        assert [r['cell'] for r in a] == [r['cell'] for r in eval_rows]
        predsets[label] = {'raw': [r['raw'] for r in a], 'cal': [r['cal'] for r in a], 'anchor_offsets_mib': anchor_offsets[method]}
    zero = dict.fromkeys(stages, 0.)
    suppressed = [round2_replay(sm, r['job'], r['job']['schedule'], zero, suppress=True)[0] for r in rows]
    # The same all-J Gamma:=0 analytical replay is used by the primary C2 audit.
    offsets = {s: median(r['measured'][s] - p[s] for r, p in zip(rows[:5], suppressed[:5])) for s in stages}
    predsets['analytical_gamma_zero'] = {'raw': suppressed[5:], 'cal': [{s: p[s]+offsets[s] for s in stages} for p in suppressed[5:]], 'anchor_offsets_mib': offsets}

    for method, data in predsets.items():
        raw, cal = data['raw'], data['cal']
        modes = {}
        for key, pp in [('raw', raw), ('cal', cal)]:
            full = _round2_stage_metrics(eval_rows, pp)
            rounded_rows = [{**r, 'meas_peak': r['displayed_meas_peak']} for r in eval_rows]
            rounded = _round2_stage_metrics(rounded_rows, pp)
            flips = [a['cell'] for a,b in zip(full['rows'], rounded['rows']) if a['hit'] != b['hit']]
            modes[key] = {'all_full_precision': full, 'all_rounded_reference': {k:v for k,v in rounded.items() if k!='rows'},
                          'c2_full_precision': _round2_stage_metrics(c2_rows, pp[30:]),
                          'c2_rounded_reference': {k:v for k,v in _round2_stage_metrics(rounded_rows[30:], pp[30:]).items() if k!='rows'},
                          'stage_hit_flips': flips}
        c2_raw = raw[30:]
        loco = {}
        for variant in ('within_model_arm_stage_offsets', 'within_model_arm_global_peak_offset', 'all_C2_training_global_peak_offset'):
            preds, ledger = [], []
            for i, r in enumerate(c2_rows):
                j = r['job']
                train_idx = [k for k,t in enumerate(c2_rows) if t['job']['sample'] != j['sample'] and (variant == 'all_C2_training_global_peak_offset' or (t['job']['model'],t['job']['arm']) == (j['model'], j['arm']))]
                assert train_idx
                if variant.endswith('stage_offsets'):
                    offsets = {s: median(c2_rows[k]['measured'][s]-c2_raw[k][s] for k in train_idx) for s in stages}
                else:
                    scalar = median(c2_rows[k]['meas_peak'] - max(c2_raw[k].values()) for k in train_idx)
                    offsets = dict.fromkeys(stages, scalar)
                preds.append({s: c2_raw[i][s] + offsets[s] for s in stages})
                ledger.append({'cell': r['cell'], 'train_n': len(train_idx), 'offsets_mib': offsets})
            loco[variant] = _round2_stage_metrics(c2_rows, preds)
            loco[variant]['fit_ledger'] = ledger
        outcomes[method] = {'anchor_offsets_mib': data['anchor_offsets_mib'], 'reference_scores': modes, 'loco': loco}

    # Each FakeTensor anchor offset is median(measured - predicted) over five anchor arms.
    # The five raw anchor vectors are absent from the matched benchmark ZIP and cannot be
    # reconstructed from a median. Keep the 30 measured values and exact median residuals.
    fake_off = anchor_offsets['fake']
    anchor_rows = [{'cell': r['cell'], 'measured_stages_mib': r['measured'],
                    'analytical_raw_stages_mib': r['job']['raw']['stages'],
                    'fake_raw_stages_mib': None} for r in rows[:5]]
    comparison = {}
    for s in stages:
        residuals = [p[s] - row['measured'][s] for row,p in zip(c2_rows, predsets['fake']['raw'][30:])]
        shifted = [v+fake_off[s] for v in residuals]
        comparison[s] = {'anchor_median_raw_signed_residual_mib': -fake_off[s], 'anchor_fitted_offset_mib': fake_off[s],
                         'c2_raw_residual_mib': {'min': min(residuals), 'median': median(residuals), 'mean': mean(residuals), 'max': max(residuals), 'medae': median(abs(v) for v in residuals)},
                         'c2_shifted_residual_mib': {'min': min(shifted), 'median': median(shifted), 'mean': mean(shifted), 'max': max(shifted), 'medae': median(abs(v) for v in shifted)},
                         'c2_residual_rows': [{'cell':r['cell'], 'raw_signed_residual_mib': v, 'cal_signed_residual_mib': w} for r,v,w in zip(c2_rows,residuals,shifted)]}
    assert outcomes['analytical_gamma_enabled']['reference_scores']['cal']['all_full_precision']['hits'] == 95
    assert outcomes['fake']['reference_scores']['cal']['all_full_precision']['hits'] == 73
    return {'methods': outcomes, 'measurement_definition': 'Attribution determines stage identity and stage-level target memory. Exact successful lean peak determines peak error. Replacing rounded peak memory with exact lean memory affects magnitude only; stage labels independently verified from attribution maxima. LOCO stage offsets fit attribution stage residuals; scalar offsets fit lean peak residuals. Within-cohort grouping is model/arm and held-out clip exclusion.',
            'fake_anchor_diagnostic': {'anchor_rows': anchor_rows, 'stage_comparison': comparison,
                                       'raw_fake_anchor_vectors_available': False,
                                       'missing_evidence': 'Pinned CPU receipt serializes only the median offset and evaluation cells; all five raw anchor vectors were discarded by benchmark(). Individual raw anchor predictions cannot be identified from the six medians. The local package versions are different from the pinned archived receipt; no substitute values are invented.'}}


def round2_reg_cpu(root):
    from pathlib import Path
    import sys

    root = Path(root)
    sys.path.insert(0, str(root/'scripts'))
    sys.path.insert(0, str(root/'paper/paper_tcsvt/scripts'))
    import streaming_memory_model as sm

    rows = round2_truth(root)
    return {'regression': _round2_regression(rows, sm), 'cpu_calibration': _round2_cpu_calibration(root, rows, sm)}



def round2_g4():
    """Re-score frozen modern receipts and isolate the Round-2 sensitivities."""
    import inspect
    import math
    import statistics as stats
    import sys
    from collections import Counter, defaultdict
    from zipfile import ZipFile
    import build_gpu_closure_lock as g5
    import build_tcsvt_lock as tc
    import build_audit_closure as audit
    from build_part3_lock import wilson

    root = g5.ROOT
    if str(root / 'scripts') not in sys.path:
        sys.path.insert(0, str(root / 'scripts'))
    import streaming_memory_model as sm
    import path_c_memory_models as pm
    import part3_g4_modern_prospective as frozen

    mib = sm.MIB
    full = {'cast', 'cache', 'rotary', 'vision'}
    component_sets = {
        'legacy_445': set(), 'vision_only': {'vision'}, 'cache_only': {'cache'},
        'full_4571': full, 'full_minus_vision': full - {'vision'},
        'full_trace_intercept': full, 'p1': full, 'p1_trace_intercept': full,
        'p1_mask_k': full, 'p1_iv3_10qd': full, 'p1_mask_k_iv3_10qd': full,
    }
    source = inspect.getsource(frozen.predict)
    edits = {
        'return variant in (key + "_only", "full_4571")': 'return key in component_sets[variant]',
        'mask0 = 2 * q * (k + 1) if q > 1 and u else 0':
            'mask0 = 2 * q * (k + (0 if variant in ("p1_mask_k", "p1_mask_k_iv3_10qd") else 1)) if q > 1 and u else 0',
        'attention = 4 * (q + k) * m.hidden + mask':
            'attention = ((4 * k + (10 if iv and variant in ("p1_iv3_10qd", "p1_mask_k_iv3_10qd") else 8) * q) * m.hidden + mask + mask0 + (mask // 2 if mask0 else 0)) if variant.startswith("p1") else 4 * (q + k) * m.hidden + mask',
        'round(18.90 * sm.MIB)': 'round((9.125 if variant in ("full_trace_intercept", "p1_trace_intercept") else 18.90) * sm.MIB)',
    }
    for original, replacement in edits.items():
        assert source.count(original) == 1, original
        source = source.replace(original, replacement)
    namespace = dict(vars(frozen), VARIANTS=tuple(component_sets), component_sets=component_sets)
    exec(compile(source, '<round2 G4 sensitivity of frozen source>', 'exec'), namespace)
    predict = namespace['predict']

    def record(j, r, measured, measured_stages, variants):
        assert r['status'] == 'ok', j['id']
        iv = j['model'] in pm.INTERNVL_MODELS
        spec = (pm.INTERNVL_MODELS if iv else sm.MODELS)[j['model']]
        location = r['stages']['chunk_prefill']['location']
        chunks = [c for c in r['chunks'] if c[:3] == location]
        assert len(chunks) == 1, j['id']
        chunk = chunks[0]
        return {
            'id': j['id'], 'cell': j.get('cell', j['id']), 'clip': j['sample'],
            'family': 'InternVL3' if iv else 'OneVision', 'model': j['model'],
            'arm': j['arm'], 'budget': j['budget'], 'frames': j['frames'],
            'prefix': j['prefix'], 'meas_peak_mib': measured,
            'meas_stage': max(measured_stages, key=measured_stages.get),
            'meas_stages_mib': measured_stages, 'predictions': variants,
            'prefill_q': (chunk[2] - chunk[1]) * (256 if iv else 196),
            'prefill_k': max(chunk[3]), 'hidden': spec.hidden,
            'weights_bytes': spec.weights, 'kappa_bytes': spec.kv,
            'vocab': spec.vocab,
        }

    def metrics(rows, variant, mode, configs=False):
        preds = [r['predictions'][variant][mode] for r in rows]
        errors = [p['peak'] - r['meas_peak_mib'] for p, r in zip(preds, rows)]
        hits = [p['winner'] == r['meas_stage'] for p, r in zip(preds, rows)]
        result = {'n': len(rows), 'hits': sum(hits), 'wilson95': wilson(sum(hits), len(rows)),
                  'medae_mib': stats.median(map(abs, errors)), 'maxae_mib': max(map(abs, errors)),
                  'meanae_mib': stats.mean(map(abs, errors)), 'signed_mean_mib': stats.mean(errors)}
        if configs:
            groups = defaultdict(list)
            for r, hit in zip(rows, hits):
                groups[(r['model'], r['arm'], r['budget'])].append(hit)
            result['config_count'] = len(groups)
            result['all_correct_configs'] = sum(all(group) for group in groups.values())
            result['majority_correct_configs'] = sum(sum(group) > len(group)/2 for group in groups.values())
        return result

    def variant_metrics(rows, labels, configs=False):
        return {v: {mode: metrics(rows, v, mode, configs) for mode in ('raw', 'cal')} for v in labels}

    g4_path = g5.ARCHIVES / 'part3_2026_12/path_d_g4_modern.zip'
    outer = g5.read(g4_path.parent / 'sha256.json')
    assert g5.sha(g4_path.read_bytes()) == outer[g4_path.name]
    rows, dev = [], []
    with ZipFile(g4_path) as z:
        assert z.testzip() is None
        manifest = g5.member(z, 'sha256.json')
        assert set(manifest) == set(z.namelist()) - {'sha256.json'}
        for name, digest in manifest.items():
            assert g5.sha(z.read(name)) == digest, name
        protocol = g5.member(z, 'protocol.json')
        assert g5.sha((root / 'scripts/part3_g4_modern_prospective.py').read_bytes()) == protocol['scripts']['part3_g4_modern_prospective.py']
        offsets = protocol['offsets']
        for job in protocol['jobs']['g4']:
            r = g5.member(z, job['id'] + '.json')['result']
            if job['mode'] == 'dev_trace':
                assert r['status'] == 'ok', job['id']
                resident = r['events'][0][3]
                allocated = [v[0] for ptr, v in r['peak_live_blocks']['active'].items() if ptr not in resident]
                a = r['expected_a']
                assert Counter(allocated) == Counter([a]*5 + [4*a]*2 + [mib, int(8.125*mib)])
                assert sum(allocated) == 13*a + int(9.125*mib)
                dev.append({'id': job['id'], 'clip': job['sample'], 'requested': r['requested_hidden_states'], 'returned': r['hidden_states'],
                            'block_a_bytes': a, 'live_nonresident_bytes': sum(allocated),
                            'intercept_mib': (sum(allocated)-13*a)/mib})
                continue
            observed = {s: p['peak_allocated_MiB'] for s, p in r['stages'].items()}
            measured = r['peak_allocated_MiB']
            assert measured == max(observed.values())
            variants = predict(job, offsets)
            for key in ('legacy_445', 'vision_only', 'cache_only', 'full_4571'):
                assert variants[key] == job['components'][key], (job['id'], key)
                for mode in ('raw', 'cal'):
                    p = variants[key][mode]
                    assert (p['winner'] == max(observed, key=observed.get)) == r['scores'][key][mode]['hit']
                    assert abs(p['peak']-measured) == r['scores'][key][mode]['absolute_error_mib']
            rows.append(record(job, r, measured, observed, variants))
    assert len(rows) == 128 and len(dev) == 12 and len({(r['model'], r['arm'], r['budget']) for r in rows}) == 16
    assert all(not r['returned'] for r in dev if '-all' in r['id'])
    # Validate both archived studies and the previously locked P1 scores.
    old_lock = g5.read(g5.PAPER / 'gpu_closure_lock.json')
    old_audit = g5.read(g5.PAPER / 'audit_closure_lock.json')
    old_p1 = {r['id']: r for r in old_lock['p1']['rescore']['g4']['rows']}
    old_g4 = {r['id']: r for r in old_audit['g4']['rows']}
    for r in rows:
        for mode in ('raw', 'cal'):
            assert r['predictions']['p1'][mode]['stages'] == old_p1[r['id']]['scores']['p1'][mode]['stages_mib']
            assert r['predictions']['full_minus_vision'][mode] == old_g4[r['id']]['predictions']['full_minus_vision'][mode]

    comparison = variant_metrics(rows, component_sets, configs=True)
    intercept = {v: comparison[v] for v in ('full_4571', 'full_trace_intercept', 'p1', 'p1_trace_intercept')}
    origin = {
        'preregistration_g4_endpoint': protocol['endpoints']['g4'] if 'endpoints' in protocol else protocol.get('analysis', {}).get('g4'),
        'frozen_source_sha256': protocol['scripts']['part3_g4_modern_prospective.py'],
        'frozen_intercept_mib': 18.90,
        'frozen_intercept_integer_bytes': round(18.90*mib),
        'trace_intercept_mib': 9.125,
        'trace_intercept_integer_bytes': int(9.125*mib),
        'difference_mib': (round(18.90*mib)-int(9.125*mib))/mib,
        'provenance': '18.90 MiB appears as the a priori vision hypothesis in the frozen Part 3 protocol and predictor (Commit 18); an empirical derivation of this literal is not recorded in the locked materials. The 9.125 MiB value comes directly from the 12 archived Clip-453 G4 development traces, independently of the five earlier Clip-453 offset-calibration anchors. Neither source nor frozen scored predictions are modified.',
        'returned_hidden_states': 'All-arm returned hidden states are absent. Allocator peak still contains five a-sized blocks, two 4a-sized blocks, and 1 + 8.125 MiB scratch while residual/FFN temporaries coexist inside the block. Return-value retention is distinct from transient live memory; sizes identify candidate block roles, not traced tensor names.',
        'development_trace_inventory': dev,
    }
    vision_identity = {}
    for mode in ('raw', 'cal'):
        legacy = comparison['legacy_445'][mode]
        vision = comparison['vision_only'][mode]
        stages_changed = [r['id'] for r in rows if r['predictions']['legacy_445'][mode]['stages'] != r['predictions']['vision_only'][mode]['stages']]
        peak_changes = [r['id'] for r in rows if r['predictions']['legacy_445'][mode]['peak'] != r['predictions']['vision_only'][mode]['peak']]
        stage_changes = [r['id'] for r in rows if r['predictions']['legacy_445'][mode]['winner'] != r['predictions']['vision_only'][mode]['winner']]
        iv = [r for r in rows if r['family'] == 'InternVL3']
        legacy_med = metrics(iv, 'legacy_445', mode)['medae_mib']
        vision_med = metrics(iv, 'vision_only', mode)['medae_mib']
        vision_identity[mode] = {'legacy': legacy, 'vision_only': vision,
                                 'legacy_iv3_medae': legacy_med, 'vision_only_iv3_medae': vision_med,
                                 'stage_vector_changed_cells': stages_changed, 'peak_changed_cells': peak_changes,
                                 'winner_changed_cells': stage_changes,
                                 'peak_change_details': [{'id': r['id'], 'legacy_winner': r['predictions']['legacy_445'][mode]['winner'], 'legacy_peak_mib': r['predictions']['legacy_445'][mode]['peak'], 'vision_peak_mib': r['predictions']['vision_only'][mode]['peak'], 'meas_peak_mib': r['meas_peak_mib']} for r in rows if r['id'] in peak_changes],
                                 'interpretation': 'The component changes only the InternVL3 vision-tower estimate. It changes 64 stage vectors, only eight maxima, and zero winning stages. The changed maxima do not move the central or extreme absolute-error order statistics of the pooled sample.'}
        assert legacy['hits'] == vision['hits'] and legacy['medae_mib'] == vision['medae_mib'] and legacy['maxae_mib'] == vision['maxae_mib']
    def median_detail(group):
        ordered = sorted((abs(r['predictions']['full_4571']['cal']['peak']-r['meas_peak_mib']), r['id'], r['family']) for r in group)
        return {'n': len(ordered), 'medae_mib': stats.median(e[0] for e in ordered),
                'central_order_statistics': [{'absolute_error_mib': e, 'id': i, 'family': f} for e,i,f in ordered[len(ordered)//2-1:len(ordered)//2+1]],
                'ordered_error_count_by_family': dict(Counter(f for _,_,f in ordered))}
    median_identity = {'all': median_detail(rows), 'InternVL3': median_detail([r for r in rows if r['family'] == 'InternVL3']),
                       'OneVision': median_detail([r for r in rows if r['family'] == 'OneVision'])}
    assert round(median_identity['all']['medae_mib'], 2) == round(median_identity['InternVL3']['medae_mib'], 2) == 84.79

    def residual_analysis(items):
        """Independent top-two gap and signed predicted gap in the measured top-two ordering."""
        stage_errors = {stage: [] for stage in sm.STAGES}
        independent, same_pair = [], []
        individual = []
        for ident, pred, meas in items:
            for st in sm.STAGES:
                stage_errors[st].append(pred[st]-meas[st])
            pw, ps = sorted(sm.STAGES, key=pred.get, reverse=True)[:2]
            mw, ms = sorted(sm.STAGES, key=meas.get, reverse=True)[:2]
            pred_gap, meas_gap = pred[pw]-pred[ps], meas[mw]-meas[ms]
            paired = pred[mw]-pred[ms]
            independent.append(pred_gap-meas_gap)
            same_pair.append(paired-meas_gap)
            individual.append({'id': ident, 'pred_top_pair': [pw, ps], 'meas_top_pair': [mw, ms],
                               'pred_gap_mib': pred_gap, 'meas_gap_mib': meas_gap,
                               'pred_gap_on_meas_pair_mib': paired,
                               'independent_gap_error_mib': independent[-1],
                               'meas_pair_gap_error_mib': same_pair[-1]})
        def corr(a, b):
            try:
                return stats.correlation(a,b)
            except stats.StatisticsError:
                return None
        return {'n': len(items), 'stage_order': list(sm.STAGES),
                'stage_residual_means_mib': {st: stats.mean(e) for st, e in stage_errors.items()},
                'stage_residual_covariance_mib2': {s: {t: stats.covariance(stage_errors[s], stage_errors[t]) for t in sm.STAGES} for s in sm.STAGES},
                'stage_residual_correlation': {s: {t: corr(stage_errors[s], stage_errors[t]) for t in sm.STAGES} for s in sm.STAGES},
                'vt_cp_residual_pearson': corr(stage_errors['vision_tower'], stage_errors['chunk_prefill']),
                'top_two_gap_bias_mib': stats.mean(independent), 'top_two_gap_mae_mib': stats.mean(map(abs, independent)),
                'matched_measured_pair_gap_bias_mib': stats.mean(same_pair), 'matched_measured_pair_gap_mae_mib': stats.mean(map(abs, same_pair)),
                'gap_rows': individual}
    gap_g4 = {v: {mode: residual_analysis([(r['id'], r['predictions'][v][mode]['stages'], r['meas_stages_mib']) for r in rows]) for mode in ('raw', 'cal')} for v in ('full_4571', 'cache_only', 'full_minus_vision', 'p1')}

    path_c = g5.ARCHIVES / 'path-c-v3-2026-12-18'
    path_c_hashes = {name: digest for digest, name in (line.split() for line in (path_c/'ARCHIVE_SHA256SUMS.txt').read_text().splitlines())}
    c2path = path_c/'path_c2_untargeted.zip'
    assert g5.sha(c2path.read_bytes()) == path_c_hashes[c2path.name]
    c2_ledger = {s: {m: [] for m in ('raw','cal')} for s in ('gamma_enabled','gamma_suppressed_j1')}
    c2_offsets = g5.read(g5.PAPER/'path_c_numbers_lock.json')['baseline_32g']['merged']['calibration_offsets_mib']
    with ZipFile(c2path) as z:
        assert z.testzip() is None
        for x in g5.member(z,'c2/summary.json')['rows']:
            if x['cell'].startswith('ctrl'):
                continue
            d = 'c2/c2-' + x['cell'] + '-attribution'
            j = g5.member(z,d+'/job.json')
            a = audit.closure_attempt(z,d)
            assert a['status'] == 'ok'
            observed = {st: a['stages'][st]['peak_allocated_MiB'] for st in sm.STAGES}
            for name, suppress in (('gamma_enabled',False),('gamma_suppressed_j1',True)):
                for mode, delta in (('raw',sm.ZERO),('cal',c2_offsets)):
                    pred, _, _ = audit.c2_replay(sm,j,j['schedule'],delta,suppress)
                    c2_ledger[name][mode].append((x['cell'], pred, observed))
    assert all(len(v) == 72 for m in c2_ledger.values() for v in m.values())
    gap_c2 = {name: {mode: residual_analysis(items) for mode,items in m.items()} for name,m in c2_ledger.items()}

    retro, table_xiv = [], []
    old_path_c = g5.read(g5.PAPER/'path_c_numbers_lock.json')
    designated = {(r['group'],r['cell']):r['author_designated_stage'] for r in old_audit['ledgers']['c1_c4_author_designated_stage']}
    for group, name, key, specs in (('c1','path_c1_modern_rope.zip','c1_modern_runtime',sm.MODELS),('c4','path_c4_internvl.zip','c4_internvl',pm.INTERNVL_MODELS)):
        path = path_c/name
        assert g5.sha(path.read_bytes()) == path_c_hashes[name]
        original = tc.compute_post_hoc_457(tc.read_zip_json(path, group+'/summary.json')['rows'], root/'scripts'/('path_'+group+'_matrix.json'), path, specs, is_c1=group=='c1')
        assert original == old_path_c[key]['post_hoc_457_lifecycle_diff']
        original_rows = {r['cell']: r for r in original['rows']}
        with ZipFile(path) as z:
            assert z.testzip() is None
            for n in sorted(z.namelist()):
                if not n.endswith('-attribution/job.json'):
                    continue
                j = g5.member(z,n)
                directory = n.removesuffix('/job.json')
                a = audit.closure_attempt(z,directory)
                lean = audit.closure_attempt(z,directory.removesuffix('-attribution')+'-lean')
                assert a['status'] == lean['status'] == 'ok'
                observed = {st: p['peak_allocated_MiB'] for st,p in a['stages'].items()}
                r = record(j,a,lean['peak_allocated_MiB'],observed,predict(j,offsets))
                r['group'] = group
                retro.append(r)
                old = original_rows[r['cell']]
                model = specs[j['model']]
                tpf = 196 if group == 'c1' else 256
                chunks = a['chunks']
                prev = max(ch[3][0]-(ch[2]-ch[1])*tpf for ch in chunks)
                max_ret = max(ch[4][0] for ch in chunks)
                max_pre = max(ch[3][0] for ch in chunks)
                qa = chunks[-1][4][0]
                # Recompute the original lifecycle correction, using unrounded raw stage
                # equations and receipt attribution peaks as a precision sensitivity.
                st_bytes = (pm.stage_bytes_dynamic if group == 'c1' else pm.internvl_stage_bytes)(sm.Cell(*(j[k] for k in ('sample','model','frames','budget','arm'))),j['schedule'],j['prefix'])
                adjusted = {st: value/mib for st,value in st_bytes.items()}
                adjusted['chunk_prefill'] -= (model.kv*prev + (4*model.vocab*j['frames']*tpf if j['arm']=='native' else 0))/mib
                adjusted['compression'] -= (model.kv*max_ret if max_pre > max_ret else 0)/mib
                adjusted['qa_prefill'] -= model.kv*qa/mib
                adjusted['qa_decode'] -= 2*model.kv*qa/mib
                exact_residual = {s: adjusted[s]-observed[s] for s in sm.STAGES}
                display_residual = {s: -v for s,v in old['remaining_stage_residuals_meas_minus_adj_mib'].items()}
                table_xiv.append({'group': group, 'cell': r['cell'], 'meas_peak_mib': r['meas_peak_mib'],
                                  'meas_stage': r['meas_stage'], 'author_designated_peak_display_mib': old['naive_raw_pred_mib'],
                                  'author_designated_stage': designated[group,r['cell']], 'meas_peak_display_mib': old['measured_peak_mib'],
                                  'retrospective_peak_display_mib': old['adj_pred_mib'], 'retrospective_stage_display': old['adj_pred_stage'],
                                  'historical_table_pred_minus_meas_display_mib': display_residual,
                                  'full_precision_residual_pred_minus_attr_mib': exact_residual,
                                  'historical_adjusted_stages_display_mib': old['stages_adj_mib'], 'full_precision_adjusted_stages_mib': adjusted,
                                  'measured_attribution_stages_mib': observed})
    assert len(retro) == len(table_xiv) == 26
    old_retro = {(r['group'],r['cell']):r for r in old_lock['p1']['rescore']['retrospective']['rows']}
    for r in retro:
        for mode in ('raw','cal'):
            assert r['predictions']['p1'][mode]['stages'] == old_retro[r['group'],r['cell']]['scores']['p1'][mode]['stages_mib']
    sensitivity_labels = ('p1','p1_mask_k','p1_iv3_10qd','p1_mask_k_iv3_10qd')
    def sensitivity(group, configs=False):
        summary = variant_metrics(group,sensitivity_labels,configs=configs)
        deltas = {}
        for v in sensitivity_labels[1:]:
            deltas[v] = {}
            for mode in ('raw','cal'):
                peak_delta = [r['predictions'][v][mode]['peak']-r['predictions']['p1'][mode]['peak'] for r in group]
                cp_delta = [r['predictions'][v][mode]['stages']['chunk_prefill']-r['predictions']['p1'][mode]['stages']['chunk_prefill'] for r in group]
                deltas[v][mode] = {'peak_delta_mib_min': min(peak_delta), 'peak_delta_mib_max': max(peak_delta),
                                  'peak_delta_mib_max_abs': max(map(abs,peak_delta)),
                                  'cp_delta_mib_min': min(cp_delta), 'cp_delta_mib_max': max(cp_delta),
                                  'winner_changed_cells': [r['id'] for r in group if r['predictions'][v][mode]['winner'] != r['predictions']['p1'][mode]['winner']]}
        return {'metrics': summary, 'deltas_vs_frozen_p1': deltas}
    mask16 = {}
    for model in ('0.5b','1b','7b','8b'):
        group = [r for r in rows if r['model']==model and r['arm']=='all' and r['budget']==16000]
        assert len(group) == 8
        mask_rows = []
        for r in group:
            q,k,d = r['prefill_q'],r['prefill_k'],r['hidden']
            measured = r['meas_stages_mib']['chunk_prefill']
            full_cp = r['predictions']['full_4571']['cal']['stages']['chunk_prefill']
            m1 = 16*q*math.ceil((k+1)/8)/mib
            mask_rows.append({'id':r['id'], 'q':q,'k':k,'d':d,'measured_cp_mib':measured,
                              'full_cp_residual_mib':full_cp-measured,'single_mask_residual_mib':full_cp-measured+m1,
                              'mu0_kplus1_mib':2*q*(k+1)/mib,'mu0_k_mib':2*q*k/mib,
                              'mu0_difference_mib':2*q/mib,'mu1_mib':m1,
                              'mu_bool_mib':m1/2,'four_hidden_blocks_mib':8*q*d/mib,'five_hidden_blocks_mib':10*q*d/mib,
                              **{label+'_cp_residual_mib':r['predictions'][label]['cal']['stages']['chunk_prefill']-measured for label in sensitivity_labels}})
        mask16[model] = {'n':len(group),'rows':mask_rows,
                         'medians': {k:stats.median(r[k] for r in mask_rows) for k in mask_rows[0] if k != 'id'}}
    # G5 P1 snapshot reference: use actual lean and traced archive receipts.
    _, g5jobs, g5records = g5.verified_g5()
    snapshots = g5.matched_p1(g5jobs, g5records, sm, pm)
    probe = next(r for r in snapshots if r['cell']=='349-1b-f16-kv16000-all')
    target = next(r for r in rows if r['id']=='test-349-1b-16000-all')
    reference_check = {'g4_id':target['id'],'g4_measured_mib':target['meas_peak_mib'],
                       'g5_lean_mib':probe['lean_mib'],'g5_traced_mib':probe['traced_mib'],
                       'matches_lean_exactly':target['meas_peak_mib']==probe['lean_mib'],
                       'matches_traced_exactly':target['meas_peak_mib']==probe['traced_mib'],
                       'p1_cal_prediction_mib':target['predictions']['p1']['cal']['peak'],
                       'p1_cal_error_versus_g4_mib':target['predictions']['p1']['cal']['peak']-target['meas_peak_mib']}
    assert reference_check['matches_traced_exactly'] and not reference_check['matches_lean_exactly']

    baseline_predictions = {}
    for r in rows:
        vis = 2*r['vocab']*(r['frames']*(256 if r['family']=='InternVL3' else 196) if r['arm']=='native' else 1)
        scalar = (r['weights_bytes']+r['kappa_bytes']*r['budget'])/mib
        baseline_predictions[r['id']] = {'W+kB':scalar,'W+kB+vis':scalar+vis/mib}
    def baseline_metrics(ledger):
        errors = [r['prediction_mib']-r['meas_peak_mib'] for r in ledger]
        return {'n':len(errors),'medae_mib':stats.median(map(abs,errors)), 'maxae_mib':max(map(abs,errors)),
                'meanae_mib':stats.mean(map(abs,errors)), 'signed_mean_mib':stats.mean(errors)}
    baseline = {}
    for name in ('W+kB','W+kB+vis'):
        clip_offsets = {str(clip): stats.median(r['meas_peak_mib']-baseline_predictions[r['id']][name] for r in rows if r['clip']!=clip) for clip in sorted({r['clip'] for r in rows})}
        raw_ledger, loco_ledger = [], []
        for r in rows:
            p = baseline_predictions[r['id']][name]
            raw_ledger.append({'id':r['id'],'clip':r['clip'],'meas_peak_mib':r['meas_peak_mib'],'prediction_mib':p})
            off = clip_offsets[str(r['clip'])]
            loco_ledger.append(dict(raw_ledger[-1], prediction_mib=p+off, offset_mib=off,
                                    n_train=sum(x['clip'] != r['clip'] for x in rows)))
        baseline[name] = {'raw':baseline_metrics(raw_ledger),'loco_global_offset':baseline_metrics(loco_ledger),
                          'offset_by_held_out_clip_mib':clip_offsets,'rows':loco_ledger,
                          'definition':'One pooled scalar median(measured peak - raw scalar) offset fit on every other clip; peak-only stage N/A. All configurations of the held-out clip excluded.'}
    assert round(baseline['W+kB']['raw']['medae_mib'],2)==985.74 and round(baseline['W+kB+vis']['raw']['medae_mib'],2)==567.19
    full_ledger = []
    for r in rows:
        full_ledger.append({k:r[k] for k in ('id','cell','clip','family','model','arm','budget','frames','meas_peak_mib','meas_stage','meas_stages_mib')})
        full_ledger[-1]['calibrated_predictions'] = {v: {'peak_mib':r['predictions'][v]['cal']['peak'], 'stage':r['predictions'][v]['cal']['winner'],
                                                       'stages_mib':r['predictions'][v]['cal']['stages'],
                                                       'signed_error_mib':r['predictions'][v]['cal']['peak']-r['meas_peak_mib']} for v in ('full_4571','cache_only','full_minus_vision','p1')}
    assert len(full_ledger)==128 and len({r['id'] for r in full_ledger})==128
    return {'g4_n':128,'c1_c4_n':26,'trace_intercept_sensitivity':intercept,'intercept_origin':origin,
            'vision_only_vs_legacy_identity':vision_identity,'full_median_identity':median_identity,
            'residual_covariance_and_gap':{'definition':'Prediction minus observed. Independent top-two gap compares sorted maxima; measured-pair gap preserves measured winner/runner-up ordering and detects reversed stages. Covariance is sample covariance (n-1).','g4':gap_g4,'c2':gap_c2},
            'p1_sensitivity':{'definition':'Only mu0 and/or the InternVL3 attention hidden-block coefficient are altered, keeping mu1=16q ceil((k+1)/8), mu_bool=mu1/2 and frozen offsets/intercept. All forward events replayed before maximizing.',
                              'g4':sensitivity(rows,configs=True),'c1_c4':sensitivity(retro),'16k_median_configurations':mask16,'reference_349_1b_16k':reference_check},
            'scalar_baselines':baseline,'g4_per_cell_ledger':full_ledger,
            'table_xiv_predicted_minus_measured':{'definition':'Historical Table XIV lifecycle-diff values recomputed via original generator and sign inverted, with separate exact recomputation from frozen byte model and full-precision attribution receipts. Peak reference is lean and stage residual reference attribution.','rows':table_xiv}}


def round2_c3_timing(root=None):
    """Round-2 C3 screening, byte identities and paired timing from frozen inputs."""
    import hashlib
    import json
    import math
    import random
    import statistics as stats
    import sys
    from collections import Counter
    from pathlib import Path
    from zipfile import ZipFile

    root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
    paper = root / 'paper/paper_tcsvt'
    archives = root / 'evidence/archives'
    sys.path.insert(0, str(root / 'scripts'))
    sys.path.insert(0, str(paper / 'scripts'))
    import build_audit_closure as earlier
    import build_gpu_closure_lock as gpu
    import path_c_memory_models as pm

    def read(path):
        return json.loads(path.read_bytes())

    def member(z, name):
        return json.loads(z.read(name))

    def verified_zip(path, digest):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
        z = ZipFile(path)
        assert z.testzip() is None, path
        return z

    def ratios(table):
        tp = table['EXCEEDS']['OOM']
        fp = table['EXCEEDS']['OK']
        fn = table['BOUNDARY_ABSTAIN']['OOM']
        tn = table['BOUNDARY_ABSTAIN']['OK']
        n = tp + fp + fn + tn
        return {'n': n, 'table': table,
                'precision': tp / (tp + fp) if tp + fp else None,
                'recall': tp / (tp + fn) if tp + fn else None,
                'abstain_rate': (fn + tn) / n if n else None}

    path_c = read(paper / 'path_c_numbers_lock.json')
    base = read(root / 'paper/numbers_lock.json')
    old_c3 = read(paper / 'audit_closure_lock.json')['c3']['c3_confusion']
    old_rows = old_c3['rows']
    c3_path = archives / 'path-c-v3-2026-12-18/path_c3_oom.zip'
    with verified_zip(c3_path, path_c['provenance']['archive_sha256']['c3']) as z:
        c3_rows = member(z, 'c3/summary.json')['rows']
        assert len(c3_rows) == len(old_rows) == 34
        old_by_id = {r['run_id']: r for r in old_rows}
        assert len(old_by_id) == 34
        passing = []
        contexts = []
        for r in c3_rows:
            row = old_by_id[r['run_id']]
            assert all(row[k] == v for k,v in r.items()), r['run_id']
            name = f"c3/{r['run_id']}/attempt1.json"
            worker = member(z, name)
            assert worker['status'] == r['status']
            if r['status'] == 'ok' and r['allocator_conf'] == 'expandable_segments:True':
                alloc = worker['peak_allocated_MiB']
                reserved = worker['peak_reserved_MiB']
                ratio = reserved / alloc
                assert round(ratio, 3) == r['reserved_to_alloc']
                passing.append({'cell': r['cell'], 'run_id': r['run_id'], 'budget': r['budget'],
                                'target_capacity_gib': r['target_capacity_gib'], 'peak_allocated_mib': alloc,
                                'peak_reserved_mib': reserved, 'reserved_to_alloc_exact': ratio,
                                'reserved_to_alloc_3dp': round(ratio, 3), 'member': name})
            if worker.get('init_free_mib') is not None:
                observed = worker['total_device_mib'] - worker['init_free_mib']
                assert round(observed, 2) == worker['init_context_overhead_mib'] == 257.12
                contexts.append((observed, worker['gpu_provenance']['driver_version'], worker['gpu_provenance']['fb_memory_total'], worker['total_device_mib']))
        assert len(passing) == 9 and len({r['cell'] for r in passing}) == 6
        assert Counter(r['budget'] for r in passing) == {784:2,2000:2,32000:1,45000:1,48000:1,50000:2}
        exact_range = [min(r['reserved_to_alloc_exact'] for r in passing), max(r['reserved_to_alloc_exact'] for r in passing)]
        assert [round(v,3) for v in exact_range] == [1.006,1.011]
        assert contexts and len(set(contexts)) == 1
        context, driver, fb_text, total = contexts[0]
        assert driver == '595.71.05' and fb_text == '32760 MiB' and total == 32230.8125
        framebuffer = int(fb_text.split()[0])

    # Recompute the full contingency lock, including all 32 printed Table XIX rows
    # (4 predictors x 2 capacities x 2 allocators x 2 units), and the two extra variants.
    screening = earlier.c3_confusion_sets(old_rows, list(old_c3['cohorts']))
    assert screening == old_c3['cohorts']
    row_count = 0
    for cap_group in screening.values():
        for allocator_group in cap_group.values():
            for unit_group in allocator_group.values():
                for table in unit_group.values():
                    assert ratios(table['table']) == table
                    row_count += 1
    # The four original Table XIX predictors have 32 cap/allocator/unit rows.
    # Retain exact ratios to remain independent of later TeX layout changes.
    printed_predictors = ('full_analytical_cal_mib','scalar_cal_mib','g3_probe_mib','upper_cal_mib')
    printed_rows = []
    for predictor in printed_predictors:
        for capacity,allocators in screening[predictor].items():
            for allocator,units in allocators.items():
                for grouping,outcome in units.items():
                    assert ratios(outcome['table'])==outcome
                    printed_rows.append({'predictor':predictor,'capacity':capacity,'allocator':allocator,
                                         'unit':grouping,**outcome})
    assert len(printed_rows)==32
    always_rows = [{**r,'always_flag':1.0,'zero_cap':0.0} for r in old_rows]
    always = {}
    for cap in ('target_pool_cap_mib','effective_usable_cap_mib'):
        always[cap] = {}
        for alloc in ('default','expandable_segments:True'):
            subset = [r for r in always_rows if r['allocator_conf']==alloc]
            units = {'pairs':earlier.c3_confusion(subset,'always_flag','zero_cap'),
                     'distinct_configs':earlier.c3_confusion(subset,'always_flag','zero_cap',True)}
            assert all(ratios(x['table']) == x and x['recall'] == 1 and x['abstain_rate'] == 0 for x in units.values())
            always[cap][alloc] = units
    default = always['target_pool_cap_mib']['default']
    assert default['pairs']['precision'] == 16/17 and default['distinct_configs']['precision'] == 10/11

    path_b = archives / 'path-b-32g-2026-12-13/path_b_32g_run.zip'
    path_b_meta = read(path_b.with_suffix('.json'))
    assert path_b_meta['sha256'] == base['sources']['session_a']['sha256']
    with verified_zip(path_b, path_b_meta['sha256']) as z:
        manifest = member(z,'manifest.json')
        hw = manifest['hardware']
        assert hw['driver'] == ['620.73.04'] and hw['total_MiB'] == 32280.3125
        plan = manifest['plan']['B2a']
        assert plan['pairs'] == 12 and plan['sample'] == 453
        assert plan['models'] == ['0.5b','7b'] and plan['frames'] == 16 and plan['budget'] == 4000
        clip453 = []
        for model in plan['models']:
            for idx,order in enumerate(plan['orders'],start=1):
                ids = {arm:f'453-{model}-pair{idx:02d}-{arm}' for arm in ('native','all')}
                receivers = {arm:member(z,ident+'/attempt1.json') for arm,ident in ids.items()}
                jobs = {arm:member(z,ident+'/job.json') for arm,ident in ids.items()}
                assert all(j['model']==model and j['pair']==idx and j['order']==order[0] for j in jobs.values())
                assert all(r['status']=='ok' for r in receivers.values())
                native, stack = receivers['native'], receivers['all']
                paired = list(zip(native['answers'],stack['answers'],strict=True))
                assert all(n['question']==a['question'] and n['tokens']==a['tokens'] and n['choice']==a['choice'] for n,a in paired)
                row = {'clip':453,'model':model,'order':'native_first' if order[0]=='native' else 'stack_first',
                       'pair_idx':idx,'parity':True,'questions':len(paired),'members':{a:i+'/attempt1.json' for a,i in ids.items()}}
                question_metrics = ('stream_ttft_ms','qa_ttft_ms','answer_ms','decode_tps')
                paired_delta = {k:stats.median(a[k]-n[k] for n,a in paired) for k in question_metrics}
                arm_delta = {k:stats.median(a[k] for _,a in paired)-stats.median(n[k] for n,_ in paired) for k in question_metrics}
                for key in ('frames_s','answers_s'):
                    paired_delta[key] = arm_delta[key] = stack[key]-native[key]
                row.update(stream_ttft_arm_med_delta=arm_delta['stream_ttft_ms'],stream_ttft_qpaired_delta=paired_delta['stream_ttft_ms'],
                           qa_ttft_delta=paired_delta['qa_ttft_ms'],answer_ms_delta=paired_delta['answer_ms'],fps_delta=paired_delta['frames_s'],
                           decode_tps_delta=paired_delta['decode_tps'],answers_s_delta=paired_delta['answers_s'],
                           arm_median_deltas=arm_delta,paired_question_deltas=paired_delta)
                clip453.append(row)
    drivers = {driver:{'framebuffer_mib':framebuffer,'torch_visible_mib':total,'gap_mib':framebuffer-total,
                       'framebuffer_source':'C3 worker nvidia-smi -q','visible_source':'C3 worker hardware'},
               '620.73.04':{'framebuffer_mib':framebuffer,'torch_visible_mib':hw['total_MiB'],'gap_mib':framebuffer-hw['total_MiB'],
                           'framebuffer_source':'Reference framebuffer from recorded 32 GiB cloud SKU (C3); Path B does not archive its own nvidia-smi -q framebuffer field.',
                           'visible_source':'Path B manifest hardware'}}
    assert [round(drivers[k]['gap_mib'],2) for k in ('595.71.05','620.73.04')] == [529.19,479.69]

    c4_path = archives / 'path-c-v3-2026-12-18/path_c4_internvl.zip'
    byte_proofs = {}
    with verified_zip(c4_path,path_c['provenance']['archive_sha256']['c4']) as z:
        for model,m in pm.INTERNVL_MODELS.items():
            names = [n for n in z.namelist() if f'-{model}-' in n and n.endswith('/attempt1.json')]
            weights = {member(z,n)['deduped_param_bytes'] for n in names}
            assert len(weights)==1 and names
            measured = weights.pop()
            assert measured - m.weights == 2*m.dim
            byte_proofs[model] = {'c4_reported_resident_bytes':measured,'analytical_weight_bytes':m.weights,'head_dim':m.dim,
                                  'difference_bytes':measured-m.weights,'rotary_inv_freq_bytes':2*m.dim,
                                  'receipts':len(names),'identity':'reported bytes = weights + 2*d_h; inverse frequency buffer is d_h/2 FP32 entries'}
    assert sorted(r['difference_bytes'] for r in byte_proofs.values()) == [128,256]

    provenance,jobs,records = gpu.verified_g5()
    p2 = gpu.p2_summary(jobs,records)
    events = [e for r in p2['rows'] if r['copies']==24 for e in r['growth_events']]
    growth = 33137-32768
    per_unaligned = growth*64*2
    per_aligned = math.ceil(per_unaligned/512)*512
    event_bytes = 2*per_aligned
    assert event_bytes==95232 and events and all(e['delta_after_bytes']==event_bytes for e in events)
    p2_proof = {'growth_rows':growth,'head_dim':64,'dtype_bytes':2,'alignment_bytes':512,'buffers':2,
                'per_buffer_unaligned_bytes':per_unaligned,'per_buffer_aligned_bytes':per_aligned,
                'per_event_alloc_delta_bytes':event_bytes,'native_events_verified':len(events),
                'native_24_layer_sum_bytes':24*event_bytes,
                'identity':'2*ceil(369*64*2/512)*512; independently matches each J=24 growth event'}

    # P4 helper independently verifies job/arm position and matched greedy parity.
    p4 = gpu.p4_summary(jobs,records)
    p4_rows = []
    for original in p4['rows']:
        arm, paired = original['delta'], original['paired_question_delta']
        p4_rows.append({'clip':original['clip'],'order':original['order'],'pair_idx':original['pair'],
                        'questions':original['questions'],'native_receipt':original['native'],'all_receipt':original['all'],
                        'parity':original['parity'],'stream_ttft_arm_med_delta':arm['stream_ttft_ms'],
                        'stream_ttft_qpaired_delta':paired['stream_ttft_ms'],'qa_ttft_delta':arm['qa_ttft_ms'],
                        'answer_ms_delta':arm['answer_ms'],'fps_delta':arm['frames_s'],
                        'arm_median_deltas':arm,'paired_question_deltas':paired})
    assert len(p4_rows)==18 and all(r['parity'] for r in p4_rows)

    def cluster_metric(rows,key):
        clips=sorted({r['clip'] for r in rows})
        grouped=[[r[key] for r in rows if r['clip']==clip] for clip in clips]
        medians={str(c):stats.median(g) for c,g in zip(clips,grouped,strict=True)}
        rng=random.Random(20261223)
        boot=[]
        for _ in range(10000):
            sampled=rng.choices(grouped,k=len(grouped))
            boot.append(stats.median(v for group in sampled for v in group))
        boot.sort()
        values=[r[key] for r in rows]
        negative=sum(v<0 for v in medians.values())
        positive=sum(v>0 for v in medians.values())
        count=negative+positive
        minority=min(negative,positive)
        sign_p=min(1.0,2*sum(math.comb(count,k) for k in range(minority+1))/2**count)
        return {'n_pairs':len(values),'n_clips':len(clips),'pair_median':stats.median(values),
                'pair_wilcoxon_p':gpu.wilcoxon_exact(values),'clip_medians':medians,
                'negative_clip_medians':negative,'positive_clip_medians':positive,'clip_sign_p':sign_p,
                'clip_equal_median':stats.median(medians.values()),'clip_clustered_ci95':[boot[250],boot[9749]]}

    p4_stats = {key:cluster_metric(p4_rows,key) for key in ('stream_ttft_arm_med_delta','stream_ttft_qpaired_delta','qa_ttft_delta','answer_ms_delta','fps_delta')}
    arm = p4_stats['stream_ttft_arm_med_delta']; paired = p4_stats['stream_ttft_qpaired_delta']
    assert round(arm['pair_median'],2)==-167.11 and round(arm['pair_wilcoxon_p'],4)==0.0120
    assert round(paired['pair_median'],2)==-169.99 and round(paired['pair_wilcoxon_p'],5)==0.00019
    for metric in (arm,paired):
        assert metric['n_clips']==3 and metric['negative_clip_medians']==3 and metric['clip_sign_p']==0.25
        assert metric['n_pairs']==18

    clip_stats = {}
    for model in ('0.5b','7b'):
        subset=[r for r in clip453 if r['model']==model]
        assert len(subset)==12 and all(r['parity'] for r in subset)
        clip_stats[model]={}
        for key in subset[0]['paired_question_deltas']:
            values=[r['paired_question_deltas'][key] for r in subset]
            summary=gpu.timing_metric(values,key in ('frames_s','answers_s','decode_tps'))
            frozen=base['session_a']['latency']['pooled'][model][key]
            assert summary['n']==frozen['n'] and summary['median']==frozen['median'] and summary['wilcoxon_p']==frozen['wilcoxon_p']
            clip_stats[model][key]=summary
        assert len([r for r in subset if r['order']=='native_first'])==6
    assert round(clip_stats['7b']['stream_ttft_ms']['wilcoxon_p'],4)==0.0010

    c3_output = {'screening':screening,'always_flag':always,'screening_rows_checked':row_count,
                 'table_xix_rows_checked':len(printed_rows),'table_xix_rows':printed_rows,
                 'expandable_success':{'n':len(passing),'distinct_configs':6,'budget_counts':dict(sorted(Counter(r['budget'] for r in passing).items())),
                                       'reserved_to_alloc_exact_range':exact_range,'reserved_to_alloc_3dp_range':[round(x,3) for x in exact_range],'rows':passing},
                 'driver_framebuffer_gaps':drivers,'cuda_context_init_mib_exact':context,'cuda_context_init_mib_2dp':round(context,2),
                 'driver_note':'The framebuffer-to-visible gap and CUDA process-init allocation are separate overheads. Path B gap uses the common recorded SKU framebuffer reference.',
                 'byte_proofs':{'internvl':byte_proofs,'p2':p2_proof}}
    timing_output = {'p4':{'rows':p4_rows,'metrics':p4_stats,'by_clip_order':p4['by_clip_order'],
                           'definition':'All minus native; arm-med = difference of per-arm question medians; q-paired = median of matched question differences. FPS is replay rate difference.',
                           'bootstrap':{'draws':10000,'seed':20261223,'unit':'clip','statistic':'pooled pair median retaining all pairs per resampled clip'},
                           'clip_level_note':'Only three clips; exact two-sided sign test across clip medians; repeated pairs do not increase independent clip n.'},
                     'clip453':{'rows':clip453,'pooled':clip_stats,'pair_bootstrap_unit':'pair within the single Clip-453 timing pilot; no between-clip population interval.',
                                'definition':'All minus native; latency and decode statistics use median of paired question differences; throughput is difference of replay arm rates.'},
                     'bonferroni':{'alpha':0.05,'12_tests':0.05/12,'3_tests':0.05/3},
                     'provenance':{'p4_archive_sha256':provenance['sha256'],'clip453_archive_sha256':path_b_meta['sha256']}}
    return {'c3':c3_output,'timing':timing_output}


def r2_inputs():
    names = [
        "paper/numbers_lock.json", "paper/paper_tcsvt/path_c_numbers_lock.json",
        "paper/paper_tcsvt/part3_numbers_lock.json", "paper/paper_tcsvt/audit_closure_lock.json",
        "paper/paper_tcsvt/gpu_closure_lock.json", "docs/part3_preregistration.json",
        "docs/part3_preregistration.sha256", "results/faketensor_schedule_aware.json",
        "data/streamingbench/streamingbench_realtime.json",
        "scripts/streaming_memory_model.py", "scripts/part3_30_faketensor_445.py",
        "scripts/part3_g4_modern_prospective.py", "scripts/path_c_memory_models.py",
        "scripts/part3_g5_gpu_closure.py", "scripts/validate_path_c_evidence.py",
        "scripts/path_c1_matrix.json", "scripts/path_c4_matrix.json",
        "paper/paper_tcsvt/scripts/build_audit_closure.py", "paper/paper_tcsvt/scripts/build_gpu_closure_lock.py",
        "paper/paper_tcsvt/scripts/build_part3_lock.py", "paper/paper_tcsvt/scripts/build_tcsvt_lock.py",
        "paper/paper_tcsvt/scripts/run_part2a_analyses.py"]
    for folder in ("streaming-memory-32g-2026-12-11","streaming-memory-completion-32g-2026-12-11",
                   "path-b-32g-2026-12-13","path-c-v3-2026-12-18","part3_2026_12","part3_gpu_closure_2026_12"):
        for path in sorted((ROOT/"evidence/archives"/folder).iterdir()):
            if path.is_file() and (path.suffix==".zip" or path.name=="sha256.json" or "prepared" in path.name):
                names.append(path.relative_to(ROOT).as_posix())
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}


def r2_table(lines, headers, rows):
    def clean(v):
        if v is None:return "N/A"
        if isinstance(v,float):return format(v,".6g")
        return str(v).replace("|","\\|").replace("\n"," ")
    lines.extend(["", "| "+" | ".join(map(clean,headers))+" |", "| "+" | ".join("---" for _ in headers)+" |"])
    lines.extend("| "+" | ".join(map(clean,row))+" |" for row in rows)
    lines.append("")


def r2_report(d):
    lines=["# Round-2 audit CPU closure — 2026-12-23","",
        "[VERIFIED] Frozen archive receipts and existing locks supply the measurement references. All new fits and sensitivity analyses are retrospective. The full per-cell predictions, exact inputs, statistical definitions, byte ledgers, and source SHA-256s are in [audit_round2_lock.json](../../paper/paper_tcsvt/audit_round2_lock.json).",
        "", "## 1. Empirical stage regression",
        "", d["regression"]["method"], "",d["regression"]["feature_definitions"]]
    r2_table(lines,["Features","Training split","Model","Stage hits","Equal-clip accuracy","Peak MedAE","Peak MaxAE","Direct MedAE","Direct MaxAE"],
             [(group,split,model,f'{v["hits"]}/72',v["equal_clip_accuracy"],v["medae_mib"],v["maxae_mib"],
               v["direct_peak"]["medae_mib"],v["direct_peak"]["maxae_mib"])
              for group,splits in d["regression"]["results"].items() for split,models in splits.items() for model,v in models.items()])
    lines.extend(["Training set A contains 16 Clip-245 cells, B contains 30 cells (including 14 Path B cells) and C holds one C2 clip out at a time. The external test comprises 72 cells and 24 clips. All peak errors below are MiB.",
                  "", "## 2. Analytical and FakeTensor calibration"])
    methods=d["cpu_calibration"]["methods"]
    r2_table(lines,["Method","Mode","Cohort","Hits","MedAE","MaxAE","Hit flips (all102)"],
             [(m,mode,cohort,f'{v["hits"]}/{v["n"]}',v["medae_mib"],v["maxae_mib"],len(modes[mode]["stage_hit_flips"]))
              for m,modes in [(m,v["reference_scores"]) for m,v in methods.items()] for mode in ("raw","cal")
              for cohort,v in [(n,modes[mode][n]) for n in ("all_full_precision","c2_full_precision")]])
    r2_table(lines,["Method","LOCO calibration","Hits","MedAE","MaxAE"],
             [(m,mode,f'{v["hits"]}/{v["n"]}',v["medae_mib"],v["maxae_mib"]) for m,a in methods.items() for mode,v in a["loco"].items()])
    diag=d["cpu_calibration"]["fake_anchor_diagnostic"]
    lines.extend([diag["missing_evidence"]])
    r2_table(lines,["Clip-453 anchor","Stage","Measured MiB","Analytical raw MiB","FakeTensor raw MiB"],
             [(a["cell"],stage,a["measured_stages_mib"][stage],a["analytical_raw_stages_mib"][stage],None)
              for a in diag["anchor_rows"] for stage in a["measured_stages_mib"]])
    lines.extend(["All five measured anchor stage vectors are present in the JSON. The following are the exact anchor median signed residuals and C2 per-stage medians; applying the negative FakeTensor offsets to already negative C2 residuals worsens error."])
    r2_table(lines,["Stage","Anchor median pred−meas","Fitted offset","C2 raw median","C2 calibrated median"],
             [(s,v["anchor_median_raw_signed_residual_mib"],v["anchor_fitted_offset_mib"],v["c2_raw_residual_mib"]["median"],v["c2_shifted_residual_mib"]["median"]) for s,v in diag["stage_comparison"].items()])
    lines.extend(["", "## 3. Uncached CPU timing and exact archived speedups"])
    timing=d["cpu_timing"]
    obs=timing["local_observation"]
    lines.extend(["", f'{obs["cpu_model"]}; Python {obs["python"]}; {obs["logical_cores"]} logical cores. {obs["protocol"]}',
                  "", "Local timing observations and pinned archive ratios are from different CPU hosts."])
    r2_table(lines,["Scope","Calls","Min (s)","Median (s)","P95 (s)","Max (s)","Mean (s)"],
             [(name,v["n"],*[format(v[k],".8g") for k in ("min_s","median_s","p95_s","max_s","mean_s")])
              for name in ("first_clip245","all102_round_robin") for v in [obs[name]["summary"]]])
    r2_table(lines,["Archived time","Analytical (s)","Fake (s)","Ratio"],
             [(k,timing["archived"]["analytical"]["printed_9sig"][k],timing["archived"]["fake"]["printed_9sig"][k],
               f'{v["display_1dp"]:,.1f}×') for k,v in timing["speedup"].items()])
    lines.extend(["", "## 4. C2 primary Gamma-zero sensitivity, magnitude and paired inference","",d["c2"]["gamma_definition"],
                  "", "The full summary includes four cohorts, two scales, four model-specific predicted-margin bins and both raw and calibrated variants. The equal-clip intervals use 10,000 fixed-seed draws of entire clips."])
    c2=d["c2"]
    r2_table(lines,["Gamma mode","Cohort","Mode","Hits","Equal clip","Clip CI","Wilson CI","MedAE","MaxAE"],
             [(m,cohort,score,f'{v["hits"]}/{v["n"]}',v["equal_clip_accuracy"],str(v["equal_clip_ci95"]),str(v["wilson95"]),v["medae_mib"],v["maxae_mib"])
              for m,a in c2["gamma_modes"].items() for cohort,co in a["metrics"].items() for score,sc in co.items() for v in [sc["overall"]]])
    r2_table(lines,["Gamma mode","Prediction","Scale / predicted margin","Hits","MedAE","MaxAE"],
             [(m,mode,sub,f'{v["hits"]}/{v["n"]}',v["medae_mib"],v["maxae_mib"])
              for m,a in c2["gamma_modes"].items() for mode,sc in a["metrics"]["c2"].items() for sub,v in sc.items() if sub!="overall"])
    r2_table(lines,["Gamma mode","Prediction","Scale","N","≤10","≤25","≤50"],
             [(m,score,scale,v["n"],v["10"],v["25"],v["50"]) for m,a in c2["gamma_modes"].items() for score,sc in a["magnitude_qualified"].items() for scale,v in sc.items()])
    r2_table(lines,["Gamma mode","Ablation","Hits","Clip b,c","Clip sign p","Sign Holm","Clip permutation p","Permutation Holm","Cell b,c","Cell p","Cell Holm","Equal-clip CI"],
             [(m,name,f'{v["ablation"]["hits"]}/72',f'{v["clip"]["b"]},{v["clip"]["c"]}',v["clip"]["p_raw"],v["clip"]["p_holm"],v["clip"]["permutation_p_raw"],v["clip"]["permutation_p_holm"],
               f'{v["cell"]["b"]},{v["cell"]["c"]}',v["cell"]["p_raw"],v["cell"]["p_holm"],str(v["equal_clip_ci95"]))
              for m,a in c2["gamma_modes"].items() for name,v in a["schedule_comparisons"].items()])
    lines.extend([c2["holm_family"]+". Clip-level sign tests use the sign of within-clip mean paired hit differences; exact permutations flip those clip effects with their magnitudes preserved. Separate Holm families of four comparisons are used for each test. Secondary tests use exact cell-level McNemar. The lock records both clip-weighted and cell-weighted bootstrap intervals.",
                  "",f'Exact clip multiplicities {c2["design"]["multiplicities"]}; subarms {c2["design"]["per_subarm"]}. Matched scale clips {c2["design"]["matched_clips"]}.'])
    r2_table(lines,["Gamma mode","Matched scale","Hits","Equal clip","MedAE","MaxAE","All C2 underprediction"],
             [(m,s,f'{v["hits"]}/{v["n"]}',v["equal_clip_accuracy"],v["medae_mib"],v["maxae_mib"],
               f'{a["signed_errors"][s]["underpredict"]}/{a["signed_errors"][s]["n"]}')
              for m,a in c2["gamma_modes"].items() for s,v in a["matched_clip_scale"].items()])
    eos=c2["early_eos"]; initial=eos["initial_attribution_success"]; order=c2["g1_prompt_order"]
    lines.extend(["",f'[VERIFIED] Final C2 early stops {eos["early"]}/{eos["n"]}; earlier {initial["early"]}/{initial["n"]} excludes recovered attribution cells {initial["excluded_cells"]}. Every cell contains five QA events and its token-count ledger is retained. Per-subarm totals and early stops {eos["per_subarm"]}.',
                  "",f'[VERIFIED] G1 order20 vs. order140 raw winning-stage contrast {order["raw_stage_gap_mib"]:.8f} + offsets QD−CP {order["offset_QD_minus_CP_mib"]:.8f} = {order["predicted_delta_mib"]:.8f} MiB. Observed {order["measured_delta_mib"]:.8f}, excess {order["excess_mib"]:.8f}. QD and CP residuals {order["QD_residual_mib"]:.8f}/{order["CP_residual_mib"]:.8f}; QD prompt-logit carry difference {order["QD20_minus_QD140_logit_carry_mib"]:.8f} MiB and remaining QD difference {order["QD20_minus_QD140_other_bytes_mib"]:.8f} MiB.',
                  "",f'[VERIFIED] Frozen anchor residual offsets {c2["diagnostics"]["anchor_offsets_mib"]}. {c2["diagnostics"]["interpretation"]} Winning-peak residual correlations {c2["diagnostics"]["winning_peak_correlations"]}.',
                  "", "## 5. Modern G4 and P1 diagnostics"])
    g=d["g4"]
    r2_table(lines,["Variant","Mode","Stage hits","All-correct configs","MedAE","MaxAE"],
             [(name,mode,f'{v["hits"]}/{v["n"]}',f'{v["all_correct_configs"]}/{v["config_count"]}',v["medae_mib"],v["maxae_mib"])
              for name,modes in g["trace_intercept_sensitivity"].items() for mode,v in modes.items()])
    lines.extend([g["intercept_origin"]["provenance"],"",g["intercept_origin"]["returned_hidden_states"],"",
                  g["vision_only_vs_legacy_identity"]["cal"]["interpretation"],
                  "",f'Full calibrated central order statistics: {g["full_median_identity"]["all"]["central_order_statistics"]}. InternVL3 median {g["full_median_identity"]["InternVL3"]["medae_mib"]:.8f} MiB and pooled median {g["full_median_identity"]["all"]["medae_mib"]:.8f} MiB.'])
    cov=g["residual_covariance_and_gap"]
    r2_table(lines,["Cohort","Variant","Mode","Top-two gap bias","Gap MAE","Matched gap MAE","VT–CP correlation"],
             [(cohort,name,mode,v["top_two_gap_bias_mib"],v["top_two_gap_mae_mib"],v["matched_measured_pair_gap_mae_mib"],v["vt_cp_residual_pearson"])
              for cohort in ("g4","c2") for name,modes in cov[cohort].items() for mode,v in modes.items()])
    s=g["p1_sensitivity"]
    ref=s["reference_349_1b_16k"]
    lines.extend([f'[VERIFIED] G4 reference {ref["g4_measured_mib"]:.8f} MiB equals P1 traced {ref["g5_traced_mib"]:.8f}; lean {ref["g5_lean_mib"]:.8f}. P1 calibrated prediction {ref["p1_cal_prediction_mib"]:.8f}; signed error {ref["p1_cal_error_versus_g4_mib"]:.8f}.', "",s["definition"]])
    r2_table(lines,["Cohort","P1 variant","Mode","Hits","MedAE","MaxAE"],
             [(cohort,name,mode,f'{v["hits"]}/{v["n"]}',v["medae_mib"],v["maxae_mib"])
              for cohort in ("g4","c1_c4") for name,modes in s[cohort]["metrics"].items() for mode,v in modes.items()])
    r2_table(lines,["16K scale","Single mask CP residual","P1 CP residual","Mask delta 2q (MiB)","2q k residual","10qd residual","Both"],
             [(scale,v["single_mask_residual_mib"],v["p1_cp_residual_mib"],v["mu0_difference_mib"],v["p1_mask_k_cp_residual_mib"],
               v["p1_iv3_10qd_cp_residual_mib"],v["p1_mask_k_iv3_10qd_cp_residual_mib"])
              for scale,a in s["16k_median_configurations"].items() for v in [a["medians"]]])
    r2_table(lines,["Scalar baseline","Raw MedAE","LOCO MedAE","LOCO MaxAE"],
             [(name,v["raw"]["medae_mib"],v["loco_global_offset"]["medae_mib"],v["loco_global_offset"]["maxae_mib"]) for name,v in g["scalar_baselines"].items()])
    lines.extend([f'[VERIFIED] {len(g["g4_per_cell_ledger"])} modern cell records and {len(g["table_xiv_predicted_minus_measured"]["rows"])} C1/C4 Table XIV rows retained. {g["table_xiv_predicted_minus_measured"]["definition"]}',
                  "", "## 6. Threshold screening, allocator and byte proofs"])
    c3=d["c3"]
    lines.extend([f'[VERIFIED] {c3["screening_rows_checked"]} pre-existing screening rows and {c3["table_xix_rows_checked"]} Table XIX rows satisfy exact confusion accounting.'])
    r2_table(lines, ["Allocator","Unit","N","Precision","Recall","Abstain"],
             [(allocator,unit,v["n"],v["precision"],v["recall"],v["abstain_rate"])
              for allocator,units in c3["always_flag"]["target_pool_cap_mib"].items() for unit,v in units.items()])
    lines.extend([
                  "",f'Expandable runs: {c3["expandable_success"]["n"]} successful across {c3["expandable_success"]["distinct_configs"]} configs; budget counts {c3["expandable_success"]["budget_counts"]}; reserved/allocated range {c3["expandable_success"]["reserved_to_alloc_exact_range"]}.',
                  "",f'CUDA context init {c3["cuda_context_init_mib_exact"]} MiB. {c3["driver_note"]}'])
    r2_table(lines, ["Driver","Framebuffer MiB","Torch visible MiB","Gap MiB","Framebuffer source"],
             [(driver,v["framebuffer_mib"],v["torch_visible_mib"],v["gap_mib"],v["framebuffer_source"])
              for driver,v in c3["driver_framebuffer_gaps"].items()])
    r2_table(lines, ["InternVL model","Analytical bytes","Reported bytes","Difference bytes","2 d_h bytes"],
             [(model,v["analytical_weight_bytes"],v["c4_reported_resident_bytes"],v["difference_bytes"],v["rotary_inv_freq_bytes"])
              for model,v in c3["byte_proofs"]["internvl"].items()])
    proof = c3["byte_proofs"]["p2"]
    lines.extend([f'P2 growth alignment: {proof["identity"]} = {proof["per_event_alloc_delta_bytes"]:,} B; {proof["native_events_verified"]} native events verified, 24-layer sum {proof["native_24_layer_sum_bytes"]:,} B.',
                  "", "## 7. P4 and Clip-453 timing"])
    t=d["timing"]
    r2_table(lines,["P4 metric","Pairs","Clips","Median","Pair Wilcoxon p","Clip sign p","Cluster CI"],
             [(name,v["n_pairs"],v["n_clips"],v["pair_median"],v["pair_wilcoxon_p"],v["clip_sign_p"],str(v["clip_clustered_ci95"]))
              for name,v in t["p4"]["metrics"].items()])
    r2_table(lines,["Clip-453 scale","Pairs","Stream TTFT median (ms)","Wilcoxon p"],
             [(scale,v["n"],v["median"],v["wilcoxon_p"]) for scale,a in t["clip453"]["pooled"].items() for v in [a["stream_ttft_ms"]]])
    lines.extend([f'[VERIFIED] All 18 P4 pairs and 24 Clip-453 pairs retained, with parity, orders and timing deltas. Bonferroni thresholds: {t["bonferroni"]}. {t["p4"]["clip_level_note"]}',
                  "", "## 8. StreamingBench tokenizer",
                  "",f'[VERIFIED] {d["tokenizer"]}',
                  "", "## Reproducibility and remaining evidence",
                  "", "[VERIFIED] The builder recomputes all deterministic results and compares the complete JSON and this report in --check mode. Local wall-clock observations are stored with per-call samples and verified summaries.",
                  "", "[HYPOTHESIS] Individual FakeTensor anchor predictions and a uniquely identifiable physical explanation of historical scale-dependent residuals are missing. G4 intercept and mask alternatives are retrospective sensitivities, and independent prospective validation and allocator-safe fit remain open. The full tokenizer ledger is conditional on the pinned tokenizer cache. Next gate: review these numbers before Commit 30 supplementary and Commit 31 main manuscript integration."])
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Recompute and verify without writes or timing remeasurement")
    parser.add_argument("--refresh-timing",action="store_true",help="Record a fresh local CPU timing observation")
    args=parser.parse_args()
    if args.check and args.refresh_timing:
        parser.error("--check is read-only")
    existing=json.loads(LOCK.read_text(encoding="utf8")) if LOCK.is_file() else None
    if args.check and existing is None:
        parser.error("Round-2 lock does not exist")
    # Verify the pinned Part 3 and G5 inner manifests and receipt coverage.
    from build_part3_lock import ingest
    from build_gpu_closure_lock import verified_g5
    ingest()
    verified_g5()
    payload={"schema_version":1,"input_sha256":r2_inputs()}
    payload.update(round2_reg_cpu(ROOT))
    print("Items 1–2: regression and calibration verified",flush=True)
    payload["cpu_timing"]=r2_cpu_timing(existing["cpu_timing"]["local_observation"] if existing and not args.refresh_timing else None)
    payload["c2"]=r2_c2()
    print("Items 3–4: CPU timing and C2 diagnostics verified",flush=True)
    payload["g4"]=round2_g4()
    print("Item 5: 128 G4 records verified",flush=True)
    payload.update(round2_c3_timing(ROOT))
    print("Items 6–7: screening and timing ledgers verified",flush=True)
    payload["tokenizer"],tokens=r2_tokenizer()
    if tokens is not None:
        token_data=json.dumps(tokens,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
        if args.check:
            assert TOKEN_LENGTHS.read_text(encoding="utf8")==token_data
        else:
            TOKEN_LENGTHS.write_text(token_data,encoding="utf8")
    serialized=json.dumps(payload,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    report=r2_report(json.loads(serialized))
    if args.check:
        assert LOCK.read_text(encoding="utf8")==serialized,"Round-2 lock drift"
        assert REPORT.read_text(encoding="utf8")==report,"Round-2 report drift"
    else:
        LOCK.write_text(serialized,encoding="utf8")
        REPORT.write_text(report,encoding="utf8")
    print(f"Round-2 audit lock and report {'verified' if args.check else 'written'}; tokenizer available={payload['tokenizer']['local_tokenizer_available']}")


if __name__=="__main__":
    main()
