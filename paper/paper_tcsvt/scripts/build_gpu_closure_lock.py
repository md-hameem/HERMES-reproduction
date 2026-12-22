"""Verify and lock the independent G5 GPU follow-up and CPU-only post-hoc rescoring."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import random
import statistics as stats
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "paper/paper_tcsvt"
ARCHIVES = ROOT / "evidence/archives"
G5 = ARCHIVES / "part3_gpu_closure_2026_12"
OUT = PAPER / "gpu_closure_lock.json"
NAME = "path_d_g5_gpu_closure.zip"
SHA = "5fd13a7b61cb609e0bbf88c955a5cfe756596e7095b7c9afb8a53d5d01d30f82"
PROTOCOL = "cab16b65a94753b07df5cf8c37707db8b604c627be142370d290a5971386e7f0"
COUNTS = {"p1": 10, "p2": 10, "p3": 23, "p4": 36}
MIB = 2**20


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def member(z, name):
    return json.loads(z.read(name))


def verified_g5():
    path = G5 / NAME
    require(read(G5 / "sha256.json") == {NAME: SHA}, "Unexpected G5 outer manifest")
    require(sha(path.read_bytes()) == SHA, "G5 outer digest mismatch")
    with ZipFile(path) as z:
        require(z.testzip() is None, "G5 CRC")
        names = z.namelist()
        require(len(names) == len(set(names)) == 81, "G5 ZIP members")
        manifest = member(z, "sha256.json")
        require(len(manifest) == 80 and set(manifest) == set(names) - {"sha256.json"}, "G5 manifest coverage")
        for n, digest in manifest.items():
            require(sha(z.read(n)) == digest, n)
        require(manifest["protocol.json"] == PROTOCOL, "G5 protocol")
        plan = member(z, "protocol.json")
        require(plan["counts"] == COUNTS and plan["p4_pairs_per_order"] == 3, "G5 plan counts")
        require(sha((ROOT / "scripts/part3_g5_gpu_closure.py").read_bytes()) == plan["script_sha256"], "G5 runner source")
        jobs, results = {}, {}
        for probe, count in COUNTS.items():
            require(len(plan["jobs"][probe]) == count, probe)
            for job in plan["jobs"][probe]:
                ident = job["id"]
                require(ident not in jobs, ident)
                name = f"{probe}/{ident}.json"
                rec = member(z, name)
                require(rec["id"] == ident and rec["probe"] == job["probe"] == probe and rec["protocol"] == PROTOCOL, ident)
                require(rec["result"]["status"] == "ok", ident)
                require(rec["versions"]["transformers"] == ("4.57.1" if probe == "p1" else "4.45.0.dev0"), ident)
                require(rec["versions"]["torch"] == "2.10.0+cu128", ident)
                if probe != "p1":
                    require(rec["versions"]["revision"] == "66bc4def9505fa7c7fe4aa7a248c34a026bb552b", ident)
                jobs[ident], results[ident] = job, rec
        require(len(jobs) == 79 and set(manifest) == {"protocol.json"} | {f"{j['probe']}/{i}.json" for i,j in jobs.items()}, "G5 receipts")
    return {"filename": NAME, "sha256": SHA, "bytes": path.stat().st_size, "protocol_sha256": PROTOCOL,
            "zip_members": 81, "verified_payload_members": 80, "receipts": 79, "bad": 0,
            "counts": COUNTS, "internal_sha256": manifest, "runner_sha256": plan["script_sha256"]}, jobs, results


def matched_p1(jobs, records, sm, pm):
    rows = []
    for j in jobs.values():
        if j["probe"] != "p1" or not j["trace"]:
            continue
        ident = j["id"]
        traced = records[ident]["result"]
        lean = records[ident.replace("-traced", "-lean")]["result"]
        require(lean["frames_sha256"] == traced["frames_sha256"], ident)
        a = traced["snapshot_analysis"]
        m = (pm.INTERNVL_MODELS if j["model"] in pm.INTERNVL_MODELS else sm.MODELS)[j["model"]]
        q = j["frames"] * (256 if j["model"] in pm.INTERNVL_MODELS else 196)
        k = j["budget"] + j["prefix"] + q
        counts = Counter()
        for block in a["grouped_non_resident_blocks"]:
            counts[block["unit_bytes"]] += block["count"]
            require(block["unit_bytes"] * block["count"] == block["total_bytes"], ident)
        mask0, mask1, mask_bool = 2*q*k, 16*q*math.ceil(k/8), 8*q*math.ceil(k/8)
        kv_repeat, hidden = 2*k*m.hidden, 2*q*m.hidden
        for size in (mask0, mask1, mask_bool):
            require(counts[size] == 1, f"{ident}: mask {size}")
        require(counts[kv_repeat] == 2 and counts[hidden] in (4,5), ident)
        rows.append({"cell": j["cell"], "model": j["model"], "q": q, "k": k, "hidden": m.hidden,
                     "lean_mib": lean["peak_allocated_MiB"], "traced_mib": traced["peak_allocated_MiB"],
                     "delta_mib": traced["peak_allocated_MiB"] - lean["peak_allocated_MiB"],
                     "mask0_bytes": mask0, "mask1_bytes": mask1, "bool_aligned_bytes": mask_bool,
                     "mask_total_bytes": mask0+mask1+mask_bool, "kv_repeat_bytes": 2*kv_repeat,
                     "hidden_block_bytes": hidden, "hidden_block_count": counts[hidden],
                     "reconstruction_diff_mib": a["peak_reconstruction_diff_mib"],
                     "peak_event_idx": a["peak_event_idx"], "trace_event_count": a["trace_event_count"],
                     "grouped_blocks": a["grouped_non_resident_blocks"],
                     "top_blocks": a["top_non_resident_blocks"],
                     "checkpoint_provenance": traced["provenance"], "frames_sha256": traced["frames_sha256"]})
    require(len(rows) == 5 and sum(r["delta_mib"] == 0 for r in rows) == 4, "P1 tracing parity")
    return sorted(rows, key=lambda r: r["cell"])


def scores(prediction, measured_peak, winner):
    return {mode: {"peak_mib": p["peak"], "winner": p["winner"],
                   "stages_mib": p["stages"], "hit": p["winner"] == winner,
                   "absolute_error_mib": abs(p["peak"] - measured_peak)}
            for mode, p in prediction.items()}


def aggregate(rows):
    answer = {}
    for variant in ("full", "p1"):
        answer[variant] = {}
        for mode in ("raw", "cal"):
            values = [r["scores"][variant][mode] for r in rows]
            errors = [v["absolute_error_mib"] for v in values]
            answer[variant][mode] = {"n": len(values), "hits": sum(v["hit"] for v in values),
                                     "medae_mib": stats.median(errors), "maxae_mib": max(errors)}
    return answer


def corrected_predictor(g4):
    # Reuse the immutable prospective function, changing one workspace expression
    # in an isolated namespace. The original predictor is never written or patched.
    source = inspect.getsource(g4.predict)
    old = "attention = 4 * (q + k) * m.hidden + mask"
    new = "attention = (4 * k + 8 * q) * m.hidden + mask + mask0 + (mask // 2 if mask0 else 0)"
    require(source.count(old) == 1, "Unexpected frozen attention expression")
    namespace = dict(vars(g4), VARIANTS=("full_4571",))
    exec(compile(source.replace(old,new), "<post-hoc P1 equation>", "exec"), namespace)
    return namespace["predict"]


def attempt(z, directory):
    receipt = member(z, directory + "/receipt.json")
    data = z.read(directory + f"/attempt{len(receipt['attempts'])}.json")
    require(sha(data) == receipt["attempts"][-1]["sha256"], directory)
    return json.loads(data)


def rescore(g4):
    posthoc = corrected_predictor(g4)
    source = ARCHIVES / "part3_2026_12/path_d_g4_modern.zip"
    outer = read(source.parent / "sha256.json")
    require(sha(source.read_bytes()) == outer[source.name], "Frozen G4 outer digest")
    g4_rows = []
    with ZipFile(source) as z:
        require(z.testzip() is None, "G4 CRC")
        for n,d in member(z,"sha256.json").items():
            require(sha(z.read(n)) == d, n)
        plan = member(z,"protocol.json")
        require(sha((ROOT/"scripts/part3_g4_modern_prospective.py").read_bytes()) == plan["scripts"]["part3_g4_modern_prospective.py"], "Frozen G4 source")
        offsets = plan["offsets"]
        for j in plan["jobs"]["g4"]:
            if j["mode"] != "prospective_test":
                continue
            r = member(z,j["id"]+".json")["result"]
            measured = r["peak_allocated_MiB"]
            observed = {k:v["peak_allocated_MiB"] for k,v in r["stages"].items()}
            winner = max(observed,key=observed.get)
            require(r["status"] == "ok" and measured == max(observed.values()), j["id"])
            full = g4.predict(j,offsets)["full_4571"]
            require(full == j["components"]["full_4571"], j["id"])
            score = {"full": scores(full,measured,winner), "p1": scores(posthoc(j,offsets)["full_4571"],measured,winner)}
            for mode in ("raw","cal"):
                require(score["full"][mode]["hit"] == r["scores"]["full_4571"][mode]["hit"] and
                        score["full"][mode]["absolute_error_mib"] == r["scores"]["full_4571"][mode]["absolute_error_mib"], j["id"])
            g4_rows.append({"id":j["id"],"model":j["model"],"arm":j["arm"],"budget":j["budget"],"sample":j["sample"],
                            "measured_mib":measured,"measured_winner":winner,"scores":score})
    require(len(g4_rows)==128, "G4 count")
    configurations = defaultdict(list)
    for row in g4_rows:
        configurations[(row["model"],row["arm"],row["budget"])].append(row)
    require(len(configurations)==16 and all(len(v)==8 for v in configurations.values()), "G4 configs")
    distinct = {variant:{mode:sum(all(r["scores"][variant][mode]["hit"] for r in group) for group in configurations.values())
                         for mode in ("raw","cal")} for variant in ("full","p1")}
    metrics = aggregate(g4_rows)
    for mode,expected in {"raw":(128,23.86,81.68),"cal":(128,16.66,60.56)}.items():
        s=metrics["p1"][mode]
        require((s["hits"],round(s["medae_mib"],2),round(s["maxae_mib"],2))==expected, mode)
    retro = []
    for group,filename in (("c1","path_c1_modern_rope.zip"),("c4","path_c4_internvl.zip")):
        path = ARCHIVES/"path-c-v3-2026-12-18"/filename
        manifest = dict((name, digest) for digest, name in
                        (line.split() for line in (path.parent / "ARCHIVE_SHA256SUMS.txt").read_text().splitlines()))
        require(sha(path.read_bytes()) == manifest[filename], filename + " outer SHA")
        with ZipFile(path) as z:
            require(z.testzip() is None, filename)
            for n in sorted(z.namelist()):
                if not n.endswith("-attribution/job.json"):
                    continue
                j=member(z,n)
                directory=n.removesuffix("/job.json")
                attr=attempt(z,directory)
                lean=attempt(z,directory.removesuffix("-attribution")+"-lean")
                require(attr["status"]==lean["status"]=="ok",j["id"])
                measured=lean["peak_allocated_MiB"]
                observed={k:v["peak_allocated_MiB"] for k,v in attr["stages"].items()}
                winner=max(observed,key=observed.get)
                full=g4.predict(j,offsets)["full_4571"]
                pred=posthoc(j,offsets)["full_4571"]
                retro.append({"group":group,"cell":j["cell"],"measured_mib":measured,"measured_winner":winner,
                              "scores":{"full":scores(full,measured,winner),"p1":scores(pred,measured,winner)}})
    require(len(retro)==26, "C1/C4 count")
    return {"definition":"Post-hoc full_4571 with attention = 4kd + 8qd + mu1 + mu0 + aligned bool mask (mu1/2). Frozen k+1 layout, offsets, other stages and vision intercept retained.",
            "g4":{"metrics":metrics,"distinct_configs":distinct,"rows":g4_rows},
            "retrospective":{"metrics":{group:aggregate([r for r in retro if group=="all" or r["group"]==group]) for group in ("all","c1","c4")},"rows":retro}}


def p2_summary(jobs, records):
    rows=[]
    for j in jobs.values():
        if j["probe"]!="p2":
            continue
        r=records[j["id"]]["result"]
        events=r["rope_growth_events"]
        row={"id":j["id"],"sample":j["sample"],"timing":j["timing_arm"],"copies":j["rope_copies"],"traced":j["trace"],
             "cp_mib":r["stages"]["chunk_prefill"]["peak_allocated_MiB"],"vt_mib":r["stages"]["vision_tower"]["peak_allocated_MiB"],
             "cp_minus_vt_mib":r["cp_minus_vt"],"winner":r["winner"],"growth_events":events,
             "growth_delta_bytes":sum(e["delta_after_bytes"] for e in events),
             "growth_new_peak_bytes":max((e["new_peak_bytes"] for e in events),default=0),
             "snapshot_analysis":r["snapshot_analysis"]}
        rows.append(row)
    pairs=[]
    for copies,samples in ((24,(84,177,370)),(1,(84,))):
        for sample in samples:
            trace=copies==1
            a,b=[next(r for r in rows if (r["sample"],r["copies"],r["timing"],r["traced"])==(sample,copies,t,trace))
                 for t in ("time322-344","time326-344")]
            require(a["winner"]==b["winner"]=="vision_tower" and len(a["growth_events"])==copies and len(b["growth_events"])==0,(sample,copies))
            require(all(e["old_rows"]==32768 and e["new_rows"]==33137 for e in a["growth_events"]),sample)
            pairs.append({"sample":sample,"copies":copies,"first":a["id"],"second":b["id"],
                          "delta_mib":a["cp_minus_vt_mib"]-b["cp_minus_vt_mib"],"handoff":False})
    for t in ("time322-344", "time326-344"):
        a,b=[next(r for r in rows if (r["sample"],r["copies"],r["timing"],r["traced"])==(84,24,t,trace))
             for trace in (False,True)]
        require(a["cp_mib"]==b["cp_mib"] and a["vt_mib"]==b["vt_mib"],"P2 trace parity")
    require(len(rows)==10 and all(round(p["delta_mib"],5)==(1.48389 if p["copies"]==24 else 0.04248) for p in pairs),"P2 pairs")
    return {"rows":rows,"pairs":pairs}


def p3_summary(jobs, records):
    cold=[]
    retries={}
    for j in jobs.values():
        if j["probe"]!="p3":
            continue
        r=records[j["id"]]["result"]
        if j["subkind"]=="cold_load_diag":
            d=r["diag"]
            require(all(d["buffers"][b]["unique_sha256_count"]==1 for b in ("inv_freq","cos_cached","sin_cached")),j["id"])
            require(d["recomputed_vs_layer0_max_ulp"]=={"cos":1,"sin":1},j["id"])
            cold.append({"id":j["id"],"sample":j["sample"],"diag":d,"status":r["status"]})
        else:
            retries[j["id"]]=r
    a,b=(retries[f"p3-retry-g1-492-saturated{q}"] for q in (20,140))
    d=a["peak_allocated_MiB"]-b["peak_allocated_MiB"]
    require(round(d,6)==0.342285 and a["winner"]==b["winner"]=="qa_decode","P3 G1 retry")
    g3=retries["p3-retry-g3-158-0.5b-f16-kv16000-all"]
    old=read(PAPER/"part3_numbers_lock.json")
    old_g3=old["g3_maxshape_probe"]["rows"]
    valid=[r["probe_absolute_error_mib"] for r in old_g3 if r["status"]=="ok"]
    require(len(valid)==15 and len(cold)==20 and len(retries)==3,"P3 counts")
    require(old["g1_timing_causality"]["nulls"]["saturated"]["null_passes"]==7,"Prior G1")
    return {"cold_loads":cold,"guards":0,"recomputed_one_ulp":20,
            "g1_retry":{"saturated20_mib":a["peak_allocated_MiB"],"saturated140_mib":b["peak_allocated_MiB"],
                         "delta_mib":d,"winner":a["winner"],"completed_passing_nulls":8},
            "g3_retry":g3,"g3_completed":16,"g3_updated_medae_mib":stats.median(valid+[g3["abs_error_mib"]]),
            "interpretation":"CUDA fresh recomputation differs by one ULP from the loaded FP16 tables; no cold-load guard reproduced. This supports CPU-vs-CUDA rounding as a candidate for historical mismatches, not a direct observation of the historical offending layer."}


def wilcoxon_exact(values):
    """Exact signed-rank randomization, including tied absolute ranks."""
    nonzero=sorted((abs(v),v>0) for v in values if v!=0)
    ranks=[]
    i=0
    while i<len(nonzero):
        stop=i+1
        while stop<len(nonzero) and nonzero[stop][0]==nonzero[i][0]:
            stop+=1
        rank2=i+1+stop
        ranks.extend((rank2,positive) for _,positive in nonzero[i:stop])
        i=stop
    total=sum(r for r,_ in ranks)
    observed=abs(2*sum(r for r,pos in ranks if pos)-total)
    distribution=Counter({0:1})
    for rank,_ in ranks:
        new=distribution.copy()
        for subtotal,count in distribution.items():
            new[subtotal+rank]+=count
        distribution=new
    return sum(n for subtotal,n in distribution.items() if abs(2*subtotal-total)>=observed)/2**len(ranks)


def timing_metric(values, higher=False):
    rng=random.Random(20261222)
    boot=sorted(stats.median(rng.choices(values,k=len(values))) for _ in range(10000))
    return {"n":len(values),"median":stats.median(values),"ci95":[boot[250],boot[9749]],
            "faster":sum(v>0 if higher else v<0 for v in values),"wilcoxon_p":wilcoxon_exact(values)}


def p4_summary(jobs, records):
    pairs=defaultdict(dict)
    for j in jobs.values():
        if j["probe"]=="p4":
            pairs[(j["sample"],j["order"],j["pair_idx"])][j["arm"]]=(j,records[j["id"]]["result"])
    rows=[]
    for (clip,order,index),pair in pairs.items():
        jn,native=pair["native"]
        ja,stack=pair["all"]
        require(jn["pos_idx"]==(0 if order=="native_first" else 1) and ja["pos_idx"]==1-jn["pos_idx"],clip)
        require(native["frames_sha256"]==stack["frames_sha256"] and len(native["answers"])==len(stack["answers"]),clip)
        ab=list(zip(native["answers"],stack["answers"],strict=True))
        require(all(a["question"]==b["question"] and a["tokens"]==b["tokens"] and a["choice"]==b["choice"] for a,b in ab),clip)
        keys=("stream_ttft_ms","qa_ttft_ms","answer_ms")
        delta={key:stats.median(b[key] for _,b in ab)-stats.median(a[key] for a,_ in ab) for key in keys}
        sensitivity={key:stats.median(b[key]-a[key] for a,b in ab) for key in keys}
        delta["frames_s"]=sensitivity["frames_s"]=stack["frames_s"]-native["frames_s"]
        rows.append({"clip":clip,"order":order,"pair":index,"native":jn["id"],"all":ja["id"],"parity":True,
                     "questions":len(ab),"delta":delta,"paired_question_delta":sensitivity})
    require(len(rows)==18,"P4 pairs")
    by_order=[]
    for clip in (245,408,227):
        for order in ("native_first","stack_first"):
            group=[r for r in rows if r["clip"]==clip and r["order"]==order]
            require(len(group)==3,(clip,order))
            by_order.append({"clip":clip,"order":order,"pairs":3,"medians":{k:stats.median(r["delta"][k] for r in group) for k in group[0]["delta"]}})
    pooled={key:timing_metric([r["delta"][key] for r in rows],key=="frames_s") for key in rows[0]["delta"]}
    sensitivity={key:timing_metric([r["paired_question_delta"][key] for r in rows],key=="frames_s") for key in rows[0]["delta"]}
    require(round(pooled["stream_ttft_ms"]["median"],2)==-167.11 and pooled["stream_ttft_ms"]["faster"]==15,"P4 TTFT")
    require(round(pooled["frames_s"]["median"],3)==0.355 and pooled["frames_s"]["faster"]==14,"P4 throughput")
    return {"workers":36,"pairs":18,"parity_pairs":18,"rows":rows,"by_clip_order":by_order,"pooled":pooled,
            "paired_question_sensitivity":sensitivity,"bootstrap":{"draws":10000,"seed":20261222},
            "definition":"Per pair, difference of within-arm question medians; replay frames/s difference. Sensitivity uses median of question-paired differences as in the historical Clip 453 analysis."}


def build():
    sys.path.insert(0,str(ROOT/"scripts"))
    import part3_g4_modern_prospective as g4
    import streaming_memory_model as sm
    import path_c_memory_models as pm

    provenance,jobs,records=verified_g5()
    return {"schema":"gpu_closure_lock_v1","provenance":provenance,
            "p1":{"snapshots":matched_p1(jobs,records,sm,pm),"rescore":rescore(g4),
                  "snapshot_limit":"Reconstructed allocator event peaks differ from reported allocation; block sizes match geometry but stacks are truncated and shapes/dtypes are inferred. No stage record in P1 lean-mode payload. No exact complete tensor inventory or cat attribution claimed."},
            "p2":p2_summary(jobs,records),"p3":p3_summary(jobs,records),"p4":p4_summary(jobs,records)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=build()
    data=encode(payload)
    if args.check:
        require(OUT.is_file() and OUT.read_text(encoding='utf-8') == data.decode('utf-8'),"GPU closure lock drift")
    else:
        OUT.write_bytes(data)
    print(f"GPU closure lock {'verified' if args.check else 'written'}: 79 receipts, 80 hashes, bad=0")


if __name__=="__main__":
    main()
