"""Frozen design, offline dispatcher and fixed-length timing interventions."""

import argparse
import hashlib
import importlib
import inspect
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import traceback
import zipfile
from dataclasses import asdict
from pathlib import Path
from types import MethodType

import path_b_common as pb
import path_c_common as pc
import streaming_memory_model as sm

ROOT = pc.ROOT
PLAN = ROOT / "docs/part3_preregistration.json"
OUT = ROOT / "evidence/archives/part3_2026_12"
DATA = Path(os.environ.get("PART3_ROOT", "/root/autodl-tmp"))
SEED = 20261219
NAMES = {
    "cpu": "30_faketensor",
    "g1": "g1_timing",
    "g2": "g2_allocator",
    "g3": "g3_profiler",
    "g4": "g4_modern",
}
FILES = {
    k: next((ROOT / "scripts").glob("part3_" + v.split("_")[0] + "_*.py"))
    for k, v in NAMES.items()
}


# Completed G1-G3 receipts from the previous manifest remain valid.
PRIOR_PROTOCOLS = {
    g: {"7247fc39aa6342b8a1d8cafb4122958a023b3085090e975ba0cf0d447bdeb36d"}
    for g in ("g1", "g2", "g3")
}
PRIOR_PROTOCOLS["g4"] = {"464215e76f6d531904813485c57008ed778cbc2ba26b9954f10b65aba8cc1e58"}


def valid_protocols(group, current_sha):
    return {current_sha} | PRIOR_PROTOCOLS.get(group, set())


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def package(row):
    return {
        k: row[k]
        for k in ("sample", "model", "frames", "budget", "arm", "prefix", "schedule")
    }


def design():
    import part3_g4_modern_prospective as modern

    rng = random.Random(SEED)
    offsets = pc.calibration_offsets()
    parent = pc.read(pc.PARENT_PREPARED_JSON)["models"]
    c2 = [r for r in pc.jobs("c2") if r["mode"] == "attribution"]
    old = set(sm.HOLDOUT) | {453, 245, 408, 227} | {r["sample"] for r in c2}
    old.update(int(x) for m in parent.values() for x in m)
    old.update(
        int(re.search(r"sample_(\d+)", v["video_path"])[1])
        for v in pc.read(ROOT / "data/streamingbench_50_autodl.json")
    )
    ends = {
        i: max(q["end_time"] for q in r["conversations"])
        for i, r in pc.realtime_by_sample().items()
        if i not in old
    }
    candidates = sorted(i for i, t in ends.items() if t >= 350)
    rng.shuffle(candidates)
    chosen = {}
    for i in candidates:
        chosen.setdefault(math.ceil(ends[i] / 2), i)
    # Span the duration distribution with one seeded draw per bin.
    pool = [chosen[k] for k in sorted(chosen)]
    ids = [
        rng.choice(pool[len(pool) * i // 16 : len(pool) * (i + 1) // 16])
        for i in range(16)
    ]
    first, last = ids[::2], ids[1::2]
    jobs = {k: [] for k in NAMES}

    def add(group, key, row, **extra):
        job = dict(package(row), id=key, **extra)
        cell = sm.Cell(
            *(job[k] for k in ("sample", "model", "frames", "budget", "arm"))
        )
        job["cell"] = cell.key
        if group != "g4":
            for name, o in [("raw", sm.ZERO), ("cal", offsets)]:
                p = sm.prediction(cell, job["schedule"], job["prefix"], o)
                s = p["stages_MiB"]
                job[name] = {
                    "peak": p["predicted_peak_MiB"],
                    "winner": p["predicted_winning_stage"],
                    "stages": s,
                    "cp_minus_vt": s["chunk_prefill"] - s["vision_tower"],
                }
        else:
            job["components"] = modern.predict(job, offsets)
        jobs[group].append(job)
        return job

    for sample in (245, 408):
        ctrl = [r for r in c2 if r["sample"] == sample and r["cell"].startswith("ctrl")]
        block = [(r, q) for r in ctrl for q in (11, 161)]
        rng.shuffle(block)
        for row, q in block:
            label = "early" if row["schedule"][0][0] == 10 else "late"
            add(
                "g1",
                f"{sample}-{label}-{q}",
                dict(row, schedule=[[t, q] for t, _ in row["schedule"]]),
                prompt_source=next(r["cell"] for r in ctrl if r["schedule"][0][1] == q),
            )
    for sample in first:
        block = []
        for label, times in [("order", [32, 256]), ("saturated", [192, 256])]:
            for q in ([140, 20], [20, 140]):
                block.append(
                    (label + str(q[0]), 16, 16000, list(map(list, zip(times, q))))
                )
        for start, end in [(322, 344), (326, 344), (324, 346), (326, 346)]:
            block.append((f"time{start}-{end}", 8, 4000, [[start, 30], [end, 30]]))
        rng.shuffle(block)
        for label, f, b, sched in block:
            add(
                "g1",
                f"{sample}-{label}",
                {
                    "sample": sample,
                    "model": "0.5b",
                    "arm": "all",
                    "frames": f,
                    "budget": b,
                    "prefix": 13,
                    "schedule": sched,
                },
            )
    base = pc.jobs("c3")[0]
    for budget, cap in [(32000, 0), (32000, 24), (784, 16), (50000, 24), (3000, 16)]:
        for alloc in ["default", "expandable_segments:True"]:
            for hooks in [False, True]:
                add(
                    "g2",
                    f"alloc-{budget}-{cap}-{alloc.split('_')[0]}-{int(hooks)}",
                    dict(base, budget=budget),
                    cap=cap,
                    allocator=alloc,
                    hooks=hooks,
                )
    for key in [
        "113-0.5b-f8-kv4000-all",
        "132-0.5b-f16-kv16000-all",
        "ctrl1-245-0.5b-f16-kv16000-all-qd",
    ]:
        row = next(r for r in c2 if r["cell"] == key)
        for i in range(5):
            add("g2", f"guard-{key}-{i}", row, source=key)
    for cell in (
        *sm.ANCHOR,
        *sm.SWEEP,
        *(
            sm.Cell(*(r[k] for k in ("sample", "model", "frames", "budget", "arm")))
            for r in pb.matrix()["B1"]
        ),
    ):
        add("cpu", cell.key, dict(asdict(cell), **parent[cell.model][str(cell.sample)]))
    for row in c2:
        if row["cohort"] == "untargeted":
            add("cpu", row["cell"], row)
    suite = jobs["cpu"]
    assert len(suite) == 107 and all(j["sample"] != 453 for j in suite[5:])
    for i in [0, 3, 4, 7, 8, 11, 13, 15]:
        r = suite[5 + i]
        add("g3", r["cell"], r)
    for k in range(8):
        r = suite[35 + 9 * k + k % 5]
        add("g3", r["cell"], r)
    for model in ("1b", "8b"):
        for f in (4, 8, 16):
            for arm in ("native", "all"):
                add(
                    "g4",
                    f"dev-{model}-{f}-{arm}",
                    {
                        "sample": 453,
                        "model": model,
                        "frames": f,
                        "budget": 784,
                        "arm": arm,
                        "prefix": 14,
                        "schedule": [[2 * f, 11]],
                    },
                    mode="dev_trace",
                )
    for sample in last:
        for model in ("0.5b", "7b", "1b", "8b"):
            for budget, arm in [
                (784, "native"),
                (784, "all"),
                (16000, "all"),
                (50000, "all"),
            ]:
                end = int(ends[sample])
                add(
                    "g4",
                    f"test-{sample}-{model}-{budget}-{arm}",
                    {
                        "sample": sample,
                        "model": model,
                        "arm": arm,
                        "frames": 16,
                        "budget": budget,
                        "prefix": 13 if model in sm.MODELS else 14,
                        "schedule": [[32, 11], [192, 161], [end, 30]],
                    },
                    mode="prospective_test",
                )
    return {
        "controlled_prompt": "Reuse frozen C2 factorial prompts. Other synthetic prompts repeat yes separated by spaces to Q tokens. G1 forces 16 forwards and records first EOS.",
        "design_limits": "All 8 identical shape interventions are paired content replications. A sign test cannot establish generalization beyond these schedules. Raw CP wins both constant-Q schedules.",
        "timing": "One fresh process on first Clip 245 cell per method, 102-cell batch once, three uncached repeats per cell, 1000 hot lookups. Cold includes imports.",
        "calibration_sha256": pc.CAL_SHA256,
        "predictor_discrepancy": "Requested rounded values differ from full precision. Use computed predictions exclusively. Validation compares to immutable exact reference values.",
        "seed": SEED,
        "g1": first,
        "g4": last,
        "last_annotation_seconds": {str(i): ends[i] for i in ids},
        "selection": "Last annotated cutoff >=350 s, unique ceil(t/2), seeded duration bins. Exclude parent, parity, Path B, C2 and prior 50. Unseen for memory transfer, not the 498-video FIFO study. G1 interventions share fixed replay lengths.",
        "endpoints": {
            "cpu": "453-only stage median residuals, then peak absolute error and stage hits on 16+14+72",
            "g1": "Within clip: peak(order20)-peak(order140), CP-VT(322)-CP-VT(326). Two-sided exact nonzero sign tests across clips, Bonferroni .025 each. Factorial descriptive.",
            "null": "Absolute paired differences <=1 MiB and unchanged winner for saturated peak and timing-null CP-VT. Report failures.",
            "g2": "Paired peak and hook deltas, allocator events and guard mismatch frequency across five launches per config",
            "g3": "Peak-only absolute error vs prior lean peak, stage N/A",
            "g4": "Per-family component MedAE and stage hits. OV uses frozen offsets, IV3 zero. No development refit. Vision hypothesis +3a and 18.90 MiB for IV3.",
        },
        "retries": "No automatic retries. Retain OOM, guard and unsupported outcomes. Stop on setup failure. No replacement clips.",
        "target_mib": [2418.61, 2454.61, 1952.73, 7.11, -8.78],
        "offsets": offsets,
        "scripts": {p.name: sha(p.read_bytes()) for p in FILES.values()},
        "jobs": jobs,
    }


def validate(plan):
    import part3_g3_maxshape_probe as probe

    for k, count in zip(NAMES, (107, 72, 35, 16, 140)):
        assert len(plan["jobs"][k]) == len({j["id"] for j in plan["jobs"][k]}) == count
    assert all(probe.reference(j["cell"]) > 0 for j in plan["jobs"]["g3"])
    assert all(len(j["components"]) == 6 for j in plan["jobs"]["g4"])
    assert len([r for r in plan["jobs"]["g2"] if "source" in r]) == 15
    rows = {r["id"]: r for r in plan["jobs"]["g1"]}
    assert len(rows) == 72 and len(set(plan["g1"] + plan["g4"])) == 16
    for i in plan["g1"]:

        def get(key, which="cal", i=i):
            return rows[f"{i}-{key}"][which]

        a, b = [get(k)["cp_minus_vt"] for k in ("time322-344", "time326-344")]
        assert [
            get(k)["winner"]
            for k in (
                "order140",
                "order20",
                "saturated140",
                "saturated20",
                "time322-344",
                "time326-344",
                "time324-346",
                "time326-346",
            )
        ] == [
            "chunk_prefill",
            "qa_decode",
            "qa_decode",
            "qa_decode",
            "chunk_prefill",
            *["vision_tower"] * 3,
        ]
        observed = [
            get("order140")["peak"],
            get("order20")["peak"],
            get("time326-344")["peak"],
            a,
            b,
        ]
        assert observed == [
            2418.601806640625,
            2454.6136474609375,
            1952.73779296875,
            7.096435546875,
            -8.7890625,
        ]
        assert get("saturated140")["peak"] == observed[1]
        assert get("time324-346")["peak"] == observed[2]
        assert get("time326-346")["peak"] == observed[2]
        assert (
            get("time322-344", "raw")["winner"]
            == get("time326-344", "raw")["winner"]
            == "chunk_prefill"
        )
        assert get("saturated140") == get("saturated20")
        assert get("time324-346")["cp_minus_vt"] == get("time326-346")["cp_minus_vt"]
        print(
            i,
            "raw",
            get("time322-344", "raw")["cp_minus_vt"],
            get("time326-344", "raw")["cp_minus_vt"],
            "cal",
            a,
            b,
            "shift",
            a - b,
            "target deltas",
            [round(x - y, 6) for x, y in zip(observed, plan["target_mib"])],
        )
    print("G4", plan["g4"], {k: len(v) for k, v in plan["jobs"].items()})


def fixed_capture(model, tokens):
    original = inspect.unwrap(model.question_answering)
    src = textwrap.dedent(inspect.getsource(original))
    src = src[src.index("def question_answering(") :]
    guard = "if token in stop_token_ids:"
    assert src.count(guard) == 1
    src = src.replace(guard, "record(token)\n        if False:")
    scope = dict(original.__globals__, record=tokens.append)
    exec(compile(src, "<fixed decode>", "exec"), scope)  # noqa: S102 - pinned local method, as in capture_tokens
    model.question_answering = MethodType(scope["question_answering"], model)


def run(job):
    import streaming_memory_worker as worker
    import torch

    worker.capture_tokens = fixed_capture
    with torch.inference_mode():
        out = worker.replay(torch, dict(job, mode="attribution"))
    for answer in out["answers"]:
        ids = answer["tokens"]
        assert len(ids) == 16
        answer["first_eos"] = next(
            (i + 1 for i, t in enumerate(ids) if t in job["eos"]), None
        )
    stages = out["stages"]
    out["cp_minus_vt"] = (
        stages["chunk_prefill"]["peak_allocated_MiB"]
        - stages["vision_tower"]["peak_allocated_MiB"]
    )
    out["winner"] = max(stages, key=lambda k: stages[k]["peak_allocated_MiB"])
    return out


def environment(group):
    import importlib.metadata as md

    modern = group == "g4"
    wanted = (
        {"torch": "2.10.0+cu128", "transformers": "4.57.1"}
        if modern
        else pc.PINNED_PACKAGES
    )
    versions = {k: md.version(k) for k in wanted}
    if versions != wanted:
        raise RuntimeError(versions)
    if not modern:
        direct = md.distribution("transformers").read_text("direct_url.json")
        origin = json.loads(direct or "{}")
        leaf = origin.get("url", "").rstrip("/").split("/")[-1]
        for suf in (".zip", ".tar.gz", ".whl"):
            if leaf.endswith(suf):
                leaf = leaf[: -len(suf)]
        if leaf.startswith("transformers-"):
            leaf = leaf[len("transformers-") :]
        revision = origin.get("vcs_info", {}).get("commit_id") or leaf
        if revision != "66bc4def9505fa7c7fe4aa7a248c34a026bb552b":
            raise RuntimeError(
                "Cannot verify pinned transformers source via direct_url.json"
            )
        versions["revision"] = revision
    return versions


def prepare(j, folder):
    from run_streaming_gate1 import stage_clip
    from transformers import AutoTokenizer

    model = j["model"]
    ckpt = pc.model_dir(DATA, "c1" if model in sm.MODELS else "c4", model)
    media = DATA / "memory-study/media" / f"sample_{j['sample']}_real.mp4"
    stage_clip(media, folder, max(32, j["schedule"][-1][0]))
    tok = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
    if "source" in j or "prompt_source" in j:
        key = j.get("source", j.get("prompt_source"))
        prompts = next(r["prompts"] for r in pc.jobs("c2") if r["cell"] == key)
    elif j["id"].startswith("alloc"):
        prompts = pc.jobs("c3")[0]["prompts"]
    else:
        # Same token stream for a given Q across all arms and clips.
        prompts = [" ".join(["yes"] * q) for _, q in j["schedule"]]
    if [len(tok(p, add_special_tokens=False).input_ids) for p in prompts] != [
        q for _, q in j["schedule"]
    ]:
        raise ValueError("Offline tokenizer changed the controlled prompt lengths")
    j.update(
        checkpoint=str(ckpt),
        frames_path=str(folder / "frames.npy"),
        mode=j.get("mode", "lean"),
        prompts=prompts,
        questions=prompts,
        eos=[tok.eos_token_id],
    )


def worker(group, j, path):
    meta = environment(group)
    mod = importlib.import_module(FILES[group].stem)
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        if group != "g3":
            prepare(j, Path(tmp))
            with open(j["frames_path"], "rb") as src:
                digest = hashlib.sha256()
                for buf in iter(lambda: src.read(2**20), b""):
                    digest.update(buf)
                meta["frames_sha256"] = digest.hexdigest()
            meta["prompts_sha256"] = sha(encode(j["prompts"]))
        start = time.perf_counter()
        try:
            result = mod.run(j)
        except Exception as exc:
            import torch

            if isinstance(exc, torch.OutOfMemoryError):
                status = "oom"
            elif "Shared RoPE requires identical" in str(exc):
                status = "guard"
            else:
                raise
            result = {"status": status, "trace": traceback.format_exc()}
        payload = {
            "id": j["id"],
            "versions": meta,
            "elapsed_s": time.perf_counter() - start,
            "protocol": sha(PLAN.read_bytes()),
            "result": result,
        }
        path.write_bytes(encode(payload))


def bundle(group, plan):
    folder = OUT / group
    archive = OUT / f"path_d_{NAMES[group]}.zip"
    files = {"protocol.json": PLAN.read_bytes()}
    for r in plan["jobs"][group] if group != "cpu" else [{"id": "cpu"}]:
        name = r["id"] + ".json"
        data = (folder / name).read_bytes()
        receipt = json.loads(data)
        if (
            receipt["protocol"] not in valid_protocols(group, sha(files["protocol.json"]))
            or receipt["id"] != r["id"]
        ):
            raise ValueError(name)
        files[name] = data
    if group == "cpu":
        for path in folder.glob("*-offsets.json"):
            files[path.name] = path.read_bytes()
    checks = {n: sha(data) for n, data in files.items()}
    if not archive.exists():
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
            for n, data in files.items():
                z.writestr(n, data)
            z.writestr("sha256.json", encode(checks))
    with zipfile.ZipFile(archive) as z:
        # Existing GPU archives may embed the last pre-amendment manifest.
        # Verify the original archive and receipt bytes without replacing it.
        archive_sha = sha(z.read("protocol.json"))
        archive_protocols = valid_protocols(group, checks["protocol.json"])
        if group != "cpu":
            archive_protocols |= PRIOR_PROTOCOLS["g4"]
        if archive_sha not in archive_protocols:
            raise ValueError("Archive protocol mismatch")
        checks["protocol.json"] = archive_sha
        assert json.loads(z.read("sha256.json")) == checks
        assert all(sha(z.read(n)) == digest for n, digest in checks.items())
    return sha(archive.read_bytes())


def main(group="g1"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dev_trace", "prospective_test"])
    parser.add_argument("--worker", type=int)
    parser.add_argument("--approve-dev-sha")
    action = parser.add_mutually_exclusive_group(required=True)
    for opt in ("freeze", "dry-run", "bundle", "execute"):
        action.add_argument("--" + opt, action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O so protocol assertions remain enabled")
    if args.freeze or args.dry_run:
        plan = design()
        validate(plan)
        data = encode(plan)
        if args.freeze:
            if PLAN.exists() and PLAN.read_bytes() != data:
                raise ValueError("Refusing to replace an existing protocol")
            PLAN.write_bytes(data)
            PLAN.with_suffix(".sha256").write_text(sha(data) + "  " + PLAN.name + "\n")
        assert data == PLAN.read_bytes()
    raw = PLAN.read_bytes()
    if sha(raw) != PLAN.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Protocol digest mismatch")
    plan = json.loads(raw)
    for p in FILES.values():
        if sha(p.read_bytes()) != plan["scripts"][p.name]:
            raise ValueError(p.name)
    if args.bundle:
        sums = {f"path_d_{v}.zip": bundle(k, plan) for k, v in NAMES.items()}
        (OUT / "sha256.json").write_bytes(encode(sums))
        print(sums)
    if not args.execute:
        return
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if group == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if group != "g4" and args.mode:
        parser.error("--mode applies only to G4")
    folder = OUT / group
    folder.mkdir(exist_ok=True, parents=True)
    rows = plan["jobs"][group]
    if group == "cpu":
        from part3_30_faketensor_445 import benchmark

        versions = environment(group)
        with (folder / "cpu.json").open("xb") as f:
            result = benchmark(rows, folder)
            f.write(
                encode(
                    {
                        "protocol": sha(raw),
                        "id": "cpu",
                        "versions": versions,
                        "result": result,
                    }
                )
            )
        if result["unsupported"]:
            raise RuntimeError(result["unsupported"])
        return
    if group == "g4" and not args.mode:
        parser.error("G4 requires --mode")

    def dev_hash():
        values = []
        for r in rows:
            if r.get("mode") == "dev_trace":
                data = (folder / (r["id"] + ".json")).read_bytes()
                item = json.loads(data)
                assert item["result"]["status"] == "ok" and item[
                    "protocol"
                ] in valid_protocols(group, sha(raw))
                values.append(sha(data))
        return sha(encode(values))

    if (
        group == "g4"
        and args.mode == "prospective_test"
        and args.approve_dev_sha != dev_hash()
    ):
        raise RuntimeError("Inspect development receipts and supply their digest")
    for idx, j in enumerate(rows):
        if j.get("mode") != args.mode or (
            args.worker is not None and idx != args.worker
        ):
            continue
        target = folder / (j["id"] + ".json")
        if args.worker is not None:
            worker(group, j, target)
            return
        if target.exists():
            assert json.loads(target.read_bytes())["protocol"] in valid_protocols(
                group, sha(raw)
            )
            continue
        (folder / (j["id"] + ".started")).touch(exist_ok=False)
        env = os.environ.copy()
        for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
            env.pop(k, None)
        if j.get("allocator", "default") != "default":
            env["PYTORCH_CUDA_ALLOC_CONF"] = j["allocator"]
        print(group, idx, j["id"], flush=True)
        subprocess.run(
            [sys.executable, str(FILES[group]), *sys.argv[1:], "--worker", str(idx)],
            cwd=ROOT,
            env=env,
            check=True,
        )
    if args.mode == "dev_trace":
        print(
            "STOP. Inspect storage traces before authorizing prospective test:",
            dev_hash(),
        )


if __name__ == "__main__":
    main()
