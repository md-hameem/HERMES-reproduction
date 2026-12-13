"""Reconcile Path B jobs and archive the evidence. No GPU imports."""
import math
import random
from statistics import median
from zipfile import ZipFile, ZIP_DEFLATED

import path_b_common as c
import run_path_b_study as runner

METRICS = ("stream_ttft_ms", "qa_ttft_ms", "answer_ms", "decode_tps", "frames_s", "answers_s")


def ci(values, draws, seed):
    rng = random.Random(seed)
    boots = sorted(median(rng.choices(values, k=len(values))) for _ in range(draws))
    return [median(values), boots[int(.025*draws)], boots[math.ceil(.975*draws)-1]]


def validate_answers(data, job):
    c.require([a["question"] for a in data["answers"]] == list(range(5)), "Question coverage")
    cursor = 0
    for a, (cutoff, _) in zip(data["answers"], job["schedule"], strict=True):
        tokens = a["tokens"]
        c.require(1 <= len(tokens) <= 16 and all(type(t) is int and t >= 0 for t in tokens)
                  and a["choice"] in tuple("ABCDEFGH"), "Invalid answer")
        if job["mode"] != "latency":
            continue
        end = math.ceil(cutoff/2)
        c.require(a["frames"] == end-cursor and 0 < a["qa_ttft_ms"] <= a["stream_ttft_ms"]
                  <= a["answer_ms"] <= data["replay_s"]*1000 and math.isfinite(data["replay_s"]),
                  "Invalid timing")
        cursor = end
        if len(tokens) == 1:
            c.require(a["decode_tps"] is None and a["decode_s"] == 0, "No decode interval")
        else:
            c.require(0 < a["decode_s"] <= a["answer_ms"]/1000
                      and math.isclose(a["decode_tps"], (len(tokens)-1)/a["decode_s"]), "Bad rate")
    if job["mode"] == "latency":
        c.require(sum(a["answer_ms"] for a in data["answers"]) <= 1000*data["replay_s"], "Overlapping answers")
        c.require(math.isclose(data["frames_s"], cursor/data["replay_s"]) and
                  math.isclose(data["answers_s"], 5/data["replay_s"]), "Bad replay rates")
    else:
        c.study.validate_worker(data, job)
        if not job.get("dry", False):
            c.require(data["dtype"] == "torch.float16" and data["vision_backend"] == "sdpa"
                      and data["llm_backend"] == "sdpa", "Unexpected replay path")
            c.require(len(data["tensor_sha256"]) == 64 and
                      data["chunks"][-1][2] == math.ceil(job["schedule"][-1][0]/2), "Incomplete replay")
        if job["mode"] == "attribution":
            for field in ("peak_allocated_MiB", "peak_reserved_MiB"):
                c.require(max(v[field] for v in data["stages"].values()) == data[field], "Stage maximum")


def latency_summary(pairs, plan):
    result = {}
    matches = 0
    for model in plan["models"]:
        for order in ("native", "all"):
            selected = [pairs[model, i] for i, arms in enumerate(plan["orders"], 1) if arms[0] == order]
            c.require(len(selected) == 6, "Missing pairs")
            for pair in selected:
                c.require(list(pair) == [order, "all" if order == "native" else "native"], "Pair order")
                for x, y in zip(pair["native"]["answers"], pair["all"]["answers"], strict=True):
                    c.require(x["tokens"] == y["tokens"] and x["choice"] == y["choice"],
                              f"Latency parity mismatch {model} {order} q{x['question']}")
                    matches += 1
            for group in ("visual", "cached", "replay"):
                summary = {}
                metrics = METRICS[-2:] if group == "replay" else METRICS[:-2]
                for metric in metrics:
                    values = []
                    for pair in selected:
                        if group == "replay":
                            values.append((pair["native"][metric], pair["all"][metric]))
                            continue
                        paired = [(x[metric], y[metric]) for x, y in
                                  zip(pair["native"]["answers"], pair["all"]["answers"])
                                  if (x["frames"] > 0) == (group == "visual")
                                  and x[metric] is not None and y[metric] is not None]
                        if paired:
                            values.append((median(x for x, _ in paired), median(y for _, y in paired),
                                           median(y-x for x, y in paired)))
                    if values:
                        delta = [v[-1] if len(v) == 3 else v[1]-v[0] for v in values]
                        summary[metric] = dict(pairs=len(values), native=median(v[0] for v in values),
                                               all=median(v[1] for v in values),
                                               delta_ci=ci(delta, plan["bootstrap_draws"], plan["seed"]))
                result[f"{model}/{order}-first/{group}"] = summary
    c.require(matches == 120, "Expected 120 matched model-repeat-questions")
    return dict(exact_pairs=matches, orders=result)


def validate(args):
    out = runner.output(args)
    manifest = c.read(out/"manifest.json")
    c.require(manifest["dry"] == args.dry_run and manifest["run_mode"] == args.mode
              and manifest["scripts"] == c.script_hashes() and manifest["calibration"] == c.CAL
              and manifest["plan"] == c.matrix(), "Unrecognized manifest")
    if not args.dry_run:
        hw = manifest["hardware"]
        c.check_device(args.mode, hw["gpu"], hw["total_MiB"])
    memory, pairs, seen = [], {}, set()
    for row in c.jobs(args.mode):
        job = runner.spec(row, manifest, args.root.resolve())
        if row["mode"] == "attribution" and lean["status"] == "OOM":
            continue
        data = runner.load_receipt(out/row["id"], job)
        seen.add(row["id"])
        if data["status"] == "OOM":
            c.require(data["error"] and 0 <= data["peak_allocated_MiB"] <= data["peak_reserved_MiB"]
                      and math.isfinite(data["peak_reserved_MiB"]), "Missing OOM counters")
        else:
            validate_answers(data, job)
        if row["mode"] == "latency":
            pairs.setdefault((row["model"], row["pair"]), {})[row["arm"]] = data
        elif row["mode"] == "lean":
            lean = data
            entry = dict(cell=row["cell"], status=data["status"], predicted=row["predicted_peak_MiB"],
                         predicted_stage=row["predicted_winning_stage"], allocated=data["peak_allocated_MiB"],
                         reserved=data["peak_reserved_MiB"], observed=None, attribution="skipped")
            if data["status"] == "ok":
                err = abs(entry["predicted"]-entry["allocated"])
                pct = 100*err/entry["allocated"]
                entry.update(abs_error=err, pct=pct, within_limits=err <= 300 and pct <= 5)
            memory.append(entry)
        else:
            entry["attribution"] = data["status"]
            if data["status"] == "ok":
                c.study.assert_parity(lean, data)
                entry["observed"] = max(c.m.STAGES, key=lambda k: data["stages"][k]["peak_allocated_MiB"])
                entry["stage_match"] = entry["observed"] == entry["predicted_stage"]
    c.require(seen == {p.parent.name for p in out.glob("*/receipt.json")}, "Unexpected receipts")
    report = dict(memory=memory, dry=args.dry_run, workers=len(seen))
    if args.mode == c.MODES[0]:
        report["latency"] = latency_summary(pairs, manifest["plan"]["B2a"])
    return report


def package(args):
    out = runner.output(args)
    report = validate(args)
    c.write(out/"summary.json", report)
    name = ("mock_" if args.dry_run else "") + "path_b_"+args.mode[:3]+"_run"
    target = out.parent/(name+".zip")
    tmp = target.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.suffix in (".json", ".log"):
                archive.write(path, path.relative_to(out).as_posix())
    with ZipFile(tmp) as archive:
        c.require(archive.testzip() is None and len(set(archive.namelist())) == len(archive.namelist()),
                  "Archive integrity")
    tmp.replace(target)
    receipt = dict(file=target.name, sha256=c.study.sha(target), bytes=target.stat().st_size,
                   calibration=c.CAL, dry=args.dry_run)
    c.write(target.with_suffix(".json"), receipt)
    print("SIMULATED" if args.dry_run else "MEASURED", "validated workers:", report["workers"])
    print("cell | status | predicted | alloc | reserved | predicted -> actual | error MiB | limits")
    for r in report["memory"]:
        print(r["cell"], r["status"], *(round(r[k], 2) for k in ("predicted","allocated","reserved")),
              r["predicted_stage"], "->", r["observed"] or r["attribution"],
              round(r["abs_error"], 2) if "abs_error" in r else "-", r.get("within_limits", "-"))
    if "latency" in report:
        print("Exact pairs:", report["latency"]["exact_pairs"], "native | all | paired delta [95% CI]")
        for key, metrics in report["latency"]["orders"].items():
            print(key, "" if metrics else "n=0")
            for k, v in metrics.items():
                print(k, *(round(y, 3) for y in [v["native"], v["all"], *v["delta_ci"]]))
    print("CRC + SHA-256 PASS", target, receipt["sha256"])


if __name__ == "__main__":
    package(runner.arguments())
