"""Verify the Commit 32A result archive and materialize the final GPU evidence."""

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from zipfile import ZipFile

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import part3_g6_final_gpu as g6

ARCHIVE = g6.OUT / g6.ARCHIVE
ARCHIVE_SHA = "4692898a097a72622f1982da8178ee8dd30b904bf54bb545e871cb6fca5f444d"
PROTOCOL_SHA = "ee1f01aac71f37a2a9f6eef4804c75d3ca35334ad931a0284272d68c0998ebe4"
INVENTORY = "streamingbench_2495_prompt_lengths.json"
INVENTORY_SHA = "555b8b05e72f6c58e27bc93c4e313d514909c201992085f38a74129788a22c66"
LOCK = PAPER / "final_gpu_lock.json"
VARIANTS = ("full_4571", "p1_s10")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive_records():
    outer = json.loads((ARCHIVE.parent / "sha256.json").read_bytes())
    require(outer == {ARCHIVE.name: ARCHIVE_SHA} and digest(ARCHIVE.read_bytes()) == ARCHIVE_SHA,
            "Outer archive SHA-256")
    with ZipFile(ARCHIVE) as archive:
        require(archive.testzip() is None, "ZIP CRC")
        manifest = json.loads(archive.read("sha256.json"))
        require(len(manifest) == 63 and len(archive.namelist()) == 64, "ZIP member counts")
        require(set(archive.namelist()) == set(manifest) | {"sha256.json"}, "Manifest coverage")
        files = {name: archive.read(name) for name in manifest}
    require(all(digest(data) == manifest[name] for name, data in files.items()), "Internal SHA-256")
    protocol = files.pop("protocol.json")
    require(digest(protocol) == PROTOCOL_SHA and files.pop("protocol.sha256") == (PROTOCOL_SHA + "\n").encode(),
            "Preregistered protocol SHA-256")
    require(g6.encode(g6.build_plan()) == protocol, "Archived protocol differs from Commit 32A design")
    plan = json.loads(protocol)
    rows = {}
    for module, jobs in plan["jobs"].items():
        rows[module] = []
        for job in jobs:
            name = f"{module}/{job['id']}.json"
            record = json.loads(files.pop(name))
            require((record["id"], record["module"], record["protocol"], record["job_sha256"]) ==
                    (job["id"], module, PROTOCOL_SHA, digest(g6.encode(job))), f"Receipt identity: {name}")
            expected = "4.45.0.dev0" if module in ("m1", "m5") else "4.57.1"
            require(record["versions"]["transformers"] == expected and
                    record["versions"]["torch"] == "2.10.0+cu128", f"Runtime: {name}")
            rows[module].append((job, record["result"]))
    inventory = files.pop(f"m1/{INVENTORY}")
    parity = json.loads(files.pop("m5/parity.json"))
    require(not files, "Unexpected payloads")
    return rows, inventory, parity


def inventory_lock(pair, data):
    job, receipt = pair
    artifact = json.loads(data)
    values = [n for lengths in artifact["lengths_by_clip"].values() for n in lengths]
    stats = (len(values), min(values), statistics.median(values),
             statistics.quantiles(values, n=100, method="inclusive")[94], max(values))
    require(stats == (2495, 42, 61, 114, 160), "Tokenizer distribution")
    require(digest(data) == receipt["sha256"] == INVENTORY_SHA and receipt["artifact"] == INVENTORY,
            "Tokenizer inventory hash")
    require(receipt["status"] == "ok" and
            all(receipt[key] == value for key, value in artifact.items() if key != "lengths_by_clip"),
            "Tokenizer receipt and inventory differ")
    require(artifact["revision"] == job["revision"] and artifact["annotation_sha256"] == job["annotation_sha256"],
            "Tokenizer revision or annotation hash")
    require(all(artifact["lengths_by_clip"][k] == v for k, v in job["archived_lengths"].items()) and
            sum(map(len, job["archived_lengths"].values())) == receipt["verified_matches"] == 175,
            "175 archived prompt comparisons")
    return receipt


def replay_row(job, receipt):
    winner = receipt["winning_stage"]
    stages = {name: row["peak_allocated_MiB"] for name, row in receipt["stages"].items()}
    peak = receipt["lean_peak_allocated_MiB"]
    require(receipt["status"] == "ok" and set(stages) == set(g6.sm.STAGES) and
            stages[winner] == max(stages.values()) == receipt["attributed_peak_allocated_MiB"],
            f"Stage trace: {job['id']}")
    scores = {}
    for variant, modes in job["predictions"].items():
        scores[variant] = {}
        for mode, prediction in modes.items():
            lean_signed = prediction["peak"] - peak
            signed = prediction["peak"] - stages[winner]
            hit = prediction["winner"] == winner
            require(receipt["scores"][variant][mode] == {"hit": hit, "absolute_error_mib": abs(lean_signed)},
                    f"Recomputed score: {job['id']}, {variant}/{mode}")
            scores[variant][mode] = dict(hit=hit, signed_error_mib=signed, absolute_error_mib=abs(signed),
                                         lean_signed_error_mib=lean_signed, lean_absolute_error_mib=abs(lean_signed))
    return dict(**{key: job[key] for key in ("id", "sample", "model", "frames", "budget", "prefix",
                                            "schedule", "image_resolution", "visual_tokens_per_frame", "predictions")},
                winner=winner, lean_peak_mib=peak, attributed_peak_mib=max(stages.values()), stages_mib=stages,
                scores=scores, revision=receipt["revision"], config_sha256=receipt["config_sha256"])


def aggregate(rows, configuration):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in configuration), []).append(row)
    return {
        variant: {mode: {
            "n": len(rows),
            "hits": sum(r["scores"][variant][mode]["hit"] for r in rows),
            "configurations": len(groups),
            "configuration_hits": sum(all(r["scores"][variant][mode]["hit"] for r in group)
                                      for group in groups.values()),
            "medae_mib": statistics.median(r["scores"][variant][mode]["absolute_error_mib"] for r in rows),
            "maxae_mib": max(r["scores"][variant][mode]["absolute_error_mib"] for r in rows),
            "lean_medae_mib": statistics.median(r["scores"][variant][mode]["lean_absolute_error_mib"] for r in rows),
            "lean_maxae_mib": max(r["scores"][variant][mode]["lean_absolute_error_mib"] for r in rows),
        } for mode in ("raw", "cal")} for variant in VARIANTS
    }


def trace_row(job, receipt):
    expected = {"0.5b": (1476, 2467028480), "1b": (1482, 2664734720)}
    operator = receipt["allocator_peak_op"]
    require(receipt["status"] == "ok" and (receipt["q"], receipt["k"]) == (job["q"], job["k"]) and
            (operator["step"], receipt["peak_allocated_bytes"]) == expected[job["model"]] and
            operator["aten_op"] == "aten.scaled_dot_product_attention.default" and
            operator["module_path"] == "text.layers.23.self_attn" and
            not receipt["exact_allocator_peak_observed"] and not receipt["expected_coexistence_verified"],
            "Python operator trace gate")
    keys = ("q", "k", "dtype", "revision", "config_sha256", "peak_allocated_bytes", "exact_allocator_peak_observed",
            "expected_coexistence_verified", "allocator_peak_op", "peak_classes", "attention_classes", "trace_note")
    return dict(id=job["id"], model=job["model"], boundary_bytes=receipt["peak_boundary"]["allocated_bytes"],
                **{key: receipt[key] for key in keys})


def allocator_rows(pairs):
    rows = []
    for job, r in pairs:
        peak = r["peak_allocated_MiB"]
        reserved = r["peak_reserved_MiB"]
        predicted = job["predictions"]["p1_s10"]["cal"]["peak"]
        cap = job["cap_gib"] * 1024
        require(r["status"] in ("ok", "oom") and r["allocator"] == job["allocator"] and
                r["predicted_peak_MiB"] == predicted and r["c_pool"] == job["pool_screen"] and
                r["c_usable"] == g6.screen(predicted, round(cap - r["initial_unavailable_mib"], 2)) and
                r["fraction_applied"] == cap / r["device_total_mib"] and
                math.isclose(r["reserved_to_allocated"], reserved / peak), f"Allocator receipt: {job['id']}")
        rows.append(dict(**{key: job[key] for key in ("id", "model", "budget", "cap_gib", "allocator")},
                         status=r["status"], allocated_mib=peak, reserved_mib=reserved, ratio=reserved / peak,
                         prediction_mib=predicted, signed_error_mib=predicted - peak if r["status"] == "ok" else None,
                         c_pool=r["c_pool"], c_usable=r["c_usable"]))
    rescues, savings = [], []
    for index in range(0, len(rows), 2):
        default, expandable = rows[index:index + 2]
        require(default["allocator"] == "default" and expandable["allocator"] == "expandable_segments:True" and
                (default["model"], default["budget"]) == (expandable["model"], expandable["budget"]),
                "Allocator pairing")
        if default["cap_gib"] == 16:
            require((default["status"], expandable["status"]) == ("oom", "ok"), "Expected 16 GiB rescue")
            rescues.append({"model": expandable["model"], "ratio": expandable["ratio"]})
        else:
            require(default["status"] == expandable["status"] == "ok", "Expected both 24 GiB trials to pass")
            savings.append(dict(model=default["model"], reserved_saving_mib=default["reserved_mib"] -
                                expandable["reserved_mib"]))
    require([r["reserved_saving_mib"] for r in savings] == [4104, 3592], "Reserved savings")
    errors = [abs(r["signed_error_mib"]) for r in rows if r["status"] == "ok"]
    return dict(rows=rows, rescues=rescues, savings=savings, passing_error_range_mib=[min(errors), max(errors)])


def parity_lock(pairs, archived):
    models = {}
    for index in range(0, len(pairs), 2):
        (job, native), (other, all_arm) = pairs[index:index + 2]
        require(job["model"] == other["model"] and (job["arm"], other["arm"]) == ("native", "all") and
                native["status"] == all_arm["status"] == "ok" and
                native["frames_sha256"] == all_arm["frames_sha256"], "M5 pair provenance")
        questions = []
        for a, b in zip(native["answers"], all_arm["answers"], strict=True):
            require(a["question"] == b["question"], "M5 question alignment")
            questions.append(dict(question=a["question"], token_parity=a["tokens"] == b["tokens"],
                                  choice_parity=a["choice"] == b["choice"]))
        require(len(questions) == 5 and all(q["token_parity"] and q["choice_parity"] for q in questions),
                "M5 expected exact parity")
        models[job["model"]] = dict(exact_parity=True, questions=questions)
    require(archived == dict(protocol=PROTOCOL_SHA, exact_parity=True, models=models), "M5 parity sidecar")
    return dict(matches=10, questions=10, **archived)


def hardware(rows):
    keys = ("product_name", "driver_version", "cuda_version", "vbios_version", "pci_device_id",
            "pci_subsystem_id", "product_architecture", "fb_memory_total", "pci_bus_id")
    expected = ("NVIDIA GeForce RTX 4080", "580.105.08", "13.0", "95.03.33.40.5E", "0x270410DE",
                "0x179510DE", "Ada Lovelace", "32760 MiB", "00000000:57:00.0")
    visible, unavailable = 32228.8125, 246.0
    for module in ("m2", "m3", "m4"):
        for job, receipt in rows[module]:
            require(tuple(receipt["gpu_provenance"][key] for key in keys) == expected, f"GPU: {job['id']}")
            if module == "m4":
                require((receipt["device_total_mib"], receipt["initial_unavailable_mib"]) == (visible, unavailable),
                        "M4 visible and initial unavailable bytes")
    return dict(zip(keys, expected), visible_mib=visible, framebuffer_mib=32760,
                framebuffer_gap_mib=32760 - visible, initial_unavailable_mib=unavailable)


def build():
    rows, inventory, parity = archive_records()
    m2 = [replay_row(j, r) for j, r in rows["m2"] if j["kind"] == "replay"]
    m3 = [replay_row(j, r) for j, r in rows["m3"]]
    m2_summary = aggregate(m2, ("model", "budget"))
    m3_summary = aggregate(m3, ("model", "frames", "budget"))
    for summary, variant, mode, expected in (
        (m2_summary, "full_4571", "raw", (28, 214.39, 696.41)),
        (m2_summary, "full_4571", "cal", (28, 172.51, 696.41)),
        (m2_summary, "p1_s10", "raw", (32, 10.72, 28.94)),
        (m2_summary, "p1_s10", "cal", (32, 11.63, 30.76)),
        (m3_summary, "full_4571", "cal", (8, 23.19, 128.25)),
        (m3_summary, "p1_s10", "cal", (12, 13.39, 23.53)),
    ):
        result = summary[variant][mode]
        require((result["hits"], round(result["medae_mib"], 2), round(result["maxae_mib"], 2)) == expected,
                f"Recomputed summary: {variant}/{mode}")
    require(all(r["winner"] == ("vision_tower" if r["budget"] == 4000 else "chunk_prefill") for r in m3),
            "M3 stage handoffs")
    return dict(schema="final_gpu_lock_v1",
                archive=dict(name=ARCHIVE.name, sha256=ARCHIVE_SHA, protocol_sha256=PROTOCOL_SHA, members=64,
                             hashed_payloads=63, result_payloads=61, receipts=59, bad=0),
                hardware=hardware(rows), m1=inventory_lock(rows["m1"][0], inventory),
                metric_reference="MedAE and MaxAE use attributed peaks. Lean scores reproduce the original receipts.",
                m2=dict(rows=m2, metrics=m2_summary,
                        families={family: aggregate([r for r in m2 if (r["model"] in g6.sm.MODELS) == ov],
                                                  ("model", "budget"))
                                  for family, ov in (("onevision", True), ("internvl3", False))},
                        traces=[trace_row(j, r) for j, r in rows["m2"] if j["kind"] == "shape_trace"]),
                m3=dict(rows=m3, metrics=m3_summary), m4=allocator_rows(rows["m4"]),
                m5=parity_lock(rows["m5"], parity)), inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    lock, inventory = build()
    for path, data in ((LOCK, g6.encode(lock)), (PAPER / INVENTORY, inventory)):
        if args.check:
            require(path.read_bytes() == data, f"Drift: {path.name}")
        else:
            g6.atomic_write(path, data)
    print("Final GPU lock verified: 59 receipts, 63 hashed payloads, 64 members, bad=0")


if __name__ == "__main__":
    main()
