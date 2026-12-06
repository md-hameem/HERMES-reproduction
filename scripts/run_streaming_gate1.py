"""Run the revised Gate 1 on the preselected StreamingBench cohort."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from functools import wraps
from pathlib import Path
from statistics import median
from urllib.parse import quote
from zipfile import BadZipFile, ZipFile

from analyze_streamingbench_pairs import exact_mcnemar
from autodl_failure_pilot import HTTPRangeFile, RangeUnsupported, atomic_json, extract_members
from build_failure_pilot import load_predictions
import profile_streaming_gate0 as gate

ARMS = {"fifo4k": ("fifo", 4000), "fifo784": ("fifo", 784), "hermes784": ("hermes", 784)}
COHORT_SHA = "51514d3e7d20ed4c062c05dea5f4e3d65e30908fc7028f6f3968e93b09cbbe7e"
MODEL_REV = "74dd0bf867a4cda7950c17663794267c60cf4b40"
ANNOTATION_LF_SHA = "6a2969953e11db44f5f8584d0d9fd3ec47c41dacf63807ef0003ccf446869f73"


def load_cohort(path):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != COHORT_SHA:
        raise ValueError("Frozen cohort checksum differs")
    manifest = json.loads(payload)
    annotation_path = gate.ROOT / "data/streamingbench/streamingbench_realtime.json"
    # The frozen manifest records the Windows CRLF copy. Use the pinned Git LF
    # blob as the portable reference while keeping the manifest byte-for-byte.
    annotation_bytes = annotation_path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(annotation_bytes).hexdigest() != ANNOTATION_LF_SHA:
        raise ValueError("StreamingBench annotation checksum differs after newline normalization")
    if gate.sha256(gate.ARCHIVE) != manifest["archive_sha256"]:
        raise ValueError("Benchmark evidence ZIP checksum differs")
    annotations = json.loads(annotation_bytes)
    by_sample = {gate.sample_id(v): v for v in annotations}
    clips = []
    with ZipFile(gate.ARCHIVE) as archive:
        raw = archive.read("exports/full_fifo_4000_predictions.csv")
        if hashlib.sha256(raw).hexdigest() != manifest["archived_fifo4k_prediction_sha256"]:
            raise ValueError("Archived reference checksum differs")
        reference = load_predictions(raw, annotations)
    for case in manifest["cases"]:
        video = by_sample[case["sample_id"]]
        q = video["conversations"][case["qa_index"]]
        archived = reference[str(video["video_id"]), case["qa_index"]]
        if (video["video_id"] != case["video_id"]
                or Path(video["video_path"]).name != case["filename"]
                or len(video["conversations"]) != case["replay_questions"]
                or q["end_time"] != case["end_time_s"] or q["end_time"] <= 40
                or q["required_ability"].casefold() != case["required_ability"]
                or q["choices"].count(q["answer"]) != 1
                or archived["correct_choice"] != case["gold_choice"]
                or archived["pred_choice"] != case["archived_fifo4k_choice"]
                or archived["correct"] != case["archived_fifo4k_correct"]):
            raise ValueError(f"Frozen case identity differs: {case['case_id']}")
        clips.append(dict(video, **case))
    if len(clips) != 60 or len({c["video_id"] for c in clips}) != 60:
        raise ValueError("Incorrect cohort coverage")
    if sum(c["replay_questions"] for c in clips) != 302:
        raise ValueError("Incorrect full replay coverage")
    cells = Counter((c["required_ability"],c["timestamp_bucket"]) for c in clips)
    if len(cells) != 6 or set(cells.values()) != {10}:
        raise ValueError("Incorrect cohort balance")
    return clips


def media_valid(directory, clip):
    path = directory / clip["filename"]
    return (path.is_file() and path.stat().st_size == clip["asset"]["bytes"]
            and gate.sha256(path) == clip["asset"]["sha256"])


def fetch_media(directory, clips):
    import requests

    pending = defaultdict(list)
    for clip in clips:
        if not media_valid(directory, clip):
            pending[clip["shard_archive"]].append(clip)
    directory.mkdir(parents=True, exist_ok=True)
    needed = sum(c["asset"]["bytes"] for group in pending.values() for c in group)
    if shutil.disk_usage(directory).free < needed:
        raise OSError(f"Insufficient data disk space for {needed:,} bytes of selected media")
    with requests.Session() as session:
        for shard, group in pending.items():
            for endpoint in ("https://hf-mirror.com", "https://huggingface.co"):
                url = f"{endpoint}/datasets/mjuicem/StreamingBench/resolve/main/{quote(shard)}?download=true"
                try:
                    with session.get(url, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"},
                                     stream=True, timeout=(30, 120)) as response:
                        size = re.fullmatch(r"bytes 0-0/(\d+)", response.headers.get("Content-Range", ""))
                        if response.status_code != 206 or size is None:
                            raise RangeUnsupported("Shard did not return a one-byte range")
                    with HTTPRangeFile(url, int(size[1]), session) as reader, ZipFile(reader) as source:
                        for clip in group:
                            if media_valid(directory, clip):
                                continue
                            extract_members(source, [clip], directory)
                            if not media_valid(directory, clip):
                                raise ValueError(f"Media checksum differs: {clip['filename']}")
                    break
                except (OSError, ValueError, KeyError, BadZipFile, RangeUnsupported, requests.RequestException) as exc:
                    if endpoint == "https://huggingface.co":
                        raise
                    print(f"Retrying {shard} on official endpoint: {exc}", flush=True)


def limit_visual_logits(model):
    forward = model.language_model.forward
    encode = model.encode_video_chunk
    widths = []
    in_visual = False

    @wraps(encode)
    def visual(*args, **kwargs):
        nonlocal in_visual
        previous, in_visual = in_visual, True
        try:
            return encode(*args, **kwargs)
        finally:
            in_visual = previous

    @wraps(forward)
    def lm(*args, **kwargs):
        if not in_visual:
            return forward(*args, **kwargs)
        kwargs["num_logits_to_keep"] = 1
        result = forward(*args, **kwargs)
        rows = int(result.logits.shape[-2])
        if rows != 1:
            raise ValueError("Visual logits limit did not take effect")
        widths.append(int(kwargs["inputs_embeds"].shape[1]))
        return result

    model.encode_video_chunk = visual
    model.language_model.forward = lm
    return widths


def replay(args, clip):
    import numpy as np
    import torch
    from inference.llavaov_hermes import load_model
    from video_qa.hermes_vqa import HermesVQA

    gpu = torch.cuda.get_device_name(0)
    if (not gpu.endswith("RTX 4080 SUPER") or torch.__version__ != "2.10.0+cu128"
            or torch.version.cuda != "12.8"):
        raise ValueError("Unexpected GPU or Torch/CUDA runtime")
    method, budget = ARMS[args.arm]
    random.seed(2024)
    np.random.seed(2024)
    torch.manual_seed(2024)
    model, processor = load_model(model_path=str(args.model), kv_size=budget, streaming=True, sample_fps=.5)
    if model.dtype != torch.float16 or {p.device for p in model.parameters()} != {torch.device("cuda:0")}:
        raise ValueError("Expected FP16 model on one GPU")
    if method == "fifo":
        gate.install_fifo(model, torch)
    widths = limit_visual_logits(model)
    frames = np.load(args.frames, mmap_mode="r", allow_pickle=False)
    analyzer = HermesVQA([clip], str(args.output), .5, model, processor)
    started = None
    first = None

    def first_token(token):
        nonlocal first
        if started is not None:
            torch.cuda.synchronize()
            first = time.perf_counter() - started

    gate.instrument_answer(model, first_token)

    def encode(start, stop):
        model.encode_video_chunk(torch.from_numpy(frames[start:stop].copy()))
        model.predict_and_compress()

    def answer(q):
        options = q["choices"]
        gold = "ABCDEFGH"[options.index(q["answer"])]
        return analyzer.video_close_qa(q["question"], options, gold)

    rows, chunks = [], []
    with torch.inference_mode():
        model.clear_cache()
        model.encode_init_prompt()
        encode(0, min(16,len(frames)))
        answer(clip["conversations"][0])
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        widths.clear()
        model.clear_cache()
        torch.cuda.reset_peak_memory_stats()
        model.encode_init_prompt()
        if model.visual_start_idx != 13:
            raise ValueError("Unexpected prompt length")
        torch.cuda.synchronize()
        cursor = 0
        for i, q in enumerate(clip["conversations"]):
            stop = math.ceil(q["end_time"]*.5)
            if not cursor <= stop <= len(frames):
                raise ValueError("Question cutoff outside staged frames")
            first = None
            started = time.perf_counter()
            while cursor < stop:
                end = min(cursor+16,stop)
                encode(cursor,end)
                slots = [int(k.shape[2]) for k,_ in model.kv_cache]
                if not slots or max(slots) > 13+budget:
                    raise ValueError(f"Physical KV budget exceeded: {slots}")
                chunks.append(dict(qa_index=i,start=cursor,stop=end,slots=slots))
                cursor = end
            result = answer(q)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-started
            if first is None or not 0 <= first <= elapsed:
                raise ValueError("Missing synchronized first-token timestamp")
            rows.append(dict(qa_index=i,choice=result["pred_choice"],correct=int(result["acc"]),
                             answer=result["pred_answer"],ttft_s=first,answer_s=elapsed))
    return dict(arm=args.arm,sample_id=clip["sample_id"],video_id=clip["video_id"],
                gpu=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,dtype=str(model.dtype),
                rows=rows,chunks=chunks,visual_token_widths=widths,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def validate_result(result, clip, arm):
    if (result["arm"],result["sample_id"],result["video_id"]) != (arm,clip["sample_id"],clip["video_id"]):
        raise ValueError("Incorrect result identity")
    if (result["gpu"],result["torch"],result["cuda"],result["dtype"]) != (
            "NVIDIA GeForce RTX 4080 SUPER","2.10.0+cu128","12.8","torch.float16"):
        raise ValueError("Incorrect GPU result provenance")
    expected = []
    cursor = 0
    for i,(row,q) in enumerate(zip(result["rows"],clip["conversations"],strict=True)):
        gold = "ABCDEFGH"[q["choices"].index(q["answer"])]
        if (row["qa_index"] != i or row["correct"] != int(row["choice"]==gold)
                or not 0 <= row["ttft_s"] <= row["answer_s"] < math.inf):
            raise ValueError("Invalid answer result")
        stop = math.ceil(q["end_time"]*.5)
        expected.extend((i,start,min(start+16,stop)) for start in range(cursor,stop,16))
        cursor = stop
    chunks = result["chunks"]
    if [(c["qa_index"],c["start"],c["stop"]) for c in chunks] != expected:
        raise ValueError("Chunk schedule differs from canonical cutoffs")
    if result["visual_token_widths"] != [(stop-start)*196 for _,start,stop in expected]:
        raise ValueError("Incorrect visual token schedule")
    budget=ARMS[arm][1]
    for c in chunks:
        if not c["slots"] or any(s != 13+min(budget,c["stop"]*196) for s in c["slots"]):
            raise ValueError("Incorrect per-layer physical KV lengths")
    if not 0 < result["peak_allocated_mib"] <= result["peak_reserved_mib"] < math.inf:
        raise ValueError("Invalid peak memory counters")


def report(clips, output):
    focal = []
    for clip in clips:
        row = {k:clip[k] for k in ("sample_id","video_id","qa_index","required_ability","task","end_time_s",
                                  "gold_choice","archived_fifo4k_choice","archived_fifo4k_correct")}
        for arm in ARMS:
            result=json.loads((output/str(clip["sample_id"])/f"{arm}.json").read_bytes())
            validate_result(result,clip,arm)
            q=result["rows"][clip["qa_index"]]
            for k in ("choice","correct","ttft_s","answer_s"):
                row[f"{arm}_{k}"]=q[k]
            for k in ("peak_allocated_mib","peak_reserved_mib"):
                row[f"{arm}_{k}"]=result[k]
        focal.append(row)
    summary = {}
    for ability in ("episodic memory","working memory"):
        group=[r for r in focal if r["required_ability"]==ability]
        comparisons={}
        for arm, reference in (("fifo784","fifo4k"),("hermes784","fifo4k"),("hermes784","fifo784")):
            pairs=[(r[f"{arm}_correct"],r[f"{reference}_correct"]) for r in group]
            wins,losses=sum(a>b for a,b in pairs),sum(a<b for a,b in pairs)
            rng=random.Random(2024)
            differences=[a-b for a,b in pairs]
            boot=sorted(100*sum(rng.choices(differences,k=len(group)))/len(group) for _ in range(10000))
            comparisons[f"{arm}_minus_{reference}"]=dict(
                wins=wins,losses=losses,delta_pp=100*(wins-losses)/len(group),
                paired_bootstrap_95_pp=[boot[249],boot[9749]],mcnemar_p=exact_mcnemar(wins,losses),
                median_paired_ttft_ms=median(1000*(r[f"{arm}_ttft_s"]-r[f"{reference}_ttft_s"]) for r in group),
                median_paired_answer_ms=median(1000*(r[f"{arm}_answer_s"]-r[f"{reference}_answer_s"]) for r in group),
                median_paired_peak_allocated_mib=median(r[f"{arm}_peak_allocated_mib"]-r[f"{reference}_peak_allocated_mib"] for r in group),
                median_paired_peak_reserved_mib=median(r[f"{arm}_peak_reserved_mib"]-r[f"{reference}_peak_reserved_mib"] for r in group))
        summary[ability]=dict(questions=len(group),correct={a:sum(r[f"{a}_correct"] for r in group) for a in ARMS},
            archived_fifo4k_correct=sum(r["archived_fifo4k_correct"] for r in group),
            archived_fifo4k_choice_drift=sum(r["archived_fifo4k_choice"]!=r["fifo4k_choice"] for r in group),
            comparisons=comparisons)
    with (output/"focal_predictions.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(focal[0]))
        writer.writeheader()
        writer.writerows(focal)
    atomic_json(output/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


def run_all(args, clips):
    if args.model.name!=MODEL_REV or not (args.model/"model.safetensors").is_file():
        raise ValueError("Pinned model snapshot is required")
    config=args.model/"config.json"
    if gate.sha256(config)!="839a4fba0bd6949f0db22d4f840935cb0318f6ac28b29c9ce1a5b15735a4a740":
        raise ValueError("Pinned model configuration differs")
    args.output.mkdir(parents=True,exist_ok=True)
    args.scratch.mkdir(parents=True,exist_ok=True)
    session=json.loads(args.preflight.read_bytes())
    provenance=dict(cohort_sha256=COHORT_SHA,worker_sha256=gate.sha256(Path(__file__)),
                    runner_commit="0caa1c14c3e49ab74989ee3adbcd67980d5c1953",
                    model_revision=MODEL_REV,visual_logits_rows=1,session=session)
    marker=args.output/"protocol.json"
    if marker.is_file() and json.loads(marker.read_bytes())!=provenance:
        raise ValueError("Refusing resume with changed experiment provenance")
    atomic_json(marker,provenance)
    fetch_media(args.media,clips)
    arm_names=list(ARMS)
    for i,clip in enumerate(clips):
        sample=clip["sample_id"]
        folder=args.output/str(sample)
        folder.mkdir(exist_ok=True)
        order=arm_names[i%3:]+arm_names[:i%3]
        missing=[]
        for arm in order:
            path=folder/f"{arm}.json"
            if path.is_file():
                validate_result(json.loads(path.read_bytes()),clip,arm)
            else:
                missing.append(arm)
        if not missing:
            continue
        print(f"Clip {i+1}/60, sample {sample}, pending {missing}",flush=True)
        with tempfile.TemporaryDirectory(dir=args.scratch,prefix=f"gate1-{sample}-") as temp:
            staged=Path(temp)
            stage_clip(args.media/clip["filename"],staged,clip["conversations"][-1]["end_time"])
            for arm in missing:
                command=[sys.executable,"-u","-B",__file__,"--cohort",str(args.cohort),
                         "--arm",arm,"--sample",str(sample),"--output",str(folder),
                         "--model",str(args.model),"--frames",str(staged/"frames.npy")]
                with (folder/f"{arm}.log").open("a",encoding="utf-8") as log:
                    cp=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,
                                      env=dict(os.environ,HF_HUB_OFFLINE="1"))
                if cp.returncode:
                    raise RuntimeError(f"Worker failed; inspect {folder}/{arm}.log. Resume uses validated checkpoints.")
    report(clips,args.output)


def stage_clip(media, target, last_question_s):
    import numpy as np
    from decord import VideoReader

    reader=VideoReader(str(media),num_threads=1)
    stride=int(round(reader.get_avg_fps())/.5)
    count=math.ceil(last_question_s*.5)
    indexes=[i*stride for i in range(count)]
    if indexes[-1]>=len(reader):
        raise ValueError("Media is shorter than the final question cutoff")
    first = reader.get_batch(indexes[:32]).asnumpy()
    staged = np.lib.format.open_memmap(target / "frames.npy", mode="w+", dtype=first.dtype,
                                       shape=(count, *first.shape[1:]))
    staged[:len(first)] = first
    for start in range(len(first), count, 32):
        group = indexes[start:start+32]
        staged[start:start+len(group)] = reader.get_batch(group).asnumpy()
    staged.flush()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort",type=Path,required=True)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--sample",type=int)
    for k in ("model","output","media","scratch","frames","preflight"):
        parser.add_argument("--"+k,type=Path)
    args=parser.parse_args()
    clips=load_cohort(args.cohort)
    if args.check:
        print(f"Gate 1 CPU preflight PASS: {len(clips)} clips, 302 replay questions, 60 focal questions")
    elif args.arm:
        clip=next(c for c in clips if c["sample_id"]==args.sample)
        result=replay(args,clip)
        validate_result(result,clip,args.arm)
        atomic_json(args.output/f"{args.arm}.json",result)
    else:
        run_all(args,clips)


if __name__=="__main__":
    main()
