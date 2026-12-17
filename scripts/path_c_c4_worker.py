"""C4 worker: InternVL3-hf (1B/8B) native FIFO streaming under transformers>=4.57."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import path_c_common as c

SYSTEM_PROMPT = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
MIB = 1 << 20


def mock(job):
    rows, prev, chunks = [], 0, []
    for i, (cutoff, _) in enumerate(job["schedule"]):
        end = math.ceil(cutoff / 2)
        rows.append(dict(question=i, tokens=[32, 8], choice="A"))
        while prev < end:
            stop = min(prev + job["frames"], end)
            chunks.append([i, prev, stop, [min(stop, job["prefix"] + job["budget"])],
                           [min(stop, job["prefix"] + job["budget"])], [stop - 1], [stop - 1]])
            prev = stop
    peak = round(float(job["raw_peak_mib"]) + 12.0, 2)
    stages = (
        {
            k: dict(peak_allocated_MiB=round(float(v) + 12.0, 2), peak_reserved_MiB=round(peak + 90.0, 2))
            for k, v in job["stages_raw_mib"].items()
        }
        if job["mode"] == "attribution"
        else {}
    )
    return dict(
        status="ok",
        answers=rows,
        chunks=chunks,
        tensor_sha256="0" * 64,
        stages=stages,
        peak_allocated_MiB=peak,
        peak_reserved_MiB=round(peak + 90.0, 2),
        rope_mode="dynamic",
        dry=True,
    )


def run_real(job):
    import numpy as np
    import torch
    from transformers import AutoProcessor, InternVLForConditionalGeneration

    from path_c_modern_runtime import (
        ModernStreamingDriver,
        patch_qwen2_causal_mask,
        resolve_vlm_parts,
        run_modern_replay,
    )

    hw = c.check_runtime_env("c4", strict=True)
    logits_flag, _, _ = c.m.ARMS[job["arm"]]
    model = InternVLForConditionalGeneration.from_pretrained(
        job["checkpoint"],
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to("cuda:0")
    model.eval()
    processor = AutoProcessor.from_pretrained(job["checkpoint"])

    inner, vision_tower, projector, text_model, _ = resolve_vlm_parts(model)
    c.require({p.device for p in model.parameters()} == {torch.device("cuda:0")}, "Expected cuda:0 resident model")
    uniq_params = {t.untyped_storage()._cdata: t.untyped_storage().nbytes() for t in list(model.parameters()) + list(model.buffers())}
    deduped_param_bytes = sum(uniq_params.values())
    patch_qwen2_causal_mask(text_model)
    pixel_shuffle = getattr(inner, "pixel_shuffle", getattr(model, "pixel_shuffle", None))
    c.require(pixel_shuffle is not None, "Missing InternVL pixel_shuffle")
    downsample_ratio = float(model.config.downsample_ratio)
    select_strategy = model.config.vision_feature_select_strategy

    def _preprocess(chunk_frames):
        imgs = [chunk_frames[i] for i in range(len(chunk_frames))]
        batch = processor.image_processor(images=imgs, crop_to_patches=False, return_tensors="pt")
        return batch["pixel_values"].to(device=torch.device("cuda:0"), dtype=torch.bfloat16)

    def encode_chunk(recorder, chunk_frames):
        pv = _preprocess(chunk_frames)
        f_count = int(pv.shape[0])

        def vt_op():
            out = vision_tower(pixel_values=pv, return_dict=True)
            vf = out.last_hidden_state
            if select_strategy == "default":
                vf = vf[:, 1:, :]
            return vf

        selected = recorder.call("vision_tower", vt_op)

        def proj_op():
            feat_size = int(selected.shape[1] ** 0.5)
            vf = selected.reshape(f_count, feat_size, feat_size, -1)
            vf = pixel_shuffle(vf, scale_factor=downsample_ratio)
            vf = vf.reshape(f_count, -1, vf.shape[-1])
            vf = projector(vf)
            return vf.reshape(1, f_count * vf.shape[1], -1)

        return recorder.call("projector_pool", proj_op)

    def gate_fn(first_chunk_np):
        pv = _preprocess(first_chunk_np)
        out = vision_tower(pixel_values=pv, return_dict=True)
        return out.last_hidden_state.float().cpu().numpy().tobytes()

    driver = ModernStreamingDriver(
        torch,
        model,
        processor,
        kv_size=job["budget"],
        limit_logits=logits_flag,
        system_prompt=SYSTEM_PROMPT,
        embed_chunk_fn=encode_chunk,
    )
    frames = np.load(job["frames_path"], mmap_mode="r", allow_pickle=False)
    try:
        with torch.inference_mode():
            out = run_modern_replay(torch, driver, frames, job, gate_fn)
        out["hardware"] = dict(hw, gpu=torch.cuda.get_device_name(0))
        out["gpu_provenance"] = c.gpu_provenance()
        out["repo"] = job["repo"]
        out["deduped_param_bytes"] = deduped_param_bytes
        return out
    except torch.OutOfMemoryError as exc:
        torch.cuda.synchronize()
        return dict(
            status="oom",
            error=str(exc),
            peak_allocated_MiB=torch.cuda.max_memory_allocated() / MIB,
            peak_reserved_MiB=torch.cuda.max_memory_reserved() / MIB,
            hardware=dict(hw, gpu=torch.cuda.get_device_name(0)),
            gpu_provenance=c.gpu_provenance(),
            dry=False,
        )


def main():
    source, target = map(Path, sys.argv[1:])
    job = c.read(source)
    result = mock(job) if job.get("dry", False) else run_real(job)
    c.write(target, dict(result, id=job["id"], cell=job["cell"], mode=job["mode"], job_sha=c.fingerprint(job)))


if __name__ == "__main__":
    main()
