"""C1 worker: LLaVA-OneVision under transformers>=4.57 dynamic RoPE (J=0)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import path_c_common as c

SYSTEM_PROMPT = "<|im_start|>system \nYou are a helpful assistant.<|im_end|><|im_start|>user "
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
    peak = round(float(job["dynamic_cal_peak_mib"]) + 0.5, 2)
    stages = (
        {
            k: dict(peak_allocated_MiB=round(float(v) + 0.5, 2), peak_reserved_MiB=round(peak + 80.0, 2))
            for k, v in job["stages_dynamic_cal_mib"].items()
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
        peak_reserved_MiB=round(peak + 80.0, 2),
        rope_mode="dynamic",
        dry=True,
    )


def run_real(job):
    import numpy as np
    import torch
    from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

    from path_c_modern_runtime import (
        ModernStreamingDriver,
        patch_qwen2_causal_mask,
        resolve_vlm_parts,
        run_modern_replay,
    )

    hw = c.check_runtime_env("c1", strict=True)
    logits_flag, capture_flag, _ = c.m.ARMS[job["arm"]]
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        job["checkpoint"],
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to("cuda:0")
    model.eval()
    processor = AutoProcessor.from_pretrained(job["checkpoint"])

    inner, vision_tower, projector, text_model, _ = resolve_vlm_parts(model)
    c.require({p.device for p in model.parameters()} == {torch.device("cuda:0")}, "Expected cuda:0 resident model")
    patch_qwen2_causal_mask(text_model)
    apply_pooling = getattr(inner, "apply_pooling", getattr(model, "apply_pooling", None))
    c.require(apply_pooling is not None, "Missing LlavaOnevision apply_pooling method")

    vision_feature_layer = model.config.vision_feature_layer
    vision_select = model.config.vision_feature_select_strategy

    def encode_chunk(recorder, chunk_frames):
        f_count = len(chunk_frames)
        t_chunk = torch.from_numpy(chunk_frames).permute(0, 3, 1, 2)
        pv = processor.video_processor(t_chunk, return_tensors="pt").pixel_values_videos
        pv = pv.to(device=torch.device("cuda:0"), dtype=torch.float16)
        bsz, frames_n, channels, height, width = pv.shape
        pv_flat = pv.view(bsz * frames_n, channels, height, width)

        def vt_op():
            need_all = not capture_flag and vision_feature_layer != -1
            vt_out = vision_tower(
                pv_flat,
                output_hidden_states=not capture_flag,
                return_dict=True,
            )
            if capture_flag and vision_feature_layer == -1:
                feats = vt_out.last_hidden_state
            else:
                if isinstance(vision_feature_layer, int):
                    feats = vt_out.hidden_states[vision_feature_layer]
                else:
                    feats = torch.cat([vt_out.hidden_states[idx] for idx in vision_feature_layer], dim=-1)
            if vision_select == "default":
                feats = feats[:, 1:]
            return feats

        selected = recorder.call("vision_tower", vt_op)

        def proj_op():
            projected = projector(selected)
            pooled = apply_pooling(projected)
            return pooled.reshape(bsz, frames_n * pooled.shape[1], -1)

        return recorder.call("projector_pool", proj_op)

    def gate_fn(first_chunk_np):
        t_chunk = torch.from_numpy(first_chunk_np).permute(0, 3, 1, 2)
        pv = processor.video_processor(t_chunk, return_tensors="pt").pixel_values_videos
        pv = pv.to(device=torch.device("cuda:0"), dtype=torch.float16)
        bsz, frames_n, channels, height, width = pv.shape
        out = vision_tower(
            pv.view(bsz * frames_n, channels, height, width),
            output_hidden_states=False,
            return_dict=True,
        )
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
