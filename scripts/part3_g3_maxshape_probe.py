"""G3: synthetic full visual chunk and largest reachable incoming tuple, one LM call."""

from time import perf_counter

import path_c_common as pc
import streaming_memory_model as sm


def reference(cell):
    rows = pc.read(pc.ROOT / "results/faketensor_schedule_aware.json")["sweep"]["cells"]
    for r in rows:
        if r["cell"] == cell:
            return r["measured_allocated_mib"]
    rows = pc.read(pc.ROOT / "paper/paper_tcsvt/path_c_numbers_lock.json")[
        "c2_unseen_generalization"
    ]["rows"]
    return next(r["measured_peak_mib"] for r in rows if r["cell"] == cell)


def run(job):
    import math

    import streaming_memory_worker as worker
    import torch

    pc.check_runtime_env("c2")
    from part3_g1_timing_causality import DATA

    job["checkpoint"] = str(pc.model_dir(DATA, "c2", job["model"]))
    model, _ = worker.load_backbone(torch, job)
    m = sm.MODELS[job["model"]]
    cursor = 0
    sizes = []
    for end, _ in job["schedule"]:
        while cursor < math.ceil(end / 2):
            f = min(job["frames"], math.ceil(end / 2) - cursor)
            sizes.append((f, job["prefix"] + min(job["budget"], 196 * cursor)))
            cursor += f
    f, c = max(sizes)
    q = 196 * f
    with torch.inference_mode(), worker.use_fused_sdpa():

        def zeros(*shape):
            return torch.zeros(shape, device="cuda", dtype=model.dtype)

        if job["arm"] == "all":
            model.validate_vision_capture_pre_norm(zeros(1, 16, 3, 384, 384))
        kv = tuple(
            tuple(zeros(1, m.kv_heads, c, m.dim) for _ in range(2))
            for _ in range(m.layers)
        )
        pos = torch.arange(c, c + q, device="cuda").view(1, -1)
        model._set_rotary_required_len(c + q)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        pixels = zeros(1, f, 3, 384, 384)
        x = model.get_video_features(pixels).reshape(1, q, m.hidden)
        output = model.language_model(
            inputs_embeds=x,
            past_key_values=kv,
            position_ids=pos,
            use_cache=True,
            num_logits_to_keep=int(job["arm"] == "all"),
        )
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        assert output.logits.shape[1] == (1 if job["arm"] == "all" else q)
        peak = torch.cuda.max_memory_allocated() / sm.MIB
        ref = reference(job["cell"])
        return {
            "status": "ok",
            "stage": "N/A",
            "frames": f,
            "slots": c,
            "peak_mib": peak,
            "measured_mib": ref,
            "abs_error_mib": abs(peak - ref),
            "gpu_wall_s": elapsed,
        }


if __name__ == "__main__":
    from part3_g1_timing_causality import main

    main("g3")
