"""CPU parity and storage checks for the opt-in Qwen2 rotary table sharing."""

import inspect
import json
import os
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference.llavaov_hermes import LlavaOneVision_Hermes, load_model
from inference.reindex_1d import (
    apply_rotary_delta_to_keys_only,
    compute_cos_sin_for_positions,
    rotary_delta,
)


def rotaries(model):
    return [layer.self_attn.rotary_emb for layer in model.language_model.model.layers]


class SharedRoPETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def model(self, share=False):
        torch.manual_seed(423)
        config = Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=3,
            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32768,
            rope_theta=1000000, attn_implementation="sdpa",
        )
        model = LlavaOneVision_Hermes.__new__(LlavaOneVision_Hermes)
        torch.nn.Module.__init__(model)
        model.language_model = Qwen2ForCausalLM(config).eval()
        frequencies = [r.inv_freq for r in rotaries(model)]
        model.half()
        for rotary, inv_freq in zip(rotaries(model), frequencies, strict=True):
            rotary.inv_freq = inv_freq
        model.share_rope_tables = share
        return model

    def assert_storage(self, model, layers, copies=1):
        rotary = rotaries(model)
        self.assertEqual(len(rotary), layers)
        for name in ("cos_cached", "sin_cached"):
            tensors = [getattr(r, name) for r in rotary]
            # Storage object identity also works on the meta device.
            self.assertEqual(len({t.untyped_storage() for t in tensors}), copies, name)
            if not tensors[0].is_meta:
                self.assertEqual(len({t.data_ptr() for t in tensors}), copies, name)

    def assert_bits(self, lhs, rhs):
        self.assertEqual(lhs.shape, rhs.shape)
        self.assertEqual(lhs.dtype, rhs.dtype)
        self.assertTrue(torch.equal(lhs.contiguous().view(torch.uint8),
                                    rhs.contiguous().view(torch.uint8)))

    def test_default_off_and_moves(self):
        self.assertIs(inspect.signature(load_model).parameters["share_rope_tables"].default, False)
        disabled = self.model()
        disabled._patch_rotary_embeddings()
        self.assert_storage(disabled, 3, copies=3)
        model = self.model(share=True)
        model._patch_rotary_embeddings()
        self.assert_storage(model, 3)
        model.to(device="cpu", dtype=torch.float32)
        self.assert_storage(model, 3)
        self.assertEqual(rotaries(model)[0].cos_cached.dtype, torch.float32)
        model.to(device="cpu", dtype=torch.float16)
        self.assert_storage(model, 3)
        model.to("meta")
        self.assert_storage(model, 3)
        self.assertEqual(rotaries(model)[0].cos_cached.device.type, "meta")

    def test_rejects_incompatible_layers(self):
        for field in ("dim", "base", "dtype", "device", "inv_freq"):
            with self.subTest(field=field):
                model = self.model(share=True)
                rotary = rotaries(model)[-1]
                if field == "dim":
                    rotary.dim += 2
                elif field == "base":
                    rotary.base *= 2
                elif field == "dtype":
                    rotary.float()
                elif field == "device":
                    rotary.to("meta")
                else:
                    rotary.inv_freq = rotary.inv_freq + 1
                with self.assertRaisesRegex(ValueError, "Shared RoPE"):
                    model._patch_rotary_embeddings()
                self.assertEqual(len({id(r) for r in rotaries(model)}), 3)

    @torch.inference_mode()
    def test_gate1_archived_fifo_position_replay(self):
        archive = ROOT / "evidence/archives/streamingbench-gate1-4080-20261206T131226569754Z.zip"
        with ZipFile(archive) as bundle:
            run = json.loads(bundle.read("423/fifo784.json"))
        independent, shared = self.model(), self.model(share=True)
        models = independent, shared
        for model in models:
            model._patch_rotary_embeddings()
        calls = [[], []]
        growth = Counter()
        for arm, model in enumerate(models):
            for rotary in dict.fromkeys(rotaries(model)):
                grow = rotary._set_cos_sin_cache

                def record_growth(*args, arm=arm, grow=grow, **kwargs):
                    growth[arm, kwargs["seq_len"]] += 1
                    grow(*args, **kwargs)
                    if arm == 1:
                        self.assertEqual([r.max_seq_len_cached for r in rotaries(shared)],
                                         [kwargs["seq_len"]] * 3)
                        self.assert_storage(shared, 3)

                rotary._set_cos_sin_cache = record_growth
                rotary.register_forward_hook(
                    lambda module, args, output, arm=arm: calls[arm].append(output)
                )
        caches = [(), ()]
        positions = torch.arange(13)

        def check_tables():
            self.assertEqual(len(calls[0]), len(calls[1]))
            for left, right in zip(*calls):
                for lhs, rhs in zip(left, right):
                    self.assert_bits(lhs, rhs)
            for arm in calls:
                arm.clear()

        def check_kv():
            for left, right in zip(*caches, strict=True):
                for lhs, rhs in zip(left, right, strict=True):
                    self.assert_bits(lhs, rhs)

        def forward(new_positions, ids=None):
            if ids is None:
                ids = new_positions[None] % 32
            outputs = []
            for arm, model in enumerate(models):
                model._set_rotary_required_len(new_positions[-1].item() + 1)
                outputs.append(model.language_model(
                    input_ids=ids, position_ids=new_positions[None],
                    past_key_values=DynamicCache.from_legacy_cache(caches[arm]), use_cache=True,
                ))
                caches[arm] = outputs[-1].past_key_values.to_legacy_cache()
            check_tables()
            check_kv()
            self.assert_bits(outputs[0].logits, outputs[1].logits)
            greedy = [out.logits[:, -1].argmax(dim=-1, keepdim=True) for out in outputs]
            self.assertTrue(torch.equal(*greedy))
            return greedy[0]

        # Lengths of the five sample 423 prompts with the pinned tokenizer.
        # Use tiny-vocabulary IDs and force the full 16 decode steps.
        prompt_lengths = (48, 56, 54, 49, 55)

        def question(index):
            visual_caches = caches[:]
            start = positions[-1].item() + 1
            end = start + prompt_lengths[index]
            greedy = forward(torch.arange(start, end))
            for pos in range(end, end + 16):
                greedy = forward(torch.tensor([pos]), greedy)
            caches[:] = visual_caches

        forward(positions)
        resets = []
        current_question = 0
        for chunk in run["chunks"]:
            if chunk["qa_index"] != current_question:
                question(current_question)
                current_question = chunk["qa_index"]
            start = positions[-1].item() + 1
            stop = start + 196 * (chunk["stop"] - chunk["start"])
            new_positions = torch.arange(start, stop)
            forward(new_positions)
            positions = torch.cat((positions, new_positions))
            keep = torch.cat((torch.arange(13), torch.arange(max(13, len(positions) - 784),
                                                           len(positions))))
            positions = positions[keep]
            for arm in range(len(caches)):
                caches[arm] = tuple((k[:, :, keep], v[:, :, keep]) for k, v in caches[arm])
            self.assertEqual(len(positions), chunk["slots"][0])
            if stop - 1 > 31744:
                resets.append((chunk["stop"], stop - 1))
                compact = torch.arange(len(positions))
                for arm, model in enumerate(models):
                    def tables(ids):
                        return compute_cos_sin_for_positions(
                            model.language_model, len(ids), ids, torch.float16, ids.device,
                        )
                    old_cos, old_sin = tables(positions)
                    new_cos, new_sin = tables(compact)
                    cos, sin = rotary_delta(old_cos, old_sin, new_cos, new_sin)
                    caches[arm] = tuple(
                        (apply_rotary_delta_to_keys_only(k, cos, sin), v) for k, v in caches[arm]
                    )
                positions = compact
            check_tables()
            check_kv()
            self.assert_storage(shared, 3)
        question(current_question)
        self.assertEqual(resets, [(168, 32940), (341, 34704)])
        self.assertEqual(growth, {(0, 32941): 3, (0, 34705): 3, (1, 32941): 1, (1, 34705): 1})
        self.assertEqual([r.max_seq_len_cached for r in rotaries(shared)], [34705] * 3)

    @unittest.skipUnless(os.environ.get("HERMES_ROPE_TEST_MODEL"), "pinned checkpoint path required")
    def test_real_model_load_and_moves(self):
        model, _ = load_model(os.environ["HERMES_ROPE_TEST_MODEL"], device="cpu",
                              kv_size=784, share_rope_tables=True)
        self.assert_storage(model, 24)
        self.assertEqual(rotaries(model)[0].cos_cached.shape, (32768, 64))
        self.assertEqual(rotaries(model)[0].cos_cached.dtype, torch.float16)
        model.to(device="cpu", dtype=torch.float32)
        self.assert_storage(model, 24)
        self.assertEqual(rotaries(model)[0].cos_cached.dtype, torch.float32)
        model.to(device="cpu", dtype=torch.float16)
        self.assert_storage(model, 24)
        model.to("meta")
        self.assert_storage(model, 24)
        self.assertEqual(rotaries(model)[0].cos_cached.device.type, "meta")


if __name__ == "__main__":
    unittest.main()
