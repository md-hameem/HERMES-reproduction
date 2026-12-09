"""CPU regression checks for the opt-in SigLIP encoder-output capture."""

import inspect
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import LlavaOnevisionConfig, LlavaOnevisionForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference.llavaov_hermes import LlavaOneVision_Hermes, load_model


class VisionCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def model(self, capture, backend="eager"):
        torch.manual_seed(2024)
        config = LlavaOnevisionConfig(
            vision_config=dict(model_type="siglip_vision_model", image_size=20, patch_size=4,
                               hidden_size=32, intermediate_size=64, num_attention_heads=4,
                               num_hidden_layers=2, vision_use_head=False),
            text_config=dict(model_type="qwen2", vocab_size=32, hidden_size=24, intermediate_size=48,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=64),
            vision_feature_layer=-1, vision_feature_select_strategy="full",
            attn_implementation=backend,
        )
        base = LlavaOnevisionForConditionalGeneration(config).eval()
        model = LlavaOneVision_Hermes.__new__(LlavaOneVision_Hermes)
        model.__dict__ = base.__dict__.copy()
        model.vision_capture_pre_norm = capture
        model._vision_capture_pre_norm_validated = False
        return model

    @torch.inference_mode()
    def test_flag_off_keeps_full_hidden_state_forward(self):
        self.assertIs(inspect.signature(load_model).parameters["vision_capture_pre_norm"].default, False)
        model = self.model(False)
        x = torch.randn(1, 16, 3, 20, 20)
        selected = model.vision_tower(x.flatten(0, 1), output_hidden_states=True).hidden_states[-1]
        expected = model.apply_pooling(model.multi_modal_projector(selected)).reshape(1, 16*9, 24)
        with patch.object(model.vision_tower, "forward", wraps=model.vision_tower.forward) as forward:
            actual = model.get_video_features(x)
        self.assertTrue(torch.equal(actual, expected))
        forward.assert_called_once()
        self.assertEqual(forward.call_args.kwargs, dict(output_hidden_states=True))
        self.assertFalse(model._vision_capture_pre_norm_validated)

    @torch.inference_mode()
    def test_first_full_chunk_validates_and_later_calls_capture(self):
        for backend in ("eager", "sdpa"):
            with self.subTest(backend=backend):
                model = self.model(True, backend).half()
                tower = model.vision_tower
                hooks = tuple(tower.vision_model.encoder._forward_hooks)
                self.assertEqual(tower.config._attn_implementation, backend)
                x = torch.randn(1, 16, 3, 20, 20, dtype=torch.float16)
                with patch.object(tower, "forward", wraps=tower.forward) as forward:
                    model.get_video_features(x[:, :2])
                    self.assertFalse(model._vision_capture_pre_norm_validated)
                    guarded = model.get_video_features(x)
                    self.assertTrue(model._vision_capture_pre_norm_validated)
                    optimized = model.get_video_features(x)
                self.assertEqual([c.kwargs["output_hidden_states"] for c in forward.call_args_list],
                                 [True, True, False, False])
                self.assertTrue(torch.equal(guarded.contiguous().view(torch.uint8),
                                            optimized.contiguous().view(torch.uint8)))
                self.assertEqual(tuple(tower.vision_model.encoder._forward_hooks), hooks)

    def test_guard_rejects_unsupported_and_nonidentical_outputs(self):
        model = self.model(True)
        x = torch.randn(1, 16, 3, 20, 20)
        model.config.vision_feature_layer = -2
        with self.assertRaisesRegex(ValueError, "final SigLIP"):
            model.validate_vision_capture_pre_norm(x)
        model.config.vision_feature_layer = -1
        with patch.object(model, "_capture_vision_pre_norm", return_value=torch.zeros(16, 25, 32)):
            with self.assertRaisesRegex(RuntimeError, "bit-exact.*pre-norm"):
                model.validate_vision_capture_pre_norm(x)
        self.assertFalse(model._vision_capture_pre_norm_validated)

    def test_capture_removes_hook_on_forward_exception(self):
        model = self.model(True)
        encoder = model.vision_tower.vision_model.encoder
        hooks = tuple(encoder._forward_hooks)
        with patch.object(encoder, "forward", side_effect=RuntimeError("test failure")):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                model._capture_vision_pre_norm(torch.randn(16, 3, 20, 20))
        self.assertEqual(tuple(encoder._forward_hooks), hooks)


if __name__ == "__main__":
    unittest.main()
