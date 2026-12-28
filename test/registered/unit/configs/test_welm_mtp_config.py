import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from transformers import PretrainedConfig

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.configs import model_config
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _checkpoint():
    config = PretrainedConfig(
        architectures=["WeLMV4MoeForCausalLM"],
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=4,
        num_hidden_layers=2,
        num_nextn_predict_layers=1,
        max_position_embeddings=1048576,
        vocab_size=155648,
        oe_grams=[2, 2, 3, 3],
        oe_vocab_sizes=[128] * 4,
        enable_attn_sink_layerwise=[False, False, True],
        sliding_window_size_layerwise=[-1, 512, 512],
    )
    config.model_type = "welmv4_moe"
    return config


def _nextn_args():
    args = ServerArgs(model_path="dummy")
    args.device = "npu"
    args.model_path = "test/welm"
    args.revision = "target"
    args.speculative_algorithm = "NEXTN"
    args._model_config = SimpleNamespace(hf_config=_checkpoint())
    return args


class TestWelmMTPConfig(CustomTestCase):
    def test_draft_uses_last_window_and_local_kv_slot(self):
        with (
            tempfile.TemporaryDirectory() as path,
            patch.object(model_config, "get_config", return_value=_checkpoint()),
            patch.object(model_config, "get_generation_config", return_value=None),
        ):
            draft = model_config.ModelConfig(
                path, is_draft_model=True, speculative_algorithm="EAGLE"
            )
            target = model_config.ModelConfig(path)

        self.assertEqual(target.hf_config.architectures, ["WeLMV4MoeForCausalLM"])
        self.assertEqual(target.num_hidden_layers, 2)
        self.assertEqual(target.swa_attention_layer_ids, [1])
        self.assertEqual(target.full_attention_layer_ids, [0])
        self.assertFalse(target.has_attention_sinks)
        self.assertEqual(draft.hf_config.architectures, ["WeLMV4MoeForCausalLMNextN"])
        self.assertEqual(draft.hf_config.num_target_hidden_layers, 2)
        self.assertEqual(draft.num_hidden_layers, 1)
        self.assertEqual(draft.swa_attention_layer_ids, [0])
        self.assertEqual(draft.full_attention_layer_ids, [])
        self.assertTrue(draft.has_attention_sinks)
        self.assertTrue(draft.use_ngram_embedding)
        self.assertEqual(draft.ngram_embedding_n, 3)

    def test_nextn_uses_bundled_draft_and_linear_chain(self):
        for steps, expected_steps in ((None, 3), (2, 2)):
            with self.subTest(steps=steps):
                args = _nextn_args()
                args.speculative_num_steps = steps
                handle_speculative_decoding(args)
                for field, expected in (
                    ("algorithm", "EAGLE"),
                    ("draft_model_path", args.model_path),
                    ("draft_model_revision", args.revision),
                    ("eagle_topk", 1),
                    ("num_steps", expected_steps),
                    ("num_draft_tokens", expected_steps + 1),
                ):
                    self.assertEqual(
                        resolution_result(args, "speculative_" + field), expected
                    )

    def test_linear_width_uses_eagle_resolution(self):
        args = _nextn_args()
        args.speculative_num_steps = 2
        args.speculative_num_draft_tokens = 4
        handle_speculative_decoding(args)
        self.assertEqual(resolution_result(args, "speculative_num_draft_tokens"), 3)

    def test_draft_shares_checkpoint_and_vocabulary(self):
        args = _nextn_args()
        args.speculative_draft_model_path = "other"
        with (
            patch("sglang.srt.hf_transformers.get_config", return_value=_checkpoint()),
            self.assertRaisesRegex(ValueError, "model-path"),
        ):
            handle_speculative_decoding(args)
        args = _nextn_args()
        args.speculative_token_map = "other"
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            handle_speculative_decoding(args)

    def test_reject_tree_drafting(self):
        args = _nextn_args()
        args.speculative_eagle_topk = 2
        with self.assertRaisesRegex(ValueError, "speculative-eagle-topk 1"):
            handle_speculative_decoding(args)

    def test_draft_can_skip_forced_prefill_graph(self):
        from sglang.srt.model_executor.model_runner_components import cuda_graph_setup

        runner = SimpleNamespace(
            device="npu",
            is_draft_worker=True,
            model=SimpleNamespace(supports_prefill_cuda_graph=False),
        )
        with patch.object(
            cuda_graph_setup, "check_cuda_graph_backend", return_value=False
        ):
            capture = cuda_graph_setup.capture_prefill_graph(
                model_runner=runner, eager_runner=None, force_for_draft_worker=True
            )
        self.assertIsNone(capture.runner)
        self.assertEqual(capture.memory_usage, {"draft_prefill": 0})


if __name__ == "__main__":
    unittest.main()
