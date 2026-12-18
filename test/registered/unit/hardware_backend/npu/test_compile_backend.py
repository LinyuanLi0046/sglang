"""CPU-only checks for NPU compile configuration and capture lifecycle."""

import ast
import importlib.util
import os
import sys
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.hardware_backend.npu import compile_backend as cb
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestNpuCompileBackend(unittest.TestCase):
    def test_config_validation(self):
        defaults = dict(
            config=cb.NpuCompileConfig(static_kernel=True),
            device="npu",
            graph_enabled=True,
            enable_torch_compile=False,
            world_size=1,
        )
        cb.validate_npugraph_ex_config(**defaults)
        cb.validate_npugraph_ex_config(**(defaults | dict(enable_torch_compile=True)))
        for invalid in (
            dict(device="cuda"),
            dict(graph_enabled=False),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                cb.validate_npugraph_ex_config(**(defaults | invalid))
        with self.assertRaisesRegex(ValueError, "requires"):
            cb.NpuCompileConfig(super_kernel=True)
        for local_size in ("", "0", "-1", "invalid", "9", "4"):
            with self.subTest(local_size=local_size), patch.dict(
                os.environ, {"LOCAL_WORLD_SIZE": local_size}
            ):
                context = (
                    nullcontext()
                    if local_size == "4"
                    else self.assertRaises(ValueError)
                )
                with context:
                    cb.validate_npugraph_ex_config(**(defaults | dict(world_size=8)))

    def test_backend_layouts_and_transitive_import_failure(self):
        process_options = Mock()
        module = SimpleNamespace(_process_kwargs_options=process_options)
        package = SimpleNamespace(CompilerConfig=Mock(), get_npu_backend=Mock())
        current = "npugraph_ex.configs.compiler_config"
        missing = ModuleNotFoundError(name=current)
        for imports in ([module], [missing, module], [SimpleNamespace(), module]):
            with self.subTest(imports=imports), patch.dict(
                sys.modules, {"npugraph_ex": package}
            ), patch.object(cb, "import_module", side_effect=imports):
                cb.get_npugraph_ex_backend(cb.NpuCompileConfig(True, True))
                options = process_options.call_args.args[1]["options"]
                self.assertEqual(
                    options,
                    dict(
                        force_eager=True,
                        inplace_pass=False,
                        clone_input=False,
                        clone_output=False,
                        static_kernel_compile=True,
                        super_kernel_optimize=True,
                    ),
                )
        with patch.dict(sys.modules, {"npugraph_ex": package}), patch.object(
            cb, "import_module", return_value=module
        ):
            cb.get_npugraph_ex_backend(cb.NpuCompileConfig(True))
            self.assertNotIn(
                "super_kernel_optimize", process_options.call_args.args[1]["options"]
            )
        failure = ModuleNotFoundError(name="missing_transitive_dependency")
        with patch.dict(sys.modules, {"npugraph_ex": package}), patch.object(
            cb, "import_module", side_effect=failure
        ), self.assertRaises(ModuleNotFoundError) as raised:
            cb.get_npugraph_ex_backend(cb.NpuCompileConfig(True))
        self.assertIs(raised.exception, failure)

    def test_whole_model_patch_uses_npugraphex_and_keeps_draft_eager(self):
        # Load the real hook without importing an NPU graph runner on this CPU.
        path = Path(cb.__file__).parent / "graph_runner" / "npu_graph_runner.py"
        hook = next(
            node
            for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.FunctionDef) and node.name == "patch_model_npu"
        )
        torch = SimpleNamespace(
            nn=SimpleNamespace(Module=object),
            no_grad=lambda: lambda fn: fn,
            compile=Mock(side_effect=lambda fn, **kwargs: fn),
        )
        legacy_backend = Mock()
        namespace = dict(
            contextmanager=contextmanager,
            torch=torch,
            GroupCoordinator=object,
            get_compiler_backend=legacy_backend,
        )
        exec(
            compile(ast.Module(body=[hook], type_ignores=[]), str(path), "exec"),
            namespace,
        )
        patch_model = namespace["patch_model_npu"]
        model = SimpleNamespace(
            forward=Mock(),
            npu_whole_model_enabled=True,
            npu_whole_model_compile_config=cb.NpuCompileConfig(True, True),
        )
        with patch.object(cb, "get_npugraph_ex_backend") as factory:
            with patch_model(model, True, 4, None) as forward:
                self.assertIs(forward, model.forward)
            factory.assert_called_once_with(model.npu_whole_model_compile_config)
            self.assertFalse(torch.compile.call_args.kwargs["fullgraph"])
            self.assertFalse(torch.compile.call_args.kwargs["dynamic"])
            legacy_backend.assert_not_called()
            torch.compile.reset_mock()
            factory.reset_mock()
            model.npu_whole_model_enabled = False
            with patch_model(model, True, 4, None) as forward:
                self.assertIs(forward, model.forward)
            torch.compile.assert_not_called()
            factory.assert_not_called()
            del model.npu_whole_model_enabled
            with patch_model(model, True, 4, None):
                self.assertTrue(torch.compile.call_args.kwargs["fullgraph"])
            legacy_backend.assert_called_once_with("npugraph_ex")


class TestNpuRegionalCapture(unittest.TestCase):
    def setUp(self):
        self.events = []
        events = self.events
        self.configure_cache = Mock()

        class Graph:

            def super_kernel_optimize(self, optimize_options=None):
                self.optimize_options = optimize_options
                events.append("optimize")

            def replay(self):
                events.append("replay")

        @contextmanager
        def graph_context(graph, **kwargs):
            events.append("capture_begin")
            yield
            events.append("capture_end")

        def compile_fn(fn, **kwargs):
            self.configure_cache.assert_called_with()

            def compiled(*args, **kw):
                events.append("compiled")
                return fn(*args, **kw)

            return compiled

        self.torch = SimpleNamespace(
            compile=Mock(side_effect=compile_fn),
            compiler=SimpleNamespace(disable=lambda fn: fn),
            no_grad=lambda: lambda fn: fn,
            npu=SimpleNamespace(
                NPUGraph=Graph,
                graph=graph_context,
                super_kernel_scope_begin=lambda name: events.append("scope_begin"),
                super_kernel_scope_end=lambda name: events.append("scope_end"),
            ),
        )
        self.enterContext(
            patch.dict(
                sys.modules, {"torch": self.torch, "torch_npu": SimpleNamespace()}
            )
        )
        self.backend_factory = self.enterContext(
            patch.object(cb, "get_npugraph_ex_backend")
        )
        self.region = cb.NpuCompileRegion("activation", lambda x: x + 1)
        self.runner = SimpleNamespace(
            device_module=SimpleNamespace(
                current_device=lambda: 0, synchronize=lambda: None
            ),
            enable_torch_compile=False,
            capture_forward_mode=SimpleNamespace(
                is_decode=lambda: True, is_target_verify=lambda: False
            ),
            capture_bs=[1, 4],
            model_runner=SimpleNamespace(
                model=SimpleNamespace(npu_compile_regions=(self.region,)),
                server_args=SimpleNamespace(torch_compile_max_bs=2),
                tp_group=SimpleNamespace(barrier=lambda: None),
                device="npu",
                is_draft_worker=False,
            ),
        )
        # Load the real NPU backend, replacing only unrelated runtime dependencies.
        stubs = {
            "numpy": SimpleNamespace(),
            "sglang.srt.compilation.torch_compile_decoration": SimpleNamespace(
                set_torch_compile_cache_config=self.configure_cache
            ),
            "sglang.srt.constants": SimpleNamespace(GPU_MEMORY_TYPE_CUDA_GRAPH="graph"),
            "sglang.srt.distributed.device_communicators.pynccl_allocator": (
                SimpleNamespace(set_graph_pool_id=lambda _: None)
            ),
            "sglang.srt.distributed.parallel_state": SimpleNamespace(
                get_world_group=lambda: SimpleNamespace(world_size=1)
            ),
            "sglang.srt.model_executor.runner.shape_key": SimpleNamespace(
                ShapeKey=object
            ),
            "sglang.srt.model_executor.runner_backend.base_cuda_graph_backend": (
                SimpleNamespace(BaseCudaGraphBackend=object)
            ),
            "sglang.srt.utils": SimpleNamespace(
                empty_context=nullcontext, get_bool_env_var=lambda _: False
            ),
            "sglang.srt.utils.torch_memory_saver_adapter": SimpleNamespace(
                TorchMemorySaverAdapter=SimpleNamespace(create=lambda **kw: None)
            ),
        }
        self.enterContext(patch.dict(sys.modules, stubs))
        path = Path(cb.__file__).parent / "graph_runner" / "npu_cudagraph_backend.py"
        spec = importlib.util.spec_from_file_location("_npu_backend_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.backend_class = module.NPUCudaGraphBackend

    def make_backend(self, config):
        with patch.object(cb.NpuCompileConfig, "from_env", return_value=config):
            return self.backend_class(self.runner)

    def test_early_start_preserves_model_options_at_compile_and_capture(self):
        model = self.runner.model_runner.model
        model.npu_super_kernel_options = (("auto_op_parallel", 1),)
        with patch.dict(
            os.environ,
            SGLANG_NPU_ENABLE_STATIC_KERNEL="1",
            SGLANG_NPU_ENABLE_SUPERKERNEL="1",
        ):
            os.environ.pop("SGLANG_NPU_SUPERKERNEL_EARLY_START", None)
            backend = self.backend_class(self.runner)
            expected = {"early_start": 1, "auto_op_parallel": 1}
            config = self.backend_factory.call_args.args[0]
            self.assertEqual(dict(config.super_kernel_options), expected)
            key = type("Key", (), {"size": 1})()
            backend.capture_one(key, lambda: self.region(2))
            self.assertEqual(backend._graphs[key].optimize_options, expected)

            os.environ["SGLANG_NPU_SUPERKERNEL_EARLY_START"] = "0"
            self.assertEqual(cb.NpuCompileConfig.from_env().super_kernel_options, ())
            os.environ["SGLANG_NPU_SUPERKERNEL_EARLY_START"] = "1"
            os.environ["SGLANG_NPU_ENABLE_SUPERKERNEL"] = "0"
            self.assertEqual(cb.NpuCompileConfig.from_env().super_kernel_options, ())

    def test_static_and_superkernel_capture_replay_and_bucket_fallback(self):
        for super_kernel in (False, True):
            with self.subTest(super_kernel=super_kernel):
                self.region = cb.NpuCompileRegion("activation", lambda x: x + 1)
                self.runner.model_runner.model.npu_compile_regions = (self.region,)
                with patch.object(
                    self.torch.npu,
                    "super_kernel_scope_begin",
                    self.torch.npu.super_kernel_scope_begin if super_kernel else None,
                ):
                    backend = self.make_backend(
                        cb.NpuCompileConfig(True, super_kernel)
                    )
                # ShapeKey is hashable in production.
                key = type("Key", (), {"size": 1})()
                self.events.clear()
                backend.capture_one(key, lambda: self.region(2))
                expected = ["compiled", "compiled", "capture_begin"]
                expected += (
                    ["scope_begin", "compiled", "scope_end"]
                    if super_kernel
                    else ["compiled"]
                )
                expected += ["capture_end"] + (
                    ["optimize"] if super_kernel else []
                )
                self.assertEqual(self.events, expected)
                self.assertEqual(backend.replay(key, None), 3)
                self.assertEqual(self.events[-1], "replay")
                self.assertIsNone(self.region._session)
                self.assertEqual(self.region(4), 5)
                self.events.clear()
                backend.capture_one(
                    type("Key", (), {"size": 4})(), lambda: self.region(2)
                )
                self.assertEqual(self.events, ["capture_begin", "capture_end"])

    def test_disabled_path_needs_no_model_regions_or_compiler(self):
        self.runner.model_runner.model.npu_compile_regions = ()
        backend = self.make_backend(cb.NpuCompileConfig())
        backend.capture_one(type("Key", (), {"size": 1})(), lambda: 7)
        self.backend_factory.assert_not_called()
        self.torch.compile.assert_not_called()
        self.configure_cache.assert_not_called()
        self.assertEqual(self.events, ["capture_begin", "capture_end"])

    def test_optimize_failure_restores_eager_and_does_not_publish_graph(self):
        backend = self.make_backend(cb.NpuCompileConfig(True, True))
        key = type("Key", (), {"size": 1})()
        with patch.object(
            self.torch.npu.NPUGraph,
            "super_kernel_optimize",
            side_effect=RuntimeError("failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                backend.capture_one(key, lambda: self.region(2))
        self.assertNotIn(key, backend._graphs)
        self.assertIsNone(self.region._session)
        self.assertEqual(self.region(4), 5)

    def test_missing_registration_bucket_and_actual_execution_are_errors(self):
        config = cb.NpuCompileConfig(True)
        del self.runner.model_runner.model.npu_compile_regions
        with self.assertRaisesRegex(ValueError, "no npu_compile_regions"):
            self.make_backend(config)
        self.runner.model_runner.model.npu_compile_regions = (self.region,)
        self.runner.model_runner.server_args.torch_compile_max_bs = 0
        with self.assertRaisesRegex(ValueError, "No Decode/Verify capture bucket"):
            self.make_backend(config)
        self.runner.model_runner.server_args.torch_compile_max_bs = 2
        backend = self.make_backend(config)
        with self.assertRaisesRegex(RuntimeError, "No registered"):
            backend.capture_one(type("Key", (), {"size": 1})(), lambda: 7)
        self.assertFalse(backend._graphs)
        self.assertIsNone(self.region._session)

    def test_unsupported_mode_and_superkernel_api_fail_before_compilation(self):
        self.runner.model_runner.is_draft_worker = True
        initializer = Mock()
        self.runner.model_runner.model.init_npu_compile_regions = initializer
        backend = self.make_backend(cb.NpuCompileConfig(True))
        self.assertFalse(backend._compile_bs)
        initializer.assert_not_called()
        self.runner.model_runner.is_draft_worker = False
        with patch.object(self.torch.npu, "super_kernel_scope_begin", None):
            with self.assertRaisesRegex(RuntimeError, "scope APIs"):
                self.make_backend(cb.NpuCompileConfig(True, True))
        self.backend_factory.assert_not_called()
        self.configure_cache.assert_not_called()

    def test_explicit_model_opt_out_skips_compilation_with_global_flags(self):
        self.runner.model_runner.model.npu_compile_regions = ()
        backend = self.make_backend(cb.NpuCompileConfig(True, True))
        self.assertFalse(backend._compile_bs)
        self.backend_factory.assert_not_called()
        self.configure_cache.assert_not_called()
        self.torch.compile.assert_not_called()

    def test_target_verify_is_compiled_but_prefill_is_not(self):
        mode = self.runner.capture_forward_mode
        mode.is_decode = lambda: False
        mode.is_target_verify = lambda: True
        initializer = Mock()
        self.runner.model_runner.model.init_npu_compile_regions = initializer
        backend = self.make_backend(cb.NpuCompileConfig(True, True))
        initializer.assert_called_once_with(capture_forward_mode=mode)
        backend.capture_one(type("Key", (), {"size": 1})(), lambda: self.region(2))
        self.assertIn("optimize", self.events)
        self.events.clear()
        mode.is_target_verify = lambda: False
        initializer.reset_mock()
        backend = self.make_backend(cb.NpuCompileConfig(True, True))
        initializer.assert_not_called()
        backend.capture_one(type("Key", (), {"size": 1})(), lambda: self.region(2))
        self.assertEqual(self.events, ["capture_begin", "capture_end"])

    def test_external_scope_uses_compile_only_callable_and_restores_eager(self):
        eager = Mock(return_value=3)
        native = Mock(return_value=7)
        region = cb.NpuCompileRegion(
            "flash_gate_oproj", eager, compile_fn=native, external_scope=True
        )
        self.runner.model_runner.model.npu_compile_regions = (region,)
        backend = self.make_backend(cb.NpuCompileConfig(True, True))
        self.assertFalse(region.is_active)
        self.assertEqual(region(1), 3)
        native.assert_not_called()

        def forward():
            with region.scope():
                return region(1)

        self.events.clear()
        key = type("Key", (), {"size": 1})()
        backend.capture_one(key, forward)
        self.assertEqual(self.events.count("scope_begin"), 1)
        self.assertEqual(self.events.count("scope_end"), 1)
        self.assertEqual(native.call_count, 3)
        self.assertEqual(eager.call_count, 1)
        self.assertEqual(backend.replay(key, None), 7)
        self.assertEqual(native.call_count, 3)
        self.assertFalse(region.is_active)
        self.assertEqual(region(1), 3)

    def test_scope_is_closed_and_session_cleared_on_failure(self):
        region = cb.NpuCompileRegion("attention", lambda: None, external_scope=True)
        session = cb.NpuCompileSession((region,), cb.NpuCompileConfig(True, True))
        with self.assertRaisesRegex(RuntimeError, "inside"), session.activate():
            with session.capture(), region.scope():
                with region.scope(exclude=True):
                    raise RuntimeError("inside")
        self.assertFalse(region.is_active)
        self.assertEqual(
            self.events, ["scope_begin", "scope_begin", "scope_end", "scope_end"]
        )

    def enable_whole_model(self):
        self.runner.enable_torch_compile = True
        model = self.runner.model_runner.model
        model.npu_whole_model_enabled = True
        model.npu_whole_model_scope = cb.NpuWholeModelScope("welm.decoder")
        model.npu_super_kernel_options = (("auto_op_parallel", 1),)
        return model.npu_whole_model_scope

    def test_whole_model_reuses_native_ops_without_nested_compile_or_scopes(self):
        scope = self.enable_whole_model()
        eager = Mock(return_value=3)
        native = Mock(return_value=7)
        region = cb.NpuCompileRegion("attention", eager, compile_fn=native)
        self.runner.model_runner.model.npu_compile_regions = (region,)

        def forward():
            scope.begin()
            try:
                with region.scope(), region.scope(exclude=True):
                    return region(1)
            finally:
                scope.end()

        for verify in (False, True):
            self.runner.capture_forward_mode.is_decode = lambda: not verify
            self.runner.capture_forward_mode.is_target_verify = lambda: verify
            for static, sk in ((False, False), (True, False), (True, True)):
                with self.subTest(verify=verify, static=static, sk=sk):
                    backend = self.make_backend(cb.NpuCompileConfig(static, sk))
                    self.events.clear()
                    key = type("Key", (), {"size": 1})()
                    backend.capture_one(key, forward)
                    expected = ["capture_begin"]
                    if sk:
                        expected += ["scope_begin", "scope_end"]
                    expected += ["capture_end"] + (["optimize"] if sk else [])
                    self.assertEqual(self.events, expected)
                    self.assertEqual(backend.replay(key, None), 7)
                    if sk:
                        self.assertEqual(
                            backend._graphs[key].optimize_options,
                            {"auto_op_parallel": 1},
                        )
                    self.assertIsNone(scope._session)
                    self.assertFalse(region.is_active)
                    self.events.clear()
                    fallback = type("Key", (), {"size": 4})()
                    backend.capture_one(fallback, forward)
                    self.assertEqual(self.events, ["capture_begin", "capture_end"])
                    self.assertEqual(backend.replay(fallback, None), 3)
        # Only patch_model_npu compiles in this mode; regional preparation must
        # not construct another backend, compile callable, or Dynamo cache policy.
        self.backend_factory.assert_not_called()
        self.torch.compile.assert_not_called()
        self.configure_cache.assert_not_called()

    def test_whole_model_requires_scope_and_cleans_up_capture_failure(self):
        scope = self.enable_whole_model()
        backend = self.make_backend(cb.NpuCompileConfig(True, True))
        key = type("Key", (), {"size": 1})()
        with self.assertRaisesRegex(RuntimeError, "No registered"):
            backend.capture_one(key, lambda: self.region(1))
        self.assertFalse(backend._graphs)
        self.assertIsNone(scope._session)

        def forward():
            scope.begin()
            try:
                if scope._session.capturing:
                    raise RuntimeError("capture failed")
                return self.region(1)
            finally:
                scope.end()

        self.events.clear()
        with self.assertRaisesRegex(RuntimeError, "capture failed"):
            backend.capture_one(key, forward)
        self.assertEqual(self.events, ["capture_begin", "scope_begin", "scope_end"])
        self.assertFalse(backend._graphs)
        self.assertIsNone(scope._session)
        self.assertFalse(self.region.is_active)


if __name__ == "__main__":
    unittest.main()
