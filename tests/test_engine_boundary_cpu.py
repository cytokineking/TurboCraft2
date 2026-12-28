"""The same application must run cleanly with or without optional AriaxFormers."""
import ast
from contextlib import redirect_stdout
import importlib
import importlib.util
import io
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import pytest


ROOT = Path(__file__).resolve().parents[1]
# Directory roots include every submodule and non-Python asset. Keep this denylist
# after deletion so an accidental reintroduction continues to fail the gate.
EMBEDDED = frozenset("""
    cuda_trunk cuda_foldjet _accel_cuda _cuda_triattn_layout _pallas_cuda
    _pallas_pair_bias _pallas_transition_cuda _pallas_trimul
    _accel_metal _apple _metal_dispatch_policy _metal_ipa _metal_memory_policy
    _metal_post_op _metal_template_stack _metal_trunk
    _accel_tpu _tpu _tpu_compile _tpu_remat _tpu_triattn_resident
    _tpu_trimul_resident _tpu_tuning _pallas_ipa_tpu _pallas_pair_boundary_tpu
    _pallas_tpu _pallas_tpu_ops _pallas_transition_tpu _pallas_trimul_mosaic
    _pallas_trimul_tpu
""".split())


def _embedded(name):
    parts = name.split(".")
    return len(parts) >= 2 and parts[0] == "bindcraft" and parts[1] in EMBEDDED


def test_embedded_backends_removed_from_disk():
    package = ROOT / "bindcraft"
    retired = [package / name for name in ("cuda_trunk", "cuda_foldjet")]
    retired.extend(package / f"{name}.py" for name in EMBEDDED if name.startswith("_"))
    assert not [path for path in retired if path.exists() or path.is_symlink()]


def _sources():
    for path in sorted((ROOT / "bindcraft").rglob("*.py")):
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        yield path, module


def _imports(node, package):
    if isinstance(node, ast.Import):
        yield from (alias.name for alias in node.names)
    elif isinstance(node, ast.ImportFrom):
        base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
        yield base
        yield from (base + "." + alias.name for alias in node.names)
    elif isinstance(node, ast.Call) and node.args:
        name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        arg = node.args[0]
        if name in ("import_module", "__import__") and isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            yield importlib.util.resolve_name(arg.value, package)


def test_no_production_imports_of_embedded_backends():
    violations = []
    for path, module in _sources():
        package = module.rpartition(".")[0]
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            for name in _imports(node, package):
                if _embedded(name):
                    violations.append(f"{module}:{node.lineno} imports {name}")
    assert not violations, violations


def _is_private_segment(segment: str) -> bool:
    return segment.startswith("_") and not (segment.startswith("__") and segment.endswith("__"))


def _is_ariax_import_call(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call) and node.args:
        fn = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        arg = node.args[0]
        if fn in ("import_module", "__import__") and isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            if arg.value == "ariax_formers" or arg.value.startswith("ariax_formers."):
                return arg.value
    return None


def test_ariax_formers_public_api_ast_hygiene():
    """Production code must use only AriaxFormers's public Direct AF2 API (zero plugins, zero private _ reach-ins)."""
    violations: list[str] = []
    for path, module in _sources():
        tree = ast.parse(path.read_bytes(), filename=str(path))
        package = module.rpartition(".")[0]
        afm_aliases: set[str] = set()

        for node in ast.walk(tree):
            # 1. Static imports, from-imports, and direct import_module/__import__ calls.
            for name in _imports(node, package):
                parts = name.split(".")
                if parts[0] != "ariax_formers":
                    continue
                if len(parts) >= 2 and parts[1] == "plugins":
                    violations.append(f"{module}:{node.lineno} imports forbidden ariax_formers.plugins ({name})")
                if any(_is_private_segment(seg) for seg in parts[1:]):
                    violations.append(f"{module}:{node.lineno} imports private ariax_formers symbol ({name})")

            # Track local variable aliases bound to ariax_formers modules/objects.
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ariax_formers" or alias.name.startswith("ariax_formers."):
                        afm_aliases.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "ariax_formers" or node.module.startswith("ariax_formers."):
                    for alias in node.names:
                        afm_aliases.add(alias.asname or alias.name)
            elif isinstance(node, ast.Assign):
                if _is_ariax_import_call(node.value) is not None or (
                    isinstance(node.value, ast.Attribute)
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id in afm_aliases
                ):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            afm_aliases.add(target.id)

            # 2. Catch dynamic string-table references like "ariax_formers.tpu._accel_tpu" or "ariax_formers.plugins".
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value
                if val.startswith("ariax_formers."):
                    parts = val.split(".")
                    if len(parts) >= 2 and parts[1] == "plugins":
                        violations.append(f"{module}:{node.lineno} references ariax_formers.plugins ({val!r})")
                    if any(_is_private_segment(seg) for seg in parts[1:]):
                        violations.append(f"{module}:{node.lineno} references private ariax_formers path ({val!r})")

        # 3. Catch private attribute access or getattr(..., "_...") on any ariax_formers module/object.
        def _rooted_in_afm(expr: ast.AST) -> bool:
            if isinstance(expr, ast.Name):
                return expr.id in afm_aliases
            if _is_ariax_import_call(expr) is not None:
                return True
            if isinstance(expr, ast.Attribute):
                return _rooted_in_afm(expr.value)
            if isinstance(expr, ast.Call) and _rooted_in_afm(expr.func):
                return True
            return False

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and _is_private_segment(node.attr) and _rooted_in_afm(node.value):
                violations.append(f"{module}:{node.lineno} accesses private attribute {ast.unparse(node)}")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
                if len(node.args) >= 2 and _rooted_in_afm(node.args[0]):
                    attr_arg = node.args[1]
                    if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str) and _is_private_segment(attr_arg.value):
                        violations.append(f"{module}:{node.lineno} getattr private ariax_formers attr {attr_arg.value!r}")

    assert not violations, "\n".join(violations)


def test_explicit_api_flag_set_before_any_import_in_bindcraft_init():
    """bindcraft.__ariax_formers_explicit_api__ == 1 must be set at top level before importing any submodule."""
    init_path = ROOT / "bindcraft" / "__init__.py"
    tree = ast.parse(init_path.read_bytes(), filename=str(init_path))
    flag_lineno: int | None = None
    first_import_lineno: int | None = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if isinstance(stmt, ast.Assign):
            names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            if "__ariax_formers_explicit_api__" in names:
                assert isinstance(stmt.value, ast.Constant) and stmt.value.value == 1
                flag_lineno = stmt.lineno
                break
        if isinstance(stmt, (ast.Import, ast.ImportFrom)) and first_import_lineno is None:
            first_import_lineno = stmt.lineno
    assert flag_lineno is not None, "bindcraft/__init__.py must assign __ariax_formers_explicit_api__ = 1"
    assert first_import_lineno is None or flag_lineno < first_import_lineno, (
        f"__ariax_formers_explicit_api__ (line {flag_lineno}) must precede all imports (line {first_import_lineno})"
    )


def _check_cuda_namespace(cli):
    with patch.object(cli, "_detect_cuda_cc", return_value=(7, 5)):
        assert cli.compile_cache_namespace("T4")
    with tempfile.TemporaryDirectory() as tmp:
        core, ffi = Path(tmp, "core.so"), Path(tmp, "ffi.so")
        core.write_bytes(b"core")
        ffi.write_bytes(b"bridge")
        paths = {"AFM_CORE_SO": str(core), "AFM_JAX_FFI_SO": str(ffi)}
        with patch.dict(os.environ, paths), patch.object(cli, "_detect_cuda_cc", return_value=(9, 0)):
            initial = cli.compile_cache_namespace("H100")
            core.write_bytes(b"second core")
            next_core = cli.compile_cache_namespace("H100")
            ffi.write_bytes(b"second bridge")
            next_ffi = cli.compile_cache_namespace("H100")
            assert len({initial, next_core, next_ffi}) == 3


def _exercise(with_engine):
    attempts = []

    class Blocker:
        def find_spec(self, fullname, path=None, target=None):
            if _embedded(fullname):
                attempts.append(fullname)
                raise ModuleNotFoundError(fullname, name=fullname)
            if not with_engine and fullname.partition(".")[0] == "ariax_formers":
                raise ModuleNotFoundError(fullname, name=fullname)

    sys.meta_path.insert(0, Blocker())
    if with_engine:
        from ariax_formers._hook import sitecustomize
        finder = sitecustomize.install_lazy_hooks(targets={"bindcraft2"}, strict=True)
        assert finder is not None

    import bindcraft
    from bindcraft import _engine, cli

    assert bindcraft.__ariax_formers_explicit_api__ == 1
    _engine.configure_before_jax()
    for flag in ("--list-core", "--list-settings"):
        output = io.StringIO()
        with redirect_stdout(output):
            cli.main([flag])
        names = output.getvalue().splitlines()
        assert names
        if flag == "--list-core":
            profile = names[0]
        else:
            assert "fast_kernels" in names
    if with_engine:
        _check_cuda_namespace(cli)
    assert "jax" not in sys.modules
    assert _engine.ariax_formers_available() == with_engine

    for _, module in _sources():
        importlib.import_module(module.removesuffix(".__init__"))

    from bindcraft import _gpu_memory, af2, settings
    from bindcraft.af import accel
    from bindcraft.af.alphafold.model import modules, modules_multimer, folding_multimer
    from bindcraft._engine import cuda, metal, tpu
    import jax
    import jax.numpy as jnp

    if with_engine:
        from ariax_formers.plugins.bindcraft2 import PLUGIN
        assert finder.activated_plugins() == []
        sitecustomize.remove_lazy_hooks(finder)
        targets = (af2.AlphaFoldDesignModel, modules.EvoformerIteration,
                   modules_multimer.AlphaFoldIteration, folding_multimer.StructureModule)
        originals = [dict(vars(cls)) for cls in targets]
        result = PLUGIN.patch(strict=True, allow_import=True)
        assert not result.active and result.reason == "explicit_api"
        assert originals == [dict(vars(cls)) for cls in targets]
        small = tpu.resolve_tpu_runtime_policy(env={"BC2_TPU_TRI_ATTN_BLOCK_SIZE": "128"})
        large = tpu.resolve_tpu_runtime_policy(env={"BC2_TPU_TRI_ATTN_BLOCK_SIZE": "256"})
        assert small.compiler_key_tuple() != large.compiler_key_tuple()
        # Verify every public TPU adapter symbol resolves cleanly against ariax_formers main (zero AttributeError).
        for tpu_sym in sorted(tpu._TPU_PUBLIC_OPS) + [
            "ops", "resolve_tpu_runtime_policy", "tpu_runtime_summary",
            "tpu_transition_forward", "tpu_tri_mul_forward", "tpu_tri_mul_mosaic_forward",
            "tpu_triangle_attention_bhds", "tpu_outer_product_mean_forward",
            "can_use_pallas_opm_epilogue", "compute_ipa_attn_qk_point_hqk",
            "tpu_ipa_mode", "tpu_fast_ipa_enabled", "tpu_remat_fallback_ladder",
            "platform_selector_tokens", "discover_tpu_chips", "resolve_tpu_chip_selection",
            "tpu_accelerator_name", "tpu_present", "visible_tpu_chips", "is_v6e_or_newer",
        ]:
            assert getattr(tpu, tpu_sym) is not None or tpu_sym in ("tpu_accelerator_name",), tpu_sym
        assert tpu.is_tpu_backend() is False
        # Verify public Metal ops namespaces resolve cleanly via af2.metal_ops.
        for ns_name in ("kernels", "trunk", "ipa", "post", "template"):
            assert getattr(metal, ns_name) is metal.metal_ops
        assert callable(metal.kernels.metal_plugin_capabilities)
        assert callable(metal.trunk.pack_evoformer_rng_keys)
        assert callable(metal.ipa.compute_pair_ln_stats)
        assert callable(metal.post.materialize_pair_seam)
        assert callable(metal.template.can_use_native_template_stack)
        assert not metal.backend.is_eligible("evo_trunk", caps=0, require_grad=True)
        # Verify public CUDA Direct AF2 API helpers (zero private _ reach-ins).
        from ariax_formers import af2 as afm_af2
        assert cuda.device_id() == 0
        assert cuda.valid_mask_proof(None) is False
        assert cuda.valid_mask_proof(object()) is False
        assert cuda.valid_mask_proof(afm_af2.extra_mask_proof()) is True
        carry = cuda.extra_stack_carry(jax.random.PRNGKey(0), 4, opm_first=True)
        assert carry is not None
        fp = _engine.engine_fingerprint()
        assert isinstance(fp, dict) and isinstance(fp.get("sha256"), str) and len(fp["sha256"]) == 64
        cuda_fp = cuda.runtime_fingerprint()
        assert isinstance(cuda_fp, dict) and isinstance(cuda_fp.get("sha256"), str) and len(cuda_fp["sha256"]) == 64
        assert cuda.api.try_run_native_monomer_evoformer_stack(
            jnp.ones((1, 2, 1)), jnp.ones((2, 2, 1)), jnp.ones(2), jnp.ones((1, 2)),
            evoformer_config={}, global_config={}, num_blocks=1, is_training=True,
        ) is None
        with patch.dict(os.environ, {"BC2_CUDA_FOLDJET_CMDBUF": "0"}):
            assert not cuda.cmdbuf_enabled()
            os.environ["AFM_CMDBUF"] = "1"
            assert cuda.cmdbuf_enabled()
    else:
        assert "ariax_formers" not in sys.modules
        # Hardware detection, GPU memory helpers, and cuEquivariance must stay
        # usable on CUDA GPUs even when optional ariax-formers is absent.
        fake_dev = SimpleNamespace(platform="gpu")
        fake_cueq = SimpleNamespace()
        records = []

        class _Capture(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        log = logging.getLogger("bindcraft._engine")
        handler = _Capture()
        log.addHandler(handler)
        try:
            with patch.object(jax, "default_backend", return_value="gpu"), \
                 patch.object(type(jax.config), "jax_default_device", new_callable=PropertyMock, return_value=fake_dev), \
                 patch.dict(sys.modules, {"cuequivariance_jax": fake_cueq}):
                assert cuda.is_cuda_backend() is True
                assert _gpu_memory.target_device() is fake_dev
                assert accel.cuequivariance_available() is True
                assert cuda.native_trunk_enabled() is False
                assert cuda.native_trunk_enabled() is False
                assert len(records) == 1
                assert "ariax-formers" in records[0]
            # ROCm (AMD Instinct / gfx942) must NOT be misclassified as NVIDIA CUDA.
            rocm_dev = SimpleNamespace(
                platform="gpu",
                device_kind="AMD Instinct MI300X (gfx942)",
                client=SimpleNamespace(platform_version="rocm 6.2"),
            )
            with patch.object(jax, "default_backend", return_value="gpu"), \
                 patch.object(jax, "devices", return_value=[rocm_dev]), \
                 patch.object(type(jax.config), "jax_default_device", new_callable=PropertyMock, return_value=rocm_dev):
                assert cuda.is_cuda_backend() is False
                assert cuda.cuda_native_available() is False
            # Metal without ariax-formers must return safe serial/fallback results (no AttributeError).
            from bindcraft import _metal_batched_design as mbd
            with patch.object(jax, "default_backend", return_value="metal"), \
                 patch.object(type(jax.config), "jax_default_device", new_callable=PropertyMock, return_value=SimpleNamespace(platform="metal")):
                assert metal.is_metal_backend() is True
                assert metal.metal_native_available() is False
                import warnings
                assert mbd.resolve_metal_design_batch_size(192) == 1
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    assert mbd.resolve_metal_design_batch_size(192, env={"TC2_METAL_DESIGN_BATCH_SIZE": "4"}) == 1
                assert any(issubclass(w.category, RuntimeWarning) for w in caught)
                with patch.object(modules.hk, "running_init", return_value=False):
                    assert modules._maybe_run_metal_evo_trunk(
                        {"msa": jnp.zeros((1, 2, 1)), "pair": jnp.zeros((2, 2, 128), jnp.bfloat16)},
                        {"msa": jnp.ones((1, 2)), "pair": jnp.ones((2, 2))},
                        None,
                        num_blocks=1,
                        evo_config={},
                        global_config={"fast_kernels": True, "use_cueq": False},
                        use_dropout=False,
                        skip_all_dropout=True,
                        bf16_slab=object(),
                        f32_slab=object(),
                        pair_only=False,
                        opm_first=True,
                    ) is None
        finally:
            log.removeHandler(handler)

    # --core selects a preset profile (e.g. benchmark) and MUST NOT force fast_kernels=False.
    for command in ("design", "warmup"):
        with patch.object(cli, command) as launch:
            cli.main([command, "unused.json", "--core", profile, "--set", "fast_kernels=true"])
            overrides = settings.parse_setting_overrides(launch.call_args.args[1])
            assert overrides["core"] == [profile]
            assert settings.resolve_fast_kernels(overrides) is True

    for flag, value in (("AFM_DISABLE", "1"), ("AFM_FAST_KERNELS", "0"), ("TC2_FAST_KERNELS", "0"), ("BC2_FAST_KERNELS", "0")):
        with patch.dict(os.environ, {flag: value}):
            assert not accel.fast_kernels_enabled()
            assert not _engine.fast_kernels_allowed()
    assert not _engine.fast_kernels_allowed(False)
    # fast_kernels_enabled() reflects user opt-in even on CPU or without ariax-formers.
    assert accel.fast_kernels_enabled() is True
    # Hardware checks remain independent of fast_kernels=False.
    with patch.dict(os.environ, {"AFM_DISABLE": "1"}):
        with patch.object(jax, "default_backend", return_value="tpu"):
            assert tpu.is_tpu_backend() is True
            assert tpu.tpu_native_available() is False
        with patch.object(jax, "default_backend", return_value="metal"):
            assert metal.is_metal_backend() is True
            assert metal.metal_native_available() is False
        fake_dev = SimpleNamespace(platform="cuda", device_kind="NVIDIA H100", compute_capability="9.0", client=None)
        with patch.object(jax, "default_backend", return_value="gpu"), \
             patch.object(jax, "devices", return_value=[fake_dev]), \
             patch.object(type(jax.config), "jax_default_device", new_callable=PropertyMock, return_value=fake_dev):
            assert cuda.is_cuda_backend() is True
            assert cuda.cuda_native_available() is False

    with patch.dict(sys.modules, {}):
        from bindcraft import trajectory, proteinmpnn
        with patch.dict(os.environ, {"AFM_METAL_STRIP_BEST_DISTOGRAM": "0", "TC2_METAL_STRIP_BEST_DISTOGRAM": "1"}, clear=False):
            assert trajectory._strip_best_distogram_enabled() is False
        with patch.dict(os.environ, {"AFM_METAL_STRIP_BEST_DISTOGRAM": "1", "TC2_METAL_STRIP_BEST_DISTOGRAM": "0"}, clear=False):
            assert trajectory._strip_best_distogram_enabled() is True
        with patch.dict(os.environ, {"BC2_TPU_MPNN_SHARED_ENCODER": "0"}):
            assert proteinmpnn.mpnn_shared_encoder_enabled() is False

    # fast_kernels=False must NOT invoke cuda_engine.prepare_dispatch() and must disable native dispatch.
    with patch.object(cuda, "prepare_dispatch") as prep_mock:
        model = af2.AlphaFoldDesignModel(presets=(), models=(), fast_kernels=False)
        prep_mock.assert_not_called()
    assert not model.fast_kernels

    with patch.object(jax, "default_backend", return_value="metal"), \
         patch.object(type(jax.config), "jax_default_device", new_callable=PropertyMock, return_value=SimpleNamespace(platform="metal")):
        with accel.fast_kernels_context(False):
            assert metal.metal_native_available() is False
    with patch.object(jax, "default_backend", return_value="tpu"), \
         patch.object(type(jax.config), "jax_default_device", new_callable=PropertyMock, return_value=SimpleNamespace(platform="tpu")):
        with accel.fast_kernels_context(False):
            assert tpu.tpu_native_available() is False
    with patch.object(jax, "default_backend", return_value="gpu"), \
         patch.object(jax, "devices", return_value=[SimpleNamespace(platform="cuda", device_kind="NVIDIA H100", compute_capability="9.0", client=None)]), \
         patch.object(type(jax.config), "jax_default_device", new_callable=PropertyMock, return_value=SimpleNamespace(platform="cuda", device_kind="NVIDIA H100", compute_capability="9.0", client=None)):
        with accel.fast_kernels_context(False):
            assert cuda.cuda_native_available() is False

    def compute(v):
        assert not any((cuda.native_trunk_enabled(), tpu.is_tpu_backend(), metal.is_metal_backend()))
        assert not accel.fast_kernels_enabled()
        q = jnp.zeros_like(v)
        return accel.attend(q, q, v, jnp.zeros((1, 1, 1, 2)), backend=model.attention_backend)

    attention = jax.jit(compute)
    v = jnp.array([1., 3.]).reshape(1, 2, 1, 1)
    with accel.fast_kernels_context(model.fast_kernels):
        executable = attention.lower(v).compile()
        assert jnp.all(executable(v) == 2)
        assert jnp.all(jax.grad(lambda x: attention(x).sum())(v) == 1)
    assert not attempts, attempts
    assert not any(_embedded(name) for name in sys.modules)


def test_campaign_background_pools_propagate_fast_kernels_override():
    from bindcraft import campaign
    from bindcraft.af import accel

    seen = []
    bg = campaign._CampaignBackgroundCompiler(max_workers=1)
    pp = campaign._BackgroundCpuPostProcessor(max_workers=1)
    try:
        with accel.fast_kernels_context(False):
            bg.submit_once(("k1",), lambda: seen.append(("bg", accel.fast_kernels_enabled())))
            f1 = pp.submit_compute(lambda: ("compute", accel.fast_kernels_enabled()))
            f2 = pp.submit_ordered(lambda: ("ordered", accel.fast_kernels_enabled()))
            bg.wait_idle()
            seen.append(f1.result())
            seen.append(f2.result())
    finally:
        bg.close()
        pp.close()
    assert seen == [("bg", False), ("compute", False), ("ordered", False)]


@pytest.mark.parametrize("with_engine", [
    pytest.param(False, id="blocked"),
    pytest.param(True, id="direct", marks=pytest.mark.skipif(
        importlib.util.find_spec("ariax_formers") is None, reason="requires the optional AriaxFormers engine",
    )),
])
def test_cpu_application_in_fresh_interpreter(with_engine):
    env = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    if not with_engine:
        env["PYTHONPATH"] = "."
    for key in ("AFM_DISABLE", "AFM_AUTO_PATCH", "AFM_FAST_KERNELS", "TC2_FAST_KERNELS",
                "BC2_FAST_KERNELS", "AFM_CMDBUF", "AFM_BACKEND"):
        env.pop(key, None)
    code = f"from tests.test_engine_boundary_cpu import _exercise; _exercise({with_engine})"
    subprocess.run([sys.executable, "-W", "error", "-c", code], env=env, cwd=ROOT, check=True)


def test_campaign_early_exit_explicitly_requested(tmp_path):
    """Regression guard: campaign._early_exit_explicitly_requested must not NameError on Path."""
    from bindcraft.campaign import _early_exit_explicitly_requested

    p_no = tmp_path / "no_ee.json"
    p_no.write_text('{"target": "hPDL1"}', encoding="utf-8")
    p_yes = tmp_path / "yes_ee.json"
    p_yes.write_text('{"target": "hPDL1", "early_exit": "balanced"}', encoding="utf-8")

    assert _early_exit_explicitly_requested(str(p_no), {}) is False
    assert _early_exit_explicitly_requested(str(p_no), {"early_exit": "off"}) is True
    assert _early_exit_explicitly_requested(str(p_yes), {}) is True


def test_monomer_native_fallback_guards_present():
    """Verify reactive tight-VRAM T0 OOM fallback without unconditional sm_90a skip."""
    src = (ROOT / "bindcraft" / "af" / "alphafold" / "model" / "modules.py").read_text(encoding="utf-8")
    assert src.count("'tape plan failed' not in str(_exc).lower()") == 2
    assert "_skip_sm90_long_extra" not in src
