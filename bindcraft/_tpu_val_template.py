# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Lossless monomer T==1 template optimizations for Cloud TPU validation.

Provides two opt-out helpers (controlled by ``BC2_TPU_VAL_TEMPLATE_OPT``, default
on for Cloud TPU backends when ``fast_kernels`` is enabled):

1. ``tpu_t1_template_pointwise_attention``: when ``T == 1`` and ``gating == False``,
   length-1 softmax is identically ``1.0``, so ``query_w``, ``key_w``, ``QK^T``,
   ``softmax``, and the 288-step ``subbatch_size=128`` scan are mathematically dead.
   Collapses pointwise attention to two unchunked matmuls (``value_w`` then
   ``output_w + output_b``) masked by ``(template_mask[0] > 0)``.
2. ``can_hoist_monomer_template_across_recycles`` + ``compute_hoisted_monomer_template``
   + ``hoist_monomer_template_features``: computes monomer ``TemplateEmbedding``
   and template torsion projections once inside the compiled JAX graph before
   the recycle loop, saving 75% of template work across a 3-recycle (4-pass) call.
"""
from __future__ import annotations

from bindcraft._engine import metal as metal_engine
from collections import OrderedDict
import contextlib
import contextvars
import hashlib
import os
import threading
from typing import Any

import haiku as hk
import jax
from bindcraft._engine import tpu
import jax.numpy as jnp
import numpy as np

from bindcraft.af.alphafold.model import all_atom, common_modules, prng, utils

ENV_VAL_TEMPLATE_OPT = "BC2_TPU_VAL_TEMPLATE_OPT"
ENV_DESIGN_TEMPLATE_HOIST = "BC2_TPU_DESIGN_TEMPLATE_HOIST"
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})


def tpu_design_template_hoist_enabled(env: Any = None) -> bool:
    """Return True when deterministic ``dropout=False`` design/mutate template hoisting is enabled."""
    mapping = os.environ if env is None else env
    raw = str(mapping.get(ENV_DESIGN_TEMPLATE_HOIST, "1") or "1").strip().lower()
    return raw not in _FALSE_VALUES


_ACTIVE_DESIGN_GRAD_HOIST: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "tc2_tpu_design_grad_template_hoist", default=False
)


def design_grad_template_hoist_active() -> bool:
    """Return True inside a ``dropout=False`` hoisted design-gradient trace context."""
    return bool(_ACTIVE_DESIGN_GRAD_HOIST.get())


@contextlib.contextmanager
def design_grad_template_hoist_context(enabled: bool):
    """Scope hoisted design-gradient cache/trace selection strictly to the current context."""
    token = _ACTIVE_DESIGN_GRAD_HOIST.set(bool(enabled))
    try:
        yield
    finally:
        _ACTIVE_DESIGN_GRAD_HOIST.reset(token)


def _gc_get(global_config: Any, key: str, default: Any = False) -> Any:
    if global_config is None:
        return default
    getter = getattr(global_config, "get", None)
    if callable(getter):
        return getter(key, default)
    return getattr(global_config, key, default)


def tpu_val_template_opt_enabled(global_config: Any = None, *, enabled: bool | None = None) -> bool:
    """Return True when monomer T==1 template optimizations should activate."""
    if global_config is not None and not bool(_gc_get(global_config, "fast_kernels", True)):
        return False
    if enabled is not None:
        return bool(enabled)
    policy = tpu.active_tpu_runtime_policy()
    if policy is not None:
        return policy.tpu_val_template_opt and tpu.is_tpu_backend()
    raw = os.environ.get(ENV_VAL_TEMPLATE_OPT, "").strip().lower()
    if raw in _FALSE_VALUES:
        return False
    if raw in _TRUE_VALUES:
        return True
    return tpu.is_tpu_backend()


def tpu_t1_template_pointwise_attention(
    tpa_module: Any,
    query_embedding: jax.Array,
    template_embedding: jax.Array,
    template_mask: jax.Array,
    *,
    enabled: bool | None = None,
) -> jax.Array | None:
    """Collapse ``T == 1``, ``gating == False`` template pointwise attention.

    Returns an array of shape ``[N_res, N_res, output_dim]`` matching stock
    ``TemplateEmbedding`` pointwise attention + template-mask gating, or ``None``
    when disabled or any precondition is not satisfied (caller falls back to stock).
    """
    gc = getattr(tpa_module, "global_config", None)
    if not tpu_val_template_opt_enabled(gc, enabled=enabled):
        return None
    if hk.running_init():
        return None
    cfg = getattr(tpa_module, "config", None)
    if cfg is None or bool(getattr(cfg, "gating", True)):
        return None
    if (
        getattr(query_embedding, "ndim", 0) != 3
        or getattr(template_embedding, "ndim", 0) != 4
        or getattr(template_mask, "ndim", 0) != 1
    ):
        return None
    if template_embedding.shape[0] != 1 or template_mask.shape[0] != 1:
        return None
    if template_embedding.shape[1:3] != query_embedding.shape[:2]:
        return None

    params_dict = tpa_module.params_dict()
    prefix = f"{tpa_module.module_name}/"
    v_w = params_dict.get(prefix + "value_w")
    o_w = params_dict.get(prefix + "output_w")
    o_b = params_dict.get(prefix + "output_b")
    if v_w is None or o_w is None or o_b is None:
        return None

    dtype = query_embedding.dtype
    c_t = int(template_embedding.shape[-1])
    num_head = int(cfg.num_head)
    value_dim_total = int(cfg.get("value_dim", c_t)) if hasattr(cfg, "get") else int(getattr(cfg, "value_dim", c_t))
    if value_dim_total % num_head != 0:
        return None
    vd = value_dim_total // num_head
    out_dim = int(query_embedding.shape[-1])
    if v_w.shape != (c_t, num_head, vd) or o_w.shape != (num_head, vd, out_dim) or o_b.shape != (out_dim,):
        return None

    # Exact upstream Attention einsum ordering preserves bit-identical BF16 & FP32 results.
    t = template_embedding[0].astype(dtype)
    v = jnp.einsum("ija,ahc->ijhc", t, v_w.astype(dtype))
    out = jnp.einsum("ijhc,hco->ijo", v, o_w.astype(dtype)) + o_b.astype(dtype)
    mask_active = (jnp.sum(template_mask.astype(dtype)) > 0.0).astype(out.dtype)
    return out * mask_active


def _split_model_configs(model_config: Any) -> tuple[Any, Any] | None:
    model_cfg = getattr(model_config, "model", model_config)
    gc = getattr(model_cfg, "global_config", None)
    evo_cfg = getattr(model_cfg, "embeddings_and_evoformer", model_cfg)
    if gc is None or getattr(evo_cfg, "template", None) is None:
        return None
    return evo_cfg, gc


def can_hoist_monomer_template_across_recycles(
    model_config: Any,
    batch: dict[str, Any],
    *,
    enabled: bool | None = None,
) -> bool:
    """Return True when monomer template pair + torsion features are recycle-invariant."""
    split = _split_model_configs(model_config)
    if split is None:
        return False
    evo_cfg, gc = split
    if not tpu_val_template_opt_enabled(gc, enabled=enabled):
        return False
    if bool(_gc_get(gc, "multimer_mode", False)):
        return False
    try:
        if hk.running_init():
            return False
    except ValueError:
        pass
    t_cfg = evo_cfg.template
    if not bool(getattr(t_cfg, "enabled", False)):
        return False
    if bool(getattr(t_cfg.attention, "gating", True)):
        return False
    if bool(_gc_get(t_cfg, "use_template_unit_vector", False)):
        return False
    template_mask = batch.get("template_mask")
    if template_mask is None or getattr(template_mask, "ndim", 0) != 1 or template_mask.shape[0] != 1:
        return False
    if "mask_template_interchain" not in batch:
        return False
    if "template_aatype" not in batch or "template_all_atom_positions" not in batch or "template_all_atom_mask" not in batch:
        return False
    if not prng.should_skip_dropout(None, gc, batch.get("use_dropout", False)):
        return False
    return True


def _embed_template_pair_t1(
    template_cfg: Any,
    global_config: Any,
    query_shape: tuple[int, int, int],
    dtype: jnp.dtype,
    template_batch: dict[str, jax.Array],
    mask_2d: jax.Array,
    multichain_mask: jax.Array,
    *,
    use_dropout: Any,
    kv_perm: jax.Array | None = None,
    enabled: bool | None = None,
) -> jax.Array:
    """Compute ``TemplateEmbedding`` with T==1 pointwise attention collapse inside Haiku scope."""
    from bindcraft.af.alphafold.model import mapping, modules

    num_res, _, query_num_channels = query_shape
    template_mask = template_batch["template_mask"].astype(dtype)
    with hk.experimental.name_scope("template_embedding"):
        template_embedder = modules.SingleTemplateEmbedding(template_cfg, global_config)
        dummy_query = jnp.zeros(query_shape, dtype=dtype)

        def map_fn(single_batch):
            return template_embedder(
                dummy_query,
                single_batch,
                mask_2d,
                multichain_mask,
                use_dropout=use_dropout,
                kv_perm=kv_perm,
            )

        template_pair_repr = mapping.sharded_map(map_fn, in_axes=0)(template_batch)
        tpa_module = modules.Attention(template_cfg.attention, global_config, query_num_channels)
        collapsed = tpu_t1_template_pointwise_attention(
            tpa_module, dummy_query, template_pair_repr, template_mask, enabled=enabled
        )
        if collapsed is not None:
            return collapsed
        num_channels = template_cfg.template_pair_stack.triangle_attention_ending_node.value_dim
        flat_query = jnp.reshape(dummy_query, [num_res * num_res, 1, query_num_channels])
        flat_templates = jnp.reshape(
            jnp.transpose(template_pair_repr, [1, 2, 0, 3]),
            [num_res * num_res, template_mask.shape[0], num_channels],
        )
        bias = 1e9 * (template_mask[None, None, None, :] - 1.0)
        embedding = mapping.inference_subbatch(
            tpa_module,
            template_cfg.subbatch_size,
            batched_args=[flat_query, flat_templates],
            nonbatched_args=[bias],
            low_memory=template_cfg.subbatch_size is not None,
        )
        embedding = jnp.reshape(embedding, [num_res, num_res, query_num_channels])
        return embedding * (jnp.sum(template_mask) > 0.0).astype(embedding.dtype)


def _embed_template_torsion(
    evo_cfg: Any,
    global_config: Any,
    batch: dict[str, jax.Array],
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """Compute monomer template torsion single activations and psi-angle mask."""
    num_templ, num_res = batch["template_aatype"].shape
    aatype = batch["template_aatype"]
    aatype_one_hot = jax.nn.one_hot(aatype, 22, axis=-1)
    ret = all_atom.atom37_to_torsion_angles(
        aatype=aatype,
        all_atom_pos=batch["template_all_atom_positions"],
        all_atom_mask=batch["template_all_atom_mask"],
        placeholder_for_undefined=not global_config.zero_init,
    )
    template_features = jnp.concatenate(
        [
            aatype_one_hot,
            jnp.reshape(ret["torsion_angles_sin_cos"], [num_templ, num_res, 14]),
            jnp.reshape(ret["alt_torsion_angles_sin_cos"], [num_templ, num_res, 14]),
            ret["torsion_angles_mask"],
        ],
        axis=-1,
    ).astype(dtype)
    template_activations = common_modules.Linear(
        evo_cfg.msa_channel, initializer="relu", name="template_single_embedding"
    )(template_features)
    template_activations = jax.nn.relu(template_activations)
    template_activations = common_modules.Linear(
        evo_cfg.msa_channel, initializer="relu", name="template_projection"
    )(template_activations)
    torsion_angle_mask = ret["torsion_angles_mask"][:, :, 2].astype(dtype)
    return template_activations, torsion_angle_mask


def compute_hoisted_monomer_template(
    evo_cfg: Any,
    global_config: Any,
    batch: dict[str, Any],
    *,
    enabled: bool | None = None,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array] | None]:
    """Compute recycle-invariant ``(template_pair, template_torsion)`` inside ``evoformer`` scope.

    Caller must run inside ``alphafold/alphafold_iteration/evoformer`` Haiku scope
    (e.g., directly inside ``EmbeddingsAndEvoformer.__call__`` or via
    ``hoist_monomer_template_features``).
    """
    dtype = jnp.bfloat16 if global_config.bfloat16 else jnp.float32
    num_res = int(batch["aatype"].shape[0])
    query_shape = (num_res, num_res, int(evo_cfg.pair_channel))
    mask_2d = (batch["seq_mask"][:, None] * batch["seq_mask"][None, :]).astype(dtype)
    tri_attn_kv_perm = (
        batch.get("tri_attn_kv_perm")
        if _gc_get(global_config, "tri_attn_kv_perm_enabled", False)
        else None
    )
    template_batch = {k: batch[k] for k in batch if k.startswith("template_")}
    multichain_mask = batch["asym_id"][:, None] == batch["asym_id"][None, :]
    multichain_mask = jnp.where(batch["mask_template_interchain"], multichain_mask, True)

    with utils.bfloat16_context():
        hoisted_pair = _embed_template_pair_t1(
            evo_cfg.template,
            global_config,
            query_shape,
            dtype,
            template_batch,
            mask_2d,
            multichain_mask,
            use_dropout=batch.get("use_dropout", False),
            kv_perm=tri_attn_kv_perm,
            enabled=enabled,
        )
        hoisted_torsion = (
            _embed_template_torsion(evo_cfg, global_config, batch, dtype)
            if bool(getattr(evo_cfg.template, "embed_torsion_angles", False))
            else None
        )
    return hoisted_pair, hoisted_torsion


def build_monomer_template_hoist_fn(model_config: Any, *, enabled: bool | None = None):
    """Build a pure ``(params, batch) -> (hoisted_pair, hoisted_torsion)`` Haiku apply fn."""
    split = _split_model_configs(model_config)
    if split is None:
        raise ValueError("model_config must expose model.embeddings_and_evoformer and global_config")
    evo_cfg, gc = split

    def _fn(batch):
        with hk.experimental.name_scope("alphafold"):
            with hk.experimental.name_scope("alphafold_iteration"):
                with hk.experimental.name_scope("evoformer"):
                    return compute_hoisted_monomer_template(evo_cfg, gc, batch, enabled=enabled)

    return hk.without_apply_rng(hk.transform(_fn)).apply


def hoist_monomer_template_features(
    alphafold_runner: Any,
    model_parameters: Any,
    model_inputs: dict[str, Any],
    *,
    enabled: bool | None = None,
) -> dict[str, Any]:
    """Return ``hoisted_template_pair`` / ``hoisted_template_torsion`` dict if hoistable, else ``{}``.

    Safe to call directly inside ``jax.jit`` before a recycle loop: computes template
    features strictly from live ``model_parameters`` and ``model_inputs`` (no stale cache).
    """
    cfg = alphafold_runner.config
    if not can_hoist_monomer_template_across_recycles(cfg, model_inputs, enabled=enabled):
        return {}
    apply_fn = build_monomer_template_hoist_fn(cfg, enabled=enabled)
    hoisted_pair, hoisted_torsion = apply_fn(model_parameters, model_inputs)
    out: dict[str, Any] = {"hoisted_template_pair": hoisted_pair}
    if hoisted_torsion is not None:
        out["hoisted_template_torsion"] = hoisted_torsion
    return out


# ---------------------------------------------------------------------------
# Trajectory-level monomer template caching (across MPNN candidates)
# ---------------------------------------------------------------------------

_DEFAULT_TRAJ_TEMPLATE_CACHE_MAX_ENTRIES = 16
_DEFAULT_TRAJ_FN_CACHE_MAX_ENTRIES = 16
_TRAJ_FN_CACHE_LOCK = threading.Lock()
_ACTIVE_TRAJ_CACHE: contextvars.ContextVar[TrajectoryTemplateCache | None] = contextvars.ContextVar(
    "tc2_tpu_traj_template_cache", default=None
)


def _param_leaf_ids(model_parameters: Any) -> tuple[int, ...]:
    """Return tuple of Python object ids for every leaf in ``model_parameters``."""
    return tuple(id(leaf) for leaf in jax.tree_util.tree_leaves(model_parameters))


def _hash_array_bytes(h: Any, label: str, arr: Any) -> None:
    np_arr = np.ascontiguousarray(np.asarray(arr))
    h.update(label.encode("utf-8"))
    h.update(str(np_arr.shape).encode("utf-8"))
    h.update(str(np_arr.dtype).encode("utf-8"))
    h.update(np_arr.tobytes())


class TrajectoryTemplateCache:
    """Thread-safe bounded LRU cache for trajectory-invariant monomer templates.

    Stores ``(hoisted_template_pair, hoisted_template_torsion, model_params_ref)``
    strictly keyed by ``(model_name, template/mask/asym/length fingerprint)`` and
    verifies ``model_params_ref is model_parameters`` on every lookup so neither
    weight swaps nor cross-trajectory reuse can leak stale features.
    """

    def __init__(self, max_entries: int = _DEFAULT_TRAJ_TEMPLATE_CACHE_MAX_ENTRIES):
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple, tuple[Any, Any, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple, model_parameters: Any) -> tuple[Any, Any] | None:
        leaf_ids = _param_leaf_ids(model_parameters)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            hoisted_pair, hoisted_torsion, params_ref, cached_leaf_ids = entry
            if params_ref is not model_parameters or cached_leaf_ids != leaf_ids:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return hoisted_pair, hoisted_torsion

    def put(self, key: tuple, hoisted_pair: Any, hoisted_torsion: Any, model_parameters: Any) -> None:
        leaf_ids = _param_leaf_ids(model_parameters)
        with self._lock:
            self._entries[key] = (hoisted_pair, hoisted_torsion, model_parameters, leaf_ids)
            self._entries.move_to_end(key)
            self.misses += 1
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def active_trajectory_template_cache() -> TrajectoryTemplateCache | None:
    """Return the active trajectory-scoped ``TrajectoryTemplateCache`` if any."""
    return _ACTIVE_TRAJ_CACHE.get()


@contextlib.contextmanager
def trajectory_template_cache_scope(
    structure_predictor: Any = None,
    *,
    clear_on_exit: bool = True,
    max_entries: int = _DEFAULT_TRAJ_TEMPLATE_CACHE_MAX_ENTRIES,
):
    """Scope a bounded ``TrajectoryTemplateCache`` to one validation trajectory.

    Uses a strictly context-local ``ContextVar`` (never mutates shared attributes
    on ``structure_predictor``) so concurrent trajectories or out-of-order scope
    exits cannot leak entries across trajectories.
    """
    _ = structure_predictor
    existing = _ACTIVE_TRAJ_CACHE.get()
    if existing is not None:
        yield existing
        return
    cache = TrajectoryTemplateCache(max_entries=max_entries)
    token = _ACTIVE_TRAJ_CACHE.set(cache)
    try:
        yield cache
    finally:
        if clear_on_exit:
            cache.clear()
        _ACTIVE_TRAJ_CACHE.reset(token)


def _get_or_create_traj_cache(structure_predictor: Any) -> TrajectoryTemplateCache:
    active = _ACTIVE_TRAJ_CACHE.get()
    if active is not None:
        return active
    if hasattr(structure_predictor, "__dict__"):
        with _TRAJ_FN_CACHE_LOCK:
            cache = structure_predictor.__dict__.get("_tpu_traj_template_cache")
            if isinstance(cache, TrajectoryTemplateCache):
                return cache
            cache = TrajectoryTemplateCache(max_entries=_DEFAULT_TRAJ_TEMPLATE_CACHE_MAX_ENTRIES)
            structure_predictor.__dict__["_tpu_traj_template_cache"] = cache
            return cache
    return TrajectoryTemplateCache(max_entries=_DEFAULT_TRAJ_TEMPLATE_CACHE_MAX_ENTRIES)


def _compute_template_cache_key(
    *,
    model_name: str,
    model_family: Any,
    params_sig: Any,
    chain_names: tuple[str, ...],
    true_lengths: tuple[int, ...],
    chain_lengths: tuple[int, ...],
    padded_residue_count: int,
    flags: Any,
    atoms: Any,
    atom_mask: Any,
    residue_index: Any,
    asym_id: Any,
    entity_id: Any,
    seq_mask: Any,
    sequence: Any,
    protein_complex: dict[str, Any] | None,
    target_flexibility: float,
    large_complex_initialization: bool,
    cyclic_offset_mode: str,
    use_bf16: bool,
    use_x64: bool,
    num_recycle: int,
    embed_torsion: bool,
    tri_attn_kv_perm: Any,
    tpu_policy_key: Any,
) -> tuple | None:
    """Return strict invariant cache key for monomer template features, or ``None`` if unsafe."""
    from bindcraft.protein import ResidueFlags

    flags_np = np.asarray(flags)
    tmpl_bit = int(ResidueFlags.TEMPLATE)
    design_bit = int(ResidueFlags.DESIGN)
    tmpl_res = (flags_np & tmpl_bit) != 0
    design_res = (flags_np & design_bit) != 0
    # Scaffold/motif positions with overlapping TEMPLATE & DESIGN flags may change aatype per candidate.
    if bool(np.any(tmpl_res & design_res)):
        return None

    ridx_np = np.asarray(residue_index)
    # Hash ALL TEMPLATE residue identities and original atom masks (including positions
    # eligible for target_flexibility) so FP64-vs-FP32 floor rounding cannot collide keys.
    h = hashlib.sha256()
    _hash_array_bytes(h, "flags", flags_np)
    _hash_array_bytes(h, "asym_id", asym_id)
    _hash_array_bytes(h, "entity_id", entity_id)
    _hash_array_bytes(h, "seq_mask", seq_mask)
    _hash_array_bytes(h, "ridx", ridx_np)

    if bool(np.any(tmpl_res)):
        atoms_np = np.asarray(atoms)
        amask_np = np.asarray(atom_mask)
        t_atoms = np.where(tmpl_res[:, None, None], atoms_np, np.zeros((), dtype=atoms_np.dtype))
        t_amask = amask_np.astype(bool) & tmpl_res[:, None]
        _hash_array_bytes(h, "t_atoms", t_atoms)
        _hash_array_bytes(h, "t_amask", t_amask)
    else:
        h.update(b"no_tmpl_res")

    if bool(np.any(tmpl_res)):
        # Read fixed TEMPLATE chain sequences directly from protein_complex when available
        # to avoid D2H copies of mutable DESIGN binder sequences on TPU.
        t_aa = np.full(flags_np.shape, 21, dtype=np.int32)
        if protein_complex is not None:
            offset = 0
            for cname, clen, tlen in zip(chain_names, chain_lengths, true_lengths):
                sl_mask = tmpl_res[offset:offset + tlen]
                if bool(np.any(sl_mask)):
                    c_seq = np.asarray(protein_complex[cname].sequence)
                    c_aa = np.argmax(c_seq, axis=-1).astype(np.int32)
                    t_aa[offset:offset + tlen] = np.where(sl_mask, c_aa[:tlen], 21)
                offset += clen
            # Cover any padded slice defensively (never expected to carry TEMPLATE).
            if offset < len(flags_np) and bool(np.any(tmpl_res[offset:])):
                seq_np = np.asarray(sequence)
                t_aa[offset:] = np.where(tmpl_res[offset:], np.argmax(seq_np[offset:], axis=-1).astype(np.int32), 21)
        else:
            seq_np = np.asarray(sequence)
            t_aa = np.where(tmpl_res, np.argmax(seq_np, axis=-1).astype(np.int32), 21)
        _hash_array_bytes(h, "t_aa", t_aa)

    if tri_attn_kv_perm is not None:
        _hash_array_bytes(h, "kv_perm", tri_attn_kv_perm)
    else:
        h.update(b"no_kv_perm")

    binder_len = int(np.sum(design_res))
    return (
        str(model_name),
        model_family,
        params_sig,
        int(padded_residue_count),
        tuple(true_lengths),
        tuple(chain_lengths),
        binder_len,
        float(target_flexibility),
        bool(large_complex_initialization),
        str(cyclic_offset_mode),
        bool(use_bf16),
        bool(use_x64),
        int(num_recycle),
        bool(embed_torsion),
        tpu_policy_key,
        h.digest(),
    )


def _supports_trajectory_template_hoist(structure_predictor: Any, model_name: str, dropout: bool) -> bool:
    if bool(dropout):
        return False
    if "multimer" in str(model_name):
        return False
    is_val = bool(getattr(structure_predictor, "is_validation", False))
    if not is_val and not tpu_design_template_hoist_enabled():
        return False
    if not bool(getattr(structure_predictor, "fast_kernels", False)):
        return False
    if is_val and int(getattr(structure_predictor, "num_recycle", 0)) <= 0:
        return False
    if getattr(structure_predictor, "amino_acid_bias", None) is not None:
        return False
    required = (
        "model_parameters", "model_families", "_alphafold_runner", "_effective_length_bucket_size",
        "_pack_prediction_inputs", "_cached_sm90_tri_attn_layout", "_static_no_dropout",
        "_device_call_key", "cyclic_offset_mode", "target_flexibility",
        "large_complex_initialization", "subbatch_size", "attention_backend",
    )
    if not all(hasattr(structure_predictor, attr) for attr in required):
        return False
    if not tpu.is_tpu_backend():
        return False
    if is_val:
        tpu_policy = getattr(structure_predictor, "tpu_runtime_policy", None)
        if not tpu_val_template_opt_enabled(enabled=getattr(tpu_policy, "tpu_val_template_opt", None)):
            return False
    try:
        from bindcraft import _cfaf2_validator
        if _cfaf2_validator.cfaf2_enabled(model_name):
            return False
    except Exception:
        pass
    return True


def _get_or_build_hoisted_runners(
    structure_predictor: Any,
    model_name: str,
    padded_length: int,
    *,
    contiguous_prefix_mask: bool,
    tri_attn_kv_perm_enabled: bool,
    static_no_dropout: bool,
):
    """Build or fetch cached ``(hoist_fn, predict_body_fn, embed_torsion, policy_key)``."""
    from bindcraft import af2

    is_val = bool(getattr(structure_predictor, "is_validation", False))
    model_family = structure_predictor.model_families[model_name]
    eff_backend = structure_predictor.attention_backend
    effective_subbatch = af2.resolve_subbatch_size(
        padded_length, structure_predictor.subbatch_size,
        fast_kernels=structure_predictor.fast_kernels,
        attention_backend=eff_backend, is_inference=True,
    )
    num_recycle = int(structure_predictor.num_recycle)
    target_flexibility = structure_predictor.target_flexibility
    large_complex_initialization = structure_predictor.large_complex_initialization
    cyclic_offset_mode = structure_predictor.cyclic_offset_mode
    tpu_policy = getattr(structure_predictor, "tpu_runtime_policy", None)
    policy_key = repr(tpu_policy)
    use_bf16 = bool(getattr(structure_predictor, "bfloat16", True))
    use_x64 = bool(getattr(jax.config, "jax_enable_x64", False))

    ckey = (
        is_val, model_family, int(padded_length), num_recycle, float(target_flexibility),
        bool(large_complex_initialization), bool(static_no_dropout), effective_subbatch,
        eff_backend, bool(contiguous_prefix_mask), bool(tri_attn_kv_perm_enabled),
        str(cyclic_offset_mode), use_bf16, use_x64, policy_key,
    )
    with _TRAJ_FN_CACHE_LOCK:
        fn_cache = structure_predictor.__dict__.get("_tpu_traj_template_fns")
        if not isinstance(fn_cache, OrderedDict):
            fn_cache = OrderedDict()
            structure_predictor.__dict__["_tpu_traj_template_fns"] = fn_cache
        entry = fn_cache.get(ckey)
        if entry is not None:
            fn_cache.move_to_end(ckey)
            return entry

    alphafold_runner = structure_predictor._alphafold_runner(
        model_family, effective_subbatch, eff_backend,
        static_no_dropout=static_no_dropout,
        contiguous_prefix_mask=contiguous_prefix_mask,
        tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled,
    )
    cfg = alphafold_runner.config
    split = _split_model_configs(cfg)
    if split is None:
        return None
    evo_cfg, gc = split
    if (
        bool(_gc_get(gc, "multimer_mode", False))
        or not bool(getattr(evo_cfg.template, "enabled", False))
        or bool(getattr(evo_cfg.template.attention, "gating", True))
        or bool(_gc_get(evo_cfg.template, "use_template_unit_vector", False))
        or (is_val and not bool(_gc_get(gc, "deterministic", False)))
    ):
        return None
    embed_torsion = bool(getattr(evo_cfg.template, "embed_torsion_angles", False))
    recycle_runner = (
        structure_predictor._alphafold_runner(
            model_family, effective_subbatch, eff_backend,
            intermediate_recycle=True,
            static_no_dropout=static_no_dropout,
            contiguous_prefix_mask=contiguous_prefix_mask,
            tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled,
        )
        if (structure_predictor.fast_kernels and num_recycle > 0)
        else None
    )
    scan_recycles = bool(
        structure_predictor.fast_kernels and is_val
        and num_recycle >= 2 and not metal_engine.is_metal_backend()
    )
    atom_pos_dtype = jnp.float32 if tpu.is_tpu_backend() else jnp.float16
    hoist_apply = build_monomer_template_hoist_fn(cfg, enabled=True)

    def _hoist_impl(
        model_parameters, sequence, atoms, atom_mask, residue_index, asym_id,
        entity_id, seq_mask, flags, dropout, softmax_weight, one_hot_weight,
        temperature, logit_scale, tri_attn_kv_perm=None,
    ):
        with af2._tpu_runtime_policy_context(tpu_policy):
            seq_feat, seq_prof = af2.prepare_design_sequence_features(
                sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, None
            )
            model_inputs = af2.alphafold_input_features(
                seq_feat, seq_prof, atoms, atom_mask, residue_index, asym_id, seq_mask, flags,
                False if not is_val else dropout,
                cyclic_offset_mode, entity_id, target_flexibility,
                large_complex_initialization, tri_attn_kv_perm=tri_attn_kv_perm,
            )
            if not is_val:
                # Static Python False guarantees should_skip_dropout() == True (0 RNG keys consumed).
                model_inputs["use_dropout"] = False
            return hoist_apply(model_parameters, model_inputs)

    def _body_impl(
        model_parameters, key, sequence, atoms, atom_mask, residue_index, asym_id,
        entity_id, interface_asym_id, seq_mask, flags, dropout, softmax_weight,
        one_hot_weight, temperature, logit_scale, hoisted_pair, hoisted_torsion,
        tri_attn_kv_perm=None,
    ):
        with af2._tpu_runtime_policy_context(tpu_policy):
            seq_feat, seq_prof = af2.prepare_design_sequence_features(
                sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, None
            )
            model_inputs = af2.alphafold_input_features(
                seq_feat, seq_prof, atoms, atom_mask, residue_index, asym_id, seq_mask, flags,
                False if not is_val else dropout,
                cyclic_offset_mode, entity_id, target_flexibility,
                large_complex_initialization, tri_attn_kv_perm=tri_attn_kv_perm,
            )
            if not is_val:
                model_inputs["use_dropout"] = False
            model_inputs["hoisted_template_pair"] = hoisted_pair
            if hoisted_torsion is not None:
                model_inputs["hoisted_template_torsion"] = hoisted_torsion
            af_out = af2.recycled_alphafold_outputs(
                alphafold_runner, model_parameters, key, model_inputs, num_recycle,
                recycle_runner=recycle_runner, scan_recycles=scan_recycles,
            )
            pred_pos = af_out["structure_module"]["final_atom_positions"].astype(atom_pos_dtype)
            pred_mask = af_out["structure_module"]["final_atom_mask"].astype(bool)
            if structure_predictor.fast_kernels:
                pred_pos = af2.align_prediction_to_target_template(pred_pos, pred_mask, atoms, atom_mask, flags)
            return pred_pos, pred_mask, af2.alphafold_prediction_metrics(af_out, seq_mask, interface_asym_id)

    compile_model = jax.jit
    if tri_attn_kv_perm_enabled:
        hoist_jit = compile_model(
            lambda mp, seq, at, am, ri, ai, ei, sm, fl, do, sw, ohw, tmp, ls, kvp:
            _hoist_impl(mp, seq, at, am, ri, ai, ei, sm, fl, do, sw, ohw, tmp, ls, tri_attn_kv_perm=kvp)
        )
        body_fn = (
            lambda mp, k, seq, at, am, ri, ai, ei, iai, sm, fl, do, sw, ohw, tmp, ls, kvp, hp, ht:
            _body_impl(mp, k, seq, at, am, ri, ai, ei, iai, sm, fl, do, sw, ohw, tmp, ls, hp, ht, tri_attn_kv_perm=kvp)
        )
    else:
        hoist_jit = compile_model(_hoist_impl)
        body_fn = _body_impl

    entry = (hoist_jit, compile_model(body_fn), body_fn, embed_torsion, policy_key)
    with _TRAJ_FN_CACHE_LOCK:
        fn_cache[ckey] = entry
        while len(fn_cache) > _DEFAULT_TRAJ_FN_CACHE_MAX_ENTRIES:
            fn_cache.popitem(last=False)
    return entry


def get_or_compute_hoisted_template(
    structure_predictor: Any,
    model_name: str,
    packed: dict[str, Any],
    *,
    protein_complex: dict[str, Any] | None,
    tri_attn_kv_perm: Any,
    contiguous_prefix_mask: bool,
    tri_attn_kv_perm_enabled: bool,
    static_no_dropout: bool,
    scalar_args: tuple[Any, ...],
):
    """Return ``(body_jit, body_raw, hoisted_pair, hoisted_torsion)`` or ``None`` if ineligible."""
    runners = _get_or_build_hoisted_runners(
        structure_predictor, model_name, int(packed["padded_residue_count"]),
        contiguous_prefix_mask=contiguous_prefix_mask,
        tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled,
        static_no_dropout=static_no_dropout,
    )
    if runners is None:
        return None
    hoist_jit, body_jit, body_raw, embed_torsion, policy_key = runners
    model_params = structure_predictor.model_parameters[model_name]
    param_sigs = getattr(structure_predictor, "_param_tree_sigs", None)
    params_sig = param_sigs.get(model_name, id(model_params)) if isinstance(param_sigs, dict) else id(model_params)
    cache_key = _compute_template_cache_key(
        model_name=model_name,
        model_family=structure_predictor.model_families[model_name],
        params_sig=params_sig,
        chain_names=packed["chain_names"],
        true_lengths=packed["true_lengths"],
        chain_lengths=packed["chain_lengths"],
        padded_residue_count=packed["padded_residue_count"],
        flags=packed["flags"],
        atoms=packed["atoms"],
        atom_mask=packed["atom_mask"],
        residue_index=packed["residue_index"],
        asym_id=packed["asym_id"],
        entity_id=packed["entity_id"],
        seq_mask=packed["seq_mask"],
        sequence=packed["sequence"],
        protein_complex=protein_complex,
        target_flexibility=float(structure_predictor.target_flexibility),
        large_complex_initialization=bool(structure_predictor.large_complex_initialization),
        cyclic_offset_mode=str(structure_predictor.cyclic_offset_mode),
        use_bf16=bool(getattr(structure_predictor, "bfloat16", True)),
        use_x64=bool(getattr(jax.config, "jax_enable_x64", False)),
        num_recycle=int(structure_predictor.num_recycle),
        embed_torsion=embed_torsion,
        tri_attn_kv_perm=tri_attn_kv_perm if tri_attn_kv_perm_enabled else None,
        tpu_policy_key=policy_key,
    )
    if cache_key is None:
        return None

    cache = _get_or_create_traj_cache(structure_predictor)
    cached = cache.get(cache_key, model_params)
    if cached is None:
        hoist_args = (
            model_params, packed["sequence"], packed["atoms"], packed["atom_mask"],
            packed["residue_index"], packed["asym_id"], packed["entity_id"],
            packed["seq_mask"], packed["flags"], *scalar_args,
        )
        if tri_attn_kv_perm_enabled:
            hoist_args = hoist_args + (tri_attn_kv_perm,)
        hoisted_pair, hoisted_torsion = hoist_jit(*hoist_args)
        cache.put(cache_key, hoisted_pair, hoisted_torsion, model_params)
    else:
        hoisted_pair, hoisted_torsion = cached
    return body_jit, body_raw, hoisted_pair, hoisted_torsion


def _compile_and_admit_exec(
    structure_predictor: Any,
    model_name: str,
    exec_fn: Any,
    call_args: tuple[Any, ...],
    *,
    role_name: str | None = None,
    padded_residue_count: int | None = None,
    raise_on_reject: bool = True,
) -> tuple[Any, bool]:
    """Lower, compile, and run standard HBM admission on a hoisted or vmapped executable.

    Returns ``(callable_to_run, admitted)``. Caches admitted compiled executables
    per ``(id(exec_fn), args_signature, jax_compile_context)`` in a bounded LRU on
    ``structure_predictor`` so steady-state calls skip recompilation while still
    honoring ``_cached_admission_allowed`` / ``_fits_monkeypatched``.
    """
    from bindcraft import af2

    on_tpu = af2._default_backend_is_tpu_fail_closed()
    fits_patched = af2._fits_monkeypatched()
    eff_role = role_name or ("val" if bool(getattr(structure_predictor, "is_validation", False)) else "predict")
    eff_len = int(padded_residue_count) if padded_residue_count is not None else 0
    eff_backend = getattr(structure_predictor, "attention_backend", "pallas")

    if not hasattr(exec_fn, "lower"):
        return exec_fn, True

    param_sigs = getattr(structure_predictor, "_param_tree_sigs", None)
    param_sig = param_sigs.get(model_name) if isinstance(param_sigs, dict) else None
    arg_sig = af2._args_signature(param_sig, call_args[1:])
    ctx_key = af2._jax_compile_context_key()
    cache_key = (id(exec_fn), arg_sig, ctx_key)

    cached_entry = None
    if hasattr(structure_predictor, "__dict__"):
        with _TRAJ_FN_CACHE_LOCK:
            ecache = structure_predictor.__dict__.get("_tpu_hoisted_exec_cache")
            if isinstance(ecache, OrderedDict):
                cached_entry = ecache.get(cache_key)
                if cached_entry is not None:
                    ecache.move_to_end(cache_key)

    if cached_entry is not None:
        compiled_exec, cached_fn, adm, fits = cached_entry
        if cached_fn is exec_fn:
            if fits_patched:
                param_bytes = float(getattr(structure_predictor, "_param_tree_bytes", {}).get(model_name, 0.0))
                adm, fits = af2._admit_executable(
                    compiled_exec, param_bytes=param_bytes,
                    mem_report=af2.executable_memory_report(compiled_exec),
                    on_tpu=on_tpu, fits_patched=True,
                )
            allowed = fits or (not on_tpu and not fits_patched)
            if not allowed:
                if raise_on_reject:
                    raise MemoryError(af2._format_admission_memory_error(eff_role, eff_len, eff_backend, None, adm))
                return None, False
            return (compiled_exec if callable(compiled_exec) else exec_fn), True

    compiled_exec = exec_fn.lower(*call_args).compile()
    param_bytes = float(getattr(structure_predictor, "_param_tree_bytes", {}).get(model_name, 0.0))
    mem_report = af2.executable_memory_report(compiled_exec)
    adm, fits = af2._admit_executable(
        compiled_exec, param_bytes=param_bytes, mem_report=mem_report,
        on_tpu=on_tpu, fits_patched=fits_patched,
    )
    if not fits and (on_tpu or fits_patched):
        if raise_on_reject:
            raise MemoryError(af2._format_admission_memory_error(eff_role, eff_len, eff_backend, None, adm))
        return None, False

    if hasattr(structure_predictor, "__dict__"):
        with _TRAJ_FN_CACHE_LOCK:
            ecache = structure_predictor.__dict__.get("_tpu_hoisted_exec_cache")
            if not isinstance(ecache, OrderedDict):
                ecache = OrderedDict()
                structure_predictor.__dict__["_tpu_hoisted_exec_cache"] = ecache
            ecache[cache_key] = (compiled_exec, exec_fn, adm, fits)
            ecache.move_to_end(cache_key)
            while len(ecache) > _DEFAULT_TRAJ_FN_CACHE_MAX_ENTRIES:
                ecache.popitem(last=False)
    return (compiled_exec if callable(compiled_exec) else exec_fn), True


def try_predict_complex_with_hoisted_template(
    structure_predictor: Any,
    protein_complex: dict[str, Any],
    model_name: str,
    softmax_weight: float = 1.0,
    one_hot_weight: float = 1.0,
    temperature: float = 0.01,
    logit_scale: float = 2.0,
    *,
    dropout: bool = False,
    key: jax.Array | None = None,
):
    """Predict one complex reusing trajectory-hoisted monomer template features.

    Returns ``StructurePrediction`` on hit/execution (asynchronously dispatched on
    TPU), or ``None`` if ineligible, rejected by HBM admission, or VMEM/OOM falls
    back so callers transparently invoke ``structure_predictor._predict_complex(...)``.
    """
    if not _supports_trajectory_template_hoist(structure_predictor, model_name, bool(dropout)):
        return None
    from bindcraft import af2
    from bindcraft.protein import StructurePrediction

    bucket_size = structure_predictor._effective_length_bucket_size(sum(len(p) for p in protein_complex.values()))
    _pnames = (
        "chain_names", "true_lengths", "chain_lengths", "residue_count", "padded_residue_count",
        "sequence", "atoms", "atom_mask", "flags", "residue_index", "asym_id", "entity_id",
        "interface_asym_id", "seq_mask",
    )
    packed = dict(zip(_pnames, structure_predictor._pack_prediction_inputs(protein_complex, model_name, bucket_size)))
    sm90_mode, tri_attn_kv_perm = structure_predictor._cached_sm90_tri_attn_layout(packed["seq_mask"], is_flags=False)
    contiguous_prefix_mask = sm90_mode == "prefix"
    tri_attn_kv_perm_enabled = sm90_mode == "kv_perm" and tri_attn_kv_perm is not None
    static_no_dropout = structure_predictor._static_no_dropout(False)
    scalar_args = (
        jnp.asarray(False), jnp.asarray(softmax_weight), jnp.asarray(one_hot_weight),
        jnp.asarray(temperature), jnp.asarray(logit_scale),
    )
    try:
        res = get_or_compute_hoisted_template(
            structure_predictor, model_name, packed,
            protein_complex=protein_complex,
            tri_attn_kv_perm=tri_attn_kv_perm,
            contiguous_prefix_mask=contiguous_prefix_mask,
            tri_attn_kv_perm_enabled=tri_attn_kv_perm_enabled,
            static_no_dropout=static_no_dropout,
            scalar_args=scalar_args,
        )
        if res is None:
            return None
        body_jit, _body_raw, hoisted_pair, hoisted_torsion = res
        call_key = structure_predictor._device_call_key(False) if key is None else key
        body_args = (
            structure_predictor.model_parameters[model_name], call_key,
            packed["sequence"], packed["atoms"], packed["atom_mask"], packed["residue_index"],
            packed["asym_id"], packed["entity_id"], packed["interface_asym_id"],
            packed["seq_mask"], packed["flags"], *scalar_args,
        )
        if tri_attn_kv_perm_enabled:
            body_args = body_args + (tri_attn_kv_perm,)
        body_args = body_args + (hoisted_pair, hoisted_torsion)
        admitted_exec, admitted = _compile_and_admit_exec(
            structure_predictor,
            model_name,
            body_jit,
            body_args,
            padded_residue_count=packed["padded_residue_count"],
            raise_on_reject=False,
        )
        if not admitted or admitted_exec is None:
            return None
        positions, mask, metrics = admitted_exec(*body_args)
    except Exception as exc:
        if tpu.is_vmem_compile_error(exc) or isinstance(exc, MemoryError) or af2.is_out_of_memory(exc):
            return None
        raise

    rc = packed["residue_count"]
    chain_names, chain_lengths, true_lengths = packed["chain_names"], packed["chain_lengths"], packed["true_lengths"]
    positions = positions[:rc]
    mask = mask[:rc]
    trimmed = {name: af2.trim_prediction_padding(val, rc) for name, val in metrics.items()}
    split = af2.split_residue_arrays_by_chain(chain_names, chain_lengths, atoms=positions, atom_mask=mask)
    pred_complex = {
        name: protein_complex[name].replace(**{f: v[:tlen] for f, v in split[name].items()})
        for name, tlen in zip(chain_names, true_lengths)
    }
    if chain_lengths != true_lengths:
        trimmed = af2.trim_padded_metrics(trimmed, af2.real_residue_positions(chain_lengths, true_lengths))
    return StructurePrediction(protein_complex=pred_complex, metrics=trimmed)


def try_hoist_design_grad_templates(
    design_model: Any,
    model_name: str,
    model_family: tuple,
    complex_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...],
    state_templates: dict[str, dict[str, Any]],
    sequences: dict[str, Any],
    state_kv_perms: dict[str, Any],
    *,
    num_recycle: int,
    target_flexibility: float,
    large_complex_initialization: bool,
    attention_backend: str,
    subbatch_size: int | None | str,
    contiguous_prefix_mask: bool,
    state_sm90_modes: tuple[tuple[str, str], ...],
    remat_override: str | None = None,
    softmax_weight: float = 1.0,
    one_hot_weight: float = 0.0,
    temperature: float = 1.0,
    logit_scale: float = 2.0,
) -> dict[str, dict[str, Any]] | None:
    """Compute or reuse trajectory-invariant monomer template tensors for ``dropout=False`` grad steps.

    Returns ``{state_name: {'hoisted_template_pair': ..., 'hoisted_template_torsion': ...}}``
    when every state in ``complex_shapes`` is safely hoistable (no overlapping
    ``TEMPLATE`` & ``DESIGN`` flags, ``T == 1``, ``gating == False``, non-multimer),
    otherwise ``None`` so the caller runs the stock unhoisted path.
    """
    if "multimer" in str(model_name) or not complex_shapes:
        return None
    if not tpu_design_template_hoist_enabled():
        return None
    if not bool(getattr(design_model, "fast_kernels", False)):
        return None
    if getattr(design_model, "amino_acid_bias", None) is not None:
        return None
    from bindcraft import af2

    if not tpu.is_tpu_backend():
        return None

    model_params = design_model.model_parameters[model_name]
    param_sigs = getattr(design_model, "_param_tree_sigs", None)
    params_sig = param_sigs.get(model_name, id(model_params)) if isinstance(param_sigs, dict) else id(model_params)
    tpu_policy = af2._active_design_policy(getattr(design_model, "tpu_runtime_policy", None))
    policy_key = repr(tpu_policy)
    use_bf16 = bool(getattr(design_model, "bfloat16", True))
    use_x64 = bool(getattr(jax.config, "jax_enable_x64", False))
    cyclic_offset_mode = str(design_model.cyclic_offset_mode)
    multi_chain_binders = design_model.multi_chain_binders
    state_mode_map = dict(state_sm90_modes)
    default_mode = "prefix" if contiguous_prefix_mask else "off"
    state_sb_map = dict(design_model._grad_state_subbatch_sizes(complex_shapes, attention_backend, subbatch_size))
    cache = _get_or_create_traj_cache(design_model)
    out: dict[str, dict[str, Any]] = {}

    for state_name, state_chain_names, chain_lengths in complex_shapes:
        sb = state_sb_map.get(state_name)
        st_mode = state_mode_map.get(state_name, default_mode)
        st_prefix = st_mode == "prefix"
        st_kv_enabled = st_mode == "kv_perm" and state_name in state_kv_perms
        kv_perm = state_kv_perms.get(state_name) if st_kv_enabled else None

        runner = design_model._alphafold_runner(
            model_family, sb, attention_backend,
            is_validation=False,
            contiguous_prefix_mask=st_prefix,
            tri_attn_kv_perm_enabled=st_kv_enabled,
            tpu_remat_override=remat_override,
        )
        cfg = runner.config
        split = _split_model_configs(cfg)
        if split is None:
            return None
        evo_cfg, gc = split
        if (
            bool(_gc_get(gc, "multimer_mode", False))
            or not bool(getattr(evo_cfg.template, "enabled", False))
            or bool(getattr(evo_cfg.template.attention, "gating", True))
            or bool(_gc_get(evo_cfg.template, "use_template_unit_vector", False))
        ):
            return None
        embed_torsion = bool(getattr(evo_cfg.template, "embed_torsion_angles", False))
        tpl = state_templates[state_name]
        seq_cat = jnp.concatenate([sequences[cname] for cname in state_chain_names], axis=0)
        asym_id = af2.residue_chain_ids(chain_lengths)
        entity_id = af2.residue_entity_ids(state_chain_names, chain_lengths, multi_chain_binders)
        seq_mask = af2.real_residue_weights(tpl["flags"])
        model_ridx = (
            af2.monomer_chain_break_indices(chain_lengths, tpl["residue_index"], seq_mask)
            if len(state_chain_names) > 1
            else tpl["residue_index"]
        )
        padded_count = sum(int(cl) for cl in chain_lengths)
        cache_key = _compute_template_cache_key(
            model_name=model_name,
            model_family=model_family,
            params_sig=params_sig,
            chain_names=tuple(state_chain_names),
            true_lengths=tuple(int(cl) for cl in chain_lengths),
            chain_lengths=tuple(int(cl) for cl in chain_lengths),
            padded_residue_count=padded_count,
            flags=tpl["flags"],
            atoms=tpl["atoms"],
            atom_mask=tpl["atom_mask"],
            residue_index=model_ridx,
            asym_id=asym_id,
            entity_id=entity_id,
            seq_mask=seq_mask,
            sequence=seq_cat,
            protein_complex=None,
            target_flexibility=float(target_flexibility),
            large_complex_initialization=bool(large_complex_initialization),
            cyclic_offset_mode=cyclic_offset_mode,
            use_bf16=use_bf16,
            use_x64=use_x64,
            num_recycle=int(num_recycle),
            embed_torsion=embed_torsion,
            tri_attn_kv_perm=kv_perm,
            tpu_policy_key=policy_key,
        )
        if cache_key is None:
            return None

        cached = cache.get(cache_key, model_params)
        if cached is None:
            fn_key = (
                "design_grad_hoist", model_family, int(padded_count), sb, attention_backend,
                float(target_flexibility), bool(large_complex_initialization),
                bool(st_prefix), bool(st_kv_enabled), cyclic_offset_mode,
                use_bf16, use_x64, remat_override, policy_key,
            )
            with _TRAJ_FN_CACHE_LOCK:
                fn_cache = design_model.__dict__.get("_tpu_design_hoist_fns")
                if not isinstance(fn_cache, OrderedDict):
                    fn_cache = OrderedDict()
                    design_model.__dict__["_tpu_design_hoist_fns"] = fn_cache
                hoist_jit = fn_cache.get(fn_key)
                if hoist_jit is not None:
                    fn_cache.move_to_end(fn_key)
            if hoist_jit is None:
                hoist_apply = build_monomer_template_hoist_fn(cfg, enabled=True)

                def _design_hoist_impl(
                    mp, seq, at, am, ri, ai, ei, sm, fl, sw, ohw, tmp, ls, kvp=None
                ):
                    with af2._tpu_runtime_policy_context(tpu_policy):
                        sf, sp = af2.prepare_design_sequence_features(seq, fl, sw, ohw, tmp, ls, None)
                        mi = af2.alphafold_input_features(
                            sf, sp, at, am, ri, ai, sm, fl, False,
                            cyclic_offset_mode, ei, target_flexibility,
                            large_complex_initialization, tri_attn_kv_perm=kvp,
                        )
                        mi["use_dropout"] = False
                        return hoist_apply(mp, mi)

                hoist_jit = jax.jit(_design_hoist_impl)
                with _TRAJ_FN_CACHE_LOCK:
                    fn_cache[fn_key] = hoist_jit
                    while len(fn_cache) > _DEFAULT_TRAJ_FN_CACHE_MAX_ENTRIES:
                        fn_cache.popitem(last=False)
            try:
                args = (
                    model_params, seq_cat, tpl["atoms"], tpl["atom_mask"], model_ridx,
                    asym_id, entity_id, seq_mask, tpl["flags"],
                    jnp.asarray(softmax_weight), jnp.asarray(one_hot_weight),
                    jnp.asarray(temperature), jnp.asarray(logit_scale),
                )
                if st_kv_enabled:
                    args = args + (kv_perm,)
                hoisted_pair, hoisted_torsion = hoist_jit(*args)
            except Exception as exc:
                if tpu.is_vmem_compile_error(exc):
                    return None
                raise
            cache.put(cache_key, hoisted_pair, hoisted_torsion, model_params)
        else:
            hoisted_pair, hoisted_torsion = cached

        entry: dict[str, Any] = {"hoisted_template_pair": hoisted_pair}
        if hoisted_torsion is not None:
            entry["hoisted_template_torsion"] = hoisted_torsion
        out[state_name] = entry
    return out
