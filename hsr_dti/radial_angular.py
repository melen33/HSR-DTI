from __future__ import annotations

from collections.abc import Mapping
import hashlib
import io
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import conformation_pretraining.dataset as _conf_dataset
from conformation_pretraining import joint_response as _joint_response
from conformation_pretraining import response_objectives as _resp_obj
from conformation_pretraining.response_objectives import (
    ResponseStructureLoss,
    masked_token_response_score,
)
from structural_validation.extract_latent_response import dti_inference_mask_from_residue_mask
import utils.protein_feature_backend as _pfb

_SHARED_ESM_CACHE: dict[Path, object] = {}
_ORIG_LOAD_VALIDATED = _pfb.load_validated_protein_feature_cache
_ORIG_LOAD_PICKLE = _conf_dataset._load_pickle

_PATCHED_RESPONSE_BIAS = False
_PATCHED_RA_MODEL = False
_ACTIVE_DISP_VEC_REF: dict[str, nn.Parameter | None] = {"w": None}


def _inv_softplus(y: float) -> float:
    y = max(float(y), 1e-4)
    if y > 20.0:
        return y
    return math.log(math.expm1(y))


def _cached_load_validated(spec):
    key = Path(spec.cache_path).resolve()
    if key in _SHARED_ESM_CACHE:
        return _SHARED_ESM_CACHE[key]
    data = _ORIG_LOAD_VALIDATED(spec)
    _SHARED_ESM_CACHE[key] = data
    return data


def _cached_load_pickle(path_or_mapping):
    if isinstance(path_or_mapping, Mapping):
        return path_or_mapping
    key = Path(path_or_mapping).resolve()
    if key in _SHARED_ESM_CACHE:
        return _SHARED_ESM_CACHE[key]
    data = _ORIG_LOAD_PICKLE(path_or_mapping)
    _SHARED_ESM_CACHE[key] = data
    return data


def install_response_bias_patch(
    gamma_init: float = 0.30,
    gamma_lr_mult: float = 10.0,
    gamma_positive: bool = True,
) -> None:
    """Install response-guided protein attention pooling bias on HSRDTI."""
    global _PATCHED_RESPONSE_BIAS
    if _PATCHED_RESPONSE_BIAS:
        return

    from models.hsr_dti_model import HSRDTI

    orig_init = HSRDTI.__init__
    orig_pool = HSRDTI.masked_protein_attention_pool

    def patched_init(self, model_configs):
        orig_init(self, model_configs)
        init_val = _inv_softplus(gamma_init) if gamma_positive else float(gamma_init)
        self.response_attn_bias_scale = nn.Parameter(
            torch.tensor(init_val, dtype=torch.float32)
        )
        self._response_attn_bias_positive = bool(gamma_positive)
        if float(gamma_lr_mult) != 1.0:
            mult = float(gamma_lr_mult)
            self.response_attn_bias_scale.register_hook(lambda grad: grad * mult)

        self._cached_protein_before = None
        self._logged_response_bias = False

        if getattr(self, "flex_film", None) is not None:
            def _capture_protein_before(_module, args, kwargs):
                if "protein_pre" in kwargs and kwargs["protein_pre"] is not None:
                    self._cached_protein_before = kwargs["protein_pre"]
                elif len(args) >= 1 and args[0] is not None:
                    self._cached_protein_before = args[0]

            self.flex_film.register_forward_pre_hook(_capture_protein_before, with_kwargs=True)
        else:
            orig_encode_protein = self.encode_protein

            def _wrapped_encode_protein(pr_f, pr_mask):
                out_pr, out_mask = orig_encode_protein(pr_f, pr_mask)
                self._cached_protein_before = out_pr
                return out_pr, out_mask

            self.encode_protein = _wrapped_encode_protein

    def patched_masked_protein_attention_pool(self, x, mask):
        if self.protein_predictor_attention is None:
            raise RuntimeError("protein attention pooling was not configured.")
        valid = mask.bool()
        if not bool(valid.any(dim=1).all()):
            raise ValueError("Every protein sample requires at least one valid token for attention pooling.")

        scores = self.protein_predictor_attention(x).squeeze(-1)
        protein_before = getattr(self, "_cached_protein_before", None)
        self._cached_protein_before = None

        if protein_before is not None:
            if protein_before.shape != x.shape:
                raise ValueError(
                    f"Cached protein_before shape {tuple(protein_before.shape)} != x shape {tuple(x.shape)}"
                )
            resp = torch.linalg.vector_norm(x - protein_before, dim=-1)
            real_mask = self._real_residue_mask(mask).to(device=x.device)
            stat_mask = torch.where(real_mask.any(dim=1, keepdim=True), real_mask, valid)
            stat_f = stat_mask.to(dtype=resp.dtype)
            denom = stat_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            mean_r = (resp * stat_f).sum(dim=1, keepdim=True) / denom
            var_r = (((resp - mean_r) ** 2) * stat_f).sum(dim=1, keepdim=True) / denom
            std_r = torch.sqrt(var_r.clamp(min=0.0) + 1e-6)
            z_r = ((resp - mean_r) / std_r).clamp(-3.0, 3.0) * stat_f
            raw_gamma = self.response_attn_bias_scale.to(device=scores.device, dtype=scores.dtype)
            gamma = F.softplus(raw_gamma) if getattr(self, "_response_attn_bias_positive", False) else raw_gamma
            scores = scores + gamma * z_r.to(dtype=scores.dtype)
            if not getattr(self, "_logged_response_bias", False):
                print(
                    f"[HSR-DTI] Response-guided attention bias active: gamma={float(gamma.detach()):.4f} "
                    f"positive={getattr(self, '_response_attn_bias_positive', False)}",
                    flush=True,
                )
                self._logged_response_bias = True
        else:
            if getattr(self, "use_flex_film", False):
                raise RuntimeError("flex_film is enabled but _cached_protein_before was not captured")
            return orig_pool(self, x, mask)

        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1) * valid.to(dtype=scores.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=torch.finfo(weights.dtype).eps)
        return (x * weights.unsqueeze(-1)).sum(dim=1), weights

    HSRDTI.__init__ = patched_init
    HSRDTI.masked_protein_attention_pool = patched_masked_protein_attention_pool
    _PATCHED_RESPONSE_BIAS = True


def install_radial_angular_patch(
    gamma_init: float = 0.30,
    gamma_lr_mult: float = 10.0,
    gamma_positive: bool = True,
    dir_lr_mult: float = 10.0,
) -> None:
    """Install response-guided attention bias and learnable angular reference direction w on HSRDTI."""
    global _PATCHED_RA_MODEL
    if _PATCHED_RA_MODEL:
        return

    install_response_bias_patch(
        gamma_init=gamma_init,
        gamma_lr_mult=gamma_lr_mult,
        gamma_positive=gamma_positive,
    )

    from models.hsr_dti_model import HSRDTI

    prev_init = HSRDTI.__init__

    def patched_init(self, model_configs):
        prev_init(self, model_configs)
        hidden_dim = int(model_configs.get("hidden_dim", 256))
        w = torch.empty(hidden_dim, dtype=torch.float32)
        nn.init.normal_(w, mean=0.0, std=1.0 / (hidden_dim ** 0.5))
        self.disp_dir_vec = nn.Parameter(w)
        if float(dir_lr_mult) != 1.0:
            mult = float(dir_lr_mult)
            self.disp_dir_vec.register_hook(lambda grad: grad * mult)
        _ACTIVE_DISP_VEC_REF["w"] = self.disp_dir_vec

    HSRDTI.__init__ = patched_init
    _PATCHED_RA_MODEL = True


def compute_angular_disp_score(
    protein_before: torch.Tensor,
    protein_after: torch.Tensor,
    disp_dir_vec: torch.Tensor,
) -> torch.Tensor:
    """Cosine directional score s_i = cos(Delta_h_i, w) in [-1, 1] with shape [B, L]."""
    delta = protein_after - protein_before
    u = F.normalize(delta, p=2, dim=-1, eps=1e-6)
    w_hat = F.normalize(disp_dir_vec.to(device=delta.device, dtype=delta.dtype), p=2, dim=0, eps=1e-6)
    return torch.einsum("bld,d->bl", u, w_hat)


def compute_disp_rank_angular_zscore(
    protein_before: torch.Tensor,
    protein_after: torch.Tensor,
    valid_mask: torch.Tensor,
    pocket_mask: torch.Tensor,
    log_displacement: torch.Tensor,
    residue_mask: torch.Tensor | None = None,
    min_gap: float = 0.10,
    temperature: float = 0.50,
    disp_dir_vec: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, int]:
    """Fine-grained within-pocket C-alpha displacement ranking loss on standardized angular scores."""
    if float(min_gap) < 0.0:
        raise ValueError("min_gap must be non-negative")
    if float(temperature) <= 0.0:
        raise ValueError("temperature must be positive")
    if protein_before.shape != protein_after.shape or protein_before.dim() != 3:
        raise ValueError("protein_before and protein_after must share shape [B, L, D]")
    shape = protein_before.shape[:2]
    if valid_mask.shape != shape or pocket_mask.shape != shape or log_displacement.shape != shape:
        raise ValueError("structural masks and log_displacement must have shape [B, L]")

    w = disp_dir_vec if disp_dir_vec is not None else _ACTIVE_DISP_VEC_REF["w"]
    if w is None:
        raise RuntimeError("Radial-Angular disp_dir_vec was not initialized on HSRDTI model.")

    supervised = _resp_obj._valid_pocket_supervision_mask(
        valid_mask, pocket_mask, residue_mask, shape, protein_before.device
    )
    target = log_displacement.to(device=protein_before.device, dtype=protein_before.dtype)
    if not bool(torch.isfinite(target[supervised]).all()):
        raise ValueError("log_displacement must be finite at valid pocket residues")

    cos_s = compute_angular_disp_score(protein_before, protein_after, w)
    rm = (residue_mask if residue_mask is not None else valid_mask).to(device=cos_s.device).bool()
    rm_f = rm.to(dtype=cos_s.dtype)
    denom = rm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean_s = (cos_s * rm_f).sum(dim=1, keepdim=True) / denom
    var_s = (((cos_s - mean_s) ** 2) * rm_f).sum(dim=1, keepdim=True) / denom
    score = (cos_s - mean_s) / torch.sqrt(var_s.clamp(min=0.0) + 1e-6)

    losses: list[torch.Tensor] = []
    retained_pair_count = 0
    skipped_sample_count = 0
    for batch_index in range(score.shape[0]):
        current_score = score[batch_index, supervised[batch_index]]
        current_target = target[batch_index, supervised[batch_index]]
        target_delta = current_target[:, None] - current_target[None, :]
        upper_triangle = torch.triu(torch.ones_like(target_delta, dtype=torch.bool), diagonal=1)
        selected = upper_triangle & (target_delta.abs() >= float(min_gap))
        pair_count = int(selected.sum().item())
        if pair_count == 0:
            skipped_sample_count += 1
            continue
        score_delta = current_score[:, None] - current_score[None, :]
        losses.append(
            F.softplus(-target_delta[selected].sign() * score_delta[selected] / float(temperature)).mean()
        )
        retained_pair_count += pair_count
    zero = score.sum() * 0.0
    return (torch.stack(losses).mean() if losses else zero, retained_pair_count, skipped_sample_count)


def compute_pocket_vs_nonpocket_contrast_loss(
    protein_before: torch.Tensor,
    protein_after: torch.Tensor,
    valid_mask: torch.Tensor,
    pocket_mask: torch.Tensor,
    residue_mask: torch.Tensor,
    temperature: float = 0.50,
) -> tuple[torch.Tensor, int]:
    """Coarse-grained pairwise ranking loss encouraging pocket z-responses > background z-responses."""
    resp = torch.linalg.vector_norm(protein_after - protein_before, dim=-1)
    rm = residue_mask.to(device=resp.device).bool()
    pm = valid_mask.to(device=resp.device).bool() & pocket_mask.to(device=resp.device).bool() & rm
    npm = (~pocket_mask.to(device=resp.device).bool()) & rm

    rm_f = rm.to(dtype=resp.dtype)
    denom = rm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean_r = (resp * rm_f).sum(dim=1, keepdim=True) / denom
    var_r = (((resp - mean_r) ** 2) * rm_f).sum(dim=1, keepdim=True) / denom
    std_r = torch.sqrt(var_r.clamp(min=0.0) + 1e-6)
    z_r = (resp - mean_r) / std_r

    temp = max(float(temperature), 1e-4)
    losses = []
    valid_samples = 0
    for row in range(resp.size(0)):
        p_vals = z_r[row][pm[row]]
        np_vals = z_r[row][npm[row]]
        if p_vals.numel() == 0 or np_vals.numel() == 0:
            continue
        diff = (p_vals.unsqueeze(1) - np_vals.unsqueeze(0)) / temp
        losses.append(F.softplus(-diff).mean())
        valid_samples += 1

    if not losses:
        return resp.sum() * 0.0, 0
    return torch.stack(losses).mean(), valid_samples


def _permute_ca_targets_within_pocket(targets: dict, sample_ids, salt: str = "") -> dict:
    """Deterministic per-sample within-pocket C-alpha derangement (ablation control)."""
    values = targets["log_displacement"]
    valid = targets["valid_mask"] & targets["pocket_mask"] & torch.isfinite(values)
    permuted = values.clone()
    for row, sample_id in enumerate(sample_ids):
        indices = torch.nonzero(valid[row], as_tuple=False).flatten()
        count = int(indices.numel())
        if count < 2:
            continue
        key = f"{sample_id}:{salt}" if salt else str(sample_id)
        digest = hashlib.sha256(("ca-residue-v1:" + key).encode("utf-8")).digest()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int.from_bytes(digest[:8], "big") % (2 ** 63))
        order = torch.randperm(count, generator=generator, device="cpu").to(indices.device)
        ordered_indices = indices[order]
        source_indices = ordered_indices.roll(1)
        permuted[row, ordered_indices] = values[row, source_indices]
    out = dict(targets)
    out["log_displacement"] = permuted
    return out


def _permute_pocket_mask_within_protein(targets: dict, residue_mask: torch.Tensor, sample_ids) -> dict:
    """Deterministic per-sample pocket mask shuffle (ablation control)."""
    pm = targets["pocket_mask"].clone()
    rm = residue_mask.bool()
    for row, sample_id in enumerate(sample_ids):
        real_idx = torch.nonzero(rm[row], as_tuple=False).flatten()
        n_real = int(real_idx.numel())
        n_pock = int((pm[row] & rm[row]).sum().item())
        if n_real < 2 or n_pock < 1 or n_pock >= n_real:
            continue
        digest = hashlib.sha256(("pocket-mask-v1:" + str(sample_id)).encode("utf-8")).digest()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int.from_bytes(digest[:8], "big") % (2 ** 63))
        perm = torch.randperm(n_real, generator=generator, device="cpu").to(real_idx.device)
        chosen = real_idx[perm[:n_pock]]
        pm[row] = False
        pm[row, chosen] = True
    out = dict(targets)
    out["pocket_mask"] = pm
    return out


def install_hierarchical_structural_loss_patch(
    shuffle_ca_residues: bool = False,
    shuffle_pocket_mask: bool = False,
    pocket_contrast_weight: float = 1.0,
    pocket_contrast_temp: float = 0.50,
    intra_rank_weight: float = 1.0,
    shuffle_salt: str = "",
) -> None:
    """Patch structural supervision step for FiLM-isolated radial-angular hierarchical ranking."""
    import trainer_our

    logged = {"done": False}

    def patched_structural_response_loss_from_batch(
        model,
        batch,
        device: torch.device,
        mode: str = "pocket_residue",
        residue_ranking_min_gap: float = 0.10,
        residue_ranking_temperature: float = 0.50,
        label_perturbation: str = "none",
        label_perturbation_seed: int = 0,
        **_unused,
    ):
        if mode != "pocket_residue":
            raise ValueError(f"HSR-DTI requires structure-supervision-mode='pocket_residue', got {mode!r}")

        moved = batch.to(device)
        inputs = moved.model_inputs
        residue_mask = inputs["protein_mask"]
        pr_mask = inputs.get("protein_attention_mask")
        if pr_mask is None:
            pr_mask = dti_inference_mask_from_residue_mask(residue_mask)

        structural_targets = _joint_response._perturb_structural_targets(
            moved.targets, label_perturbation, label_perturbation_seed
        )
        if shuffle_ca_residues:
            structural_targets = _permute_ca_targets_within_pocket(
                structural_targets, moved.sample_ids, salt=shuffle_salt
            )

        has_film = bool(getattr(model, "use_flex_film", False) and getattr(model, "flex_film", None) is not None)
        if has_film:
            def _detach_film_inputs(_module, args, kwargs):
                new_kwargs = dict(kwargs)
                for key in ("protein_pre", "protein_ca"):
                    if key in new_kwargs and new_kwargs[key] is not None:
                        new_kwargs[key] = new_kwargs[key].detach()
                return args, new_kwargs

            handle = model.flex_film.register_forward_pre_hook(_detach_film_inputs, with_kwargs=True)
            try:
                output = model(
                    input_drugs=inputs["input_drugs"],
                    input_proteins=inputs["input_proteins"],
                    pr_mask=pr_mask,
                    drug_flex=inputs["drug_flex"],
                    protein_flex=inputs["protein_flex"],
                    return_intermediates=True,
                    protein_residue_mask=residue_mask,
                    protein_ids=tuple(moved.targets["protein_ids"]),
                )
            finally:
                handle.remove()
            before_for_rank = output["protein_before"].detach()
        else:
            output = model(
                input_drugs=inputs["input_drugs"],
                input_proteins=inputs["input_proteins"],
                pr_mask=pr_mask,
                drug_flex=inputs["drug_flex"],
                protein_flex=inputs["protein_flex"],
                return_intermediates=True,
                protein_residue_mask=residue_mask,
                protein_ids=tuple(moved.targets["protein_ids"]),
            )
            before_for_rank = output["protein_before"]

        disp_vec = getattr(model, "disp_dir_vec", None)
        rank_loss, pair_count, skipped_count = compute_disp_rank_angular_zscore(
            before_for_rank,
            output["protein_after"],
            structural_targets["valid_mask"],
            structural_targets["pocket_mask"],
            structural_targets["log_displacement"],
            output["protein_residue_mask"],
            min_gap=residue_ranking_min_gap,
            temperature=residue_ranking_temperature,
            disp_dir_vec=disp_vec,
        )

        total_loss = float(intra_rank_weight) * rank_loss
        contrast_val = 0.0
        contrast_samples = 0
        if float(pocket_contrast_weight) > 0.0:
            contrast_targets = (
                _permute_pocket_mask_within_protein(
                    structural_targets, output["protein_residue_mask"], moved.sample_ids
                )
                if shuffle_pocket_mask
                else structural_targets
            )
            contrast_loss, contrast_samples = compute_pocket_vs_nonpocket_contrast_loss(
                before_for_rank,
                output["protein_after"],
                contrast_targets["valid_mask"],
                contrast_targets["pocket_mask"],
                output["protein_residue_mask"],
                temperature=pocket_contrast_temp,
            )
            total_loss = total_loss + float(pocket_contrast_weight) * contrast_loss
            contrast_val = float(contrast_loss.detach())

        response_score = masked_token_response_score(
            output["protein_before"].detach(),
            output["protein_after"].detach(),
            output["protein_residue_mask"],
        )
        zero = rank_loss * 0.0
        if not logged["done"]:
            print(
                f"[HSR-DTI] First structural step: has_film={has_film} "
                f"L_pocket={contrast_val:.4f} (w={pocket_contrast_weight}, n={contrast_samples}) "
                f"L_intra={float(rank_loss.detach()):.4f} (w={intra_rank_weight}, pairs={pair_count})",
                flush=True,
            )
            logged["done"] = True
        return ResponseStructureLoss(
            total=total_loss,
            magnitude=total_loss,
            ranking=zero,
            response_score=response_score,
            ranking_pair_count=0,
            semantic=zero,
            residue_ranking=rank_loss,
            residue_ranking_pair_count=pair_count,
            residue_ranking_skipped_sample_count=skipped_count,
        )

    _joint_response.structural_response_loss_from_batch = patched_structural_response_loss_from_batch
    trainer_our.structural_response_loss_from_batch = patched_structural_response_loss_from_batch


def install_hsr_dti(hsr_cfg: Mapping | None = None) -> None:
    """Install HSR-DTI radial-angular decomposition and hierarchical supervision hooks."""
    cfg = dict(hsr_cfg or {})

    if os.environ.get("FORCE_CPU_PICKLE_LOAD", "0").strip() in {"1", "true", "True"}:
        import torch.storage as _ts
        _ts._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)

    gamma_init = float(os.environ.get("RESPONSE_ATTN_BIAS_INIT", cfg.get("response_attn_bias_init", 0.30)))
    gamma_lr_mult = float(os.environ.get("RESPONSE_ATTN_BIAS_LR_MULT", cfg.get("response_attn_bias_lr_mult", 10.0)))
    gamma_pos_default = "1" if cfg.get("response_attn_bias_positive", True) else "0"
    gamma_positive = os.environ.get("RESPONSE_ATTN_BIAS_POSITIVE", gamma_pos_default).strip() in {"1", "true", "True"}
    dir_lr_mult = float(os.environ.get("RA_DIR_LR_MULT", cfg.get("dir_lr_mult", 10.0)))

    install_radial_angular_patch(
        gamma_init=gamma_init,
        gamma_lr_mult=gamma_lr_mult,
        gamma_positive=gamma_positive,
        dir_lr_mult=dir_lr_mult,
    )

    _pfb.load_validated_protein_feature_cache = _cached_load_validated
    _conf_dataset._load_pickle = _cached_load_pickle
    _resp_obj.compute_pocket_residue_rank_loss = compute_disp_rank_angular_zscore

    struct_mode = str(os.environ.get("STRUCT_UPGRADE_MODE", cfg.get("struct_mode", "film_only_pure_rank"))).strip()
    pocket_w = float(os.environ.get("POCKET_CONTRAST_WEIGHT", cfg.get("pocket_contrast_weight", 1.0)))
    pocket_t = float(os.environ.get("POCKET_CONTRAST_TEMP", cfg.get("pocket_contrast_temp", 0.50)))
    intra_w = float(os.environ.get("INTRA_RANK_WEIGHT", cfg.get("intra_rank_weight", 1.0)))
    shuffle_salt = str(os.environ.get("RA_CA_SHUFFLE_SEED_SALT", cfg.get("ca_shuffle_seed_salt", ""))).strip()

    if struct_mode == "film_only_pure_rank":
        install_hierarchical_structural_loss_patch(
            shuffle_ca_residues=False,
            shuffle_pocket_mask=False,
            pocket_contrast_weight=pocket_w,
            pocket_contrast_temp=pocket_t,
            intra_rank_weight=intra_w,
        )
    elif struct_mode == "film_only_pure_rank_ca_shuffled_only":
        install_hierarchical_structural_loss_patch(
            shuffle_ca_residues=True,
            shuffle_pocket_mask=False,
            pocket_contrast_weight=pocket_w,
            pocket_contrast_temp=pocket_t,
            intra_rank_weight=intra_w,
            shuffle_salt=shuffle_salt,
        )
    elif struct_mode == "film_only_pure_rank_shuffled":
        install_hierarchical_structural_loss_patch(
            shuffle_ca_residues=True,
            shuffle_pocket_mask=True,
            pocket_contrast_weight=pocket_w,
            pocket_contrast_temp=pocket_t,
            intra_rank_weight=intra_w,
            shuffle_salt=shuffle_salt,
        )
    elif struct_mode != "none":
        raise ValueError(f"Unsupported struct_mode={struct_mode!r}")
