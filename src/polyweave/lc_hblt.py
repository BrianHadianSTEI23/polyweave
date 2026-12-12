"""Experiment E2: Minimal Trainable LC-HBLT Proof-of-Concept and Controlled Baselines.

Implements a compact, CPU-compatible, deterministic PyTorch proof-of-concept of the
Language-Conditioned Hierarchical Byte Latent Transformer (LC-HBLT) alongside:
- ``ByteFlat``: shared byte encoder without hierarchical factorization.
- ``LC-HBLT-SharedPatch``: LC-HBLT with shared (non-language-conditioned) patching.
- ``LC-HBLT-NoHier``: LC-HBLT with hierarchical predictive loss disabled (lambda_h = 0).
- ``LC-HBLT``: full proposed prototype with Level-0 FiLM + language-conditioned patching,
  Level-1 shared/specific factorization + causal latent prediction, and Level-2
  proposition/pragmatic factorization + proposition-level multi-positive alignment.

SCIENTIFIC & INTEGRITY INVARIANTS:
- Inputs to all models are strictly raw UTF-8 byte values (0..255) and language ID
  (``id`` / ``en``). No target labels, ``pair_id``, ``proposition_id``, or ``scenario_id``
  ever enter the model forward pass.
- Because Stage A E1 outputs store per-record patch statistics rather than per-byte
  entropy arrays, dynamic patching uses an explicitly labeled training-fold bigram
  byte-surprisal proxy estimated strictly on training bytes and constrained to valid
  UTF-8 codepoint boundaries. It does NOT claim to reproduce ``facebook/blt-entropy``.
- Cross-lingual alignment and retrieval strictly use canonical ``proposition_id``
  multi-positive semantics and single-fold encoding across the fixed 9-candidate
  exact-pair English bank (never mixing fold-specific encoders).
- Pragmatic evaluation uses training-only class-support filtering (min support = 2)
  with explicit excluded counts, coverage, and matched shuffled-label controls.
"""

from __future__ import annotations

import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blt_pilot import (
    _aggregate_fold_retrieval_results,
    _build_proposition_positive_mask,
    _fit_ridge_classifier,
    _predict_ridge_classifier,
)
from .dataset import load_jsonl_records
from .schema import PolyWeaveRecord
from .validation import get_eligible_alignment_pairs, get_researcher_pilot_alignment_pairs

LANG_TO_IDX: dict[str, int] = {"id": 0, "en": 1}
PRAGMATIC_ATTRS: tuple[str, ...] = (
    "directness",
    "register_verified",
    "social_relationship_verified",
)


@dataclass(frozen=True)
class LCHBLTConfig:
    """Fixed, pre-registered E2 training and architecture configuration (no sweeping)."""

    d_byte: int = 32
    d_lang: int = 16
    d_local: int = 32
    d_level1_shared: int = 16
    d_level1_specific: int = 16
    d_prop: int = 16
    d_prag: int = 16
    d_flat_hidden: int = 64
    d_flat_latent: int = 32
    patch_quantile: float = 0.65
    max_patch_bytes: int = 8
    epochs: int = 40
    lr: float = 3e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    temperature: float = 0.2
    lambda_hier: float = 0.5
    alpha_content: float = 1.0
    beta_pragmatic: float = 1.0
    gamma_reg: float = 0.2
    ridge_l2_reg: float = 1.0
    min_train_class_support: int = 2
    seed: int = 42


def set_deterministic_seed(seed: int) -> None:
    """Set deterministic CPU seeds and single-thread execution for fast tiny-tensor CPU determinism."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


# ---------------------------------------------------------------------------
# UTF-8-Safe Training-Fold Byte-Surprisal Proxy Patcher
# ---------------------------------------------------------------------------


def utf8_codepoint_start_indices(raw_bytes: bytes) -> list[int]:
    """Return all byte offsets where a valid UTF-8 codepoint begins.

    Validates that ``raw_bytes`` decodes cleanly as UTF-8 so patches formed between
    consecutive codepoint starts can NEVER split a multibyte character.
    """
    raw_bytes.decode("utf-8")
    return [i for i, b in enumerate(raw_bytes) if (b & 0xC0) != 0x80]


class ByteSurprisalPatcher:
    """Lightweight Laplace-smoothed bigram byte-surprisal proxy estimated strictly on
    training-fold UTF-8 bytes, with hard UTF-8 codepoint boundary enforcement.

    NOTE: This is an explicit training-fold proxy for H1 patching comparisons, NOT
    a reproduction of Meta's pretrained ``facebook/blt-entropy`` neural model.
    """

    def __init__(
        self,
        language_conditioned: bool = True,
        quantile: float = 0.65,
        max_patch_bytes: int = 8,
        smoothing: float = 0.5,
    ) -> None:
        self.language_conditioned = language_conditioned
        self.quantile = quantile
        self.max_patch_bytes = max_patch_bytes
        self.smoothing = smoothing
        self._bigram_logp: dict[str, np.ndarray] = {}
        self._unigram_logp: dict[str, np.ndarray] = {}
        self._thresholds: dict[str, float] = {}
        self._fitted = False

    def _fit_single_lm(self, byte_seqs: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
        uni = np.full(256, self.smoothing, dtype=np.float64)
        bi = np.full((256, 256), self.smoothing, dtype=np.float64)
        for seq in byte_seqs:
            if not seq:
                continue
            arr = np.frombuffer(seq, dtype=np.uint8)
            np.add.at(uni, arr, 1.0)
            if len(arr) > 1:
                np.add.at(bi, (arr[:-1], arr[1:]), 1.0)
        uni_logp = np.log(uni / uni.sum())
        bi_logp = np.log(bi / bi.sum(axis=1, keepdims=True))
        return uni_logp, bi_logp

    def _byte_surprisals(self, raw_bytes: bytes, key: str) -> np.ndarray:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        uni_logp = self._unigram_logp[key]
        bi_logp = self._bigram_logp[key]
        out = np.empty(len(arr), dtype=np.float64)
        if len(arr) == 0:
            return out
        out[0] = -uni_logp[arr[0]]
        if len(arr) > 1:
            out[1:] = -bi_logp[arr[:-1], arr[1:]]
        return out

    def fit(self, train_records: list[PolyWeaveRecord]) -> "ByteSurprisalPatcher":
        """Fit surprisal tables and threshold(s) strictly on training-fold records."""
        if not train_records:
            raise ValueError("Cannot fit ByteSurprisalPatcher on empty training records.")

        if self.language_conditioned:
            by_lang: dict[str, list[bytes]] = defaultdict(list)
            for r in train_records:
                by_lang[r.language].append(r.text.encode("utf-8"))
            all_seqs = [r.text.encode("utf-8") for r in train_records]
            uni_all, bi_all = self._fit_single_lm(all_seqs)
            self._unigram_logp["__fallback__"] = uni_all
            self._bigram_logp["__fallback__"] = bi_all
            for lang, seqs in by_lang.items():
                uni_l, bi_l = self._fit_single_lm(seqs)
                self._unigram_logp[lang] = uni_l
                self._bigram_logp[lang] = bi_l
                cp_surps: list[float] = []
                for seq in seqs:
                    surp = self._byte_surprisals(seq, lang)
                    for idx in utf8_codepoint_start_indices(seq):
                        if idx > 0:
                            cp_surps.append(float(surp[idx]))
                self._thresholds[lang] = (
                    float(np.quantile(cp_surps, self.quantile)) if cp_surps else 3.0
                )
        else:
            all_seqs = [r.text.encode("utf-8") for r in train_records]
            uni_all, bi_all = self._fit_single_lm(all_seqs)
            self._unigram_logp["shared"] = uni_all
            self._bigram_logp["shared"] = bi_all
            cp_surps = []
            for seq in all_seqs:
                surp = self._byte_surprisals(seq, "shared")
                for idx in utf8_codepoint_start_indices(seq):
                    if idx > 0:
                        cp_surps.append(float(surp[idx]))
            self._thresholds["shared"] = (
                float(np.quantile(cp_surps, self.quantile)) if cp_surps else 3.0
            )
        self._fitted = True
        return self

    def patch_spans(self, raw_bytes: bytes, language: str) -> list[tuple[int, int]]:
        """Partition ``raw_bytes`` into contiguous UTF-8-safe ``(start, end)`` byte spans."""
        if not self._fitted:
            raise RuntimeError("ByteSurprisalPatcher must be fitted on training data before patching.")
        n = len(raw_bytes)
        if n == 0:
            return []
        cp_starts = utf8_codepoint_start_indices(raw_bytes)
        key = language if (self.language_conditioned and language in self._thresholds) else (
            "__fallback__" if self.language_conditioned else "shared"
        )
        thr = self._thresholds.get(key, self._thresholds.get("shared", 3.0))
        surp = self._byte_surprisals(raw_bytes, key)

        spans: list[tuple[int, int]] = []
        patch_start = 0
        for idx in cp_starts[1:]:
            if (surp[idx] > thr) or ((idx - patch_start) >= self.max_patch_bytes):
                spans.append((patch_start, idx))
                patch_start = idx
        if patch_start < n:
            spans.append((patch_start, n))
        return spans


# ---------------------------------------------------------------------------
# Differentiable Losses (PyTorch, exact L2 normalization & multi-positive InfoNCE)
# ---------------------------------------------------------------------------


def torch_multi_positive_infonce(
    z_id: torch.Tensor,
    z_en: torch.Tensor,
    pos_mask: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """Symmetric multi-positive InfoNCE over canonical proposition_id groups.

    ``pos_mask`` is a boolean ``(N, N)`` tensor where ``True`` marks pairs sharing
    the same ``proposition_id``. Both ``i -> e`` and ``e -> i`` directions are averaged.
    """
    if z_id.shape[0] < 2:
        return z_id.new_tensor(0.0)
    zn_id = F.normalize(z_id, p=2, dim=-1, eps=1e-8)
    zn_en = F.normalize(z_en, p=2, dim=-1, eps=1e-8)
    logits = (zn_id @ zn_en.T) / temperature

    neg_inf = torch.tensor(float("-inf"), dtype=logits.dtype, device=logits.device)

    # Direction i -> e
    log_denom_i2e = torch.logsumexp(logits, dim=1)
    log_num_i2e = torch.logsumexp(torch.where(pos_mask, logits, neg_inf), dim=1)
    loss_i2e = -(log_num_i2e - log_denom_i2e).mean()

    # Direction e -> i
    logits_t = logits.T
    mask_t = pos_mask.T
    log_denom_e2i = torch.logsumexp(logits_t, dim=1)
    log_num_e2i = torch.logsumexp(torch.where(mask_t, logits_t, neg_inf), dim=1)
    loss_e2i = -(log_num_e2i - log_denom_e2i).mean()

    return 0.5 * (loss_i2e + loss_e2i)


def torch_separation_and_anticollapse_reg(
    z_prop: torch.Tensor,
    z_prag: torch.Tensor,
    var_floor: float = 0.5,
) -> torch.Tensor:
    """Penalize linear cross-covariance between shared proposition and pragmatic latents
    plus a VICReg-style standard-deviation floor to prevent latent collapse.
    """
    n = z_prop.shape[0]
    if n < 2:
        return z_prop.new_tensor(0.0)
    zp = z_prop - z_prop.mean(dim=0, keepdim=True)
    zg = z_prag - z_prag.mean(dim=0, keepdim=True)
    zp_n = F.normalize(zp, p=2, dim=0, eps=1e-6)
    zg_n = F.normalize(zg, p=2, dim=0, eps=1e-6)
    cross_corr = zp_n.T @ zg_n
    orth_pen = (cross_corr ** 2).mean()

    std_p = torch.sqrt(zp.var(dim=0, unbiased=False) + 1e-4)
    std_g = torch.sqrt(zg.var(dim=0, unbiased=False) + 1e-4)
    var_pen = F.relu(var_floor - std_p).mean() + F.relu(var_floor - std_g).mean()
    return orth_pen + 0.5 * var_pen


# ---------------------------------------------------------------------------
# Minimal Trainable Models: ByteFlat and LC-HBLT
# ---------------------------------------------------------------------------


class CausalTemporalEncoder(nn.Module):
    """Lightweight strictly-causal 2-layer dilated 1D temporal encoder.

    Left-only padding ``(kernel_size - 1) * dilation`` guarantees that output at
    position ``t`` depends strictly on inputs ``<= t`` (zero future leakage),
    while executing orders of magnitude faster on CPU than sequential byte-step RNNs.
    """

    def __init__(self, d_in: int, d_out: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.pad1 = kernel_size - 1
        self.conv1 = nn.Conv1d(d_in, d_out, kernel_size=kernel_size, dilation=1)
        self.norm1 = nn.LayerNorm(d_out)
        self.pad2 = (kernel_size - 1) * 2
        self.conv2 = nn.Conv1d(d_out, d_out, kernel_size=kernel_size, dilation=2)
        self.norm2 = nn.LayerNorm(d_out)
        self.in_proj = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, d_in) -> returns (T, d_out)
        xt = x.transpose(0, 1).unsqueeze(0)  # (1, d_in, T)
        h1 = self.conv1(F.pad(xt, (self.pad1, 0))).squeeze(0).transpose(0, 1)  # (T, d_out)
        h1 = self.norm1(F.gelu(h1) + self.in_proj(x))
        h1t = h1.transpose(0, 1).unsqueeze(0)
        h2 = self.conv2(F.pad(h1t, (self.pad2, 0))).squeeze(0).transpose(0, 1)
        return self.norm2(F.gelu(h2) + h1)


class ByteFlatModel(nn.Module):
    """Flat shared byte baseline without language conditioning, patching, or hierarchy."""

    def __init__(self, cfg: LCHBLTConfig, pragmatic_vocab: dict[str, list[str]]) -> None:
        super().__init__()
        self.cfg = cfg
        self.pragmatic_vocab = pragmatic_vocab
        self.byte_embed = nn.Embedding(256, cfg.d_byte)
        self.encoder = CausalTemporalEncoder(cfg.d_byte, cfg.d_flat_hidden, kernel_size=3)
        self.byte_ar_head = nn.Linear(cfg.d_flat_hidden, 256)
        self.latent_proj = nn.Linear(cfg.d_flat_hidden, cfg.d_flat_latent)
        self.prag_heads = nn.ModuleDict(
            {
                attr: nn.Linear(cfg.d_flat_latent, len(classes))
                for attr, classes in pragmatic_vocab.items()
                if len(classes) >= 2
            }
        )

    def forward_utterance(
        self,
        byte_ids: torch.Tensor,
        lang_idx: int,
        patch_spans: list[tuple[int, int]] | None = None,
    ) -> dict[str, torch.Tensor]:
        del lang_idx, patch_spans  # ByteFlat ignores language ID and patch boundaries
        x = self.byte_embed(byte_ids)  # (T, d_byte)
        h = self.encoder(x)  # (T, d_flat_hidden)
        ar_logits = self.byte_ar_head(h)  # (T, 256)
        z = self.latent_proj(h.mean(dim=0))  # (d_flat_latent,)
        prag_logits = {attr: head(z) for attr, head in self.prag_heads.items()}
        return {
            "ar_logits": ar_logits,
            "z_proposition": z,
            "z_pragmatic": z,
            "prag_logits": prag_logits,
            "hier_loss": z.new_tensor(0.0),
            "next_patch_loss": z.new_tensor(0.0),
        }


class LCHBLTModel(nn.Module):
    """Minimal trainable proof-of-concept of LC-HBLT (Levels 0, 1, 2).

    - Level 0: shared 256-byte embedding + shared causal local temporal encoder +
      language FiLM adapter + next-byte AR decoder + UTF-8-safe patch pooling.
    - Level 1: causal patch temporal encoder factorized into
      [z_shared^(1), z_specific,l^(1)] with causal stop-gradient next-patch latent
      predictor P_1.
    - Level 2: communicative abstraction [z_proposition^(2), z_pragmatic,l,c^(2)]
      with causal half-utterance longer-horizon predictor P_2 and per-language
      pragmatic classification heads operating strictly on z_pragmatic^(2).
    """

    def __init__(
        self,
        cfg: LCHBLTConfig,
        pragmatic_vocab_by_lang: dict[str, dict[str, list[str]]],
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.pragmatic_vocab_by_lang = pragmatic_vocab_by_lang
        d_l1 = cfg.d_level1_shared + cfg.d_level1_specific

        # Level 0: shared 256-byte substrate + language FiLM adapter
        self.byte_embed = nn.Embedding(256, cfg.d_byte)
        self.lang_embed = nn.Embedding(2, cfg.d_lang)
        self.local_encoder = CausalTemporalEncoder(cfg.d_byte, cfg.d_local, kernel_size=3)
        self.l0_film = nn.Linear(cfg.d_lang, 2 * cfg.d_local)
        nn.init.zeros_(self.l0_film.weight)
        nn.init.zeros_(self.l0_film.bias)
        self.byte_ar_head = nn.Linear(cfg.d_local, 256)

        # Level 1: causal patch encoder + shared / language-specific factorization
        self.patch_encoder = CausalTemporalEncoder(cfg.d_local, d_l1, kernel_size=3)
        self.l1_shared_proj = nn.Linear(d_l1, cfg.d_level1_shared)
        self.l1_specific_proj = nn.Linear(d_l1, cfg.d_level1_specific)
        self.l1_spec_film = nn.Linear(cfg.d_lang, 2 * cfg.d_level1_specific)
        nn.init.zeros_(self.l1_spec_film.weight)
        nn.init.zeros_(self.l1_spec_film.bias)

        # Hierarchical predictor P_1: z_m^(1) -> sg(z_{m+1}^(1)) (strictly causal)
        self.p1_predictor = nn.Sequential(
            nn.Linear(d_l1, d_l1),
            nn.GELU(),
            nn.Linear(d_l1, d_l1),
        )

        # Level 2: proposition (from shared L1 only) + pragmatic (from specific L1 + internal context)
        self.l2_prop_proj = nn.Linear(cfg.d_level1_shared, cfg.d_prop)
        self.l2_prag_proj = nn.Linear(cfg.d_level1_specific + cfg.d_local, cfg.d_prag)
        self.l2_prag_film = nn.Linear(cfg.d_lang, 2 * cfg.d_prag)
        nn.init.zeros_(self.l2_prag_film.weight)
        nn.init.zeros_(self.l2_prag_film.bias)

        # Longer-horizon hierarchical predictor P_2: first-half L1 prefix -> sg(second-half L2)
        d_l2 = cfg.d_prop + cfg.d_prag
        self.p2_predictor = nn.Sequential(
            nn.Linear(d_l1, d_l2),
            nn.GELU(),
            nn.Linear(d_l2, d_l2),
        )

        # Language-conditioned pragmatic heads on z_pragmatic^(2) only
        self.prag_heads = nn.ModuleDict()
        for lang in ("id", "en"):
            lang_heads = nn.ModuleDict()
            for attr, classes in pragmatic_vocab_by_lang.get(lang, {}).items():
                if len(classes) >= 2:
                    lang_heads[attr] = nn.Linear(cfg.d_prag, len(classes))
            self.prag_heads[lang] = lang_heads

    def _compute_level2(
        self,
        z1_shared_seq: torch.Tensor,
        z1_spec_seq: torch.Tensor,
        c_internal: torch.Tensor,
        e_lang: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_prop = self.l2_prop_proj(z1_shared_seq.mean(dim=0))
        prag_in = torch.cat([z1_spec_seq.mean(dim=0), c_internal], dim=-1)
        prag_raw = self.l2_prag_proj(prag_in)
        gamma_2, beta_2 = self.l2_prag_film(e_lang).chunk(2, dim=-1)
        z_prag = (1.0 + gamma_2) * prag_raw + beta_2
        return z_prop, z_prag

    def forward_utterance(
        self,
        byte_ids: torch.Tensor,
        lang_idx: int,
        patch_spans: list[tuple[int, int]],
    ) -> dict[str, torch.Tensor]:
        device = byte_ids.device
        lang_name = "id" if lang_idx == 0 else "en"
        e_lang = self.lang_embed(torch.tensor(lang_idx, dtype=torch.long, device=device))

        # Level 0: shared byte embeddings -> shared causal local encoder -> FiLM adapter
        x = self.byte_embed(byte_ids)  # (T, d_byte)
        h_local = self.local_encoder(x)  # (T, d_local)
        gamma_0, beta_0 = self.l0_film(e_lang).chunk(2, dim=-1)
        h_adapted = (1.0 + gamma_0) * h_local + beta_0  # (T, d_local)
        ar_logits = self.byte_ar_head(h_adapted)  # (T, 256)

        # Aggregate Level-0 adapted byte states into UTF-8-safe patches
        if not patch_spans:
            patch_spans = [(0, byte_ids.shape[0])]
        patch_vecs = torch.stack([h_adapted[s:e].mean(dim=0) for s, e in patch_spans], dim=0)  # (M, d_local)

        # Level 1: causal patch encoder -> [z_shared^(1), z_specific,l^(1)]
        h_patch = self.patch_encoder(patch_vecs)  # (M, d_l1)
        z1_shared = self.l1_shared_proj(h_patch)  # (M, d_l1_shared)
        gamma_1, beta_1 = self.l1_spec_film(e_lang).chunk(2, dim=-1)
        z1_specific = (1.0 + gamma_1) * self.l1_specific_proj(h_patch) + beta_1  # (M, d_l1_specific)
        z1_full = torch.cat([z1_shared, z1_specific], dim=-1)  # (M, d_l1)

        # Level 1 causal predictive objective: predict sg(z_{m+1}^(1)) from z_m^(1)
        # Because local_encoder and patch_encoder are strictly causal, z1_full[m] uses ONLY patches <= m.
        m_patches = z1_full.shape[0]
        if m_patches >= 2:
            pred_next_z1 = F.normalize(self.p1_predictor(z1_full[:-1]), p=2, dim=-1, eps=1e-8)
            target_next_z1 = F.normalize(z1_full[1:].detach(), p=2, dim=-1, eps=1e-8)
            next_patch_loss = ((pred_next_z1 - target_next_z1) ** 2).sum(dim=-1).mean()
        else:
            next_patch_loss = z1_full.new_tensor(0.0)

        # Level 2: communicative abstraction [z_proposition^(2), z_pragmatic,l,c^(2)]
        c_internal = h_adapted.mean(dim=0)  # purely internal sequence context (zero label leakage)
        z_prop, z_prag = self._compute_level2(z1_shared, z1_specific, c_internal, e_lang)

        # Level 2 longer-horizon causal predictive objective:
        # predict sg(second-half Level-2 summary) from first-half causal prefix state z1_full[mid - 1].
        if m_patches >= 4:
            mid = m_patches // 2
            ctx_prefix = z1_full[mid - 1]  # depends strictly on patches 0..mid-1
            second_half_byte_start = patch_spans[mid][0]
            c_second = h_adapted[second_half_byte_start:].mean(dim=0)
            zp_2nd, zg_2nd = self._compute_level2(
                z1_shared[mid:], z1_specific[mid:], c_second, e_lang
            )
            target_l2 = F.normalize(torch.cat([zp_2nd, zg_2nd], dim=-1).detach(), p=2, dim=-1, eps=1e-8)
            pred_l2 = F.normalize(self.p2_predictor(ctx_prefix), p=2, dim=-1, eps=1e-8)
            horizon_loss = ((pred_l2 - target_l2) ** 2).sum()
        else:
            horizon_loss = z1_full.new_tensor(0.0)

        hier_loss = next_patch_loss + 0.5 * horizon_loss

        prag_logits = {
            attr: head(z_prag) for attr, head in self.prag_heads[lang_name].items()
        }
        return {
            "ar_logits": ar_logits,
            "z_level1_shared": z1_shared,
            "z_level1_specific": z1_specific,
            "z_proposition": z_prop,
            "z_pragmatic": z_prag,
            "prag_logits": prag_logits,
            "hier_loss": hier_loss,
            "next_patch_loss": next_patch_loss,
            "horizon_loss": horizon_loss,
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Metrics Helpers (Macro-F1, Proposition Retrieval, Representation Separation)
# ---------------------------------------------------------------------------


def compute_macro_f1(y_true: list[str], y_pred: list[str]) -> float | None:
    """Compute unweighted Macro-F1 across all classes present in ``y_true``."""
    classes = sorted(set(y_true))
    if len(classes) < 2:
        return None
    f1s: list[float] = []
    for cls in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return round(sum(f1s) / len(f1s), 4)


def _evaluate_encoded_retrieval(
    z_queries: np.ndarray,
    query_pair_ids: list[str],
    query_prop_ids: list[str],
    z_cand_bank: np.ndarray,
    cand_pair_ids: list[str],
    cand_prop_ids: list[str],
) -> list[dict[str, Any]]:
    """Proposition-level multi-positive retrieval inside a single fold encoder space."""
    zq = z_queries / np.maximum(np.linalg.norm(z_queries, axis=-1, keepdims=True), 1e-8)
    zc = z_cand_bank / np.maximum(np.linalg.norm(z_cand_bank, axis=-1, keepdims=True), 1e-8)
    sim = zq @ zc.T
    n_cand = len(cand_pair_ids)
    out: list[dict[str, Any]] = []
    for i, (pid, q_prop) in enumerate(zip(query_pair_ids, query_prop_ids)):
        pos_idx = [j for j, cp in enumerate(cand_prop_ids) if cp == q_prop]
        neg_idx = [j for j, cp in enumerate(cand_prop_ids) if cp != q_prop]
        if not pos_idx:
            raise ValueError(f"Query {pid} ({q_prop}) has no relevant candidate in English bank.")
        row = sim[i]
        pos_sims = [float(row[j]) for j in pos_idx]
        neg_sims = [float(row[j]) for j in neg_idx]
        best_pos = max(pos_sims)
        rank = 1 + int(np.sum(row > best_pos))
        out.append(
            {
                "pair_id": pid,
                "proposition_id": q_prop,
                "rank": rank,
                "n_relevant_candidates": len(pos_idx),
                "pos_cosines": pos_sims,
                "neg_cosines": neg_sims,
                "n_candidates": n_cand,
            }
        )
    return out


def _representation_separation_stats(z_prop_mat: np.ndarray, z_prag_mat: np.ndarray) -> dict[str, float]:
    """Measure linear independence between utterance-level z_proposition and z_pragmatic."""
    zp = z_prop_mat - z_prop_mat.mean(axis=0, keepdims=True)
    zg = z_prag_mat - z_prag_mat.mean(axis=0, keepdims=True)
    zp_n = zp / np.maximum(np.linalg.norm(zp, axis=0, keepdims=True), 1e-8)
    zg_n = zg / np.maximum(np.linalg.norm(zg, axis=0, keepdims=True), 1e-8)
    corr = zp_n.T @ zg_n
    return {
        "mean_abs_cross_corr": round(float(np.mean(np.abs(corr))), 4),
        "frobenius_cross_corr": round(float(np.linalg.norm(corr, ord="fro")), 4),
    }


# ---------------------------------------------------------------------------
# Single-Fold Training & Evaluation for One Variant
# ---------------------------------------------------------------------------


def _next_byte_nll_loss(ar_logits: torch.Tensor, byte_ids: torch.Tensor) -> torch.Tensor:
    """Autoregressive next-byte negative log-likelihood in nats/byte."""
    if byte_ids.shape[0] < 2:
        return ar_logits.new_tensor(0.0)
    return F.cross_entropy(ar_logits[:-1], byte_ids[1:])


def _train_and_eval_variant_loso(
    variant_name: str,
    records: list[PolyWeaveRecord],
    cfg: LCHBLTConfig,
) -> dict[str, Any]:
    """Train and evaluate one E2 model variant across all 6 LOSO scenario folds."""
    t_variant_start = time.perf_counter()
    human_records = [r for r in records if not r.is_provisional]
    pilot_pairs = sorted(get_researcher_pilot_alignment_pairs(records), key=lambda p: p[0].pair_id)
    scenarios = sorted({r.scenario_id for r in human_records})

    cand_en_records = [p[1] for p in pilot_pairs]
    cand_pair_ids = [p[0].pair_id for p in pilot_pairs]
    cand_prop_ids = [p[1].proposition_id for p in pilot_pairs]

    pairs_by_scenario: dict[str, list[tuple[PolyWeaveRecord, PolyWeaveRecord]]] = defaultdict(list)
    for id_rec, en_rec in pilot_pairs:
        pairs_by_scenario[id_rec.scenario_id].append((id_rec, en_rec))

    is_flat = variant_name == "ByteFlat"
    use_lang_patch = variant_name in ("LC-HBLT", "LC-HBLT-NoHier")
    lambda_h = 0.0 if variant_name in ("ByteFlat", "LC-HBLT-NoHier") else cfg.lambda_hier

    rng_ctrl = np.random.default_rng(cfg.seed + 2000)

    fold_logs: list[dict[str, Any]] = []
    all_retrieval_q: list[dict[str, Any]] = []
    all_shuf_retrieval_q: list[dict[str, Any]] = []
    val_byte_nlls: list[float] = []
    val_byte_nlls_by_lang: dict[str, list[float]] = {"id": [], "en": []}
    val_next_patch_losses: list[float] = []
    val_patch_stats_by_lang: dict[str, list[dict[str, float]]] = {"id": [], "en": []}
    oof_z_prop_all: list[np.ndarray] = []
    oof_z_prag_all: list[np.ndarray] = []

    prag_agg: dict[str, dict[str, Any]] = {
        a: {
            "y_true": [],
            "y_pred": [],
            "y_pred_shuffled": [],
            "n_total_validation": 0,
            "n_excluded_unsupported": 0,
            "by_lang": {
                "id": {"n_total": 0, "n_evaluated": 0, "n_excluded": 0},
                "en": {"n_total": 0, "n_evaluated": 0, "n_excluded": 0},
            },
        }
        for a in PRAGMATIC_ATTRS
    }
    param_count_recorded: int | None = None

    for fold_idx, val_scenario in enumerate(scenarios):
        fold_t0 = time.perf_counter()
        set_deterministic_seed(cfg.seed + fold_idx)

        train_recs = [r for r in human_records if r.scenario_id != val_scenario]
        val_recs = [r for r in human_records if r.scenario_id == val_scenario]

        # Strict zero-leakage assertions (scenario, pair, and proposition groups)
        assert {r.scenario_id for r in train_recs}.isdisjoint({r.scenario_id for r in val_recs})
        assert {r.pair_id for r in train_recs}.isdisjoint({r.pair_id for r in val_recs})
        assert {r.proposition_id for r in train_recs}.isdisjoint({r.proposition_id for r in val_recs})

        train_pairs = [p for sc, plist in pairs_by_scenario.items() if sc != val_scenario for p in plist]
        val_pairs = pairs_by_scenario.get(val_scenario, [])

        # Fit UTF-8-safe byte-surprisal proxy patcher STRICTLY on training fold
        patcher = ByteSurprisalPatcher(
            language_conditioned=use_lang_patch,
            quantile=cfg.patch_quantile,
            max_patch_bytes=cfg.max_patch_bytes,
        ).fit(train_recs)

        # Precompute byte tensors & training-fold patch spans (never passing labels/IDs into model)
        byte_cache: dict[str, torch.Tensor] = {}
        span_cache: dict[str, list[tuple[int, int]]] = {}
        for r in human_records:
            raw = r.text.encode("utf-8")
            byte_cache[r.record_id] = torch.tensor(list(raw), dtype=torch.long)
            span_cache[r.record_id] = patcher.patch_spans(raw, r.language)

        # Determine supported training classes strictly from training fold (min support >= 2)
        if is_flat:
            supported_vocab_pooled: dict[str, list[str]] = {}
            for attr in PRAGMATIC_ATTRS:
                cnts = Counter(
                    str(getattr(r.pragmatic_annotations, attr))
                    for r in train_recs
                    if getattr(r.pragmatic_annotations, attr) is not None
                )
                supported_vocab_pooled[attr] = sorted(
                    c for c, cnt in cnts.items() if cnt >= cfg.min_train_class_support
                )
            model: nn.Module = ByteFlatModel(cfg, supported_vocab_pooled)
        else:
            supported_vocab_by_lang: dict[str, dict[str, list[str]]] = {"id": {}, "en": {}}
            for lang in ("id", "en"):
                tr_l = [r for r in train_recs if r.language == lang]
                for attr in PRAGMATIC_ATTRS:
                    cnts = Counter(
                        str(getattr(r.pragmatic_annotations, attr))
                        for r in tr_l
                        if getattr(r.pragmatic_annotations, attr) is not None
                    )
                    supported_vocab_by_lang[lang][attr] = sorted(
                        c for c, cnt in cnts.items() if cnt >= cfg.min_train_class_support
                    )
            model = LCHBLTModel(cfg, supported_vocab_by_lang)

        param_count_recorded = count_parameters(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        # Build canonical proposition_id multi-positive mask for training exact pairs
        tr_prop_ids = [p[0].proposition_id for p in train_pairs]
        pos_mask_np = _build_proposition_positive_mask(tr_prop_ids, tr_prop_ids, len(train_pairs))
        pos_mask_t = torch.tensor(pos_mask_np, dtype=torch.bool)

        # Training loop (full-batch over the 20 training utterances per epoch; deterministic)
        model.train()
        final_train_losses: dict[str, float] = {}
        for _epoch in range(cfg.epochs):
            optimizer.zero_grad()
            outs_by_id: dict[str, dict[str, torch.Tensor]] = {}
            ar_losses: list[torch.Tensor] = []
            hier_losses: list[torch.Tensor] = []
            prag_losses: list[torch.Tensor] = []

            for r in train_recs:
                out = model.forward_utterance(
                    byte_cache[r.record_id], LANG_TO_IDX[r.language], span_cache[r.record_id]
                )
                outs_by_id[r.record_id] = out
                ar_losses.append(_next_byte_nll_loss(out["ar_logits"], byte_cache[r.record_id]))
                hier_losses.append(out["hier_loss"])

                for attr in PRAGMATIC_ATTRS:
                    lbl = getattr(r.pragmatic_annotations, attr)
                    if lbl is None:
                        continue
                    lbl_s = str(lbl)
                    vocab = (
                        supported_vocab_pooled[attr]
                        if is_flat
                        else supported_vocab_by_lang[r.language][attr]
                    )
                    if len(vocab) >= 2 and lbl_s in vocab and attr in out["prag_logits"]:
                        tgt = torch.tensor(vocab.index(lbl_s), dtype=torch.long)
                        prag_losses.append(F.cross_entropy(out["prag_logits"][attr].unsqueeze(0), tgt.unsqueeze(0)))

            l_ar = torch.stack(ar_losses).mean()
            l_hier = torch.stack(hier_losses).mean() if hier_losses else l_ar.new_tensor(0.0)

            z_tr_id = torch.stack([outs_by_id[p[0].record_id]["z_proposition"] for p in train_pairs], dim=0)
            z_tr_en = torch.stack([outs_by_id[p[1].record_id]["z_proposition"] for p in train_pairs], dim=0)
            l_content = torch_multi_positive_infonce(
                z_tr_id, z_tr_en, pos_mask_t, temperature=cfg.temperature
            )

            l_prag = torch.stack(prag_losses).mean() if prag_losses else l_ar.new_tensor(0.0)

            if is_flat:
                z_all = torch.stack([outs_by_id[r.record_id]["z_proposition"] for r in train_recs], dim=0)
                std_z = torch.sqrt(z_all.var(dim=0, unbiased=False) + 1e-4)
                l_reg = F.relu(0.5 - std_z).mean()
            else:
                z_prop_all = torch.stack([outs_by_id[r.record_id]["z_proposition"] for r in train_recs], dim=0)
                z_prag_all = torch.stack([outs_by_id[r.record_id]["z_pragmatic"] for r in train_recs], dim=0)
                l_reg = torch_separation_and_anticollapse_reg(z_prop_all, z_prag_all)

            l_total = (
                l_ar
                + lambda_h * l_hier
                + cfg.alpha_content * l_content
                + cfg.beta_pragmatic * l_prag
                + cfg.gamma_reg * l_reg
            )
            assert torch.isfinite(l_total), f"Non-finite training loss in {variant_name} fold {val_scenario}"
            l_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            final_train_losses = {
                "total": round(float(l_total.item()), 4),
                "byte_ar": round(float(l_ar.item()), 4),
                "hierarchical": round(float(l_hier.item()), 4),
                "content": round(float(l_content.item()), 4),
                "pragmatic": round(float(l_prag.item()), 4),
                "regularization": round(float(l_reg.item()), 4),
            }

        # -------------------- Evaluation (torch.no_grad) --------------------
        model.eval()
        with torch.no_grad():
            eval_outs: dict[str, dict[str, torch.Tensor]] = {}
            for r in human_records:
                eval_outs[r.record_id] = model.forward_utterance(
                    byte_cache[r.record_id], LANG_TO_IDX[r.language], span_cache[r.record_id]
                )

            # Held-out next-byte NLL, bits-per-byte, next-patch loss, and patching telemetry (H1 & H4)
            fold_nlls: list[float] = []
            fold_next_patch: list[float] = []
            for r in val_recs:
                out = eval_outs[r.record_id]
                nll = float(_next_byte_nll_loss(out["ar_logits"], byte_cache[r.record_id]).item())
                assert math.isfinite(nll)
                fold_nlls.append(nll)
                val_byte_nlls.append(nll)
                val_byte_nlls_by_lang[r.language].append(nll)
                npl = float(out["next_patch_loss"].item())
                assert math.isfinite(npl)
                fold_next_patch.append(npl)
                val_next_patch_losses.append(npl)

                spans = span_cache[r.record_id]
                lengths = [e - s for s, e in spans]
                val_patch_stats_by_lang[r.language].append(
                    {
                        "utf8_bytes": float(len(r.text.encode("utf-8"))),
                        "patch_count": float(len(spans)),
                        "patch_len_mean": float(np.mean(lengths)) if lengths else 0.0,
                        "patch_len_max": float(max(lengths)) if lengths else 0.0,
                    }
                )
                oof_z_prop_all.append(out["z_proposition"].cpu().numpy().astype(np.float64))
                oof_z_prag_all.append(out["z_pragmatic"].cpu().numpy().astype(np.float64))

            # Proposition-level retrieval using THIS fold's single encoder across query & full 9-candidate bank
            fold_query_ranks: dict[str, int] = {}
            fold_shuf_ranks: dict[str, int] = {}
            if val_pairs:
                z_q_val = np.stack(
                    [eval_outs[p[0].record_id]["z_proposition"].cpu().numpy() for p in val_pairs]
                ).astype(np.float64)
                z_cand_en = np.stack(
                    [eval_outs[r.record_id]["z_proposition"].cpu().numpy() for r in cand_en_records]
                ).astype(np.float64)
                va_pair_ids = [p[0].pair_id for p in val_pairs]
                va_prop_ids = [p[0].proposition_id for p in val_pairs]

                fold_q = _evaluate_encoded_retrieval(
                    z_queries=z_q_val,
                    query_pair_ids=va_pair_ids,
                    query_prop_ids=va_prop_ids,
                    z_cand_bank=z_cand_en,
                    cand_pair_ids=cand_pair_ids,
                    cand_prop_ids=cand_prop_ids,
                )
                all_retrieval_q.extend(fold_q)
                fold_query_ranks = {q["pair_id"]: int(q["rank"]) for q in fold_q}

                # Proposition-group-preserving shuffled control: permute candidate bank's proposition labels
                # by whole proposition blocks (preserving group membership) and evaluate rank under null mapping
                uniq_cand_props = sorted(set(cand_prop_ids))
                perm_p = rng_ctrl.permutation(len(uniq_cand_props))
                if len(uniq_cand_props) >= 2 and np.array_equal(perm_p, np.arange(len(uniq_cand_props))):
                    perm_p = np.roll(perm_p, 1)
                shuf_map = {
                    uniq_cand_props[i]: uniq_cand_props[int(perm_p[i])]
                    for i in range(len(uniq_cand_props))
                }
                shuf_cand_props = [shuf_map[cp] for cp in cand_prop_ids]
                fold_q_shuf = _evaluate_encoded_retrieval(
                    z_queries=z_q_val,
                    query_pair_ids=va_pair_ids,
                    query_prop_ids=va_prop_ids,
                    z_cand_bank=z_cand_en,
                    cand_pair_ids=cand_pair_ids,
                    cand_prop_ids=shuf_cand_props,
                )
                all_shuf_retrieval_q.extend(fold_q_shuf)
                fold_shuf_ranks = {q["pair_id"]: int(q["rank"]) for q in fold_q_shuf}

            # Pragmatic evaluation (training-only class-support filtering + matched shuffled-label control)
            fold_prag: dict[str, Any] = {}
            for attr in PRAGMATIC_ATTRS:
                tr_labeled = [r for r in train_recs if getattr(r.pragmatic_annotations, attr) is not None]
                va_labeled = [r for r in val_recs if getattr(r.pragmatic_annotations, attr) is not None]
                n_val_tot = len(va_labeled)
                prag_agg[attr]["n_total_validation"] += n_val_tot

                if is_flat:
                    valid_classes = supported_vocab_pooled[attr]
                    valid_set = set(valid_classes)
                    va_eval = [r for r in va_labeled if str(getattr(r.pragmatic_annotations, attr)) in valid_set]
                    for r in va_labeled:
                        prag_agg[attr]["by_lang"][r.language]["n_total"] += 1
                    if len(valid_classes) < 2 or not va_eval:
                        prag_agg[attr]["n_excluded_unsupported"] += n_val_tot
                        for r in va_labeled:
                            prag_agg[attr]["by_lang"][r.language]["n_excluded"] += 1
                        fold_prag[attr] = {
                            "evaluable": False,
                            "n_val_total": n_val_tot,
                            "n_val_evaluated": 0,
                            "n_val_excluded_unsupported": n_val_tot,
                            "coverage": 0.0 if n_val_tot > 0 else None,
                        }
                        continue

                    n_ex = n_val_tot - len(va_eval)
                    prag_agg[attr]["n_excluded_unsupported"] += n_ex
                    for r in va_eval:
                        prag_agg[attr]["by_lang"][r.language]["n_evaluated"] += 1
                    for r in va_labeled:
                        if str(getattr(r.pragmatic_annotations, attr)) not in valid_set:
                            prag_agg[attr]["by_lang"][r.language]["n_excluded"] += 1

                    # Real predictions from model's trained pragmatic head
                    y_va = [str(getattr(r.pragmatic_annotations, attr)) for r in va_eval]
                    preds = [
                        valid_classes[int(torch.argmax(eval_outs[r.record_id]["prag_logits"][attr]).item())]
                        for r in va_eval
                    ]
                    # Matched shuffled-label control on the exact same latent space & validation subset
                    tr_sub = [r for r in tr_labeled if str(getattr(r.pragmatic_annotations, attr)) in valid_set]
                    x_tr_z = np.stack(
                        [eval_outs[r.record_id]["z_pragmatic"].cpu().numpy() for r in tr_sub]
                    ).astype(np.float64)
                    y_tr_shuf = [str(getattr(r.pragmatic_annotations, attr)) for r in tr_sub]
                    rng_ctrl.shuffle(y_tr_shuf)
                    w_s, b_s = _fit_ridge_classifier(x_tr_z, y_tr_shuf, valid_classes, l2_reg=cfg.ridge_l2_reg)
                    x_va_z = np.stack(
                        [eval_outs[r.record_id]["z_pragmatic"].cpu().numpy() for r in va_eval]
                    ).astype(np.float64)
                    preds_s = _predict_ridge_classifier(x_va_z, w_s, b_s, valid_classes)
                else:
                    y_va, preds, preds_s = [], [], []
                    n_ex_fold = 0
                    for lang in ("id", "en"):
                        tr_l = [r for r in tr_labeled if r.language == lang]
                        va_l = [r for r in va_labeled if r.language == lang]
                        prag_agg[attr]["by_lang"][lang]["n_total"] += len(va_l)
                        cls_l = supported_vocab_by_lang[lang][attr]
                        cls_set = set(cls_l)
                        va_l_eval = [
                            r for r in va_l if str(getattr(r.pragmatic_annotations, attr)) in cls_set
                        ]
                        if len(cls_l) < 2 or not va_l_eval:
                            n_ex_fold += len(va_l)
                            prag_agg[attr]["by_lang"][lang]["n_excluded"] += len(va_l)
                            continue
                        n_ex_l = len(va_l) - len(va_l_eval)
                        n_ex_fold += n_ex_l
                        prag_agg[attr]["by_lang"][lang]["n_evaluated"] += len(va_l_eval)
                        prag_agg[attr]["by_lang"][lang]["n_excluded"] += n_ex_l

                        y_va.extend(str(getattr(r.pragmatic_annotations, attr)) for r in va_l_eval)
                        preds.extend(
                            cls_l[int(torch.argmax(eval_outs[r.record_id]["prag_logits"][attr]).item())]
                            for r in va_l_eval
                        )
                        tr_l_sub = [
                            r for r in tr_l if str(getattr(r.pragmatic_annotations, attr)) in cls_set
                        ]
                        x_tr_l = np.stack(
                            [eval_outs[r.record_id]["z_pragmatic"].cpu().numpy() for r in tr_l_sub]
                        ).astype(np.float64)
                        y_tr_l_s = [str(getattr(r.pragmatic_annotations, attr)) for r in tr_l_sub]
                        rng_ctrl.shuffle(y_tr_l_s)
                        w_cs, b_cs = _fit_ridge_classifier(x_tr_l, y_tr_l_s, cls_l, l2_reg=cfg.ridge_l2_reg)
                        x_va_l = np.stack(
                            [eval_outs[r.record_id]["z_pragmatic"].cpu().numpy() for r in va_l_eval]
                        ).astype(np.float64)
                        preds_s.extend(_predict_ridge_classifier(x_va_l, w_cs, b_cs, cls_l))

                    prag_agg[attr]["n_excluded_unsupported"] += n_ex_fold
                    n_ex = n_ex_fold
                    if not y_va:
                        fold_prag[attr] = {
                            "evaluable": False,
                            "n_val_total": n_val_tot,
                            "n_val_evaluated": 0,
                            "n_val_excluded_unsupported": n_ex,
                            "coverage": 0.0 if n_val_tot > 0 else None,
                        }
                        continue

                acc = sum(1 for a, b in zip(y_va, preds) if a == b) / len(y_va)
                acc_s = sum(1 for a, b in zip(y_va, preds_s) if a == b) / len(y_va)
                fold_prag[attr] = {
                    "evaluable": True,
                    "n_val_total": n_val_tot,
                    "n_val_evaluated": len(y_va),
                    "n_val_excluded_unsupported": n_ex,
                    "coverage": round(len(y_va) / n_val_tot, 4) if n_val_tot > 0 else None,
                    "accuracy": round(acc, 4),
                    "shuffled_control_accuracy": round(acc_s, 4),
                }
                prag_agg[attr]["y_true"].extend(y_va)
                prag_agg[attr]["y_pred"].extend(preds)
                prag_agg[attr]["y_pred_shuffled"].extend(preds_s)

        fold_nll_mean = float(np.mean(fold_nlls))
        fold_logs.append(
            {
                "fold_scenario_held_out": val_scenario,
                "n_train_records": len(train_recs),
                "n_val_records": len(val_recs),
                "n_train_exact_pairs": len(train_pairs),
                "n_val_exact_pairs": len(val_pairs),
                "train_final_losses": final_train_losses,
                "val_byte_nll_nats": round(fold_nll_mean, 4),
                "val_bits_per_byte": round(fold_nll_mean / math.log(2.0), 4),
                "val_next_patch_loss": round(float(np.mean(fold_next_patch)), 4),
                "retrieval_fold_query_ranks": fold_query_ranks,
                "shuffled_control_fold_query_ranks": fold_shuf_ranks,
                "pragmatic_fold": fold_prag,
                "fold_wall_seconds": round(time.perf_counter() - fold_t0, 3),
            }
        )

    # Aggregate OOF metrics
    retrieval_oof = _aggregate_fold_retrieval_results(all_retrieval_q, candidate_bank_size=len(cand_pair_ids))
    retrieval_shuf_oof = _aggregate_fold_retrieval_results(
        all_shuf_retrieval_q, candidate_bank_size=len(cand_pair_ids)
    )

    pragmatic_oof: dict[str, Any] = {}
    for attr in PRAGMATIC_ATTRS:
        yt = prag_agg[attr]["y_true"]
        yp = prag_agg[attr]["y_pred"]
        yps = prag_agg[attr]["y_pred_shuffled"]
        n_tot = int(prag_agg[attr]["n_total_validation"])
        n_ex = int(prag_agg[attr]["n_excluded_unsupported"])
        cov = round(len(yt) / n_tot, 4) if n_tot > 0 else 0.0
        by_lang_cov = {
            lang: {
                "n_total": int(d["n_total"]),
                "n_evaluated": int(d["n_evaluated"]),
                "n_excluded_unsupported": int(d["n_excluded"]),
                "coverage": round(d["n_evaluated"] / d["n_total"], 4) if d["n_total"] > 0 else 0.0,
            }
            for lang, d in prag_agg[attr]["by_lang"].items()
        }
        if len(yt) < 4 or len(set(yt)) < 2:
            pragmatic_oof[attr] = {
                "evaluable": False,
                "n_total_validation": n_tot,
                "n_evaluated": len(yt),
                "n_excluded_unsupported": n_ex,
                "coverage": cov,
                "per_language_coverage": by_lang_cov,
            }
        else:
            pragmatic_oof[attr] = {
                "evaluable": True,
                "n_total_validation": n_tot,
                "n_evaluated": len(yt),
                "n_excluded_unsupported": n_ex,
                "coverage": cov,
                "accuracy": round(sum(1 for a, b in zip(yt, yp) if a == b) / len(yt), 4),
                "macro_f1": compute_macro_f1(yt, yp),
                "shuffled_label_control_accuracy": round(
                    sum(1 for a, b in zip(yt, yps) if a == b) / len(yt), 4
                ),
                "per_language_coverage": by_lang_cov,
            }

    # Held-out patching summary (H1 proxy diagnostic)
    patching_summary: dict[str, Any] = {}
    for lang in ("id", "en"):
        rows = val_patch_stats_by_lang[lang]
        tot_b = sum(x["utf8_bytes"] for x in rows)
        tot_p = sum(x["patch_count"] for x in rows)
        patching_summary[lang] = {
            "n_utterances": len(rows),
            "mean_utf8_bytes": round(float(np.mean([x["utf8_bytes"] for x in rows])), 2),
            "mean_patch_count": round(float(np.mean([x["patch_count"] for x in rows])), 2),
            "mean_bytes_per_patch": round(tot_b / max(tot_p, 1.0), 3),
            "mean_patch_len": round(float(np.mean([x["patch_len_mean"] for x in rows])), 3),
            "max_patch_len": int(max(x["patch_len_max"] for x in rows)) if rows else 0,
            "mean_val_byte_nll_nats": round(float(np.mean(val_byte_nlls_by_lang[lang])), 4),
            "mean_val_bits_per_byte": round(
                float(np.mean(val_byte_nlls_by_lang[lang])) / math.log(2.0), 4
            ),
        }

    mean_nll = float(np.mean(val_byte_nlls))
    sep_stats = (
        None
        if is_flat
        else _representation_separation_stats(
            np.stack(oof_z_prop_all, axis=0), np.stack(oof_z_prag_all, axis=0)
        )
    )

    return {
        "variant": variant_name,
        "status": "COMPLETED",
        "parameter_count": param_count_recorded,
        "language_conditioned_patching": use_lang_patch,
        "lambda_hier_effective": lambda_h,
        "wall_seconds": round(time.perf_counter() - t_variant_start, 3),
        "held_out_prediction_oof": {
            "mean_byte_nll_nats": round(mean_nll, 4),
            "mean_bits_per_byte": round(mean_nll / math.log(2.0), 4),
            "mean_next_patch_latent_loss": (
                None if is_flat else round(float(np.mean(val_next_patch_losses)), 4)
            ),
        },
        "patching_proxy_oof": None if is_flat else patching_summary,
        "propositional_retrieval_oof": retrieval_oof,
        "shuffled_group_control_oof": retrieval_shuf_oof,
        "pragmatic_preservation_oof": pragmatic_oof,
        "representation_separation_oof": sep_stats,
        "folds": fold_logs,
    }


def run_e2_lc_hblt_pilot(
    annotated_jsonl_path: str | Path,
    cfg: LCHBLTConfig | None = None,
    e1_results_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the full bounded Experiment E2 suite on local CPU."""
    import json

    cfg = cfg or LCHBLTConfig()
    records = load_jsonl_records(annotated_jsonl_path)
    human_records = [r for r in records if not r.is_provisional]
    if not human_records:
        raise ValueError("E2 requires human-reviewed pilot annotations; found only provisional records.")

    pilot_pairs = get_researcher_pilot_alignment_pairs(records)
    canonical_pairs = get_eligible_alignment_pairs(records)
    scenarios = sorted({r.scenario_id for r in human_records})

    variants_order = ("ByteFlat", "LC-HBLT-SharedPatch", "LC-HBLT-NoHier", "LC-HBLT")
    models_out: dict[str, Any] = {}
    for variant in variants_order:
        models_out[variant] = _train_and_eval_variant_loso(variant, records, cfg)

    e1_reference: dict[str, Any] | None = None
    if e1_results_path is not None and Path(e1_results_path).exists():
        e1_raw = json.loads(Path(e1_results_path).read_text(encoding="utf-8"))
        e1_reference = {
            "source_file": str(e1_results_path),
            "configurations": {
                k: {
                    "propositional_retrieval_oof": v["propositional_retrieval_oof"],
                    "shuffled_pair_control_oof": v["shuffled_pair_control_oof"],
                    "pragmatic_preservation_oof": v["pragmatic_preservation_oof"],
                }
                for k, v in e1_raw.get("configurations", {}).items()
            },
        }

    return {
        "experiment_id": "E2_LC_HBLT_PROOF_OF_CONCEPT",
        "status": "COMPLETED_E2_CPU_PILOT",
        "executed": True,
        "provenance_warning": (
            "Small trainable LC-HBLT proof-of-concept evaluated on single-researcher pilot labels "
            "(human_reviewed_single, n=24, 9 exact pairs across 5 propositions, 0 independently "
            "adjudicated pairs). Not equivalent in capacity to BLT-1B; no statistical significance "
            "or general multilingual validation claims."
        ),
        "patching_proxy_disclosure": (
            "Stage A E1 outputs store per-record patch summaries rather than per-byte entropy arrays. "
            "E2 H1 patching comparisons therefore use a lightweight training-fold bigram byte-surprisal "
            "proxy with strict UTF-8 codepoint boundary enforcement; this proxy does NOT reproduce "
            "Meta's pretrained facebook/blt-entropy model."
        ),
        "device": "cpu",
        "torch_version": torch.__version__,
        "config": asdict(cfg),
        "dataset_path": str(annotated_jsonl_path),
        "sample_counts": {
            "total_records": len(records),
            "human_reviewed_records": len(human_records),
            "unique_scenarios": len(scenarios),
            "pilot_exact_alignment_pairs": len(pilot_pairs),
            "unique_exact_propositions": len({p[0].proposition_id for p in pilot_pairs}),
            "canonical_independently_adjudicated_pairs": len(canonical_pairs),
        },
        "models": models_out,
        "e1_frozen_blt1b_reference": e1_reference,
    }
