"""PEFT/LoRA wiring for Moirai2Module.

Target modules are the leaf ``nn.Linear`` layers of:

* ``uni2ts.module.attention`` — ``q_proj``, ``k_proj``, ``v_proj`` (the
  attention's output projection is *not* targeted — see below)
* ``uni2ts.module.ffn``       — ``fc1``, ``fc2``, ``fc_gate`` (used when
  ``use_glu=True``, which is the case in the Moirai-2 small config)

**Why no ``out_proj`` in the target list:** PEFT matches ``target_modules``
against the **module attribute name**, not just leaf ``nn.Linear``s. The
Moirai2Module has a top-level attribute called ``out_proj`` that is a
``ResidualBlock`` (the multi-token quantile head). PEFT will try to wrap
it and crash because ``ResidualBlock`` isn't a supported LoRA target type.
We could disambiguate with a regex (``r".*\\.self_attn\\.out_proj$"``) but
that forces *all* targets to use regex syntax. Dropping ``out_proj`` from
the LoRA scope is simpler and costs little — q/k/v + FFN gate/up/down is
the canonical LoRA target set and gets >95% of the adaptation benefit.

We deliberately do *not* use the ``"all-linear"`` macro — PEFT supports it
only on ``PreTrainedModel`` parents and silently rejects raw ``nn.Module``s
in some versions.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch.nn as nn


LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "fc1",
    "fc2",
    "fc_gate",
)


@dataclass
class LoraConfigArgs:
    """Plain dataclass mirroring the subset of peft.LoraConfig we use, so the
    Lightning module's hparams can be saved/loaded without peft in the deps.
    """
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: tuple[str, ...] = LORA_TARGET_MODULES


def _disable_peft_torchao_probe() -> None:
    """Same workaround used in ``scripts/tsfm/finetune_chronos2.py``: PEFT's
    LoRA dispatcher unconditionally probes torchao on every Linear, and
    Colab's pre-installed torchao 0.10.0 crashes the import. Force the probe
    to return False so the dispatcher falls through to the standard linear
    LoRA path.
    """
    try:
        from peft import import_utils
        import_utils.is_torchao_available = lambda: False  # type: ignore[assignment]
    except ImportError:
        return
    try:
        from peft.tuners.lora import torchao as _torchao_dispatch
        _torchao_dispatch.is_torchao_available = lambda: False  # type: ignore[assignment]
    except ImportError:
        pass


def attach_lora(
    module: nn.Module,
    cfg: LoraConfigArgs,
) -> nn.Module:
    """Wrap ``module`` (a ``Moirai2Module``) with PEFT LoRA adapters on the
    configured target modules. Returns the PEFT-wrapped module — its
    ``base_model.model`` is the original ``Moirai2Module`` and is what the
    Lightning module should call into for the forward pass.
    """
    _disable_peft_torchao_probe()
    from peft import LoraConfig, get_peft_model

    # Freeze base first; PEFT will mark only the LoRA A/B matrices as trainable.
    for p in module.parameters():
        p.requires_grad_(False)

    lora_config = LoraConfig(
        r=cfg.r,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        bias="none",
        target_modules=list(cfg.target_modules),
    )
    peft_module = get_peft_model(module, lora_config)
    return peft_module


def audit_trainable(peft_module: nn.Module, verbose: bool = True) -> dict[str, int]:
    """Assert that exactly the LoRA A/B params are trainable and return a
    summary dict. Raises ``AssertionError`` if a non-LoRA param has
    ``requires_grad=True`` or if any LoRA param does not.
    """
    lora_trainable = 0
    lora_frozen_unexpected: list[str] = []
    non_lora_trainable: list[str] = []
    total_params = 0
    for name, p in peft_module.named_parameters():
        total_params += p.numel()
        is_lora = ("lora_A" in name) or ("lora_B" in name)
        if is_lora:
            if not p.requires_grad:
                lora_frozen_unexpected.append(name)
            else:
                lora_trainable += p.numel()
        else:
            if p.requires_grad:
                non_lora_trainable.append(name)

    if lora_frozen_unexpected:
        raise AssertionError(
            f"LoRA params unexpectedly frozen: {lora_frozen_unexpected[:5]} (truncated)"
        )
    if non_lora_trainable:
        raise AssertionError(
            "Non-LoRA params unexpectedly trainable: "
            f"{non_lora_trainable[:5]} (truncated, total={len(non_lora_trainable)})"
        )

    summary = {
        "trainable_params": lora_trainable,
        "total_params": total_params,
        "trainable_fraction_bp": int(round(10000 * lora_trainable / max(total_params, 1))),
    }
    if verbose:
        pct = summary["trainable_fraction_bp"] / 100.0
        print(
            f"  LoRA audit: {lora_trainable:,} trainable / {total_params:,} total "
            f"({pct:.2f}%)",
            flush=True,
        )
    return summary
