"""Tests for build_lora_config and build_bnb_config.

Coverage:
  - mode=none returns None (no bitsandbytes import required)
  - nf4 config fields: load_in_4bit, quant_type, double_quant, compute_dtype
  - nf4 quant_storage is forwarded to bnb_4bit_quant_storage
  - int8 config fields: load_in_8bit
  - unknown mode raises ValueError
  - build_lora_config basic field mapping
"""

from __future__ import annotations

import pytest


def _bnb(quant_cfg):
    from toolcall_lm.training.lora_config import build_bnb_config

    return build_bnb_config(quant_cfg)


def _lora(lora_cfg, quant_cfg=None):
    from toolcall_lm.training.lora_config import build_lora_config

    return build_lora_config(lora_cfg, quant_cfg=quant_cfg)


# ---------------------------------------------------------------------------
# build_bnb_config — mode=none (no import of transformers/bitsandbytes needed)
# ---------------------------------------------------------------------------


def test_bnb_none_returns_none():
    assert _bnb({"mode": "none"}) is None


def test_bnb_missing_mode_defaults_none():
    assert _bnb({}) is None


# ---------------------------------------------------------------------------
# build_bnb_config — nf4
# ---------------------------------------------------------------------------


def test_bnb_nf4_load_in_4bit():
    pytest.importorskip("transformers")
    assert _bnb({"mode": "nf4"}).load_in_4bit is True


def test_bnb_nf4_quant_type():
    pytest.importorskip("transformers")
    assert _bnb({"mode": "nf4"}).bnb_4bit_quant_type == "nf4"


def test_bnb_nf4_double_quant_true():
    pytest.importorskip("transformers")
    assert _bnb({"mode": "nf4", "double_quant": True}).bnb_4bit_use_double_quant is True


def test_bnb_nf4_double_quant_false():
    pytest.importorskip("transformers")
    assert _bnb({"mode": "nf4", "double_quant": False}).bnb_4bit_use_double_quant is False


def test_bnb_nf4_compute_dtype_bfloat16():
    pytest.importorskip("transformers")
    import torch

    cfg = _bnb({"mode": "nf4", "compute_dtype": "bfloat16"})
    assert cfg.bnb_4bit_compute_dtype == torch.bfloat16


def test_bnb_nf4_compute_dtype_float16():
    pytest.importorskip("transformers")
    import torch

    cfg = _bnb({"mode": "nf4", "compute_dtype": "float16"})
    assert cfg.bnb_4bit_compute_dtype == torch.float16


def test_bnb_nf4_quant_storage_wired():
    """quant_storage from YAML is forwarded to bnb_4bit_quant_storage.

    BitsAndBytesConfig.bnb_4bit_quant_storage defaults to 'uint8'.
    Wiring the YAML field through keeps config intent explicit and allows
    overriding to 'float16' for multi-GPU pipeline-parallel setups where
    activations need higher-precision staging.

    Note: transformers coerces the string 'uint8' to torch.uint8 internally;
    compare against the torch dtype, not the string.
    """
    pytest.importorskip("transformers")
    import torch

    cfg = _bnb({"mode": "nf4", "quant_storage": "uint8"})
    assert cfg.bnb_4bit_quant_storage == torch.uint8


def test_bnb_nf4_quant_storage_omitted_uses_default():
    """When quant_storage is absent from config, bnb_4bit_quant_storage stays at its
    BitsAndBytesConfig default ('uint8') and build_bnb_config does not crash."""
    pytest.importorskip("transformers")
    cfg = _bnb({"mode": "nf4"})
    # We only assert no exception was raised and the field exists.
    assert hasattr(cfg, "bnb_4bit_quant_storage")


# ---------------------------------------------------------------------------
# build_bnb_config — int8
# ---------------------------------------------------------------------------


def test_bnb_int8_load_in_8bit():
    pytest.importorskip("transformers")
    assert _bnb({"mode": "int8"}).load_in_8bit is True


def test_bnb_llm_int8_enable_fp32_cpu_offload():
    pytest.importorskip("transformers")
    cfg = _bnb({"mode": "int8", "llm_int8_enable_fp32_cpu_offload": True})
    assert cfg.llm_int8_enable_fp32_cpu_offload is True
    cfg_nf4 = _bnb({"mode": "nf4", "llm_int8_enable_fp32_cpu_offload": True})
    assert cfg_nf4.llm_int8_enable_fp32_cpu_offload is True


# ---------------------------------------------------------------------------
# build_bnb_config — invalid mode
# ---------------------------------------------------------------------------


def test_bnb_invalid_mode_raises():
    pytest.importorskip("transformers")
    with pytest.raises(ValueError, match="Unknown quantization mode"):
        _bnb({"mode": "fp4"})


# ---------------------------------------------------------------------------
# build_lora_config
# ---------------------------------------------------------------------------

_MINIMAL_LORA = {
    "r": 16,
    "alpha": 32,
    "dropout": 0.05,
    "bias": "none",
    "target_modules": ["q_proj", "v_proj"],
    "task_type": "CAUSAL_LM",
}


def test_lora_r_alpha_dropout():
    cfg = _lora(_MINIMAL_LORA)
    assert cfg.r == 16
    assert cfg.lora_alpha == 32
    assert cfg.lora_dropout == 0.05


def test_lora_bias_and_targets():
    cfg = _lora(_MINIMAL_LORA)
    assert cfg.bias == "none"
    assert set(cfg.target_modules) == {"q_proj", "v_proj"}


def test_lora_no_modules_to_save_when_absent():
    cfg = _lora(_MINIMAL_LORA)
    assert not cfg.modules_to_save


def test_lora_modules_to_save_forwarded():
    overrides = {**_MINIMAL_LORA, "modules_to_save": ["embed_tokens"]}
    cfg = _lora(overrides)
    assert "embed_tokens" in cfg.modules_to_save


def test_lora_default_task_type():
    from peft import TaskType

    cfg_no_task = {k: v for k, v in _MINIMAL_LORA.items() if k != "task_type"}
    assert _lora(cfg_no_task).task_type == TaskType.CAUSAL_LM


# ---------------------------------------------------------------------------
# build_lora_config -- use_dora (DoRA, PEFT >= 0.12.0)
# ---------------------------------------------------------------------------


def test_lora_use_dora_true():
    """use_dora=true is forwarded to LoraConfig (DoRA enabled)."""
    cfg = _lora({**_MINIMAL_LORA, "use_dora": True})
    assert cfg.use_dora is True


def test_lora_use_dora_false():
    """use_dora=false is forwarded to LoraConfig (DoRA explicitly disabled)."""
    cfg = _lora({**_MINIMAL_LORA, "use_dora": False})
    assert cfg.use_dora is False


def test_lora_use_dora_omitted_defaults_false():
    """When use_dora is absent from config, LoraConfig defaults to False."""
    cfg = _lora(_MINIMAL_LORA)
    assert not cfg.use_dora


# ---------------------------------------------------------------------------
# build_lora_config -- DoRA + quantization warning
# ---------------------------------------------------------------------------


def test_lora_use_dora_quant_warning(caplog):
    """use_dora=true with non-none quantization emits a warning (no exception)."""
    import logging

    with caplog.at_level(logging.WARNING, logger="toolcall_lm.training.lora_config"):
        _lora(
            {**_MINIMAL_LORA, "use_dora": True},
            quant_cfg={"mode": "nf4"},
        )
    assert any("DoRA" in r.message for r in caplog.records)


def test_lora_use_dora_no_warning_when_quant_none(caplog):
    """use_dora=true with quantization.mode=none must not emit a DoRA warning."""
    import logging

    with caplog.at_level(logging.WARNING, logger="toolcall_lm.training.lora_config"):
        _lora(
            {**_MINIMAL_LORA, "use_dora": True},
            quant_cfg={"mode": "none"},
        )
    assert not any("DoRA" in r.message for r in caplog.records)


def test_lora_use_dora_no_warning_when_quant_omitted(caplog):
    """use_dora=true with no quant_cfg at all must not emit a DoRA warning."""
    import logging

    with caplog.at_level(logging.WARNING, logger="toolcall_lm.training.lora_config"):
        _lora({**_MINIMAL_LORA, "use_dora": True})
    assert not any("DoRA" in r.message for r in caplog.records)
