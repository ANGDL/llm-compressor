"""Qwen3.8-Flash-Next and Qwen4-MoE compression adapters."""

from .adapter import (
    Qwen4FusedExpertMaterializer,
    Qwen4FusedExpertSource,
    Qwen4HostOffloadEmbedding,
    create_qwen4_model,
    install_cpu_ple_embeddings,
    validate_qwen4_config,
)
from .checkpoint import (
    quantize_ple_embeddings,
    restore_tokenizer_files,
    update_ple_embedding_dtype,
    update_w4a8_runtime_config,
    verify_mtp_preserved,
    verify_ple_quantized,
)
from .quantization import qwen4_mixed_w4a8_schemes, qwen4_quantization_ignores

__all__ = [
    "Qwen4FusedExpertMaterializer",
    "Qwen4FusedExpertSource",
    "Qwen4HostOffloadEmbedding",
    "create_qwen4_model",
    "install_cpu_ple_embeddings",
    "validate_qwen4_config",
    "quantize_ple_embeddings",
    "restore_tokenizer_files",
    "update_ple_embedding_dtype",
    "update_w4a8_runtime_config",
    "verify_mtp_preserved",
    "verify_ple_quantized",
    "qwen4_mixed_w4a8_schemes",
    "qwen4_quantization_ignores",
]
