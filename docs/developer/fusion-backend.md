# Fusion KDA Backend

`llm-compressor` exposes the generic backend name `fusion` without depending
on a deployment-specific kernel library. A private deployment package may
install `llmcompressor_fusion_backend` with a `get_provider()` function that
returns an object implementing `FusionKDAProvider` from
`llmcompressor.utils.fusion_backend`.

The provider receives the Transformers KDA tensor contract and returns
`(output, final_state)`. It owns extension loading, device checks, ABI details,
and any vendor-specific implementation.

Select a backend with `LLMCOMPRESSOR_KDA_BACKEND`:

- `auto`: use the default implementation when Triton is allowed; otherwise
  try the optional fusion provider and then use the PyTorch implementation.
- `default`: use the model's default dispatch.
- `fusion`: require the private provider and fail if it is unavailable.
- `fla`: require the FLA Triton implementation.
- `torch`: use the Transformers PyTorch implementation.
- `fla_reference`: use FLA's readable reference implementation for diagnosis.

The legacy value `triton` is accepted as an alias for `fla`. The open-source
repository intentionally contains no deployment library names or vendor ABI
symbols.

The GLM-5.3 streaming example performs an additional long-sequence check before
importing the model implementation. It estimates the native chunk KDA workspace
from the configured head shape and sequence length. If the full native call
cannot fit, `auto` selects `fusion` when a provider is available and otherwise
uses the `torch` backend with state-preserving token windows.

The native window size is not a model-independent token constant. At each KDA
call it uses the live allocator headroom and the native decay-mask workspace
formula for that batch, head count, key dimension, and value dimension. If the
estimate is still too optimistic because of fragmentation, the call retries
with half as many aligned chunks. `LLMCOMPRESSOR_KDA_WINDOW_TOKENS` remains an
optional ceiling for reproducible experiments.

Explicit `fla` selection is separate from compressed-tensors kernel selection:
the example keeps `CT_ENFORCE_EAGER=1` when it enables FLA only for KDA. Import
success does not prove that a Triton kernel can compile on a particular device;
hardware-specific compiler failures remain explicit instead of being treated
as an automatic fallback.

## Known Precision Risk

The optional `fusion` provider is not part of the FLA-reference parity claim.
The validated reference path compares FLA's naive recurrent/chunk
implementations with Transformers native KDA. Historical vendor-fusion tests
reported larger differences against the native reference, including a
final-state error around `1e-2`; the new private provider still requires a
same-input output/state comparison before it can be treated as numerically
validated. Keep fusion out of reference-precision conclusions until that test
is complete.
