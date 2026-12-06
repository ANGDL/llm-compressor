# GLM-5.3-Flash

Quantization examples for THUDM's GLM-5.3-Flash vision-language MoE model.

## Examples

- [NVFP4 Example](nvfp4-example.md)

## Streaming WNa8

`examples/streaming_oneshot/glm5_next_wNa8.py` supports iMatrix with RTN or
GPTQ and owner-local expert parallelism. The MTP adapter preserves the installed
Transformers version's causal-LM output type, cache field, and multimodal outputs.
For versions using cumulative KPool compression masks, MTP and windowed DSA use
the native mask builder rather than treating those counts as Boolean padding.
Older padding-mask implementations retain their existing path.
Calibration forwards tokenizer truncation and padding options through
`processor_kwargs`, preserving the requested sequence-length limit.

## Pre-quantized Checkpoints

- [RedHatAI/GLM-5.3-Flash-NVFP4](https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4)
