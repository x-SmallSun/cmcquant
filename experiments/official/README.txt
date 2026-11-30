Official experiment layout (no numbered variants)

Run from /data/tyxiao/cmcquant with the project Python:
  python -m experiments.official.awq.run --help
  python -m experiments.official.gptq.run --help
  python -m experiments.official.omniquant.run --help
  python -m experiments.official.squeezellm.run --help

Each method has its own run.py (arguments) and adapter.py (quantization).
common.py contains only common data, model loading, evaluation and JSON output.
_source.py contains isolated author-source imports, API compatibility and tensor I/O.
The uploaded author repositories are not overwritten.

Shared defaults: W4; seed0; calibration128x2048; eval4096/stride4096;
BF16 evaluation; no augmentation; never save complete model tensors.
Use identical --calib-files/--eval-files and sampling per dataset across methods.
WikiText: train concat / full test concat. C4: fixed shard0 train document /
validation document 128x4096. Output directory must be explicit and is never overwritten.
Interface source SHA256 and original author source hashes are recorded, no v1/v2/v3 tags.

AWQ: g128, zero points, author scale search and clipping; FP16 quantization.
GPTQ: g128, damp .01, author act-order/true-sequential/static-groups enabled;
asymmetric, FP16 quantization. These are recorded author-repository options.
OmniQuant: g128, LET off, LWC on,20 epochs,batch1,lwc-lr .01,wd0;
author QuantLinear AND OmniLlamaRMSNorm, native architecture-specific attention/RoPE.
Keep FP32 RoPE through all dtype casts. Quantization FP16 / author FP32 AMP training.
SqueezeLLM: author BF16 squared CE gradients, per-output-row weighted KMeans,
16 centers,max_iter50,random_state0, .05% sensitive retention, explicit required
--outlier-range using author's IQR formula (no project automatic budget search).
Actual sparsity and packed bits including LUT/CSR overhead are recorded.
Inference calls the author CUDA LUT/CSR kernels through the original QuantLinearLUT.forward.
Build first: python -m experiments.official.squeezellm.build_cuda
Only legacy mat.type() dispatch APIs are converted to mat.scalar_type() in a build copy.
Original checkout is unchanged. Binary and source SHA256 are recorded. No dense fallback.
For biased single-token inputs (Qwen), only the author's temporary output buffer
is promoted to FP32, as the CUDA API requires; batched PPL rounding order is unchanged.
CUDA tests: cache/extensions/squeezellm/kernel_checks.json and model_checks.json.
Build log/manifest: cache/extensions/squeezellm/.
CUDA validates 128-aligned weight dimensions; current five models meet this requirement.

Necessary adaptations are recorded in quantization.json. Token fingerprints and
software versions are recorded in config.json / metrics.json.
