# Gemma 4 E2B implementation report

**5 December 2026 · Development amendment 001.** The active roster is Qwen3.5-4B, Gemma 4 E2B instruction-tuned, and InternVL3.5-4B-Instruct. A v2 validation-only pilot is ready for the remaining GPU attempts. The original sealed Qwen v1 run qualifies for the amended descriptive comparison. E2B and InternVL still need full-checkpoint GPU verification. [Protocol amendment](PROTOCOL_AMENDMENT_GEMMA_E2B.md) · [Experiment progress](EXPERIMENT_PROGRESS.md)

## Official checkpoint verification

| Item | Verified specification |
| --- | --- |
| Repository and revision | `google/gemma-4-E2B-it` at `4adf15748de9e1a0097b6274cee9c15836c41c37`, the instruction-tuned model published by Google. |
| Parameters | **5,123,178,051 stored BF16 parameters** in the pinned Hub SafeTensors metadata. Google reports **2.3 billion effective parameters**, a rounded figure under its effective-parameter convention. |
| Architecture | `Gemma4ForConditionalGeneration`, a dense decoder with per-layer embeddings, 35 text layers, a 16-layer vision encoder and a 12-layer audio encoder. The text configuration declares 131,072 positions. |
| Modalities | Text, image, audio and video input with text generation. HausaVision sends each original image together with its English or Hausa question. |
| License and access | Apache-2.0, ungated according to the pinned Hub metadata. The checkpoint license is separate from the conditions for using and sharing HaVQA. |
| Application dependencies | Isolated Linux Python 3.11 or 3.12, Transformers 5.13.0 with torch, vision and chat-template extras, Accelerate 1.12.0, and the documented CUDA 12.4 PyTorch 2.6.0 and torchvision 0.21.0 wheel pair. |

[Pinned checkpoint](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) · [Exact Hub metadata](https://huggingface.co/api/models/google/gemma-4-E2B-it/revision/4adf15748de9e1a0097b6274cee9c15836c41c37) · [Pinned architecture configuration](https://huggingface.co/google/gemma-4-E2B-it/resolve/4adf15748de9e1a0097b6274cee9c15836c41c37/config.json) · [Gemma architecture and effective parameters](https://gemma.ai/learn/how-llms-work/) · [PyTorch wheel matrix](https://docs.pytorch.org/get-started/previous-versions/#v260)

NVIDIA specifies 16 GB of GDDR6 and mixed FP16/FP32 support for the Tesla T4. Google estimates about **11.4 GB** for E2B BF16 loading and **17.9 GB** for the historical E4B, including loading overhead and excluding context and runtime overhead beyond the estimate. These figures make a fresh T4 a reasonable first E2B attempt. The official estimate uses BF16. A small FP16 probe checks the runtime, and a full image-conditioned FP16 run is still required to verify fit, supported operators, valid output, and peak memory for this exact setup. [NVIDIA T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/) · [Google memory estimates](https://gemma.ai/models/gemma-4/#gemma-4-inference-memory-requirements)

## What changed

- The `gemma` registry key resolves to E2B at the fixed revision. The pinned Transformers dependency is compatible with the published Gemma 4 processor interface. The shared native adapter passes the verified image into the conversation. For Gemma, an image request aborts before generation when the processor returns missing or empty `pixel_values` or `image_position_ids`. A CPU regression checks that a real Pillow image reaches the template and that both vision tensors from the test processor reach the generation call. Full model execution with these tensors requires the GPU attempt. [Model registry](../src/hausavision/models/__init__.py) · [Adapter](../src/hausavision/models/huggingface.py) · [Model tests](../tests/test_models.py) · [Pinned Transformers image processor](https://github.com/huggingface/transformers/blob/v5.13.0/src/transformers/models/gemma4/image_processing_gemma4.py)
- The v2 configuration has its own eight-record validation-only data directory. Both language conditions use the original images, concise prompts, seed 42, batch size one, greedy decoding, disabled thinking, a 48-token ceiling and unquantized FP16. The active planner rejects the original v1 config rather than silently running it with a revised registry. The original v1 verifier remains in its immutable bundle. [Original config](../configs/gpu-pilot.toml) · [Revised config](../configs/gpu-pilot-v2.toml) · [Pilot verification](../src/hausavision/pilot_revision.py)
- Notebook 13 pins the v2 bundle and study fingerprints, verifies the payload and exact checkpoint roster, and validates the number of image requests. Installation and full checkpoint execution require separate opt-ins. Its export records the selected checkpoint and revision, study, completion seal, transport checksum, and per-language counts. Notebook 05 defaults to the v2 validation-only plan. [Hosted notebook](../notebooks/13_gpu_bilingual_pilot.ipynb) · [Gemma notebook](../notebooks/05_gemma_inference.ipynb)
- The privately retained E4B setup notebook is byte-identical to the downloaded copy. It records the historical Gemma selection and v1 configuration, with no saved execution or outputs. The researcher reported the E4B memory failure. No raw traceback, partial run, or separately verifiable E4B performance evidence was found in the returned files. Its historical checkpoint, config and bundle remain available. [Evidence status](PROTOCOL_AMENDMENT_GEMMA_E2B.md#checkpoint-decision)

## Frozen plans and checksums

The original plan was reconstructed with the archived v1 source and its own validation-only data. The local plan files are under the Git-ignored `artifacts/gpu-pilot-transfer/` directory. All 16 planned item dictionaries match field for field. The manifest and the original eight encoded image payloads also match byte-for-byte. Both plans have eight English image requests and eight Hausa image requests per model. The **cohort fingerprint is identical** and the **study fingerprint differs**, as expected for the model and source amendment.

| Artifact or identity | SHA-256 |
| --- | --- |
| Original v1 transfer bundle | `9aa2dc860755e0e9384f679ed02666c26c7e72f90fa7060792b4940eaaa5e5e6` |
| Revised v2 transfer bundle | `a3a87dd174513f9cde14e024f4fae42e6b20fd800034213bdb1bdbdb435cc74a` |
| Reconstructed v1 plan file | `43dcde3c4300df5f0120f8ece7ce383e58c767b7f2e5aa37a45f9884b988cdfd` |
| Revised v2 plan file | `fb7e17f72cf52d8db476430d5ebbd5d31c1e97ed324e8e2bdbba5d1ec652f1c8` |
| Shared validation manifest | `adc42d3dc1153c1cb34dd3625146e072377821c1756a195f078c35ac20b72a5e` |
| Shared ordered request fingerprint | `0ef64ac8c7b09f095173df79bd8d3fdd398818567d5b2282e1f7f53d5cbe7838` |
| Revised v2 study fingerprint | `3021cb3f6e2b36b6b8104cb9bf5b961c1b3f11d6c5baf7a89f64c87eaa0b6cf1` |

## Qwen carry-forward

I reran seal and raw-answer replay verification for the genuine Qwen journal using the original source from the checksum-pinned v1 bundle and the original seal from its returned receipt. The strict current-source verifier continues to require its own source revision. The explicit v1 route checks the recorded source, v1 configuration, original roster, validation manifest and paired cohort. The comparison then matches the original questions, references, presented images, requested languages, prompts and Qwen runtime and generation settings against v2. The original checkpoint and revision match. The Gemma-only vision check has no effect on the Qwen execution branch.

The private `qwen-v1-carry-forward-v2.json` records that Qwen's 16 accepted outputs retain their v1 provenance. Gemma and InternVL are marked pending. The rechecks left the original Qwen archive, receipt, journal, seal and existing analysis bytes intact. The original seal was supplied via the companion receipt. The bridge retains this provenance limitation and does not create a new seal or treat the three checkpoint runs as a controlled model-size comparison. [Verification procedure](GPU_EXECUTION_GUIDE.md#carry-forward-the-sealed-qwen-v1-pilot)

## CPU verification and limits

| Check | Result |
| --- | --- |
| `.venv/bin/python -m pytest -q -p no:cacheprovider` | **45 passed**. Tests cover immutable registry selection, original-bundle and seal gates, rejection of a mismatched validation manifest, and fail-closed Gemma image routing. |
| Notebook validation | All 14 passed static checks. Twelve notebooks ran in CPU mode, with validation-only inputs where needed. The two full-release dataset notebooks were statically checked to avoid opening confirmatory data. Notebook 13 passed CPU execution against the actual v2 bundle and a separate plan-only pass for each model selection. It rejected the v1 archive, corrupted v2 upload and changed extracted manifest. |
| Actual Qwen evidence | `verify` with the v1 bundle and `compare-pilots` against v2 passed. Both language conditions retain eight genuine usable outputs. |
| Environment and evidence checks | `uv lock --check`, Python compilation and `git diff --check` passed. The bundle payload and active source digests matched the digest-pinned notebook. The original Qwen archive, receipt, sealed members and evaluation outputs retained their checksums. |
| Evidence boundary | Verification used the eight validation-only records and synthetic software test fixtures. No confirmatory dataset access, new pretrained-model predictions, human labels or manuscript changes occurred. |

## Remaining research actions

1. Run the revised Notebook 13 in private Colab or Kaggle on an available NVIDIA GPU. Upload the current notebook and **v2** archive separately. Start with `MODEL = "gemma"` and `ATTEMPT = "v2"`. Enable `INSTALL_GPU_ENVIRONMENT`. Confirm eight requests per language and the FP16 probe result of `16.0` before enabling `RUN_REAL_PILOT`. Capture free and peak memory, runtime, input and extraction warnings, and bilingual output counts. Save the seal independently before downloading the archive and receipt.
2. Repeat with `MODEL = "internvl"` in a separate fresh runtime. Place the returned archive and receipt under private `artifacts/gpu-pilot-results/gemma/` and `artifacts/gpu-pilot-results/internvl/`. Run the documented comparison with those journals and the eligible v1 Qwen journal. Review outputs and capture the actual environment for each checkpoint.
3. Preserve failure logs and partial run directories if a pilot fails. If the original E4B CUDA traceback or runtime logs are still on the hosted platform, copy them into the private `gemma-e4b-failure` evidence folder. If E2B exhibits a reproducible limitation, a distinct attempt on suitable authorized hardware or a separate fallback decision is needed.
4. Continue validation annotation and research review toward final approval. Preserve the planned robustness scope and obtain the required independent judgments before opening confirmatory data or running the final evaluation.

**Conditional fallback.** Gemma 3 4B IT supports image and text input with a different Gemma 3 architecture and has a separate Gemma license and gated file access. Its published Transformers minimum is 4.50.0. It stays outside the active roster. If the E2B pilot establishes a reproducible limitation, compare the actual evidence and licensing terms, record a separate checkpoint amendment, and require a new image-conditioned development pilot for any selected fallback. [Official Gemma 3 4B IT checkpoint card](https://huggingface.co/google/gemma-3-4b-it) · [GPU execution steps](GPU_EXECUTION_GUIDE.md)
