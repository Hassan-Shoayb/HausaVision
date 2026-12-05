# Development protocol amendment 001 · Gemma checkpoint replacement

**5 December 2026 · Development stage.** The principal researcher selected Gemma 4 E2B instruction-tuned as the Gemma checkpoint after reporting a GPU-memory limit in the Gemma 4 E4B pilot. The model amendment precedes confirmatory approval. It does not authorize access to confirmatory data or execution of the final study.

## Checkpoint decision

| Role | Checkpoint | Immutable revision |
| --- | --- | --- |
| Retained | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Replacement | `google/gemma-4-E2B-it` | `4adf15748de9e1a0097b6274cee9c15836c41c37` |
| Retained | `OpenGVLab/InternVL3_5-4B-Instruct` | `a3fd3158be4027880d91ccee80ea8089559e0896` |
| Historical only | `google/gemma-4-E4B-it` | `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` |

Google's base-weight loading estimates are 11.4 GB for E2B and 17.9 GB for E4B in BF16. The estimates include loading overhead and exclude supporting software and context growth. NVIDIA lists 16 GB of GDDR6 memory and mixed FP16/FP32 support for the Tesla T4. These facts motivate the lower-memory candidate. The relevant verification is a successful, sealed E2B image-and-text pilot in unquantized FP16 on the actual T4 and software stack. [Gemma memory table](https://gemma.ai/models/gemma-4/#gemma-4-inference-memory-requirements) · [NVIDIA T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/) · [Pinned E2B checkpoint](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37)

The preserved original E4B notebook copy under the private `artifacts/gpu-pilot-results/gemma-e4b-failure/` directory records the v1 setup. It has no executed cells or saved outputs. The local return directories have no original E4B traceback or runtime log, so the memory failure is researcher-reported in this checkout. Preserve any hosted notebook outputs, traceback, configuration, GPU inventory and partially written run files with that separate E4B incident if available. The revised E2B attempt has its own directory and identity.

## Plan identity

| Artifact | SHA-256 |
| --- | --- |
| Original `configs/gpu-pilot.toml` | `b42e765059b10eaeade5b3995e89f64c563609a77123994997180050c8bf6702` |
| Revised `configs/gpu-pilot-v2.toml` | `4fc1e9a6e77499bccf67775769c1d1935cfdd370a655fd1010ae124df7227ff7` |
| Shared validation manifest | `adc42d3dc1153c1cb34dd3625146e072377821c1756a195f078c35ac20b72a5e` |
| Shared ordered planned-item fingerprint | `0ef64ac8c7b09f095173df79bd8d3fdd398818567d5b2282e1f7f53d5cbe7838` |
| Revised study fingerprint | `3021cb3f6e2b36b6b8104cb9bf5b961c1b3f11d6c5baf7a89f64c87eaa0b6cf1` |
| Original private v1 transfer archive | `9aa2dc860755e0e9384f679ed02666c26c7e72f90fa7060792b4940eaaa5e5e6` |
| Revised private v2 transfer archive | `a3a87dd174513f9cde14e024f4fae42e6b20fd800034213bdb1bdbdb435cc74a` |

The planned-item fingerprint describes the questions, images, conditions, languages, references and prompts. It matches across versions even though checkpoint registry and configuration fingerprints differ. The versioned plan files sit in the private `artifacts/gpu-pilot-transfer/` directory. Verify each returned archive against its recorded source and configuration. [Original configuration](../configs/gpu-pilot.toml) · [Revised configuration](../configs/gpu-pilot-v2.toml)

## Study implications

- Compare these three checkpoint and protocol combinations. Their stored parameter counts, effective capacity, model architectures, native image preprocessing, and training data differ. This design does not isolate parameter count or a model-family effect.
- The pilot cohort is the same eight development validation QAs paired across English and Hausa, each with its original verified image. Each model has 16 scheduled requests. Both conditions supply images. Requests retain the concise prompt policy, seed 42, batch size one, greedy decoding, disabled thinking, and a 48-new-token limit. The pilot starts with unquantized FP16.
- Keep the original v1 configuration, transfer bundle, Qwen run and seal, archive receipt, and original scores. Keep the revised plan and transfer bundle under new versioned paths. An archived run belongs to the source, inputs, and model registry recorded when it ran.
- The Qwen carry-forward passed two checks. The original source and checkpoint registry verified the sealed v1 journal. The revised comparison then matched every field for the 16 requests, including QA keys, original and presented image IDs, questions, references, languages and prompts. The Qwen checkpoint and effective generation and runtime settings also matched. The comparison records the original v1 study and seal alongside the revised study fingerprint. The remaining checkpoints still require pilot journals. [Carry-forward procedure](GPU_EXECUTION_GUIDE.md#carry-forward-the-sealed-qwen-v1-pilot)
- Report E4B only as a historical feasibility incident. It supplies neither a completed prediction set nor a result for the E2B checkpoint. Pilot outputs support feasibility and descriptive development checks. Holdout eligibility, reviewer design, multiple-testing policy, and assessors' independence remain subject to the existing approval process.

Gemma 3 4B instruction-tuned is a fallback candidate if the pinned E2B attempt encounters a verified memory or compatibility restriction. Google documents image and text input via `Gemma3ForConditionalGeneration` and Transformers support from 4.50.0. Its Hugging Face files require acceptance of the Gemma terms. Record a fallback decision in a separate development amendment with an immutable checkpoint pin, licensing review, image-route validation, and a fresh development pilot. [Gemma 3 4B instruction-tuned card](https://huggingface.co/google/gemma-3-4b-it) · [Gemma model verification](model-verification.md) · [Execution guide](GPU_EXECUTION_GUIDE.md) · [Approval draft](PROTOCOL_APPROVAL.md)
