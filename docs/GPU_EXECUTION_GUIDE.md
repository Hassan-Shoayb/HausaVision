# Bilingual GPU pilot

The [revised v2 pilot configuration](../configs/gpu-pilot-v2.toml) uses the same eight English–Hausa QA pairs and original images as the [v1 configuration](../configs/gpu-pilot.toml). Each model has eight English image requests and eight Hausa image requests. The pilot checks feasibility and usable responses. Model performance, robustness, and final test results require separate evaluation and approval. [Development amendment](PROTOCOL_AMENDMENT_GEMMA_E2B.md)

## Hardware and checkpoint revisions

Use one NVIDIA CUDA device at a time. A fresh Tesla T4 is a reasonable first attempt for unquantized FP16 E2B. Qwen v1 ran on a T4. Full E2B and InternVL feasibility still requires a GPU run. NVIDIA specifies 16 GB GDDR6 and mixed FP16/FP32 support for the T4. Google estimates 11.4 GB for E2B BF16 weight loading versus 17.9 GB for the historical E4B checkpoint. The estimates include loading overhead and exclude runtime software and context growth. Record actual free memory before loading and capture peak memory during generation. If a run fails, retain the archive or logs and use a distinct attempt for changes to hardware, backend, precision, image budget, or quantization. [Gemma memory estimates](https://gemma.ai/models/gemma-4/#gemma-4-inference-memory-requirements) · [NVIDIA T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/)

| Key | Model ID and pinned revision | Requirements |
| --- | --- | --- |
| `qwen` | `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | `requirements/qwen.txt`, Transformers 5.13.0 |
| `gemma` | `google/gemma-4-E2B-it` at `4adf15748de9e1a0097b6274cee9c15836c41c37` | `requirements/gemma.txt`, Transformers 5.13.0 |
| `internvl` | `OpenGVLab/InternVL3_5-4B-Instruct` at `a3fd3158be4027880d91ccee80ea8089559e0896` | `requirements/internvl.txt`, Transformers 4.52.1 |

The Hub repositories expose these revisions under Apache-2.0. InternVL downloads and runs publisher code pinned to the same revision as the weights. Keep the declared `-Instruct` checkpoint and revision. [Qwen revision](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) · [Gemma E2B revision](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) · [InternVL revision](https://huggingface.co/OpenGVLab/InternVL3_5-4B-Instruct/tree/a3fd3158be4027880d91ccee80ea8089559e0896) · [Model compatibility notes](model-verification.md)

## Colab, Kaggle, or another authorized CUDA host

Upload the current [Notebook 13](../notebooks/13_gpu_bilingual_pilot.ipynb) and private `artifacts/gpu-pilot-transfer/hausavision-gpu-pilot-input-v2.tar.gz` as separate files. Keep the notebook, inputs, outputs, and storage private and use an account authorized for the HaVQA material. The v2 archive contains the pinned source, configuration, eight selected validation QA records, and their images. The cohort and its planned item SHA-256 stay identical to v1. The revised configuration and bundle have independent checksums. Retain v1 for original Qwen verification. The revised pilot uses only those eight validation records. [Plan fingerprints](PROTOCOL_AMENDMENT_GEMMA_E2B.md#plan-identity)

Before upload, run `shasum -a 256 artifacts/gpu-pilot-transfer/hausavision-gpu-pilot-input-v2.tar.gz`. Compare the result with `a3a87dd174513f9cde14e024f4fae42e6b20fd800034213bdb1bdbdb435cc74a`. Notebook 13 checks the uploaded bytes again.

1. In **Colab**, select an available free GPU runtime and upload the bundle into `/content`. In **Kaggle**, select a GPU accelerator, enable Internet for dependency and checkpoint downloads, and attach the bundle as a private input. Set `BUNDLE_PATH` in the notebook to the tarball’s actual `/kaggle/input/…` path. The notebook uses writable scratch space for extraction and inference. Keep access tokens in the platform’s secret store. [Colab runtime docs](https://research.google.com/colaboratory/faq.html) · [Kaggle notebook docs](https://www.kaggle.com/docs/notebooks)
2. Start with `MODEL = "gemma"` and a new `ATTEMPT`, such as `"e2b-v2-t4-01"`. Verify the checkpoint ID reported in the notebook. Use a distinct attempt when changing hardware, dependencies, or execution settings. The notebook verifies the input tarball and plan from included validation data. Skip the general dataset download and preparation commands.
3. Check the reported GPU memory and Python version. Enable `INSTALL_GPU_ENVIRONMENT` at the setup step to install the model's isolated dependencies. Wait for the environment and FP16 CUDA checks to pass before setting `RUN_REAL_PILOT` in the inference step. Both switches default to false. A CPU pass can verify the validation plan without downloading model weights.
4. Check the verification cell for eight terminal requests per language and at least one usable answer in both languages. Confirm image input, review all extraction results and non-finite or out-of-memory errors, and retain peak CUDA memory. Record the printed `run_id` and `seal_sha256` in an independent private research record before download. A sealed archive may contain inference failures and is evidence of the attempt.
5. Download the model archive and its separate receipt from the notebook’s output cell. Colab supports browser download or a private Drive copy of the closed files. On Kaggle, download them from the notebook's Files or Output area before ending the session. A private Quick Save with outputs can retain existing files where available. **Save & Run All** launches a separate run. [Kaggle Quick Save options](https://www.kaggle.com/product-feedback/161328)
6. Repeat in a fresh GPU runtime with `MODEL = "internvl"` and a new attempt. The private local return locations are `artifacts/gpu-pilot-results/gemma/` for E2B and `artifacts/gpu-pilot-results/internvl/` for InternVL. Retain original E4B logs separately. If the first E2B attempt encounters a reproducible platform restriction, preserve its original settings and failures before deciding on a fresh attempt or the separately reviewed fallback.

### Command-line alternative

From the writable, checksum-verified bundle checkout, repeat the following for each model. The example uses the documented CUDA 12.4 PyTorch 2.6 wheel pair and Python 3.11 or 3.12. Confirm the driver supports the selected wheels. [PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/#v260)

```sh
MODEL=gemma
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
python -m venv ".venv-pilot-$MODEL"
P=".venv-pilot-$MODEL/bin/python"
"$P" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
"$P" -m pip install -e . -r "requirements/$MODEL.txt"
"$P" -m pip check
"$P" -m hausavision doctor
```

Set `MODEL=internvl` in a separate runtime. The `doctor` report must show CUDA available and list the GPU and package versions. After installation, test an FP16 CUDA operation and check that the plan prints eight English and eight Hausa slots before proceeding.

```sh
"$P" -c 'import torch; assert torch.cuda.is_available(); x = torch.ones((16, 16), device="cuda", dtype=torch.float16); print((x @ x)[0, 0].item()); torch.cuda.synchronize()'
"$P" -m hausavision plan configs/gpu-pilot-v2.toml
```

The FP16 test should print `16.0`. Run the next commands only after confirming that the GPU, dependencies, and plan passed. Each model run selects one checkpoint.

```sh
"$P" -m hausavision run configs/gpu-pilot-v2.toml --model "$MODEL" --output runs/gpu-pilot-v2
"$P" -m hausavision verify "runs/gpu-pilot-v2/$MODEL/predictions.jsonl"
```

Preflight with the `plan` command and check exactly eight entries per language per model. The pilot uses greedy decoding with a shared 48-token ceiling, batch size one, and native per-model vision preprocessing. A complete set of terminal records can contain generation failures. Inspect `ok`, `error`, `usable`, `empty`, and `truncated` per condition. The approval command requires a sealed pilot for each selected checkpoint with at least one nonempty answer in each language as a minimum execution check. Set any stricter diagnostic threshold in the research decision record before confirmation. Preserve failed generations where available. Set explicit final precision and quantization to the pilot-tested choices. Record the verifier’s `seal_sha256` in the research log, then keep the whole model run directory in durable, access-controlled storage. Rerun `verify` with `--seal-sha256` against that independently recorded value when reopening a copied archive.

```sh
(set -C; tar -czf - -C runs/gpu-pilot-v2 "$MODEL" > "gpu-pilot-v2-$MODEL.tar.gz")
sha256sum "gpu-pilot-v2-$MODEL.tar.gz"
```

### Verify a returned archive locally

Compare the downloaded tarball checksum with the transport SHA-256 printed on the GPU host. Extract into a new private directory, then pass the separately recorded seal to the CPU verifier. The two hashes serve different purposes. The tarball hash checks the transfer and the seal checks the individual experimental files and their provenance.

```sh
cd /path/to/HausaVision
umask 077
shasum -a 256 "/path/to/downloaded-pilot.tar.gz"
mkdir -p runs/returned-pilots
mkdir runs/returned-pilots/gemma-e2b-v2-t4-01 &&
  tar -xzf "/path/to/downloaded-pilot.tar.gz" -C runs/returned-pilots/gemma-e2b-v2-t4-01
.venv/bin/python -m hausavision verify \
  runs/returned-pilots/gemma-e2b-v2-t4-01/gemma/predictions.jsonl \
  --seal-sha256 "$RECORDED_GEMMA_SEAL_SHA256"
```

Run verification from the same source snapshot recorded by the archive. Keep the input bundle so you can reproduce that source if the local checkout changes. Review the raw and extracted answers privately, including empty or truncated answers, the language used, and Hausa characters.

The versioned `native-v1` extractor derives each answer locally from the archived decoded continuation and its declared model/thinking mode. It preserves the continuation as emitted, including stop and reasoning delimiters, and does not need a checkpoint download for replay. Think traces with no closing boundary remain in the archive and yield an empty answer. Decoded control delimiters are handled according to the three pinned templates. A replayable answer confirms extraction consistency, while semantic correctness requires evaluation of the actual image and question.

This checkout was prepared on an Intel MacBook Pro with 16 GiB system RAM, up to 4 GB dedicated GPU VRAM, and no NVIDIA CUDA device. No full-checkpoint pilot was run on that host. The earlier InternVL CPU and MPS software smoke used the pinned publisher code with tiny random weights and belongs in software verification only.

## Carry forward the sealed Qwen v1 pilot

Qwen's original journal was sealed against v1 source and its original checkpoint registry. Verify it with the original v1 transfer bundle and recorded seal. If available, use the seal saved independently before transfer. The supplied companion receipt is the fallback for the already returned Qwen run. Keep those original artifacts in their private locations.

```sh
BASE=.venv/bin/python
QWEN_V1_BUNDLE=artifacts/gpu-pilot-transfer/hausavision-gpu-pilot-input-v1.tar.gz
QWEN_PILOT_PREDICTIONS=runs/returned-pilots/qwen-v1/qwen/predictions.jsonl
QWEN_V1_RECEIPT=artifacts/gpu-pilot-results/qwen/hausavision-qwen-pilot-v1.tar.gz.receipt.json
QWEN_SEAL_SHA256=$("$BASE" -c 'import json, sys; print(json.load(sys.stdin)["seal_sha256"])' < "$QWEN_V1_RECEIPT")
"$BASE" -m hausavision verify "$QWEN_PILOT_PREDICTIONS" \
  --qwen-v1-bundle "$QWEN_V1_BUNDLE" --seal-sha256 "$QWEN_SEAL_SHA256"
```

Once both revised GPU journals return, use the validation-only v2 config and the three verified journals to produce a new private development comparison. Set the Gemma and InternVL variables to the verified v2 journal paths. Run this from a checkout with the isolated v2 validation manifest and its images available. Keep the original Qwen record and seal. The comparison records each run's provenance and enforces shared pilot inputs and checkpoint-specific settings.

```sh
"$BASE" -m hausavision compare-pilots configs/gpu-pilot-v2.toml \
  "$QWEN_PILOT_PREDICTIONS" "$GEMMA_PILOT_PREDICTIONS" "$INTERNVL_PILOT_PREDICTIONS" \
  --qwen-v1-bundle "$QWEN_V1_BUNDLE" --qwen-v1-seal-sha256 "$QWEN_SEAL_SHA256" \
  --output runs/revised-development-pilot-comparison.json
```

For a Qwen-only handoff check, supply just its journal and use a separate private output path. The receipt lists Gemma and InternVL as pending. The complete development comparison requires their genuine sealed v2 returns.

## Final execution after author approval

Use a persistent Linux POSIX work volume. The runner uses exclusive file publication, locks and fsync. A notebook VM can disappear after disconnection. For hosted pilots, keep the live run on the local POSIX scratch disk and copy the entire model directory to private persistent storage at a closed checkpoint or at completion. A hard VM reset can destroy anything that has only been written to scratch. Restore the exact prior directory and software environment before resuming. For long confirmatory runs, prefer a durable POSIX volume with sufficient capacity and use a managed notebook only when that storage and restart behavior are verified. Never mount a public dataset as the destination for blind keys, run logs or copied HaVQA content.

1. Complete the remaining Notebook 13 pilots and retain the explicitly verified Qwen carry-forward if selected. Verify every pilot archive. Keep each seal checksum independently in the research record, with actual hardware, extraction checks, failures, and usable answers in English and Hausa.
2. Complete the exposure and author decision records from [PROTOCOL_APPROVAL](PROTOCOL_APPROVAL.md). Close the robustness review and export its final private ledger if RQ2/RQ3 are included. Change the final configuration's draft auto dtype to the explicit pilot-tested dtype for each model. Match pilot-tested quantization. If the hardware changes, check feasibility separately and record it before final inference.
3. Plan and retain exact item, condition, language, prompt and model settings without opening model weights. The command below uses bilingual-only as the example. Choose the agreed configuration and a new private approval path.
4. Use the same source checkout and locked CPU dependencies to approve the study and verify outputs. Run each large model in its own interpreter or fresh GPU session, one model at a time. Each model has its own run directory. Resume by repeating the exact run invocation. Terminal errors remain visible and are not retried by overwriting records. If a run is scientifically invalid, archive it and obtain approval for the documented rerun policy.
5. After closing all selected run archives, use verify with independently recorded seal digests. Keep final analysis separate from pilots. Supply finalized blinded judgments where approved. Use a new directory for every derived output.

```sh
FINAL=configs/confirmatory-bilingual.toml
BASE=.venv/bin/python
OUT=runs/confirmatory
APPROVAL=runs/approved/confirmatory-approval.json
"$BASE" -m hausavision plan "$FINAL" --items runs/approved/private-cohort.json
"$BASE" -m hausavision approve "$FINAL" \
  --researcher "$RESEARCHER_ID" --protocol-revision "$PROTOCOL_REVISION" \
  --decision-record "$AUTHOR_DECISION_RECORD" \
  --analysis-plan configs/analysis-plan.toml --output "$APPROVAL" \
  --pilot-run "$QWEN_PILOT_PREDICTIONS" \
  --qwen-v1-bundle "$QWEN_V1_BUNDLE" --qwen-v1-seal-sha256 "$QWEN_SEAL_SHA256" \
  --pilot-run "$GEMMA_PILOT_PREDICTIONS" \
  --pilot-run "$INTERNVL_PILOT_PREDICTIONS"

for MODEL in qwen gemma internvl; do
  P=".venv-pilot-$MODEL/bin/python"
  "$P" -m hausavision run "$FINAL" --model "$MODEL" --approval "$APPROVAL" --output "$OUT" || break
  "$BASE" -m hausavision verify "$OUT/$MODEL/predictions.jsonl" || break
done
```

Set each `*_PILOT_PREDICTIONS` variable to the matching verified local journal. Use `--calibration-record` on approval if the approved analysis plan enables hypothesis testing. The CPU verifier does not load model weights. Its completion result distinguishes an archive with usable predictions from a sealed all-error or all-empty archive. One seal digest protects the archived manifest, execution data, journal, and event log as a unit. Hashes verify consistency. An independently maintained research log and controlled storage support custody and authenticity.

```sh
.venv/bin/python -m hausavision verify runs/confirmatory/qwen/predictions.jsonl \
  --seal-sha256 "$QWEN_SEAL_SHA256"

.venv/bin/python -m hausavision analyze \
  runs/confirmatory/qwen/predictions.jsonl \
  runs/confirmatory/gemma/predictions.jsonl \
  runs/confirmatory/internvl/predictions.jsonl \
  --confirmatory --output artifacts/confirmatory-analysis
```

Repeat seal verification for Gemma and InternVL. For RQ3 supply the finalized `--pair-ratings` file from the matching verified review bundle. For answer correctness and language judgments supply `--ratings`. Notebook 10 exports packet and private-key files. Keep the key with the coordinator. Notebook 09 is the statistical interface, and Notebook 11 or the `figures` command exports reviewable charts and LaTeX tables. Add `--example-ids` and the exact `--dataset-manifest` to generate a private qualitative reference file from a previously selected list of verified prediction IDs. It records references to the approved dataset images. Check rights before including any example in a public artifact. [Human annotation guide](HUMAN_ANNOTATION_GUIDE.md)
