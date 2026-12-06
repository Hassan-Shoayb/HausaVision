# Bilingual GPU pilot

The [revised v2 pilot configuration](../configs/gpu-pilot-v2.toml) uses the same eight English–Hausa QA pairs and original images as the [v1 configuration](../configs/gpu-pilot.toml). Each model has eight English image requests and eight Hausa image requests. The pilot checks feasibility and usable responses. Model performance, robustness, and final test results require separate evaluation and approval. [Development amendment](PROTOCOL_AMENDMENT_GEMMA_E2B.md)

## Hardware and checkpoint revisions

Use one NVIDIA CUDA device at a time. All three 16-request development pilots ran on Tesla T4 with unquantized FP16. The largest recorded peak reserved allocation was about 14.1 GiB for InternVL. Longer sessions and larger eligible images can require more memory. NVIDIA specifies 16 GB GDDR6 and mixed FP16/FP32 support for the T4. Google estimates 11.4 GB for E2B BF16 weight loading versus 17.9 GB for the historical E4B checkpoint. The estimates include loading overhead and exclude runtime software and context growth. Record actual free memory before loading and capture peak memory during generation. If a run fails, retain the archive or logs and use a distinct attempt for changes to hardware, backend, precision, image budget, or quantization. [Gemma memory estimates](https://gemma.ai/models/gemma-4/#gemma-4-inference-memory-requirements) · [NVIDIA T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/)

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

Use [Notebook 14](../notebooks/14_gpu_confirmatory_focused.ipynb) with the [reduced-v1 configuration](../configs/confirmatory-reduced.toml). The approved run has 602 E01, 602 E02, 18 E05, and 18 E06 requests per model. The robustness comparisons and answer audit are exploratory. The runner uses its `confirmatory` mode as an approval and sealing safeguard. The coordinator keeps the production bundle and CPU verification record in the private local `artifacts/confirmatory-transfer/` directory. [Author checklist](PROTOCOL_APPROVAL.md#1-sign-the-cohort-before-opening-examples)

### Build the private input archive

Wait for both authors’ exposure declarations, approval of the exact eligible cohort and assignments, and the cross-author variant ledger. Use the existing verified preparation for `data/exploratory-reduced/candidate_image_disjoint.jsonl`, sibling `provenance.json`, and matching images. Keep the original preparation separately. The locked variant ledger is `data/exploratory-reduced/ledger.json`. Archive each decision and the original draft and review returns separately from the GPU bundle. The earlier pilot verification requires the original v1 and v2 transfer archives.

After the ledger closes, generate the exact unsigned inference record from the repository root.

```sh
umask 077
BASE=.venv/bin/python
COHORT_DECISION=runs/approved/reduced-cohort-decision.json
SAMPLE_DIR=runs/approved/reduced-sample
ANNOTATION_DECISION=runs/approved/reduced-annotation-decision.json
AUTHOR_DECISION_RECORD=runs/approved/reduced-inference-decision.json
APPROVAL=runs/approved/reduced-approval.json
BUNDLE=artifacts/confirmatory-transfer/reduced-input.tar.gz

"$BASE" tools/focused_study.py inference-draft \
  --cohort-decision "$COHORT_DECISION" --sample-dir "$SAMPLE_DIR" \
  --annotation-decision "$ANNOTATION_DECISION" \
  --output runs/approved/reduced-inference-decision.UNSIGNED.json
```

Both authors review the realized counts and hashes. Save an approved copy at `AUTHOR_DECISION_RECORD`. Each author enters their own `date` and `approval_reference` and sets their own flag after approval. Set the top-level `approved_for_inference` only after both author records are complete.

```sh
"$BASE" tools/focused_study.py approve \
  --cohort-decision "$COHORT_DECISION" --sample-dir "$SAMPLE_DIR" \
  --annotation-decision "$ANNOTATION_DECISION" --decision "$AUTHOR_DECISION_RECORD" \
  --output "$APPROVAL"
APPROVAL_SHA256=$(shasum -a 256 "$APPROVAL" | awk '{print $1}')
printf 'Machine approval SHA-256 %s\n' "$APPROVAL_SHA256"
"$BASE" tools/confirmatory_transfer.py build --approval "$APPROVAL" \
  --approval-sha256 "$APPROVAL_SHA256" --output "$BUNDLE"
shasum -a 256 "$BUNDLE"
```

Record the printed approval and archive SHA-256 hashes, the plan hash, and the four counts per model in a private log. The machine approval verifies the three sealed development runs. Qwen v1 and the v2 pilots replay with the exact source in their original checksum-pinned transfer bundles, preserving the source and seal of each run. The transfer contains the exact approved inputs, including the consolidated variant ledger, frozen code, requirements and machine approval. Keep original review exports, blinded answer-review routing keys and signed declarations local. If a robustness family has no valid item, return to the authors for a revised execution decision.

### Run one model per GPU session

1. Open Notebook 14 in a private NVIDIA CUDA runtime using Python 3.11 or 3.12. Upload the same private archive for each run. For a Colab upload, use `BUNDLE_PATH = "/content/reduced-input.tar.gz"` when the file is at that location. On Kaggle set the actual path of the archive in your authorized private input. Leave `ATTEMPT = "reduced-01"` for the first run. Set `MODEL = "qwen"`, `"gemma"`, or `"internvl"` for the selected checkpoint, and enter `BUNDLE_SHA256` and `APPROVAL_SHA256` from your log. Use a fresh runtime for the next model.
2. Run the setup cell. In section 1 set `VERIFY_APPROVED_INPUTS = True` and run it. In section 2 enable `INSTALL_ENVIRONMENT = True` for a new environment, then run it. The notebook installs Torch 2.6.0 and torchvision 0.21.0 for CUDA 12.4 with the pinned model dependencies. Inspect reported GPU memory and package versions. InternVL reached about 14.1 GiB reserved on the development T4. Prefer an available higher-memory GPU if the T4 has little headroom. Keep FP16 and the pinned settings.
3. Run section 3. Compare `plan_sha256` and counts with the log and require the model-specific CUDA FP16 probe to pass. In section 4 set `RUN_APPROVED_MODEL = True` and run it. Set `RUNS_PATH` to an authorized writable persistent POSIX volume if one is available. The default scratch location is ephemeral. If interrupted, preserve the entire existing model directory and resume with the exact same model, attempt, archive and runtime. Preserve failure records and obtain author approval for a changed attempt.
4. Run section 5 on completion. Record the run ID and completion seal SHA-256 in the private log. In section 6 export the verified archive and receipt, record the transport hash, and download both files before ending the runtime. Repeat from step 1 for the other checkpoints. The run log can contain terminal errors even when every slot is sealed.

### Resume an interrupted Colab run

With the default Colab paths, each model journal lives under `/content/hausavision-reduced-runs/reduced-01/<model>/`. If the runtime still has that directory, rerun section 4 with the same model, attempt, bundle, and execution environment. The runner checks the existing journal and processes only missing planned keys. A terminal inference error remains a recorded outcome.

For recovery across runtime resets, pause the run and wait for the runner to exit. Archive that entire model directory and download it to private storage. This example uses Qwen and the default paths. Use a new backup filename for each snapshot.

```sh
!test ! -e /content/qwen-reduced-01-resume-01.tar.gz && tar -C /content/hausavision-reduced-runs/reduced-01 -czf /content/qwen-reduced-01-resume-01.tar.gz qwen
```

In a fresh runtime, stage the same approved bundle and recreate the same model environment in sections 1–3. Upload your own backup and restore it into the empty attempt location before section 4.

```sh
!mkdir -p /content/hausavision-reduced-runs/reduced-01
!test ! -e /content/hausavision-reduced-runs/reduced-01/qwen && tar -C /content/hausavision-reduced-runs/reduced-01 -xzf /content/qwen-reduced-01-resume-01.tar.gz
```

Replace `qwen` with `gemma` or `internvl` in the directory and backup filenames for those runs. If Colab deletes the VM, recovery starts from the last backup you saved. [Colab runtime lifetime](https://research.google.com/colaboratory/faq.html)

### Return the sealed outputs and prepare the analysis

The default Colab export directory is `/content/hausavision-reduced-runs/exports/`. For example, Qwen writes `hausavision-qwen-reduced-01.tar.gz` and `hausavision-qwen-reduced-01.tar.gz.receipt.json`. Save both files unchanged under the local private `artifacts/confirmatory-returns/reduced-01/`. Use the independent hashes printed by Notebook 14, with one pair of hashes per model. Run the importer from the exact source used to prepare the bundle.

```sh
BASE=.venv/bin/python
APPROVAL=runs/approved/reduced-approval.json
# Set APPROVAL_SHA256 from the frozen private transfer verification record.
MODEL=qwen
ARCHIVE="artifacts/confirmatory-returns/reduced-01/hausavision-$MODEL-reduced-01.tar.gz"
RECEIPT="$ARCHIVE.receipt.json"
# Set RECORDED_ARCHIVE_SHA256 and RECORDED_SEAL_SHA256 from this model's private run log.
"$BASE" tools/confirmatory_transfer.py import-run \
  --archive "$ARCHIVE" --receipt "$RECEIPT" \
  --archive-sha256 "$RECORDED_ARCHIVE_SHA256" --seal-sha256 "$RECORDED_SEAL_SHA256" \
  --approval "$APPROVAL" --approval-sha256 "$APPROVAL_SHA256" \
  --model "$MODEL" --output runs/returned-exploratory/reduced-01
```

The importer checks the independent anchors and exact approved study, verifies the five sealed files, and writes once. After all three returns are verified, export the two blinded answer packets for the frozen 20-image sample. Keep the two first-pass records and the consensus and uncertainty dispositions. Run the frozen analysis and figures on the independently verified journals. This execution path uses lexical paired robustness estimates and a separate blinded semantic audit of baseline answers. [Independent review procedure](INDEPENDENT_REVIEW_PACKETS.md)

```sh
"$BASE" -m hausavision figures \
  "$QWEN_FINAL_PREDICTIONS" "$GEMMA_FINAL_PREDICTIONS" "$INTERNVL_FINAL_PREDICTIONS" \
  --confirmatory --output artifacts/reduced-v1-analysis/lexical
```

The lexical output includes `analysis.json`, condition and paired tables, and publication figures. Describe E05 and E06 as exploratory. The internal `--confirmatory` flag enforces custody and frozen statistics.
