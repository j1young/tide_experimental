# TIDE: Temporal Incremental Draft Engine

This repository contains the artifact for reproducing the key results of the TIDE paper. The artifact consists of three components:

1. **Inference Serving Engine** (`inference/`): A patch to [SGLang](https://github.com/sgl-project/sglang) that enables runtime extraction of hidden states for draft model training.
2. **Draft Model Training Engine** (`training/`): A training pipeline that continuously fine-tunes the EAGLE-3 draft model using hidden states extracted by the inference engine.
3. **Benchmark Script** (`benchmark/`): A serving benchmark script that sends HuggingFace dataset requests to the inference engine and logs output-token throughput over time.

## Prerequisites

- **Hardware**: 8 NVIDIA H100 GPUs (inference), 4 AMD MI250 GPUs (training), shared filesystem (>= 2 TB)
- **OS**: Ubuntu 22.04
- **Python**: 3.12
- **CUDA**: 12.4 (inference node)
- **ROCm**: 6.4 (training node)

## Setup

### Step 1: Inference Serving Engine

Build SGLang with the TIDE patch for hidden state extraction.

```bash
# Clone SGLang and checkout the base commit
git clone https://github.com/sgl-project/sglang.git
cd sglang
git checkout 9434a0e50f53f41f99a09ddb76b2324e6a0574db

# Apply the TIDE patch
git apply /path/to/tide_experimental/inference/sglang_tide.diff

# Install SGLang
pip install -e "python"
```

Launch the inference server with speculative decoding and hidden state dumping enabled:

```bash
FLASHINFER_DISABLE_VERSION_CHECK=1 python -m sglang.launch_server \
    --model /path/to/gpt-oss-120b \
    --tp 4 \
    --disable-radix-cache \
    --speculative-algorithm EAGLE3 \
    --speculative-draft-model-path nvidia/gpt-oss-120b-Eagle3-long-context \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --trust-remote-code \
    --reasoning-parser gpt-oss \
    --enable-return-hidden-states \
    --enable-dump-hidden-states \
    --hidden-states-dump-path /path/to/shared_storage/hidden_states/pending \
    --dump-worker-num 4
```

Key parameters:
- `--speculative-num-draft-tokens 4`: Number of candidate tokens (gamma = 3, plus 1 bonus token)
- `--enable-dump-hidden-states`: Enables extraction of training signals during inference
- `--hidden-states-dump-path`: Path to the `pending/` subdirectory under the shared storage where hidden states are written (must be accessible from the training node). If the training engine uses `--hidden-states-dir /path/to/shared_storage/hidden_states`, set this to `/path/to/shared_storage/hidden_states/pending`
- `--dump-worker-num 4`: Number of worker processes for asynchronous hidden state dumping

### Step 2: Draft Model Training Engine

On a separate training node, build SpecForge with the TIDE patch:

```bash
# Clone SpecForge and checkout the base commit
git clone https://github.com/sgl-project/SpecForge.git
cd SpecForge
git checkout cd32229dd27c1f14fdedc8cb928762d94142ac98

# Apply the TIDE patch
git apply /path/to/tide_experimental/training/specforge_tide.diff

# Install SpecForge
pip install -v .
```

Launch the draft model training pipeline. The training engine monitors the shared storage for accumulated hidden states and triggers fine-tuning cycles.

```bash
cd /path/to/tide_experimental/training

python3 run_training_pipeline.py \
    --nproc-per-node 8 \
    --train-script /path/to/SpecForge/scripts/train_eagle3_offline.py \
    --load-draft-model-path /path/to/nvidia/gpt-oss-120b-Eagle3-long-context \
    --draft-model-config /path/to/nvidia/gpt-oss-120b-Eagle3-long-context/config.json \
    --hidden-states-dir /path/to/shared_storage/hidden_states \
    --target-model-path lmsys/gpt-oss-120b-bf16 \
    --output-dir ./outputs \
    --draft-model-dir ./draft_models \
    --draft-global-batch-size 16 \
    --draft-micro-batch-size 2 \
    --num-epochs 3 \
    --learning-rate 1e-4 \
    --max-length 4096 \
    --chat-template gpt-oss \
    --threshold 4096 \
    --server-host <inference_node_ip> \
    --server-port 30000
```

Key parameters:
- `--hidden-states-dir`: Must point to the same shared storage path as `--hidden-states-dump-path` in Step 1
- `--draft-global-batch-size 16`: Global batch size for training
- `--threshold 4096`: Number of hidden state chunks to accumulate before triggering a training cycle
- `--server-host` / `--server-port`: Address of the inference server for deploying updated draft model checkpoints

The training pipeline operates in a continuous loop:
1. Polls the shared storage for accumulated hidden state chunks (every 10 seconds)
2. When the threshold is reached, moves ready chunks to a processing directory
3. Runs distributed training via `torchrun`
4. Deploys the updated draft model checkpoint to the inference engine
5. Cleans up processed data and repeats

### Step 3: Benchmark

Once both the inference server (Step 1) and the training engine (Step 2) are running, send dataset requests to drive the end-to-end TIDE loop:

```bash
cd /path/to/tide_experimental/benchmark

python3 bench_hf_datasets.py \
    --dataset Aeala/ShareGPT_Vicuna_unfiltered \
    --num-prompts 100000 \
    --concurrency 64 \
    --host <inference_node_ip> \
    --port 30000 \
    --tokenizer /path/to/gpt-oss-120b \
    --disable-ignore-eos \
    --log-interval 30
```

Key parameters:
- `--concurrency 32`: Number of concurrent requests (use 32 or 64)
- `--num-prompts`: Total number of requests to send
- `--dataset`: HuggingFace dataset to use. Supported datasets:
  - `Aeala/ShareGPT_Vicuna_unfiltered` (conversational)
  - `AI-MO/NuminaMath-CoT` (mathematical reasoning)
  - `theblackcat102/evol-codealpaca-v1` (code generation)
  - `camel-ai/biology` (scientific text)
  - `FreedomIntelligence/alpaca-gpt4-korean` (Korean)
- `--disable-ignore-eos`: Use natural output lengths from the dataset

The benchmark script logs output-token throughput over time to a CSV file, showing how performance evolves as the draft model is incrementally adapted during inference.
