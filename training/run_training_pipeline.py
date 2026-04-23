#!/usr/bin/env python3
"""
Training pipeline script that:
1. Checks if hidden states chunks meet file count threshold (polls every 10s if not met)
2. Atomically moves ready chunks to processing directory
3. Runs training via torchrun if threshold is met
4. Sends curl request to sglang server with draft-model-dir
5. Cleans up processed chunks
6. Repeats from step 1 (continuous training loop)

File Structure:
  hidden_states_dir/
    ├── pending/
    │   ├── chunk_0001/         (ready)
    │   ├── chunk_0002/         (ready)
    │   ├── _chunk_0003/        (generating...)
    │   └── ...
    └── processing/
        └── merged_20251023_140000/  (deleted after training)

  draft_model_dir/
    ├── merged_20251023_140000/  (deployed model v1)
    │   ├── config.json
    │   ├── model.safetensors
    │   └── ...
    └── merged_20251023_150000/  (deployed model v2, latest)
        └── ...

Completion Mechanism:
  - Chunks being generated have underscore prefix: _chunk_0003/
  - When complete, renamed to: chunk_0003/ (no underscore)
  - Only chunks without underscore are considered ready for training
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple


def count_hidden_states_files(hidden_states_dir: str) -> int:
    """Count the number of files in a hidden states directory. Returns 0 if directory doesn't exist."""
    try:
        if not os.path.exists(hidden_states_dir) or not os.path.isdir(hidden_states_dir):
            return 0
        count = len([f for f in os.listdir(hidden_states_dir) if os.path.isfile(os.path.join(hidden_states_dir, f))])
        return count
    except Exception as e:
        print(f"Warning: Error reading directory {hidden_states_dir}: {e}")
        return 0


def ensure_directories(hidden_states_dir: str) -> Tuple[str, str]:
    """Ensure pending and processing directories exist."""
    pending_dir = os.path.join(hidden_states_dir, "pending")
    processing_dir = os.path.join(hidden_states_dir, "processing")

    os.makedirs(pending_dir, exist_ok=True)
    os.makedirs(processing_dir, exist_ok=True)

    return pending_dir, processing_dir


def collect_ready_chunks(pending_dir: str, threshold: int) -> Tuple[List[str], int]:
    """
    Collect ready chunks that:
    1. Do NOT have underscore prefix (indicates chunk is complete)
    2. Total file count meets threshold

    Returns: (list of chunk directory paths, total file count)
    """
    # Find all chunk directories without underscore prefix
    all_chunks = sorted(glob.glob(os.path.join(pending_dir, "chunk_*")))
    # Find all .ckpt files directly under pending_dir
    all_ckpt_files = sorted(glob.glob(os.path.join(pending_dir, "*.ckpt")))

    ready_chunks = []
    total_files = 0

    # 1. Include chunk directories
    for chunk_path in all_chunks:
        chunk_name = os.path.basename(chunk_path)

        # Skip if it starts with underscore or is not a directory
        if chunk_name.startswith("_") or not os.path.isdir(chunk_path):
            continue

        file_count = count_hidden_states_files(chunk_path)
        ready_chunks.append(chunk_path)
        total_files += file_count
        if total_files >= threshold:
            return ready_chunks, total_files

    # 2. Include .ckpt files directly (each counts as 1 file)
    for ckpt_file in all_ckpt_files:
        ready_chunks.append(ckpt_file)
        total_files += 1
        if total_files >= threshold:
            break

    return ready_chunks, total_files


def move_chunks_to_processing(
    chunk_paths: List[str],
    hidden_processing_dir: str
) -> str:
    """
    Atomically move chunks to processing directory.
    Merges multiple chunk directories into single directory for training.

    Returns: merged_hidden_states_path
    """
    import datetime

    # Create unique processing identifier
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    merged_hidden_dir = os.path.join(hidden_processing_dir, f"merged_{timestamp}")

    os.makedirs(merged_hidden_dir, exist_ok=True)

    # Move hidden states chunks or files to merged directory
    for chunk_path in chunk_paths:
        chunk_name = os.path.basename(chunk_path)
        dest_path = os.path.join(merged_hidden_dir, chunk_name)
        if os.path.isdir(chunk_path):
            shutil.move(chunk_path, dest_path)
        elif os.path.isfile(chunk_path):
            shutil.move(chunk_path, dest_path)
        else:
            print(f"Warning: {chunk_path} is neither a ckpt file nor a directory. Skipping.")

    return merged_hidden_dir


def run_training_script(
    train_script: str,
    draft_model_config: str,
    train_hidden_states_path: str,
    target_model_path: str,
    output_dir: str,
    draft_global_batch_size: int,
    draft_micro_batch_size: int,
    num_epochs: int,
    learning_rate: float,
    max_length: int,
    chat_template: str,
    baseline_dir: str,
    nproc_per_node: int
) -> bool:
    """Run the training script via torchrun."""
    cmd = [
        "torchrun",
        "--standalone",
        "--nproc_per_node", str(nproc_per_node),
        train_script,
        "--target-model-path", target_model_path,
        "--draft-model-config", draft_model_config,
        "--train-hidden-states-path", train_hidden_states_path,
        "--output-dir", output_dir,
        "--draft-global-batch-size", str(draft_global_batch_size),
        "--draft-micro-batch-size", str(draft_micro_batch_size),
        "--num-epochs", str(num_epochs),
        "--learning-rate", str(learning_rate),
        "--max-length", str(max_length),
        "--chat-template", chat_template,
    ]
    if baseline_dir is not None:
        cmd.extend(["--baseline-dir", baseline_dir])

    print(f"Running training script: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Error: Training script failed with return code {e.returncode}")
        return False
    except Exception as e:
        print(f"Error running training script: {e}")
        return False


def deploy_draft_model(sglang_host: str, sglang_port: int, model_path: str) -> bool:
    """Deploy draft model to SGLang server by sending update request."""
    try:
        # Construct the SGLang API endpoint URL
        sglang_url = f"http://{sglang_host}:{sglang_port}/update_weights_from_disk"

        # Construct the payload
        payload = json.dumps({"model_path": model_path, "is_draft_model": True})

        cmd = [
            "curl",
            "-X", "POST",
            sglang_url,
            "-H", "Content-Type: application/json",
            "-d", payload
        ]

        print(f"Deploying draft model to SGLang server: {' '.join(cmd)}")

        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"SGLang server response: {result.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error: Failed to deploy draft model to SGLang server: {e}")
        print(f"stderr: {e.stderr}")
        return False
    except Exception as e:
        print(f"Error deploying draft model: {e}")
        return False


def cleanup_and_archive(hidden_states_path: str, output_dir: str) -> None:
    """
    Delete hidden states and output directory.
    """
    try:
        # Delete hidden states directory
        hidden_states_path_obj = Path(hidden_states_path)
        if hidden_states_path_obj.is_dir():
            shutil.rmtree(hidden_states_path)
            print(f"Deleted directory: {hidden_states_path}")
        else:
            print(f"Warning: Hidden states path does not exist: {hidden_states_path}")

        # Delete output directory (training checkpoints)
        output_path = Path(output_dir)
        if output_path.is_dir():
            shutil.rmtree(output_dir)
            print(f"Deleted output directory: {output_dir}")
        else:
            print(f"Warning: Output directory does not exist: {output_dir}")
    except Exception as e:
        print(f"Error during cleanup: {e}")


def wait_for_data(hidden_states_dir: str, threshold: int, poll_interval: int = 10) -> Tuple[List[str], int]:
    """
    Wait until hidden states chunks meet threshold, polling every poll_interval seconds.
    Returns: (list of ready chunk paths, total file count)
    """
    hidden_pending_dir, _ = ensure_directories(hidden_states_dir)

    while True:
        ready_chunks, total_files = collect_ready_chunks(hidden_pending_dir, threshold)
        print(f"Found {len(ready_chunks)} ready chunks with {total_files} total files")

        if total_files >= threshold:
            print(f"File count ({total_files}) meets threshold ({threshold}). Preparing for training...")
            return ready_chunks, total_files

        print(f"File count ({total_files}) is below threshold ({threshold}). Waiting {poll_interval}s before next check...")
        time.sleep(poll_interval)


def run_training_cycle(args, previous_draft_model_path: str = None) -> Tuple[bool, str]:
    """
    Run one complete training cycle: wait for data, train, deploy, cleanup.

    Args:
        args: Command-line arguments
        previous_draft_model_path: Path to draft model from previous cycle (None for first cycle)

    Returns:
        Tuple of (success: bool, draft_model_path: str or None)
    """
    # Step 1: Wait for sufficient hidden states chunks
    print(f"Checking for ready chunks in {args.hidden_states_dir}...")
    ready_chunks, total_files = wait_for_data(args.hidden_states_dir, args.threshold, args.poll_interval)

    # Step 2: Move chunks to processing
    print(f"Moving {len(ready_chunks)} chunks ({total_files} files) to processing...")
    hidden_pending_dir, hidden_processing_dir = ensure_directories(args.hidden_states_dir)

    merged_hidden_path = move_chunks_to_processing(
        ready_chunks,
        hidden_processing_dir
    )

    print(f"Merged hidden states: {merged_hidden_path}")

    # Extract merged filename (e.g., "merged_20251023_140000" from path)
    merged_basename = os.path.basename(merged_hidden_path)

    # Create timestamped output directory for this cycle
    cycle_output_dir = os.path.join(args.output_dir, merged_basename)
    os.makedirs(cycle_output_dir, exist_ok=True)

    # Step 3: Set baseline directory for training
    baseline_dir = None
    if previous_draft_model_path and os.path.exists(previous_draft_model_path):
        print(f"Using previous draft model as baseline: {previous_draft_model_path}")
        baseline_dir = previous_draft_model_path
    elif args.load_draft_model_path and os.path.exists(args.load_draft_model_path):
        print(f"Start training from provided draft model path: {args.load_draft_model_path}")
        baseline_dir = args.load_draft_model_path
    else:
        print("No previous draft model found. Starting training from scratch.")

    # Step 4: Run training script
    print(f"Starting training with {total_files} files...")
    training_success = run_training_script(
        train_script=args.train_script,
        draft_model_config=args.draft_model_config,
        train_hidden_states_path=merged_hidden_path,
        target_model_path=args.target_model_path,
        output_dir=cycle_output_dir,
        draft_global_batch_size=args.draft_global_batch_size,
        draft_micro_batch_size=args.draft_micro_batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        chat_template=args.chat_template,
        baseline_dir=baseline_dir,
        nproc_per_node=args.nproc_per_node,
    )

    if not training_success:
        print("Training failed. Skipping deployment and cleanup.")
        return False, None

    print("Training completed successfully!")

    # Step 5: Copy final epoch to draft model directory with dataset name
    final_epoch_path = f"{cycle_output_dir}/epoch_{args.num_epochs - 1}"
    draft_model_path = os.path.join(args.draft_model_dir, merged_basename)

    print(f"Copying final epoch to: {draft_model_path}")

    if os.path.exists(final_epoch_path):
        # Create draft model directory if it doesn't exist
        os.makedirs(args.draft_model_dir, exist_ok=True)

        # Remove existing model with same name if it exists
        if os.path.exists(draft_model_path):
            shutil.rmtree(draft_model_path)

        # Copy final epoch to draft model directory with dataset-based name
        shutil.copytree(final_epoch_path, draft_model_path)
        print(f"Draft model saved to: {draft_model_path}")
    else:
        print(f"Warning: Final epoch path not found: {final_epoch_path}")
        return False, None

    # Step 6: Cleanup and archive
    if not args.skip_cleanup:
        print("Cleaning up...")
        cleanup_and_archive(merged_hidden_path, cycle_output_dir)
        print("Cleanup completed!")
    else:
        print("Skipping cleanup (--skip-cleanup flag set)")

    print("Training cycle completed successfully!")
    return True, draft_model_path


def main():
    parser = argparse.ArgumentParser(
        description="Run continuous training pipeline with file count threshold check"
    )
    parser.add_argument(
        "--nproc-per-node",
        type=int,
        default=8,
        help="Number of processes per node for torchrun (default: 8)"
    )
    parser.add_argument(
        "--train-script",
        required=True,
        help="Path to train_eagle3_offline.py"
    )
    parser.add_argument(
        "--draft-model-config",
        required=True,
        help="Path to draft model config JSON"
    )
    parser.add_argument(
        "--hidden-states-dir",
        required=True,
        help="Base directory for hidden states (contains pending/ and processing/ subdirs)"
    )
    parser.add_argument(
        "--target-model-path",
        default="lmsys/gpt-oss-120b-bf16",
        help="Path to target model (default: lmsys/gpt-oss-120b-bf16)"
    )
    parser.add_argument(
        "--load-draft-model-path",
        type=str,
        default=None,
        help="Path to a draft model directory to resume training from (used only for the first cycle; if not set, training starts from scratch)"
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for training checkpoints (will be deleted after training)"
    )
    parser.add_argument(
        "--draft-model-dir",
        required=True,
        help="Directory to save the final draft model (used for deployment)"
    )
    parser.add_argument(
        "--draft-global-batch-size",
        type=int,
        default=16,
        help="Draft model global batch size (default: 16)"
    )
    parser.add_argument(
        "--draft-micro-batch-size",
        type=int,
        default=1,
        help="Draft model micro batch size (default: 1)"
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=10,
        help="Number of training epochs (default: 10)"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Learning rate (default: 1e-4)"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=2048,
        help="Maximum sequence length (default: 2048)"
    )
    parser.add_argument(
        "--chat-template",
        default="gpt-oss",
        help="Chat template to use (default: gpt-oss)"
    )
    parser.add_argument(
        "--threshold",
        type=int,
        required=True,
        help="Minimum file count threshold to trigger training"
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=10,
        help="Seconds to wait between threshold checks (default: 10)"
    )
    parser.add_argument(
        "--sglang-host",
        default='127.0.0.1',
        help="SGLang server URL for model deployment"
    )
    parser.add_argument(
        "--sglang-port",
        type=int,
        default=30000,
        help="SGLang server URL for model deployment"
    )
    parser.add_argument(
        "--skip-cleanup",
        action="store_true",
        help="Skip cleanup of training data and hidden states"
    )

    args = parser.parse_args()

    # Continuous training loop
    print("Starting continuous training pipeline...")
    print(f"Monitoring: {args.hidden_states_dir}")
    print(f"Threshold: {args.threshold} files")
    print(f"Poll interval: {args.poll_interval}s")
    print("Press Ctrl+C to stop\n")

    cycle_count = 0
    previous_draft_model_path = None

    try:
        while True:
            cycle_count += 1
            print(f"\n{'='*60}")
            print(f"Training Cycle #{cycle_count}")
            print(f"{'='*60}\n")

            success, new_draft_model_path = run_training_cycle(args, previous_draft_model_path)

            if not success:
                print(f"Cycle #{cycle_count} failed. Continuing to next cycle...\n")
                # Keep previous draft model path for retry
            else:
                print(f"Cycle #{cycle_count} completed successfully!\n")

                # Deploy the trained draft model to SGLang server
                if new_draft_model_path:
                    print(f"Deploying draft model to SGLang server at {args.sglang_host}:{args.sglang_port}...")
                    deploy_success = deploy_draft_model(args.sglang_host, args.sglang_port, new_draft_model_path)

                    if deploy_success:
                        print("Draft model deployed successfully!")
                    else:
                        print("Warning: Failed to deploy draft model to SGLang server")
                        print("Training was successful, but deployment failed. Model saved at:", new_draft_model_path)

                # Update previous draft model path for next cycle (regardless of deployment result)
                previous_draft_model_path = new_draft_model_path
    except KeyboardInterrupt:
        print("\n\nReceived interrupt signal. Shutting down gracefully...")
        print(f"Completed {cycle_count} training cycles.")
        sys.exit(0)


if __name__ == "__main__":
    main()
