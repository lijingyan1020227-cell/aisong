#!/usr/bin/env bash
set -euo pipefail

# Provision and launch multi-host Google TRC Free TPU Pod training (0 cost with TRC quota)
# Usage: bash scripts/trc_tpu_launch.sh <TPU_NAME> <ZONE=us-central2-b> <ACCELERATOR=v4-32> <GCS_BUCKET>

TPU_NAME="${1:-omnisonic-trc-pod}"
ZONE="${2:-us-central2-b}"
ACCEL="${3:-v4-32}"
GCS_BUCKET="${4:-}"
REPO_URL="https://github.com/lijingyan1020227-cell/aisong.git"

echo "==> Creating TPU VM ${TPU_NAME} (${ACCEL}) in ${ZONE}..."
gcloud compute tpus tpu-vm create "${TPU_NAME}" \
  --zone="${ZONE}" \
  --accelerator-type="${ACCEL}" \
  --version="tpu-ubuntu2204-base" || true

echo "==> Installing PyTorch/XLA & OmniSonic across all TPU Pod workers..."
gcloud compute tpus tpu-vm ssh "${TPU_NAME}" --zone="${ZONE}" --worker=all --command="
  set -e
  if [ ! -d aisong ]; then git clone ${REPO_URL}; fi
  cd aisong && git pull
  pip install --upgrade pip
  pip install torch~=2.4.0 torch_xla[tpu]~=2.4.0 -f https://storage.googleapis.com/libtpu-releases/index.html
  pip install safetensors pyyaml numpy pypinyin soundfile webdataset datasets librosa scipy google-cloud-storage
"

echo "==> Launching distributed XLA FSDP training of OmniSonic-3B across TPU Pod..."
gcloud compute tpus tpu-vm ssh "${TPU_NAME}" --zone="${ZONE}" --worker=all --command="
  cd aisong
  export OMNISONIC_BUCKET='${GCS_BUCKET}'
  python3 -m omnisonic.train.train_tpu_xla \
    --config configs/ultra_3b_tpu.yaml \
    --gcs-bucket '${GCS_BUCKET}' \
    --promote
"
