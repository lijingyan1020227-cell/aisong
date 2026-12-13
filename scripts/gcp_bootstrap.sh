#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/gcp_bootstrap.sh <GCP_PROJECT_ID> [GITHUB_OWNER/REPO=lijingyan1020227-cell/aisong] [REGION=us-central1]"
  exit 1
fi

PROJECT_ID="$1"
GITHUB_REPO="${2:-lijingyan1020227-cell/aisong}"
REGION="${3:-us-central1}"
BUCKET_NAME="${PROJECT_ID}-omnisonic"
AR_REPO="omnisonic"
SA_NAME="omnisonic-deployer"
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
POOL_NAME="github-pool"
PROVIDER_NAME="github-provider"

echo "==> Setting active project: $PROJECT_ID"
gcloud config set project "$PROJECT_ID"

echo "==> Enabling required Google Cloud APIs..."
gcloud services enable \
  run.googleapis.com \
  aiplatform.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  compute.googleapis.com \
  storage.googleapis.com \
  iamcredentials.googleapis.com

echo "==> Creating GCS Bucket gs://${BUCKET_NAME}..."
gcloud storage buckets create "gs://${BUCKET_NAME}" --location="$REGION" --uniform-bucket-level-access || true

echo "==> Creating Artifact Registry repo ${AR_REPO}..."
gcloud artifacts repositories create "$AR_REPO" \
  --repository-format=docker \
  --location="$REGION" \
  --description="OmniSonic-1.2B containers" || true

echo "==> Creating Service Account ${SA_EMAIL}..."
gcloud iam service-accounts create "$SA_NAME" --display-name="OmniSonic GitHub Actions Deployer" || true

for ROLE in \
  roles/run.admin \
  roles/aiplatform.user \
  roles/artifactregistry.writer \
  roles/cloudbuild.builds.editor \
  roles/storage.admin \
  roles/logging.viewer \
  roles/serviceusage.serviceUsageConsumer \
  roles/iam.serviceAccountUser; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="$ROLE" --quiet >/dev/null
done

echo "==> Configuring GitHub OIDC Workload Identity Federation..."
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
DEFAULT_COMPUTE_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
for ROLE in \
  roles/storage.admin \
  roles/artifactregistry.writer \
  roles/logging.logWriter; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${DEFAULT_COMPUTE_SA}" \
    --role="$ROLE" --quiet >/dev/null || true
done
gcloud iam workload-identity-pools create "$POOL_NAME" \
  --location="global" \
  --display-name="GitHub Actions Pool" || true

gcloud iam workload-identity-pools providers create-oidc "$PROVIDER_NAME" \
  --location="global" \
  --workload-identity-pool="$POOL_NAME" \
  --display-name="GitHub OIDC Provider" \
  --attribute-mapping="google.subject=assertion.sub,attribute.actor=assertion.actor,attribute.repository=assertion.repository" \
  --attribute-condition="assertion.repository == '${GITHUB_REPO}'" \
  --issuer-uri="https://token.actions.githubusercontent.com" || true

gcloud iam service-accounts add-iam-policy-binding "$SA_EMAIL" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL_NAME}/attribute.repository/${GITHUB_REPO}" >/dev/null

WIF_PROVIDER="projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL_NAME}/providers/${PROVIDER_NAME}"

echo ""
echo "================================================================="
echo "Bootstrap complete! Add these to GitHub Repo -> Settings -> Secrets and variables -> Actions:"
echo ""
echo "[Variables]"
echo "  GCP_PROJECT_ID = ${PROJECT_ID}"
echo "  GCP_REGION     = ${REGION}"
echo "  GCP_BUCKET     = ${BUCKET_NAME}"
echo ""
echo "[Secrets]"
echo "  GCP_WORKLOAD_IDENTITY_PROVIDER = ${WIF_PROVIDER}"
echo "  GCP_SERVICE_ACCOUNT            = ${SA_EMAIL}"
echo "================================================================="
