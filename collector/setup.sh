#!/usr/bin/env bash
# Set up the usage statistics' collector in its Google Cloud project, and
# deploy it from this checkout.
#
# In the statistics project, which is used for nothing else, it creates:
#   - an exclusion for Cloud Run's request logs, which hold senders' IP
#     addresses. It comes first: nothing is deployed without it,
#   - the BigQuery dataset "usage" with the tables "days" and "summaries",
#     which delete their rows after 365 days,
#   - the service account "usage-collector", which may only add rows to those
#     two tables (with a role of its own, because Google's roles that may add
#     rows may also read and delete them),
#   - the Artifact Registry repository "collector", which keeps 2 images,
#   - the Cloud Run service "usage-collector": open to the internet, at most
#     one instance and none when idle.
# It builds the image here with Docker and pushes it. It doesn't touch billing,
# budgets or the spending cap.
#
# Safe to run again: every step checks the current state first. Running it
# again also deploys the current code and Debian and Python packages.
#
# Usage:
#   collector/setup.sh [--no-deploy]
#
# Reads ORANGE3_CLOUD_STATS_PROJECT, ORANGE3_CLOUD_STATS_REGION and
# ORANGE3_CLOUD_GCLOUD_CONFIG (whose account it uses) from .orange3-cloud-dev.env.
#
# To close the collector at once:
#   gcloud run services update usage-collector --ingress internal

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$ROOT/.orange3-cloud-dev.env"
# shellcheck source=scripts/env-file.sh
source "$ROOT/scripts/env-file.sh"
NAME="usage-collector"
DATASET="usage"
AR_REPO="collector"
KEEP_IMAGES=2
KEEP_SECONDS=$((365 * 24 * 3600))
TIME_TRAVEL_HOURS=48  # BigQuery's least; it can show when a row was added for that long
ROLE="usageCollector"
# BigQuery takes rows only from accounts that may also see the table's description
# (tables.get: its columns and number of rows, but no rows).
ROLE_PERMISSIONS="bigquery.tables.get,bigquery.tables.updateData"
EXCLUSION="no-request-logs"
EXCLUSION_FILTER='LOG_ID("run.googleapis.com/requests")'
APIS=(
  artifactregistry.googleapis.com
  bigquery.googleapis.com
  iam.googleapis.com
  logging.googleapis.com
  run.googleapis.com
)
DEPLOY=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-deploy) DEPLOY=0; shift ;;
    -h|--help) sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

PROJECT_ID="$(env_get ORANGE3_CLOUD_STATS_PROJECT)"
REGION="$(env_get ORANGE3_CLOUD_STATS_REGION)"
CONFIG_NAME="$(env_get ORANGE3_CLOUD_GCLOUD_CONFIG)"
[[ -n "$PROJECT_ID" && -n "$REGION" && -n "$CONFIG_NAME" ]] || { echo "Incomplete $ENV_FILE." >&2; exit 1; }
SA_EMAIL="$NAME@$PROJECT_ID.iam.gserviceaccount.com"
REGISTRY="$REGION-docker.pkg.dev"
IMAGE="$REGISTRY/$PROJECT_ID/$AR_REPO/$NAME"

g() { gcloud --configuration="$CONFIG_NAME" --project="$PROJECT_ID" --quiet "$@"; }
b() { CLOUDSDK_ACTIVE_CONFIG_NAME="$CONFIG_NAME" bq --quiet --project_id="$PROJECT_ID" --location="$REGION" "$@"; }

say() { printf '%s\n' "$*"; }
did() { printf '  changed: %s\n' "$*"; }
ok() { printf '  ok: %s\n' "$*"; }
quiet() {  # run a command whose progress messages matter only if it fails
  local output
  output="$("$@" 2>&1)" || { printf '%s\n' "$output" >&2; return 1; }
}

say "1. APIs"
ENABLED="$(g services list --enabled --format='value(config.name)')"
MISSING=()
for api in "${APIS[@]}"; do
  grep -qx "$api" <<<"$ENABLED" || MISSING+=("$api")
done
if [[ ${#MISSING[@]} -eq 0 ]]; then
  ok "all ${#APIS[@]} APIs enabled"
else
  g services enable "${MISSING[@]}"
  did "enabled ${MISSING[*]}"
fi

say "2. No request logs"
excluded() {
  g logging sinks describe _Default --format=json | python3 -c '
import json, sys
exclusions = json.load(sys.stdin).get("exclusions", [])
sys.exit(not any(e["name"] == sys.argv[1] and e["filter"] == sys.argv[2] and not e.get("disabled")
                 for e in exclusions))' "$EXCLUSION" "$EXCLUSION_FILTER"
}
if excluded; then
  ok "exclusion '$EXCLUSION'"
else
  if grep -q "$EXCLUSION" <<<"$(g logging sinks describe _Default --format='value(exclusions.name)')"; then
    quiet g logging sinks update _Default --remove-exclusions="$EXCLUSION"  # with another filter
  fi
  quiet g logging sinks update _Default \
    --add-exclusion="^|^name=$EXCLUSION|description=Request logs hold IP addresses|filter=$EXCLUSION_FILTER"
  did "added exclusion '$EXCLUSION'"
fi
excluded || { echo "The exclusion of request logs isn't in place, so nothing is deployed." >&2; exit 1; }
# Google applies it everywhere only after some minutes: 4 minutes after it was
# added, one request in 14 was still logged. Counted from the sink's last change,
# so that a run after an interrupted one waits too.
SINK_CHANGED="$(g logging sinks describe _Default --format='value(updateTime)')"
WAIT="$(python3 -c '
import sys
from datetime import datetime, timezone
changed = datetime.strptime(sys.argv[1][:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
print(max(0, 600 - int((datetime.now(timezone.utc) - changed).total_seconds())))' "$SINK_CHANGED")"
if [[ $WAIT -gt 0 ]]; then
  say "  waiting $WAIT seconds, until Google applies the exclusion everywhere"
  sleep "$WAIT"
fi

say "3. BigQuery dataset '$DATASET'"
if b show --dataset "$DATASET" >/dev/null 2>&1; then
  ok "dataset exists"
else
  b mk --dataset --max_time_travel_hours="$TIME_TRAVEL_HOURS" \
    --description="orange3-cloud's anonymous usage statistics" "$DATASET" >/dev/null
  did "created dataset"
fi
for table in days summaries; do
  schema="$ROOT/collector/schema-$table.json"
  if b show "$DATASET.$table" >/dev/null 2>&1; then
    # BigQuery only takes changes that keep the old rows, such as new columns.
    b update --time_partitioning_expiration="$KEEP_SECONDS" "$DATASET.$table" "$schema" >/dev/null
    ok "table $table (schema and expiration set again)"
  else
    b mk --table --time_partitioning_type=DAY --time_partitioning_field=date \
      --time_partitioning_expiration="$KEEP_SECONDS" "$DATASET.$table" "$schema" >/dev/null
    did "created table $table"
  fi
done

say "4. Service account '$NAME', which may only add rows"
if g iam service-accounts describe "$SA_EMAIL" >/dev/null 2>&1; then
  ok "service account exists"
else
  g iam service-accounts create "$NAME" --display-name="Usage statistics' collector" >/dev/null
  did "created service account"
  sleep 10  # until IAM policies can name it
fi
PERMISSIONS="$(g iam roles describe "$ROLE" --format='value(includedPermissions)' 2>/dev/null || true)"
if [[ "${PERMISSIONS//;/,}" == "$ROLE_PERMISSIONS" ]]; then
  ok "role '$ROLE'"
elif [[ -n "$PERMISSIONS" ]]; then
  g iam roles update "$ROLE" --permissions="$ROLE_PERMISSIONS" >/dev/null
  did "reset role '$ROLE' (Google can take 10 minutes to apply it)"
else
  g iam roles create "$ROLE" --title="Usage statistics' collector" --stage=GA \
    --description="Add rows to a table, without reading it" \
    --permissions="$ROLE_PERMISSIONS" >/dev/null
  did "created role '$ROLE' (Google can take 10 minutes to apply it)"
fi
MEMBER="serviceAccount:$SA_EMAIL"
CUSTOM_ROLE="projects/$PROJECT_ID/roles/$ROLE"
for table in days summaries; do
  if b get-iam-policy --format=json "$DATASET.$table" | python3 -c '
import json, sys
bindings = json.load(sys.stdin).get("bindings", [])
sys.exit(not any(b["role"] == sys.argv[1] and sys.argv[2] in b["members"] for b in bindings))' \
    "$CUSTOM_ROLE" "$MEMBER"; then
    ok "may add rows to $table"
  else
    b add-iam-policy-binding --member="$MEMBER" --role="$CUSTOM_ROLE" "$DATASET.$table" >/dev/null
    did "allowed it to add rows to $table"
  fi
done

say "5. Artifact Registry repository '$AR_REPO'"
if g artifacts repositories describe "$AR_REPO" --location="$REGION" >/dev/null 2>&1; then
  ok "repository exists"
else
  g artifacts repositories create "$AR_REPO" --location="$REGION" --repository-format=docker \
    --description="The usage statistics' collector" >/dev/null
  did "created repository"
fi
CLEANUP="$(printf '[
  {"name": "delete-old", "action": {"type": "Delete"}, "condition": {"tagState": "any"}},
  {"name": "keep-newest", "action": {"type": "Keep"}, "mostRecentVersions": {"keepCount": %d}}
]' "$KEEP_IMAGES")"
g artifacts repositories set-cleanup-policies "$AR_REPO" --location="$REGION" \
  --policy=<(printf '%s' "$CLEANUP") --no-dry-run >/dev/null
ok "keeps the newest $KEEP_IMAGES images (set again)"

if [[ $DEPLOY -eq 0 ]]; then
  say "Not deployed (--no-deploy)."
  exit 0
fi

say "6. Image"
METADATA="$(mktemp)"
trap 'rm -f "$METADATA"; docker logout "https://$REGISTRY" >/dev/null 2>&1' EXIT
# A short-lived token, so that Docker's configuration stays as it was.
g auth print-access-token | docker login -u oauth2accesstoken --password-stdin "https://$REGISTRY" >/dev/null 2>&1
docker buildx build -q -f "$ROOT/collector/Dockerfile" --platform linux/amd64 --provenance=false \
  --metadata-file "$METADATA" -t "$IMAGE:latest" --push "$ROOT" >/dev/null
DIGEST="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["containerimage.digest"])' "$METADATA")"
did "pushed $NAME@${DIGEST:0:19}"

say "7. Cloud Run service '$NAME'"
quiet g run deploy "$NAME" --region="$REGION" --image="$IMAGE@$DIGEST" --service-account="$SA_EMAIL" \
  --allow-unauthenticated --ingress=all --port=8080 \
  --min-instances=0 --max-instances=1 --max=1 --concurrency=40 \
  --cpu=1 --memory=512Mi --cpu-throttling --no-cpu-boost --timeout=10
did "deployed"
# The address with the hash, which stays the same as long as the service exists.
URL="$(g run services describe "$NAME" --region="$REGION" --format='value(status.url)')"
say "The collector: $URL"
