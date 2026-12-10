#!/usr/bin/env bash
# Restore trained model checkpoints (GitHub Release v2.0-rebuild-weights) and/or
# decompress the frozen compute ledger into their canonical workspace paths.
#
# Usage:
#   bash scripts/download_weights.sh [core|m3|m0|all|review|ledger]
#
# Profiles:
#   core    (default, ~3.70 GiB)  4 flagship M3 checkpoints (m3_std_sample_mean, m3_std_stcot, m3_aug_noswap_4k, m3_aug_noswap_2k) + cost ledger
#   m3      (~4.62 GiB)           All 5 M3 multitask checkpoints (flan-t5-base) + cost ledger
#   m0      (~5.21 GiB)           All 9 M0 per-task baseline checkpoints (flan-t5-base, bart-base, flan-t5-small) + cost ledger
#   all     (~9.83 GiB)           All 14 formal trained checkpoints + cost ledger
#   review  (~2 MB)               Standalone Report/Poster/Oral Script/Summary Tables review bundle
#   ledger  (offline, 0 network)  Decompress artifacts/runs/cost_ledger.jsonl.gz -> artifacts/runs/cost_ledger.jsonl

set -euo pipefail

REPO="${GITHUB_REPO:-zzhu502/AIAA4051-NLP-Project6}"
TAG="${RELEASE_TAG:-v2.0-rebuild-weights}"
PROFILE="${1:-core}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

restore_ledger() {
    local gz="artifacts/runs/cost_ledger.jsonl.gz"
    local raw="artifacts/runs/cost_ledger.jsonl"
    if [[ -f "${raw}" ]]; then
        echo "[ledger] Already present: ${raw}"
        return 0
    fi
    if [[ ! -f "${gz}" ]]; then
        echo "[ledger] Warning: ${gz} not found; skipping ledger decompression."
        return 0
    fi
    echo "[ledger] Decompressing ${gz} -> ${raw} ..."
    python3 -c '
import gzip, shutil
with gzip.open("artifacts/runs/cost_ledger.jsonl.gz", "rb") as src, open("artifacts/runs/cost_ledger.jsonl", "wb") as dst:
    shutil.copyfileobj(src, dst)
'
    echo "[ledger] Restored ${raw}"
}

if [[ "${PROFILE}" == "ledger" ]]; then
    restore_ledger
    exit 0
fi

case "${PROFILE}" in
    core)
        ASSETS=(
            "weights_01_m3_primary_std.zip"
            "weights_02_m3_aug_and_2k_part1.zip"
        )
        ;;
    m3)
        ASSETS=(
            "weights_01_m3_primary_std.zip"
            "weights_02_m3_aug_and_2k_part1.zip"
            "weights_03_m3_std_2k.zip"
        )
        ;;
    m0)
        ASSETS=(
            "weights_04_m0_flan_t5_base_part1.zip"
            "weights_05_m0_flan_t5_base_part2.zip"
            "weights_06_m0_bart_base.zip"
            "weights_07_m0_flan_t5_small.zip"
        )
        ;;
    all)
        ASSETS=(
            "weights_01_m3_primary_std.zip"
            "weights_02_m3_aug_and_2k_part1.zip"
            "weights_03_m3_std_2k.zip"
            "weights_04_m0_flan_t5_base_part1.zip"
            "weights_05_m0_flan_t5_base_part2.zip"
            "weights_06_m0_bart_base.zip"
            "weights_07_m0_flan_t5_small.zip"
        )
        ;;
    review)
        ASSETS=("NLP_Project6_Review_Bundle_v2.zip")
        ;;
    *)
        echo "Usage: bash scripts/download_weights.sh [core|m3|m0|all|review|ledger]" >&2
        exit 1
        ;;
esac

# Detect authentication mode (private repository)
AUTH_MODE=""
TOKEN="${GITHUB_TOKEN:-${GH_TOKEN:-}}"
if command -v gh >/dev/null 2>&1 && gh auth token >/dev/null 2>&1; then
    AUTH_MODE="gh"
elif [[ -n "${TOKEN}" ]]; then
    AUTH_MODE="token"
else
    echo "ERROR: Private repository authentication required." >&2
    echo "  Run 'gh auth login' (recommended), OR export GITHUB_TOKEN=ghp_... before running this script." >&2
    exit 1
fi

DL_DIR="$(mktemp -d "${TMPDIR:-/tmp}/p6_weights_XXXXXX")"
trap 'rm -rf "${DL_DIR}"' EXIT

download_asset() {
    local name="$1"
    local dest="${DL_DIR}/${name}"
    local attempt=1
    while [[ ${attempt} -le 3 ]]; do
        echo "[download] (${attempt}/3) ${name} from ${REPO}@${TAG} ..."
        if [[ "${AUTH_MODE}" == "gh" ]]; then
            if gh release download "${TAG}" --repo "${REPO}" --pattern "${name}" --dir "${DL_DIR}" --clobber; then
                return 0
            fi
        else
            if python3 - "${REPO}" "${TAG}" "${name}" "${dest}" "${TOKEN}" <<'PY'
import json, sys, urllib.request
repo, tag, asset_name, dest, token = sys.argv[1:6]
req = urllib.request.Request(
    f"https://api.github.com/repos/{repo}/releases/tags/{tag}",
    headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
)
with urllib.request.urlopen(req, timeout=60) as r:
    rel = json.load(r)
asset_url = next((a["url"] for a in rel.get("assets", []) if a["name"] == asset_name), None)
if not asset_url:
    raise SystemExit(f"Asset not found in release {tag}: {asset_name}")
req2 = urllib.request.Request(
    asset_url,
    headers={"Authorization": f"Bearer {token}", "Accept": "application/octet-stream"},
)
with urllib.request.urlopen(req2, timeout=600) as r, open(dest, "wb") as out:
    while True:
        chunk = r.read(1024 * 1024)
        if not chunk:
            break
        out.write(chunk)
PY
            then
                return 0
            fi
        fi
        attempt=$((attempt + 1))
        sleep 3
    done
    echo "ERROR: Failed to download ${name} after 3 attempts." >&2
    return 1
}

extract_zip() {
    local archive="$1"
    local target_dir="$2"
    if command -v unzip >/dev/null 2>&1; then
        unzip -o -q "${archive}" -d "${target_dir}"
    else
        python3 - "${archive}" "${target_dir}" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], "r") as zf:
    zf.extractall(sys.argv[2])
PY
    fi
}

download_asset "SHA256SUMS.txt"

for asset in "${ASSETS[@]}"; do
    download_asset "${asset}"
    expected="$(awk -v f="${asset}" '$2 == f {print $1}' "${DL_DIR}/SHA256SUMS.txt")"
    if [[ -n "${expected}" ]]; then
        actual="$(python3 -c 'import hashlib, sys; h=hashlib.sha256(); f=open(sys.argv[1],"rb"); [h.update(c) for c in iter(lambda: f.read(1<<20), b"")]; print(h.hexdigest())' "${DL_DIR}/${asset}")"
        if [[ "${actual}" != "${expected}" ]]; then
            echo "ERROR: SHA-256 mismatch for ${asset}: expected ${expected}, got ${actual}" >&2
            exit 1
        fi
        echo "[verify] SHA-256 OK: ${asset} (${actual:0:16}...)"
    fi
    if [[ "${PROFILE}" == "review" ]]; then
        mkdir -p "${ROOT_DIR}/review_bundle"
        extract_zip "${DL_DIR}/${asset}" "${ROOT_DIR}/review_bundle"
        echo "[extract] Extracted review bundle into ${ROOT_DIR}/review_bundle/"
    else
        extract_zip "${DL_DIR}/${asset}" "${ROOT_DIR}"
        echo "[extract] Restored ${asset} into ${ROOT_DIR}"
    fi
done

if [[ "${PROFILE}" != "review" ]]; then
    restore_ledger
fi

echo "[done] Profile '${PROFILE}' restored successfully."
