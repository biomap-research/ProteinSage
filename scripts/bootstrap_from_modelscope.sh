#!/usr/bin/env bash
set -euo pipefail

# Download ProteinSage from ModelScope with MODELSCOPE_API_TOKEN, create/update
# the Conda environment, and run the repository smoke test in one command.

REPO_ID="${REPO_ID:-proteinsage/proteinsage}"
ARCHIVE_NAME="${ARCHIVE_NAME:-ProteinSage.tar.gz}"
REVISION="${REVISION:-master}"

INSTALL_PARENT="${INSTALL_PARENT:-${PWD}}"
PROJECT_DIR="${PROJECT_DIR:-${INSTALL_PARENT}/ProteinSage}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-${INSTALL_PARENT}/.modelscope_downloads}"
ARCHIVE_PATH="${ARCHIVE_PATH:-${DOWNLOAD_DIR}/${ARCHIVE_NAME}}"

ENV_NAME="${ENV_NAME:-proteinsage}"
FORCE_DOWNLOAD="${FORCE_DOWNLOAD:-0}"
FORCE_EXTRACT="${FORCE_EXTRACT:-0}"
REUSE_PROJECT="${REUSE_PROJECT:-0}"
REUSE_ENV="${REUSE_ENV:-0}"
RECREATE_ENV="${RECREATE_ENV:-0}"
UPDATE_ENV="${UPDATE_ENV:-0}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"

usage() {
  cat <<'EOF'
Usage:
  bash bootstrap_from_modelscope.sh

Common overrides:
  MODELSCOPE_API_TOKEN=ms-...   Required ModelScope access token
  INSTALL_PARENT=/path/to/work  Where ProteinSage/ will be extracted
  ENV_NAME=proteinsage          Conda environment name
  FORCE_DOWNLOAD=1              Re-download ProteinSage.tar.gz
  REUSE_PROJECT=1               Use an existing PROJECT_DIR instead of extracting
  FORCE_EXTRACT=1               Replace an existing PROJECT_DIR and re-extract
  REUSE_ENV=1                   Use an existing Conda environment unchanged
  RECREATE_ENV=1                Remove and recreate the Conda environment
  UPDATE_ENV=1                  Update an existing environment from environment.yml
  SKIP_SMOKE=1                  Stop after environment setup

Defaults:
  REPO_ID=proteinsage/proteinsage
  ARCHIVE_NAME=ProteinSage.tar.gz
  INSTALL_PARENT=$PWD

Before running, set your ModelScope token:
  export MODELSCOPE_API_TOKEN=ms-...
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

log() {
  printf '[ProteinSage bootstrap] %s\n' "$*"
}

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    log "Missing required command: $1"
    exit 1
  fi
}

require_modelscope_token() {
  if [[ -z "${MODELSCOPE_API_TOKEN:-}" ]]; then
    log "MODELSCOPE_API_TOKEN is required."
    log "Run: export MODELSCOPE_API_TOKEN=ms-..."
    exit 1
  fi
}

safe_rm_project_dir() {
  if [[ -z "${PROJECT_DIR}" || "${PROJECT_DIR}" == "/" ]]; then
    log "Refusing to remove unsafe PROJECT_DIR=${PROJECT_DIR}"
    exit 1
  fi
  rm -rf "${PROJECT_DIR}"
}

prepare_downloader_python() {
  require_cmd python3
  mkdir -p "${DOWNLOAD_DIR}"

  if python3 - <<'PY' >/dev/null 2>&1
import modelscope  # noqa: F401
import requests  # noqa: F401
PY
  then
    DOWNLOADER_PYTHON="python3"
    return
  fi

  DOWNLOADER_VENV="${DOWNLOAD_DIR}/.venv"
  if [[ ! -x "${DOWNLOADER_VENV}/bin/python" ]]; then
    log "Creating temporary downloader venv: ${DOWNLOADER_VENV}"
    python3 -m venv "${DOWNLOADER_VENV}"
  fi

  log "Installing downloader dependencies: modelscope requests"
  "${DOWNLOADER_VENV}/bin/python" -m pip install -U pip >/dev/null
  "${DOWNLOADER_VENV}/bin/python" -m pip install -U modelscope requests
  DOWNLOADER_PYTHON="${DOWNLOADER_VENV}/bin/python"
}

download_archive() {
  if [[ -f "${ARCHIVE_PATH}" && "${FORCE_DOWNLOAD}" != "1" ]]; then
    log "Archive already exists, reusing: ${ARCHIVE_PATH}"
    return
  fi

  if [[ "${FORCE_DOWNLOAD}" == "1" ]]; then
    rm -f "${ARCHIVE_PATH}" "${ARCHIVE_PATH}.part"
  fi

  prepare_downloader_python

  log "Downloading ${REPO_ID}/${ARCHIVE_NAME} to ${ARCHIVE_PATH}"
  log "Using ModelScope token from MODELSCOPE_API_TOKEN"
  "${DOWNLOADER_PYTHON}" - <<'PY'
import os
import shutil
import time

import requests
from modelscope.hub.api import HubApi

repo_id = os.environ["REPO_ID"]
archive_name = os.environ["ARCHIVE_NAME"]
revision = os.environ["REVISION"]
archive_path = os.environ["ARCHIVE_PATH"]
token = os.environ.get("MODELSCOPE_API_TOKEN", "")

if "/" not in repo_id:
    raise SystemExit(f"REPO_ID must be namespace/name, got: {repo_id}")

namespace, dataset_name = repo_id.split("/", 1)
os.makedirs(os.path.dirname(archive_path), exist_ok=True)

api = HubApi()
if token:
    api.login(token)

url = api.get_dataset_file_url(
    file_name=archive_name,
    dataset_name=dataset_name,
    namespace=namespace,
    revision=revision,
)

part_path = archive_path + ".part"
downloaded = os.path.getsize(part_path) if os.path.exists(part_path) else 0
headers = {}
if downloaded:
    headers["Range"] = f"bytes={downloaded}-"
if token:
    headers["Authorization"] = f"Bearer {token}"
    headers["X-ModelScope-Token"] = token

with requests.get(url, headers=headers, stream=True, timeout=(10, 120), allow_redirects=True) as response:
    if response.status_code == 416 and downloaded:
        shutil.move(part_path, archive_path)
        print(f"Already downloaded: {archive_path}")
        raise SystemExit(0)

    response.raise_for_status()
    append = downloaded and response.status_code == 206
    mode = "ab" if append else "wb"
    if not append:
        downloaded = 0

    total_header = response.headers.get("content-length")
    total = downloaded + int(total_header) if total_header else None
    seen = downloaded
    last_report = 0.0

    with open(part_path, mode) as handle:
        for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
            if not chunk:
                continue
            handle.write(chunk)
            seen += len(chunk)
            now = time.time()
            if now - last_report >= 5:
                if total:
                    pct = seen * 100 / total
                    print(f"Downloaded {seen / 1024**3:.2f} / {total / 1024**3:.2f} GiB ({pct:.1f}%)", flush=True)
                else:
                    print(f"Downloaded {seen / 1024**3:.2f} GiB", flush=True)
                last_report = now

shutil.move(part_path, archive_path)
print(f"Download complete: {archive_path}")
PY
}

extract_archive() {
  require_cmd tar

  if [[ -d "${PROJECT_DIR}" && "${REUSE_PROJECT}" == "1" ]]; then
    log "Using existing project directory because REUSE_PROJECT=1: ${PROJECT_DIR}"
    if [[ ! -f "${PROJECT_DIR}/environment.yml" ]]; then
      log "Existing PROJECT_DIR does not look like ProteinSage: ${PROJECT_DIR}"
      exit 1
    fi
    return
  fi

  if [[ "${FORCE_EXTRACT}" == "1" && -d "${PROJECT_DIR}" ]]; then
    log "Removing existing project directory: ${PROJECT_DIR}"
    safe_rm_project_dir
  elif [[ -e "${PROJECT_DIR}" ]]; then
    log "Project path already exists: ${PROJECT_DIR}"
    log "Set REUSE_PROJECT=1 to use it, or FORCE_EXTRACT=1 to replace it."
    exit 1
  fi

  mkdir -p "${INSTALL_PARENT}"
  log "Extracting ${ARCHIVE_PATH} into ${INSTALL_PARENT}"
  tar -xzf "${ARCHIVE_PATH}" -C "${INSTALL_PARENT}"

  if [[ ! -f "${PROJECT_DIR}/environment.yml" ]]; then
    log "Expected environment.yml not found under ${PROJECT_DIR}"
    exit 1
  fi
}

setup_conda_env() {
  require_cmd conda

  if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    if [[ "${RECREATE_ENV}" == "1" ]]; then
      log "Removing existing Conda env: ${ENV_NAME}"
      conda env remove -n "${ENV_NAME}" -y
    elif [[ "${UPDATE_ENV}" == "1" ]]; then
      log "Updating existing Conda env: ${ENV_NAME}"
      conda env update -n "${ENV_NAME}" -f "${PROJECT_DIR}/environment.yml" --prune
      return
    elif [[ "${REUSE_ENV}" == "1" ]]; then
      log "Using existing Conda env because REUSE_ENV=1: ${ENV_NAME}"
      return
    else
      log "Conda env already exists: ${ENV_NAME}"
      log "Set REUSE_ENV=1 to use it, UPDATE_ENV=1 to update it, or RECREATE_ENV=1 to recreate it."
      exit 1
    fi
  fi

  log "Creating Conda env ${ENV_NAME} from ${PROJECT_DIR}/environment.yml"
  conda env create -n "${ENV_NAME}" -f "${PROJECT_DIR}/environment.yml"
}

run_smoke_test() {
  if [[ "${SKIP_SMOKE}" == "1" ]]; then
    log "Skipping smoke test because SKIP_SMOKE=1"
    return
  fi

  log "Running smoke test in Conda env: ${ENV_NAME}"
  (
    cd "${PROJECT_DIR}"
    conda run -n "${ENV_NAME}" bash scripts/smoke_test.sh
  )
}

main() {
  log "Repository: ${REPO_ID}"
  log "Install parent: ${INSTALL_PARENT}"
  log "Project directory: ${PROJECT_DIR}"
  log "Conda env: ${ENV_NAME}"

  export REPO_ID ARCHIVE_NAME REVISION ARCHIVE_PATH

  require_modelscope_token
  download_archive
  extract_archive
  setup_conda_env
  run_smoke_test

  log "Done."
  log "Project: ${PROJECT_DIR}"
  log "Archive: ${ARCHIVE_PATH}"
  log "Smoke log: ${PROJECT_DIR}/logs/smoke_test.log"
}

main "$@"
