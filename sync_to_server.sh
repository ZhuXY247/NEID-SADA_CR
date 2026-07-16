#!/usr/bin/env bash
set -euo pipefail

# 默认将当前项目同步到远程服务器，并显式排除 .git 目录，
# 避免把 Git 对象传到服务器后带来删除确认和无意义占用。

REMOTE_HOST=${REMOTE_HOST:-jiacheng@221.236.21.26}
REMOTE_PORT=${REMOTE_PORT:-8737}
REMOTE_KEY=${REMOTE_KEY:-/Users/zxy/id_rsa_jiacheng.dat}
REMOTE_BASE_DIR=${REMOTE_BASE_DIR:-zxy}
REMOTE_PROJECT_DIR=${REMOTE_PROJECT_DIR:-}
PROJECT_NAME=${PROJECT_NAME:-NEID-SADA_CR-main}

LOCAL_ROOT=$(cd "$(dirname "$0")" && pwd)

if [[ -n "${REMOTE_PROJECT_DIR}" ]]; then
  REMOTE_PATH="${REMOTE_PROJECT_DIR%/}"
else
  case "${REMOTE_BASE_DIR}" in
    "~")
      REMOTE_PATH="${PROJECT_NAME}"
      ;;
    "~/"*)
      REMOTE_PATH="${REMOTE_BASE_DIR#~/}/${PROJECT_NAME}"
      ;;
    ".")
      REMOTE_PATH="${PROJECT_NAME}"
      ;;
    ./*)
      REMOTE_PATH="${REMOTE_BASE_DIR#./}/${PROJECT_NAME}"
      ;;
    *)
      REMOTE_PATH="${REMOTE_BASE_DIR%/}/${PROJECT_NAME}"
      ;;
  esac
fi

rsync -avz --delete \
  -e "ssh -p ${REMOTE_PORT} -i ${REMOTE_KEY}" \
  --exclude ".git/" \
  --exclude ".DS_Store" \
  --exclude "__pycache__/" \
  "${LOCAL_ROOT}/" \
  "${REMOTE_HOST}:${REMOTE_PATH}/"

echo "Synced ${LOCAL_ROOT} -> ${REMOTE_HOST}:${REMOTE_PATH} (excluded .git/)"
