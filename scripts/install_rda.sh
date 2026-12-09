#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET="${WORKSPACE}/third_party/rda_python"
RDA_COMMIT="07d5cf1cc20a010a21d977c9f8b6dc33fcf50eb8"
RDA_URL="https://github.com/hanruihua/RDA-planner.git"

mkdir -p "${TARGET}" "${TARGET}/licenses"

python3 -m pip install \
  --target "${TARGET}" \
  --upgrade \
  --no-cache-dir \
  numpy==1.24.4 \
  scipy==1.10.1 \
  cvxpy==1.5.2 \
  osqp==0.6.7.post3 \
  qdldl==0.1.7.post5 \
  ecos==2.0.14 \
  pathos==0.3.2 \
  scikit-learn==1.3.2

TEMP_DIR="$(mktemp -d /tmp/autoware-car-rda.XXXXXX)"
cleanup() {
  case "${TEMP_DIR}" in
    /tmp/autoware-car-rda.*) rm -rf -- "${TEMP_DIR}" ;;
  esac
}
trap cleanup EXIT

git clone --quiet "${RDA_URL}" "${TEMP_DIR}/RDA-planner"
git -C "${TEMP_DIR}/RDA-planner" checkout --quiet "${RDA_COMMIT}"
cp -R "${TEMP_DIR}/RDA-planner/RDA_planner" "${TARGET}/"
cp "${TEMP_DIR}/RDA-planner/LICENSE" "${TARGET}/licenses/RDA-planner-MIT.txt"

printf '%s\n' \
  "repository=${RDA_URL}" \
  "commit=${RDA_COMMIT}" \
  "wrapper_reference=https://github.com/hanruihua/rda_ros" \
  "wrapper_commit=07dadf54a5ea6da9b141108642653338eb0fa6ef" \
  > "${TARGET}/RDA_VERSION"

echo "Official RDA installed in ${TARGET} at ${RDA_COMMIT}"
