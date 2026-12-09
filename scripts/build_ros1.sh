#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "${SCRIPT_DIR}/.." && pwd)"

RDA_READY=true
if [[ ! -f "${WORKSPACE}/third_party/rda_python/RDA_VERSION" || \
      ! -d "${WORKSPACE}/third_party/rda_python/RDA_planner" ]]; then
  RDA_READY=false
elif ! PYTHONPATH="${WORKSPACE}/third_party/rda_python:${PYTHONPATH:-}" python3 -c \
    "import cv2, cvxpy, ecos, numpy, pathos, scipy, sklearn, RDA_planner.mpc"; then
  RDA_READY=false
fi

if [[ "${RDA_READY}" != true ]]; then
  "${SCRIPT_DIR}/install_rda.sh"
fi

source /opt/ros/noetic/setup.bash
set -u
cd "${WORKSPACE}"

catkin_make

echo "Build complete. Run: source ${WORKSPACE}/devel/setup.bash"
