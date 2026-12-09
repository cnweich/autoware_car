#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "${SCRIPT_DIR}/.." && pwd)"
MAP_NAME="${1:-m10p_map}"
MAP_DIR="${WORKSPACE}/src/simple_nav_planner/maps"
MAP_PREFIX="${MAP_DIR}/${MAP_NAME}"

source /opt/ros/noetic/setup.bash
source "${WORKSPACE}/devel/setup.bash"
set -u
mkdir -p "${MAP_DIR}"

# Save the current gmapping /map as PGM + YAML. gmapping keeps running
# afterwards, unlike the Cartographer finish_trajectory workflow.
rosrun map_server map_saver -f "${MAP_PREFIX}"

echo "Saved ${MAP_PREFIX}.pgm and ${MAP_PREFIX}.yaml"
