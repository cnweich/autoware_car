#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "${SCRIPT_DIR}/.." && pwd)"

# With no positional map, navigation.launch selects the packaged city map.
if [[ $# -gt 0 && "$1" != -* && "$1" != *:=* ]]; then
  if [[ ! -f "$1" ]]; then
    echo "Map file not found: $1" >&2
    exit 2
  fi
  map_file="$(realpath -- "$1")"
  shift
  set -- "map_file:=${map_file}" "$@"
fi

source /opt/ros/noetic/setup.bash
source "${WORKSPACE}/devel/setup.bash"
set -u

exec roslaunch simple_nav_planner navigation.launch "$@"
