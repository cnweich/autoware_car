#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "${SCRIPT_DIR}/.." && pwd)"

source /opt/ros/noetic/setup.bash
source "${WORKSPACE}/devel/setup.bash"

exec rosrun teleop_twist_keyboard teleop_twist_keyboard.py \
  _speed:=1.0 _turn:=0.35 \
  _repeat_rate:=10.0 _key_timeout:=0.6
