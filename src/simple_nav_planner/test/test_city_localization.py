"""Check the resolved Noetic parameters against the world used by navigation.launch."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import roslaunch


PACKAGE = Path(__file__).resolve().parents[1]


def amcl_parameters(*arguments):
    launch = PACKAGE / "launch" / "navigation.launch"
    config = roslaunch.config.load_config_default([(str(launch), list(arguments))], None)
    return {name.rsplit("/", 1)[-1]: item.value for name, item in config.params.items()
            if name.startswith("/amcl/")}


def test_city_starts_at_the_sdf_pose_with_subcell_uncertainty():
    world = PACKAGE.parent / "m10p_gazebo_sim" / "worlds" / "m10p_nav_city.world"
    model = ET.parse(world).find("world/include[uri='model://m10p_porsche_907_lh']")
    x, y, _, _, _, yaw = map(float, model.findtext("pose").split())
    p = amcl_parameters()
    assert [p["initial_pose_x"], p["initial_pose_y"], p["initial_pose_a"]] == [x, y, yaw]
    assert p["odom_model_type"] == "diff-corrected"
    assert all(0 < p["odom_alpha" + str(i)] < 1.e-4 for i in range(1, 5))
    assert 0 < math.sqrt(max(p["initial_cov_xx"], p["initial_cov_yy"])) < 0.05
    assert 0 < p["laser_max_range"] * math.sqrt(p["initial_cov_aa"]) < 0.10


def test_slam_map_or_unknown_spawn_uses_broader_position_prior():
    for args in (["map_file:=/tmp/other_city.yaml"], ["known_spawn:=false"]):
        p = amcl_parameters(*args)
        assert math.sqrt(min(p["initial_cov_xx"], p["initial_cov_yy"])) >= 0.5
        assert math.sqrt(p["initial_cov_aa"]) >= math.radians(14)
