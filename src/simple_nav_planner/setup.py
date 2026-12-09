from catkin_pkg.python_setup import generate_distutils_setup
from setuptools import setup

package_name = "simple_nav_planner"

setup_args = generate_distutils_setup(
    packages=[package_name],
    package_dir={"": "."},
)
setup_args.update(
    version="1.0.0",
    maintainer="local",
    maintainer_email="local@example.com",
    description="Right-lane and Hybrid A* references with official RDA MPC/ADMM for ROS 1 Noetic",
    license="GPL-2.0-only",
    tests_require=["pytest"],
)

setup(**setup_args)
