# simple_nav_planner

ROS 1 Noetic 导航包：默认按行驶方向选择右半幅中心的全局参考线，Han Ruihua 官方
[`RDA-planner`](https://github.com/hanruihua/RDA-planner) 的 MPC 与 accelerated
ADMM 负责局部路径跟踪和 M10P 激光障碍避让。

`official_rda.py` 把上游 `rda_ros`(ROS 1 Noetic 包)的 DBSCAN 激光聚类、凸矩形
障碍和 MPC 输入输出流程接进本节点的 ROS 1 接口；实际优化直接调用工程
`third_party/rda_python/RDA_planner` 中固定版本的官方求解器，不保留旧的离散采样
"RDAController"。

- `mapping.launch`：Gazebo、M10P、gmapping SLAM 与 RViz，不启动导航；
- `navigation.launch`：加载 PGM/YAML 地图、amcl 定位并启动右侧车道规划和 RDA；
- `simple_nav.launch`：只启动规划器节点并注入工程内 RDA Python 环境。

输出包括 `/plan`、`/rda_ref_states`、`/rda_opt_path`、`/rda_obs_markers` 和
`/cmd_vel`。安装和完整运行说明见工程根目录 `README.md`。

默认 `roslaunch simple_nav_planner navigation.launch` 使用 `global_planner:=right_lane`。原控制流程可通过 `global_planner:=hybrid_astar` 选择。

`lane_reference.py` 用 SDF 路缘和有向车道图生成直线、相切圆弧及定向停车连接段。双向车道参考线在全路宽靠右四分之一处，东侧花坛两边各有两条同向车道，分别取各车道的中央。`/plan` 表示车心。送入 RDA 前转换为后轴位姿。907 按轮胎支点、底盘碰撞网格和实际路缘高度校核整段轨迹，保留 2 cm 垂向净空。车身外廓在沥青路面内时沿用路段速度，上限 5.0 m/s。预计外廓越过路面边界时，按 `curb_overlap_speed` 提前减速，默认上限 0.8 m/s。靠边停车目标按剩余路程提前制动，预留最后两个轴距完成低速入位。

`local_lane.py` 在官方 RDA 的状态和控制子问题上增加局部通过侧与终点约束。不同转向初值共用全局参考，执行前用非线性阿克曼模型校核预测。封路时保留目标与 `/plan`，继续用新扫描检查能否恢复通行。

- Hybrid A* 模式按后轴搜索前进行驶的直线和圆弧，最小半径取 3.4 m 与车辆转向极限对应半径的较大值。占据栅格按带余量的车身外廓检查，907 的路肩按底盘净空单独校核。
- 预瞄前方 8 m，按曲率和到弯道的距离逐步减速。3.4 m 半径的参考速度为 4.3 m/s，宽弯最高 5 m/s。
- Hybrid A* 模式对于直路参考线正中的临时障碍，在 18 m 雷达范围内比较左右两条绕行轨迹，检查路缘、已建图障碍和实时激光障碍与完整车身的间距，再交给 RDA 跟踪。
- 激光聚类只保留与道路相交的障碍，并在全局坐标中进行连续帧平滑；
- 控制循环以 20 Hz 运行，RDA 预测 12 步，每步 0.15 s。每次求解从当前后轴在参考路径上的投影开始采样。
- 与官方包装器一致，直接执行 RDA 第一控制量，不再增加会产生相位滞后的外部转向滤波；
- 转向变化由 MPC 内部的 0.5 rad/s 约束统一处理；
- RViz 的 **2D Nav Goal** 从终点沿期望车头方向拖出箭头。规划器搜索到指定位置和朝向，RDA 跟踪相同的车身航向。默认到达条件为车心距离不超过 0.30 m 且车头误差不超过 5°（`goal_yaw_tolerance` 使用弧度）。车头反向时可能需要绕行，无可行路径时停车并提示。
- 终点旁有固定障碍、必须转向进站时，控制器在末段按轴距限制速度，并提前预瞄即将到达的参考航向。
- Hybrid A* 模式保留连续三周期越界时停车重规划的流程。

相关参数位于 `config/simple_nav.yaml`，包括 `path_min_turn_radius`、
`corner_speed`、`control_rate`、`rda_sample_time` 等；roslaunch 通过
`<rosparam>` 把它们装入节点的私有命名空间。

单元测试：

```bash
cd src/simple_nav_planner
PYTHONPATH=../../third_party/rda_python:$PYTHONPATH python3 -m pytest test/
```
