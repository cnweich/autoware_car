# 城区车辆仿真、激光建图与自主导航

本项目在 Gazebo Classic 中模拟阿克曼转向车辆在城区道路上行驶。M10P 二维激光雷达用于 gmapping 建图、AMCL 定位和 RDA 局部避障。工程附带可直接导航的城区占据地图，前挡风玻璃摄像头可在运行时开关。

![Gazebo 城区仿真全图俯视图](./third_party/figures/1.png)

![RVIZ](./third_party/figures/2.png)

## 快速开始

在 Ubuntu 20.04 的 Bash 中加载 ROS 1 Noetic 和工作空间。首次部署请先完成[首次构建](#首次构建)。

```bash
cd ~/sim/autoware_car
source /opt/ros/noetic/setup.bash
source devel/setup.bash
roslaunch simple_nav_planner navigation.launch
```

| 任务 | 在已加载工作空间的终端执行 |
| --- | --- |
| 使用城区全图导航 | `roslaunch simple_nav_planner navigation.launch` |
| 使用 Hybrid A* 全局规划 | `roslaunch simple_nav_planner navigation.launch global_planner:=hybrid_astar` |
| 激光建图 | `roslaunch simple_nav_planner mapping.launch` |
| 只运行车辆与场景 | `roslaunch m10p_gazebo_sim simulation.launch` |

各入口会启动自己的 Gazebo 实例。切换前在原启动终端按 `Ctrl+C`。

## 车辆建模

车辆采用前轮阿克曼转向、后轮差速驱动。`base_link` 的原点在前后轴中点的地面投影，`+X` 向前、`+Y` 向左、`+Z` 向上。下表中的车心指这个参考点。

### 车身尺寸

| 参数 | 模型值 | 测量基准 |
| --- | --- | --- |
| 长 × 宽 × 高 | **4.737 × 1.824 × 1.020 m** | 长、宽取导航占地外廓，高为平地至车身可视网格最高点。 |
| 含车顶雷达的总高 | **1.061 m** | 雷达中心高 1.041 m，外壳高 0.040 m。 |
| 轴距 | 2.300 m | 前、后轴中点到车心各 1.150 m。 |
| 前轮距 / 后轮距 | 1.465 / 1.356 m | 同轴左右车轮中心之间的距离。 |
| 前悬 / 后悬 | 1.011 / 1.427 m | 分别从前、后轴量至对应车身端点。 |
| 前轮半径 / 后轮半径 | 0.311 / 0.336 m | Gazebo 轮胎碰撞圆柱的半径。 |
| 底盘最小离地间隙 | 约 0.051 m | 平地静态姿态下，底盘碰撞网格最低点到地面的距离。 |

### 速度、转角与转弯半径

| 参数 | 数值 | 适用条件 |
| --- | --- | --- |
| 最大行驶速度 | **5.0 m/s（18 km/h）** | Gazebo 驱动和导航控制器的速度上限。 |
| 最大等效前轮转角 | **±0.79 rad（±45.26°）** | 默认 `right_lane` 和 Gazebo 驱动接受的转向指令。 |
| 满舵时的前轮目标转角 | 内轮约 56.09°，外轮约 37.37° | 阿克曼转向根据前轮距为左右轮分别计算。每个前轮转向关节的机械限位为 ±1.01 rad（±57.87°）。 |
| 理论最小转弯半径 | **后轴中点 2.28 m，车心 2.55 m** | 平面无侧滑模型，轴距 2.300 m，等效转角取满舵。 |
| Gazebo 满舵稳态转弯半径 | **后轴中点 2.41 m，车心 2.67 m** | 已记录的定圆试验，车速 1.25 m/s，等效转角 −0.79 rad，由运动轨迹拟合。 |
| Hybrid A* 最小规划半径 | **后轴中点 3.40 m** | `path_min_turn_radius` 的默认值。该模式的等效转角上限为 ±0.6458 rad（±37.00°）。 |
| RDA 加速度 / 转角变化率上限 | 1.0 m/s² / 0.50 rad/s | 分别约束纵向速度和等效前轮转角的变化。 |
| 弯道参考速度 | 4.3 m/s | 实际速度随曲率、可用空间和停车距离调整。 |
| 沿路缘正常行驶 | 最高 5.0 m/s（`max_speed`） | 车身投影完全位于沥青路面时，沿用所在路段的普通速度规划。 |
| 压边速度上限 | 0.8 m/s（`curb_overlap_speed`） | 预计车身外廓扫过路缘时提前减速，并校核底盘净空。 |
| 靠边停车 | 终点车身距路缘 0.25 m 以内 | 按剩余路程提前制动，最后两个轴距用于低速对齐停车。 |

设轴距为 `L`、等效前轮转角为 `δ`，则后轴中点的理论半径为 `R = L / tan(abs(δ))`，车心半径为 `sqrt(R² + (L/2)²)`。默认城区两个中央十字路口的右转参考弧采用 **3.25 m 车心半径**。检查路缘和障碍净空时，规划器还会计算整车外廓沿弯道扫过的区域。

### 传感器安装

| 传感器 | 相对 `base_link` 的位置 (x, y, z) | 输出 |
| --- | --- | --- |
| M10P 二维激光雷达 | (−0.200, 0, 1.041) m | 水平 360°，每圈 1637 点，12 Hz，量程 0.05–30 m。原始扫描话题为 `/sensing/lidar/front/scan`。 |
| 前挡风玻璃摄像头 | (0.205, 0, 0.860) m，光轴上仰 1.8° | 水平视场 52°，640 × 360，目标帧率 15 Hz。图像话题为 `/sensing/camera/front/image_raw`。 |

## 设置导航目标

默认使用右侧车道规划器 `right_lane`。`map_server` 发布 `/map`，AMCL 用激光与里程计估计车辆在地图上的位姿。

1. 等待 Gazebo、RViz 和城区地图加载。默认车辆出生在 `map` 坐标 `(-45.2, 0.3) m`，车头朝 `+X`。默认地图的 AMCL 初始位姿已经与出生点对齐。
2. 在 RViz 选择 **2D Nav Goal**。在期望的停车位置按下鼠标，**沿停车时车头应指向的方向拖动箭头**，然后松开。若使用自建地图或手动移动过车辆，先用 **2D Pose Estimate** 标出车辆当前的位置和朝向。
3. 在 RViz 查看 `Global Reference Path` 全局路径和 `Official RDA Optimized Path` 局部预测轨迹。收到 `goal reached` 表示 AMCL 定位的车心距目标不超过 **0.30 m**，车头与箭头的夹角不超过 **5°**。这两个阈值作用于定位位姿，Gazebo 中测得的真值可能略有差异。

从默认出生点出发，可以用下面两个目标分别检查十字路口左转和右转。坐标单位为米，航向从地图 `+X` 轴逆时针计算。

| 从出生点测试 | 目标 `(x, y)` | 停车时车头朝向 |
| --- | --- | --- |
| 左转 | `(-15, 38)` | `+Y`，航向 `+90°` |
| 右转 | `(-15, -38)` | `−Y`，航向 `−90°` |

也可以在另一个已加载工作空间的终端发送左转目标。此命令与 RViz 使用同一话题。

```bash
rostopic pub -1 /goal_pose geometry_msgs/PoseStamped \
  '{header: {frame_id: map}, pose: {position: {x: -15.0, y: 38.0}, orientation: {z: 0.70710678, w: 0.70710678}}}'
```

## 激光建图、保存与复用

**终端一 · 启动建图**

```bash
cd ~/sim/autoware_car
source devel/setup.bash
roslaunch simple_nav_planner mapping.launch
```

**终端二 · 驾驶车辆采集扫描**

```bash
cd ~/sim/autoware_car
./scripts/run_teleop.sh
```

在键盘控制终端按 `i` 前进、`u` 前进左转、`o` 前进右转、`,` 倒车、`k` 停车。沿需要建图的道路行驶，并在 RViz 观察地图覆盖范围。gmapping 使用 `/sensing/lidar/front/scan_filtered`，过滤节点将无回波的正无穷替换为 29.99 m，使 gmapping 能将射线经过的区域更新为空闲。

**保存地图**

收到有效地图后，建图节点默认每 **15 秒仿真时间**刷新 `src/simple_nav_planner/maps/m10p_city.pgm` 和 `m10p_city.yaml`，正常退出时再保存最后一帧。要在某个时刻留一份独立地图，可在建图仍运行时另开终端运行保存脚本。

```bash
cd ~/sim/autoware_car
./scripts/save_map.sh my_city
```

这会生成 `src/simple_nav_planner/maps/my_city.pgm` 和 `my_city.yaml`。如果希望整次建图都按新名称自动保存，在启动 `mapping.launch` 时追加 `map_save_path:="$PWD/src/simple_nav_planner/maps/my_city"`。该参数接收不带扩展名的路径前缀。

**使用刚保存的地图导航**

先结束键盘控制和建图进程，再启动导航。

```bash
cd ~/sim/autoware_car
source devel/setup.bash
roslaunch simple_nav_planner navigation.launch \
  map_file:="$PWD/src/simple_nav_planner/maps/my_city.yaml"
```

`map_file` 接收 YAML，地图图像由 YAML 中的 `image` 字段指定。复制地图到另一台机器时，一起复制 PGM，并核对 `image` 路径。

| 地图 | 分辨率 | 用途 |
| --- | --- | --- |
| `m10p_city_full.yaml` | 0.10 m/格 | 导航默认加载的静态全图，覆盖 8 条道路。栅格原点为 `(-55, -55) m`，道路与 Gazebo 世界坐标对齐。 |
| `m10p_city.yaml` | 0.05 m/格 | gmapping 默认输出，内容随本次行驶与扫描更新。同名文件会被刷新。 |

修改 Gazebo 中的建筑或固定障碍物后，导航使用的静态占据图也需要同步更新。默认全图通过 `road_reference_frame: map` 注册道路。自建地图省略该字段时，项目通过 `odom` 和 TF 将道路变换到地图坐标系。

## 前摄与仿真窗口

前摄默认关闭。建图和导航都接受 `camera:=true`。下面的命令会在导航启动时打开前摄。

```bash
roslaunch simple_nav_planner navigation.launch camera:=true
```

运行中可随时在 RViz 的 **Front Camera → Enable camera** 切换。取消勾选会停用 Gazebo 的前挡风玻璃摄像头、停止发布图像和标定消息，并清空面板。M10P 雷达独立运行。命令行也能切换前摄。

```bash
# 开启
rosservice call /sensing/camera/front/set_enabled "data: true"
# 关闭
rosservice call /sensing/camera/front/set_enabled "data: false"
```

`gui` 控制 Gazebo 查看器，`rviz` 控制 RViz 窗口，二者默认开启。以下两种组合都保留仿真服务端。

| 需要的界面 | 启动命令 |
| --- | --- |
| 只用 RViz 设目标 | `roslaunch simple_nav_planner navigation.launch gui:=false` |
| 无界面运行，通过 ROS 话题控制 | `roslaunch simple_nav_planner navigation.launch gui:=false rviz:=false` |

WSL 下 `gzclient` 默认使用软件渲染，启动参数为 `libgl_always_software:=1`。

## 路径规划与 RViz 显示

**全局参考线。** `/plan` 描述车心路径。规划器与 RViz 共用 Gazebo 中扣除人行道和隔离岛后的路面几何。双向道路的直线参考线从路面中线向行驶方向右侧偏移净宽的四分之一。中央横路东行为 `y = −1.85 m`，西行为 `y = +1.85 m`。东侧花坛将道路分为两幅，每幅两条 3.7 m 宽的同向车道，花坛东侧北行、西侧南行。直路之间用相切圆弧连接，按可行路线的直线与圆弧总长选路。

**进道与停车。** 出生点或终点偏离车道中心时，规划器根据位置、车头方向、转向限位和车身净空生成连接段。在同一路段近距离更换目标时，若普通进道与停车段接不上，规划器会检查一段沿同向车道前进的直接连接。

**局部避障。** RDA 根据实时激光和车辆模型选择通过侧，检查可见空间、碰撞和路缘，再将当前控制量发到 `/cmd_vel`。临时障碍出现时，全局参考线保持稳定，车辆可绕障后回归。全幅封堵时车辆停车并保留目标，障碍移除后续行。等待期间可在 RViz 更换终点。`geometry_msgs/Twist.linear.x` 表示纵向速度（m/s），`angular.z` 在本项目中表示等效前轮转角（rad）。

**路肩净空。** 场景路缘高 0.15 m。规划器按轮胎支点、底盘碰撞网格和车身扫掠计算净空，并预留 0.02 m 垂向余量。车辆沿路缘在沥青路面上行驶时可正常加速。当预计车身外廓越过路面边界时，提前减至压边速度，底盘净空通过检查后才允许通行。局部预测同时核对地图定位和 Gazebo 世界坐标中的实际车姿。`road_edge_margin` 默认为 0.30 m，用于 Hybrid A* 的障碍间距计算以及无路肩模型时的道路边界检查。

**控制周期。** 默认以 20 Hz 执行控制。RDA 每次向前预测 12 步，每步 0.15 s，总预测时域为 1.8 s。

### RViz 图层

| 图层或话题 | 地图上的含义 |
| --- | --- |
| `Global Reference Path`（`/plan`）、`Official RDA Reference States`（`/rda_ref_states`） | 宝蓝色全局与局部参考线。 |
| `Official RDA Optimized Path`（`/rda_opt_path`） | 红色局部预测轨迹，重合时显示在参考线上方。 |
| `Vehicle Footprint`、`M10P LaserScan` | 亮青色实心矩形表示车身实际占地，红点表示激光回波。矩形尺寸取自车辆几何配置。 |
| `Road Surface and Curbs`、`Zebra Crossings` | 显示路面、路缘与斑马线。 |
| `Lane Dividers`、`Same-direction Lane Dividers` | 对向车道用黄色虚线，线长 4 m、间隔 6 m。同向车道用白色虚线，线长 2 m、间隔 4 m。两者线宽均为 0.15 m，并在路口和斑马线处留空。 |

## 首次构建

工程使用 Ubuntu 20.04、ROS 1 Noetic Desktop Full、Gazebo Classic 11 和 Python 3.8。以下步骤适用于已安装 Noetic 并配置其软件源的环境。

```bash
sudo apt install build-essential git python3-pip python3-opencv python3-shapely \
  qtbase5-dev libgazebo11-dev libogre-1.9-dev \
  ros-noetic-slam-gmapping ros-noetic-amcl ros-noetic-map-server \
  ros-noetic-teleop-twist-keyboard
cd ~/sim/autoware_car
./scripts/build_ros1.sh
source devel/setup.bash
```

构建脚本先检查 `third_party/rda_python`。依赖缺失时，它会联网下载固定版本的 RDA 求解器及 Python 依赖，然后运行 `catkin_make`。以后新开终端，在工作空间根目录运行 `source devel/setup.bash` 即可使用项目的 ROS 命令。

## 回归测试与仿真记录

在装有 `python3-pytest` 的环境中，从工作空间根目录运行仿真和导航回归测试。

```bash
source devel/setup.bash
PYTHONPATH="$PWD/third_party/rda_python:$PWD/src/simple_nav_planner:$PYTHONPATH" \
  /usr/bin/python3 -m pytest -q src/m10p_gazebo_sim/test src/simple_nav_planner/test
```

以下为项目已有的无界面试跑记录，使用 `navigation.launch`。控制器以 AMCL 的车心位置和车头方向判定到达。Gazebo 真值单独从车辆模型读取。重规划次数从每次目标发布后的规划日志统计，更换目标触发的首次规划单独计数。

<details>
<summary>展开各场景的停车误差和重规划次数</summary>

| 场景 | AMCL 停车误差（位置 / 朝向） | Gazebo 真值误差（位置 / 朝向） | 重规划 |
| --- | --- | --- | --- |
| 中央路口左转 | 0.264 m / 0.27° | 0.227 m / 0.24° | 0 |
| 中央路口右转 | 0.267 m / 0.26° | 0.305 m / 0.31° | 0 |
| 西北角紧右转 | 0.294 m / 1.63° | 0.320 m / 1.54° | 0 |
| 花坛东幅北行，从外车道换到内车道 | 0.287 m / 4.65° | 0.316 m / 4.68° | 0 |
| 同一北行路线复跑 | 0.291 m / 0.30° | 0.258 m / 0.33° | 0 |
| 花坛西幅南行，从内车道换到外车道 | 0.293 m / 2.79° | 0.298 m / 2.84° | 0 |
| 东幅北行，绕花坛北端进入西幅南行 | 0.231 m / 4.64° | 0.287 m / 4.61° | 0 |
| 参考线正中放置障碍，第一次启动 | 0.288 m / 1.13° | 0.264 m / 1.11° | 0 |
| 同一障碍复跑 | 0.293 m / 0.31° | 0.280 m / 0.31° | 0 |
| 全幅封堵超过 15 秒后移除 | 0.288 m / 0.16° | 0.284 m / 0.18° | 0 |
| 车辆行驶时更换目标 | 0.295 m / 0.10° | 0.288 m / 0.12° | 0 |
| 全幅封堵期间更换至路障前的目标 | 0.293 m / 0.05° | 0.284 m / 0.03° | 0 |
| 历史定向目标 `(45.714, 20.355, 1.547 rad)` | 0.276 m / 2.53° | 0.239 m / 2.56° | 0 |
| Hybrid A* 右转回归 | 0.286 m / 0.05° | 0.331 m / 0.14° | 0 |

</details>

- 两个中央十字路口的八个右转方向均通过 3.25 m 车心半径的相切与整车扫掠检查。东北路口进入北侧西行车道时按底盘净空选择转弯连接。有向路网按所选车道中心间距计算岛端半圆，并校核最小半径和整车净空。
- 直路试验在 `(16, -46.85) m` 放置 1.2 × 1.4 m 的障碍物。两次均完成借道、回归和停车，按仿真里程计与 CAD 矩形求得的最近障碍间距分别为 0.43 m 和 0.46 m。每次试跑的目标只产生一条非空 `/plan`。
- 增加一辆以 1.65 m/s 对向行驶的障碍车后，车辆会车时仍在右半幅，会车后绕过前方障碍并到达终点。两车矩形最近间距为 1.75 m，全局重规划 0 次。
- 固定起点 `(-35, -1.85, 0)` 和终点 `(20, -1.85, 0)`，在占据图中增减一块停放车辆大小的占据区。两次从 ROS 话题收到的 551 个位置和朝向逐字节相同。
- 路肩回归中，北缘两个定向目标、中央道路目标和行驶中更换的两个目标均到达，每个目标各发布一次全局路径。北缘两个目标的 AMCL 停车误差分别为 0.293 m、0.278 m，Gazebo 真值误差为 0.382 m、0.351 m。复跑首个目标时，AMCL 位置误差为 0.295 m，Gazebo 真值误差为 0.390 m。单独低速压边时，Gazebo 接触记录显示右前轮接触路缘，底盘无接触。
- 北侧沿路缘测试从 `(101.0, 46.70)` 向西驶至 `(84.0, 46.70)`。按 Gazebo 里程计统计，车身仍在沥青路面内、距路缘不超过 0.25 m 时的峰值速度从 0.91 m/s 提高到 3.70 m/s。本次试跑全局规划一次，车辆到达终点，接触记录仅有轮胎与地面。
- 完整 Python 回归通过 105 项，覆盖车道方向、换道、标线、定向停车、同路段短途连接、轮胎压边、底盘与隔离岛扫掠及 RViz 图层。
- 另用 `mapping.launch` 实测 1637 束扫描、0.05 m 栅格和 PGM/YAML 保存，再用 `navigation.launch` 加载该自建地图，确认 640 × 360 前摄开启、关闭后雷达继续发布。

## 常见问题

**Gazebo 窗口没有出现。** 在另一个已加载工作空间的终端运行 `rosnode list`，查看 `/gzserver` 和 `/gzclient`。`rostopic echo -n 1 /clock` 可确认仿真时钟是否在发布。需要窗口时以 `gui:=true` 启动，并在 WSL 中确认 WSLg 图形会话可用。

**RViz 与 Gazebo 的车身或扫描位置对不上。** 导航时 RViz 的 Fixed Frame 应为 `map`。用 `rosrun tf tf_echo map base_link` 核对定位车姿，或用 `rosrun tf tf_echo odom base_link` 查看仿真里程计。完整变换链为 `map → odom → base_link → laser_link`。使用自建地图时，检查初始位姿及道路参考系。

**车辆在路口停住。** `RDA waiting for a clear passage` 表示本周期没有通过检查的局部控制。查看 `/rda_obs_markers` 与 `/rda_opt_path` 可区分障碍和局部预测。`Right-lane found no path` 表示有向车道网和车身净空无法连接所请求的起终位姿，可核对停车箭头和路缘。使用 Hybrid A* 模式时，`RDA road prediction blocked` 会触发原有的停车重规划流程。

**检查传感器。** `rostopic hz /sensing/lidar/front/scan` 可查看 AMCL 与 RDA 使用的原始扫描。`rostopic echo -n 1 /sensing/camera/front/enabled` 可查看前摄开关状态。启用后可用 `rostopic hz /sensing/camera/front/image_raw` 查看图像频率，标定话题为 `/sensing/camera/front/camera_info`。

## 配置文件索引

| 要查看或修改的内容 | 文件 |
| --- | --- |
| 城区场景、道路、固定模型与出生位置 | [Gazebo 世界文件](src/m10p_gazebo_sim/worlds/m10p_nav_city.world) |
| 默认导航地图、地图原点与道路参考系 | [完整城区地图 YAML](src/simple_nav_planner/maps/m10p_city_full.yaml) |
| 车辆几何、SDF 和坐标变换 | 启动文件指定当前生效的 `navigation_geometry.yaml`、`model.sdf` 和 URDF。[规划器启动配置](src/simple_nav_planner/launch/simple_nav.launch) · [仿真启动配置](src/m10p_gazebo_sim/launch/simulation.launch) · [阿克曼驱动](src/m10p_gazebo_sim/src/m10p_ackermann_drive.cpp) |
| 导航参数、全局搜索与 RDA 跟踪 | [导航参数](src/simple_nav_planner/config/simple_nav.yaml) · [右侧车道参考线](src/simple_nav_planner/simple_nav_planner/lane_reference.py) · [Hybrid A*](src/simple_nav_planner/simple_nav_planner/kinematic_path.py) · [RDA 适配器](src/simple_nav_planner/simple_nav_planner/official_rda.py) |
| RViz 图层、摄像头面板与目标话题 | [RViz 配置](src/m10p_gazebo_sim/rviz/mapping.rviz) |
| 两种运行入口的节点、默认参数与话题重映射 | [建图 launch](src/simple_nav_planner/launch/mapping.launch) · [导航 launch](src/simple_nav_planner/launch/navigation.launch) |

## 数据来源与许可

车辆建模所用原始几何由 Kyle Houchens 制作，McNeel & Associates 提供，Diffuse Logic 发布示例场景。当前车辆模型目录下的 `SOURCE.md` 记录了原始数据、下载来源、校验值和转换方法。[模型目录](src/m10p_gazebo_sim/models)

`simple_nav_planner` 声明为 GPL-2.0-only。RDA 求解器采用 MIT 许可，ROS 适配参考采用 GPL-2.0 许可的 `rda_ros`。上游版本与许可副本由安装脚本固定。相关文件见[导航包声明](src/simple_nav_planner/package.xml)、[RDA 安装脚本](scripts/install_rda.sh)和 [Gazebo 场景模型随附许可](src/m10p_gazebo_sim/LICENSE.gazebo_models)。
