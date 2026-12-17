# 用一台 Orbbec Gemini 336L 复现颠球

适用于 B601-RS、仓库原版打印球拍、直径 40 mm 的球和 Jetson Ubuntu ARM64。此路径使用同一台 336L 的左右红外流，不需要顶部 USB 相机、腕部相机、探针、RGB 或深度图。支持颠球，平衡和回球仍走原流程。在 Jetson AGX Orin 上已完成调平、22 点展示标定、影子测试和单球主动颠球。每套设备仍需独立验收。

第一次搭建请先读[带实拍和实测数据的完整教程](reproduction_guide_zh.md)，也可先看[B 站演示](https://www.bilibili.com/video/BV1cumdzhEyR/)。本页是命令速查。教程使用展示模式，以下第 4、5 节还介绍了普通模式。两端的 `--demo` 参数必须一致。

## 已安装环境的快速更新

先退出机械臂控制程序、Viewer 和其他相机程序。检查本地修改，尤其是六轴配置中的 CAN 通道。以下命令只检查文件和取图，不会使能电机。

```bash
cd ~/ws/reBot-Arm-pingpong-gemini336l
git status -sb
git pull --ff-only
source .venv-gemini/bin/activate
python tools/gemini.py status --demo
```

核对当前参数，测试时按现场设置替换下方参数。

```bash
python tools/gemini.py check --laser on --exposure 1000 --gain 64 --seconds 60
```

已有有效认球和外参、现场条件不变时，更新代码后可直接复查机位和定位。首次配置或参数已变时，按第 3 节认球与调平、第 4 节采点，再复算展示外参。随时可用 `python tools/gemini.py status` 检查本地认球、调平和外参文件，无需连接任何设备。旧版 `ball.json` 中激光状态为 `null` 时请重新认球。旧外参也需要在明确激光状态后重新采集。

## 复用已采集点做短时颠球展示

当相机、底座、球拍、关节零位、光照和认球参数都没变，已有原始采点且只能覆盖较低的高度时，可以使用 `--demo`。展示区域相对于准备位的**固定拍心**，前后、左右各 12 cm，球心高度 −5 到 +50 cm。程序检查左右眼是否覆盖整个区域的八个角，另加 20 mm 球半径和 10 mm 余量。普通模式保持原有的 +70 cm 视野检查。两种模式使用同一个已训练策略，目标约 20 cm。展示区域只限制观测和策略运行范围，无法保证实际球高。

### 离线复算，不连接设备

保留原始采点目录内的 `points.json`、`reference_left.png`、各点的双目原图（`01.png` 等），以及本次认球的 `ball.json` 和调平偏移。将 SESSION 替换为已核对的采点目录名。只在已逐点检查原始图和误差后，才可在复算命令末尾追加 `--exclude` 和要排除的原始点号（从 1 开始，以空格分隔）。不同采集批次的编号不可混用。

```bash
python tools/gemini.py calibrate --demo --from-saved logs/gemini/SESSION/points.json
python tools/gemini.py status --demo
```

不自动剔除点，保留原始数据。仍需至少 12 个分散的有效点，留一误差中位数小于 5 mm、最大值小于 10 mm。通过后才写入 `logs/gemini/calibration_demo.json`，其中 `point_ids` 和 `excluded` 分别记录保留和排除的原始编号。不会覆盖正式标定 `calibration.json`。每次复算都要检查本次输出，失败时不要沿用先前的文件。

### 仿真与现场验证

```bash
python real/deploy_bounce.py --backend mujoco --demo --policy deploy/policies/bounce_v10_it7996.npz --drop-height 0.15 0.20 --sim-ray-noise-mm 4 --episodes 3 --max-s 5 --yes
python tools/gemini.py check --laser on --exposure 1000 --gain 64 --seconds 60
python tools/ball_stream.py --camera gemini --demo --no-udp --show --save-pose
```

仿真读取展示外参并模拟相机可见范围、噪声和时延。真实成像、遮挡、反光和通信还要在现场验证。上方 `check` 示例使用实测曝光和增益，实际应与 `status --demo` 一致。相机测试应稳定 90 fps 且无丢帧。预览时先保持 3 秒空场，确认空场无误检，再在准备位拍心附近检查已知位置和自由落球的轨迹。注意手动采点的姿态、折叠位和准备位不同，落在展示区域外的球不会显示。用 Ctrl+C 退出。录像与回放也要分别在 `gemini.py record` 和 `ball_stream.py --camera gemini --replay 目录` 时加 `--demo`。

展示模式启动时请保持机械臂折叠、拍面空置，人和手离开画面，等终端显示“展示机位核验通过”再放球。手扶采点时，第一张图里的人影和机械臂容易干扰背景匹配。程序按 `point_ids` 读取同批有效采点图，每个图块至少有 3 张图的位移一致才参与双目位姿估计。还需要至少 10 个一致图块，其中至少 3 个分散的近景图块。偏差取准备位拍心上方 15 cm 处的估计三维偏移，与相机本体的平移量不同。达到 5 mm 或证据不足都会停止，不更新外参。后续仍每 5 秒对照启动空场检查移动。

如果初次核验只找到 2 个分散的近景图块，即使显示 12/12 个图块一致，也不足以确认机位。远处的灯具能提供很多匹配，但很难据此判断拍心附近的位移。若其余检查通过且初估偏差小于 5 mm，程序会在同一对空场图上将 6×8 网格改为 6×9，再独立核验一次。图块变窄后，前景边缘对匹配的影响可能减小。两次计数不相加，第二次仍须有至少 10 个一致图块、3 个分散的近景图块，偏差小于 5 mm，且两次估计在拍心上方 15 cm 处的三维位置相差小于 2 mm。未通过就停止，不发送球心坐标。初次核验已通过或已测出超限位移时不会改用第二组网格。

`--save-pose` 只用于展示模式的实时 `--no-udp` 诊断。完成位姿估计后，会把本次双目空场图 `empty.png` 和报告 `pose.json` 保存在 `logs/gemini/pose_*/`，报告中 `passed` 表示启动核验是否通过。`grid` 表示最后使用的网格。若进行了第二次核验，`first_grid` 保存第一次的统计，能够比较两次估计时，`grid_delta_mm` 记录位置差。若失败，先检查固定、遮挡和原始采点目录，保留这两个文件排查。请勿用当前空场覆盖原始参考图。若确认相机或底座移动，需要重新标定。启动核验不能替代已知位置复核和动态落球验证。

通过后，依照第 5 节的安全流程启动展示用相机进程。运行 `python tools/ball_stream.py --camera gemini --demo`，首 3 秒保持空场，Ctrl+C 停止。展示数据只发到本机 UDP 9874。控制端也需要 `--demo`，它自动使用底座坐标、关闭腕部相机，真机默认影子模式。启动真机前确认折叠零位、CAN 独占、全程清空运动范围并手握急停。影子模式也会使能电机，确认后展开、保持准备位并在退出时回折。取下固定物，按现场提示从拍心上方 15–20 cm 释放自由球，确保身体和手远离运动区域。仅在亲自确认影子模式的识球、击球和高度结果正确后，才可显式切换到 `--mode run`。每次真机展示只接一颗落球，未开启长测时最长 5 秒。球心估计越界或超过 100 ms 没有有效测量时结束本轮并回到准备位。若出现异常，立即停止并检查。

### 只用相机练习放球

保持机械臂折叠、失能，拍面空置。只开相机终端，先退出其他占用相机的程序，不启动控制端。在有图形桌面的 Jetson 上运行

```bash
python tools/ball_stream.py --camera gemini --demo --no-udp --drop-guide
```

1. 前 3 秒保持空场，等机位核验通过。左右红外预览会自动打开，无需加 `--show`。
2. 让同一颗球的球心在两幅图中都对准青色圆环，松手让球自由下落，避免横向推球。青色虚线是通过目标的竖直线。手拿着球时轮廓可能粘连，直接看白球对齐即可。
3. 橙圈标出当前唯一识别到的球，橙点保留最近一次下落轨迹约 5 秒。看窗口下方的厘米数或终端的中文建议，调整**下一次**放球位置。以站在底座后方、面向准备位拍心为准，X 是远离或靠近底座，Y 是向左或向右。请勿按屏幕的左右判断方向。
4. 按窗口内的 `q`、`Esc` 或在终端按 Ctrl+C 退出。

青环对应标定文件中准备位拍心正上方 24 cm，通常为底座坐标约 (44, 0, 60) cm。这个高度只用于失能练习。程序不读取关节角，无法测量真机当前拍心或判断是否满足启动条件。真机放球高度以控制端提示为准。

预览约每 9 帧刷新一次，轨迹逐帧计算。建议取展示范围内最近 4～12 帧连续单球的水平坐标中位数，给出移向参考轴线所需的距离。平均下降速度须超过 0.4 m/s。丢帧、多候选、明显上升或时间不连续会切断轨迹。没有新建议时，`LAST DROP` 仍指上一次有效下落。此选项仅供实时诊断，不连接 CAN，不打开 UDP，不改写认球参数或外参，不能和 `--replay` 合用。

### 单球连续颠球长测

先在影子模式核对实物，再用同一策略完成短时主动颠球。若短测稳定且结束原因为 `time`，可先试 10 秒。若提前丢球、越界或有异常动作，先排查原因。J3 容易发热，注意温度和 SDK 告警，轮次间让机械臂冷却。

终端 A 仍运行 `python tools/ball_stream.py --camera gemini --demo`。确认机位核验通过且正在发送到本机 UDP 9874，保持该进程运行。终端 B 使用原来的策略和展示标定，完整写出控制参数 `--demo --mode run --episodes 1 --long-test --max-s 10`。长测只接受大于 5 秒且不超过 30 秒的明确时长。等待落球的 `--wait-s`、展开和回折时间不计入主动颠球时长。不会自动接下一颗球。

可先在 MuJoCo 验证同样的时长。下方的 `--yes` 仅限仿真。

```bash
python real/deploy_bounce.py --backend mujoco --demo --mode run --long-test --max-s 10 \
    --policy deploy/policies/bounce_v10_it7996.npz --drop-height 0.15 0.15 --sim-ray-noise-mm 4 --yes
```

每次真机启动前重新确认折叠零位、空拍、CAN 独占、展开、击球和回折路径清空，并手握急停。核对 `LONG TEST` 提示的时长。第一次手动确认后会检查并使能六轴，以 0.3 rad/s 展开。保持空拍 3 秒，第二次确认后按提示释放一颗球，手和身体保持在运动范围外。检测到落球后机械臂会快速追球和击球。限速、关节范围、机位核验、越界和丢球停止条件均与短测相同。Ctrl+C 会触发回折，遇到紧急情况使用硬件急停。等 `[driver] disabled` 后再进场捡球。

## 1. 安装和离线自检

在项目根目录执行。建议给相机新建独立环境，你原来的机械臂环境可以保持不变，两个进程通过本机 UDP 通信。

```bash
cd ~/ws/reBot-Arm-pingpong-gemini336l
python3.10 -m venv .venv-gemini
source .venv-gemini/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-gemini.txt
python -m pip check
python -c "import cv2, numpy, pyorbbecsdk as ob; print(cv2.__version__, numpy.__version__, ob.__version__)"
python -m unittest discover -s tests -v -b
```

[SDK 2.1.3](https://pypi.org/project/pyorbbecsdk2/2.1.3/) 的安装名为 `pyorbbecsdk2`，导入名为 `pyorbbecsdk`。CPython 3.10 对应的 ARM64 轮子要求 glibc ≥ 2.27。该版本在 Python 3.10 下要求 NumPy < 2，并依赖 Open3D 0.18.0。清单锁定了 NumPy 和 OpenCV，减少 pip 回溯。不要在同一环境混装多个提供 cv2 的包。

第一次在 Linux 上安装时，按 [Orbbec 官方说明](https://pypi.org/project/pyorbbecsdk2/2.1.3/) 检查设备权限和元数据支持。以下为厂家系统配置工具，可能请求管理员权限，由你本人检查后执行。配置后重新插拔相机，关闭占用它的 Viewer。

```bash
python "$(python -c 'import os, pyorbbecsdk as ob; print(os.path.dirname(ob.__file__))' | tail -n 1)/shared/setup_env.py"
```

## 2. 只接相机

先把相机固定在拍面侧方约 0.6–1.0 m，水平横置，让球的升降主要表现为图像上下移动。左右眼均需看到拍面以下 5 cm 到上方 70 cm 的球。注意手臂、灯和反光物的遮挡，绿色 PLA 的可用性要看红外图中球和拍面的对比度。

```bash
python tools/gemini.py check --laser on --seconds 10 --show
python tools/gemini.py check --laser on --seconds 60
```

纯 SSH 环境去掉 `--show`。预览左、右并排，水平线帮助检查球心是否在相同行。先不显示窗口再测一次性能。默认请求双路 Y8、640×480、90 fps，枚举设备实际支持的模式，按设备内外参计算基线并按需校正。请使用 USB 3 直连。若未列出该模式，先检查固件、USB 链路和 SDK。低帧率模式只能用来诊断。详见 [Gemini 330 系列规格书](https://www.orbbec.com/wp-content/uploads/2025/06/Gemini-330-series-Datasheet-V1.6.pdf)。

- 确认相机型号、实际帧率、约 95 mm 基线和左右图像。检查球无明显拖影、左右高度接近、无持续丢帧。预览会增加延迟，测吞吐时去掉 `--show`。
- `check` 和 `learn` 默认固定曝光 1000、增益 64、`--laser on`。同一静止白球在这组设置和灰度 20–128 下的现场对照为开 30/30 帧、关 4/30 和 3/30 帧。这个结果只代表当时的照明和位置。可用 `--laser off` 做其他光照下的对照。不要直视投射器。
- 优先用 `LASER_CONTROL_INT`，其次用 `LASER_BOOL`。启动日志应显示 `laser on`，左红外帧提供元数据时还应显示 `LASER_STATUS=1`。没有元数据时仅核验设备属性。无法确认开关、属性回读不符或帧状态不符时停止。正常退出、Ctrl+C 或异常退出时尝试恢复原设置，包括原有的自动激光模式。
- 标定、录制和实时追踪会从 `logs/gemini/ball.json` 继承分辨率、帧率、曝光、增益及激光开关。无需重复传参，显式指定不一致的值会报错。保存的是实际设备的内参和基线。
- 优先用 SDK 全局微秒时间戳与主机时间对齐。左右时差超过 1 ms、时间倒退、未来帧或过期 150 ms 的帧会被拒收。只有独立实测了最小采集到接收延迟，才可用 `--latency-ms` 指定该值，按设备时钟估算时间。估算结果无法独立验证自身的绝对时延，切勿猜数。
- 检查目标为稳定 90 fps、无丢帧。处理耗时与发送延迟在第 5 步看，`check` 只统计取图延迟。

## 3. 认球和拍面调平

### 3.1 白球灰度学习（只用相机）

```bash
python tools/gemini.py learn --laser on --exposure 1000 --gain 64 --diff-threshold 10 --gray 12 200 --save-frames --dry-run
```

这里用最终机位的实测设置试采。灰度 20–128 是早期激光对照用的参数。将哑光支撑物放在预计颠球区域，尽量接近拍面高度。先保留支撑物拍无球画面，再放一颗静止白球，两次都移开手。认球时球可以在桌面支撑物上。不要遮住轮廓。左右眼使用同一 Y8 灰度区间，半径分别从差分图学习。省略 `--gray` 会逐眼自动选灰度区间。加 `--dry-run` 可试采，不替换认球参数。

检查 `logs/gemini/<时间>/empty.png`、`ball.png` 和终端输出。双目匹配数应为 `0 1 1`（空场、有球原图、有球差分），且双目结果须命中两眼的差分球心。还会用 11 对原始帧执行与外参采点相同的静止球检查。试采通过后，去掉 `--dry-run` 并从无球状态重新拍两次。正式采集通过后更新 `logs/gemini/ball.json`，旧文件备份在本次采集目录的 `ball.previous.json`。失败时旧文件保留，不能当作本次通过。若有误检，检查反光、阴影、遮挡和光照。

#### 左右图有球却报 `cannot isolate the ball`

程序先定位空场与有球图中发生变化的近圆形区域，再用 `--gray` 检查原图灰度。默认要求 Y8 像素的绝对变化大于 15。只改灰度范围不能修复第一步的失败。确认空场和有球图之间只改变了一颗球，且双目都能看到完整轮廓。对低对比度白球，可用本节开头的命令先试 10。

`--diff-threshold` 支持 1 到 254 的整数，降低它可能引入背景变化。核对输出的左右球心是否确实位于白球上，且 11 对原始帧通过静止球检查，再去掉 `--dry-run` 重新采集保存。若误检频繁，先改善球与背景的红外对比度。不要放宽稳定性或外参验收条件。

`--save-frames` 会在本次原图目录额外保存 `learn.json` 和 `ball_frames.npz`（`pairs` 数组，11 对有球 Y8 原始帧，按左、右排列），便于试采失败后复核。两张 PNG 是多帧中值图，只能用于静态检查。

保存后，Gemini 的实时追踪与录像回放使用对应认球结果中的空场差分阈值。旧文件缺少此字段时按 15 处理。外参采点时机械臂会换位置，检测仍须直接在原图中唯一匹配白球。更改差分阈值或灰度范围后重新认球并采点，勿复用旧外参。

### 3.2 拍面调平（真机会移动）

在装好机械臂 SDK 的环境中，从项目根目录先做离线检查。下面的命令会实际导入 SDK 并解析六轴配置，不打开 CAN，也不使能电机。

```bash
python real/read_joints.py --check-sdk
```

核对 `SDK_OK` 中的 `channel`、`joints=6` 和 `gripper=False`。对 PEAK PCAN-USB，可用 `ls -d /sys/bus/usb/drivers/peak_usb/*/net/*` 查看本次分配的接口。确保 `real/config/rebotarm_rs_arm_only.yaml` 的 `channel` 与实际接线对应，例如 `can2`。重启或重新插拔后重新核对。离线检查通过后仍需验证总线和六轴反馈。

若 SDK 在 `from .temperature import ...` 处报相对导入错误，更新本项目的 `real/drivers.py`，并确认同一个 SDK 目录内有配套的 `rebotarm.py` 和 `temperature.py`。不要注释温度保护代码。新版 SDK 连接时会开启温度监测和主动上报，关节读取结束时会关闭监测及上报。

调平独立于相机外参，首次调平不用启动相机进程。先按[原项目说明](en/demo2_ball_bounce.md)验证仿真。确保六轴处于折叠零位（每轴 ±0.15 rad 内）、现场清空、仅此进程使用机械臂的 CAN 通道，本人手握急停。驱动会在交互确认前启动，退出路径可能回零。**准备好后才执行下方命令，并由现场操作者亲自输入确认。** 机械臂会缓慢到颠球位、调整拍面，结束时回到折叠位。异常立即停止。

```bash
python real/goto_pose.py --backend real --target bounce --level-check
```

等姿态稳定后用未粘住的球观察滚动。手离开运动范围后再调节。向前、后、左、右滚分别按 `w/s/a/d`，每步 0.2°，方向键每步 1°。球在拍心能自然停住后取走球，清空运动范围，再按 `q` 保存并返回。待脚本退出后再运行下列离线命令。核对最新的 `level_check_*.json` 确为本次真机结果，按提示确认写入。

```bash
python tools/apply_level_check.py
python tools/gemini.py status
```

`logs/bounce/camera_to_base.json` 中的 `level_offset_deg` 是关节偏移。Gemini 的外参另存于 `logs/gemini/calibration.json`。两个 Python 环境要能看到同一个项目下的 `logs/`。

## 4. 标定左红外相机相对机械臂底座的位姿

选下面一种方式。两种都使用真实球心三维点，不运行原双相机的 `real/calibrate_cams.py` 或 `--record`。固定好相机与底座，全程保持位置和光照不变。

### A. 已知坐标点，无 CAN

```bash
python tools/gemini.py calibrate
```

用已量过位置的支架逐点放球，输入实际球心在机械臂底座坐标系中的 `x y z`，单位 **毫米**，空格分隔。原点为 URDF 底座原点，+x 向前、+y 向左、+z 向上。球心高于水平支撑面 20 mm。不要用相机给出的坐标当真值，也不要凭目测输入。无法准确测量时用 B。

### B. 原版打印球拍和六轴只读角度

完成第 3.2 节调平后切回 `source .venv-gemini/bin/activate`。只读采点还需按照原项目安装 `external/reBotArm_control_py`。用 `python tools/gemini.py status` 查看当前环境里的 SDK 文件和依赖版本。如果缺少依赖或版本过低，执行 `python -m pip install pyyaml "motorbridge>=0.4.9"`。这项检查只读取磁盘上的安装信息，不测试 CAN 通信。

在原版球拍中心固定一颗球。无需探针。安装了额外的 0.8 mm 贴片时给下方命令加 `--face-layer-mm 0.8`，裸拍默认为 0。自制手柄支架的球心几何不同，请使用 A 或先更新末端模型。

**现场安全**　此命令会在你本人输入 `yes` 后独占配置中的 CAN 通道读取六轴。程序不使能电机、不发运动指令、不操作第七轴，也不会在退出时回零。先停其他 CAN 进程，确保电机未使能、机械臂已可靠支撑并处于折叠零位（每轴 ±0.15 rad 内），现场清空、手握急停。无可靠支撑或无法安全摆位时使用 A。

```bash
python tools/gemini.py calibrate --read-joints
```

起始检查通过后，人工摆到不同位置，支撑稳定后按回车。每点采 11 对图像，前后读取实测关节角，通过仓库颠球 URDF、调平偏移和球半径计算球心。若球心漂移超过 2 mm 则重采。结束后请人工安全支撑并恢复折叠位。

### 验收与复算

建议采 18–26 个点，至少 12 个。围绕颠球区域，左右、前后、上下各覆盖至少 10 cm，分布在多个高度。避免共面和遮挡，重复点间距须大于等于 10 mm。单点采集时保持背景简洁，仅留一颗可见的球。输入 `undo` 撤销上一点，`done` 求解。过程中保存每点的图像和 `points.json`。

程序仅拟合旋转和平移。逐点留出验证的三维误差中位数须小于 5 mm、最大值小于 10 mm，且两眼必须看全颠球中心竖线上的球。通过后写入 `logs/gemini/calibration.json`，保留同次采集的 `reference_left.png` 供启动时核验。失败不覆盖旧标定。**相机移动或标定失败后，不要用旧文件继续运行。** 留一验证不能发现所有共同的测量偏差，仍要用未参与拟合的已知位置复核。

```bash
# 将 SESSION 改成采点目录名。离线复算不访问相机或 CAN，会校验当前 ball.json 和调平参数
python tools/gemini.py calibrate --from-saved logs/gemini/SESSION/points.json
```

## 5. 先只看定位，再接控制端

```bash
python tools/ball_stream.py --camera gemini --no-udp --show
```

开始 3 秒保持空场。检查无球时没有持续误检，有球时只看到一个候选。先在几个已知位置静置球，比较终端输出的底座球心坐标（米），再手动抛落检查轨迹。侧视检查拍面附近和高点均无持续丢球。目标为 90 fps、单帧处理低于 11 ms、采集到输出约 10–20 ms、无丢帧。如果背景纹理不足，程序只能提示无法核验相机位置，此时需人工确认。按 Ctrl+C 停止。

可选录制与回放。原始双目数据约 55 MB/s，默认 3 秒。回放仅用录制时的参数，输出每帧唯一球的 `track.jsonl`，不会发送 UDP。

```bash
python tools/gemini.py record --seconds 3
python tools/ball_stream.py --camera gemini --replay logs/gemini/SESSION
```

通过上述检查后，启动相机发送进程。禁止同时运行其他跟踪器或重复启动相机。

```bash
python tools/ball_stream.py --camera gemini --show
```

仅在原颠球工作区域内存在唯一匹配时，才向 `127.0.0.1:9870` 发送 `t`、`n`、`ball_base` 和 `ray`，并在 UDP 9871 接受 `learn_empty`。球心单位为米，时间为主机秒。原控制端使用 `--cams calib --no-wrist`，保留仓库策略和安全限制。状态每两秒打印一次，Ctrl+C 结束。

**真机前**　按[原颠球文档](en/demo2_ball_bounce.md)先验证 MuJoCo，再由现场操作者确认安全后做 `--mode shadow`。每次启动前都要确认展开及回折路径清空、本人手握急停、折叠零位合格、CAN 独占。出现异常立即停止。未通过影子验证前不要启动实机颠球。

新版 `deploy_bounce.py` 在连接驱动前询问是否检查零位、使能六轴并展开。本人输入第一次 `yes` 后，程序检查六轴直读值和 SDK 位置，合格才会使能，并随即慢速展开。中途按 Ctrl+C 会从当前指令位置慢速回折。到位后保持空拍，等程序完成 3 秒空场学习。确认屏幕显示 `SHADOW mode` 后再本人输入第二次 `yes`，等放球提示。影子模式保持准备姿态，策略只计算。退出时会回折、失能，看到 `[driver] disabled` 后再进入工作区。Ctrl+C 是有运动的正常退出，紧急情况使用硬件急停。`goto_pose.py` 的流程不同，它仍会在交互确认前启动驱动。

## 何时重做

- 换球或换光源后重新学习并验证。切换激光、曝光、增益、分辨率、帧率、固件或设备后，重新学习和标定。新采集的外参会记录认球区间和参考半径，和当前文件不一致时请重新标定。
- 改变相机或底座位置后重做学习和标定。程序会核对设备参数，并尝试用背景检测移位，无法识别所有场景变化。
- 断电后检查调平。更换球拍、TCP 底座或重设关节零点后重新调平。使用 B 时如果调平值改变，须重做外参。
- 原 D435i 入口仍为 `python tools/ball_stream.py`，其标定和录制文件与 Gemini 分开。

## 飞书导入与复制

要保留插图和表格，先下载[带图片的 DOCX](gemini_feishu.docx)，在飞书云文档中选择导入本地文件。命令使用等宽字体，导入后是否自动识别为飞书代码块取决于客户端。若要自己排版，推荐下面的离线复制页。

在有 Python 3.10 或更新版本的电脑上，从仓库根目录执行以下两条命令。生成页面只需 Markdown 解析器，无需安装机械臂或相机 SDK。

```bash
python -m pip install markdown-it-py
python tools_docs/export_gemini_html.py
```

用浏览器打开 `outputs/gemini-feishu.html`，点击“复制全文”或“复制本节”，在飞书空白段落粘贴。某些客户端会重排表格，此时选择“表格转段落”再复制。若图片被过滤，改用 DOCX 导入。单条命令建议回到浏览器点“复制代码”，核对参数后再执行。页面将图片嵌入当前文件，无需联网加载。
