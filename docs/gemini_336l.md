# 用一台 Orbbec Gemini 336L 复现颠球

适用于 B601-RS、仓库原版打印球拍、直径 40 mm 的球和 Jetson Ubuntu ARM64。此路径使用同一台 336L 的左右红外流，不需要顶部 USB 相机、腕部相机、探针、RGB 或深度图。支持颠球，平衡和回球仍走原流程。已通过离线测试，尚需现场确认相机模式、视野、时延与定位精度。

## 1. 安装和离线自检

在项目根目录执行。建议给相机新建独立环境，你原来的机械臂环境可以保持不变，两个进程通过本机 UDP 通信。

```bash
cd ~/ws/rebot-b601-pingpong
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
python tools/gemini.py check --seconds 10 --show
```

纯 SSH 环境去掉 `--show`。预览左、右并排，水平线帮助检查球心是否在相同行。先不显示窗口再测一次性能。默认请求双路 Y8、640×480、90 fps，枚举设备实际支持的模式，按设备内外参计算基线并按需校正。请使用 USB 3 直连。若未列出该模式，先检查固件、USB 链路和 SDK。低帧率模式只能用来诊断。详见 [Gemini 330 系列规格书](https://www.orbbec.com/wp-content/uploads/2025/06/Gemini-330-series-Datasheet-V1.6.pdf)。

- 确认相机型号、实际帧率、约 95 mm 基线和左右图像。检查无激光散斑、球无明显拖影、左右高度接近、无持续丢帧。若 SDK 不支持开关激光，程序会提示在 Viewer 检查。
- 采用固定红外曝光，默认设备值 1000。需要时给每步传相同的 `--exposure` 和 `--gain`。如省略增益，学习时读取设备当前值，后续自动使用记录值。退出时恢复本次修改过的曝光、增益和激光设置。
- 优先用 SDK 全局微秒时间戳与主机时间对齐。左右时差超过 1 ms、时间倒退、未来帧或过期 150 ms 的帧会被拒收。只有独立实测了最小采集到接收延迟，才可用 `--latency-ms` 指定该值，按设备时钟估算时间。估算结果无法独立验证自身的绝对时延，切勿猜数。
- 检查目标为稳定 90 fps、无丢帧。处理耗时与发送延迟在第 5 步看，`check` 只统计取图延迟。

## 3. 学习自己的球

```bash
python tools/gemini.py learn
```

按提示拍空场，再在预计颠球位置附近的静止支撑物上放一颗球。两次只改变球，手离开视野。可在机械臂断开时完成。检查 `logs/gemini/<时间>/empty.png`、`ball.png` 和左右两眼的亮度对比。识别到唯一合理双目球后才写入 `logs/gemini/ball.json`。如果找不到球，先处理背景反光、球的阴影和曝光。

## 4. 标定左红外相机相对机械臂底座的位姿

选下面一种方式。两种都使用真实球心三维点，不运行原双相机的 `real/calibrate_cams.py` 或 `--record`。固定好相机与底座，全程保持位置和光照不变。

### A. 已知坐标点，无 CAN

```bash
python tools/gemini.py calibrate
```

用已量过位置的支架逐点放球，输入实际球心在机械臂底座坐标系中的 `x y z`，单位 **毫米**，空格分隔。原点为 URDF 底座原点，+x 向前、+y 向左、+z 向上。球心高于水平支撑面 20 mm。不要用相机给出的坐标当真值，也不要凭目测输入。无法准确测量时用 B。

### B. 原版打印球拍和六轴只读角度

先在原机械臂环境按[拍面调平文档](en/03_calibration.md)完成调平，确认有 `logs/bounce/camera_to_base.json` 及 `level_offset_deg`。调平涉及真机运动，见下面的安全提示。只读采点还需按照原项目安装 `external/reBotArm_control_py`，并在相机环境安装 `pyyaml` 和 `motorbridge>=0.4.9`。

在原版球拍中心固定一颗球。无需探针。安装了额外的 0.8 mm 贴片时给下方命令加 `--face-layer-mm 0.8`，裸拍默认为 0。自制手柄支架的球心几何不同，请使用 A 或先更新末端模型。

**现场安全**　此命令会在你本人输入 `yes` 后独占 can0 读取六轴。程序不使能电机、不发运动指令、不操作第七轴，也不会在退出时回零。先停其他 CAN 进程，确保电机未使能、机械臂已可靠支撑并处于折叠零位（每轴 ±0.15 rad 内），现场清空、手握急停。无可靠支撑或无法安全摆位时使用 A。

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

**真机前**　按[原颠球文档](en/demo2_ball_bounce.md)先验证 MuJoCo，再由现场操作者确认安全后做 `--mode shadow`。影子模式也会先移动到准备姿态。原版 `goto_pose.py` 和 `deploy_bounce.py` 在交互确认前会启动驱动，退出路径可能执行回零。不要把拒绝提示当成防止运动的措施。每次启动真机脚本前都要确认现场清空、本人手握急停、折叠零位合格、CAN 独占。出现异常立即停止。未通过影子验证前不要启动实机颠球。

## 何时重做

- 换球或换光源后重新学习并验证。切换曝光、增益、分辨率、帧率、固件或设备后，重新学习和标定。
- 改变相机或底座位置后重做学习和标定。程序会核对设备参数，并尝试用背景检测移位，无法识别所有场景变化。
- 断电后检查调平。更换球拍、TCP 底座或重设关节零点后重新调平。使用 B 时如果调平值改变，须重做外参。
- 原 D435i 入口仍为 `python tools/ball_stream.py`，其标定和录制文件与 Gemini 分开。
