<p align="right">
  <a href="./README.md"><img alt="English" src="https://img.shields.io/badge/English-8c959f?style=for-the-badge"/></a>
  <a href="./README_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-1f6feb?style=for-the-badge"/></a>
</p>

# 用 Jetson 和 Gemini 336L 复现 reBot 机械臂颠球

本仓库复现自 [Yakamoz-27 / rebot-b601-pingpong](https://github.com/Yakamoz-27/rebot-b601-pingpong.git)。沿用原版打印球拍和已训练的颠球策略，在 Jetson AGX Orin 上用一台 Orbbec Gemini 336L 的左右红外图跟踪白球，控制 Seeed reBot Arm B601-RS。

**[从零复现教程](docs/reproduction_guide_zh.md)** · [相机与标定命令速查](docs/gemini_336l.md) · [B 站实拍演示](https://www.bilibili.com/video/BV1cumdzhEyR/) · [4 秒静音片段](docs/media/gemini-bounce.mp4)

**飞书排版**　[下载内嵌图片的 Word 导入版](docs/gemini_feishu.docx)或[生成离线复制页](docs/gemini_336l.md#飞书导入与复制)。[配图提示词](docs/gemini_illustrations_zh.md)单独存放。

[![白球在圆拍上方，右侧为 Gemini 支架与 Jetson 主机](docs/images/gemini/bounce.jpg)](https://www.bilibili.com/video/BV1cumdzhEyR/)

**真机记录**　2 秒单球主动测试计到 6 次击球，5 个顶点平均高度为 21.1 ± 2.9 cm，按时结束。另一轮主动控制的首尾记录相隔 4.94 秒，按同一规则复算得到 14 次击球。[查看两轮高度曲线](docs/images/gemini/height.png)。这两轮仅代表该台设备的实测表现。

第一次部署请按教程依次完成仿真、调平、标定、只开相机验证、影子测试和主动短测。真机动作前确认折叠位、CAN 独占、全程无障碍并手握急停。**Gemini 路线只验证了颠球。** 下文保留原作者的 RealSense D435i 项目说明，包括平衡、颠球与对打探索。使用 336L 时请沿用上方教程中的仓库、相机和控制命令。

## 原项目概览

<p align="center">
  <picture><img src="docs/images/banner.png" alt="reBot Ping-Pong" width="100%"/></picture>
</p>

<p align="center">
  <picture><img src="https://img.shields.io/badge/Robot-reBot%20Arm%20B601--RS-ff7a1a" alt="robot"/></picture>
  <picture><img src="https://img.shields.io/badge/Sim-Isaac%20Lab%203.0%20%7C%20MuJoCo-76b900" alt="sim"/></picture>
  <picture><img src="https://img.shields.io/badge/RL-PPO%20(rsl--rl)-1f6feb" alt="rl"/></picture>
  <picture><img src="https://img.shields.io/badge/Camera-RealSense%20D435i-0071c5" alt="camera"/></picture>
  <picture><img src="https://img.shields.io/badge/Software%20License-Apache--2.0-blue" alt="software license"/></picture>
  <picture><img src="https://img.shields.io/badge/Hardware%20License-CERN--OHL--W--2.0-green" alt="hardware license"/></picture>
</p>

## 目录

- [简介](#简介)
- [三个 Demo](#三个-demo)
- [整体结构](#整体结构)
- [本地运行](#本地运行)
- [场景与相机布置](#场景与相机布置)
- [硬件清单](#硬件清单)
- [安全须知](#安全须知)
- [文档](#文档)
- [仓库结构](#仓库结构)
- [许可证](#许可证)

## 简介

把 reBot Arm B601-RS 的夹爪手指换成一个打印的球拍，桌边放一台 D435i，机械臂就能让球在拍面上自己滚回中心、连续颠球，还能把人抛过来的高吊球送回去（这个还在优化）。代码、训练好的策略、打印文件和标定工具都在这个仓库里。

没有机械臂也能先玩：三个 demo 都能在普通 Linux 电脑上用 MuJoCo 跑，不用显卡，跑的就是控制真机的那套脚本。装环境大概十分钟，见[本地运行](#本地运行)。

做类似项目的话，下面几点可能有参考价值：

- 所有参数（关节、限位、增益、姿态、频率、观测顺序）都在 `source/rebot_lab/spec.py`，训练和部署读的是同一份。
- 相机外参用机械臂自己标：拍面中心贴一个球，机械臂带着它走二十来个点，正运动学给真值，PnP 解外参。桌上不用贴任何标记。
- 训练时把真机的各种毛病都加进去了：指令延迟、关节摩擦、零点误差、看不见的拍面倾斜、相机噪声。策略看到的球和真机上一样，来自同一个卡尔曼滤波器。
- `--backend mujoco` 和 `--backend real` 只是换驱动。策略先在 MuJoCo 里跑通，再上真机跑影子模式，最后才真动。

### 用 Claude Code、Codex、Cursor 这类编程 agent？直接让它读 [AGENTS.md](AGENTS.md)

里面按顺序写了真机部署的步骤，以及在真机上哪些事不能做。

## 三个 Demo

<table>
<tr>
<td align="center" width="33%"><img src="docs/images/balance_real.png" width="100%"/><br/><b>① 板球平衡</b><br/><sub>真机数据</sub></td>
<td align="center" width="33%"><img src="docs/images/demo_bounce_mujoco.gif" width="100%"/><br/><b>② 颠球</b><br/><sub>MuJoCo，部署代码</sub></td>
<td align="center" width="33%"><img src="docs/images/demo_return_mujoco.gif" width="100%"/><br/><b>③ 对打（优化中）</b><br/><sub>MuJoCo，2 倍慢放</sub></td>
</tr>
</table>

<!-- 真机视频：在 GitHub 网页编辑器里打开本 README，把 ≤ 10 MB 的 .mp4（用 tools_docs/make_readme_media.py 生成）
     拖到下面每个 demo 小节里的空行上，GitHub 会上传并插入 https://github.com/user-attachments/assets/... 链接，直接播放。 -->

### ① 板球平衡

球放在拍面任意位置，会自己滚回中心停住，只动两个手腕关节。也可以试试从 10–30 cm 高处把球丢到拍面上：控制器会等球不再弹跳再去接，同样能稳住。MuJoCo 里加 `--sim-drop-height 0.2` 就能看到。

这个 demo 没用强化学习，是经典控制。对球的位置做 PID，输出拍面倾角（薄壳球纯滚动时 `ë = 0.6·g·δ`）；卡尔曼滤波把发出去的倾角当输入，把大约 40 ms 的延迟预测掉。球的位置是相机射线和拍面平面的交点。不需要相机外参：启动时 J4、J6 各转 3° 再回来，相机直接量出关节角到拍面倾斜的映射。

代码：`real/balance_ball.py`、`source/rebot_lab/balance.py`。文档：[demo1_ball_balance.md](docs/demo1_ball_balance.md)。

### ② 颠球

把球连续颠到拍面上方大约 20 cm。可以从手里放球（10–45 cm），也可以把球静止放在拍上让它自己起颠。

PPO 策略（MLP 256-128-64）以 50 Hz 输出关节位置目标。球的输入来自 BallEKF，它分飞行、撞拍、躺在拍上三种情况，拍面位姿用编码器历史算。颠多高、来球多快都是训练参数，怎么改、怎么重新训练和部署见 [demo2_ball_bounce.md](docs/demo2_ball_bounce.md#改颠球高度和球速)。

仓库里的文件可以直接运行：`deploy/policies/bounce_v10_it7996.npz` 就是真机上用的最终策略，部署脚本不用改。机械臂和打印的球拍一样、相机满足视野要求、标定通过，就可以不训练直接上真机。相机摆放只是建议，按 demo 文档做好检测就行。

代码：`real/deploy_bounce.py`、`source/rebot_lab/perception/ekf.py`、`source/rebot_lab/policy_io.py`。

### ③ 对打（优化中）

人站在机械臂前方 1.0–1.4 m 抛或打一个高吊球，拍面后仰约 30°，从下往上把球托回人手边。

策略外面套了三层保护：只打预测轨迹穿过击球区的球；会让拍子出动作区的关节目标直接不发；关节跟不上指令太多时看门狗停机。机械臂这边已经在真机上跑通，击球附近的双目配对和来球分布还在改。

对打还在开发中。仓库里的对打策略是按我的相机位置训练的，建议先标定自己的相机，在本地自己训练、部署，并等待后续版本更新。

代码：`real/deploy_return.py`、`source/rebot_lab/perception/return_kf.py`。文档：[demo3_table_tennis.md](docs/demo3_table_tennis.md)。

## 整体结构

```mermaid
flowchart TB
  SPEC["source/rebot_lab/spec.py<br/>（全部参数）"]
  subgraph TRAIN["1 · 训练（显卡，Isaac Lab）"]
    ENV["tasks/*/…_env_cfg.py<br/>+ mdp/（动作、观测、奖励）"] -->|"scripts/train.py<br/>PPO，4096 个环境"| CKPT["model_*.pt"]
    CKPT -->|"tools/export_actor.py"| POL["deploy/policies/*.onnx / *.npz"]
  end
  subgraph RUN["2 · 运行（MuJoCo 和真机同一套代码）"]
    CAM["tools/ball_stream.py<br/>（相机进程）"] -->|"UDP 9870"| DEP["real/deploy_*.py<br/>real/balance_ball.py"]
    DEP --> DRV["real/drivers.py<br/>--backend mujoco | real"]
  end
  SPEC --> ENV
  SPEC --> DEP
  POL --> DEP
```

训练和运行是两套程序，中间只共享 `spec.py`、导出的策略文件和 `policy_io.py`（Isaac Lab 观测、动作处理的 numpy 版），所以策略两边看到的输入一样。策略在 MuJoCo 里通过 `real/deploy_*.py` 能跑，上真机剩下的问题就只在物理和相机，不在代码。

| | ① 板球平衡 | ② 颠球 | ③ 对打（优化中） |
|---|---|---|---|
| 控制器 | PID（`balance.py`） | PPO 策略 | PPO 策略 |
| 球的估计 | 拍面平面上的卡尔曼滤波 | BallEKF | `return_kf.py` |
| 相机 | D435i（白色拍面）或腕部相机 | D435i 红外双目 90 fps | D435i 红外双目 90 fps |
| 外参标定 | 不需要 | 需要，另加拍面调平 | 需要 |
| 用到的关节 | J4、J6 | J1–J6 | J1–J6，限制在安全区内 |
| 入口脚本 | `real/balance_ball.py` | `real/deploy_bounce.py` | `real/deploy_return.py` |

运行时是两个进程。相机进程把每帧图像变成底座坐标系里的一个 3D 点，带上曝光时间，用 UDP 发 JSON 出去；它不管策略是什么，换别的相机只要发同样的 JSON 就行。控制进程 50 Hz 循环：用新测量更新滤波器、把球预测到当前时刻、拼观测、用 numpy 跑策略、平滑和限速、检查限位后发给电机。每个电机自己在 200 Hz 跑 MIT 模式 PD（CAN 1 Mbps）。

```mermaid
sequenceDiagram
  participant C as 相机进程<br/>tools/ball_stream.py
  participant D as 控制进程<br/>real/deploy_*.py
  participant M as 电机 / MuJoCo<br/>real/drivers.py
  C->>D: UDP JSON {t, ball_base, ray, n}
  loop 每 20 ms（50 Hz）
    D->>D: 滤波器更新，预测到当前时刻
    D->>D: 观测（policy_io.py）→ 策略（.npz）
    D->>D: EMA + 限速 + 安全检查
    D->>M: 关节目标
  end
  loop 每 5 ms（200 Hz）
    M->>M: 每个电机 MIT 模式 PD（CAN 1 Mbps）
  end
```

想读代码可以从这几处开始：参数看 `spec.py`；颠球任务看 `tasks/bounce/bounce_env_cfg.py` 和 `mdp/`；一次完整部署从 `real/deploy_bounce.py` 的 `main()` 往下看；球的滤波器在 `perception/ekf.py`；相机怎么找球看 `tools/ball_stream.py`；两个后端在 `real/drivers.py`；标定在 `real/calibrate_cams.py`。

## 本地运行

分三级。级别 1 只要一台 Linux 电脑和 Python 3.10 / 3.11；级别 2 要 NVIDIA RTX 显卡和 Isaac Sim 6.2 + Isaac Lab 3.0；级别 3 要机械臂、D435i、打印的球拍和 USB-CAN。

### 级别 1：在 MuJoCo 里跑三个 demo

拉本仓库和它依赖的两个官方仓库：

```bash
git clone https://github.com/Yakamoz-27/rebot-b601-pingpong.git
cd rebot-b601-pingpong
mkdir -p external
git clone --depth 1 https://github.com/Seeed-Projects/reBotArm_control_py.git external/reBotArm_control_py      # URDF + 电机 SDK
git clone --depth 1 https://github.com/Yang-Ci/ReBot_Arm_DigitalTwin_RS.git  external/ReBot_Arm_DigitalTwin_RS  # MuJoCo 模型
```

测试用的版本是 reBotArm_control_py `131dcf2` 和 ReBot_Arm_DigitalTwin_RS `f1b95a6`。如果哪个仓库更新后跑不通，去掉 `--depth 1` 重新克隆，再 `git checkout` 到这个提交。

建 Python 环境：

```bash
python3 -m venv .venv && source .venv/bin/activate        # 或：conda create -n rebot_real python=3.11
pip install numpy pyyaml mujoco opencv-python
```

板球平衡。球随机放在拍面上，延迟、传感器噪声、关节误差都开着，每局打印球有没有稳住：

```bash
python real/balance_ball.py --backend mujoco --yes --episodes 3
python real/balance_ball.py --backend mujoco --yes --episodes 3 --sim-drop-height 0.2    # 从 20 cm 高处丢下
```

颠球。一共 5 个球，每个最多颠 30 s。球从 15–40 cm 高处落下，或者（四次里有一次）直接放在拍子上起颠：

```bash
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_v10_it7996.npz --yes
```

对打。仿真要知道 D435i 能看到哪段飞行，所以先拷一份示例相机位姿：

```bash
mkdir -p logs/calib && cp config/calib_example/cams_to_base.json logs/calib/
python real/deploy_return.py --backend mujoco --policy deploy/policies/return_lob_v4_explore_it4500.npz --yes
```

输出里有 `skipped (path outside the hit zone)` 是正常的，只有穿过击球区的球才会打。拷过来的相机位姿只是示例，标定真机相机之前先删掉 `logs/calib/cams_to_base.json`，免得在真机上误用。

以上命令加 `--viewer` 可以打开 MuJoCo 窗口看；对打还可以加 `--video logs/return.mp4` 录视频（要先 `pip install imageio imageio-ffmpeg`）。每次运行都会在 `logs/` 下写一个 CSV。

### 级别 2：在 Isaac Lab 里训练

```bash
conda create -n env_isaaclab3 python=3.12 -y && conda activate env_isaaclab3
pip install --upgrade pip
pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab3
cd ~/IsaacLab3 && ./isaaclab.sh -i 'rl[rsl-rl],visualizer[kit]' && cd -
```

`il.sh` 用 Isaac Lab 的 Python 跑脚本，默认路径是 `~/miniforge3/envs/env_isaaclab3` 和 `~/IsaacLab3`，不一样的话设 `ISAACLAB_ENV`（环境名，或者 conda 环境的完整路径）/ `ISAACLAB_DIR`。第一次启动要编译着色器，等几分钟。

```bash
# 颠球（对打用 --task Rebot-B601-Return-v4）
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 2000
# 导出 .onnx + .npz（要 torch，在 env_isaaclab3 里跑）
python tools/export_actor.py logs/rsl_rl/rebot_b601_bounce/<run>/model_1999.pt deploy/policies/my_bounce_v10
# 像级别 1 一样在 MuJoCo 里跑
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/my_bounce_v10.npz --yes
```

训练命令末尾可以直接覆盖任意配置项，比如 `env.rewards.apex_event.params.target=0.30` 让球颠得更高。奖励、随机化、PPO 参数见 [docs/05_training.md](docs/05_training.md)。对打策略的文件名里要带 `v4`，`deploy_return.py` 按文件名选安全区参数。

### 级别 3：真机

在级别 1 的环境里装真机依赖（电机 SDK 要求 Python < 3.12），再把 CAN 拉起来：

```bash
pip install matplotlib pillow imageio imageio-ffmpeg pyrealsense2 "motorbridge>=0.4.9"
sudo ip link set can0 up type can bitrate 1000000 restart-ms 100     # 每次开机或重插 USB-CAN 后
```

每个 demo 的文档里都有完整的复现路线和每一步的检查：[板球平衡](docs/demo1_ball_balance.md#复现路线)、[颠球](docs/demo2_ball_bounce.md#复现路线)、[对打](docs/demo3_table_tennis.md#复现路线)。板球平衡不需要标定，最容易上手，建议从它开始。颠球和对打第一次上真机按这个顺序来：

1. 打印并装好球拍（[hardware/README_zh.md](hardware/README_zh.md)）。
2. 把 D435i 放到机械臂旁边，让机械臂停在颠球姿态（`python real/goto_pose.py --backend real`，到位后不要按回车），再用 `python tools/view_check.py` 检查视野（[docs/02](docs/02_scene_and_cameras.md)）。
3. 用机械臂标定相机：`python real/calibrate_cams.py`，贴了黑片要加 `--face-layer-mm 0.8`（[docs/03](docs/03_calibration.md)），误差中位要 < 5 mm。
4. 录一次认球参数：`python real/goto_pose.py --backend real --record 25`。
5. 拍面调平：`python real/goto_pose.py --backend real --target bounce --level-check`，然后 `python tools/apply_level_check.py`。

第 3、4 步目前还需要一台俯视拍面的顶部 USB 相机，型号不限；不是这里用的 500 万像素那款的话，用 `REBOT_TOP_CAMERA=N` 指定设备号（`ls /sys/class/video4linux/*/name` 能看到）。

之后开两个终端，一个跑相机（一直开着），一个跑机械臂。新策略都先用影子模式（`--mode shadow`，策略照常算，机械臂不动），手放在急停旁边。

| Demo | 相机终端 | 机械臂终端 |
|---|---|---|
| ① 板球平衡 | `python tools/d435_ball_tracker.py --udp 127.0.0.1:9870` | `python real/balance_ball.py --backend real` |
| ② 颠球 | `python tools/ball_stream.py --show` | `python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --no-wrist --mode shadow`，没问题再去掉 `--mode shadow` |
| ③ 对打（优化中） | `python tools/ball_stream.py --show --volume return` | `python real/deploy_return.py --backend real --policy deploy/policies/return_lob_v4_explore_it4500.npz --mode shadow`（或 `--phantom`：虚拟来球，不用相机） |

容易踩的坑：

- `ball_stream.py` 启动后的前 3 s 在记录空场景，这段时间拍子上别放球，手也别进画面。
- 板球平衡的跟踪器找的是白色拍面，贴了黑片要先揭掉。用腕部相机（`--ball-source wrist`）也一样，启动时还是要靠 D435i 先找到一次拍面。
- 对打：每次虚拟来球、影子模式或真机运行后都跑一下 `python tools/check_return_log.py`。策略跑到训练里没见过的状态时会把几个关节一起推到极限，它会报警告。
- 断电、相机被碰、换了拍子，看[故障恢复](docs/troubleshooting.md)。

## 场景与相机布置

![场景布置](docs/images/scene_layout.png)

图里的位置都是实测的：机械臂姿态来自正运动学，相机位姿来自标定。

| 物体 | 位置（底座坐标系，m） | 说明 |
|---|---|---|
| 拍面中心，平衡 / 颠球姿态 | (0.44, 0.00, 0.36) | 拍面水平朝上 |
| 拍面中心，对打准备姿态 | (0.45, 0.10, 0.35) | 朝人后仰 30° |
| D435i 左红外相机 | (0.53, −0.77, 0.51) | 机械臂右前方，横放，基本水平，朝 +y 看，离拍面 0.79 m |
| 顶部相机 | (0.54, −0.04, 1.28) | 俯视，标定时用 |
| 人（对打） | x 1.0–1.4，y −0.3–0.4 | 机械臂正前方 |

双目的误差沿视线方向最大（跟距离平方成正比），垂直视线方向很小。相机沿机器人 y 方向看，高度和前后位置由图像坐标给出（1–3 mm），只有 y 靠深度（10–17 mm）。和拍面差不多平视，整个颠球高度和吊球的下落段都在画面里，也不会被机械臂挡住；0.75–0.8 m 的距离还能看全一整段吊球。相机凭眼睛相对机械臂和桌子摆就行，精确位姿以机械臂标定为准，被碰了也能检测出来。细节见 [docs/02](docs/02_scene_and_cameras.md)。

这个布置是建议，不是硬性要求。策略看不到相机，它拿到的是底座坐标系里的球位置和速度，所以换个位置也行，只要球跟得好：拍面下方 5 cm 到上方 70 cm 都能看到、不被机械臂挡住；高度不要靠深度测（别从上往下看）；90 fps；标定通过。对打稍微敏感一些，因为训练时用到了相机视野，怎么检查见 [Demo 3](docs/demo3_table_tennis.md#相机对这个策略有多重要)。不管怎么摆，机械臂动之前都先把 demo 文档里的检查做一遍。

![双目原理](docs/images/stereo_principle.png)

## 硬件清单

| 类别 | 型号 / 规格 | 数量 | 说明 |
|---|---|---|---|
| 机械臂 | Seeed reBot Arm B601-RS（6 轴 + 夹爪，J1–J3 RobStride RS-06，J4–J6 RS-00） | 1 | MIT 模式，USB-CAN 1 Mbps，[Seeed wiki](https://wiki.seeedstudio.com/rebot_b601_rs_getting_started/) |
| 主相机 | Intel RealSense D435i | 1 | 用左右红外（全局快门，90 fps），彩色只在标定时用 |
| 顶部相机 | 500 万像素 USB 相机，30 fps | 1 | 俯视；标定和录认球参数时要用 |
| 腕部相机（可选） | 720P USB 相机，30 fps | 1 | 和拍子固定在一起，只有板球平衡用 |
| 球拍 | 打印一体件 `paddle_tcp`，Ø150 mm，白色 PLA，约 99 g | 1 | 装在夹爪两个 TCP 底座之间，见 [hardware/](hardware/README_zh.md) |
| 拍面贴片 | 打印的哑光黑片 `face_sheet_D149_T0.8` | 1 | 方便把球分割出来 |
| 标定探针（可选） | 打印的 `ball_probe_tcp` + 一个球 | 1 | 也可以直接把球用胶带贴在拍面中心 |
| 五金 | M2.5×12 内六角、螺母、平垫 | 各 4 | 和官方 XYZ 坐标轴工具同一套 |
| 乒乓球 | ITTF 40+ 三星球，橙色 | 1 盒 | 别用打印的球 |
| 灯光 | 亮一点的白光 LED；红外图像还需要卤素灯或自然光 | | 见[灯光和背景](docs/02_scene_and_cameras.md#4-灯光和背景) |
| 标定板（可选） | ChArUco A4，`hardware/calibration/charuco_A4.pdf` | 1 | 只有顶部相机内参要用 |

## 安全须知

> [!WARNING]
> 颠球和对打策略会让机械臂动得很快，关节最高 6 rad/s。机械臂够得到的地方不要有人和东西，手放在急停旁边。新策略先跑影子模式，不要关看门狗。颠球别连续跑太久，J3 会发热。使用本项目的风险由使用者自己承担。

## 文档

- [01 硬件与装配](docs/01_hardware.md)：机械臂、相机、CAN、球拍安装、夹爪锁定、质量参数
- [02 场景与相机布置](docs/02_scene_and_cameras.md)：布置、双目原理、摆放、相机参数、灯光
- [03 相机标定](docs/03_calibration.md)：内参、用机械臂标外参、拍面调平、相机被碰检测
- [04 视觉与滤波](docs/04_vision_and_ekf.md)：红外双目找球、三角测量、延迟、BallEKF、对打滤波器
- [05 训练](docs/05_training.md)：Isaac Lab 环境、PPO、观测、奖励、随机化、训练命令
- [Demo 1 板球平衡](docs/demo1_ball_balance.md)、[Demo 2 颠球](docs/demo2_ball_bounce.md)、[Demo 3 对打](docs/demo3_table_tennis.md)
- [故障恢复](docs/troubleshooting.md)：断电、相机被碰、换拍子
- [打印文件](hardware/README_zh.md)、[训练好的策略](deploy/policies/README_zh.md)
- [AGENTS.md](AGENTS.md)：给编程 agent 看的真机部署步骤（英文）

PPO 学习笔记（颠球和对打用的训练算法）：

- [PPO 原理笔记：从策略梯度到 PPO](docs/ppo_notes/01_PPO原理笔记_从策略梯度到PPO.pdf)：策略梯度、baseline、优势函数和 GAE、重要性采样、KL 惩罚和 clip（10 页）
- [策略梯度的核心：得分函数估计](docs/ppo_notes/02_策略梯度的核心_得分函数估计.pdf)：用一维高斯把 ∇θ log pθ(x) 推一遍（6 页）
- [PPO 数学概念整理与详细推导（批注版）](docs/ppo_notes/03_PPO数学概念整理与详细推导_批注版.pdf)：速查表加完整推导，从策略梯度定理到 TRPO 和 clip（38 页）

## 仓库结构

```
rebot-b601-pingpong/
├── source/rebot_lab/          仿真和真机共用的包
│   ├── spec.py                  全部参数
│   ├── tasks/                   Isaac Lab 环境 + PPO 配置（gym id 为 Rebot-B601-*）
│   ├── mdp/                     动作、观测、奖励
│   ├── perception/              BallEKF、对打滤波器、双目找球
│   ├── balance.py               板球平衡控制器和滤波器（numpy）
│   └── policy_io.py             Isaac Lab 观测 / 动作处理的 numpy 版
├── scripts/                   在 Isaac Lab 里跑的脚本（train.py）
├── real/                      普通电脑上跑：驱动、三个 demo、标定
├── tools/                     相机流、标定、导出等工具
├── tools_docs/                文档图片和 README 视频处理
├── assets/b601_rs/            训练用 URDF 和网格
├── deploy/policies/           训练好的策略（.onnx / .npz / .pt）
├── hardware/                  球拍、探针、底座的 CAD 脚本和打印文件
├── config/calib_example/      示例相机外参
├── docs/                      文档、图片、ppo_notes/
└── external/                  自己 clone 的官方仓库（不在本仓库里）
```

参数都在 `source/rebot_lab/spec.py`。改了机器人或球拍相关的参数后，跑一下 `python3 tools/make_urdf.py --task bounce`（对打是先 `--task return` 再 `--task return_v4`），再重新训练。

## 许可证

代码用 [Apache-2.0](LICENSE)，`hardware/` 里的打印文件用 [CERN-OHL-W-2.0](hardware/LICENSE)。机械臂网格和夹爪底座模型来自 Seeed 的 [reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm)（CERN-OHL-W-2.0），见 [NOTICE](NOTICE)。这是个人项目，不是 Seeed 官方产品。
