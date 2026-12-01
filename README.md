# 白模动捕 · White Model MoCap

Blender 插件。从单机位视频提取一人或两人的身体动作，将结果烘焙成可编辑的白模骨骼 Action。视频和姿态识别在本机处理。

A Blender add-on for local, single-camera body motion capture. It turns video into editable Blender Actions on a compatible mannequin rig, with separate tracks for up to two people. The interface is in Chinese. Running this release requires an existing compatible White Model toolkit.

## 校准转身时的正侧背（v0.23.0）

单机位下，背对镜头的人可能被解成斜正面。先找同一段里能看清后脑、衣服正面或肩部轮廓的帧，再按角色 ID 给出朝向。人物眼带和胸条都保留模板原来的材质、形状及位置，转身后由自身遮挡决定是否可见。

在「地面、纵深与朝向校准」的镜头 JSON 中增加 `facing`。帧号从 0 开始。每个区间至少两个键，区间外沿用自动结果。`blend_frames` 是区间两侧与原动作衔接所用的帧数。以下为字段示例。

```json
{
  "schema_version": 1, "source_range": [0, 99],
  "facing": {"P02": [{"blend_frames": 3, "keys": [
    {"frame": 16, "yaw": 75}, {"frame": 25, "yaw": 175},
    {"frame": 32, "yaw": 185}, {"frame": 43, "yaw": 100}
  ]}]}
}
```

`yaw` 单位为度，按模板世界坐标定义。0° 朝 −Y，+90° 朝 +X，180° 朝 +Y。使用斜机位时，须结合人物到实际相机的方向标注。对超过半圈或中途换向的动作，用可见中间帧说明经过哪一侧。出片后在相同机位复核眼、胸标识的可见范围、承重脚与举手所在的画面一侧。

若原始检测在转身时丢了举起的手或折叠的腿，可在同一文件的 `limbs` 中按角色 ID 添加少量局部观测。每条轨道指定一个肢体（如 `arm.L`），以及机位的 `camera_yaw`、`camera_down`（度）、`pixels_per_unit`（该人物处每个世界单位的近似原片像素数）。关键帧 `points` 按近端关节、中间关节、末端关节填写原片像素坐标，画面左上角为原点。单机位看不出的纵深要结合邻帧判断，并在复核记录中保留这个假设。此引导在原模板骨长和肘膝活动范围内起效。

例如，下面的左臂轨道用肩、肘、腕三个点校准抬手。每个键都要给出 `depth_signs`。两个符号依次描述肩到肘、肘到腕的方向，+1 表示远离相机，−1 表示靠近相机。若模型肩位与原片有偏移，可用 `projected_root` 填入同帧白模肩关节在同尺寸画面里的投影，以优先对齐腕的位置。腿部对应髋、膝、踝。`fade_in` 和 `fade_out` 的单位为源帧，范围分别位于首个键之前和最后一个键之后。

```json
{
  "schema_version": 1, "source_range": [0, 99],
  "limbs": {"P02": [{
    "chain": "arm.L", "camera_yaw": 25, "camera_down": 6,
    "pixels_per_unit": 92, "fade_in": 3, "fade_out": 3,
    "keys": [
      {"frame": 23, "points": [[519, 204], [497, 193], [491, 176]], "depth_signs": [1, -1]},
      {"frame": 27, "points": [[521, 199], [486, 187], [499, 165]], "depth_signs": [1, -1]}
    ]
  }]}
}
```

## 地面支撑与人物前后关系（v0.22.0）

双人逐人捕捉可使用一个镜头校准文件。先从原片确定地面、承重部位，记录能看出前后顺序的遮挡帧。在 Blender 的镜头校准文件栏选择文件，后台命令可使用 `--stage-guide stage.json`。可单独设置 `ground` 或 `depth`。

以下 0–149 源帧示例中，P1 始终至少有一脚着地。P2 从蹲姿过渡到坐地，第 140 帧起由臀部支撑。模板把足端包含在小腿网格内，用 `shin.L`、`shin.R` 指定两侧足端。两者同时列出时，以下沿较低的一侧作为支撑，另一脚可以抬起。给没有确认支撑的角色或区间留空，镜头内的离地位移会随原动作保留并接受地面穿入检查。

```json
{
  "schema_version": 1,
  "source_range": [0, 149],
  "ground": {"height": 0.0, "supports": {
    "P1": [{"frames": [0, 149], "parts": ["shin.L", "shin.R"]}],
    "P2": [{"frames": [0, 139], "parts": ["shin.L", "shin.R"]},
           {"frames": [140, 149], "parts": ["seat"], "approach": 20}]
  }},
  "depth": {"front": "P1", "clearance": 0.015}
}
```

`height` 为 Blender 世界 Z 高度。插件生成可编辑的灰色地面，在人物报告的 `stage_calibration` 记录地面对象、支撑误差与纵深校准。复核时让地面和阴影在镜头内可见，比较脚底、座面与人物落点。地面校准还会检查同一人物非相邻部件的表面相交，结果保存在 `pair_surface_review.non_adjacent_surfaces`。

`depth.front` 指靠近模板正视机位（从 −Y 看向 +Y）的人物。插件按两人姿态的网格投影计算整段固定的纵深偏移。若人物在镜头内确实交换前后位置，应分段校准。精确的手部接触与道具需结合拍摄机位另行对照。

## 遮挡段的人工姿态校正（v0.20.0）

翻滚时，单目动捕可能同时丢失髋、膝和踝。看得出某个膝盖抬起时，可以在同模板的参考工程里摆好转折帧，再将这些姿态写进单人动捕动作。动作报告保留自动检测记录。引导覆盖的帧另行记录，供逐帧复核。这项功能需要人工参考姿态。

1. 在参考工程中使用相同角色 ID 和同一套已校准的骨架。按源片帧号选择需要校正的区间。源片第 0 帧对应 Blender 第 1 帧。
2. 用 Blender 从参考工程导出引导文件。例如以下命令保存源片第 36、40、44、49、53 帧的姿态。安装包解压后也可找到同名导出脚本。

   ```powershell
   blender -b --factory-startup --disable-autoexec '.\reference.blend' --python-exit-code 1 --python '.\blender_addons\white_model_mocap\export_pose_guide.py' -- --rig P01_rig --source '.\input.mp4' --frames '36,40,44,49,53' --output '.\roll-guide.json'
   ```

3. 运行下方单人捕捉命令时增加 `--pose-guide '.\roll-guide.json'`。校正区间的首尾取决于导出的第一帧和最后一帧。将首尾姿态与邻近动捕帧对齐，再检查接触、关节和进出区间时的连续性。遮挡部位的单目深度及家具接触仍需在成片机位复核。

## 横卧识别与非方形像素输入（v0.19.0）

单人在画面中横卧时，框出首帧的肩和髋，在面板的“目标姿态”选择头部位于画面左侧或右侧。自动模式也会在较宽的单人躯干框中试探朝向。插件旋转局部画面进行重检，再将图像点和三维点转回原坐标。不确定身份的帧记录为缺失。即使跟对人物，遮挡和极端透视仍可能导致髋、膝等关节错位。

命令行通过 `--subject-region` 指定该人物的首帧躯干范围，使用 `--capture-orientation head_left` 或 `head_right` 选择方向，省略时为 `auto`。双人同捕沿用各自的首帧框；一个人站立、另一个人横卧时，可针对横卧者单独定向捕捉。

横卧、倾斜或倒置时，插件用连续帧的肩、髋和二维投影核对躯干方向。证据一致才采用倾斜姿态。腿被遮住时，插件在这些帧暂停直立步态补全，并在角色诊断的 `posture_handling` 中列出需要复核的源帧。单目深度和人物与家具的实际接触仍需在制作工程中用原片校准。

插件可直接分析带有有效像素宽高比的恒定帧率视频。检测器按显示比例读取画面，诊断中分别记录原始尺寸 `source_size` 和分析尺寸 `analysis_size`。角色范围继续按画面宽高的百分比填写。多人项目可使用 `additional` 给第五位及以后的角色分配紫色，各人保有自己的骨架和动作。

## 示例 · Demos

打开[同步对照播放器](https://zkkkkkkkkk88.github.io/white-model-mocap/)，左边是参考视频，右边是白模。

| 片段 | 白模输出 | 参考片 | 版本 |
| --- | --- | --- | --- |
| 双人舞蹈，5 秒 | [查看白模](docs/duo-mocap.mp4) | [RGB MoCap · Character retargeting](https://github.com/toyxyz/toyxyz_RGBMocap/blob/237e1f3b51d4d2add4f3654f49259e0afc70522e/docs/samples/character-retargeting.mp4) 的 2–7 秒 | v0.18 测试，局部重检、骨盆位置和两人交错时的纵深经过调整 |
| 单人舞蹈，5 秒 | [查看白模](docs/solo-mocap.mp4) | [RGB MoCap · Motion capture](https://github.com/toyxyz/toyxyz_RGBMocap/blob/237e1f3b51d4d2add4f3654f49259e0afc70522e/docs/samples/motion-capture.mp4) 的 6–11 秒 | v0.13 测试，约 3.1 秒的右膝朝向有待复核 |

下载上游参考片后，可用[对照命令](examples/README.md)生成同步的左右对比。上游真人素材的再发布许可尚未确认，本仓库中的视频为白模画面。

## 安装

1. 从 [GitHub 最新发布](https://github.com/zkkkkkkkkk88/white-model-mocap/releases/latest) 下载 `white_model_mocap.zip`。运行需要现有的兼容白模复刻工具包，包含 `scripts/`、已校准的 `assets/rig_library/` 和其清单要求的原始模板。
2. 使用 Blender **5.1.2**。现有白模骨架库校验此版本及工具包内相关文件的指纹。将 [FFmpeg 中的 `ffprobe`](https://ffmpeg.org/download.html) 加入 `PATH`，在启动 Blender 前运行 `ffprobe -version` 确认可用。
3. 用 Python 3.13 建立虚拟环境，安装 MediaPipe。MediaPipe 会安装 OpenCV 和 NumPy。模型在 [Google Pose Landmarker 官方页面](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker#models)选择 **Pose Landmarker (Full)**，保存为 `pose_landmarker_full.task`。

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install mediapipe==0.10.33
   ```

4. 在 Blender 打开 **编辑 → 偏好设置 → 插件 → 从磁盘安装**，选 `white_model_mocap.zip` 并启用「白模动捕」。在插件偏好设置中填写「白模工具包」（现有工具包的根目录）、「Python 可执行文件」（虚拟环境中的 `python.exe`）和「姿态模型」。通过虚拟环境安装依赖时，「本地依赖目录」留空。
5. 在 3D 视图按 `N`，打开「白模动捕」，选择源视频和起止帧。首帧编号为 0，起止帧均包含。确认后点击捕捉，在 Blender 时间轴和动作编辑器中检查结果。

## 捕捉两个人

启用「双人捕捉」，为两人分别设置 ID 和配色。v0.21 默认按人裁切画面，两人各用一个检测器，生成两套可独立编辑的骨架和动作。

- 只标首帧时，选择能看到两人躯干的画面作为起点，在面板分别框住肩和髋。边界按左、上、右、下填写，画面左上为 0%，右下为 100%。之后插件自动更新两个人的范围。面板里也可以切回「全画面同捕」。
- 两人接近、交错或移位很快时，可以在少数关键帧分别框住每人的整个身体。在「移动人物框」中选取对应的 JSON 文件。插件在相邻框之间线性过渡，区间外沿用最近的框。每人仅给一个全身框时，该框固定在原画面上。人物框只指定识别区域，关节动作仍由视频识别。
- 在画面中观察到足够的双人髋部位置时，插件把相对水平和垂直位移写到骨架物体上。输出保留模板纵深，原片运镜也会体现在轨迹中。实际地面高度、人物交错时谁在前，以及手脚接触点需在制作机位里核对。诊断文本的 `subject_tracking` 记录识别范围与缺帧，`pair_layout` 记录位移依据和缺口。

使用带有 `scripts/collision_scan.py` 的配套工具包时，逐人模式还会在烘焙后逐帧检查两个角色的网格表面。`pair_surface_review` 列出相交的源帧区间、涉及的部件及帧数。看着有重叠的两个角色可能实际一前一后，诊断使用 Blender 世界坐标。完全包入或共面的部件可能漏报。地面、家具、同一人物内部以及相邻采样帧之间的相交需另行检查。

双人坐下、抬腿时，如果连续数帧都看清髋和膝，逐人模式会保留观察到的大腿方向。脚踝较弱的区间在角色诊断中记为 `observed_thigh_uncertain_distal_chain`，方便对着原片复核小腿与脚。

用动捕的 Python 环境运行以下命令标框。每帧先框角色 P01，再框 P02，按 Enter 确认。源帧从 0 编号。

```powershell
.\.venv\Scripts\python.exe '.\blender_addons\white_model_mocap\annotate_regions.py' --source '.\input.mp4' --frames '0,25,50,75,100,125,149' --identities P01 P02 --output '.\actors.json'
```

命令行双人捕捉时增加 `--second-identity P02 --second-role secondary --region-tracks '.\actors.json'` 即可。文件使用 `schema_version: 1`，每个角色的 `keys` 按源帧递增，可用不同的帧号。以下示例在两人位置稳定时固定每个人的范围。

```json
{"schema_version": 1, "subjects": [
  {"identity": "P01", "keys": [{"frame": 0, "box": [0.08, 0.12, 0.48, 0.93]}]},
  {"identity": "P02", "keys": [{"frame": 0, "box": [0.51, 0.10, 0.90, 0.91]}]}
]}
```

单人模式还支持锁定指定人物、后视方向关键帧、低位持物和固定支撑手。长时间遮挡、两个人交叠、画外腿部动作以及手和物体的精确接触需要结合源片复核。当前输出为身体骨骼，面部表情和手指关节超出捕捉范围。

## 后台运行

从本仓库的根目录运行。将工具包、解释器、权重、视频和输出位置替换为本机路径，输出 `.blend` 使用新文件名。

```powershell
blender --background --factory-startup --disable-autoexec --python-exit-code 1 `
  --python '.\blender_addons\white_model_mocap\cli.py' -- `
  --toolkit 'C:\path\to\white-model-toolkit' --source '.\input.mp4' `
  --first 0 --last 149 --identity P01 --role primary `
  --python '.\.venv\Scripts\python.exe' --model '.\pose_landmarker_full.task' `
  --sync-timeline --output '.\capture.blend'
```

双人模式补充 `--subject-region '0.10,0.20,0.40,0.70' --second-identity P02 --second-role secondary --second-subject-region '0.55,0.20,0.85,0.70'`。CLI 的框坐标使用 0 至 1。

## 许可

插件源码采用 [GPL-3.0-or-later](LICENSE)。MediaPipe、模型权重和 FFmpeg 从各自项目获取，适用各自许可。视频出处见示例部分。
