# 人在画中游 · Painting in Motion

**原地踏步，走进《清明上河图》。** 抬手，画中人跟着挥臂。沿主街前行，路人会让开，近处的树枝和挑担会遮住人物。

*An interactive Chinese handscroll. Step in place to walk through the market and raise your arms to move your painted character.*

[快速体验](#快速体验)　·　[系统架构](#系统架构)　·　[全部影像](docs/gallery.md)　·　[Jetson 部署](docs/deployment.md)　·　[代码导览](#代码导览)

[![课程实录，左侧为画卷，右侧为参与者抬臂时的摄像头骨架预览](docs/media/31-capture-09s.jpg)](docs/media/31-capture-09s.jpg)

**现场实录**　左侧是实时合成的画卷，右侧是摄像头识别的骨架。[放大查看踏步画面](docs/media/35-capture-39s.jpg) · [查看同一段录像中的六个时刻](docs/gallery.md#真人与画中动作)

## 开卷入画

| ① 全身入镜 | ② 展开画卷 | ③ 走入街市 |
| :---: | :---: | :---: |
| ![开卷首页](docs/media/01-scroll-cover.jpg) | ![画轴展开](docs/media/02-scroll-opening.jpg) | ![装裱后的街市](docs/media/03-street-view.jpg) |
| 面向镜头，双臂自然张开 | 点击开卷，等待人物生成 | 侧身踏步，停步即停 |

启用古画生成时，画卷会在生成过程中逐步展开。系统确认画中已出现本次生成的角色后，再完成开卷。只想体验街市漫游时，用键盘即可，详见[快速体验](#快速体验)。

## 街市里的细节

![清明上河图街市动画，行人、马匹和车队沿街移动](docs/media/25-street-traffic.webp)

| 看哪里 | 如何实现 |
| --- | --- |
| [迎面而来的路人](docs/media/24-pedestrian-yield.webp) | 路人根据角色位置调整步行路线，给主路留出空间。 |
| [马蹄落地的一瞬](docs/media/26-horse-gait.webp) | 四条腿按不同相位交替支撑和摆动，车身跟随马匹前进。 |
| [树枝与挑担之间](docs/media/07-occlusion-detail.png) | 先按脚底位置排列远近，再沿物体轮廓遮挡，保留枝条间的空隙。 |

## 系统架构

[![Jetson 本地处理摄像头、姿态、动作和画卷合成，远程服务按需生成正面与侧面人物图](docs/architecture.svg)](docs/architecture.svg)

**持续在本地运行**　Jetson 分别采集视频、推理姿态和渲染画面。肩、肘、腕的位置驱动手臂，踏步方向和节奏控制角色沿主路移动。合成后的画面由本地浏览器或全屏 WebKit 窗口展示。

**按需调用远程模型**　每次开卷只提交一张人物抠像，取回[正面](docs/media/22-portrait-front.png)和[侧面](docs/media/23-portrait-side.png)两张图。后续动作由本地骨架驱动。未配置远程服务时，可直接用真人抠像互动。

[放大架构图](docs/architecture.svg) · [线程与接口说明](docs/system.md) · [部署与录制指南](docs/deployment.md)

## 快速体验

使用 **Python 3.10 或 3.11**，在仓库根目录执行以下命令。键盘模式自带底画、道路标注和演示角色，无需摄像头或远程模型。

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell 请用 .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app/run.py --check
python app/run.py --demo
```

打开 [本地画卷](http://127.0.0.1:8767/)，按住左右方向键移动，按 F 进入全屏。空格留影，图片写入 `app/photos/`。Linux 建议安装 Noto CJK 字体。

| 模式 | 入口 | 需要的设备或配置 |
| --- | --- | --- |
| 键盘体验 | `python app/run.py --demo` | 基础依赖 |
| 真人抠像 | `python app/run.py --device /dev/video0` | Linux、V4L2、MediaPipe |
| 古画入场 | `python app/run.py --style-config config/device.json` | 摄像头、可访问的双视图服务及令牌 |
| Windows 双画面录制 | `python tools/course_capture.py` | SSH、运行中的 Jetson、PyAV |

同一端口只启动一个实例。摄像头模式需另装 `requirements-camera.txt` 中的依赖，Jetson 的安装注意事项见[部署指南](docs/deployment.md)。

页面设置可以显示骨架预览或切换控制模式。USB 摄像头断开时，后台服务会自动尝试重连。

## 代码导览

| 路径 | 作用 |
| --- | --- |
| [app/run.py](app/run.py) · [app/web](app/web) | 采集、推理、渲染线程与回环 HTTP 服务，画卷页面及标注界面 |
| [live_person.py](app/live_person.py) · [gait_v3.py](app/gait_v3.py) | 入场分割、肩肘腕跟踪、踏步节奏与方向 |
| [nano_style.py](app/nano_style.py) | 上传单张人物图、异步取回双视图、重建手臂和步行动画 |
| [core.py](app/core.py) · [npc.py](app/npc.py) · [pedestrians.py](app/pedestrians.py) · [street_cast.py](app/street_cast.py) | 道路、脚底可达范围、街上人物轮廓、步态和避让 |
| [carriage.py](app/carriage.py) · [occlusion.py](app/occlusion.py) | 马匹步态、车马联动、轮廓遮挡和深度排序 |
| [mount.py](app/mount.py) · [effects.py](app/effects.py) · [visuals.py](app/visuals.py) | 画卷装裱、题字、局部微动、脚下阴影和转身 |
| [assets](app/assets) · [annotations.json](app/annotations.json) | 画卷局部、静态遮挡图层、演示人设和道路标注 |
| [deploy](deploy) · [tools](tools) · [tests](tests) | 桌面全屏与用户服务、录制与模型客户端、离线测试 |

参阅[系统设计和接口](docs/system.md)了解数据流、模型协议、场景制作及限制。仓库包含风格迁移客户端，远端推理服务、训练代码与模型权重由独立项目维护。

## 本地验证

```bash
python app/run.py --check
PYTHONPATH=app python -m unittest discover -s tests
python -m pip install ruff==0.17.8
ruff check .
ruff format --check .
```

PowerShell 先执行 `$env:PYTHONPATH="app"`，再执行 `python -m unittest discover -s tests`。离线测试使用模拟摄像头和模拟服务，实际 USB 热插拔、远端出图和桌面自启动需要单独实机验证。

## 数据与素材

底画为《清明上河图》局部。角色素材、画卷数字图像和模型输出的再分发须遵守各自来源的授权条件。涉及真人时，请在采集、外发和公开展示前征得本人同意。请勿将设备配置、留影或原始录像提交到仓库。
