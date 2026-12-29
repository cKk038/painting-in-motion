# Jetson 部署和录制

## 运行环境

参考设备为 Jetson Orin Nano Super 8GB、Ubuntu 22.04、系统 Python 3.10。设备上使用 MediaPipe 0.10.18、NumPy 1.23.5、OpenCV 4.10.0 和 Pillow 11.1.0。原版 Jetson Nano 的 JetPack、Python 和可用二进制包不同，未做兼容性验证。

先在项目根目录检查现有解释器。Jetson 上优先复用已匹配 JetPack 的包。不要在设备系统环境中混装多个 OpenCV 发行包。缺少依赖时可在单独的虚拟环境安装，ARM64 平台需确认有兼容的轮子。

```bash
/usr/bin/python3 -c "import cv2, numpy, PIL, mediapipe as mp; print(cv2.__version__, mp.solutions.pose)"
ls -l /dev/video* /dev/v4l/by-id/
/usr/bin/python3 app/run.py --check
/usr/bin/python3 app/run.py --device /dev/video0
```

在本机打开 http://127.0.0.1:8767/ 。摄像头使用 V4L2，账户需有设备访问权限。设备号不固定时，优先指定 `/dev/v4l/by-id/` 下的设备链接。状态接口可用 `curl -fsS http://127.0.0.1:8767/status` 查看。没有任何视频节点时需先检查 USB 连接和系统识别情况。

## 启用古画人物

只在已确认模型服务来源和人物授权后执行。将配置复制到私有文件，填入自己的 HTTPS 域名与设备令牌。

```bash
cp -n config/device.example.json config/device.json
chmod 600 config/device.json
# 编辑 config/device.json 后再执行以下命令
python3 tools/style_client.py --health
python3 app/run.py --style-config config/device.json
```

健康检查针对 FLUX.2-klein-4B 的双视图服务。运行时只在点击展开画卷后提交人物图。未传入配置时使用本地抠像。真实配置文件已加入 Git 忽略列表。

## 开机启动

仓库放在 `~/painting-in-motion`。服务模板采用用户级 systemd。全屏窗口要求已登录的 Linux 图形会话、PyGObject、GTK 3 和 WebKit2 4.0。若需要无人值守开机展示，先由设备管理员配置桌面自动登录。后台服务独立于桌面启动需要该用户启用 linger。

以下命令用于新设备。已有同名服务或端口占用时先检查现有配置，勿重复启动。使用虚拟环境时将 `painting.service` 中解释器改为实际路径。全屏脚本使用可导入系统 GTK 的解释器。

```bash
cd ~/painting-in-motion
mkdir -p ~/.config/systemd/user
cp -n deploy/painting*.service ~/.config/systemd/user/
# 可选，已设置远程服务时启用下一行
# cp -n config/painting.env.example config/painting.env
systemctl --user daemon-reload
systemctl --user enable --now painting.service painting-screen.service
systemctl --user status painting.service painting-screen.service
```

默认只启动本地真人模式。启用或修改 `config/painting.env` 后重启后台服务使其生效。WebKit 窗口轮询状态接口，服务就绪后才加载页面。Esc 退出全屏，F11 恢复全屏。

```bash
systemctl --user restart painting.service
journalctl --user -u painting.service -u painting-screen.service -n 60
systemctl --user disable --now painting-screen.service painting.service
```

以上三条分别用于重启、查看日志和停用，按需选用。默认只监听回环地址，避免把相机画面直接开放到局域网。

## Windows 双画面录制

在 OpenSSH 中配置名为 `jetson` 的主机，并提前验证密钥登录。在 Windows 安装带 Tk 的 Python、系统中文字体和 PyAV。

```powershell
ssh -o BatchMode=yes jetson hostname
python -m pip install -r requirements-recording.txt
python tools/course_capture.py
```

录制工具通过 SSH 临时转发读取画卷 JPEG、带骨架的摄像头预览和状态。点击「立即录制」或「开卷时自动录制」，最多录制 45 秒。输出位于 `recordings/`，H.264、1920×1080、无音轨。两路采用最近可用帧，网络延迟会导致时间差。画卷来自渲染接口，不包含浏览器按钮和开卷遮罩。结束后关闭录制窗口以释放转发。
