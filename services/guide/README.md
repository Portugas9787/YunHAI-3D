# 网页与手机导览

同一页面支持桌面与手机浏览器。访客可以输入文字或开启持续语音，打开相机后点击「AR导览」。浏览器发送当前画面，渲染进程跟踪相机并把动态人物合成到场景中。人物可以播放开场动作和配音，随后根据助手语音回复的开始、结束和打断调整动作。桌面把视频并排显示，手机在窄屏上纵向排列。连接手机前请按 [Linux 部署步骤](../../deploy/README.md) 安装服务并生成设备配对码。

| 功能 | 源码 |
| --- | --- |
| 文字及实时语音、业务委派 | [网关入口](src/start.mjs) 装载固定版本的 Assistant Agent 与 Qwen Audio Agent |
| 手机 HTTPS 配对、同源 WebSocket、设备会话核验 | [HTTPS 入口](src/yunhai-ar-lan.mjs) |
| WebUI 集成与 AR 帧转发 | [网页与 WebSocket](src/yunhai-ar-web.mjs) |
| 摄像头、响应式布局、语音与动画联动 | [浏览器控件](yunhai_ar/frontend.js) |
| 位姿、地面与桌面估计、角色放置 | [跟踪](yunhai_ar/tracker.py)、[分割](yunhai_ar/ground.py)、[原生 ORB 接口](yunhai_ar/orb_bridge.cc) |
| 模型加载、GPU 合成、动画时序 | [渲染器](yunhai_ar/renderer.py)、[播放逻辑](yunhai_ar/playback.py)、[服务进程](yunhai_ar/worker.py) |

每个 AR worker 当前服务一路相机。浏览器发送一帧 JPEG、同一裁切区域的 640×360 灰度图及语音播放时序，服务返回带相机位姿的 JPEG。稳定场景中的地面或桌面为放置人物提供参考。效果受纹理、光照、运动和相机高度影响。多个已配对设备共享此个人助手的身份与长期记忆，应只给预期体验者签发设备凭据。

安装器从指定提交读取语音和业务网关集成，并从 npm 安装 WebUI。网页修改绑定到 qwen-audio-agent 2.0.1，启动时核对其资源版本和源码位置。设备令牌与会话通过上游 Gateway 管理。用于匹配 WebUI 版本的源码片段沿用 Qwen Audio Agent 的 Apache-2.0 许可，随附[原许可和声明](notices/qwen-audio-agent/)。ORB-SLAM3 修改补丁的许可文本见 [ORB-LICENSE.txt](yunhai_ar/ORB-LICENSE.txt)。跟踪器在使用方机器上构建。分割模型使用模型卡所链接的 NVIDIA 条款，人物素材由部署者提供。[语音集成源码](https://github.com/max-star-rgb/assistant_agent/tree/a8eeacb5a588d853601c95a3b37b7a5e69bbe410/integrations/qwen_audio_agent) · [Qwen Audio Agent 软件包](https://www.npmjs.com/package/qwen-audio-agent/v/2.0.1) · [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) · [SegFormer 模型卡](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512)
