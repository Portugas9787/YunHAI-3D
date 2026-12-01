# 第三方组件

| 组件 | 用途与来源 |
| --- | --- |
| 4DAnyone | 多视角视频生成和动态高斯重建。生成模块固定上游提交，安装时获取源码和所需依赖。[源码及许可证](https://github.com/ant-research/4DAnyone/tree/1b5c707cfe7c7fda19d08f37a10e1c444c3299ef) |
| 模型与身体参数 | 4DAnyone 使用的模型及子组件分别遵循上游条款，包括 SMPL-X 和动作估计所需的资产。模型文件由使用者自行取得。[上游第三方说明](https://github.com/ant-research/4DAnyone/blob/1b5c707cfe7c7fda19d08f37a10e1c444c3299ef/docs/THIRD_PARTY_NOTICES.md) |
| ORB-SLAM3 与 Pangolin | 用于估算相机位姿。`deploy/build-tracker.sh` 获取固定版本并应用兼容补丁。ORB-SLAM3 补丁沿用上游 GPLv3 条款。[随附许可证](services/guide/yunhai_ar/ORB-LICENSE.txt) · [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) · [Pangolin](https://github.com/stevenlovegrove/Pangolin) |
| SegFormer | AR 服务使用 ADE20K 分割模型识别地面和桌面，安装时获取模型。使用前阅读模型卡及所链接的许可。[模型卡](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) |
| Qwen Audio Agent | 浏览器语音功能使用 npm 包 `qwen-audio-agent@2.0.1`，其发行包提供许可证及第三方声明。[上游项目](https://github.com/QwenAudio/qwen-audio-agent) |
| Assistant Agent | 任务服务和网关集成由安装器从公开 V2 提交获取。服务配置和部署入口在本工程维护。[固定提交](https://github.com/max-star-rgb/assistant_agent/tree/a8eeacb5a588d853601c95a3b37b7a5e69bbe410) |
