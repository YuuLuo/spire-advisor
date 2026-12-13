# SpireAdvisor Cloud 中文部署指南

基于上游 v1.8.0，保留 MIT 许可证及原版独立本地推理模式。云端使用 CPU PyTorch、TLS 二进制协议、独立用户令牌、每会话状态和共享模型缓存。管理后台使用 FastAPI、SQLite 和轻量静态页面。

## 华为云原生构建

在 ECS 独立源码目录 `/opt/spire-advisor` 操作，数据放在 `/opt/spire-advisor-data`。先运行 `python3 scripts/cloud_preflight.py`，只有资源、磁盘及端口检查通过后才构建。复制 `.env.cloud.example` 为数据目录的 `cloud.env`，配置域名、绑定地址、容器内存及默认模型。使用 `scripts/cloud_fetch_models.py` 下载官方模型、生成 SHA-256 清单；详细参数见 [英文部署参考](cloud-mvp.md)。

将覆盖推理和管理域名的 TLS 证书、私钥、玩家令牌摘要映射 `accounts.json` 和独立管理员摘要 `admin.sha256` 放入 secrets 目录。不得提交令牌、私钥和模型权重。服务使用 UID 10001，按最小权限授予读写。默认绑定回环地址；公网开放前验证安全组、防火墙和证书。HAProxy 按 TLS SNI 将 7091 流量转发到内部推理或管理监听器。

在 ECS 上执行 `docker compose --env-file /opt/spire-advisor-data/cloud.env -f compose.cloud.yml config`，再使用相同参数执行 `build`、`up -d`、`ps`。升级前备份数据目录并记录旧提交；回退时检出已验证提交并原生重新构建。低内存机器可使用单模型缓存，先卸载再加载；不同角色并发连接可能需要等待。

## 客户端

导入开发版 ZIP，打开 F11 推理连接配置，选择 Cloud，填写证书对应 IP 或域名、7091 和玩家访问令牌，测试连接并保存，连接设置实时生效。自签名证书可通过可信渠道取得的公钥指纹验证，见 [IP 配置](cloud-ip.md)。Local 模式继续使用上游本地服务。旧版无 TLS 客户端仅可在显式配置的私网/VPN 地址使用可选 `compose.legacy.yml`，不得直接暴露公网。v0.113.1 实际游戏兼容性尚未验收。

## 管理后台

打开管理域名的 HTTPS 7091，使用独立管理员令牌。可查看状态、延迟、缓存和审计记录，管理用户、额度、会话，下载官方模型及校验上传权重。默认模型和被使用的模型不可删除。全局设置通过环境文件修改并重启服务。模型清单、SQLite 及权重跨容器重启保留。
