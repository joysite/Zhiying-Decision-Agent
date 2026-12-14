# 智营决策（Zhiying Decision Agent）

## 1. 项目简介

智营决策是面向企业经营分析场景的智能决策 Agent。
系统使用 Huawei Cloud MaaS 的 GLM-5.3 模型，
通过 MCP 协议连接 DataPilot 和 KnowledgeFlow，
实现经营数据分析与知识检索协同。

## 2. 系统架构

```text
用户
 |
 v
Zhiying Decision Agent
 |
 +---- Huawei MaaS / GLM-5.3
 |
 +---- Tool Registry / Dispatcher
         |
         +---- DataPilot MCP（6 个工具）
         |
         +---- KnowledgeFlow MCP（2 个工具）


Agent 启动时动态发现两个 MCP Runtime 的工具，
使用 Function Calling 选择工具，
通过 JSON Schema 校验参数并执行调用。
## 3. 核心能力
- 双 MCP Runtime 直连与工具动态发现
- OpenAI-compatible Function Calling
- 工具注册、参数校验与分发
- 多轮工具调用和调用次数限制
- 结构化工具结果与错误结果处理
- MaaS 模型调用
- APIG V11 签名及 Runtime Metadata 凭证支持
## 4. 环境要求
- Python 3.12
- Huawei Cloud MaaS API 访问权限
- DataPilot MCP Runtime
- KnowledgeFlow MCP Runtime
## 5. 安装
建议使用独立 Conda 环境：
conda create -n zhiying python=3.12 -y
conda activate zhiying
python -m pip install -r requirements.txt


创建本地环境配置：
cp .env.example .env
chmod 600 .env


编辑 .env，填写以下必要配置：
- ZHIYING_MAAS_API_KEY
- ZHIYING_DATAPILOT_MCP_URL
- ZHIYING_DATAPILOT_MCP_API_KEY
- ZHIYING_KNOWLEDGEFLOW_MCP_URL
- ZHIYING_KNOWLEDGEFLOW_MCP_API_KEY
两个 MCP Runtime 地址均要求 HTTPS。

默认模型为 glm-5.3，
默认 KnowledgeFlow 知识库 ID 为 4。
## 6. 启动
在项目根目录执行：
python scripts/run_agent.py


输入多行问题后，单独输入 END 提交。
输入 exit 或 quit 退出。
## 7. 测试
运行项目单元测试：
python -m unittest discover -s tests -v


当前提交副本在 Python 3.12.16 环境中，
79 项单元测试全部通过。

scripts/test_maas_*.py 等脚本属于远程集成测试，
需要配置 MaaS 和 MCP 服务后再运行。
## 8. 安全说明
- 不提交 .env 和真实凭证。
- MCP Runtime 使用 HTTPS 和 Bearer API Key。
- 工具参数经过 JSON Schema 校验。
- 日志不记录工具参数、工具结果或认证凭证。
- APIG SDK 必要运行源码及许可证保留在 third_party/。
## 9. 部署与验收边界
当前双 MCP 协同方案采用独立 Agent Runtime
分别直连 DataPilot 和 KnowledgeFlow MCP Runtime。

项目保留 Gateway MCP 客户端及 APIG V11 签名代码，
但 Gateway 对两个 MCP Runtime 的完整工具发现与转发
尚未完成验收，不应描述为已完成的聚合能力。

自动化单元测试通过不等同于完整远程联合诊断成功。
应区分工具调用成功、模型最终回答完成和业务诊断完成。
## 10. 依赖
Python 直接依赖及版本见 requirements.txt。

## License

The Zhiying Decision Agent project is licensed under the MIT License. See [LICENSE](LICENSE). Third-party components retain their respective licenses; see `third_party/`.
