# MCP 速记（读完官方 Intro + Architecture 两页后的整理）

> 依据：modelcontextprotocol.io 的 “What is the Model Context Protocol (MCP)?” 与 “Architecture overview” 两页。

## 一句话定义

MCP（Model Context Protocol，模型上下文协议）是一个**开源标准**，用来把 AI 应用接到外部系统（数据源、工具、工作流）上。官方原话的比喻：**它是 AI 应用的 USB-C 接口**——USB-C 用统一标准连接各种外设，MCP 用统一标准连接 AI 应用和外部数据 / 工具。

## 它到底解决什么问题

没有 MCP 时，N 个 AI 应用要接 M 个工具，就得写 N×M 套对接代码，每家的接口、鉴权、返回格式都不一样。有了 MCP，工具方按协议实现一个 Server，AI 应用实现一个 Client，就变成 **N+M**。所以面试可以这样答：

> MCP 是模型和外部工具 / 数据之间的标准协议，解决各家工具接口不统一、每接一个工具都要重写一遍适配层的问题。

## 架构：三个角色

| 角色 | 说明 |
| --- | --- |
| **MCP Host** | AI 应用本体（Claude Desktop、VS Code、Cursor…），负责协调和管理多个 client |
| **MCP Client** | Host 内部为**每个 server 建一个**的连接对象，保持一对一连接 |
| **MCP Server** | 真正提供上下文 / 工具的程序，可本地也可远程 |

关键点：**Host : Client : Server = 1 : N : N**，一个 host 连 4 个 server 就有 4 个 client。

## 两层协议

1. **数据层（Data layer）**：基于 **JSON-RPC 2.0**，定义生命周期（初始化、能力协商、关闭）、原语（tools / resources / prompts）、通知。
2. **传输层（Transport layer）**：定义消息怎么传。
   - **stdio**：本机进程间标准输入输出，零网络开销，一般一个 server 服务一个 client；
   - **Streamable HTTP**：HTTP POST（可选 SSE 做流式），支持远程、多客户端，鉴权推荐 OAuth。

## 原语（Primitives）——最该记住的部分

**Server 提供给 Client 的三大原语：**

| 原语 | 是什么 | 例子 | 方法 |
| --- | --- | --- | --- |
| **Tools** | 可执行函数，模型能主动调用去「做事」 | 查数据库、发请求、读写文件 | `tools/list`、`tools/call` |
| **Resources** | 只读的上下文数据，供模型「看」 | 文件内容、数据库表结构、API 响应 | `resources/list`、`resources/read` |
| **Prompts** | 可复用的提示词模板 | system prompt、few-shot 示例 | `prompts/list`、`prompts/get` |

**Client 提供给 Server 的原语**（让 server 能反向请求 host）：

- **Sampling**：server 请 host 用自己的模型生成内容（`sampling/createMessage`），这样 server 不用内置模型 SDK，保持模型无关；
- **Elicitation**：server 请 host 向用户追问信息或确认操作（`elicitation/create`）；
- **Logging**：server 往 client 发日志。

另外还有**通知**（如 `notifications/tools/list_changed`，工具列表变了主动推给 client），以及实验性的 **Tasks**（长任务的可恢复执行与状态查询）。

## 一次完整交互（背这三步）

```
① initialize：client 与 server 交换协议版本、clientInfo/serverInfo、能力（capabilities）
② tools/list：client 拉取可用工具，每个工具带 name / description / inputSchema(JSON Schema)
③ tools/call：模型决定调用后，client 带上 name + arguments 发给 server，server 返回 content 数组
```

模型看到的工具描述，本质就是把 ② 的 `inputSchema` 转成 OpenAI 的 `tools` 参数——所以 MCP 和 Function Calling **不是竞争关系而是互补**：Function Calling 负责「模型决定调用什么」，MCP 负责「工具从哪来、怎么发现、怎么统一接入」。

## 一句话对照本项目

本项目的 `app/tools.py` 是**手写 Function Calling**：工具描述写死在 `TOOL_SPECS`，执行靠 `run_tool` 的 if-else。如果换成 MCP，就是把这 3 个工具做成一个 MCP Server，client 通过 `tools/list` 动态发现——**新增工具不用改主程序**，这就是 MCP 的工程价值。
