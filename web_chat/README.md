# LLM Chat Demo
基于 Streamlit + DeepSeek API 实现的网页版大模型对话应用

## ✨ 功能特性
- 流式文本输出，模拟实时打字对话效果
- 内置多角色提示词：通用对话、代码助手、简历优化助手
- 实时 Token 消耗统计，超过阈值自动截断上下文，控制调用成本
- 对话记录持久化存储至 JSON 文件，重启页面不丢失历史对话
- 使用 python-dotenv 管理密钥，敏感配置与代码分离，防止密钥泄露

## 🛠️ 环境依赖
```bash
pip install streamlit python-dotenv tiktoken requests
```


## ⚙️ 配置说明

在项目根目录新建 .env 文件，填入密钥信息：

```env
DEEPSEEK_KEY=DeepSeek API密钥
BASE_URL=https://api.deepseek.com
MODEL_NAME=deepseek-chat
```



## 🚀 启动方式

打开终端，切换到项目目录，执行：

```bash
streamlit run web_chat.py
```
启动成功后，在浏览器访问本地地址 `http://localhost:8501` 即可使用。




## 📁 项目结构

```
LLM_chat_demo/
├── web_chat.py        # 主程序代码
├── README.md          # 项目说明文档
├── .gitignore         # Git 忽略配置
├── .env               # 密钥配置文件（不上传仓库）
└── chat_history.json  # 对话持久化文件（不上传仓库）
```



## ⚠️ 注意事项

1. `.env` 文件存放个人 API 密钥，**禁止上传到 GitHub**，已经在 `.gitignore` 配置忽略
2. `chat_history.json` 程序运行后自动生成，保存对话记录，不上传仓库
3. `__pycache__`、`*.pyc` 是 Python 自动生成的缓存文件，无需提交
4. 本项目用于 AI 应用开发学习，仅作个人练习使用