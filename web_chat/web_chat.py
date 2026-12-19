import streamlit as st
import os
import json
from datetime import datetime
from dotenv import load_dotenv
import tiktoken
import requests

load_dotenv(override=True)
API_KEY = os.getenv("DEEPSEEK_KEY")
BASE_URL = os.getenv("BASE_URL")
MODEL_NAME = os.getenv("MODEL_NAME")

MAX_TOKEN = 2000
HISTORY_FILE = "chat_history.json"

def count_tokens(text):
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))

def count_msg_tokens(msg_list):
    total = 0
    for msg in msg_list:
        total += count_tokens(msg["content"])
    return total

def truncate_history(history):
    total = 0
    new_history = []
    for msg in reversed(history):
        cnt = count_tokens(msg["content"])
        if total + cnt > MAX_TOKEN:
            break
        new_history.insert(0, msg)
        total += cnt
    return new_history

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_history(data):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def stream_chat(messages):
    if not API_KEY:
        yield "❌ 未读取到 DEEPSEEK_KEY，请检查 web_chat/.env 配置。"
        return
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": True
    }
    try:
        resp = requests.post(
            f"{BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            stream=True,
            timeout=(10, 120)
        )
    except requests.exceptions.Timeout:
        yield "❌ 请求超时，请检查网络或稍后重试。"
        return

    if resp.status_code != 200:
        yield f"❌ 接口调用失败（HTTP {resp.status_code}）：{resp.text[:300]}"
        return

    for line in resp.iter_lines():
        if not line:
            continue
        line = line.decode("utf-8").replace("data: ", "")
        if line == "[DONE]":
            break
        try:
            chunk = json.loads(line)
            delta = chunk["choices"][0]["delta"].get("content", "")
            yield delta
        except Exception:
            continue

st.set_page_config(page_title="LLM Chat Demo", layout="wide")
st.title("LLM Chat Demo")

role_prompt = {
    "通用对话": "",
    "代码助手": "你是专业Python开发助手，回答简洁，给可直接运行代码。",
    "简历优化助手": "你是求职简历优化顾问，帮用户润色项目经历、提炼亮点。"
}
select_role = st.sidebar.selectbox("选择角色", list(role_prompt.keys()))

if "msg_list" not in st.session_state:
    st.session_state.msg_list = load_history()

current_token = count_msg_tokens(st.session_state.msg_list)
st.sidebar.metric("当前对话Token", current_token)
st.sidebar.metric("Token上限", MAX_TOKEN)

if st.sidebar.button("清空对话"):
    st.session_state.msg_list = []
    save_history([])
    st.rerun()

for msg in st.session_state.msg_list:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("请输入消息...")
if user_input:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    weekday = "一二三四五六日"[datetime.now().weekday()]
    time_ctx = (
        f"当前真实时间是 {now}，星期{weekday}（北京时间 UTC+8）。"
        "用户询问时间、日期、星期等问题时，请直接以此为准回答，不要说无法获取实时时间。"
    )
    sys_msg = (role_prompt[select_role] + "\n" + time_ctx).strip()
    temp_msg = [{"role": "system", "content": sys_msg}]
    temp_msg.extend(st.session_state.msg_list)
    temp_msg.append({"role": "user", "content": user_input})
    temp_msg = truncate_history(temp_msg)

    st.chat_message("user").write(user_input)
    st.session_state.msg_list.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        area = st.empty()
        full_resp = ""
        for seg in stream_chat(temp_msg):
            full_resp += seg
            area.write(full_resp)
    st.session_state.msg_list.append({"role": "assistant", "content": full_resp})
    save_history(st.session_state.msg_list)
    st.rerun()
