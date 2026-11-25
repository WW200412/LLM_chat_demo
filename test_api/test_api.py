import os
import json
import tiktoken
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_KEY"),
    base_url="https://api.deepseek.com"
)
MAX_TOKEN_LIMIT = 4096
HISTORY_FILE = "chat_history.json"


def count_tokens(messages, enc):
    total = 0
    for msg in messages:
        total += len(enc.encode(msg["content"]))
    return total


def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return [{"role": "system", "content": "You are a helpful assistant."}]


def save_history(data):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    enc = tiktoken.get_encoding("cl100k_base")
    full_msg = load_history()
    print("✅ 已加载历史对话")
    print("💡 输入 exit 保存并退出，输入 clear 清空全部对话")

    while True:
        user_input = input("input your question: ")
        input_stripped = user_input.strip()

        if input_stripped == "exit":
            save_history(full_msg)
            print("✅ 对话已保存，程序退出")
            break

        if input_stripped == "clear":
            full_msg = [{"role": "system", "content": "You are a helpful assistant."}]
            save_history(full_msg)
            print("✅ 全部历史对话已清空\n")
            continue

        full_msg.append({"role": "user", "content": user_input})
        send_msg = full_msg.copy()

        while count_tokens(send_msg, enc) > MAX_TOKEN_LIMIT and len(send_msg) > 1:
            send_msg.pop(1)
            print("[warning] exceed token limit, remove old message for api")

        try:
            stream = client.chat.completions.create(
                model="deepseek-chat",
                messages=send_msg,
                stream=True
            )
            print("AI: ", end="", flush=True)
            reply = ""
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    txt = chunk.choices[0].delta.content
                    print(txt, end="", flush=True)
                    reply += txt
            full_msg.append({"role": "assistant", "content": reply})
            total = count_tokens(send_msg, enc)
            print(f"\ntotal tokens: {total}\n")

        except Exception as e:
            print(f"\nerror: {e}\n")
            full_msg.pop()


if __name__ == "__main__":
    main()
