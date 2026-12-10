import json
import os
from http.server import BaseHTTPRequestHandler
import requests

BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
GEMINI_KEY = os.environ.get("GEMINI_KEY", "").strip()

MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-neon",
]

SYSTEM_PROMPT = (
    "Отвечай простым текстом без форматирования: без звёздочек, решёток, "
    "знаков доллара, LaTeX и Markdown. Будь кратким и понятным."
)


def extract_text(data):
    parts = data["candidates"][0]["content"]["parts"]
    visible = [p["text"] for p in parts if "text" in p and not p.get("thought")]
    if visible:
        return "\n".join(visible).strip()
    any_text = [p["text"] for p in parts if "text" in p]
    return "\n".join(any_text).strip()


def discover_models(headers):
    try:
        r = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers=headers,
            timeout=15,
        ).json()
        found = []
        for m in r.get("models", []):
            if "generateContent" in m.get("supportedGenerationMethods", []):
                name = m["name"].replace("models/", "")
                if name not in MODELS and "embedding" not in name and "tts" not in name:
                    found.append(name)
        return found[:5]
    except Exception:
        return []


def gemini(text):
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {"maxOutputTokens": 1024},
    }
    headers = {"x-goog-api-key": GEMINI_KEY}
    errors = []

    def try_models(model_list):
        for model in model_list:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            try:
                r = requests.post(url, json=body, headers=headers, timeout=25)
                data = r.json()
                if "error" in data:
                    errors.append(f"{model}: {data['error'].get('message', data['error'])}")
                    continue
                return extract_text(data)
            except Exception as e:
                errors.append(f"{model}: {e}")
        return None

    ans = try_models(MODELS)
    if ans:
        return ans

    extra = discover_models(headers)
    if extra:
        ans = try_models(extra)
        if ans:
            return ans

    raise RuntimeError(" | ".join(errors) or "Нет доступных моделей")


def send(chat_id, text):
    if not text:
        text = "Пустой ответ."
    requests.post(
        f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
        json={"chat_id": chat_id, "text": text[:4000]},
        timeout=15,
    )


class handler(BaseHTTPRequestHandler):
    def _reply(self, code, payload, content_type="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.end_headers()
        if isinstance(payload, (dict, list)):
            payload = json.dumps(payload, ensure_ascii=False, indent=2)
        self.wfile.write(payload.encode("utf-8"))

    def do_GET(self):
        if not BOT_TOKEN or not GEMINI_KEY:
            self._reply(200, {
                "ok": False,
                "error": "Добавь BOT_TOKEN и GEMINI_KEY в Environment Variables на Vercel!",
                "has_BOT_TOKEN": bool(BOT_TOKEN),
                "has_GEMINI_KEY": bool(GEMINI_KEY),
            })
            return

        host = self.headers.get("x-forwarded-host") or self.headers.get("host")
        webhook_url = f"https://{host}/api/webhook"
        tg = requests.get(
            f"https://api.telegram.org/bot{BOT_TOKEN}/setWebhook",
            params={"url": webhook_url, "drop_pending_updates": "true"},
            timeout=15,
        ).json()

        try:
            ai_test = gemini("Ответь одним словом: Работаю")
            ai_status = f"OK: {ai_test}"
        except Exception as e:
            ai_status = f"ERROR: {e}"

        self._reply(200, {
            "telegram_webhook": tg,
            "webhook_url": webhook_url,
            "gemini_test": ai_status,
        })

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            upd = json.loads(raw.decode("utf-8"))
            msg = upd.get("message", {})
            text = msg.get("text", "")
            chat_id = msg.get("chat", {}).get("id")
            name = msg.get("from", {}).get("first_name", "друг")

            if text and chat_id:
                if text.startswith("/start"):
                    send(chat_id, f"Привет, {name}! Я AI-бот на базе Google Gemini. Задай любой вопрос!")
                elif text.startswith("/help"):
                    send(chat_id, "Просто напиши вопрос и я отвечу. Powered by Google Gemini.")
                else:
                    try:
                        send(chat_id, gemini(text))
                    except Exception as e:
                        print(f"Gemini error: {e}")
                        send(chat_id, "Не удалось получить ответ. Попробуй ещё раз через минуту.")
        except Exception as e:
            print(f"Webhook error: {e}")

        self._reply(200, {"ok": True})
