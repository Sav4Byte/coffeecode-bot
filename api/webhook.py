import base64
import html
import io
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler
import pymupdf
import requests
from docx import Document

BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
GEMINI_KEY = os.environ.get("GEMINI_KEY", "").strip()
ADMIN_IDS = {
    x.strip() for x in os.environ.get("ADMIN_ID", "").split(",") if x.strip()
}
REDIS_URL = (
    os.environ.get("KV_REST_API_URL")
    or os.environ.get("UPSTASH_REDIS_REST_URL")
    or ""
).strip().rstrip("/")
REDIS_TOKEN = (
    os.environ.get("KV_REST_API_TOKEN")
    or os.environ.get("UPSTASH_REDIS_REST_TOKEN")
    or ""
).strip()

FREE_DAILY_LIMIT = 5
DAY_SECONDS = 24 * 3600
STAR_PRICE = 1
MAX_FILE_BYTES = 10 * 1024 * 1024

MODELS = [
    ("gemini-3.5-flash-lite", "minimal"),
    ("gemini-3.8-flash", "low"),
    ("gemini-4-hydrogen", "low"),
    ("gemini-4-neon", "low"),
]

SYSTEM_PROMPT = (
    "Отвечай простым текстом без форматирования: без звёздочек, решёток, "
    "знаков доллара, LaTeX и Markdown. Будь кратким и понятным."
)


def is_admin(user_id):
    return str(user_id) in ADMIN_IDS


def redis_cmd(*args):
    if not REDIS_URL or not REDIS_TOKEN:
        raise RuntimeError("Redis не настроен")
    r = requests.post(
        REDIS_URL,
        headers={"Authorization": f"Bearer {REDIS_TOKEN}"},
        json=list(args),
        timeout=8,
    ).json()
    if "error" in r:
        raise RuntimeError(r["error"])
    return r.get("result")


def redis_pipeline(commands):
    if not REDIS_URL or not REDIS_TOKEN:
        raise RuntimeError("Redis не настроен")
    res = requests.post(
        f"{REDIS_URL}/pipeline",
        headers={"Authorization": f"Bearer {REDIS_TOKEN}"},
        json=commands,
        timeout=8,
    ).json()
    return [item.get("result") for item in res]


def format_duration(seconds):
    seconds = max(0, int(seconds))
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    if hours > 0:
        return f"{hours} ч {minutes} мин"
    return f"{max(1, minutes)} мин"


def get_user_status(user_id):
    now = int(time.time())
    pro_raw, used_raw, ttl_raw = redis_pipeline([
        ["GET", f"pro:{user_id}"],
        ["GET", f"daily:{user_id}"],
        ["TTL", f"daily:{user_id}"],
    ])
    pro_until = int(pro_raw) if pro_raw else 0
    used = int(used_raw) if used_raw else 0
    ttl = int(ttl_raw) if ttl_raw and int(ttl_raw) > 0 else 0
    is_pro = pro_until > now
    return is_pro, max(0, pro_until - now), used, ttl


def record_free_usage(user_id):
    key = f"daily:{user_id}"
    count = int(redis_cmd("INCR", key))
    if count == 1:
        redis_cmd("EXPIRE", key, DAY_SECONDS)
    return count


def grant_pro_24h(user_id, charge_id=""):
    if charge_id:
        tx_set = redis_cmd("SET", f"paid_tx:{charge_id}", "1", "NX", "EX", 7 * DAY_SECONDS)
        if tx_set is None:
            return None
    now = int(time.time())
    cur_raw = redis_cmd("GET", f"pro:{user_id}")
    cur = int(cur_raw) if cur_raw else 0
    new_until = max(now, cur) + DAY_SECONDS
    redis_cmd("SET", f"pro:{user_id}", str(new_until), "EX", (new_until - now) + DAY_SECONDS)
    return new_until - now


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
            timeout=10,
        ).json()
        known = {m for m, _ in MODELS}
        found = []
        for m in r.get("models", []):
            if "generateContent" in m.get("supportedGenerationMethods", []):
                name = m["name"].replace("models/", "")
                if name not in known and "embedding" not in name and "tts" not in name:
                    found.append(name)
        found.sort(key=lambda n: (0 if "lite" in n or "flash" in n or "hydrogen" in n else 1, n))
        return [(n, None) for n in found[:5]]
    except Exception:
        return []


def call_model(model, level, parts, headers, system_prompt, max_tokens=1024, timeout=15):
    gen_cfg = {"maxOutputTokens": max_tokens}
    if level:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": level}
    body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": parts}],
        "generationConfig": gen_cfg,
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    data = requests.post(url, json=body, headers=headers, timeout=timeout).json()
    if "error" in data and level and "thinking" in str(data["error"].get("message", "")).lower():
        body["generationConfig"] = {"maxOutputTokens": max_tokens}
        data = requests.post(url, json=body, headers=headers, timeout=timeout).json()
    return data


def gemini_parts(parts, system_prompt=SYSTEM_PROMPT, max_tokens=1024, timeout=15, force_low=False):
    headers = {"x-goog-api-key": GEMINI_KEY}
    errors = []

    candidates = list(MODELS)
    if REDIS_URL and REDIS_TOKEN:
        try:
            cached = redis_cmd("GET", "fast_model")
            if cached and "|" in cached:
                cm, cl = cached.split("|", 1)
                candidates = [(cm, cl or None)] + [p for p in MODELS if p[0] != cm]
        except Exception:
            pass

    def try_models(model_list):
        for model, level in model_list:
            use_level = "low" if (force_low and level == "minimal") else level
            try:
                data = call_model(model, use_level, parts, headers, system_prompt, max_tokens, timeout)
                if "error" in data:
                    errors.append(f"{model}: {data['error'].get('message', data['error'])}")
                    continue
                if REDIS_URL and REDIS_TOKEN:
                    try:
                        redis_cmd("SET", "fast_model", f"{model}|{level or ''}", "EX", 3600)
                    except Exception:
                        pass
                return extract_text(data), model
            except Exception as e:
                errors.append(f"{model}: {e}")
        return None, None

    ans, used_model = try_models(candidates)
    if ans:
        return ans, used_model

    extra = discover_models(headers)
    if extra:
        ans, used_model = try_models(extra)
        if ans:
            return ans, used_model

    raise RuntimeError(" | ".join(errors) or "Нет доступных моделей")


def gemini(text):
    return gemini_parts([{"text": text}])


def tg_post(method, payload):
    return requests.post(
        f"https://api.telegram.org/bot{BOT_TOKEN}/{method}",
        json=payload,
        timeout=10,
    ).json()


def send(chat_id, text):
    if not text:
        text = "Пустой ответ."
    tg_post("sendMessage", {"chat_id": chat_id, "text": text[:4000]})


def send_document(chat_id, filename, file_bytes, mime_type, caption=""):
    requests.post(
        f"https://api.telegram.org/bot{BOT_TOKEN}/sendDocument",
        data={"chat_id": chat_id, "caption": caption[:1024]},
        files={"document": (filename, io.BytesIO(file_bytes), mime_type)},
        timeout=30,
    )


def send_invoice(chat_id, user_id, description):
    tg_post("sendInvoice", {
        "chat_id": chat_id,
        "title": "Безлимит на 24 часа",
        "description": description[:255],
        "payload": f"pro_24h:{user_id}",
        "currency": "XTR",
        "prices": [{"label": "24 часа безлимита", "amount": STAR_PRICE}],
    })


def download_tg_file(file_id):
    info = requests.get(
        f"https://api.telegram.org/bot{BOT_TOKEN}/getFile",
        params={"file_id": file_id},
        timeout=15,
    ).json()
    if not info.get("ok"):
        raise RuntimeError("Не удалось получить файл из Telegram")
    file_path = info["result"]["file_path"]
    resp = requests.get(
        f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file_path}",
        timeout=30,
    )
    resp.raise_for_status()
    return resp.content


def parse_json_safe(raw):
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return json.loads(cleaned[start:end + 1])
    raise ValueError("JSON не найден")


def process_docx(raw_bytes, user_prompt):
    doc = Document(io.BytesIO(raw_bytes))
    orig_paras = list(doc.paragraphs)
    orig_tables = list(doc.tables)

    lines = []
    for i, p in enumerate(orig_paras[:250]):
        txt = p.text.strip()
        lines.append(f"[P{i}] {txt if txt else '<пустая строка>'}")

    seen_cells = set()
    for t_idx, table in enumerate(orig_tables[:30]):
        for r_idx, row in enumerate(table.rows[:60]):
            for c_idx, cell in enumerate(row.cells[:20]):
                if id(cell._tc) in seen_cells:
                    continue
                seen_cells.add(id(cell._tc))
                txt = cell.text.strip().replace("\n", " | ")
                lines.append(f"[T{t_idx}_R{r_idx}_C{c_idx}] {txt if txt else '<пусто>'}")

    doc_dump = "\n".join(lines)[:25000]
    prompt = (
        f"Запрос пользователя: {user_prompt}\n\n"
        "Ниже структура Word-документа с индексами абзацев [P0], [P1]... и ячеек таблиц [T0_R0_C0]...\n"
        "Выполни все задания внутри документа и верни ТОЛЬКО валидный JSON без Markdown:\n"
        "{\n"
        '  "replacements": {"P5": "заполненный текст", "T0_R1_C1": "ответ в ячейку"},\n'
        '  "insert_after": {"P4": "Ответ на задание 1: ..."},\n'
        '  "append_sections": [{"heading": "Вывод", "text": "..."}]\n'
        "}\n"
        "Правила:\n"
        "- Если после задания есть <пустая строка> или поле для ответа, заполняй его в replacements.\n"
        "- Если пустых мест нет, вставляй ответы сразу после вопроса в insert_after.\n"
        "- Пиши обычным текстом без звёздочек, решёток и Markdown.\n\n"
        f"Документ:\n{doc_dump}"
    )

    raw_answer, _ = gemini_parts(
        [{"text": prompt}],
        system_prompt="Ты аккуратно выполняешь задания прямо внутри Word-документов. Отвечай валидным JSON.",
        max_tokens=8192,
        timeout=55,
        force_low=True,
    )

    applied = False
    try:
        edits = parse_json_safe(raw_answer)
        for key, val in (edits.get("replacements") or {}).items():
            m_cell = re.match(r"^T(\d+)_R(\d+)_C(\d+)$", str(key), re.IGNORECASE)
            if m_cell:
                ti, ri, ci = map(int, m_cell.groups())
                if ti < len(orig_tables) and ri < len(orig_tables[ti].rows) and ci < len(orig_tables[ti].rows[ri].cells):
                    orig_tables[ti].rows[ri].cells[ci].text = str(val)
                    applied = True
            else:
                m_p = re.match(r"^P?(\d+)$", str(key), re.IGNORECASE)
                if m_p:
                    pi = int(m_p.group(1))
                    if pi < len(orig_paras):
                        orig_paras[pi].text = str(val)
                        applied = True

        for key, val in (edits.get("insert_after") or {}).items():
            m_p = re.match(r"^P?(\d+)$", str(key), re.IGNORECASE)
            if m_p:
                pi = int(m_p.group(1))
                if pi < len(orig_paras):
                    for line in str(val).split("\n"):
                        if line.strip():
                            if pi + 1 < len(orig_paras):
                                orig_paras[pi + 1].insert_paragraph_before(line)
                            else:
                                doc.add_paragraph(line)
                            applied = True

        for sec in (edits.get("append_sections") or []):
            heading = str(sec.get("heading", "")).strip()
            body_txt = str(sec.get("text", "")).strip()
            if heading:
                doc.add_heading(heading, level=2)
                applied = True
            if body_txt:
                for line in body_txt.split("\n"):
                    if line.strip():
                        doc.add_paragraph(line)
                applied = True
    except Exception:
        applied = False

    if not applied:
        doc.add_heading("Выполненные задания", level=2)
        for line in raw_answer.split("\n"):
            if line.strip():
                doc.add_paragraph(line)

    out = io.BytesIO()
    doc.save(out)
    return out.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def render_pdf_pages(answer_text):
    paragraphs = []
    for block in answer_text.split("\n"):
        clean = block.strip()
        if clean:
            paragraphs.append(f"<p>{html.escape(clean)}</p>")

    html_content = (
        "<html><body>"
        "<h2>Выполненные задания</h2>"
        + "".join(paragraphs)
        + "</body></html>"
    )

    archive = pymupdf.Archive()
    css_fonts = ""
    for font_code in ("figo", "notos"):
        try:
            css_fonts = pymupdf.css_for_pymupdf_font(font_code, name="ufont", archive=archive)
            break
        except Exception:
            continue

    css = css_fonts + """
        body { font-family: "ufont", sans-serif; font-size: 11.5pt; line-height: 1.45; color: #111111; }
        h2 { font-size: 15pt; color: #0b4f8a; margin-bottom: 10pt; }
        p { margin: 0 0 7pt 0; }
    """

    buf = io.BytesIO()
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (42, 42, -42, -42)
    writer = pymupdf.DocumentWriter(buf)
    story = pymupdf.Story(html=html_content, user_css=css, archive=archive)

    more = True
    while more:
        device = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()

    writer.close()
    buf.seek(0)
    return pymupdf.open(stream=buf, filetype="pdf")


def process_pdf(raw_bytes, user_prompt):
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    prompt = (
        f"Запрос пользователя: {user_prompt}\n\n"
        "Внимательно прочитай приложенный PDF-документ (все задания, вопросы, таблицы, формулы). "
        "Выполни все задания подробно и по порядку. "
        "Пиши простым, аккуратным текстом на языке документа без Markdown-звёздочек, решёток и LaTeX."
    )
    answer_text, _ = gemini_parts(
        [
            {"inline_data": {"mime_type": "application/pdf", "data": b64}},
            {"text": prompt},
        ],
        system_prompt="Ты подробно и точно выполняешь учебные задания из PDF-документов простым текстом без Markdown.",
        max_tokens=8192,
        timeout=65,
        force_low=True,
    )

    answers_pdf = render_pdf_pages(answer_text)
    try:
        orig_pdf = pymupdf.open(stream=raw_bytes, filetype="pdf")
        if orig_pdf.is_encrypted:
            orig_pdf.authenticate("")
        orig_pdf.insert_pdf(answers_pdf)
        result_bytes = orig_pdf.tobytes(garbage=3, deflate=True)
        orig_pdf.close()
    except Exception:
        result_bytes = answers_pdf.tobytes(garbage=3, deflate=True)

    answers_pdf.close()
    return result_bytes, "application/pdf"


def check_limit_or_invoice(chat_id, user_id):
    if is_admin(user_id):
        return True, True
    if not (REDIS_URL and REDIS_TOKEN):
        return True, False
    is_pro, _, used, ttl = get_user_status(user_id)
    if not is_pro and used >= FREE_DAILY_LIMIT:
        wait_txt = f" Бесплатный лимит обновится через {format_duration(ttl)}." if ttl else ""
        send_invoice(
            chat_id,
            user_id,
            f"Дневной лимит ({FREE_DAILY_LIMIT} вопросов) исчерпан.{wait_txt} "
            f"Продли безлимит на 24 часа за {STAR_PRICE} ⭐!",
        )
        return False, False
    return True, is_pro


def mark_free_used(chat_id, user_id, is_pro):
    if REDIS_URL and REDIS_TOKEN and not is_pro:
        new_used = record_free_usage(user_id)
        if new_used >= FREE_DAILY_LIMIT:
            send(
                chat_id,
                f"(Это был {FREE_DAILY_LIMIT}-й бесплатный запрос за 24 часа. "
                f"Продлить безлимит на 24 часа за {STAR_PRICE} ⭐: /buy)",
            )


def handle_document(msg, chat_id, user_id):
    doc_info = msg["document"]
    file_name = doc_info.get("file_name", "document")
    ext = os.path.splitext(file_name)[1].lower()
    file_size = doc_info.get("file_size", 0)

    if ext not in (".docx", ".pdf"):
        send(chat_id, "Пока поддерживаются файлы форматов .docx и .pdf.")
        return
    if file_size > MAX_FILE_BYTES:
        send(chat_id, "Файл слишком большой. Отправь документ размером до 10 МБ.")
        return

    allowed, is_pro = check_limit_or_invoice(chat_id, user_id)
    if not allowed:
        return

    tg_post("sendChatAction", {"chat_id": chat_id, "action": "upload_document"})
    caption = msg.get("caption", "").strip() or "Выполни все задания в этом документе."

    try:
        raw_bytes = download_tg_file(doc_info["file_id"])
        if ext == ".docx":
            out_bytes, mime = process_docx(raw_bytes, caption)
        else:
            out_bytes, mime = process_pdf(raw_bytes, caption)
    except Exception as e:
        print(f"Document error: {e}")
        send(chat_id, "Не удалось обработать файл. Проверь формат или попробуй ещё раз.")
        return

    send_document(
        chat_id,
        f"готовый_{file_name}",
        out_bytes,
        mime,
        caption="Готово! Задания выполнены.",
    )
    mark_free_used(chat_id, user_id, is_pro)


def handle_message(msg):
    chat_id = msg.get("chat", {}).get("id")
    user_id = msg.get("from", {}).get("id") or chat_id
    name = msg.get("from", {}).get("first_name", "друг")
    if not chat_id:
        return

    if "successful_payment" in msg:
        sp = msg["successful_payment"]
        if sp.get("currency") == "XTR" and sp.get("total_amount", 0) >= STAR_PRICE:
            rem = grant_pro_24h(user_id, sp.get("telegram_payment_charge_id", ""))
            if rem is not None:
                send(
                    chat_id,
                    f"Оплата {STAR_PRICE} ⭐ прошла! Безлимитный доступ активен на {format_duration(rem)}.",
                )
        return

    if "document" in msg:
        handle_document(msg, chat_id, user_id)
        return

    text = msg.get("text", "")
    if not text:
        return

    if text.startswith("/myid"):
        send(chat_id, f"Твой Telegram ID: {user_id}")
        return

    if text.startswith("/start") or text.startswith("/help"):
        send(
            chat_id,
            f"Привет, {name}! Я AI-бот на базе Google Gemini.\n"
            "Отправь вопрос текстом или прикрепи файл .docx / .pdf с заданием!\n"
            f"Бесплатно: {FREE_DAILY_LIMIT} запросов каждые 24 часа.\n"
            f"Безлимит на 24 часа: {STAR_PRICE} ⭐\n\n"
            "Команды:\n"
            "/status — остаток лимита\n"
            "/buy — купить безлимит на 24 часа\n"
            "/myid — узнать свой Telegram ID",
        )
        return

    if text.startswith("/status"):
        if is_admin(user_id):
            send(chat_id, f"Режим владельца: вечный безлимит активен.\nТвой ID: {user_id}")
            return
        if not REDIS_URL or not REDIS_TOKEN:
            send(chat_id, f"База лимитов пока не подключена.\nТвой ID: {user_id}")
            return
        is_pro, pro_rem, used, ttl = get_user_status(user_id)
        if is_pro:
            send(chat_id, f"Безлимит активен ещё {format_duration(pro_rem)}.\nТвой ID: {user_id}")
        else:
            left = max(0, FREE_DAILY_LIMIT - used)
            extra = f"\nОбновление лимита через {format_duration(ttl)}." if ttl else ""
            send(
                chat_id,
                f"Осталось бесплатных запросов: {left} из {FREE_DAILY_LIMIT}.{extra}\n"
                f"Безлимит на 24 часа ({STAR_PRICE} ⭐): /buy\nТвой ID: {user_id}",
            )
        return

    if text.startswith("/buy"):
        if is_admin(user_id):
            send(chat_id, "Ты владелец бота — у тебя уже вечный безлимит, платить не нужно!")
            return
        if not REDIS_URL or not REDIS_TOKEN:
            send(chat_id, "Оплата временно недоступна: не подключена база данных.")
            return
        send_invoice(
            chat_id,
            user_id,
            f"Открой безлимитные ответы AI на 24 часа всего за {STAR_PRICE} ⭐.",
        )
        return

    allowed, is_pro = check_limit_or_invoice(chat_id, user_id)
    if not allowed:
        return

    tg_post("sendChatAction", {"chat_id": chat_id, "action": "typing"})

    try:
        answer, _ = gemini(text)
    except Exception as e:
        print(f"Gemini error: {e}")
        send(chat_id, "Не удалось получить ответ. Попробуй ещё раз через минуту.")
        return

    send(chat_id, answer)
    mark_free_used(chat_id, user_id, is_pro)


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
            timeout=10,
        ).json()

        redis_status = "NOT CONFIGURED"
        if REDIS_URL and REDIS_TOKEN:
            try:
                redis_cmd("DEL", "fast_model")
                redis_status = f"OK: {redis_cmd('PING')}"
            except Exception as e:
                redis_status = f"ERROR: {e}"

        t0 = time.time()
        try:
            ans, model_used = gemini("Ответь одним словом: ОК")
            ai_status = f"OK ({model_used}, {round(time.time() - t0, 2)}s): {ans}"
        except Exception as e:
            ai_status = f"ERROR: {e}"

        self._reply(200, {
            "telegram_webhook": tg,
            "webhook_url": webhook_url,
            "redis": redis_status,
            "gemini_test": ai_status,
            "docx_pdf_ready": True,
            "admin_configured": bool(ADMIN_IDS),
        })

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            upd = json.loads(raw.decode("utf-8"))

            if "pre_checkout_query" in upd:
                pcq = upd["pre_checkout_query"]
                ok = (
                    bool(REDIS_URL and REDIS_TOKEN)
                    and pcq.get("invoice_payload", "").startswith("pro_24h:")
                    and pcq.get("currency") == "XTR"
                )
                payload = {"pre_checkout_query_id": pcq["id"], "ok": ok}
                if not ok:
                    payload["error_message"] = "Оплата сейчас недоступна, попробуй позже."
                tg_post("answerPreCheckoutQuery", payload)
            elif "message" in upd:
                handle_message(upd["message"])
        except Exception as e:
            print(f"Webhook error: {e}")

        self._reply(200, {"ok": True})
