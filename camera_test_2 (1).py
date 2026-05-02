import json
import os
import textwrap
import threading
from pathlib import Path
from time import strftime

import cv2
import mediapipe as mp
import numpy as np
import requests
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model-1.tflite"
LABEL_MAP_PATH = BASE_DIR / "sign_to_prediction_index_map.json"
ENV_PATH = BASE_DIR / ".env"

WINDOW_TITLE = "SignBridge | Real-Time Sign Language Translator"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-lite"

BUFFER_SIZE = 60
PRED_INTERVAL = 15
CONFIDENCE_THRESHOLD = 0.30
BUTTON_AREAS = {}

COLORS = {
    "bg_top": (28, 28, 30),
    "bg_bottom": (38, 38, 40),
    "panel": (37, 39, 45),
    "panel_soft": (66, 69, 76),
    "glass": (62, 64, 73),
    "ink": (252, 252, 248),
    "muted": (202, 206, 210),
    "subtle": (128, 134, 142),
    "line": (100, 106, 114),
    "mint": (190, 245, 132),
    "cyan": (235, 196, 89),
    "coral": (108, 120, 255),
    "amber": (74, 190, 255),
    "green": (126, 220, 158),
    "red": (76, 85, 255),
    "dark": (12, 14, 18),
}

GLOSS_NORMALIZATION = {
    "callonphone": "call on phone",
    "frenchfries": "french fries",
    "glasswindow": "glass window",
    "haveto": "have to",
    "hesheit": "he/she/it",
    "minemy": "mine/my",
    "thankyou": "thank you",
    "weus": "we/us",
}


def load_local_env(env_path=ENV_PATH):
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_gemini_api_key():
    # The last fallback supports the existing .env typo without exposing the key.
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "EMINI_API_KEY"):
        value = os.getenv(env_name)
        if value and value.strip():
            return value.strip()
    return None


def get_gemini_url():
    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    return (
        "https://generativelanguage.googleapis.com/v1beta/"
        f"models/{model}:generateContent"
    )


def clean_gloss(word):
    return GLOSS_NORMALIZATION.get(word, word)


def build_llm_prompt(words_list):
    raw_words = [word for word in words_list if word]
    normalized_words = [clean_gloss(word) for word in raw_words]

    system_prompt = textwrap.dedent(
        """
        You are the language layer in a sign language translation project.
        Convert recognized sign glosses into one natural English sentence.

        Rules:
        - Preserve the meaning and order of the supplied glosses.
        - Do not invent names, places, dates, or objects that are not implied.
        - Treat repeated adjacent glosses as recognition noise unless repetition is meaningful.
        - Expand compact labels naturally, for example thankyou means thank you.
        - If the glosses are fragmentary, produce the shortest clear sentence.
        - Return only the final sentence. Do not add explanations, bullets, or quotes.
        """
    ).strip()

    user_prompt = textwrap.dedent(
        f"""
        Raw recognized gloss sequence:
        {' | '.join(raw_words)}

        Human-readable gloss sequence:
        {' | '.join(normalized_words)}
        """
    ).strip()

    return system_prompt, user_prompt


load_local_env()


def generate_sentence_from_llm(words_list):
    if len(words_list) == 0:
        return ""

    api_key = get_gemini_api_key()
    if not api_key:
        return "Gemini API key missing. Add GEMINI_API_KEY=your_key_here to .env."

    system_prompt, user_prompt = build_llm_prompt(words_list)

    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": api_key,
    }

    data = {
        "systemInstruction": {
            "parts": [{"text": system_prompt}],
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_prompt}],
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "topP": 0.8,
            "maxOutputTokens": 80,
        },
    }

    try:
        res = requests.post(get_gemini_url(), headers=headers, json=data, timeout=12)

        if res.status_code in (400, 401, 403):
            message = "Gemini API rejected the request. Check your API key and model access."
            try:
                details = res.json().get("error", {}).get("message")
                if details:
                    message = f"{message} {details}"
            except ValueError:
                pass
            return message

        res.raise_for_status()
        json_data = res.json()

        candidates = json_data.get("candidates", [])
        if not candidates:
            return "Gemini returned no sentence. Try recording a clearer sign sequence."

        parts = candidates[0].get("content", {}).get("parts", [])
        sentence = " ".join(part.get("text", "") for part in parts).strip()
        sentence = sentence.strip().strip('"').strip("'")

        if not sentence:
            return "Gemini returned an empty sentence. Try adding more signs."

        return " ".join(sentence.split())

    except requests.exceptions.Timeout:
        return "Gemini request timed out. Please try again."
    except requests.exceptions.RequestException as e:
        return f"Gemini request failed: {str(e)}"
    except (KeyError, IndexError, TypeError, ValueError) as e:
        return f"Gemini response format error: {str(e)}"


interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH))
interpreter.allocate_tensors()
predict_fn = interpreter.get_signature_runner("serving_default")

with LABEL_MAP_PATH.open(encoding="utf-8") as f:
    s2p = json.load(f)

p2s = {v: k for k, v in s2p.items()}


def smooth_landmarks(frames, k=5):
    smoothed = []
    for i in range(len(frames)):
        start = max(0, i-k)
        end = min(len(frames), i+k)
        smoothed.append(np.mean(frames[start:end], axis=0))
    return np.array(smoothed)


mp_holistic = mp.solutions.holistic


def predict_from_frames(frames):
    valid = ~np.isnan(frames).all(axis=(1,2))
    frames = frames[valid]

    if len(frames) == 0:
        return "", 0.0

    frames = smooth_landmarks(frames)

    ref = np.nanmean(frames[:, [17], :], axis=(1,2), keepdims=True)
    ref[np.isnan(ref)] = 0.5
    frames = frames - ref

    frames = frames / (np.nanstd(frames) + 1e-6)

    xyz = frames.astype(np.float32)

    output = predict_fn(inputs=xyz)
    logits = output["outputs"]

    probs = tf.nn.softmax(logits).numpy().squeeze()
    top1 = np.argmax(probs)

    return p2s[int(top1)], float(probs[top1])


def put_text(img, text, org, scale=0.7, color=None, thickness=1, shadow=False):
    color = color or COLORS["ink"]
    if shadow:
        shadow_org = (org[0] + 2, org[1] + 2)
        cv2.putText(
            img,
            str(text),
            shadow_org,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            thickness + 2,
            cv2.LINE_AA,
        )
    cv2.putText(img, str(text), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def text_size(text, scale=0.7, thickness=1):
    (width, height), baseline = cv2.getTextSize(
        str(text),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        thickness,
    )
    return width, height, baseline


def text_width(text, scale=0.7, thickness=1):
    return text_size(text, scale, thickness)[0]


def ellipsize_to_width(text, max_width, scale=0.7, thickness=1):
    text = str(text)
    if text_width(text, scale, thickness) <= max_width:
        return text

    ellipsis = "..."
    if text_width(ellipsis, scale, thickness) > max_width:
        return ""

    low = 0
    high = len(text)
    best = ""
    while low <= high:
        mid = (low + high) // 2
        candidate = text[:mid].rstrip() + ellipsis
        if text_width(candidate, scale, thickness) <= max_width:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best


def append_ellipsis_to_width(text, max_width, scale=0.7, thickness=1):
    text = str(text).rstrip()
    if text.endswith("..."):
        return ellipsize_to_width(text, max_width, scale, thickness)
    return ellipsize_to_width(f"{text}...", max_width, scale, thickness)


def split_token_to_width(token, max_width, scale=0.7, thickness=1):
    token = str(token)
    if text_width(token, scale, thickness) <= max_width:
        return [token]

    parts = []
    current = ""
    for char in token:
        candidate = current + char
        if current and text_width(candidate, scale, thickness) > max_width:
            parts.append(current)
            current = char
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def wrap_text_pixels(text, max_width, scale=0.7, thickness=1, max_lines=None):
    if not text:
        return []

    lines = []
    for paragraph in str(text).splitlines():
        words = paragraph.split()
        if not words:
            lines.append("")
            continue

        current = ""
        for word in words:
            tokens = split_token_to_width(word, max_width, scale, thickness)
            for token in tokens:
                candidate = token if not current else f"{current} {token}"
                if text_width(candidate, scale, thickness) <= max_width:
                    current = candidate
                else:
                    if current:
                        lines.append(current)
                    current = token

        if current:
            lines.append(current)

    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = append_ellipsis_to_width(lines[-1], max_width, scale, thickness)
    return lines


def draw_fitted_text(img, text, org, max_width, scale=0.7, min_scale=0.42, color=None, thickness=1, shadow=False):
    scale_to_use = scale
    while scale_to_use > min_scale and text_width(text, scale_to_use, thickness) > max_width:
        scale_to_use -= 0.04

    fitted = ellipsize_to_width(text, max_width, scale_to_use, thickness)
    put_text(img, fitted, org, scale=scale_to_use, color=color, thickness=thickness, shadow=shadow)
    return fitted, scale_to_use


def draw_centered_text(img, text, box, scale=0.56, min_scale=0.38, color=None, thickness=1, shadow=False):
    x1, y1, x2, y2 = box
    max_width = max(1, x2 - x1 - 18)
    scale_to_use = scale
    while scale_to_use > min_scale and text_width(text, scale_to_use, thickness) > max_width:
        scale_to_use -= 0.04

    fitted = ellipsize_to_width(text, max_width, scale_to_use, thickness)
    width, height, baseline = text_size(fitted, scale_to_use, thickness)
    org = (
        x1 + max(0, (x2 - x1 - width) // 2),
        y1 + max(0, (y2 - y1 + height) // 2) - baseline // 2,
    )
    put_text(img, fitted, org, scale=scale_to_use, color=color, thickness=thickness, shadow=shadow)
    return fitted, scale_to_use


def draw_round_rect(img, pt1, pt2, color, radius=16, thickness=-1, border_color=None):
    x1, y1 = pt1
    x2, y2 = pt2
    if x2 <= x1 or y2 <= y1:
        return

    radius = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

    if thickness < 0:
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
        cv2.circle(img, (x1 + radius, y1 + radius), radius, color, thickness)
        cv2.circle(img, (x2 - radius, y1 + radius), radius, color, thickness)
        cv2.circle(img, (x1 + radius, y2 - radius), radius, color, thickness)
        cv2.circle(img, (x2 - radius, y2 - radius), radius, color, thickness)
    else:
        cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 0, 180, 270, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 0, 270, 360, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 0, 90, 180, color, thickness, cv2.LINE_AA)

    if border_color:
        draw_round_rect(img, pt1, pt2, border_color, radius=radius, thickness=1)


def draw_glass_rect(img, pt1, pt2, color=None, alpha=0.74, radius=18, border_color=None):
    color = color or COLORS["panel"]
    overlay = img.copy()
    draw_round_rect(overlay, pt1, pt2, color, radius=radius)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    if border_color:
        draw_round_rect(img, pt1, pt2, border_color, radius=radius, thickness=1)


def draw_shadow_card(img, pt1, pt2, color=None, alpha=0.9, radius=22, border=False):
    x1, y1 = pt1
    x2, y2 = pt2
    draw_glass_rect(
        img,
        (x1 + 8, y1 + 10),
        (x2 + 8, y2 + 10),
        color=(10, 12, 16),
        alpha=0.28,
        radius=radius,
    )
    draw_glass_rect(
        img,
        pt1,
        pt2,
        color=color or COLORS["panel"],
        alpha=alpha,
        radius=radius,
        border_color=COLORS["line"] if border else None,
    )


def draw_gradient_background(img):
    h, w = img.shape[:2]
    top = np.array(COLORS["bg_top"], dtype=np.float32)
    bottom = np.array(COLORS["bg_bottom"], dtype=np.float32)

    for y in range(h):
        t = y / max(h - 1, 1)
        color = ((1 - t) * top + t * bottom).astype(np.uint8)
        img[y, :] = color

    cv2.rectangle(img, (0, 0), (w, 84), (25, 26, 30), -1)


def pill_width(text, scale=0.52):
    return text_width(text, scale, 1) + 30


def draw_pill(img, text, x, y, color, text_color=None, scale=0.52):
    text_color = text_color or COLORS["dark"]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    width = pill_width(text, scale=scale)
    height = th + 18
    draw_round_rect(img, (x, y), (x + width, y + height), color, radius=height // 2)
    put_text(img, text, (x + 15, y + height - 11), scale=scale, color=text_color, thickness=1)
    return x + width


def draw_labeled_block(img, title, body, x, y, w, h, accent=None, body_scale=0.58):
    draw_shadow_card(img, (x, y), (x + w, y + h), color=COLORS["panel"], alpha=0.94, radius=14)

    title_x = x + 22
    draw_fitted_text(
        img,
        title.upper(),
        (title_x, y + 31),
        max_width=w - (title_x - x) - 20,
        scale=0.42,
        min_scale=0.34,
        color=accent or COLORS["muted"],
        thickness=2,
    )

    body_x = x + 22
    body_width = w - (body_x - x) - 22
    line_height = max(27, int(body_scale * 45))
    max_lines = max(1, (h - 58) // line_height)
    line_y = y + 64
    for line in wrap_text_pixels(body, body_width, scale=body_scale, thickness=1, max_lines=max_lines):
        put_text(img, line, (body_x, line_y), scale=body_scale, color=COLORS["ink"], thickness=1, shadow=True)
        line_y += line_height


def draw_confidence_bar(img, x, y, w, value):
    value = max(0.0, min(1.0, float(value)))
    draw_round_rect(img, (x, y), (x + w, y + 16), (69, 72, 78), radius=8)
    fill_width = int(w * value)
    if fill_width > 0:
        color = COLORS["mint"] if value >= CONFIDENCE_THRESHOLD else COLORS["amber"]
        fill_width = max(fill_width, 16)
        draw_round_rect(img, (x, y), (x + fill_width, y + 16), color, radius=8)


def resize_to_cover(frame, target_w, target_h):
    h, w = frame.shape[:2]
    target_ratio = target_w / target_h
    frame_ratio = w / h

    if frame_ratio > target_ratio:
        new_w = int(h * target_ratio)
        x1 = max(0, (w - new_w) // 2)
        frame = frame[:, x1:x1 + new_w]
    else:
        new_h = int(w / target_ratio)
        y1 = max(0, (h - new_h) // 2)
        frame = frame[y1:y1 + new_h, :]

    return cv2.resize(frame, (target_w, target_h))


def draw_control_chip(img, key, label, x, y, w, accent):
    draw_glass_rect(
        img,
        (x, y),
        (x + w, y + 34),
        color=COLORS["panel_soft"],
        alpha=0.78,
        radius=12,
        border_color=(84, 88, 94),
    )
    draw_round_rect(img, (x + 6, y + 6), (x + 32, y + 28), accent, radius=8)
    draw_fitted_text(
        img,
        key,
        (x + 14, y + 23),
        max_width=16,
        scale=0.48,
        min_scale=0.42,
        color=COLORS["dark"],
        thickness=1,
    )
    draw_fitted_text(
        img,
        label,
        (x + 40, y + 23),
        max_width=w - 46,
        scale=0.42,
        min_scale=0.32,
        color=COLORS["ink"],
        thickness=1,
    )


def draw_action_button(img, action, title, subtitle, x, y, w, h, accent, active=True):
    BUTTON_AREAS[action] = (x, y, x + w, y + h)
    base_color = accent if active else (50, 53, 59)
    text_color = COLORS["dark"] if active else COLORS["muted"]

    draw_glass_rect(
        img,
        (x, y),
        (x + w, y + h),
        color=base_color,
        alpha=0.94 if active else 0.86,
        radius=10,
    )
    text_box = (x + 10, y + 5, x + w - 10, y + h - 5)
    draw_centered_text(
        img,
        title,
        text_box,
        scale=0.56,
        min_scale=0.38,
        color=text_color,
        thickness=2 if active else 1,
        shadow=not active,
    )


def compose_dashboard(frame, current_word, current_conf, sentence_words, llm_sentence, llm_status, live_enabled):
    BUTTON_AREAS.clear()
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    draw_gradient_background(canvas)

    draw_round_rect(canvas, (34, 25), (75, 63), COLORS["mint"], radius=14)
    put_text(canvas, "SB", (45, 50), scale=0.56, color=COLORS["dark"], thickness=2)
    put_text(canvas, "SignBridge AI", (92, 47), scale=0.78, color=COLORS["ink"], thickness=2)
    put_text(canvas, "Sign to sentence studio", (92, 68), scale=0.42, color=COLORS["muted"], thickness=1)

    mode_label = "Live Running" if live_enabled else "Live Paused"
    mode_color = COLORS["mint"] if live_enabled else COLORS["amber"]
    draw_pill(canvas, mode_label, 646, 27, mode_color, text_color=COLORS["dark"], scale=0.48)
    draw_pill(canvas, "TFLite Pipeline", 762, 27, COLORS["panel_soft"], text_color=COLORS["ink"], scale=0.48)
    api_ready = "Gemini Ready" if get_gemini_api_key() else "API Key Missing"
    api_color = COLORS["green"] if get_gemini_api_key() else COLORS["red"]
    api_width = pill_width(api_ready, scale=0.48)
    draw_pill(
        canvas,
        api_ready,
        1248 - api_width,
        27,
        api_color,
        text_color=COLORS["dark"] if get_gemini_api_key() else COLORS["ink"],
        scale=0.48,
    )

    hero_x, hero_y, hero_w, hero_h = 32, 104, 812, 578
    draw_shadow_card(canvas, (hero_x, hero_y), (hero_x + hero_w, hero_y + hero_h), radius=16)
    put_text(canvas, "LIVE CAPTURE", (hero_x + 24, hero_y + 34), scale=0.42, color=COLORS["muted"], thickness=2)
    put_text(canvas, "Gesture stream", (hero_x + 24, hero_y + 64), scale=0.86, color=COLORS["ink"], thickness=2)
    draw_pill(canvas, "60 frame buffer", hero_x + hero_w - 350, hero_y + 30, COLORS["panel_soft"], text_color=COLORS["ink"], scale=0.42)

    video_x, video_y, video_w, video_h = hero_x + 22, hero_y + 84, hero_w - 44, 418
    video = resize_to_cover(frame, video_w, video_h)
    video = cv2.flip(video, 1)
    canvas[video_y:video_y + video_h, video_x:video_x + video_w] = video

    overlay_y = video_y + video_h - 100
    draw_glass_rect(
        canvas,
        (video_x + 14, overlay_y),
        (video_x + video_w - 14, video_y + video_h - 14),
        color=COLORS["dark"],
        alpha=0.88,
        radius=12,
    )
    display_word = current_word or ("Click Start" if not live_enabled else "Detecting")
    draw_fitted_text(
        canvas,
        display_word,
        (video_x + 40, overlay_y + 60),
        max_width=video_w - 340,
        scale=1.04,
        min_scale=0.60,
        color=COLORS["ink"],
        thickness=2,
        shadow=True,
    )
    meter_x = video_x + video_w - 254
    draw_glass_rect(
        canvas,
        (meter_x, overlay_y + 18),
        (video_x + video_w - 34, overlay_y + 76),
        color=COLORS["panel"],
        alpha=0.9,
        radius=10,
    )
    put_text(canvas, "Confidence", (meter_x + 16, overlay_y + 41), scale=0.42, color=COLORS["muted"], thickness=2)
    put_text(canvas, f"{int(current_conf * 100)}%", (video_x + video_w - 100, overlay_y + 43), scale=0.54, color=COLORS["ink"], thickness=2)
    draw_confidence_bar(canvas, meter_x + 16, overlay_y + 54, 184, current_conf)

    footer_y = hero_y + hero_h - 42
    put_text(canvas, "Model output", (hero_x + 24, footer_y), scale=0.44, color=COLORS["muted"], thickness=2)
    draw_fitted_text(
        canvas,
        current_word or ("Paused until Start is pressed" if not live_enabled else "Waiting for movement"),
        (hero_x + 126, footer_y),
        max_width=hero_w - 300,
        scale=0.50,
        min_scale=0.36,
        color=COLORS["ink"],
        shadow=True,
    )

    panel_x, panel_w = 872, 376
    draw_labeled_block(
        canvas,
        "Detected Sign",
        current_word or "Waiting for a confident sign",
        panel_x,
        104,
        panel_w,
        118,
        accent=COLORS["mint"],
        body_scale=0.62,
    )
    put_text(canvas, f"{current_conf:.2f}", (panel_x + panel_w - 74, 202), scale=0.50, color=COLORS["ink"], thickness=2)
    draw_confidence_bar(canvas, panel_x + 38, 191, 240, current_conf)

    words_text = " / ".join(clean_gloss(word) for word in sentence_words) if sentence_words else "No glosses captured yet"
    draw_labeled_block(
        canvas,
        "Gloss Stream",
        words_text,
        panel_x,
        236,
        panel_w,
        134,
        accent=COLORS["green"],
        body_scale=0.54,
    )

    sentence_text = llm_sentence or "Awaiting generated sentence"
    draw_labeled_block(
        canvas,
        "AI Sentence",
        sentence_text,
        panel_x,
        384,
        panel_w,
        158,
        accent=COLORS["amber"],
        body_scale=0.54,
    )

    controls_y = 558
    draw_shadow_card(canvas, (panel_x, controls_y), (panel_x + panel_w, 704), color=COLORS["panel"], alpha=0.92, radius=18)
    put_text(canvas, "ACTIONS", (panel_x + 22, controls_y + 27), scale=0.42, color=COLORS["muted"], thickness=2)
    status = llm_status or "Ready"
    draw_fitted_text(
        canvas,
        status,
        (panel_x + 118, controls_y + 27),
        max_width=panel_w - 140,
        scale=0.36,
        min_scale=0.30,
        color=COLORS["muted"],
        shadow=True,
    )

    toggle_title = "Stop" if live_enabled else "Start"
    toggle_subtitle = "Pause capture" if live_enabled else "Begin live"
    button_w, button_h, gap = 164, 42, 12
    left_x = panel_x + 18
    right_x = left_x + button_w + gap
    top_y = controls_y + 40
    bottom_y = top_y + button_h + 10
    draw_action_button(canvas, "toggle_live", toggle_title, toggle_subtitle, left_x, top_y, button_w, button_h, COLORS["mint"])
    draw_action_button(
        canvas,
        "generate",
        "Gemini",
        "Generate",
        right_x,
        top_y,
        button_w,
        button_h,
        COLORS["cyan"],
        active=bool(sentence_words),
    )
    draw_action_button(
        canvas,
        "undo",
        "Undo",
        "Last sign",
        left_x,
        bottom_y,
        button_w,
        button_h,
        COLORS["amber"],
        active=bool(sentence_words),
    )
    draw_action_button(canvas, "clear", "Clear", "Reset", right_x, bottom_y, button_w, button_h, COLORS["coral"])

    draw_action_button(canvas, "quit", "Quit", "Exit app", hero_x + hero_w - 104, hero_y + 30, 80, 38, COLORS["coral"])

    return canvas


def extract_landmarks(results):
    lm = np.full((543, 3), np.nan)

    if results.face_landmarks:
        for i, p in enumerate(results.face_landmarks.landmark):
            lm[i] = [p.x, p.y, p.z]

    if results.left_hand_landmarks:
        for i, p in enumerate(results.left_hand_landmarks.landmark):
            lm[468 + i] = [p.x, p.y, p.z]

    if results.right_hand_landmarks:
        for i, p in enumerate(results.right_hand_landmarks.landmark):
            lm[522 + i] = [p.x, p.y, p.z]

    if results.pose_landmarks:
        for i, p in enumerate(results.pose_landmarks.landmark):
            lm[489 + i] = [p.x, p.y, p.z]

    return lm


def run_continuous():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera not available. Please check your webcam permissions.")
        return

    sentence_words = []
    llm_state = {
        "sentence": "",
        "status": "Ready",
        "busy": False,
    }

    buffer = []
    frame_count = 0
    current_word = ""
    current_conf = 0.0
    live_enabled = False

    def start_sentence_generation(words_snapshot):
        if llm_state["busy"]:
            return
        if not words_snapshot:
            llm_state["status"] = "Capture signs before generating a sentence."
            return

        llm_state["busy"] = True
        llm_state["status"] = "Generating sentence with Gemini..."

        def worker():
            sentence = generate_sentence_from_llm(words_snapshot)
            llm_state["sentence"] = sentence
            llm_state["status"] = f"Generated at {strftime('%H:%M:%S')}"
            llm_state["busy"] = False

        threading.Thread(target=worker, daemon=True).start()

    def clear_session():
        nonlocal sentence_words, buffer, frame_count, current_word, current_conf
        sentence_words = []
        buffer = []
        frame_count = 0
        current_word = ""
        current_conf = 0.0
        llm_state["sentence"] = ""
        llm_state["status"] = "Session cleared."

    def undo_last_word():
        if sentence_words:
            removed = sentence_words.pop()
            llm_state["status"] = f"Removed '{clean_gloss(removed)}' from gloss stream."
        else:
            llm_state["status"] = "No glosses to undo."

    def toggle_live():
        nonlocal live_enabled, buffer, frame_count, current_word, current_conf
        live_enabled = not live_enabled
        buffer = []
        frame_count = 0
        current_word = ""
        current_conf = 0.0
        llm_state["status"] = "Live translation started." if live_enabled else "Live translation paused."

    def handle_action(action):
        if action == "toggle_live":
            toggle_live()
        elif action == "generate":
            start_sentence_generation(sentence_words.copy())
        elif action == "undo":
            undo_last_word()
        elif action == "clear":
            clear_session()
        elif action == "quit":
            llm_state["quit_requested"] = True

    def on_mouse(event, x, y, flags, userdata):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        for action, (x1, y1, x2, y2) in BUTTON_AREAS.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                handle_action(action)
                break

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, 1280, 720)
    cv2.setMouseCallback(WINDOW_TITLE, on_mouse)

    with mp_holistic.Holistic(static_image_mode=False) as holistic:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if live_enabled:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(frame_rgb)
                lm = extract_landmarks(results)

                buffer.append(lm)

                if len(buffer) > BUFFER_SIZE:
                    buffer.pop(0)

                frame_count += 1

                if len(buffer) >= BUFFER_SIZE and frame_count % PRED_INTERVAL == 0:
                    frames_np = np.array(buffer)
                    word, conf = predict_from_frames(frames_np)

                    current_word = word
                    current_conf = conf

                    if conf > CONFIDENCE_THRESHOLD and word != "":
                        if len(sentence_words) == 0 or sentence_words[-1] != word:
                            sentence_words.append(word)

            dashboard = compose_dashboard(
                frame,
                current_word,
                current_conf,
                sentence_words,
                llm_state["sentence"],
                llm_state["status"],
                live_enabled,
            )
            cv2.imshow(WINDOW_TITLE, dashboard)

            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                toggle_live()

            if key == ord("g"):
                start_sentence_generation(sentence_words.copy())

            if key == 8 or key == 127:
                undo_last_word()

            if key == ord("c"):
                clear_session()

            if key == ord("q") or llm_state.get("quit_requested"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_continuous()
