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

# ── Cyberpunk / Neon HUD palette (all values are BGR) ────────────────────────
COLORS = {
    # Backgrounds
    "bg_top":     (20, 14, 30),        # Deep space indigo-black
    "bg_bottom":  (30, 22, 44),        # Slightly lighter space purple
    # Surfaces
    "panel":      (36, 30, 54),        # Dark raised surface
    "panel_soft": (54, 46, 80),        # Elevated card surface
    "glass":      (68, 60, 98),        # Frosted-glass surface
    # Text
    "ink":        (245, 242, 255),     # Near-white with purple warmth
    "muted":      (175, 170, 200),     # Secondary / label text
    "subtle":     (112, 106, 138),     # Tertiary / hint text
    # Borders & lines
    "line":       (72, 64, 104),       # Dividers and outlines
    # ── Neon accent colours (same keys as original for drop-in compat) ────────
    # mint  → Electric neon green    RGB ≈ (148, 255, 108)
    "mint":       (108, 255, 148),
    # cyan  → Hot electric blue      RGB ≈ (50,  205, 255)
    "cyan":       (255, 205, 50),
    # coral → Neon coral / red       RGB ≈ (255, 88,  72)
    "coral":      (72,  88,  255),
    # amber → Warm amber / gold      RGB ≈ (255, 178, 18)
    "amber":      (18,  178, 255),
    # green → Teal accent            RGB ≈ (80,  230, 200)
    "green":      (200, 230, 80),
    # red   → Alert red              RGB ≈ (255, 58,  58)
    "red":        (58,  58,  255),
    # Extras
    "dark":       (10,  6,   18),      # Near-black for text on bright bg
}

GLOSS_NORMALIZATION = {
    "callonphone": "call on phone",
    "frenchfries": "french fries",
    "glasswindow": "glass window",
    "haveto":      "have to",
    "hesheit":     "he/she/it",
    "minemy":      "mine/my",
    "thankyou":    "thank you",
    "weus":        "we/us",
}


#  Backend – env / Gemini / TFLite 

def load_local_env(env_path=ENV_PATH):
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key   = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_gemini_api_key():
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
    raw_words        = [word for word in words_list if word]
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
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.2, "topP": 0.8, "maxOutputTokens": 80},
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

        parts    = candidates[0].get("content", {}).get("parts", [])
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


interpreter  = tf.lite.Interpreter(model_path=str(MODEL_PATH))
interpreter.allocate_tensors()
predict_fn   = interpreter.get_signature_runner("serving_default")

with LABEL_MAP_PATH.open(encoding="utf-8") as f:
    s2p = json.load(f)

p2s = {v: k for k, v in s2p.items()}


def smooth_landmarks(frames, k=5):
    smoothed = []
    for i in range(len(frames)):
        start = max(0, i - k)
        end   = min(len(frames), i + k)
        smoothed.append(np.mean(frames[start:end], axis=0))
    return np.array(smoothed)


mp_holistic = mp.solutions.holistic


def predict_from_frames(frames):
    valid  = ~np.isnan(frames).all(axis=(1, 2))
    frames = frames[valid]

    if len(frames) == 0:
        return "", 0.0

    frames = smooth_landmarks(frames)
    ref    = np.nanmean(frames[:, [17], :], axis=(1, 2), keepdims=True)
    ref[np.isnan(ref)] = 0.5
    frames = frames - ref
    frames = frames / (np.nanstd(frames) + 1e-6)
    xyz    = frames.astype(np.float32)

    output = predict_fn(inputs=xyz)
    logits = output["outputs"]
    probs  = tf.nn.softmax(logits).numpy().squeeze()
    top1   = np.argmax(probs)

    return p2s[int(top1)], float(probs[top1])


#  Drawing primitives

def put_text(img, text, org, scale=0.7, color=None, thickness=1, shadow=False):
    color = color or COLORS["ink"]
    if shadow:
        cv2.putText(img, str(text), (org[0] + 2, org[1] + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, str(text), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def text_size(text, scale=0.7, thickness=1):
    (width, height), baseline = cv2.getTextSize(
        str(text), cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    return width, height, baseline


def text_width(text, scale=0.7, thickness=1):
    return text_size(text, scale, thickness)[0]


def ellipsize_to_width(text, max_width, scale=0.7, thickness=1):
    text    = str(text)
    if text_width(text, scale, thickness) <= max_width:
        return text
    ellipsis = "..."
    if text_width(ellipsis, scale, thickness) > max_width:
        return ""
    low, high, best = 0, len(text), ""
    while low <= high:
        mid       = (low + high) // 2
        candidate = text[:mid].rstrip() + ellipsis
        if text_width(candidate, scale, thickness) <= max_width:
            best = candidate
            low  = mid + 1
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
    parts, current = [], ""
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


def draw_fitted_text(img, text, org, max_width, scale=0.7, min_scale=0.42,
                     color=None, thickness=1, shadow=False):
    scale_to_use = scale
    while scale_to_use > min_scale and text_width(text, scale_to_use, thickness) > max_width:
        scale_to_use -= 0.04
    fitted = ellipsize_to_width(text, max_width, scale_to_use, thickness)
    put_text(img, fitted, org, scale=scale_to_use, color=color, thickness=thickness, shadow=shadow)
    return fitted, scale_to_use


def draw_centered_text(img, text, box, scale=0.56, min_scale=0.38,
                       color=None, thickness=1, shadow=False):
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
        cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0,   0,  90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 0,  90, 180, color, thickness, cv2.LINE_AA)
    if border_color:
        draw_round_rect(img, pt1, pt2, border_color, radius=radius, thickness=1)


def draw_glass_rect(img, pt1, pt2, color=None, alpha=0.74, radius=18, border_color=None):
    color   = color or COLORS["panel"]
    overlay = img.copy()
    draw_round_rect(overlay, pt1, pt2, color, radius=radius)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    if border_color:
        draw_round_rect(img, pt1, pt2, border_color, radius=radius, thickness=1)


def draw_shadow_card(img, pt1, pt2, color=None, alpha=0.90, radius=22, border=False):
    x1, y1 = pt1
    x2, y2 = pt2
    # Drop shadow
    draw_glass_rect(img, (x1 + 6, y1 + 8), (x2 + 6, y2 + 8),
                    color=(6, 4, 12), alpha=0.30, radius=radius)
    # Card body
    draw_glass_rect(img, pt1, pt2, color=color or COLORS["panel"], alpha=alpha,
                    radius=radius,
                    border_color=COLORS["line"] if border else None)




def draw_gradient_background(img):
    """Deep-space gradient with subtle dot-grid HUD texture and rainbow header rule."""
    h, w = img.shape[:2]
    top    = np.array(COLORS["bg_top"],    dtype=np.float32)
    bottom = np.array(COLORS["bg_bottom"], dtype=np.float32)

    for y in range(h):
        t = y / max(h - 1, 1)
        img[y, :] = ((1 - t) * top + t * bottom).astype(np.uint8)

    # Dot-grid texture for HUD feel
    dot_col = (40, 34, 62)
    for gy in range(0, h, 28):
        for gx in range(0, w, 28):
            if gy < h and gx < w:
                img[gy, gx] = dot_col

    # Header bar – darker than the rest
    cv2.rectangle(img, (0, 0), (w, 90), (14, 10, 22), -1)

    # Rainbow gradient rule under header
    c0 = np.array(COLORS["cyan"],  dtype=np.float32)
    c1 = np.array(COLORS["mint"],  dtype=np.float32)
    c2 = np.array(COLORS["coral"], dtype=np.float32)
    for x in range(w):
        t = x / max(w - 1, 1)
        if t < 0.5:
            c = (1 - t * 2) * c0 + (t * 2) * c1
        else:
            c = (1 - (t - 0.5) * 2) * c1 + ((t - 0.5) * 2) * c2
        if 90 < h:
            img[90, x]  = c.astype(np.uint8)
            img[91, x]  = (c * 0.35).astype(np.uint8)   # dim echo


def draw_corner_brackets(img, x1, y1, x2, y2, color, size=22, thickness=2):
    """Futuristic corner-bracket decorators around a region."""
    pts = [
        ((x1, y1 + size), (x1, y1), (x1 + size, y1)),
        ((x2 - size, y1), (x2, y1), (x2, y1 + size)),
        ((x1, y2 - size), (x1, y2), (x1 + size, y2)),
        ((x2 - size, y2), (x2, y2), (x2, y2 - size)),
    ]
    for a, b, c in pts:
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        cv2.line(img, b, c, color, thickness, cv2.LINE_AA)


def pill_width(text, scale=0.52):
    return text_width(text, scale, 1) + 32


def draw_pill(img, text, x, y, color, text_color=None, scale=0.52):
    text_color = text_color or COLORS["dark"]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    width  = pill_width(text, scale=scale)
    height = th + 18
    draw_round_rect(img, (x, y), (x + width, y + height), color, radius=height // 2)
    # Glossy top stripe
    hi_col = tuple(min(255, c + 60) for c in color)
    draw_round_rect(img, (x + 6, y + 2), (x + width - 6, y + 5), hi_col, radius=3)
    put_text(img, text, (x + 16, y + height - 10), scale=scale, color=text_color, thickness=1)
    return x + width


def draw_labeled_block(img, title, body, x, y, w, h, accent=None, body_scale=0.58):
    """Panel card with left accent strip, title, divider, and wrapped body text."""
    draw_shadow_card(img, (x, y), (x + w, y + h), color=COLORS["panel"], alpha=0.95, radius=14)

    # Left accent strip
    accent_color = accent or COLORS["muted"]
    draw_round_rect(img, (x, y + 10), (x + 5, y + h - 10), accent_color, radius=2)

    # Title
    title_x = x + 20
    draw_fitted_text(img, title.upper(), (title_x, y + 28),
                     max_width=w - (title_x - x) - 20,
                     scale=0.39, min_scale=0.32,
                     color=accent_color, thickness=1)

    # Hairline divider
    div_y = y + 36
    cv2.line(img, (x + 14, div_y), (x + w - 14, div_y), COLORS["line"], 1, cv2.LINE_AA)

    # Body text
    body_x     = x + 20
    body_width = w - (body_x - x) - 18
    lh         = max(26, int(body_scale * 44))
    max_lines  = max(1, (h - 54) // lh)
    line_y     = y + 58
    for line in wrap_text_pixels(body, body_width, scale=body_scale, thickness=1, max_lines=max_lines):
        put_text(img, line, (body_x, line_y), scale=body_scale,
                 color=COLORS["ink"], thickness=1, shadow=True)
        line_y += lh


def draw_confidence_bar(img, x, y, w, value):
    """Glossy pill-shaped confidence bar with threshold marker and highlight."""
    value  = max(0.0, min(1.0, float(value)))
    bar_h  = 14

    # Track
    draw_round_rect(img, (x, y), (x + w, y + bar_h), (40, 34, 60), radius=7)

    # Fill
    fill_w = int(w * value)
    if fill_w > 0:
        fill_w = max(fill_w, 14)
        bar_col = (
            COLORS["red"]   if value < CONFIDENCE_THRESHOLD else
            COLORS["amber"] if value < 0.6                  else
            COLORS["mint"]
        )
        draw_round_rect(img, (x, y), (x + fill_w, y + bar_h), bar_col, radius=7)
        # Glossy highlight
        hi = tuple(min(255, c + 80) for c in bar_col)
        if fill_w > 10:
            draw_round_rect(img, (x + 3, y + 2), (x + fill_w - 3, y + 5), hi, radius=3)

    # Threshold tick mark
    tx = x + int(w * CONFIDENCE_THRESHOLD)
    cv2.line(img, (tx, y - 3), (tx, y + bar_h + 3), COLORS["muted"], 1, cv2.LINE_AA)


def resize_to_cover(frame, target_w, target_h):
    h, w       = frame.shape[:2]
    target_r   = target_w / target_h
    frame_r    = w / h
    if frame_r > target_r:
        new_w = int(h * target_r)
        x1    = max(0, (w - new_w) // 2)
        frame = frame[:, x1:x1 + new_w]
    else:
        new_h = int(w / target_r)
        y1    = max(0, (h - new_h) // 2)
        frame = frame[y1:y1 + new_h, :]
    return cv2.resize(frame, (target_w, target_h))


def draw_control_chip(img, key, label, x, y, w, accent):
    draw_glass_rect(img, (x, y), (x + w, y + 34), color=COLORS["panel_soft"],
                    alpha=0.78, radius=12, border_color=(84, 78, 110))
    draw_round_rect(img, (x + 6, y + 6), (x + 32, y + 28), accent, radius=8)
    draw_fitted_text(img, key,   (x + 14, y + 23), max_width=16,    scale=0.48, min_scale=0.42, color=COLORS["dark"])
    draw_fitted_text(img, label, (x + 40, y + 23), max_width=w - 46, scale=0.42, min_scale=0.32, color=COLORS["ink"])


def draw_action_button(img, action, title, subtitle, x, y, w, h, accent, active=True):
    BUTTON_AREAS[action] = (x, y, x + w, y + h)

    if active:
        # Outer glow ring
        glow = tuple(c // 3 for c in accent)
        draw_round_rect(img, (x - 2, y - 2), (x + w + 2, y + h + 2), glow, radius=14, thickness=2)
        # Button fill
        draw_glass_rect(img, (x, y), (x + w, y + h), color=accent, alpha=0.97, radius=12)
        # Glossy top highlight
        hi = tuple(min(255, c + 90) for c in accent)
        draw_round_rect(img, (x + 8, y + 2), (x + w - 8, y + 6), hi, radius=4)
        text_color = COLORS["dark"]
        tk         = 2
    else:
        draw_glass_rect(img, (x, y), (x + w, y + h), color=COLORS["panel_soft"], alpha=0.85, radius=12)
        draw_round_rect(img, (x, y), (x + w, y + h), COLORS["line"], radius=12, thickness=1)
        text_color = COLORS["muted"]
        tk         = 1

    draw_centered_text(img, title,
                       (x + 8, y + 4, x + w - 8, y + h - 4),
                       scale=0.56, min_scale=0.38,
                       color=text_color, thickness=tk, shadow=not active)




def compose_dashboard(frame, current_word, current_conf, sentence_words,
                      llm_sentence, llm_status, live_enabled):
    BUTTON_AREAS.clear()
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    draw_gradient_background(canvas)

    # HEADER 
    # Logo badge: outlined ring + initials
    cv2.circle(canvas, (52, 44), 28, COLORS["mint"], -1)
    cv2.circle(canvas, (52, 44), 22, (16, 12, 28), -1)
    put_text(canvas, "SB", (38, 52), scale=0.62, color=COLORS["mint"], thickness=2)

    put_text(canvas, "SignBridge  AI",          (96, 46), scale=0.82, color=COLORS["ink"],   thickness=2, shadow=True)
    put_text(canvas, "Real-Time Sign Language Translator", (96, 68), scale=0.38, color=COLORS["muted"], thickness=1)

    # Live mode indicator dot + pill
    pill_x = 650
    if live_enabled:
        cv2.circle(canvas, (640, 44), 7, COLORS["red"], -1)
        cv2.circle(canvas, (640, 44), 10, tuple(c // 3 for c in COLORS["red"]), -1, cv2.LINE_AA)
    mode_label = " LIVE " if live_enabled else " PAUSED "
    mode_color = COLORS["mint"] if live_enabled else COLORS["amber"]
    pill_end   = draw_pill(canvas, mode_label, pill_x, 26, mode_color, text_color=COLORS["dark"], scale=0.48)

    draw_pill(canvas, "TFLite Pipeline", pill_end + 8, 26, COLORS["panel_soft"],
              text_color=COLORS["ink"], scale=0.46)

    api_ready = "Gemini Ready" if get_gemini_api_key() else "API Key Missing"
    api_color = COLORS["green"] if get_gemini_api_key() else COLORS["red"]
    api_w     = pill_width(api_ready, scale=0.48)
    draw_pill(canvas, api_ready, 1248 - api_w, 26, api_color,
              text_color=COLORS["dark"] if get_gemini_api_key() else COLORS["ink"], scale=0.48)

    #HERO CAMERA PANEL
    hero_x, hero_y, hero_w, hero_h = 32, 100, 812, 582
    draw_shadow_card(canvas, (hero_x, hero_y),
                     (hero_x + hero_w, hero_y + hero_h), radius=18)

    # Panel heading
    put_text(canvas, "LIVE CAPTURE", (hero_x + 26, hero_y + 32), scale=0.38, color=COLORS["muted"], thickness=1)
    put_text(canvas, "Gesture Stream", (hero_x + 26, hero_y + 60), scale=0.84, color=COLORS["ink"],   thickness=2, shadow=True)
    # Heading underline
    cv2.line(canvas, (hero_x + 26, hero_y + 68), (hero_x + 228, hero_y + 68), COLORS["mint"], 2, cv2.LINE_AA)

    draw_pill(canvas, "60-frame buffer",
              hero_x + hero_w - 314, hero_y + 28,
              COLORS["panel_soft"], text_color=COLORS["subtle"], scale=0.40)

    # Video feed
    video_x, video_y = hero_x + 22, hero_y + 82
    video_w, video_h = hero_w - 44, 418
    video = resize_to_cover(frame, video_w, video_h)
    video = cv2.flip(video, 1)
    canvas[video_y:video_y + video_h, video_x:video_x + video_w] = video

    # Corner bracket decorators
    bracket_col = COLORS["mint"] if live_enabled else COLORS["muted"]
    draw_corner_brackets(canvas, video_x, video_y,
                         video_x + video_w, video_y + video_h,
                         bracket_col, size=26, thickness=2)

    # REC badge top-right of video, only when live
    if live_enabled:
        rec_x, rec_y = video_x + video_w - 98, video_y + 14
        draw_glass_rect(canvas, (rec_x - 6, rec_y - 10),
                        (rec_x + 82, rec_y + 12),
                        color=COLORS["dark"], alpha=0.82, radius=8)
        cv2.circle(canvas, (rec_x + 4, rec_y + 1), 5, COLORS["red"], -1)
        put_text(canvas, "REC", (rec_x + 14, rec_y + 6), scale=0.40, color=COLORS["red"], thickness=2)

    # Word overlay (bottom of video)
    overlay_y = video_y + video_h - 98
    draw_glass_rect(canvas,
                    (video_x + 12, overlay_y),
                    (video_x + video_w - 12, video_y + video_h - 10),
                    color=COLORS["dark"], alpha=0.88, radius=12)
    # Left accent strip on overlay
    draw_round_rect(canvas,
                    (video_x + 12, overlay_y + 8),
                    (video_x + 17, video_y + video_h - 18),
                    COLORS["mint"], radius=2)

    display_word = current_word or ("Click Start" if not live_enabled else "Detecting...")
    draw_fitted_text(canvas, display_word,
                     (video_x + 36, overlay_y + 60),
                     max_width=video_w - 330,
                     scale=1.04, min_scale=0.60,
                     color=COLORS["ink"], thickness=2, shadow=True)

    # Confidence meter (right side of overlay)
    meter_x = video_x + video_w - 252
    draw_glass_rect(canvas,
                    (meter_x, overlay_y + 12),
                    (video_x + video_w - 28, overlay_y + 82),
                    color=COLORS["panel"], alpha=0.94, radius=10)
    put_text(canvas, "CONFIDENCE", (meter_x + 14, overlay_y + 34), scale=0.38, color=COLORS["muted"], thickness=1)
    pct       = int(current_conf * 100)
    conf_col  = COLORS["mint"] if current_conf >= CONFIDENCE_THRESHOLD else COLORS["amber"]
    put_text(canvas, f"{pct}%", (video_x + video_w - 88, overlay_y + 36), scale=0.58, color=conf_col, thickness=2)
    draw_confidence_bar(canvas, meter_x + 14, overlay_y + 50, 184, current_conf)

    # Hero panel footer
    footer_y = hero_y + hero_h - 38
    put_text(canvas, "Model output:", (hero_x + 26, footer_y), scale=0.40, color=COLORS["subtle"], thickness=1)
    draw_fitted_text(canvas,
                     current_word or ("Paused – press Start" if not live_enabled else "Waiting for movement"),
                     (hero_x + 132, footer_y),
                     max_width=hero_w - 308,
                     scale=0.50, min_scale=0.36,
                     color=COLORS["ink"], shadow=True)

    #RIGHT INFO PANELS
    panel_x, panel_w = 872, 376

    # Detected Sign
    draw_labeled_block(canvas, "Detected Sign",
                       current_word or "Waiting for a confident sign",
                       panel_x, 100, panel_w, 122,
                       accent=COLORS["mint"], body_scale=0.62)
    put_text(canvas, f"{current_conf:.2f}",
             (panel_x + panel_w - 70, 200), scale=0.48, color=COLORS["ink"], thickness=2)
    draw_confidence_bar(canvas, panel_x + 36, 188, 242, current_conf)

    # Gloss Stream
    words_text = (" / ".join(clean_gloss(w) for w in sentence_words)
                  if sentence_words else "No glosses captured yet")
    draw_labeled_block(canvas, "Gloss Stream", words_text,
                       panel_x, 236, panel_w, 136,
                       accent=COLORS["green"], body_scale=0.54)

    # AI Sentence
    sentence_text = llm_sentence or "Awaiting generated sentence"
    draw_labeled_block(canvas, "AI Sentence", sentence_text,
                       panel_x, 386, panel_w, 160,
                       accent=COLORS["cyan"], body_scale=0.54)

    # ACTION BUTTONS
    controls_y = 560
    draw_shadow_card(canvas, (panel_x, controls_y), (panel_x + panel_w, 706),
                     color=COLORS["panel"], alpha=0.94, radius=18)

    put_text(canvas, "ACTIONS", (panel_x + 20, controls_y + 26), scale=0.39, color=COLORS["muted"], thickness=1)
    status = llm_status or "Ready"
    draw_fitted_text(canvas, status, (panel_x + 112, controls_y + 26),
                     max_width=panel_w - 130, scale=0.36, min_scale=0.30,
                     color=COLORS["muted"], shadow=True)
    cv2.line(canvas, (panel_x + 14, controls_y + 33),
             (panel_x + panel_w - 14, controls_y + 33), COLORS["line"], 1, cv2.LINE_AA)

    toggle_title = "Stop"  if live_enabled else "Start"
    toggle_sub   = "Pause" if live_enabled else "Begin live"
    btn_w, btn_h, gap = 168, 46, 10
    left_x  = panel_x + 16
    right_x = left_x + btn_w + gap
    row1_y  = controls_y + 44
    row2_y  = row1_y + btn_h + 8

    draw_action_button(canvas, "toggle_live", toggle_title, toggle_sub,
                       left_x, row1_y, btn_w, btn_h, COLORS["mint"])
    draw_action_button(canvas, "generate", "Gemini", "Generate",
                       right_x, row1_y, btn_w, btn_h, COLORS["cyan"],
                       active=bool(sentence_words))
    draw_action_button(canvas, "undo", "Undo", "Last sign",
                       left_x, row2_y, btn_w, btn_h, COLORS["amber"],
                       active=bool(sentence_words))
    draw_action_button(canvas, "clear", "Clear", "Reset",
                       right_x, row2_y, btn_w, btn_h, COLORS["coral"])

    # Quit button (top-right of camera panel)
    draw_action_button(canvas, "quit", "Quit", "Exit",
                       hero_x + hero_w - 104, hero_y + 26, 82, 38, COLORS["coral"])

    # KEYBOARD SHORTCUTS
    hints = [("SPACE", "Start/Stop"), ("G", "Generate"), ("BKSP", "Undo"), ("C", "Clear"), ("Q", "Quit")]
    chip_x = hero_x + 4
    hints_y = 688
    for key_lbl, act_lbl in hints:
        kw  = text_width(key_lbl, 0.36, 1) + 10
        aw  = text_width(act_lbl, 0.36, 1)
        cw  = kw + aw + 24
        # Chip background
        draw_glass_rect(canvas, (chip_x, hints_y), (chip_x + cw, hints_y + 22),
                        color=COLORS["panel_soft"], alpha=0.65, radius=6)
        # Key badge
        draw_round_rect(canvas, (chip_x + 2, hints_y + 2),
                        (chip_x + kw + 2, hints_y + 20), COLORS["glass"], radius=4)
        put_text(canvas, key_lbl, (chip_x + 5, hints_y + 16), scale=0.36, color=COLORS["cyan"], thickness=1)
        # Action label
        put_text(canvas, act_lbl, (chip_x + kw + 8, hints_y + 16), scale=0.36, color=COLORS["muted"], thickness=1)
        chip_x += cw + 6

    return canvas


#  Landmark extraction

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


#  Main loop

def run_continuous():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera not available. Please check your webcam permissions.")
        return

    sentence_words = []
    llm_state      = {"sentence": "", "status": "Ready", "busy": False}
    buffer         = []
    frame_count    = 0
    current_word   = ""
    current_conf   = 0.0
    live_enabled   = False

    def start_sentence_generation(words_snapshot):
        if llm_state["busy"]:
            return
        if not words_snapshot:
            llm_state["status"] = "Capture signs before generating a sentence."
            return
        llm_state["busy"]   = True
        llm_state["status"] = "Generating sentence with Gemini..."

        def worker():
            sentence = generate_sentence_from_llm(words_snapshot)
            llm_state["sentence"] = sentence
            llm_state["status"]   = f"Generated at {strftime('%H:%M:%S')}"
            llm_state["busy"]     = False

        threading.Thread(target=worker, daemon=True).start()

    def clear_session():
        nonlocal sentence_words, buffer, frame_count, current_word, current_conf
        sentence_words = []
        buffer         = []
        frame_count    = 0
        current_word   = ""
        current_conf   = 0.0
        llm_state["sentence"] = ""
        llm_state["status"]   = "Session cleared."

    def undo_last_word():
        if sentence_words:
            removed = sentence_words.pop()
            llm_state["status"] = f"Removed '{clean_gloss(removed)}' from gloss stream."
        else:
            llm_state["status"] = "No glosses to undo."

    def toggle_live():
        nonlocal live_enabled, buffer, frame_count, current_word, current_conf
        live_enabled = not live_enabled
        buffer       = []
        frame_count  = 0
        current_word = ""
        current_conf = 0.0
        llm_state["status"] = ("Live translation started."
                                if live_enabled else "Live translation paused.")

    def handle_action(action):
        if   action == "toggle_live": toggle_live()
        elif action == "generate":    start_sentence_generation(sentence_words.copy())
        elif action == "undo":        undo_last_word()
        elif action == "clear":       clear_session()
        elif action == "quit":        llm_state["quit_requested"] = True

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
                results   = holistic.process(frame_rgb)
                lm        = extract_landmarks(results)
                buffer.append(lm)
                if len(buffer) > BUFFER_SIZE:
                    buffer.pop(0)
                frame_count += 1

                if len(buffer) >= BUFFER_SIZE and frame_count % PRED_INTERVAL == 0:
                    frames_np    = np.array(buffer)
                    word, conf   = predict_from_frames(frames_np)
                    current_word = word
                    current_conf = conf
                    if conf > CONFIDENCE_THRESHOLD and word != "":
                        if len(sentence_words) == 0 or sentence_words[-1] != word:
                            sentence_words.append(word)

            dashboard = compose_dashboard(
                frame, current_word, current_conf,
                sentence_words, llm_state["sentence"],
                llm_state["status"], live_enabled,
            )
            cv2.imshow(WINDOW_TITLE, dashboard)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):  toggle_live()
            if key == ord("g"):  start_sentence_generation(sentence_words.copy())
            if key in (8, 127):  undo_last_word()
            if key == ord("c"):  clear_session()
            if key == ord("q") or llm_state.get("quit_requested"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_continuous()
