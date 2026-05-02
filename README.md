# SignBridge: Real-Time Sign Language Translation

SignBridge is a polished Python application for real-time sign language recognition and natural-language sentence generation. It uses the existing TFLite prediction pipeline in this project and adds a professional OpenCV dashboard plus a safer Gemini API integration layer.

## Key Features

- Real-time webcam-based sign recognition with MediaPipe landmarks.
- Existing `model-1.tflite` classifier and label map preserved.
- Clean dashboard with live camera feed, confidence meter, recognized glosses, generated sentence, and keyboard controls.
- Gemini sentence generation with improved prompt engineering.
- Safe API key loading from `.env` without hardcoding keys in Python.
- Clean launcher through `python app.py`.

## Project Structure

```text
sign_language_python/
  app.py
  camera_test_2 (1).py
  model-1.tflite
  sign_to_prediction_index_map.json
  requirements.txt
  .env.example
```

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Create your local `.env` file:

```powershell
copy .env.example .env
```

Then edit `.env` and set:

```env
GEMINI_API_KEY=your_real_key_here
```

The app also supports `GOOGLE_API_KEY` and the existing typo `EMINI_API_KEY`, but `GEMINI_API_KEY` is the recommended professional name.

## Run

```powershell
python app.py
```

You can also run the original script directly:

```powershell
python "camera_test_2 (1).py"
```

## Controls

Use the on-screen buttons or keyboard shortcuts:

- `Start` / `Space`: Start or pause live translation.
- `Gemini` / `G`: Generate an English sentence from the captured sign glosses.
- `Undo` / `Backspace`: Remove the last captured gloss.
- `Clear` / `C`: Clear the current session.
- `Quit` / `Q`: Quit the application.

## Prediction Pipeline

The core prediction flow is intentionally preserved:

- MediaPipe landmark tensor shape stays `(543, 3)`.
- Frame buffer and interval logic stay `60` frames and every `15` frames.
- Landmark smoothing, normalization, TFLite signature runner, softmax, and top-1 output logic are unchanged.
- Confidence-based word capture still uses a `0.30` threshold.

The new work sits around the pipeline: UI presentation, environment configuration, and Gemini sentence generation.

## Troubleshooting

- If the dashboard says `API Key Missing`, add `GEMINI_API_KEY=...` to `.env`.
- If Gemini rejects the request, check that the key is valid and has access to the selected model.
- If the camera does not open, check webcam permissions and make sure no other app is using the webcam.
