"""
Etapa 1: vídeos -> sequências de landmarks (.npz).

Estrutura esperada:
    dados/videos/h/*.mp4
    dados/videos/j/*.mp4
    ...
Saída:
    dados/landmarks/h/*.npz   (cada um com lm=(n,21,3) e fps)

Uso:  python extract_landmarks.py
"""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MIN_FRAMES = 8
MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def ensure_model():
    if not MODEL_PATH.exists():
        import urllib.request
        print(f"Baixando modelo hand_landmarker.task para {MODEL_PATH}...")
        urllib.request.urlretrieve(MODEL_URL, str(MODEL_PATH))


def read_video(path: Path):
    ensure_model()
    frames = []
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((frame_idx / max(fps, 1.0)) * 1000)
            res = landmarker.detect_for_video(mp_image, timestamp_ms)

            if res.hand_landmarks:
                pts = res.hand_landmarks[0]
                frames.append(np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32))
            else:
                frames.append(None)
            frame_idx += 1
    cap.release()
    return frames, float(fps)


def clean(frames):
    """Corta pontas sem mão e interpola buracos no meio. Retorna (n,21,3) ou None."""
    valid = [i for i, f in enumerate(frames) if f is not None]
    if len(valid) < MIN_FRAMES:
        return None
    frames = frames[valid[0]: valid[-1] + 1]
    arr = np.stack([f if f is not None else np.full((21, 3), np.nan, np.float32) for f in frames])
    flat = arr.reshape(len(arr), -1)
    x = np.arange(len(flat))
    ok = ~np.isnan(flat[:, 0])
    for j in range(flat.shape[1]):
        flat[:, j] = np.interp(x, x[ok], flat[ok, j])
    return flat.reshape(-1, 21, 3).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="dados/videos")
    ap.add_argument("--out", default="dados/landmarks")
    args = ap.parse_args()

    for letter_dir in sorted(p for p in Path(args.videos).iterdir() if p.is_dir()):
        letter = letter_dir.name.lower()
        out_dir = Path(args.out) / letter
        out_dir.mkdir(parents=True, exist_ok=True)
        durations, skipped = [], 0
        for v in sorted(letter_dir.iterdir()):
            if v.suffix.lower() not in EXTS:
                continue
            frames, fps = read_video(v)
            lm = clean(frames)
            if lm is None:
                skipped += 1
                print(f"  [descartado] {v.name}: mão detectada em poucos frames")
                continue
            np.savez(out_dir / f"{v.stem}.npz", lm=lm, fps=fps)
            durations.append(len(lm) / fps)
        if durations:
            d = np.array(durations)
            print(f"{letter}: {len(d)} ok, {skipped} descartados | duração (s) "
                  f"mediana={np.median(d):.2f} min={d.min():.2f} max={d.max():.2f}")
        else:
            print(f"{letter}: nenhum vídeo aproveitado")


if __name__ == "__main__":
    main()
