"""
Etapa 3: reconhecimento em tempo real pela webcam.

Uso:  python realtime.py
      python realtime.py --threshold 0.85 --mirror
Tecle 'q' para sair.
"""
import argparse
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from common import N_FEATURES, TCN, landmarks_to_features, resample

MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

# Conexões entre landmarks da mão (pares de índices)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]


def ensure_model():
    if not MODEL_PATH.exists():
        import urllib.request
        print(f"Baixando modelo hand_landmarker.task para {MODEL_PATH}...")
        urllib.request.urlretrieve(MODEL_URL, str(MODEL_PATH))


def draw_landmarks(frame, pts_norm):
    """Desenha os 21 landmarks e as conexões da mão no frame."""
    h, w = frame.shape[:2]
    pts_px = [(int(p.x * w), int(p.y * h)) for p in pts_norm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts_px[a], pts_px[b], (0, 220, 0), 2)
    for x, y in pts_px:
        cv2.circle(frame, (x, y), 4, (255, 255, 255), -1)
        cv2.circle(frame, (x, y), 4, (0, 180, 0), 1)


def main():
    ensure_model()

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model.pt")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--mirror", action="store_true",
                    help="espelha a imagem (use se os vídeos de treino foram gravados espelhados)")
    args = ap.parse_args()

    ck = torch.load(args.model, map_location="cpu")
    classes, T, win = ck["classes"], ck["T"], ck["window_seconds"]
    gesture_model = TCN(N_FEATURES, len(classes))
    gesture_model.load_state_dict(ck["state"])
    gesture_model.eval()

    # Estado compartilhado entre o callback do MediaPipe e o loop principal.
    # "consumed" impede que o mesmo resultado seja adicionado ao buffer mais de uma vez
    # entre dois callbacks consecutivos (o loop principal roda mais rápido que o MediaPipe).
    latest = {"landmarks": None, "landmarks_raw": None, "timestamp": 0.0, "consumed": True}
    lock = threading.Lock()

    def on_result(result, output_image, timestamp_ms):
        with lock:
            if result.hand_landmarks:
                pts = result.hand_landmarks[0]
                latest["landmarks"] = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)
                latest["landmarks_raw"] = pts
                latest["timestamp"] = timestamp_ms / 1000.0
            else:
                latest["landmarks"] = None
                latest["landmarks_raw"] = None
            latest["consumed"] = False  # novo resultado disponível

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        result_callback=on_result,
    )

    buf = deque()                 # (timestamp, landmarks (21,3))
    recent = deque(maxlen=5)      # votação temporal simples para estabilizar
    last_seen, label, conf = 0.0, "", 0.0
    cap = cv2.VideoCapture(args.camera)
    frame_idx = 0

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            now = time.time()
            timestamp_ms = int(now * 1000)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            landmarker.detect_async(mp_image, timestamp_ms)

            with lock:
                new_result = not latest["consumed"]
                lm_arr = latest["landmarks"]
                lm_raw = latest["landmarks_raw"]
                if new_result:
                    latest["consumed"] = True  # marca como consumido agora

            if new_result:
                if lm_arr is not None:
                    draw_landmarks(frame, lm_raw)
                    buf.append((now, lm_arr))
                    last_seen = now
                elif now - last_seen > 0.4:        # mão sumiu: limpa o estado
                    buf.clear()
                    recent.clear()
                    label = ""
            elif lm_arr is not None:
                # Ainda aguardando novo callback — só redesenha, não duplica no buffer
                draw_landmarks(frame, lm_raw)

            while buf and now - buf[0][0] > win:   # mantém só os últimos `win` segundos
                buf.popleft()

            if len(buf) >= 8 and buf[-1][0] - buf[0][0] >= 0.6 * win:
                lm_stack = np.stack([b[1] for b in buf])
                x = resample(landmarks_to_features(lm_stack), T)
                with torch.no_grad():
                    probs = torch.softmax(gesture_model(torch.from_numpy(x)[None]), dim=1)[0]
                conf, idx = probs.max(0)
                recent.append(int(idx) if conf >= args.threshold else -1)
                if len(recent) == recent.maxlen and len(set(recent)) == 1 and recent[0] != -1:
                    label = classes[recent[0]].upper()
                else:
                    label = ""

            text = f"{label}  ({float(conf):.2f})" if label else "..."
            cv2.putText(frame, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 3)
            cv2.imshow("Libras - letras dinamicas", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
