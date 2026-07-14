import os
import csv
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

# Configuração 
PASTA_ENTRADA = "dataset_videos"
PASTA_SAIDA = "dataset_landmarks"
NUM_LANDMARKS = 21          
MODELO_PATH = "hand_landmarker.task"
MODELO_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
EXTENSOES_VALIDAS = (".mp4", ".mov", ".avi")


def garantir_modelo_baixado():
    """Baixa o modelo do MediaPipe se ele ainda não existir localmente."""
    if not os.path.exists(MODELO_PATH):
        print("Baixando modelo hand_landmarker.task (primeira execução)...")
        urllib.request.urlretrieve(MODELO_URL, MODELO_PATH)
        print("Modelo baixado com sucesso.")


def criar_landmarker():
    """Cria o detector de landmarks configurado para processar vídeo."""
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODELO_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,  # alfabeto manual de Libras usa uma mão
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return vision.HandLandmarker.create_from_options(options)


def extrair_landmarks_de_video(caminho_video, landmarker):
    """
    Processa um vídeo frame a frame e retorna:
      - sequencia: array numpy de shape (num_frames, 21, 3)
        Frames sem detecção de mão viram um array de zeros.
      - total_frames: quantos frames o vídeo tinha
      - frames_com_mao: em quantos frames a mão foi detectada
    """
    cap = cv2.VideoCapture(caminho_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    sequencia = []
    frames_com_mao = 0
    total_frames = 0
    indice_frame = 0

    while cap.isOpened():
        sucesso, frame = cap.read()
        if not sucesso:
            break

        total_frames += 1
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        timestamp_ms = int((indice_frame / fps) * 1000)
        resultado = landmarker.detect_for_video(mp_image, timestamp_ms)
        indice_frame += 1

        if resultado.hand_landmarks:
            pontos_frame = [
                [lm.x, lm.y, lm.z] for lm in resultado.hand_landmarks[0]
            ]
            frames_com_mao += 1
        else:
            pontos_frame = [[0.0, 0.0, 0.0]] * NUM_LANDMARKS

        sequencia.append(pontos_frame)

    cap.release()
    sequencia = np.array(sequencia, dtype=np.float32)
    return sequencia, total_frames, frames_com_mao


def listar_pastas_de_letras(pasta_entrada):
    """Retorna a lista de subpastas de PASTA_ENTRADA, cada uma sendo uma letra."""
    return sorted(
        nome for nome in os.listdir(pasta_entrada)
        if os.path.isdir(os.path.join(pasta_entrada, nome))
    )


def main():
    if not os.path.isdir(PASTA_ENTRADA):
        print(f"Pasta '{PASTA_ENTRADA}' não encontrada. "
              f"Organize os vídeos em '{PASTA_ENTRADA}/<LETRA>/*.mp4' e rode de novo.")
        return

    letras = listar_pastas_de_letras(PASTA_ENTRADA)
    if not letras:
        print(f"Nenhuma subpasta de letra encontrada dentro de '{PASTA_ENTRADA}'.")
        return

    garantir_modelo_baixado()
    linhas_resumo = []

    for letra in letras:
        pasta_videos_letra = os.path.join(PASTA_ENTRADA, letra)
        pasta_saida_letra = os.path.join(PASTA_SAIDA, letra)
        os.makedirs(pasta_saida_letra, exist_ok=True)

        videos = sorted(
            f for f in os.listdir(pasta_videos_letra)
            if f.lower().endswith(EXTENSOES_VALIDAS)
        )

        if not videos:
            print(f"[{letra}] nenhum vídeo encontrado, pulando.")
            continue

        print(f"\n=== Letra {letra}: {len(videos)} vídeo(s) ===")

        for nome_video in videos:
            caminho_video = os.path.join(pasta_videos_letra, nome_video)
            nome_base = os.path.splitext(nome_video)[0]

            landmarker = criar_landmarker()
            try:
                sequencia, total_frames, frames_com_mao = extrair_landmarks_de_video(
                    caminho_video, landmarker
                )
            finally:
                landmarker.close()

            caminho_saida = os.path.join(pasta_saida_letra, f"{nome_base}.npy")
            np.save(caminho_saida, sequencia)

            taxa_deteccao = (frames_com_mao / total_frames * 100) if total_frames else 0
            linhas_resumo.append({
                "letra": letra,
                "video": nome_video,
                "total_frames": total_frames,
                "frames_com_mao_detectada": frames_com_mao,
                "taxa_deteccao_pct": round(taxa_deteccao, 1),
                "shape_salvo": str(sequencia.shape),
            })

            print(f"  {nome_video}: {total_frames} frames, "
                  f"mão detectada em {frames_com_mao} ({taxa_deteccao:.1f}%)")

    if not linhas_resumo:
        print("Nenhum vídeo foi processado.")
        return

    caminho_csv = "resumo_extracao.csv"
    with open(caminho_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=linhas_resumo[0].keys())
        writer.writeheader()
        writer.writerows(linhas_resumo)

    # média de detecção por letra, pra facilitar a leitura do resultado
    print("\n=== Resumo por letra ===")
    for letra in letras:
        taxas = [l["taxa_deteccao_pct"] for l in linhas_resumo if l["letra"] == letra]
        if taxas:
            print(f"  {letra}: média de {sum(taxas)/len(taxas):.1f}% "
                  f"de detecção em {len(taxas)} vídeo(s)")

    print(f"\nConcluído! Resumo salvo em '{caminho_csv}'.")
    print("Verifique a coluna 'taxa_deteccao_pct': valores baixos indicam "
          "vídeos onde o MediaPipe teve dificuldade de detectar a mão.")


if __name__ == "__main__":
    main()