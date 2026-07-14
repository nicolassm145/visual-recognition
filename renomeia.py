import os

pasta = r"C:\Users\Nicolas\Desktop\visual-recognition\dataset_videos"

extensoes_video = (".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".webm")

videos = sorted(
    [arquivo for arquivo in os.listdir(pasta)
     if arquivo.lower().endswith(extensoes_video)]
)

for i, video in enumerate(videos, start=1):
    extensao = os.path.splitext(video)[1]
    novo_nome = f"rep{i:02d}{extensao}"

    caminho_antigo = os.path.join(pasta, video)
    caminho_novo = os.path.join(pasta, novo_nome)

    os.rename(caminho_antigo, caminho_novo)

    print(f"{video} -> {novo_nome}")

print("Renomeação concluída!")