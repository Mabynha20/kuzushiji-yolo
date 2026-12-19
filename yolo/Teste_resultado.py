"""
Roda o modelo treinado em uma ou mais imagens e salva o resultado com as caixas desenhadas.

Uso:
  python yolo/Teste_resultado.py --imagens pagina1.jpg pagina2.jpg
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

parser = argparse.ArgumentParser(description="Inferência do YOLO em páginas Kuzushiji")
parser.add_argument("--pesos", default="yolo/Treinamento/weights/best.pt", help="Arquivo .pt do modelo")
parser.add_argument("--imagens", nargs="+", required=True, help="Uma ou mais imagens")
parser.add_argument("--conf", type=float, default=0.25, help="Confiança mínima")
parser.add_argument("--saida", default="resultados", help="Pasta onde as imagens serão salvas")
args = parser.parse_args()

model = YOLO(args.pesos)
Path(args.saida).mkdir(exist_ok=True)

results = model(args.imagens, conf=args.conf)

for imagem, result in zip(args.imagens, results):
    caixas = result.boxes
    print(f"{imagem}: {len(caixas)} caracteres e selos detectados")
    result.save(filename=str(Path(args.saida) / f"resultado_{Path(imagem).stem}.jpg"))
