"""
Treino do YOLO para detecção de caracteres Kuzushiji.

O projeto foi treinado em duas etapas:

1) Detecção (2 classes: Kuzushiji e Seal), partindo do yolov8m.pt:
   python yolo/Treinamento.py --data "yolo/Kuzushiji Character and Seal Detection/meta.yaml" \
       --model yolov8m.pt --epochs 500 --imgsz 640 --batch 16 --lr0 0.001 --patience 20 --amp --name Treinamento

2) Fine-tuning no dataset do Kaggle (4781 classes, uma por caractere), partindo dos pesos da etapa 1:
   python yolo/Treinamento.py --data yolo/Aprimoramento/data.yaml \
       --model yolo/Treinamento/weights/best.pt --epochs 200 --imgsz 416 --batch 8 --lr0 0.0005 \
       --patience 15 --cache --cos-lr --name Fine_Tuning

Obs.: com o optimizer padrão ("auto"), o Ultralytics ignora o lr0 e calcula a taxa de aprendizado sozinho.
"""

import argparse
import multiprocessing as mp
from pathlib import Path

from ultralytics import YOLO


def treinar_modelo(args):
    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        lr0=args.lr0,
        project=str(Path(__file__).resolve().parent),  # salva dentro da pasta yolo/
        name=args.name,
        exist_ok=True,
        device=args.device,
        workers=0,
        amp=args.amp,
        cache=args.cache,
        cos_lr=args.cos_lr,
        seed=0,
        deterministic=True,
    )

    print("\nTreino concluído!")
    print(f"Melhor modelo: {results.save_dir}/weights/best.pt")


if __name__ == "__main__":
    mp.freeze_support()

    parser = argparse.ArgumentParser(description="Treino do YOLO para Kuzushiji")
    parser.add_argument("--data", required=True, help="Arquivo .yaml do dataset")
    parser.add_argument("--model", default="yolov8m.pt", help="Pesos iniciais")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--amp", action="store_true", help="Precisão mista (usada na etapa 1)")
    parser.add_argument("--cache", action="store_true", help="Guarda as imagens na memória (usado na etapa 2)")
    parser.add_argument("--cos-lr", action="store_true", help="Taxa de aprendizado em cosseno (usada na etapa 2)")
    parser.add_argument("--name", default="Treinamento", help="Pasta de saída dentro de yolo/")
    parser.add_argument("--device", default="0", help="GPU (0) ou cpu")

    treinar_modelo(parser.parse_args())
