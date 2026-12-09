"""Converte os pesos .pth do notebook para ONNX, para rodar no navegador (GitHub Pages).

Uso:  python site/exportar_onnx.py PASTA_COM_PTH site/modelos

Para cada arquivo .pth encontrado: recria a arquitetura exatamente como no notebook,
carrega os pesos, exporta para ONNX e confere se o ONNX dá a mesma resposta do PyTorch.
Gera também modelos.json, a lista de modelos que o site mostra.
"""
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from torchvision import models

N_CLASSES = 12


def bloco(entrada, saida):
    return nn.Sequential(
        nn.Conv2d(entrada, saida, kernel_size=3, padding=1),
        nn.BatchNorm2d(saida),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class CNNSimples(nn.Module):
    # Cópia exata da classe do notebook (os nomes dos atributos precisam bater com o .pth)
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(bloco(3, 32), bloco(32, 64), bloco(64, 128), bloco(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classificador = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classificador(self.pool(self.features(x)))


def resnet(construtor):
    def criar():
        m = construtor(weights=None)
        m.fc = nn.Linear(m.fc.in_features, N_CLASSES)
        return m
    return criar


# id, nome mostrado, arquivo .pth, acurácia no teste, arquitetura
MODELOS = [
    ("resnet18", "ResNet18 pré-treinada", "melhor_resnet18.pth", 96.99, resnet(models.resnet18)),
    ("resnet50", "ResNet50 pré-treinada", "melhor_resnet50.pth", 98.15, resnet(models.resnet50)),
    ("resnet18_do_zero", "ResNet18 do zero", "melhor_resnet18_do_zero.pth", 90.36, resnet(models.resnet18)),
    ("cnn_simples", "CNN simples", "melhor_cnn_simples.pth", 82.57, lambda: CNNSimples(N_CLASSES)),
]


def main(entrada, saida):
    os.makedirs(saida, exist_ok=True)
    lista = []
    x = torch.randn(2, 3, 224, 224)
    for ident, nome, arquivo, acc, criar in MODELOS:
        pth = os.path.join(entrada, arquivo)
        if not os.path.exists(pth):
            print(f"[pulado] {arquivo} não encontrado")
            continue
        modelo = criar()
        modelo.load_state_dict(torch.load(pth, map_location="cpu"))
        modelo.eval()
        onnx_path = os.path.join(saida, f"{ident}.onnx")
        torch.onnx.export(
            modelo, x[:1], onnx_path, input_names=["imagem"], output_names=["logits"],
            dynamic_axes={"imagem": {0: "lote"}, "logits": {0: "lote"}},
            opset_version=17, dynamo=False)
        # confere ONNX x PyTorch
        with torch.no_grad():
            ref = modelo(x).numpy()
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        out = sess.run(None, {"imagem": x.numpy()})[0]
        dif = float(np.abs(out - ref).max())
        if dif > 1e-3:
            raise SystemExit(f"{arquivo}: ONNX difere do PyTorch (diferença máxima {dif})")
        mb = os.path.getsize(onnx_path) / 1e6
        print(f"[ok] {arquivo} -> {onnx_path} ({mb:.1f} MB, diferença máxima {dif:.2e})")
        lista.append({"id": ident, "nome": nome, "arquivo": f"modelos/{ident}.onnx",
                      "acuracia": acc, "tamanho_mb": round(mb, 1)})
    with open(os.path.join(saida, "modelos.json"), "w", encoding="utf-8") as f:
        json.dump(lista, f, ensure_ascii=False, indent=1)
    print(f"{len(lista)} modelo(s) exportado(s)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
