"""Demonstração interativa dos modelos de classificação de resíduos (Gradio).

Uso local:   python app.py            (abre em http://127.0.0.1:7860)
Link público: python app.py --share  (gera um link *.gradio.live válido por 72 h)

Os pesos (.pth) são procurados na pasta modelos/. Se um arquivo não estiver lá,
o app tenta baixá-lo da release mais recente do repositório no GitHub.
"""
import argparse
import os
import urllib.request

import gradio as gr
import torch
import torch.nn as nn
from torchvision import models, transforms

REPO = "Ursineblock/Projeto-deep-learning"
PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelos")

# Mesma ordem do ImageFolder no treino (pastas em ordem alfabética)
CLASSES = ["battery", "biological", "brown-glass", "cardboard", "clothes", "green-glass",
           "metal", "paper", "plastic", "shoes", "trash", "white-glass"]
NOMES_PT = {
    "battery": "bateria", "biological": "orgânico", "brown-glass": "vidro marrom",
    "cardboard": "papelão", "clothes": "roupa", "green-glass": "vidro verde",
    "metal": "metal", "paper": "papel", "plastic": "plástico", "shoes": "sapato",
    "trash": "lixo comum", "white-glass": "vidro branco",
}
ROTULOS = [f"{NOMES_PT[c]} ({c})" for c in CLASSES]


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
        m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
        return m
    return criar


# nome mostrado -> (arquivo de pesos, função que cria a arquitetura)
MODELOS = {
    "ResNet50 pré-treinada (98,15%)": ("melhor_resnet50.pth", resnet(models.resnet50)),
    "ResNet18 pré-treinada (96,99%)": ("melhor_resnet18.pth", resnet(models.resnet18)),
    "ResNet18 do zero (90,36%)": ("melhor_resnet18_do_zero.pth", resnet(models.resnet18)),
    "CNN simples (82,57%)": ("melhor_cnn_simples.pth", lambda: CNNSimples(len(CLASSES))),
}

# Mesmo pré-processamento de validação/teste do notebook
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_cache = {}


def caminho_pesos(arquivo):
    """Devolve o caminho local do .pth, baixando da release do GitHub se preciso."""
    local = os.path.join(PASTA, arquivo)
    if os.path.exists(local):
        return local
    url = f"https://github.com/{REPO}/releases/latest/download/{arquivo}"
    try:
        os.makedirs(PASTA, exist_ok=True)
        print(f"Baixando {arquivo} de {url} ...")
        urllib.request.urlretrieve(url, local + ".part")
        os.replace(local + ".part", local)
        return local
    except Exception as e:
        if os.path.exists(local + ".part"):
            os.remove(local + ".part")
        print(f"Não foi possível obter {arquivo}: {e}")
        return None


def carregar(nome):
    if nome not in _cache:
        arquivo, criar = MODELOS[nome]
        caminho = caminho_pesos(arquivo)
        if caminho is None:
            raise gr.Error(f"Pesos do modelo não encontrados: coloque {arquivo} na pasta modelos/.")
        modelo = criar()
        modelo.load_state_dict(torch.load(caminho, map_location=DEVICE))
        _cache[nome] = modelo.to(DEVICE).eval()
    return _cache[nome]


def classificar(imagem, nome):
    if imagem is None:
        raise gr.Error("Envie uma imagem primeiro.")
    modelo = carregar(nome)
    x = TRANSFORM(imagem.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(modelo(x), dim=1)[0].cpu().tolist()
    return {r: p for r, p in zip(ROTULOS, probs)}


with gr.Blocks(title="Classificação de resíduos recicláveis") as demo:
    gr.Markdown(
        "# Classificação de resíduos recicláveis\n"
        "Envie a foto de um resíduo e o modelo diz a qual das 12 classes ele pertence.\n\n"
        "Trabalho da Unidade III de Aprendizado Profundo (2026.2), de Raul Gabriel de Oliveira Carvalho. "
        "[Código e resultados no GitHub](https://github.com/Ursineblock/Projeto-deep-learning)")
    with gr.Row():
        with gr.Column():
            entrada = gr.Image(type="pil", label="Foto do resíduo",
                               sources=["upload", "webcam", "clipboard"])
            escolha = gr.Dropdown(list(MODELOS), value="ResNet18 pré-treinada (96,99%)",
                                  label="Modelo (acurácia no teste)")
            botao = gr.Button("Classificar", variant="primary")
        saida = gr.Label(num_top_classes=5, label="Resultado")
    gr.Markdown(
        "Funciona melhor com **um objeto por foto e fundo simples**, como nas imagens do dataset. "
        "Fotos de lixo misturado ou com fundo poluído tendem a errar mais.")
    botao.click(classificar, [entrada, escolha], saida)
    entrada.change(classificar, [entrada, escolha], saida)
    escolha.change(lambda img, n: classificar(img, n) if img is not None else None,
                   [entrada, escolha], saida)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="gera um link público temporário")
    args = ap.parse_args()
    demo.launch(share=args.share)
