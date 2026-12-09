# Pesos dos modelos

O app (`app.py`) procura aqui os arquivos de pesos salvos pelo notebook de treino:

| Arquivo | Modelo | Tamanho |
|---|---|---|
| `melhor_resnet50.pth` | ResNet50 pré-treinada | 94,5 MB |
| `melhor_resnet18.pth` | ResNet18 pré-treinada | 44,8 MB |
| `melhor_resnet18_do_zero.pth` | ResNet18 do zero | 44,8 MB |
| `melhor_cnn_simples.pth` | CNN simples | 1,6 MB |

Se um arquivo não estiver nesta pasta, o app baixa automaticamente da **release mais recente** do repositório. O site do GitHub Pages também usa os pesos dessa release: publicar a release atualiza o site.

## Como publicar os pesos (recomendado: release)

O upload pelo site do GitHub ("Add file → Upload files") aceita só arquivos de até 25 MB, então três dos quatro modelos não passam por ali. A release aceita até 2 GB por arquivo:

1. Na página do repositório, clique em **Releases → Create a new release**.
2. Em *Choose a tag*, digite `v1.0` e confirme em *Create new tag*.
3. Título: `Modelos treinados`.
4. Arraste os quatro arquivos `.pth` (da pasta `lixo_resultados` do Google Drive) para a área *Attach binaries*.
5. Clique em **Publish release**.

Os nomes dos arquivos precisam ser exatamente os da tabela acima.

Antes de publicar a release, ative o Pages em *Settings → Pages → Source: GitHub Actions*. Se a release já existia, rode *Actions → Site (GitHub Pages) → Run workflow*.
