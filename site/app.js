// Classificação de resíduos no navegador com onnxruntime-web.
// O pré-processamento é o mesmo da validação/teste do notebook:
// Resize((224, 224)) -> ToTensor -> Normalize(média e desvio da ImageNet).

// Mesma ordem do ImageFolder no treino (pastas em ordem alfabética)
const CLASSES = ["battery", "biological", "brown-glass", "cardboard", "clothes", "green-glass",
  "metal", "paper", "plastic", "shoes", "trash", "white-glass"];
const NOMES_PT = {
  "battery": "bateria", "biological": "orgânico", "brown-glass": "vidro marrom",
  "cardboard": "papelão", "clothes": "roupa", "green-glass": "vidro verde",
  "metal": "metal", "paper": "papel", "plastic": "plástico", "shoes": "sapato",
  "trash": "lixo comum", "white-glass": "vidro branco",
};
const MEDIA = [0.485, 0.456, 0.406];
const DESVIO = [0.229, 0.224, 0.225];
const TAM = 224;

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

const $ = (id) => document.getElementById(id);
const sessoes = {};       // id do modelo -> InferenceSession (já carregada)
let modelos = [];
let imagemAtual = null;   // HTMLImageElement da última foto

const tamanho = (mb) => (mb < 10 ? mb.toFixed(1) : Math.round(mb).toString()).replace(".", ",");

function status(msg) { $("status").textContent = msg; }

function progresso(fracao) {
  $("barra").hidden = fracao === null;
  if (fracao !== null) $("barra-preenchida").style.width = `${Math.round(fracao * 100)}%`;
}

// Baixa o .onnx mostrando o progresso (os arquivos têm de 1 a 95 MB)
async function baixar(url, tamanhoMb) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} ao baixar ${url}`);
  const total = Number(resp.headers.get("content-length")) || tamanhoMb * 1e6;
  const leitor = resp.body.getReader();
  const partes = [];
  let recebido = 0;
  for (;;) {
    const { done, value } = await leitor.read();
    if (done) break;
    partes.push(value);
    recebido += value.length;
    progresso(Math.min(recebido / total, 1));
    status(`Baixando o modelo: ${tamanho(recebido / 1e6)} de ${tamanho(total / 1e6)} MB`);
  }
  const buf = new Uint8Array(recebido);
  let pos = 0;
  for (const p of partes) { buf.set(p, pos); pos += p.length; }
  return buf;
}

async function sessaoDo(id) {
  if (!sessoes[id]) {
    const m = modelos.find((x) => x.id === id);
    const bytes = await baixar(m.arquivo, m.tamanho_mb);
    status("Preparando o modelo...");
    sessoes[id] = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    progresso(null);
  }
  return sessoes[id];
}

// Imagem -> tensor [1, 3, 224, 224] normalizado
function preprocessar(img) {
  const canvas = document.createElement("canvas");
  canvas.width = TAM; canvas.height = TAM;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, TAM, TAM);   // estica para 224x224, como Resize((224, 224))
  const px = ctx.getImageData(0, 0, TAM, TAM).data;
  const dados = new Float32Array(3 * TAM * TAM);
  for (let i = 0; i < TAM * TAM; i++) {
    for (let c = 0; c < 3; c++) {
      dados[c * TAM * TAM + i] = (px[i * 4 + c] / 255 - MEDIA[c]) / DESVIO[c];
    }
  }
  return new ort.Tensor("float32", dados, [1, 3, TAM, TAM]);
}

function softmax(v) {
  const max = Math.max(...v);
  const e = v.map((x) => Math.exp(x - max));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

async function classificar(img, id) {
  const sessao = await sessaoDo(id);
  const t0 = performance.now();
  const saida = await sessao.run({ imagem: preprocessar(img) });
  const probs = softmax(Array.from(saida.logits.data));
  return { probs, ms: performance.now() - t0 };
}

function mostrar(probs) {
  const ordem = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 5);
  $("resultado").innerHTML = "";
  for (const [p, i] of ordem) {
    const li = document.createElement("li");
    const pct = (p * 100).toFixed(1);
    li.innerHTML = `<span class="rotulo">${NOMES_PT[CLASSES[i]]} <small>(${CLASSES[i]})</small></span>
      <span class="valor">${pct.replace(".", ",")}%</span>
      <span class="barra-classe"><span style="width:${pct}%"></span></span>`;
    $("resultado").appendChild(li);
  }
}

async function rodar() {
  if (!imagemAtual || !modelos.length) return;
  const id = $("modelo").value;
  $("modelo").disabled = true;
  try {
    const { probs, ms } = await classificar(imagemAtual, id);
    mostrar(probs);
    $("tempo").textContent = `Classificado em ${ms.toFixed(0)} ms no seu aparelho.`;
    status("Pronto.");
  } catch (e) {
    console.error(e);
    status(`Erro: ${e.message}`);
    progresso(null);
  } finally {
    $("modelo").disabled = false;
  }
}

function carregarArquivo(arquivo) {
  if (!arquivo || !arquivo.type.startsWith("image/")) return;
  const img = new Image();
  img.onload = () => {
    imagemAtual = img; $("previa").src = img.src; $("previa").hidden = false; $("vazio").hidden = true; rodar();
  };
  img.src = URL.createObjectURL(arquivo);
}

async function iniciar() {
  try {
    const resp = await fetch("modelos/modelos.json", { cache: "no-cache" });
    modelos = resp.ok ? await resp.json() : [];
  } catch { modelos = []; }
  if (!modelos.length) {
    $("modelo").innerHTML = "<option>nenhum modelo publicado</option>";
    status("Os modelos ainda não foram publicados (veja a pasta modelos/ no GitHub).");
    return;
  }
  $("modelo").innerHTML = modelos.map((m) =>
    `<option value="${m.id}">${m.nome} — ${m.acuracia.toFixed(2).replace(".", ",")}% (${tamanho(m.tamanho_mb)} MB)</option>`).join("");
  $("modelo").disabled = false;
  status("Escolha ou tire uma foto. O modelo é baixado na primeira classificação.");
}

$("arquivo").addEventListener("change", (e) => carregarArquivo(e.target.files[0]));
$("camera").addEventListener("change", (e) => carregarArquivo(e.target.files[0]));
$("modelo").addEventListener("change", rodar);
const soltar = $("soltar");
soltar.addEventListener("dragover", (e) => { e.preventDefault(); soltar.classList.add("ativo"); });
soltar.addEventListener("dragleave", () => soltar.classList.remove("ativo"));
soltar.addEventListener("drop", (e) => {
  e.preventDefault(); soltar.classList.remove("ativo");
  carregarArquivo(e.dataTransfer.files[0]);
});

// usado pelos testes automáticos
window.demo = { classificar, preprocessar, sessaoDo, CLASSES };

iniciar();
