//! Treino, inferência e arquivo de modelo.
use crate::autograd::{binary, Tape};
use crate::data::{self, num, s, Dataset, Input, Meta, Rng, Target, Tokenizer};
use crate::gpu::{Args, Gpu, Tensor};
use crate::model::{plan, Graph, Model, Plan};
use crate::pipeline::{safetensors, QInfo, QTensor, Weights};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::sync::Arc;

/// Orçamento de memória de vídeo: a WX 2100 tem 2 GB e o desktop usa parte.
pub const VRAM_BUDGET: usize = 1_100_000_000;

#[derive(Clone)]
pub struct Config {
    /// 0 = usar `steps`
    pub epochs: f64,
    pub seed: u64,
    /// valida a cada N passos (0 = automático)
    pub validate: usize,
    pub steps: usize,
    pub batch: usize,
    pub lr: f32,
    /// 0 = SGD, 1 = AdamW, 2 = Lion
    pub optim: u32,
    pub decay: f32,
    pub clip: f32,
    pub warmup: usize,
    pub cosine: bool,
    /// lotes somados antes de cada atualização
    pub accumulate: usize,
}
impl Config {
    /// `samples` = exemplos de treino disponíveis, para converter épocas em passos
    pub fn new(graph: &Graph, meta: &Meta, samples: usize) -> Result<Config, (String, String)> {
        let mut c = Config::from(&graph.train_params(Some(meta))?);
        if c.epochs > 0.0 {
            c.steps = ((c.epochs * samples as f64 / (c.batch * c.accumulate) as f64).ceil() as usize).max(1);
        }
        Ok(c)
    }
    fn from(v: &Value) -> Config {
        Config {
            epochs: num(v, "epocas", 0.0).clamp(0.0, 1e6),
            seed: num(v, "semente", 42.0) as u64,
            validate: num(v, "validar", 0.0) as usize,
            steps: (num(v, "passos", 1000.0) as usize).max(1),
            batch: (num(v, "lote", 32.0) as usize).clamp(1, 1024),
            lr: num(v, "lr", 0.001) as f32,
            optim: match s(v, "otimizador") {
                "sgd" => 0,
                "lion" => 2,
                _ => 1,
            },
            accumulate: (num(v, "acumular", 1.0) as usize).clamp(1, 64),
            decay: num(v, "decaimento", 0.01) as f32,
            clip: num(v, "corte", 1.0) as f32,
            warmup: num(v, "aquecimento", 50.0) as usize,
            cosine: s(v, "agenda") != "constante",
        }
    }
    fn lr_at(&self, i: usize) -> f32 {
        let warmup = self.warmup.min(self.steps / 2);
        if i < warmup {
            return self.lr * (i + 1) as f32 / warmup as f32;
        }
        if !self.cosine {
            return self.lr;
        }
        let x = (i - warmup) as f32 / (self.steps.saturating_sub(warmup)).max(1) as f32;
        self.lr * (0.1 + 0.45 * (1.0 + (std::f32::consts::PI * x.min(1.0)).cos()))
    }
}

/// Carrega os dados e valida o grafo (não usa a GPU).
pub fn prepare(graph: &Graph) -> Result<(Dataset, Plan), (String, String)> {
    let block = graph.data_block()?;
    let data = data::load(&block.kind, &graph.data_params()?).map_err(|e| (block.id.clone(), e))?;
    let plan = plan(graph, &data.meta)?;
    Ok((data, plan))
}

/// Projeto conferido, pronto para virar (ou alimentar) uma sessão.
pub struct Ready {
    data: Dataset,
    plan: Plan,
    pub config: Config,
}

fn next_id() -> u64 {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

pub struct Session {
    /// muda quando o modelo é trocado
    pub id: u64,
    pub graph: Graph,
    pub meta: Meta,
    pub data: Option<Arc<Dataset>>,
    pub model: Model,
    pub step: usize,
    /// (passo, perda, perda na validação, acerto)
    pub curve: Vec<(usize, f32, Option<f32>, Option<f32>)>,
    /// (passo, perda, pesos) da menor perda na validação
    pub best: Option<(usize, f32, Vec<Vec<f32>>)>,
    /// versão inteira dos pesos, se o modelo foi carregado quantizado
    quant: Vec<Option<QTensor>>,
    rng: Rng,
}

fn same_tokens(a: &Meta, b: &Meta) -> bool {
    match (&a.tokenizer, &b.tokenizer) {
        (Some(a), Some(b)) => serde_json::to_string(a).ok() == serde_json::to_string(b).ok(),
        (None, None) => true,
        _ => false,
    }
}

fn check_memory(plan: &Plan, batch: usize) -> Result<(), String> {
    let need = plan.memory(batch);
    if need > VRAM_BUDGET {
        return Err(format!(
            "precisa de ~{} MB de vídeo (limite {} MB): diminua o lote, o contexto ou a largura",
            need / 1_000_000,
            VRAM_BUDGET / 1_000_000
        ));
    }
    Ok(())
}

impl Session {
    pub fn new(gpu: &Arc<Gpu>, graph: Graph) -> Result<Session, String> {
        let ready = Session::check(&graph)?;
        Session::build(gpu, graph, ready)
    }

    /// Carrega os dados e confere tudo sem tocar na GPU nem no modelo atual (pode demorar).
    pub fn check(graph: &Graph) -> Result<Ready, String> {
        let (data, plan) = prepare(graph).map_err(|(_, m)| m)?;
        let config = Config::new(graph, &data.meta, data.samples()).map_err(|(_, m)| m)?;
        check_memory(&plan, config.batch)?;
        Ok(Ready { data, plan, config })
    }

    pub fn build(gpu: &Arc<Gpu>, graph: Graph, ready: Ready) -> Result<Session, String> {
        let Ready { data, plan, config } = ready;
        gpu.trim();
        let model = Model::new(gpu, plan, config.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5bd1);
        gpu.flush();
        gpu.check()?;
        Ok(Session {
            id: next_id(), meta: data.meta.clone(), data: Some(Arc::new(data)), graph, model, step: 0,
            curve: vec![], best: None, quant: vec![], rng: Rng(0x9e37_79b9),
        })
    }

    /// Continua o modelo atual com os dados e ajustes do projeto, se os pesos servirem.
    pub fn attach_data(&mut self, gpu: &Arc<Gpu>, graph: &Graph, ready: Ready) -> Result<(), String> {
        let Ready { data, plan, .. } = ready;
        let same = plan.specs.len() == self.model.plan.specs.len()
            && plan.specs.iter().zip(&self.model.plan.specs).all(|(a, b)| a.shape == b.shape);
        if !same || !same_tokens(&data.meta, &self.meta) {
            return Err("o projeto mudou em relação ao modelo atual (blocos ou vocabulário): treine do zero".into());
        }
        self.meta = data.meta.clone();
        self.data = Some(Arc::new(data));
        self.curve.clear();
        self.best = None;
        self.graph = graph.clone();
        // ativação, dropout etc. podem ter mudado sem mudar os pesos
        self.model.plan = plan;
        // o otimizador recomeça: momentos de outra configuração fazem o passo explodir
        self.step = 0;
        for p in &self.model.params {
            gpu.clear(&p.m);
            gpu.clear(&p.v);
        }
        gpu.trim();
        Ok(())
    }

    pub fn config(&self) -> Result<Config, String> {
        Config::new(&self.graph, &self.meta, self.data.as_ref().map_or(0, |d| d.samples())).map_err(|(_, m)| m)
    }

    fn pass(&mut self, gpu: &Arc<Gpu>, val: bool, batch: usize, train: bool) -> (f32, Option<f32>, Option<Vec<Option<Tensor>>>) {
        let data = self.data.as_ref().expect("dados carregados");
        let (input, target) = data.batch(val, batch, &mut self.rng);
        let mut tape = Tape::new(gpu.clone(), train, self.step as u32 * 977);
        let (out, params) = self.model.forward(&mut tape, &input);
        let (loss, grad) = match &target {
            Target::Ids(t) => tape.cross_entropy(out, t),
            Target::Floats(t) => tape.mse(out, t),
        };
        let accuracy = match (&target, train) {
            (Target::Ids(t), false) => {
                let y = tape.read(out);
                let d = y.len() / t.len();
                let hit = y.chunks(d).zip(t).filter(|(row, &t)| argmax(row) == t as usize).count();
                Some(hit as f32 / t.len() as f32)
            }
            _ => None,
        };
        let grads = train.then(|| {
            tape.backward(out, grad);
            params.iter().map(|&v| tape.take_grad(v)).collect()
        });
        (loss, accuracy, grads)
    }

    /// Um passo de otimização; devolve (perda, norma do gradiente, lr).
    pub fn train_step(&mut self, gpu: &Arc<Gpu>, cfg: &Config) -> Result<(f32, f32, f32), String> {
        let (mut loss, _, grads) = self.pass(gpu, false, cfg.batch, true);
        let mut grads = grads.unwrap();
        let k = cfg.accumulate as f32;
        for _ in 1..cfg.accumulate {
            let (l, _, more) = self.pass(gpu, false, cfg.batch, true);
            loss += l;
            for ((acc, new), spec) in grads.iter_mut().zip(more.unwrap()).zip(&self.model.plan.specs) {
                if let (Some(a), Some(b)) = (acc.as_ref(), new) {
                    *acc = Some(binary(gpu, a, &b, spec.len, spec.len, 0));
                }
            }
        }
        loss /= k;
        gpu.check()?;
        if !loss.is_finite() {
            return Err("a perda virou NaN/infinito: diminua a taxa de aprendizado".into());
        }
        let partial = gpu.zeros(64);
        for (p, g) in self.model.plan.specs.iter().zip(&grads) {
            if let Some(g) = g {
                gpu.run("sumsq", Args { a: [p.len as u32, 0, 0, 0], ..Default::default() }, &[g, &partial], (1, 1, 1));
            }
        }
        let norm = gpu.read(&partial, 64).iter().sum::<f32>().sqrt() / k;
        if !norm.is_finite() {
            return Err("o gradiente virou NaN/infinito: diminua a taxa de aprendizado ou a escala dos dados".into());
        }
        let scale = if cfg.clip > 0.0 && norm > cfg.clip { cfg.clip / norm } else { 1.0 } / k;
        let lr = cfg.lr_at(self.step);
        self.step += 1;
        self.quant.clear();
        for ((spec, p), g) in self.model.plan.specs.iter().zip(&self.model.params).zip(&grads) {
            let Some(g) = g else { continue };
            let args = Args {
                a: [spec.len as u32, cfg.optim, 0, 0],
                b: [self.step as u32, 0, 0, 0],
                c: [0; 4],
                f: [lr, if spec.decay { cfg.decay } else { 0.0 }, scale, 0.0],
            };
            gpu.run("optim", args, &[&p.value, g, &p.m, &p.v], ((spec.len.div_ceil(256)) as u32, 1, 1));
        }
        gpu.flush();
        gpu.check()?;
        // além disso o driver passa a usar a RAM e fica dezenas de vezes mais lento
        if gpu.allocated() > VRAM_BUDGET {
            return Err(format!(
                "o treino usou {} MB de vídeo (limite {} MB): diminua o lote, o contexto ou a largura",
                gpu.allocated() / 1_000_000,
                VRAM_BUDGET / 1_000_000
            ));
        }
        Ok((loss, norm, lr))
    }

    pub fn validate(&mut self, gpu: &Arc<Gpu>, batch: usize) -> Result<(f32, Option<f32>), String> {
        // em partes do tamanho do lote de treino, que é o que a checagem de memória aprovou
        let part = self.config()?.batch.min(batch);
        let n = batch.div_ceil(part);
        let (mut loss, mut acc) = (0.0, None);
        // sempre as mesmas amostras, para comparar passos e modelos entre si
        let rng = std::mem::replace(&mut self.rng, Rng(0x7a11_da7a));
        for _ in 0..n {
            let (l, a, _) = self.pass(gpu, true, part, false);
            loss += l / n as f32;
            acc = a.map(|a| acc.unwrap_or(0.0) + a / n as f32);
        }
        self.rng = rng;
        gpu.check()?;
        Ok((loss, acc))
    }

    /// Anota o passo no relatório e guarda os pesos se for o melhor até agora.
    pub fn record(&mut self, gpu: &Arc<Gpu>, loss: f32, val: Option<(f32, Option<f32>)>) -> Result<(), String> {
        self.curve.push((self.step, loss, val.map(|v| v.0), val.and_then(|v| v.1)));
        if let Some((v, _)) = val.filter(|v| v.0.is_finite() && self.best.as_ref().is_none_or(|b| v.0 < b.1)) {
            self.best = Some((self.step, v, self.weights(gpu)?.data));
        }
        Ok(())
    }

    pub fn weights(&self, gpu: &Arc<Gpu>) -> Result<Weights, String> {
        let data = self.model.plan.specs.iter().zip(&self.model.params).map(|(s, p)| gpu.read(&p.value, s.len)).collect();
        gpu.check()?;
        let mut w = Weights::plain(data);
        if !self.quant.is_empty() {
            w.quant = self.quant.clone();
        }
        Ok(w)
    }

    pub fn best(&self) -> Option<Weights> {
        self.best.as_ref().map(|b| Weights::plain(b.2.clone()))
    }

    /// Cópia só para inferência, com outros pesos.
    pub fn fork(&self, gpu: &Arc<Gpu>, w: &Weights) -> Result<Session, String> {
        let plan = plan(&self.graph, &self.meta).map_err(|(_, m)| m)?;
        gpu.trim();
        let model = Model::frozen(gpu, plan, &w.data);
        gpu.flush();
        gpu.check()?;
        Ok(Session {
            id: next_id(), graph: self.graph.clone(), meta: self.meta.clone(), data: self.data.clone(), model, step: self.step,
            curve: vec![], best: None, quant: vec![], rng: Rng(0xabcd_ef01),
        })
    }

    /// Um modelo carregado de arquivo vem sem os dados: lê de novo.
    pub fn need_data(&mut self) -> Result<(), String> {
        if self.data.is_none() {
            let (data, _) = prepare(&self.graph).map_err(|(_, m)| format!("não abri os dados do modelo: {m}"))?;
            let (a, b) = (&data.meta, &self.meta);
            if a.outputs() != b.outputs() || a.features != b.features || a.image != b.image || !same_tokens(a, b) {
                return Err("os dados mudaram desde que este modelo foi treinado".into());
            }
            self.data = Some(Arc::new(data));
        }
        Ok(())
    }

    fn infer(&self, gpu: &Arc<Gpu>, input: &Input) -> Vec<f32> {
        let mut tape = Tape::new(gpu.clone(), false, 0);
        let (out, _) = self.model.forward(&mut tape, input);
        tape.read(out)
    }

    pub fn generate(&mut self, gpu: &Arc<Gpu>, prompt: &str, max: usize, how: Sampling) -> Result<String, String> {
        let (tok, mut ids) = self.start(prompt)?;
        let start = ids.len();
        for _ in 0..max.min(2000) {
            let next = self.next_token(gpu, &ids, how)?;
            ids.push(next);
        }
        Ok(format!("{prompt}{}", tok.decode(&ids[start..])))
    }

    pub fn start(&self, prompt: &str) -> Result<(Tokenizer, Vec<u32>), String> {
        let tok = self.meta.tokenizer.clone().ok_or("este modelo não é de texto")?;
        let mut ids = tok.encode(prompt);
        if ids.is_empty() {
            ids = tok.encode("\n");
        }
        if ids.is_empty() {
            ids.push(0);
        }
        Ok((tok, ids))
    }

    pub fn next_token(&mut self, gpu: &Arc<Gpu>, ids: &[u32], how: Sampling) -> Result<u32, String> {
        let mut window = ids[ids.len().saturating_sub(self.meta.context)..].to_vec();
        let t = window.len();
        // tamanhos em potência de 2 reaproveitam buffers; a rede de texto é sempre causal,
        // então a posição t-1 não vê o preenchimento
        let full = t.next_power_of_two().min(self.meta.context);
        window.resize(full, 0);
        let y = self.infer(gpu, &Input::Ids(window, [1, full]));
        gpu.check()?;
        let v = self.meta.outputs();
        let mut logits = y[(t - 1) * v..t * v].to_vec();
        if how.penalty > 1.0 {
            let mut seen: Vec<u32> = ids[ids.len().saturating_sub(64)..].to_vec();
            seen.sort_unstable();
            seen.dedup();
            for i in seen {
                let l = &mut logits[i as usize];
                *l = if *l > 0.0 { *l / how.penalty } else { *l * how.penalty };
            }
        }
        Ok(sample(&logits, how, &mut self.rng) as u32)
    }

    /// Como `predict`, com os valores digitados: "0.3, -0.5" ou um dígito.
    pub fn predict_text(&mut self, gpu: &Arc<Gpu>, text: &str) -> Result<Value, String> {
        let values: Vec<f32> = text.split([',', ';', ' ']).filter(|v| !v.is_empty())
            .map(|v| v.parse::<f32>().ok().filter(|x| x.is_finite()).ok_or(format!("'{v}' não é número"))).collect::<Result<_, _>>()?;
        let digit = if self.meta.kind == "imagem" { values.first().map(|&v| v as usize) } else { None };
        self.predict(gpu, &values, digit)
    }

    /// Classificação/regressão para valores informados, ou uma amostra de imagem.
    pub fn predict(&mut self, gpu: &Arc<Gpu>, values: &[f32], digit: Option<usize>) -> Result<Value, String> {
        let meta = self.meta.clone();
        let mut shown = Value::Null;
        let input = match meta.kind.as_str() {
            "tabela" => {
                if values.len() != meta.features {
                    return Err(format!("informe {} valores separados por vírgula", meta.features));
                }
                let x = values.iter().enumerate().map(|(i, v)| (v - meta.mean[i]) / meta.std[i]).collect();
                Input::Floats(x, vec![1, meta.features])
            }
            "imagem" => {
                let [h, w, c] = meta.image;
                let x = if [h, w] == [16, 16] {
                    data::digit(digit.unwrap_or_else(|| self.rng.below(10)) % 10, &mut self.rng)
                } else {
                    match &self.data {
                        Some(d) => match d.batch(true, 1, &mut self.rng).0 {
                            Input::Floats(x, _) => x,
                            Input::Ids(..) => return Err("dados inesperados".into()),
                        },
                        None => return Err("treine ao menos um passo para carregar as imagens".into()),
                    }
                };
                shown = json!({"h": h, "w": w, "px": x});
                Input::Floats(x, vec![1, h, w, c])
            }
            _ => return Err("use a geração de texto".into()),
        };
        let y = self.infer(gpu, &input);
        gpu.check()?;
        if meta.classes == 0 {
            let std = if meta.y_std > 0.0 { meta.y_std } else { 1.0 };
            return Ok(json!({"valor": y[0] * std + meta.y_mean, "imagem": shown}));
        }
        let max = y.iter().cloned().fold(f32::MIN, f32::max);
        let e: Vec<f32> = y.iter().map(|v| (v - max).exp()).collect();
        let sum: f32 = e.iter().sum();
        let probs: Vec<Value> = e.iter().enumerate()
            .map(|(i, v)| json!({"classe": meta.names.get(i).cloned().unwrap_or(i.to_string()), "p": v / sum}))
            .collect();
        Ok(json!({"probs": probs, "imagem": shown}))
    }

    /// O que a rede responde em cada ponto do plano (tabela com 1 ou 2 colunas).
    pub fn map(&mut self, gpu: &Arc<Gpu>) -> Result<Value, String> {
        let meta = self.meta.clone();
        if meta.kind != "tabela" || meta.features > 2 {
            return Err("o mapa é só para tabelas com 1 ou 2 colunas de entrada".into());
        }
        const N: usize = 48;
        const R: f32 = 2.4;
        let at = |i: usize| (i as f32 + 0.5) / N as f32 * 2.0 * R - R;
        let x: Vec<f32> = if meta.features == 2 {
            (0..N * N).flat_map(|i| [at(i % N), at(i / N)]).collect()
        } else {
            (0..N).map(at).collect()
        };
        let rows = x.len() / meta.features;
        let y = self.infer(gpu, &Input::Floats(x, vec![rows, meta.features]));
        gpu.check()?;
        let cells: Vec<Value> = if meta.classes == 0 {
            y.iter().map(|v| json!([0, v])).collect()
        } else {
            y.chunks(meta.classes).map(|r| {
                let i = argmax(r);
                let sum: f32 = r.iter().map(|v| (v - r[i]).exp()).sum();
                json!([i, 1.0 / sum])
            }).collect()
        };
        let points: Vec<Value> = match self.data.as_ref().map(|d| &d.train) {
            Some(data::Samples::Items { x, size, labels, values }) => (0..(x.len() / size).min(400))
                .map(|i| json!([x[i * size], if *size > 1 { x[i * size + 1] } else { 0.0 }, labels.get(i), values.get(i)]))
                .collect(),
            _ => vec![],
        };
        Ok(json!({"n": N, "raio": R, "colunas": meta.features, "classes": meta.classes, "celulas": cells, "pontos": points}))
    }

    /// Pesos no formato safetensors (abre em PyTorch, NumPy etc.).
    pub fn export(&self, gpu: &Arc<Gpu>, path: &str) -> Result<(), String> {
        write_file(path, &safetensors(&self.model.plan.specs, &self.weights(gpu)?)?)
    }

    pub fn save(&self, gpu: &Arc<Gpu>, path: &str) -> Result<(), String> {
        self.save_weights(&self.weights(gpu)?, path)
    }

    pub fn save_weights(&self, w: &Weights, path: &str) -> Result<(), String> {
        let quant = if w.is_quantized() { w.quant.iter().map(|q| q.as_ref().map(|q| q.info)).collect() } else { vec![] };
        let header = serde_json::to_vec(&Header { graph: self.graph.clone(), meta: self.meta.clone(), step: self.step, quant })
            .map_err(|e| e.to_string())?;
        let mut out = b"TBLK1".to_vec();
        out.extend((header.len() as u64).to_le_bytes());
        out.extend(header);
        for (d, q) in w.data.iter().zip(&w.quant) {
            match q {
                Some(q) => q.encode(&mut out),
                None => out.extend(d.iter().flat_map(|v| v.to_le_bytes())),
            }
        }
        write_file(path, &out)
    }

    pub fn load(gpu: &Arc<Gpu>, path: &str) -> Result<Session, String> {
        let mut bytes = Vec::new();
        std::fs::File::open(path).and_then(|mut f| f.read_to_end(&mut bytes)).map_err(|e| format!("não abri {path}: {e}"))?;
        let bad = || "arquivo de modelo inválido".to_string();
        if bytes.len() < 13 || &bytes[..5] != b"TBLK1" {
            return Err(bad());
        }
        let n = u64::from_le_bytes(bytes[5..13].try_into().unwrap()) as usize;
        let mut at = 13usize.checked_add(n).filter(|&e| e <= bytes.len()).ok_or_else(bad)?;
        let h: Header = serde_json::from_slice(&bytes[13..at]).map_err(|_| bad())?;
        let plan = plan(&h.graph, &h.meta).map_err(|(_, m)| m)?;
        let (mut data, mut quant) = (vec![], vec![]);
        for (i, spec) in plan.specs.iter().enumerate() {
            let rest = &bytes[at..];
            if let Some(info) = h.quant.get(i).copied().flatten() {
                let [rows, cols] = spec.shape[..] else { return Err(bad()) };
                let (q, used) = QTensor::decode(info, rows, cols, rest).ok_or_else(bad)?;
                data.push(q.floats(cols));
                quant.push(Some(q));
                at += used;
            } else {
                let raw = rest.get(..spec.len * 4).ok_or_else(bad)?;
                data.push(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>());
                quant.push(None);
                at += spec.len * 4;
            }
        }
        if at != bytes.len() {
            return Err(bad());
        }
        check_memory(&plan, 1)?;
        gpu.trim();
        let mut model = Model::new(gpu, plan, 1);
        for (p, v) in model.params.iter_mut().zip(&data) {
            p.value = Arc::new(gpu.upload(v));
        }
        gpu.flush();
        gpu.check()?;
        Ok(Session {
            id: next_id(), graph: h.graph, meta: h.meta, data: None, model, step: h.step,
            curve: vec![], best: None, quant, rng: Rng(0xabcd_ef01),
        })
    }
}

/// Grava ao lado e troca no fim: uma falha não estraga o arquivo anterior.
pub fn write_file(path: &str, bytes: &[u8]) -> Result<(), String> {
    let tmp = format!("{path}.tmp");
    std::fs::File::create(&tmp)
        .and_then(|mut f| f.write_all(bytes).and_then(|_| f.sync_all()))
        .and_then(|_| std::fs::rename(&tmp, path))
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("não salvei em {path}: {e}")
        })
}

#[derive(Serialize, Deserialize)]
struct Header {
    graph: Graph,
    meta: Meta,
    step: usize,
    /// por tensor; vazio = tudo em f32
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    quant: Vec<Option<QInfo>>,
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |x| x.0)
}

#[derive(Clone, Copy)]
pub struct Sampling {
    pub temp: f32,
    pub topk: usize,
    pub topp: f32,
    /// > 1 desestimula repetir os últimos 64 tokens
    pub penalty: f32,
}
impl Default for Sampling {
    fn default() -> Self {
        Sampling { temp: 0.7, topk: 20, topp: 1.0, penalty: 1.0 }
    }
}

fn sample(logits: &[f32], how: Sampling, rng: &mut Rng) -> usize {
    if how.temp <= 0.01 {
        return argmax(logits);
    }
    let mut c: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    c.sort_by(|a, b| b.1.total_cmp(&a.1));
    if how.topk > 0 {
        c.truncate(how.topk);
    }
    let max = c[0].1;
    let mut w: Vec<f32> = c.iter().map(|x| ((x.1 - max) / how.temp).exp()).collect();
    if how.topp > 0.0 && how.topp < 1.0 {
        // menor grupo de tokens cuja probabilidade soma topp
        let limit = how.topp * w.iter().sum::<f32>();
        let mut acc = 0.0;
        let keep = w.iter().take_while(|&&p| {
            let go = acc < limit;
            acc += p;
            go
        }).count();
        w.truncate(keep.max(1));
    }
    let mut r = rng.f() * w.iter().sum::<f32>();
    for (x, w) in c.iter().zip(&w) {
        r -= w;
        if r <= 0.0 {
            return x.0;
        }
    }
    c[0].0
}
