//! Fontes de dados: texto (LLM), tabelas e imagens.
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Mutex;

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    pub fn normal(&mut self) -> f32 {
        let (a, b) = (self.f().max(1e-7), self.f());
        (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub enum Tokenizer {
    Char(Vec<char>),
    /// BPE sobre bytes: a fusão i cria o token 256+i
    Bpe(Vec<(u32, u32)>),
}

fn merge(ids: &[u32], pair: (u32, u32), new: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && (ids[i], ids[i + 1]) == pair {
            out.push(new);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

impl Tokenizer {
    pub fn train_bpe(text: &str, vocab: usize) -> Tokenizer {
        let mut ids: Vec<u32> = text.bytes().take(400_000).map(u32::from).collect();
        let mut merges = Vec::new();
        while 256 + merges.len() < vocab {
            let mut count: HashMap<(u32, u32), u32> = HashMap::new();
            for w in ids.windows(2) {
                *count.entry((w[0], w[1])).or_default() += 1;
            }
            // desempate pelo par para o resultado ser reprodutível
            let Some((&pair, &n)) = count.iter().max_by_key(|(p, n)| (**n, **p)) else { break };
            if n < 2 {
                break;
            }
            ids = merge(&ids, pair, 256 + merges.len() as u32);
            merges.push(pair);
        }
        Tokenizer::Bpe(merges)
    }
    pub fn vocab(&self) -> usize {
        match self {
            Tokenizer::Char(c) => c.len(),
            Tokenizer::Bpe(m) => 256 + m.len(),
        }
    }
    pub fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Tokenizer::Char(chars) => {
                let map: HashMap<char, u32> = chars.iter().enumerate().map(|(i, c)| (*c, i as u32)).collect();
                text.chars().filter_map(|c| map.get(&c).copied()).collect()
            }
            Tokenizer::Bpe(merges) => {
                let mut ids: Vec<u32> = text.bytes().map(u32::from).collect();
                for (i, &p) in merges.iter().enumerate() {
                    ids = merge(&ids, p, 256 + i as u32);
                }
                ids
            }
        }
    }
    pub fn decode(&self, ids: &[u32]) -> String {
        match self {
            Tokenizer::Char(chars) => ids.iter().filter_map(|&i| chars.get(i as usize)).collect(),
            Tokenizer::Bpe(merges) => {
                let mut table: Vec<Vec<u8>> = (0..256).map(|b| vec![b as u8]).collect();
                for &(a, b) in merges {
                    let mut v = table[a as usize].clone();
                    v.extend_from_slice(&table[b as usize]);
                    table.push(v);
                }
                let bytes: Vec<u8> = ids.iter().filter_map(|&i| table.get(i as usize)).flatten().copied().collect();
                String::from_utf8_lossy(&bytes).into_owned()
            }
        }
    }
}

/// Tudo o que o modelo precisa saber sobre os dados (vai junto no arquivo salvo).
#[derive(Serialize, Deserialize, Clone, Default)]
pub struct Meta {
    pub kind: String, // texto | tabela | imagem
    pub tokenizer: Option<Tokenizer>,
    pub context: usize,
    pub features: usize,
    pub classes: usize, // 0 = regressão
    pub names: Vec<String>,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub image: [usize; 3], // altura, largura, canais
    /// escala do alvo na regressão (y_std 0 = arquivo antigo, sem escala)
    #[serde(default)]
    pub y_mean: f32,
    #[serde(default)]
    pub y_std: f32,
}

impl Meta {
    /// tamanho natural da saída da rede
    pub fn outputs(&self) -> usize {
        match (&self.tokenizer, self.classes) {
            (Some(t), _) => t.vocab(),
            (None, 0) => 1,
            (None, c) => c,
        }
    }
}

pub enum Samples {
    Tokens(Vec<u32>),
    Items { x: Vec<f32>, size: usize, labels: Vec<u32>, values: Vec<f32> },
}

pub struct Dataset {
    pub meta: Meta,
    pub train: Samples,
    pub val: Samples,
}

pub enum Input {
    Ids(Vec<u32>, [usize; 2]),
    Floats(Vec<f32>, Vec<usize>),
}
pub enum Target {
    Ids(Vec<u32>),
    Floats(Vec<f32>),
}

impl Dataset {
    /// exemplos de treino (em texto, janelas de contexto)
    pub fn samples(&self) -> usize {
        match &self.train {
            Samples::Tokens(t) => t.len() / self.meta.context.max(1),
            Samples::Items { x, size, .. } => x.len() / size,
        }
    }
    pub fn batch(&self, val: bool, b: usize, rng: &mut Rng) -> (Input, Target) {
        match if val { &self.val } else { &self.train } {
            Samples::Tokens(ids) => {
                let t = self.meta.context.min(ids.len() - 1);
                let (mut x, mut y) = (Vec::with_capacity(b * t), Vec::with_capacity(b * t));
                for _ in 0..b {
                    let s = rng.below(ids.len() - t);
                    x.extend_from_slice(&ids[s..s + t]);
                    y.extend_from_slice(&ids[s + 1..s + t + 1]);
                }
                (Input::Ids(x, [b, t]), Target::Ids(y))
            }
            Samples::Items { x, size, labels, values } => {
                let n = x.len() / size;
                let mut data = Vec::with_capacity(b * size);
                let (mut l, mut v) = (Vec::new(), Vec::new());
                for _ in 0..b {
                    let i = rng.below(n);
                    data.extend_from_slice(&x[i * size..(i + 1) * size]);
                    if self.meta.classes > 0 {
                        l.push(labels[i]);
                    } else {
                        v.push(values[i]);
                    }
                }
                let shape = if self.meta.kind == "imagem" {
                    let [h, w, c] = self.meta.image;
                    vec![b, h, w, c]
                } else {
                    vec![b, *size]
                };
                let target = if self.meta.classes > 0 { Target::Ids(l) } else { Target::Floats(v) };
                (Input::Floats(data, shape), target)
            }
        }
    }
}

pub fn s<'a>(p: &'a Value, key: &str) -> &'a str {
    p.get(key).and_then(Value::as_str).unwrap_or("")
}
pub fn num(p: &Value, key: &str, default: f64) -> f64 {
    match p.get(key) {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(default),
        Some(Value::String(s)) => s.trim().replace(',', ".").parse().ok().filter(|v: &f64| v.is_finite()).unwrap_or(default),
        _ => default,
    }
}

const CORPUS: &str = include_str!("../exemplos/corpus.txt");

pub fn load(kind: &str, p: &Value) -> Result<Dataset, String> {
    match kind {
        "dados_texto" => load_text(p),
        "dados_tabela" => load_table(p),
        "dados_imagem" => load_images(p),
        _ => Err("bloco de dados desconhecido".into()),
    }
}

fn load_text(p: &Value) -> Result<Dataset, String> {
    let path = s(p, "arquivo");
    let mut text = if !path.trim().is_empty() {
        std::fs::read_to_string(path.trim()).map_err(|e| format!("não consegui ler {path}: {e}"))?
    } else if !s(p, "texto").trim().is_empty() {
        s(p, "texto").to_string()
    } else {
        CORPUS.to_string()
    };
    if text.len() > 4_000_000 {
        let mut cut = 4_000_000;
        while !text.is_char_boundary(cut) {
            cut -= 1;
        }
        text.truncate(cut);
    }
    let context = (num(p, "contexto", 64.0) as usize).clamp(4, 512);
    let bpe = (s(p, "tokenizador") == "bpe").then(|| (num(p, "vocabulario", 512.0) as usize).clamp(257, 8192));
    // o editor valida a cada mudança: não refaça o BPE do mesmo texto
    static CACHE: Mutex<Option<(String, usize, Tokenizer, Vec<u32>)>> = Mutex::new(None);
    let mut cache = bpe.map(|_| CACHE.lock().unwrap_or_else(|e| e.into_inner()));
    let hit = cache.as_deref().and_then(|c| c.as_ref()).filter(|c| Some(c.1) == bpe && c.0 == text).map(|c| (c.2.clone(), c.3.clone()));
    let (tok, mut train) = if let Some(hit) = hit {
        hit
    } else if let (Some(v), Some(c)) = (bpe, cache.as_deref_mut()) {
        let tok = Tokenizer::train_bpe(&text, v);
        let ids = tok.encode(&text);
        *c = Some((text, v, tok.clone(), ids.clone()));
        (tok, ids)
    } else {
        let mut c: Vec<char> = text.chars().collect();
        c.sort_unstable();
        c.dedup();
        if c.len() > 4096 {
            return Err("caracteres distintos demais; use o tokenizador bpe".into());
        }
        let tok = Tokenizer::Char(c);
        let ids = tok.encode(&text);
        (tok, ids)
    };
    drop(cache);
    if train.len() < context * 4 {
        return Err(format!("texto curto demais: {} tokens para contexto {context}", train.len()));
    }
    let cut = (train.len() / 10).max(context + 2);
    let val = train.split_off(train.len() - cut);
    let meta = Meta { kind: "texto".into(), tokenizer: Some(tok), context, ..Default::default() };
    Ok(Dataset { meta, train: Samples::Tokens(train), val: Samples::Tokens(val) })
}

fn split(meta: Meta, x: Vec<f32>, size: usize, labels: Vec<u32>, values: Vec<f32>) -> Dataset {
    let n = x.len() / size;
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = Rng(0x5eed_1234);
    for i in (1..n).rev() {
        order.swap(i, rng.below(i + 1));
    }
    let nval = (n / 10).max(1);
    let take = |idx: &[usize]| Samples::Items {
        x: idx.iter().flat_map(|&i| x[i * size..(i + 1) * size].iter().copied()).collect(),
        size,
        labels: if labels.is_empty() { vec![] } else { idx.iter().map(|&i| labels[i]).collect() },
        values: if values.is_empty() { vec![] } else { idx.iter().map(|&i| values[i]).collect() },
    };
    Dataset { train: take(&order[nval..]), val: take(&order[..nval]), meta }
}

/// deixa a coluna j com média 0 e desvio 1 (em f64: somas longas em f32 erram a média)
fn standardize(x: &mut [f32], j: usize, d: usize) -> (f32, f32) {
    let n = (x.len() / d) as f64;
    let mean = x.iter().skip(j).step_by(d).map(|&v| v as f64).sum::<f64>() / n;
    let std = (x.iter().skip(j).step_by(d).map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
    // coluna constante: não há escala para aprender
    let std = if std > 1e-6 * mean.abs() && std > 1e-30 { std } else { 1.0 };
    x.iter_mut().skip(j).step_by(d).for_each(|v| *v = ((*v as f64 - mean) / std) as f32);
    (mean as f32, std as f32)
}

fn load_table(p: &Value) -> Result<Dataset, String> {
    let source = s(p, "fonte");
    let mut rng = Rng(77);
    let mut meta = Meta { kind: "tabela".into(), features: 2, ..Default::default() };
    let (mut x, mut labels, mut values) = (Vec::new(), Vec::new(), Vec::new());
    match source {
        "" | "espiral" => {
            meta.classes = 3;
            for c in 0..3 {
                for i in 0..600 {
                    let r = i as f32 / 600.0;
                    let a = c as f32 * 2.094 + r * 4.5 + rng.normal() * 0.15;
                    x.extend([r * a.sin(), r * a.cos()]);
                    labels.push(c);
                }
            }
        }
        "xor" | "circulos" => {
            meta.classes = 2;
            for _ in 0..1500 {
                let (a, b) = (rng.f() * 2.0 - 1.0, rng.f() * 2.0 - 1.0);
                x.extend([a, b]);
                labels.push(if source == "xor" { u32::from((a > 0.0) != (b > 0.0)) } else { u32::from((a * a + b * b).sqrt() > 0.65) });
            }
        }
        "luas" => {
            meta.classes = 2;
            for i in 0..1500u32 {
                let a = rng.f() * std::f32::consts::PI;
                let c = i % 2;
                let (px, py) = if c == 0 { (a.cos(), a.sin()) } else { (1.0 - a.cos(), 0.4 - a.sin()) };
                x.extend([px + rng.normal() * 0.1, py + rng.normal() * 0.1]);
                labels.push(c);
            }
        }
        "seno" => {
            meta.features = 1;
            for _ in 0..1500 {
                let a = rng.f() * 2.0 - 1.0;
                x.push(a);
                values.push((a * 7.0).sin() * 0.8 + a * 0.5 + rng.normal() * 0.05);
            }
        }
        "csv" => {
            let path = s(p, "arquivo").trim();
            let text = std::fs::read_to_string(path).map_err(|e| format!("não consegui ler o CSV '{path}': {e}"))?;
            let text = text.trim_start_matches('\u{feff}');
            let regression = s(p, "tarefa") == "regressao";
            let sep = if text.lines().next().unwrap_or("").contains(';') { ';' } else { ',' };
            // (número da linha no arquivo, colunas)
            let rows: Vec<(usize, Vec<&str>)> = text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty())
                .map(|(i, l)| (i + 1, l.split(sep).map(|v| v.trim().trim_matches('"').trim()).collect())).collect();
            // com ';' a vírgula é decimal (Excel em português)
            let read = |v: &str| if sep == ';' { v.replace(',', ".").parse::<f32>() } else { v.parse::<f32>() };
            let number = |v: &str, line: usize| read(v).ok().filter(|x| x.is_finite()).ok_or(format!("linha {line}: '{v}' não é um número válido"));
            let cols = rows.first().map_or(0, |r| r.1.len());
            if cols < 2 {
                return Err("o CSV precisa de pelo menos 2 colunas (a última é o alvo)".into());
            }
            let header = rows[0].1[..cols - 1].iter().any(|v| !v.is_empty() && read(v).is_err());
            let mut names: HashMap<&str, u32> = HashMap::new();
            for (line, row) in rows.iter().skip(header as usize) {
                if row.len() != cols {
                    return Err(format!("linha {line} do CSV tem {} colunas, esperava {cols}", row.len()));
                }
                for v in &row[..cols - 1] {
                    x.push(number(v, *line)?);
                }
                let y = row[cols - 1];
                if regression {
                    values.push(number(y, *line)?);
                } else {
                    let n = names.len() as u32;
                    let id = *names.entry(y).or_insert(n);
                    if id == n {
                        meta.names.push(y.to_string());
                    }
                    labels.push(id);
                }
            }
            meta.features = cols - 1;
            meta.classes = if regression { 0 } else { names.len() };
            if x.len() / meta.features < 10 {
                return Err("o CSV precisa de pelo menos 10 linhas".into());
            }
            if !regression && !(2..=1000).contains(&meta.classes) {
                return Err(format!("{} classes distintas; para alvo numérico use tarefa = regressao", meta.classes));
            }
        }
        other => return Err(format!("fonte de tabela desconhecida: {other}")),
    }
    let d = meta.features;
    for j in 0..d {
        let (mean, std) = standardize(&mut x, j, d);
        meta.mean.push(mean);
        meta.std.push(std);
    }
    if meta.classes == 0 {
        (meta.y_mean, meta.y_std) = standardize(&mut values, 0, 1);
    }
    Ok(split(meta, x, d, labels, values))
}

const FONT: [[u8; 7]; 10] = [
    [14, 17, 19, 21, 25, 17, 14], [4, 12, 4, 4, 4, 4, 14], [14, 17, 1, 2, 4, 8, 31],
    [31, 2, 4, 2, 1, 17, 14], [2, 6, 10, 18, 31, 2, 2], [31, 16, 30, 1, 1, 17, 14],
    [6, 8, 16, 30, 17, 17, 14], [31, 1, 2, 4, 8, 8, 8], [14, 17, 17, 14, 17, 17, 14],
    [14, 17, 17, 15, 1, 2, 12],
];

/// Dígito 16x16 sintético: fonte 5x7 com escala, posição, brilho e ruído variados.
pub fn digit(d: usize, rng: &mut Rng) -> Vec<f32> {
    let mut img = vec![0.0f32; 256];
    let (sx, sy) = (1.6 + rng.f() * 0.8, 1.4 + rng.f() * 0.6);
    let (ox, oy) = (rng.f() * (16.0 - 5.0 * sx), rng.f() * (16.0 - 7.0 * sy));
    let ink = 0.7 + rng.f() * 0.3;
    for y in 0..16 {
        for x in 0..16 {
            let fx = (x as f32 + 0.5 - ox) / sx;
            let fy = (y as f32 + 0.5 - oy) / sy;
            let on = fx >= 0.0 && fy >= 0.0 && fx < 5.0 && fy < 7.0 && FONT[d][fy as usize] >> (4 - fx as usize) & 1 == 1;
            img[y * 16 + x] = (if on { ink } else { 0.0 } + rng.normal() * 0.08).clamp(0.0, 1.0);
        }
    }
    img
}

fn load_images(p: &Value) -> Result<Dataset, String> {
    let mut meta = Meta { kind: "imagem".into(), classes: 10, names: (0..10).map(|i| i.to_string()).collect(), ..Default::default() };
    let (mut x, mut labels) = (Vec::new(), Vec::new());
    if s(p, "fonte") == "mnist" {
        let dir = std::path::Path::new(s(p, "pasta").trim());
        let read = |name: &str| std::fs::read(dir.join(name)).map_err(|e| format!("MNIST: falta {name} (descompactado) em {}: {e}", dir.display()));
        let img = read("train-images-idx3-ubyte")?;
        let lab = read("train-labels-idx1-ubyte")?;
        let be = |b: &[u8], i: usize| b.get(i * 4..i * 4 + 4).map_or(0, |v| u32::from_be_bytes(v.try_into().unwrap()));
        if [be(&img, 0), be(&img, 2), be(&img, 3), be(&lab, 0)] != [2051, 28, 28, 2049] {
            return Err("arquivos MNIST inválidos (descompacte os .gz e confira os nomes)".into());
        }
        if img.len() < 16 + 784 * 10 || lab.len() < 8 + 10 {
            return Err("arquivos MNIST incompletos".into());
        }
        let n = ((img.len() - 16) / 784).min(lab.len() - 8).min(20_000);
        x = img[16..16 + n * 784].iter().map(|&v| v as f32 / 255.0).collect();
        labels = lab[8..8 + n].iter().map(|&v| u32::from(v.min(9))).collect();
        meta.image = [28, 28, 1];
    } else {
        let mut rng = Rng(1234);
        for i in 0..6000 {
            x.extend(digit(i % 10, &mut rng));
            labels.push((i % 10) as u32);
        }
        meta.image = [16, 16, 1];
    }
    let size = meta.image[0] * meta.image[1];
    meta.features = size;
    Ok(split(meta, x, size, labels, vec![]))
}
