//! Compila o grafo de blocos em uma rede executável.
use crate::autograd::{Tape, Var};
use crate::data::{num, s, Input, Meta, Rng};
use crate::gpu::{Gpu, Tensor};
use crate::pipeline::KINDS;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Serialize, Deserialize, Clone)]
pub struct Block {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub params: Value,
    #[serde(default)]
    pub x: f64,
    #[serde(default)]
    pub y: f64,
}
#[derive(Serialize, Deserialize, Clone)]
pub struct Link {
    pub from: String,
    pub to: String,
    #[serde(default)]
    pub port: usize,
    /// qual saída do bloco de origem
    #[serde(default)]
    pub out: usize,
    /// ligação de número: nome do parâmetro que recebe o valor
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
}

/// parâmetros que são texto ou escolha, não número
const TEXT_PARAMS: [&str; 19] = [
    "arquivo", "pasta", "texto", "tokenizador", "fonte", "tarefa", "funcao", "bias", "causal", "posicao", "estilo",
    "otimizador", "agenda", "op", "bits", "entrada", "formato", "existir", "final",
];

fn is_value_block(kind: &str) -> bool {
    matches!(kind, "constante" | "conta")
}
#[derive(Serialize, Deserialize, Clone)]
#[serde(from = "FileGraph")]
pub struct Graph {
    pub blocks: Vec<Block>,
    pub links: Vec<Link>,
}

/// Projeto como está no arquivo, inclusive os antigos.
#[derive(Deserialize)]
struct FileGraph {
    blocks: Vec<Block>,
    links: Vec<Link>,
    #[serde(default)]
    train: Value,
}

impl From<FileGraph> for Graph {
    /// Projetos antigos tinham um bloco Saída antes do treino (ou o treino fora dos blocos):
    /// a rede passa a ligar direto no Treinamento.
    fn from(f: FileGraph) -> Graph {
        let FileGraph { mut blocks, mut links, train } = f;
        let old: Vec<String> = blocks.iter().filter(|b| b.kind == "saida").map(|b| b.id.clone()).collect();
        if old.is_empty() {
            return Graph { blocks, links };
        }
        blocks.retain(|b| b.kind != "saida");
        let id = match blocks.iter().find(|b| b.kind == "treino") {
            Some(b) => b.id.clone(),
            None => {
                let mut id = "treino".to_string();
                while blocks.iter().any(|b| b.id == id) {
                    id.push('_');
                }
                blocks.push(Block { id: id.clone(), kind: "treino".into(), params: train, x: 0.0, y: 0.0 });
                id
            }
        };
        links.retain(|l| !old.contains(&l.from));
        for l in links.iter_mut().filter(|l| old.contains(&l.to)) {
            l.to = id.clone();
        }
        Graph { blocks, links }
    }
}

impl Graph {
    pub fn data_block(&self) -> Result<&Block, (String, String)> {
        let d: Vec<&Block> = self.blocks.iter().filter(|b| b.kind.starts_with("dados_")).collect();
        match d.len() {
            1 => Ok(d[0]),
            0 => Err((String::new(), "adicione um bloco de Dados".into())),
            _ => Err((d[1].id.clone(), "use só um bloco de Dados".into())),
        }
    }

    /// Número que sai de um bloco (constante, conta ou as saídas extras de Dados).
    fn value(&self, id: &str, out: usize, meta: Option<&Meta>, depth: usize) -> Result<Option<f64>, (String, String)> {
        let Some(b) = self.blocks.iter().find(|b| b.id == id) else { return Ok(None) };
        let err = |m: &str| Err((b.id.clone(), m.to_string()));
        if depth > 64 {
            return err("as ligações de números formam um ciclo");
        }
        if b.kind.starts_with("dados_") {
            return match (out, meta) {
                (0, _) => err("esta saída é um tensor; ligue uma saída de número"),
                (_, None) => err("os números de Dados não podem alimentar o próprio bloco de Dados"),
                (1, Some(m)) => Ok(Some(m.outputs() as f64)),
                (_, Some(m)) => Ok(Some(if m.kind == "texto" { m.context } else { m.features } as f64)),
            };
        }
        if !is_value_block(&b.kind) {
            return err("esta saída é um tensor; ligue um bloco Constante ou Conta");
        }
        let p = self.params_of(b, meta, depth + 1)?;
        let v = if b.kind == "constante" {
            num(&p, "valor", 0.0)
        } else {
            let (x, y) = (num(&p, "a", 0.0), num(&p, "b", 0.0));
            match s(&p, "op") {
                "menos" => x - y,
                "vezes" => x * y,
                "dividir" => x / y,
                _ => x + y,
            }
        };
        if v.is_finite() { Ok(Some(v)) } else { err("o resultado da conta não é um número válido") }
    }

    /// Parâmetros de um bloco com os números ligados por fio já no lugar.
    pub fn params_of(&self, b: &Block, meta: Option<&Meta>, depth: usize) -> Result<Value, (String, String)> {
        let mut p = if b.params.is_object() { b.params.clone() } else { json!({}) };
        for l in self.links.iter().filter(|l| l.to == b.id) {
            let Some(k) = &l.param else { continue };
            if TEXT_PARAMS.contains(&k.as_str()) {
                return Err((b.id.clone(), format!("'{k}' não aceita número")));
            }
            if let Some(v) = self.value(&l.from, l.out, meta, depth)? {
                p[k] = json!(v);
            }
        }
        for (k, v) in p.as_object().unwrap() {
            if let (false, Value::String(t)) = (TEXT_PARAMS.contains(&k.as_str()), v) {
                let ok = t.trim().is_empty() || t.trim().replace(',', ".").parse::<f64>().is_ok_and(f64::is_finite);
                if !ok {
                    return Err((b.id.clone(), format!("{k}: '{t}' não é um número")));
                }
            }
        }
        Ok(p)
    }

    pub fn data_params(&self) -> Result<Value, (String, String)> {
        self.params_of(self.data_block()?, None, 0)
    }

    pub fn train_block(&self) -> Result<&Block, (String, String)> {
        let t: Vec<&Block> = self.blocks.iter().filter(|b| b.kind == "treino").collect();
        match t.len() {
            1 => Ok(t[0]),
            0 => Err((String::new(), "adicione um bloco Treinamento e ligue nele a última camada da rede".into())),
            _ => Err((t[1].id.clone(), "use só um bloco de Treinamento".into())),
        }
    }

    pub fn train_params(&self, meta: Option<&Meta>) -> Result<Value, (String, String)> {
        self.params_of(self.train_block()?, meta, 0)
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Shape {
    Ids(usize),
    Seq(usize, usize),
    Flat(usize),
    Img(usize, usize, usize),
    /// tabela de pesos [linhas, colunas], não um dado do lote
    Weights(usize, usize),
}
impl Shape {
    pub fn text(self) -> String {
        match self {
            Shape::Ids(t) => format!("tokens [{t}]"),
            Shape::Seq(t, d) => format!("[{t}, {d}]"),
            Shape::Flat(d) => format!("[{d}]"),
            Shape::Img(h, w, c) => format!("[{h}×{w}×{c}]"),
            Shape::Weights(v, d) => format!("tabela [{v}, {d}]"),
        }
    }
    fn last(self) -> usize {
        match self {
            Shape::Ids(t) => t,
            Shape::Seq(_, d) | Shape::Flat(d) => d,
            Shape::Img(_, _, c) => c,
            Shape::Weights(_, d) => d,
        }
    }
    fn with_last(self, n: usize) -> Shape {
        match self {
            Shape::Seq(t, _) => Shape::Seq(t, n),
            Shape::Img(h, w, _) => Shape::Img(h, w, n),
            _ => Shape::Flat(n),
        }
    }
    fn size(self) -> usize {
        match self {
            Shape::Ids(t) => t,
            Shape::Seq(t, d) => t * d,
            Shape::Flat(d) => d,
            Shape::Img(h, w, c) => h * w * c,
            Shape::Weights(..) => 0,
        }
    }
}

#[derive(Clone, Copy)]
struct Lin {
    w: usize,
    b: Option<usize>,
}
#[derive(Clone, Copy)]
struct Ln {
    g: usize,
    /// None = RMSNorm
    b: Option<usize>,
}
#[derive(Clone, Copy)]
struct Attn {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    heads: usize,
    causal: bool,
    rope: bool,
}
#[derive(Clone, Copy)]
struct Gru {
    x: Lin,
    gates: Lin,
    cand: Lin,
    hidden: usize,
}
#[derive(Clone, Copy)]
struct Tb {
    ln1: Ln,
    attn: Attn,
    ln2: Ln,
    up: Lin,
    /// porta do SwiGLU (estilo Llama)
    gate: Option<Lin>,
    down: Lin,
}

enum Layer {
    Input,
    Embed(usize),
    Position(usize),
    Linear(Lin),
    Act(usize),
    Norm(Ln),
    Dropout(f32),
    Attention(Attn),
    Transformer(Vec<Tb>, f32),
    Conv(Lin, usize),
    Pool,
    Flatten,
    Add,
    Mul,
    Concat,
    Mlp(Vec<Lin>, usize),
    /// camadas densas de larguras diferentes; `answer` = a última não leva ativação
    Net { list: Vec<Lin>, op: usize, flat: bool, answer: bool },
    SwiGlu(Lin, Lin, Lin),
    Residual { a: Lin, norm: Ln, b: Lin, k: usize },
    Patches(usize),
    Mean,
    Gru(Gru),
    /// último passo de uma sequência
    Last,
    /// recorte da última dimensão: (início, tamanho)
    Cut(usize, usize),
    /// os próprios pesos, para compartilhar
    Table(usize),
    /// multiplica pela tabela recebida (transposta)
    Tied(Option<usize>),
}

struct PNode {
    layer: Layer,
    inputs: Vec<usize>,
}

#[derive(Clone)]
pub struct Spec {
    /// bloco.papel, usado na exportação safetensors
    pub name: String,
    pub len: usize,
    pub shape: Vec<usize>,
    std: f32,
    fill: f32,
    pub decay: bool,
}

pub struct Plan {
    nodes: Vec<PNode>,
    pub specs: Vec<Spec>,
    output: usize,
    /// formato de cada saída do bloco
    pub shapes: HashMap<String, Vec<String>>,
    pub block_params: HashMap<String, usize>,
    /// floats de ativação por exemplo do lote (estimativa)
    pub activations: usize,
}

impl Plan {
    pub fn param_count(&self) -> usize {
        self.specs.iter().map(|s| s.len).sum()
    }
    pub fn memory(&self, batch: usize) -> usize {
        // pesos + gradiente + 2 momentos, e ativações com seus gradientes
        self.param_count() * 16 + self.activations * batch * 6 + 32_000_000
    }
    pub fn report(&self) -> Value {
        json!({"shapes": self.shapes, "block_params": self.block_params, "params": self.param_count()})
    }
}

struct Builder {
    specs: Vec<Spec>,
    block: String,
}
impl Builder {
    fn param(&mut self, name: &str, shape: &[usize], std: f32, fill: f32, decay: bool) -> Result<usize, String> {
        let len: usize = shape.iter().product();
        if len > 16_000_000 {
            return Err(format!("camada grande demais para a GPU ({len} pesos)"));
        }
        self.specs.push(Spec { name: format!("{}.{name}", self.block), len, shape: shape.to_vec(), std, fill, decay });
        Ok(self.specs.len() - 1)
    }
    fn linear(&mut self, name: &str, i: usize, o: usize, std: f32, bias: bool) -> Result<Lin, String> {
        let w = self.param(&format!("{name}.weight"), &[i, o], std, 0.0, true)?;
        let b = if bias { Some(self.param(&format!("{name}.bias"), &[o], 0.0, 0.0, false)?) } else { None };
        Ok(Lin { w, b })
    }
    fn norm(&mut self, name: &str, d: usize, rms: bool) -> Result<Ln, String> {
        let g = self.param(&format!("{name}.weight"), &[d], 0.0, 1.0, false)?;
        let b = if rms { None } else { Some(self.param(&format!("{name}.bias"), &[d], 0.0, 0.0, false)?) };
        Ok(Ln { g, b })
    }
    fn attention(&mut self, name: &str, d: usize, heads: usize, causal: bool, rope: bool, out_scale: f32) -> Result<Attn, String> {
        if heads == 0 || d % heads != 0 {
            return Err(format!("a dimensão {d} não é divisível por {heads} cabeças"));
        }
        if heads > 63 {
            return Err("use no máximo 63 cabeças".into());
        }
        if rope && (d / heads) % 2 != 0 {
            return Err(format!("posição rotativa precisa de dimensão par por cabeça ({d}/{heads} = {})", d / heads));
        }
        let mut lin = |part: &str, std: f32| self.linear(&format!("{name}.{part}"), d, d, std, false);
        Ok(Attn { q: lin("q", 0.02)?, k: lin("k", 0.02)?, v: lin("v", 0.02)?, o: lin("o", 0.02 * out_scale)?, heads, causal, rope })
    }
}

/// largura interna do SwiGLU: 2/3 da MLP comum, múltiplo de 8
fn swiglu_width(d: usize, mult: usize) -> usize {
    (d * mult * 2 / 3).max(1).div_ceil(8) * 8
}

fn activation_code(p: &Value) -> usize {
    match s(p, "funcao") {
        "gelu" => 2,
        "tanh" => 3,
        "sigmoide" => 4,
        "silu" => 6,
        "leaky" => 7,
        "softmax" => SOFTMAX,
        _ => 1,
    }
}
const SOFTMAX: usize = 100;

pub fn plan(graph: &Graph, meta: &Meta) -> Result<Plan, (String, String)> {
    let data = graph.data_block()?;
    let n = graph.blocks.len();
    let index: HashMap<&str, usize> = graph.blocks.iter().enumerate().map(|(i, b)| (b.id.as_str(), i)).collect();
    if index.len() != n {
        return Err((String::new(), "há blocos com id repetido".into()));
    }
    let end = index[graph.train_block()?.id.as_str()];
    // (porta, bloco de origem, saída de origem)
    let mut inputs: Vec<Vec<(usize, usize, usize)>> = vec![vec![]; n];
    for l in graph.links.iter().filter(|l| l.param.is_none()) {
        if let (Some(&a), Some(&b)) = (index.get(l.from.as_str()), index.get(l.to.as_str())) {
            let after = |i: usize| KINDS.contains(&graph.blocks[i].kind.as_str());
            if (after(a) || a == end) && !after(b) {
                return Err((l.to.clone(), "recebe um modelo treinado, que só liga em blocos de depois do treino (Quantizar, Avaliar, Salvar…)".into()));
            }
            if inputs[b].iter().any(|x| x.0 == l.port) {
                return Err((l.to.clone(), "há duas ligações na mesma entrada".into()));
            }
            inputs[b].push((l.port, a, l.out));
        }
    }
    inputs.iter_mut().for_each(|v| v.sort_unstable());

    // ordem topológica só do que alimenta o treino
    let mut order = Vec::new();
    let mut state = vec![0u8; n];
    let mut stack = vec![(end, false)];
    while let Some((i, done)) = stack.pop() {
        if done {
            state[i] = 2;
            order.push(i);
            continue;
        }
        match state[i] {
            2 => continue,
            1 => return Err((graph.blocks[i].id.clone(), "as ligações formam um ciclo".into())),
            _ => {}
        }
        state[i] = 1;
        stack.push((i, true));
        for &(_, p, _) in &inputs[i] {
            if state[p] != 2 {
                stack.push((p, false));
            }
        }
    }

    let mut b = Builder { specs: vec![], block: String::new() };
    let mut nodes: Vec<PNode> = Vec::new();
    let mut shape_of: Vec<Shape> = Vec::new();
    let mut place: HashMap<(usize, usize), usize> = HashMap::new();
    let mut shapes = HashMap::new();
    let mut block_params = HashMap::new();
    let mut activations = 0usize;
    // quantas camadas Transformer existem de fato no caminho até a saída
    let mut depth = 0;
    for &i in order.iter().filter(|&&i| graph.blocks[i].kind == "transformer") {
        depth += (num(&graph.params_of(&graph.blocks[i], Some(meta), 0)?, "n", 1.0) as usize).clamp(1, 48);
    }
    let res_scale = 1.0 / (2.0 * depth.max(1) as f32).sqrt();

    for &i in &order {
        let blk = &graph.blocks[i];
        let err = |m: String| (blk.id.clone(), m);
        if is_value_block(&blk.kind) {
            return Err(err("esta saída é um número; ligue-a na entrada de uma configuração".into()));
        }
        let mut ins: Vec<usize> = Vec::new();
        for &(_, from, out) in &inputs[i] {
            match place.get(&(from, out)) {
                Some(&k) => ins.push(k),
                None => return Err(err(format!("a entrada vem de uma saída que não é tensor (bloco {})", graph.blocks[from].id))),
            }
        }
        let (least, most) = match blk.kind.as_str() {
            "somar" | "concatenar" | "multiplicar" => (2, 16),
            "atencao" | "linear" => (1, 2),
            k if k.starts_with("dados_") => (0, 0),
            _ => (1, 1),
        };
        if ins.len() < least || ins.len() > most || (most <= 2 && ins.len() > 0 && inputs[i][0].0 != 0) {
            return Err(err(if ins.len() > most { "tem ligações demais na entrada".into() } else if least == 2 { "ligue pelo menos 2 entradas".into() } else if i == end { "ligue aqui a última camada da rede".into() } else { "falta ligar a entrada".into() }));
        }
        if i == end {
            let got = shape_of[ins[0]];
            let need = meta.outputs();
            let ok = match meta.kind.as_str() {
                "texto" => matches!(got, Shape::Seq(_, d) if d == need),
                _ => got == Shape::Flat(need),
            };
            if !ok {
                return Err(err(format!("recebe {}, mas a rede precisa terminar com {need} valores — termine com um Linear de saída = 0 (automático)", got.text())));
            }
            if b.specs.is_empty() {
                return Err(err("a rede não tem nenhum peso para treinar".into()));
            }
            return Ok(Plan { nodes, specs: b.specs, output: ins[0], shapes, block_params, activations });
        }
        let x = ins.first().map(|&k| shape_of[k]);
        let p = &graph.params_of(blk, Some(meta), 0)?;
        b.block = blk.id.clone();
        let before: usize = b.specs.iter().map(|s| s.len).sum();
        let dense = |x: Shape| -> Result<usize, (String, String)> {
            if matches!(x, Shape::Ids(_)) {
                Err((blk.id.clone(), "recebe tokens; coloque um Embedding antes".into()))
            } else if matches!(x, Shape::Weights(..)) {
                Err((blk.id.clone(), "recebe uma tabela de pesos; ela só serve na entrada 'pesos' do Linear".into()))
            } else {
                Ok(x.last())
            }
        };
        // saídas além da primeira: (saída, camada, formato), cada uma lê a saída principal
        let mut extra: Vec<(usize, Layer, Shape)> = vec![];
        let (layer, out) = match blk.kind.as_str() {
            k if k.starts_with("dados_") => {
                let sh = match meta.kind.as_str() {
                    "texto" => Shape::Ids(meta.context),
                    "imagem" => Shape::Img(meta.image[0], meta.image[1], meta.image[2]),
                    _ => Shape::Flat(meta.features),
                };
                (Layer::Input, sh)
            }
            "embedding" => {
                let Some(Shape::Ids(t)) = x else { return Err(err("Embedding só recebe tokens de um bloco Dados de texto".into())) };
                let d = (num(p, "dim", 128.0) as usize).clamp(1, 2048);
                let w = b.param("weight", &[meta.outputs(), d], 0.02, 0.0, true).map_err(err)?;
                extra.push((1, Layer::Table(w), Shape::Weights(meta.outputs(), d)));
                (Layer::Embed(w), Shape::Seq(t, d))
            }
            "posicional" => {
                let Some(Shape::Seq(t, d)) = x else { return Err(err("Posição precisa de uma sequência [T, D]".into())) };
                let w = b.param("weight", &[t, d], 0.01, 0.0, false).map_err(err)?;
                (Layer::Position(w), Shape::Seq(t, d))
            }
            "linear" => {
                let x = x.unwrap();
                let d = dense(x)?;
                if let Some(&k) = ins.get(1) {
                    let Shape::Weights(v, wd) = shape_of[k] else {
                        return Err(err("a entrada 'pesos' só aceita a saída 'tabela' de um Embedding".into()));
                    };
                    if wd != d {
                        return Err(err(format!("a tabela tem {wd} colunas, mas a entrada tem {d}")));
                    }
                    let bias = if s(p, "bias") != "nao" { Some(b.param("linear.bias", &[v], 0.0, 0.0, false).map_err(err)?) } else { None };
                    (Layer::Tied(bias), x.with_last(v))
                } else {
                if num(p, "saida", 0.0) < 0.0 {
                    return Err(err("o número de saídas não pode ser negativo".into()));
                }
                let mut o = num(p, "saida", 0.0) as usize;
                if o == 0 {
                    o = meta.outputs();
                }
                let std = if matches!(x, Shape::Seq(..)) { 0.02 } else { 1.0 / (d as f32).sqrt() };
                let l = b.linear("linear", d, o.min(16384), std, s(p, "bias") != "nao").map_err(err)?;
                (Layer::Linear(l), x.with_last(o.min(16384)))
                }
            }
            "ativacao" => {
                let x = x.unwrap();
                dense(x)?;
                let op = activation_code(p);
                (Layer::Act(op), x)
            }
            "layernorm" | "rmsnorm" => {
                let x = x.unwrap();
                let d = dense(x)?;
                if d < 2 {
                    return Err(err(format!("normalizar {} apaga a informação: a última dimensão só tem 1 valor", x.text())));
                }
                let ln = b.norm("norm", d, blk.kind == "rmsnorm").map_err(err)?;
                (Layer::Norm(ln), x)
            }
            "dropout" => {
                let x = x.unwrap();
                dense(x)?;
                (Layer::Dropout(num(p, "p", 0.1).clamp(0.0, 0.95) as f32), x)
            }
            "atencao" => {
                let Some(Shape::Seq(t, d)) = x else { return Err(err("Atenção precisa de uma sequência [T, D]".into())) };
                let mut causal = s(p, "causal") != "nao";
                let mut seen = t;
                if let Some(&k) = ins.get(1) {
                    let Shape::Seq(mt, md) = shape_of[k] else { return Err(err("a memória precisa ser uma sequência [T, D]".into())) };
                    if md != d {
                        return Err(err(format!("a memória tem dimensão {md}, mas a entrada tem {d}")));
                    }
                    seen = mt;
                    if causal && mt != t {
                        if meta.kind == "texto" {
                            return Err(err("entrada e memória precisam do mesmo comprimento".into()));
                        }
                        causal = false;
                    }
                }
                if meta.kind == "texto" && !causal {
                    return Err(err("em modelo de linguagem a atenção precisa ser causal (senão ela vê a resposta)".into()));
                }
                let a = b.attention("attn", d, num(p, "cabecas", 4.0) as usize, causal, s(p, "posicao") == "rope", 1.0).map_err(err)?;
                activations += (t + seen) * d * 4 + t * seen * a.heads * 2;
                (Layer::Attention(a), Shape::Seq(t, d))
            }
            "transformer" => {
                let Some(Shape::Seq(t, d)) = x else { return Err(err("Transformer precisa de uma sequência [T, D]".into())) };
                let reps = (num(p, "n", 1.0) as usize).clamp(1, 48);
                let heads = num(p, "cabecas", 4.0) as usize;
                let mult = (num(p, "mlp", 4.0) as usize).clamp(1, 8);
                let llama = s(p, "estilo") == "llama";
                let hidden = if llama { swiglu_width(d, mult) } else { d * mult };
                let causal = meta.kind == "texto";
                let mut list = vec![];
                for r in 0..reps {
                    let mut tb = || -> Result<Tb, String> {
                        let n = |part: &str| format!("{r}.{part}");
                        Ok(Tb {
                            ln1: b.norm(&n("norm1"), d, llama)?,
                            attn: b.attention(&n("attn"), d, heads, causal, llama, res_scale)?,
                            ln2: b.norm(&n("norm2"), d, llama)?,
                            up: b.linear(&n("mlp.up"), d, hidden, 0.02, !llama)?,
                            gate: if llama { Some(b.linear(&n("mlp.gate"), d, hidden, 0.02, false)?) } else { None },
                            down: b.linear(&n("mlp.down"), hidden, d, 0.02 * res_scale, !llama)?,
                        })
                    };
                    list.push(tb().map_err(err)?);
                }
                activations += t * d * reps * 16 + t * t * heads * reps * 2;
                (Layer::Transformer(list, num(p, "dropout", 0.0) as f32), Shape::Seq(t, d))
            }
            "conv2d" => {
                let Some(Shape::Img(h, w, c)) = x else { return Err(err("Conv2D precisa de uma imagem".into())) };
                let f = (num(p, "filtros", 16.0) as usize).clamp(1, 512);
                let k = (num(p, "kernel", 3.0) as usize).clamp(1, 7) | 1;
                let l = b.linear("conv", k * k * c, f, (2.0 / (k * k * c) as f32).sqrt(), true).map_err(err)?;
                activations += h * w * k * k * c;
                (Layer::Conv(l, k), Shape::Img(h, w, f))
            }
            "residual_conv" => {
                let Some(Shape::Img(h, w, c)) = x else { return Err(err("Bloco residual precisa de uma imagem".into())) };
                let k = (num(p, "kernel", 3.0) as usize).clamp(1, 7) | 1;
                let i = k * k * c;
                let mut make = || -> Result<Layer, String> {
                    Ok(Layer::Residual {
                        a: b.linear("conv1", i, c, (2.0 / i as f32).sqrt(), true)?,
                        norm: b.norm("norm", c, false)?,
                        b: b.linear("conv2", i, c, 0.2 * (1.0 / i as f32).sqrt(), true)?,
                        k,
                    })
                };
                let l = make().map_err(err)?;
                activations += 2 * h * w * i + 6 * h * w * c;
                (l, Shape::Img(h, w, c))
            }
            "patches" => {
                let Some(Shape::Img(h, w, c)) = x else { return Err(err("Recortes precisa de uma imagem".into())) };
                let l = (num(p, "lado", 4.0) as usize).max(1);
                if h % l != 0 || w % l != 0 {
                    return Err(err(format!("o lado {l} não divide a imagem {h}×{w}")));
                }
                (Layer::Patches(l), Shape::Seq(h / l * (w / l), l * l * c))
            }
            "media" => {
                if meta.kind == "texto" {
                    return Err(err("em modelo de linguagem a saída é por posição; não tire a média".into()));
                }
                match x {
                    Some(Shape::Seq(_, d) | Shape::Img(_, _, d)) => (Layer::Mean, Shape::Flat(d)),
                    _ => return Err(err("Média global precisa de uma sequência ou imagem".into())),
                }
            }
            "rede" => {
                let x = x.unwrap();
                dense(x)?;
                // fora de texto, uma imagem ou sequência vira um vetor só
                let flat = meta.kind != "texto" && !matches!(x, Shape::Flat(_));
                let x = if flat { Shape::Flat(x.size()) } else { x };
                let mut d = x.last();
                let mut list = vec![];
                for i in 1..=(num(p, "camadas", 3.0) as usize).clamp(1, 10) {
                    let width = num(p, &format!("c{i}"), 64.0) as usize;
                    if !(1..=8192).contains(&width) {
                        return Err(err(format!("a camada {i} precisa ter de 1 a 8192 neurônios")));
                    }
                    list.push(b.linear(&format!("camada{i}"), d, width, 1.0 / (d as f32).sqrt(), true).map_err(err)?);
                    d = width;
                    activations += 2 * x.with_last(d).size();
                }
                let answer = s(p, "final") != "nao";
                if answer {
                    let std = if matches!(x, Shape::Seq(..)) { 0.02 } else { 1.0 / (d as f32).sqrt() };
                    list.push(b.linear("resposta", d, meta.outputs(), std, true).map_err(err)?);
                    d = meta.outputs();
                }
                (Layer::Net { list, op: activation_code(p), flat, answer }, x.with_last(d))
            }
            "mlp" => {
                let x = x.unwrap();
                let mut d = dense(x)?;
                let width = (num(p, "largura", 64.0) as usize).clamp(1, 8192);
                let mut list = vec![];
                for i in 0..(num(p, "camadas", 2.0) as usize).clamp(1, 32) {
                    list.push(b.linear(&format!("{i}"), d, width, 1.0 / (d as f32).sqrt(), true).map_err(err)?);
                    d = width;
                    activations += 2 * x.with_last(d).size();
                }
                let op = activation_code(p);
                (Layer::Mlp(list, op), x.with_last(d))
            }
            "swiglu" => {
                let x = x.unwrap();
                let d = dense(x)?;
                let h = swiglu_width(d, (num(p, "mlp", 4.0) as usize).clamp(1, 8));
                let std = 1.0 / (d as f32).sqrt();
                let up = b.linear("up", d, h, std, false).map_err(err)?;
                let gate = b.linear("gate", d, h, std, false).map_err(err)?;
                let down = b.linear("down", h, d, 1.0 / (h as f32).sqrt(), false).map_err(err)?;
                activations += 4 * x.with_last(h).size();
                (Layer::SwiGlu(up, gate, down), x)
            }
            "gru" => {
                let Some(Shape::Seq(t, d)) = x else { return Err(err("GRU precisa de uma sequência [T, D]".into())) };
                let h = (num(p, "oculto", 128.0) as usize).clamp(1, 1024);
                let (sx, sh) = (1.0 / (d as f32).sqrt(), 1.0 / (h as f32).sqrt());
                let mut make = || -> Result<Gru, String> {
                    Ok(Gru {
                        x: b.linear("entrada", d, 3 * h, sx, true)?,
                        gates: b.linear("portas", h, 2 * h, sh, false)?,
                        cand: b.linear("candidato", h, h, sh, false)?,
                        hidden: h,
                    })
                };
                let g = make().map_err(err)?;
                activations += t * h * 18;
                extra.push((1, Layer::Last, Shape::Flat(h)));
                (Layer::Gru(g), Shape::Seq(t, h))
            }
            "dividir" => {
                let x = x.unwrap();
                let d = dense(x)?;
                let parts = (num(p, "partes", 2.0) as usize).clamp(2, 8);
                if d % parts != 0 {
                    return Err(err(format!("a dimensão {d} não divide em {parts} partes iguais")));
                }
                let k = d / parts;
                for i in 1..parts {
                    extra.push((i, Layer::Cut(i * k, k), x.with_last(k)));
                }
                (Layer::Cut(0, k), x.with_last(k))
            }
            "maxpool" => {
                let Some(Shape::Img(h, w, c)) = x else { return Err(err("MaxPool precisa de uma imagem".into())) };
                if h < 2 || w < 2 {
                    return Err(err("imagem pequena demais para pooling".into()));
                }
                (Layer::Pool, Shape::Img(h / 2, w / 2, c))
            }
            "achatar" => {
                let x = x.unwrap();
                if meta.kind == "texto" {
                    return Err(err("não achate em modelo de linguagem: a saída é por posição".into()));
                }
                dense(x)?;
                (Layer::Flatten, Shape::Flat(x.size()))
            }
            "somar" | "multiplicar" => {
                let a = x.unwrap();
                dense(a)?;
                if let Some(&k) = ins.iter().find(|&&k| shape_of[k] != a) {
                    return Err(err(format!("as entradas têm formatos diferentes: {} e {}", a.text(), shape_of[k].text())));
                }
                activations += a.size() * (ins.len() - 2);
                (if blk.kind == "somar" { Layer::Add } else { Layer::Mul }, a)
            }
            "concatenar" => {
                let a = x.unwrap();
                let mut total = 0;
                for &k in &ins {
                    total += dense(shape_of[k])?;
                    if shape_of[k].with_last(0) != a.with_last(0) {
                        return Err(err(format!("não dá para concatenar {} com {}", a.text(), shape_of[k].text())));
                    }
                }
                activations += a.with_last(total).size() * (ins.len() - 2);
                (Layer::Concat, a.with_last(total))
            }
            other => return Err(err(format!("bloco desconhecido: {other}"))),
        };
        if out.last() > 1 << 24 || out.size() > 1 << 28 {
            return Err(err(format!("saída grande demais: {}", out.text())));
        }
        activations += out.size();
        let after: usize = b.specs.iter().map(|s| s.len).sum();
        block_params.insert(blk.id.clone(), after - before);
        let mut texts = vec![out.text()];
        // Dividir e Embedding tiram as saídas extras da entrada/pesos; GRU, da própria saída
        let source = if matches!(layer, Layer::Gru(_)) { vec![nodes.len()] } else { ins.clone() };
        place.insert((i, 0), nodes.len());
        nodes.push(PNode { layer, inputs: ins });
        shape_of.push(out);
        for (o, layer, shape) in extra {
            texts.push(shape.text());
            // só calcula a saída extra se alguém a usa
            if inputs.iter().flatten().any(|l| l.1 == i && l.2 == o) {
                place.insert((i, o), nodes.len());
                nodes.push(PNode { layer, inputs: source.clone() });
                shape_of.push(shape);
                activations += shape.size();
            }
        }
        shapes.insert(blk.id.clone(), texts);
    }
    Err((data.id.clone(), "ligue os blocos até a Saída".into()))
}

pub struct Param {
    pub value: Arc<Tensor>,
    pub m: Tensor,
    pub v: Tensor,
}

pub struct Model {
    pub plan: Plan,
    pub params: Vec<Param>,
}

impl Model {
    pub fn new(gpu: &Arc<Gpu>, plan: Plan, seed: u64) -> Model {
        let mut rng = Rng(seed | 1);
        let params = plan
            .specs
            .iter()
            .map(|s| {
                let init: Vec<f32> = (0..s.len).map(|_| if s.std > 0.0 { rng.normal() * s.std } else { s.fill }).collect();
                Param { value: Arc::new(gpu.upload(&init)), m: gpu.zeros(s.len), v: gpu.zeros(s.len) }
            })
            .collect();
        Model { plan, params }
    }

    /// Só para inferência: sem os momentos do otimizador.
    pub fn frozen(gpu: &Arc<Gpu>, plan: Plan, weights: &[Vec<f32>]) -> Model {
        let params = weights.iter().map(|w| Param { value: Arc::new(gpu.upload(w)), m: gpu.zeros(1), v: gpu.zeros(1) }).collect();
        Model { plan, params }
    }

    /// Devolve a variável de saída e as variáveis dos parâmetros.
    pub fn forward(&self, t: &mut Tape, input: &Input) -> (Var, Vec<Var>) {
        let pv: Vec<Var> = self.params.iter().zip(&self.plan.specs).map(|(p, s)| t.leaf(p.value.clone(), s.shape.clone(), t.train)).collect();
        let mut vals: Vec<Var> = Vec::with_capacity(self.plan.nodes.len());
        let lin = |t: &mut Tape, x: Var, l: Lin| {
            let y = t.matmul_w(x, pv[l.w]);
            match l.b {
                Some(b) => {
                    let n = t.len(b);
                    let out = t.add_b(y, pv[b], n);
                    t.free(y);
                    out
                }
                None => y,
            }
        };
        let norm = |t: &mut Tape, x: Var, l: Ln| {
            let h = t.normalize(x, l.b.is_none());
            let m = t.mul_b(h, pv[l.g]);
            t.free(h);
            let Some(b) = l.b else { return m };
            let n = t.len(pv[b]);
            let out = t.add_b(m, pv[b], n);
            t.free(m);
            out
        };
        let act = |t: &mut Tape, x: Var, op: usize| if op == SOFTMAX { t.softmax(x, false, 1.0) } else { t.activation(x, op) };
        let swiglu = |t: &mut Tape, x: Var, up: Lin, gate: Lin, down: Lin| {
            let u = lin(t, x, up);
            let g = lin(t, x, gate);
            let s = t.activation(g, 6);
            t.free(g);
            let m = t.mul_b(u, s);
            t.free(u);
            t.free(s);
            let out = lin(t, m, down);
            t.free(m);
            out
        };
        let attention = |t: &mut Tape, x: Var, memory: Var, a: Attn| {
            let split = |t: &mut Tape, src: Var, l: Lin| {
                let y = lin(t, src, l);
                let h = t.split_heads(y, a.heads);
                t.free(y);
                h
            };
            let q = split(t, x, a.q);
            let k = split(t, memory, a.k);
            let v = split(t, memory, a.v);
            let turn = |t: &mut Tape, x: Var| {
                let y = t.rope(x);
                t.free(x);
                y
            };
            let (q, k) = if a.rope { (turn(t, q), turn(t, k)) } else { (q, k) };
            let dh = *t.shape(q).last().unwrap();
            let scores = t.bmm(q, k, true);
            let probs = t.softmax(scores, a.causal, 1.0 / (dh as f32).sqrt());
            t.free(scores);
            let y = t.bmm(probs, v, false);
            for used in [q, k, v, probs] {
                t.free(used);
            }
            let m = t.merge_heads(y, a.heads);
            t.free(y);
            let out = lin(t, m, a.o);
            t.free(m);
            out
        };
        for node in &self.plan.nodes {
            let ins: Vec<Var> = node.inputs.iter().map(|&i| vals[i]).collect();
            let v = match &node.layer {
                Layer::Input => match input {
                    Input::Floats(d, shape) => {
                        let tensor = Arc::new(t.gpu.upload(d));
                        t.leaf(tensor, shape.clone(), false)
                    }
                    // os tokens são lidos direto pelo Embedding
                    Input::Ids(_, [b, len]) => {
                        let tensor = Arc::new(t.gpu.alloc(1));
                        t.leaf(tensor, vec![*b, *len], false)
                    }
                },
                Layer::Embed(w) => {
                    let Input::Ids(ids, [b, len]) = input else { unreachable!("plano garante tokens") };
                    t.embed(pv[*w], ids, vec![*b, *len])
                }
                Layer::Position(w) => {
                    let (len, d) = (t.shape(ins[0])[1], t.shape(ins[0])[2]);
                    t.add_b(ins[0], pv[*w], len * d)
                }
                Layer::Linear(l) => lin(t, ins[0], *l),
                Layer::Act(op) => act(t, ins[0], *op),
                Layer::Norm(l) => norm(t, ins[0], *l),
                Layer::Dropout(p) => t.dropout(ins[0], *p),
                Layer::Attention(a) => attention(t, ins[0], *ins.get(1).unwrap_or(&ins[0]), *a),
                Layer::Transformer(blocks, drop) => {
                    let mut x = ins[0];
                    for tb in blocks {
                        let n = t.len(x);
                        let h = norm(t, x, tb.ln1);
                        let a = attention(t, h, h, tb.attn);
                        t.free(h);
                        let a = t.dropout(a, *drop);
                        let mid = t.add_b(x, a, n);
                        t.free(a);
                        let h = norm(t, mid, tb.ln2);
                        let down = match tb.gate {
                            Some(gate) => swiglu(t, h, tb.up, gate, tb.down),
                            None => {
                                let up = lin(t, h, tb.up);
                                let a = t.activation(up, 2);
                                t.free(up);
                                let down = lin(t, a, tb.down);
                                t.free(a);
                                down
                            }
                        };
                        t.free(h);
                        let down = t.dropout(down, *drop);
                        x = t.add_b(mid, down, n);
                        t.free(mid);
                        t.free(down);
                    }
                    x
                }
                Layer::Conv(l, k) => {
                    let c = t.im2col(ins[0], *k);
                    lin(t, c, *l)
                }
                Layer::Pool => t.maxpool(ins[0]),
                Layer::Flatten => {
                    let b = t.shape(ins[0])[0];
                    let n = t.len(ins[0]) / b;
                    t.reshape(ins[0], vec![b, n])
                }
                Layer::Add | Layer::Mul | Layer::Concat => {
                    let mut acc = ins[0];
                    for (i, &y) in ins.iter().enumerate().skip(1) {
                        let next = match node.layer {
                            Layer::Add => {
                                let n = t.len(acc);
                                t.add_b(acc, y, n)
                            }
                            Layer::Mul => t.mul_b(acc, y),
                            _ => t.concat(acc, y),
                        };
                        if i > 1 {
                            t.free(acc);
                        }
                        acc = next;
                    }
                    acc
                }
                Layer::Table(w) => pv[*w],
                Layer::Tied(bias) => {
                    let (shape, w) = (t.shape(ins[0]).to_vec(), t.shape(ins[1]).to_vec());
                    let n = t.len(ins[0]);
                    let x = t.reshape(ins[0], vec![1, n / w[1], w[1]]);
                    let table = t.reshape(ins[1], vec![1, w[0], w[1]]);
                    let y = t.bmm(x, table, true);
                    let mut out = shape;
                    *out.last_mut().unwrap() = w[0];
                    let y = t.reshape(y, out);
                    match bias {
                        Some(b) => t.add_b(y, pv[*b], w[0]),
                        None => y,
                    }
                }
                Layer::Last => {
                    let s = t.shape(ins[0]).to_vec();
                    t.slice_cols(ins[0], s[1] * s[2], (s[1] - 1) * s[2], s[2])
                }
                Layer::Cut(off, ds) => {
                    let mut s = t.shape(ins[0]).to_vec();
                    let d = *s.last().unwrap();
                    let y = t.slice_cols(ins[0], d, *off, *ds);
                    *s.last_mut().unwrap() = *ds;
                    t.reshape(y, s)
                }
                Layer::Net { list, op, flat, answer } => {
                    let mut x = ins[0];
                    if *flat {
                        let n = t.shape(x)[0];
                        let len = t.len(x) / n;
                        x = t.reshape(x, vec![n, len]);
                    }
                    for (i, l) in list.iter().enumerate() {
                        let y = lin(t, x, *l);
                        if *answer && i + 1 == list.len() {
                            x = y;
                        } else {
                            x = act(t, y, *op);
                            t.free(y);
                        }
                    }
                    x
                }
                Layer::Mlp(list, op) => {
                    let mut x = ins[0];
                    for l in list {
                        let y = lin(t, x, *l);
                        x = act(t, y, *op);
                        t.free(y);
                    }
                    x
                }
                Layer::SwiGlu(up, gate, down) => swiglu(t, ins[0], *up, *gate, *down),
                Layer::Residual { a, norm: ln, b, k } => {
                    let c = t.im2col(ins[0], *k);
                    let h = lin(t, c, *a);
                    t.free(c);
                    let h = norm(t, h, *ln);
                    let h = t.activation(h, 2);
                    let c = t.im2col(h, *k);
                    let h = lin(t, c, *b);
                    t.free(c);
                    let n = t.len(h);
                    t.add_b(ins[0], h, n)
                }
                Layer::Patches(l) => t.patches(ins[0], *l),
                Layer::Mean => t.mean(ins[0]),
                Layer::Gru(g) => {
                    let (b, len) = (t.shape(ins[0])[0], t.shape(ins[0])[1]);
                    let h = g.hidden;
                    // [B, T, 3H]: atualização | reinício | candidato
                    let xs = lin(t, ins[0], g.x);
                    let zero = Arc::new(t.gpu.zeros(b * h));
                    let mut state = t.leaf(zero, vec![b, h], false);
                    let mut all = Vec::with_capacity(len);
                    for i in 0..len {
                        let xg = t.slice_cols(xs, len * 3 * h, i * 3 * h, 2 * h);
                        let xc = t.slice_cols(xs, len * 3 * h, i * 3 * h + 2 * h, h);
                        let hg = lin(t, state, g.gates);
                        let gates = t.add_b(xg, hg, b * 2 * h);
                        let gates = t.activation(gates, 4);
                        let z = t.slice_cols(gates, 2 * h, 0, h);
                        let r = t.slice_cols(gates, 2 * h, h, h);
                        let rh = t.mul_b(state, r);
                        let hc = lin(t, rh, g.cand);
                        let c = t.add_b(xc, hc, b * h);
                        let c = t.activation(c, 3);
                        // h + z·(c - h)
                        let neg = t.scale(state, -1.0);
                        let diff = t.add_b(c, neg, b * h);
                        let step = t.mul_b(diff, z);
                        state = t.add_b(state, step, b * h);
                        all.push(state);
                    }
                    t.stack(&all)
                }
            };
            vals.push(v);
        }
        (vals[self.plan.output], pv)
    }
}
