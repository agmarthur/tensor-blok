//! O que acontece depois do treino: quantizar, podar, avaliar, testar, salvar e exportar.
use crate::data::{num, s};
use crate::gpu::Gpu;
use crate::model::{Block, Graph, Spec};
use crate::train::{write_file, Sampling, Session};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const KINDS: [&str; 7] = ["quantizar", "podar", "avaliar", "testar", "salvar_modelo", "exportar", "salvar_relatorio"];

#[derive(Serialize, Deserialize, Clone, Copy)]
pub struct QInfo {
    pub bits: u32,
    /// 0 = uma escala por linha, 1 = uma por coluna
    pub axis: usize,
}

/// Matriz inteira simétrica: peso = q · escala[linha ou coluna]
#[derive(Clone)]
pub struct QTensor {
    pub info: QInfo,
    pub scales: Vec<f32>,
    pub q: Vec<i16>,
}

impl QTensor {
    fn bytes(&self) -> usize {
        (self.q.len() * self.info.bits as usize).div_ceil(8) + self.scales.len() * 4
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        out.extend(self.scales.iter().flat_map(|v| v.to_le_bytes()));
        match self.info.bits {
            16 => out.extend(self.q.iter().flat_map(|v| v.to_le_bytes())),
            8 => out.extend(self.q.iter().map(|&v| v as i8 as u8)),
            // dois pesos por byte, o primeiro nos 4 bits baixos
            _ => out.extend(self.q.chunks(2).map(|c| (c[0] as u8 & 15) | (c.get(1).copied().unwrap_or(0) as u8 & 15) << 4)),
        }
    }

    /// Lê um tensor gravado por `encode`; devolve também quantos bytes usou.
    pub fn decode(info: QInfo, rows: usize, cols: usize, raw: &[u8]) -> Option<(QTensor, usize)> {
        if ![4, 8, 16].contains(&info.bits) || info.axis > 1 {
            return None;
        }
        let (n, ns) = (rows * cols, if info.axis == 0 { rows } else { cols });
        let size = ns * 4 + (n * info.bits as usize).div_ceil(8);
        let raw = raw.get(..size)?;
        let scales = raw[..ns * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let body = &raw[ns * 4..];
        let q = match info.bits {
            16 => body.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect(),
            8 => body.iter().map(|&b| b as i8 as i16).collect(),
            _ => (0..n).map(|i| (((body[i / 2] >> (i % 2 * 4)) << 4) as i8 >> 4) as i16).collect(),
        };
        Some((QTensor { info, scales, q }, size))
    }

    pub fn floats(&self, cols: usize) -> Vec<f32> {
        self.q.iter().enumerate().map(|(i, &q)| q as f32 * self.scales[if self.info.axis == 0 { i / cols } else { i % cols }]).collect()
    }
}

pub fn quantize(v: &[f32], rows: usize, cols: usize, bits: u32) -> QTensor {
    let top = ((1i32 << (bits - 1)) - 1) as f32;
    let mut best: Option<(f64, QTensor)> = None;
    for axis in 0..2 {
        let (n, len) = if axis == 0 { (rows, cols) } else { (cols, rows) };
        let at = |c: usize, i: usize| if axis == 0 { c * cols + i } else { i * cols + c };
        let mut scales = Vec::with_capacity(n);
        let mut q = vec![0i16; v.len()];
        let mut total = 0.0f64;
        for c in 0..n {
            let max = (0..len).fold(0.0f32, |m, i| m.max(v[at(c, i)].abs()));
            if max == 0.0 {
                scales.push(1.0);
                continue;
            }
            // com poucos bits vale cortar os extremos para ganhar resolução no resto
            let tries: &[f32] = if bits <= 4 { &[1.0, 0.92, 0.84, 0.76, 0.68, 0.6, 0.52] } else { &[1.0] };
            let (mut err, mut scale) = (f64::MAX, max / top);
            for t in tries {
                let sc = max * t / top;
                let e: f64 = (0..len).map(|i| { let x = v[at(c, i)]; ((x - (x / sc).round().clamp(-top, top) * sc) as f64).powi(2) }).sum();
                if e < err {
                    (err, scale) = (e, sc);
                }
            }
            total += err;
            scales.push(scale);
            for i in 0..len {
                q[at(c, i)] = (v[at(c, i)] / scale).round().clamp(-top, top) as i16;
            }
        }
        if best.as_ref().is_none_or(|b| total < b.0) {
            best = Some((total, QTensor { info: QInfo { bits, axis }, scales, q }));
        }
    }
    best.unwrap().1
}

/// Pesos de um modelo na memória do PC, com a versão inteira quando quantizado.
#[derive(Clone)]
pub struct Weights {
    pub data: Vec<Vec<f32>>,
    pub quant: Vec<Option<QTensor>>,
}

impl Weights {
    pub fn plain(data: Vec<Vec<f32>>) -> Weights {
        Weights { quant: data.iter().map(|_| None).collect(), data }
    }
    pub fn is_quantized(&self) -> bool {
        self.quant.iter().any(Option::is_some)
    }
    pub fn bytes(&self) -> usize {
        self.data.iter().zip(&self.quant).map(|(d, q)| q.as_ref().map_or(d.len() * 4, QTensor::bytes)).sum()
    }
    fn quantized(&self, specs: &[Spec], bits: u32) -> Weights {
        let mut out = Weights::plain(self.data.clone());
        for (i, spec) in specs.iter().enumerate() {
            // viés e normalização são poucos e sensíveis: ficam em f32
            if let [rows, cols] = spec.shape[..] {
                let q = quantize(&self.data[i], rows, cols, bits);
                out.data[i] = q.floats(cols);
                out.quant[i] = Some(q);
            }
        }
        out
    }
    fn pruned(&self, specs: &[Spec], part: f64) -> Weights {
        let mut out = self.clone();
        for (d, _) in out.data.iter_mut().zip(specs).filter(|(_, s)| s.shape.len() == 2) {
            let mut mag: Vec<f32> = d.iter().map(|v| v.abs()).collect();
            let k = ((d.len() as f64 * part) as usize).min(d.len());
            if k == 0 {
                continue;
            }
            let cut = *mag.select_nth_unstable_by(k - 1, f32::total_cmp).1;
            d.iter_mut().filter(|v| v.abs() <= cut).for_each(|v| *v = 0.0);
        }
        out
    }
}

/// Expande `~/`, põe a extensão certa e confere a pasta.
fn file_path(p: &str, ext: &str) -> Result<String, String> {
    let p = p.trim();
    if p.is_empty() || p.ends_with('/') {
        return Err("escreva o nome do arquivo".into());
    }
    let base = [".tblk", ".safetensors", ".h", ".csv"].iter().find_map(|e| p.strip_suffix(e)).unwrap_or(p);
    let full = match base.strip_prefix("~/") {
        Some(rest) => format!("{}/{rest}{ext}", std::env::var("HOME").unwrap_or_default()),
        None => format!("{base}{ext}"),
    };
    match std::path::Path::new(&full).parent() {
        Some(d) if !d.as_os_str().is_empty() && !d.is_dir() => Err(format!("a pasta {} não existe", d.display())),
        _ => Ok(full),
    }
}

/// modelo.tblk -> modelo-2.tblk, modelo-3.tblk… até achar um nome livre
fn free_name(path: String, ext: &str) -> String {
    if !std::path::Path::new(&path).exists() {
        return path;
    }
    let base = path[..path.len() - ext.len()].to_string();
    (2..).map(|i| format!("{base}-{i}{ext}")).find(|p| !std::path::Path::new(p).exists()).unwrap()
}

fn extension(b: &Block, p: &Value) -> &'static str {
    match (b.kind.as_str(), s(p, "formato")) {
        ("salvar_modelo", _) => ".tblk",
        ("salvar_relatorio", _) => ".csv",
        (_, "c") => ".h",
        _ => ".safetensors",
    }
}

type Fail = (String, String);

/// Confere os blocos ligados depois do treino, para o erro não aparecer só no fim.
pub fn check(graph: &Graph) -> Result<(), Fail> {
    for b in graph.blocks.iter().filter(|b| KINDS.contains(&b.kind.as_str())) {
        let ins: Vec<_> = graph.links.iter().filter(|l| l.to == b.id && l.param.is_none()).collect();
        if ins.is_empty() {
            continue; // solto: é ignorado
        }
        for l in ins {
            source(graph, b, &l.from, l.out, 0)?;
        }
        if ["salvar_modelo", "exportar", "salvar_relatorio"].contains(&b.kind.as_str()) {
            file_path(s(&b.params, "arquivo"), extension(b, &b.params)).map_err(|m| (b.id.clone(), m))?;
        }
    }
    Ok(())
}

fn source(graph: &Graph, to: &Block, from: &str, out: usize, depth: usize) -> Result<(), Fail> {
    let fail = |m: &str| Err((to.id.clone(), m.to_string()));
    if depth > 32 {
        return fail("as ligações formam um ciclo");
    }
    let Some(b) = graph.blocks.iter().find(|b| b.id == from) else { return fail("a entrada não está ligada") };
    let report = to.kind == "salvar_relatorio";
    match b.kind.as_str() {
        "treino" if report == (out == 2) => Ok(()),
        "quantizar" | "podar" if !report => {
            if to.kind == "podar" && b.kind == "quantizar" {
                return fail("pode antes de quantizar: ligue Podar → Quantizar");
            }
            match graph.links.iter().find(|l| l.to == b.id && l.param.is_none()) {
                Some(l) => source(graph, b, &l.from, l.out, depth + 1),
                None => Err((b.id.clone(), "falta ligar um modelo na entrada".into())),
            }
        }
        _ if report => fail("ligue a saída 'relatório' do Treinamento"),
        _ => fail("esta entrada recebe um modelo: ligue a saída 'modelo' do Treinamento"),
    }
}

fn mb(bytes: usize) -> String {
    let v = bytes as f64;
    if v < 1e6 { format!("{:.1} KB", v / 1e3) } else { format!("{:.2} MB", v / 1e6) }.replace('.', ",")
}
fn dec(v: f64, places: usize) -> String {
    format!("{v:.places$}").replace('.', ",")
}

struct Run<'a> {
    gpu: &'a Arc<Gpu>,
    session: &'a mut Session,
    graph: &'a Graph,
    models: HashMap<(String, usize), Rc<Weights>>,
    report: &'a mut dyn FnMut(&str, Value),
}

/// Executa os blocos ligados à saída do Treinamento. `only` limita a um bloco (e ao que ele precisa).
pub fn run(gpu: &Arc<Gpu>, session: &mut Session, graph: &Graph, only: Option<&str>, stop: &AtomicBool, report: &mut dyn FnMut(&str, Value)) {
    let mut r = Run { gpu, session, graph, models: HashMap::new(), report };
    for b in &graph.blocks {
        let linked = graph.links.iter().any(|l| l.to == b.id && l.param.is_none());
        if !KINDS.contains(&b.kind.as_str()) || only.is_some_and(|id| id != b.id) || (!linked && only.is_none()) {
            continue;
        }
        if stop.load(Ordering::SeqCst) {
            break;
        }
        (r.report)(&b.id, json!({"text": "executando…"}));
        let out = match b.kind.as_str() {
            // estes informam o próprio resultado ao serem calculados
            "quantizar" | "podar" => r.model(&b.id, 0).map(|_| None),
            _ => r.finish(b, stop).map(Some),
        };
        match out {
            Ok(Some(v)) => (r.report)(&b.id, v),
            Ok(None) => {}
            Err(e) => (r.report)(&b.id, json!({"error": e})),
        }
    }
    gpu.trim();
}

impl Run<'_> {
    fn inputs(&self, id: &str) -> Vec<(String, usize)> {
        let mut v: Vec<_> = self.graph.links.iter().filter(|l| l.to == id && l.param.is_none()).collect();
        v.sort_by_key(|l| l.port);
        v.iter().map(|l| (l.from.clone(), l.out)).collect()
    }

    fn params(&self, b: &Block) -> Result<Value, String> {
        self.graph.params_of(b, Some(&self.session.meta), 0).map_err(|e| e.1)
    }

    fn model(&mut self, id: &str, out: usize) -> Result<Rc<Weights>, String> {
        let key = (id.to_string(), out);
        if let Some(m) = self.models.get(&key) {
            return Ok(m.clone());
        }
        let graph = self.graph;
        let b = graph.blocks.iter().find(|b| b.id == id).ok_or("bloco de origem não existe")?;
        let made = match (b.kind.as_str(), out) {
            ("treino", 0) => self.session.weights(self.gpu)?,
            ("treino", 1) => self.session.best().ok_or("ainda não há 'melhor modelo': ele aparece depois de um treino com validação")?,
            ("quantizar" | "podar", _) => {
                source(graph, b, &self.first(id)?.0, self.first(id)?.1, 0).map_err(|e| e.1)?;
                let (from, o) = self.first(id)?;
                let base = self.model(&from, o)?;
                let p = self.params(b)?;
                let specs = &self.session.model.plan.specs;
                if b.kind == "podar" {
                    let part = num(&p, "porcento", 30.0).clamp(0.0, 100.0) / 100.0;
                    let m = base.pruned(specs, part);
                    let (zeros, all) = m.data.iter().flatten().fold((0usize, 0usize), |a, v| (a.0 + (*v == 0.0) as usize, a.1 + 1));
                    (self.report)(id, json!({"text": format!("{}% dos pesos em zero", dec(zeros as f64 * 100.0 / all.max(1) as f64, 1))}));
                    m
                } else {
                    let bits = match s(&p, "bits") { "16" => 16, "4" => 4, _ => 8 };
                    let m = base.quantized(specs, bits);
                    let (mut e, mut t) = (0.0f64, 0.0f64);
                    for (a, b) in base.data.iter().flatten().zip(m.data.iter().flatten()) {
                        e += ((a - b) as f64).powi(2);
                        t += (*a as f64).powi(2);
                    }
                    (self.report)(id, json!({"text": format!("{} → {} ({}×)\nerro nos pesos: {}%", mb(base.bytes()), mb(m.bytes()),
                        dec(base.bytes() as f64 / m.bytes().max(1) as f64, 1), dec((e / t.max(1e-30)).sqrt() * 100.0, 2))}));
                    m
                }
            }
            _ => return Err("esta entrada recebe um modelo: ligue a saída 'modelo' do Treinamento".into()),
        };
        let made = Rc::new(made);
        self.models.insert(key, made.clone());
        Ok(made)
    }

    fn first(&self, id: &str) -> Result<(String, usize), String> {
        self.inputs(id).into_iter().next().ok_or("falta ligar a entrada".into())
    }

    fn finish(&mut self, b: &Block, stop: &AtomicBool) -> Result<Value, String> {
        let p = self.params(b)?;
        let (from, out) = self.first(&b.id)?;
        let place = |ext: &str| -> Result<String, String> {
            let path = file_path(s(&p, "arquivo"), ext)?;
            Ok(if s(&p, "existir") == "substituir" { path } else { free_name(path, ext) })
        };
        let gpu = self.gpu;
        match b.kind.as_str() {
            "avaliar" => {
                let batches = (num(&p, "lotes", 8.0) as usize).clamp(1, 200);
                self.session.need_data()?;
                let mut text = vec![];
                for (i, (from, out)) in self.inputs(&b.id).into_iter().enumerate() {
                    if stop.load(Ordering::SeqCst) {
                        break;
                    }
                    let w = self.model(&from, out)?;
                    // `validate` usa sempre as mesmas amostras: a comparação é justa
                    let mut copy = self.session.fork(gpu, &w)?;
                    let size = copy.config()?.batch * batches;
                    let (loss, acc) = copy.validate(gpu, size)?;
                    let acc = acc.map(|a| format!(" · acerto {}%", dec(a as f64 * 100.0, 1))).unwrap_or_default();
                    text.push(format!("{}: perda {}{acc}", i + 1, dec(loss as f64, 4)));
                }
                Ok(json!({"text": text.join("\n")}))
            }
            "testar" => {
                let w = self.model(&from, out)?;
                let mut copy = self.session.fork(gpu, &w)?;
                let input = s(&p, "entrada");
                if copy.meta.kind == "texto" {
                    let how = Sampling { temp: num(&p, "temp", 0.7) as f32, topk: num(&p, "topk", 20.0) as usize, ..Default::default() };
                    let (tok, mut ids) = copy.start(input)?;
                    let start = ids.len();
                    for _ in 0..(num(&p, "tokens", 100.0) as usize).min(2000) {
                        if stop.load(Ordering::SeqCst) {
                            break;
                        }
                        let next = copy.next_token(gpu, &ids, how)?;
                        ids.push(next);
                    }
                    return Ok(json!({"text": format!("{input}{}", tok.decode(&ids[start..]))}));
                }
                if copy.meta.kind == "imagem" {
                    copy.need_data()?;
                }
                let r = copy.predict_text(gpu, input)?;
                if let Some(v) = r["valor"].as_f64() {
                    return Ok(json!({"text": format!("previsão: {}", dec(v, 4))}));
                }
                let mut probs: Vec<(f64, &str)> = r["probs"].as_array().into_iter().flatten().map(|x| (x["p"].as_f64().unwrap_or(0.0), x["classe"].as_str().unwrap_or(""))).collect();
                probs.sort_by(|a, b| b.0.total_cmp(&a.0));
                let text: Vec<String> = probs.iter().take(3).map(|(v, c)| format!("{c}: {}%", dec(v * 100.0, 1))).collect();
                Ok(json!({"text": text.join("\n"), "image": r["imagem"]}))
            }
            "salvar_modelo" => {
                let path = place(".tblk")?;
                let w = self.model(&from, out)?;
                self.session.save_weights(&w, &path)?;
                Ok(json!({"text": format!("salvo ({})\n{path}", mb(w.bytes()))}))
            }
            "exportar" => {
                let ext = extension(b, &p);
                let path = place(ext)?;
                let w = self.model(&from, out)?;
                let specs = &self.session.model.plan.specs;
                let bytes = if ext == ".h" { c_header(specs, &w)? } else { safetensors(specs, &w)? };
                write_file(&path, &bytes)?;
                Ok(json!({"text": format!("exportado ({})\n{path}", mb(bytes.len()))}))
            }
            _ => {
                if out != 2 {
                    return Err("ligue a saída 'relatório' do Treinamento".into());
                }
                if self.session.curve.is_empty() {
                    return Err("ainda não houve treino".into());
                }
                let mut csv = String::from("passo,perda_treino,perda_validacao,acerto\n");
                let opt = |v: Option<f32>| v.map(|v| v.to_string()).unwrap_or_default();
                for (step, loss, val, acc) in &self.session.curve {
                    csv += &format!("{step},{loss},{},{}\n", opt(*val), opt(*acc));
                }
                let path = place(".csv")?;
                write_file(&path, csv.as_bytes())?;
                Ok(json!({"text": format!("salvo, {} linhas\n{path}", self.session.curve.len())}))
            }
        }
    }
}

/// Formato safetensors. Tensores quantizados saem como inteiros (4 bits também em I8) + `<nome>.scale`.
pub fn safetensors(specs: &[Spec], w: &Weights) -> Result<Vec<u8>, String> {
    let mut head = serde_json::Map::new();
    let mut info = serde_json::Map::new();
    let mut body: Vec<u8> = Vec::new();
    // primeiro tudo de 4 bytes, depois os inteiros, para manter o alinhamento
    let mut put = |name: String, kind: &str, shape: Vec<usize>, bytes: Vec<u8>| {
        let start = body.len();
        body.extend(bytes);
        head.insert(name, json!({"dtype": kind, "shape": shape, "data_offsets": [start, body.len()]}));
    };
    let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    for (i, spec) in specs.iter().enumerate() {
        match &w.quant[i] {
            None => put(spec.name.clone(), "F32", spec.shape.clone(), raw(&w.data[i])),
            Some(q) => put(format!("{}.scale", spec.name), "F32", vec![q.scales.len()], raw(&q.scales)),
        }
    }
    for (spec, q) in specs.iter().zip(&w.quant).filter_map(|(s, q)| q.as_ref().map(|q| (s, q))) {
        info.insert(spec.name.clone(), json!(format!("bits={} eixo_da_escala={}", q.info.bits, q.info.axis)));
        if q.info.bits == 16 {
            put(spec.name.clone(), "I16", spec.shape.clone(), q.q.iter().flat_map(|v| v.to_le_bytes()).collect());
        } else {
            put(spec.name.clone(), "I8", spec.shape.clone(), q.q.iter().map(|&v| v as i8 as u8).collect());
        }
    }
    if !info.is_empty() {
        head.insert("__metadata__".into(), Value::Object(info));
    }
    let mut text = serde_json::to_vec(&head).map_err(|e| e.to_string())?;
    text.resize(text.len().next_multiple_of(8), b' ');
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend(text);
    out.extend(body);
    Ok(out)
}

/// Vetores em C, para microcontrolador ou para gerar memórias de FPGA.
fn c_header(specs: &[Spec], w: &Weights) -> Result<Vec<u8>, String> {
    use std::fmt::Write;
    let total: usize = specs.iter().map(|s| s.len).sum();
    if total > 5_000_000 {
        return Err("modelo grande demais para um arquivo .h (máximo 5 milhões de pesos); use safetensors".into());
    }
    let mut o = String::from("// Gerado pelo Tensor Blok. Matrizes por linhas: peso[i][j] = v[i*colunas + j]\n// Quantizado: peso = v * escala[linha] (eixo 0) ou escala[coluna] (eixo 1)\n#pragma once\n#include <stdint.h>\n");
    fn list<T: std::fmt::Display>(o: &mut String, head: String, v: impl Iterator<Item = T>) {
        let _ = write!(o, "{head} = {{");
        for (i, x) in v.enumerate() {
            let _ = write!(o, "{}{x}", if i == 0 { "" } else if i % 32 == 0 { ",\n" } else { "," });
        }
        o.push_str("};\n");
    }
    // {:e} sempre tem expoente, então é um literal float válido em C
    let float = |v: &f32| format!("{v:e}f");
    for (i, spec) in specs.iter().enumerate() {
        let name: String = format!("tb_{}", spec.name).chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        let _ = writeln!(o, "\n// {} {:?}", spec.name, spec.shape);
        match &w.quant[i] {
            None => list(&mut o, format!("static const float {name}[{}]", spec.len), w.data[i].iter().map(float)),
            Some(q) => {
                let _ = writeln!(o, "// {} bits, eixo da escala: {}", q.info.bits, q.info.axis);
                list(&mut o, format!("static const float {name}_escala[{}]", q.scales.len()), q.scales.iter().map(float));
                let kind = if q.info.bits == 16 { "int16_t" } else { "int8_t" };
                list(&mut o, format!("static const {kind} {name}[{}]", spec.len), q.q.iter());
            }
        }
    }
    Ok(o.into_bytes())
}
