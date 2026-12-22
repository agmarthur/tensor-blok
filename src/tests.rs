//! Testes na GPU real: cada operação é conferida contra diferenças finitas.
use crate::autograd::{Tape, Var};
use crate::data::{Rng, Tokenizer};
use crate::gpu::Gpu;
use serde_json::json;
use std::sync::{Arc, Mutex, OnceLock};

fn gpu() -> (Arc<Gpu>, std::sync::MutexGuard<'static, ()>) {
    static G: OnceLock<Arc<Gpu>> = OnceLock::new();
    static L: Mutex<()> = Mutex::new(());
    let lock = L.lock().unwrap_or_else(|e| e.into_inner());
    (G.get_or_init(|| Gpu::new().expect("GPU")).clone(), lock)
}

fn random(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.normal()).collect()
}

/// compara grad·direção com (f(x+h·d) - f(x-h·d)) / 2h
fn check(name: &str, shapes: &[&[usize]], f: impl Fn(&mut Tape, &[Var]) -> Var) {
    let (g, _l) = gpu();
    let mut rng = Rng(0x1234_5678);
    let xs: Vec<Vec<f32>> = shapes.iter().map(|s| random(&mut rng, s.iter().product())).collect();
    let run = |xs: &[Vec<f32>]| {
        let mut t = Tape::new(g.clone(), false, 0);
        let vars: Vec<Var> = xs.iter().zip(shapes).map(|(x, s)| t.leaf(Arc::new(g.upload(x)), s.to_vec(), true)).collect();
        let out = f(&mut t, &vars);
        (t, vars, out)
    };
    let (mut t, vars, out) = run(&xs);
    let weights = random(&mut rng, t.len(out));
    t.backward(out, g.upload(&weights));
    for (i, &v) in vars.iter().enumerate() {
        let n = xs[i].len();
        let grad = g.read(&t.take_grad(v).unwrap_or_else(|| panic!("{name}: sem gradiente {i}")), n);
        let dir = random(&mut rng, n);
        let h = 3e-3;
        let loss = |sign: f32| -> f64 {
            let mut y = xs.clone();
            y[i].iter_mut().zip(&dir).for_each(|(v, d)| *v += sign * h * d);
            let (t, _, out) = run(&y);
            t.read(out).iter().zip(&weights).map(|(a, b)| (*a as f64) * (*b as f64)).sum()
        };
        let numeric = (loss(1.0) - loss(-1.0)) / (2.0 * h as f64);
        let analytic: f64 = grad.iter().zip(&dir).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
        let err = (numeric - analytic).abs() / numeric.abs().max(analytic.abs()).max(0.5);
        assert!(err < 0.03, "{name}, entrada {i}: numérico {numeric:.5} x analítico {analytic:.5}");
    }
    g.check().unwrap();
}

#[test]
fn matmul_igual_cpu() {
    let (g, _l) = gpu();
    let mut rng = Rng(99);
    for (m, k, n) in [(1, 1, 1), (3, 5, 7), (33, 47, 19), (200, 129, 65)] {
        let (a, b) = (random(&mut rng, m * k), random(&mut rng, k * n));
        let mut t = Tape::new(g.clone(), false, 0);
        let x = t.leaf(Arc::new(g.upload(&a)), vec![m, k], false);
        let w = t.leaf(Arc::new(g.upload(&b)), vec![k, n], false);
        let y = t.matmul_w(x, w);
        let y = t.read(y);
        for i in 0..m {
            for j in 0..n {
                let e: f32 = (0..k).map(|q| a[i * k + q] * b[q * n + j]).sum();
                assert!((y[i * n + j] - e).abs() < 1e-2, "{m}x{k}x{n} [{i},{j}] {} != {e}", y[i * n + j]);
            }
        }
    }
    g.check().unwrap();
}

#[test]
fn gradientes_lineares() {
    check("linear", &[&[5, 18], &[18, 7]], |t, v| t.matmul_w(v[0], v[1]));
    check("bmm transposto", &[&[2, 3, 5], &[2, 4, 5]], |t, v| t.bmm(v[0], v[1], true));
    check("bmm", &[&[2, 3, 5], &[2, 5, 4]], |t, v| t.bmm(v[0], v[1], false));
    check("soma broadcast", &[&[6, 4], &[4]], |t, v| t.add_b(v[0], v[1], 4));
    check("soma posição parcial", &[&[2, 3, 4], &[8, 4]], |t, v| t.add_b(v[0], v[1], 12));
    check("produto broadcast", &[&[6, 4], &[4]], |t, v| t.mul_b(v[0], v[1]));
    check("escala", &[&[6, 4]], |t, v| t.scale(v[0], -2.5));
}

#[test]
fn gradientes_nao_lineares() {
    for op in [1, 2, 3, 4, 6, 7] {
        check("ativação", &[&[7, 9]], move |t, v| t.activation(v[0], op));
    }
    check("normalização", &[&[5, 8]], |t, v| t.normalize(v[0], false));
    check("normalização rms", &[&[5, 8]], |t, v| t.normalize(v[0], true));
    check("softmax", &[&[4, 6]], |t, v| t.softmax(v[0], false, 1.0));
    check("softmax causal", &[&[2, 5, 5]], |t, v| t.softmax(v[0], true, 0.4));
}

#[test]
fn gradientes_estrutura() {
    check("embedding repetido", &[&[5, 4]], |t, v| t.embed(v[0], &[1, 3, 1, 0, 1, 4], vec![2, 3]));
    check("cabeças", &[&[2, 3, 8]], |t, v| {
        let h = t.split_heads(v[0], 2);
        t.merge_heads(h, 2)
    });
    check("separa cabeças", &[&[2, 3, 8]], |t, v| t.split_heads(v[0], 4));
    check("concatenar", &[&[4, 3], &[4, 5]], |t, v| t.concat(v[0], v[1]));
    check("convolução", &[&[2, 5, 4, 3], &[27, 6]], |t, v| {
        let c = t.im2col(v[0], 3);
        t.matmul_w(c, v[1])
    });
    check("rope", &[&[2, 5, 6]], |t, v| t.rope(v[0]));
    check("média", &[&[3, 5, 4]], |t, v| t.mean(v[0]));
    check("média 2D", &[&[2, 3, 4, 5]], |t, v| t.mean(v[0]));
    check("recortes", &[&[2, 4, 6, 3]], |t, v| t.patches(v[0], 2));
    check("fatias somadas", &[&[2, 12]], |t, v| {
        let a = t.slice_cols(v[0], 12, 3, 4);
        let b = t.slice_cols(v[0], 12, 5, 4);
        let m = t.mul_b(a, b);
        t.stack(&[m, a, b])
    });
    check("maxpool", &[&[2, 4, 6, 3]], |t, v| t.maxpool(v[0]));
}

#[test]
fn entropia_cruzada() {
    let (g, _l) = gpu();
    let logits = vec![2.0f32, 1.0, 0.0, 0.0, 0.0, 0.0];
    let mut t = Tape::new(g.clone(), false, 0);
    let x = t.leaf(Arc::new(g.upload(&logits)), vec![2, 3], true);
    let (loss, grad) = t.cross_entropy(x, &[0, 2]);
    let p0 = 2f32.exp() / (2f32.exp() + 1f32.exp() + 1.0);
    assert!((loss - (-p0.ln() + 3f32.ln()) / 2.0).abs() < 1e-4);
    let grad = g.read(&grad, 6);
    assert!((grad[0] - (p0 - 1.0) / 2.0).abs() < 1e-4 && (grad[5] + 1.0 / 3.0).abs() < 1e-4);
}

#[test]
fn bpe_vai_e_volta() {
    let text = "ação e reação: a banana da Ana é bacana. ".repeat(20);
    let tok = Tokenizer::train_bpe(&text, 300);
    let ids = tok.encode(&text);
    assert!(ids.len() < text.len() / 2);
    assert_eq!(tok.decode(&ids), text);
}

// ---------- casos-limite e redes inteiras ----------
#[test]
fn grad_estrutura() {
    check("x+x", &[&[3, 5]], |t, v| t.add_b(v[0], v[0], 15));
    check("x*x", &[&[3, 5]], |t, v| t.mul_b(v[0], v[0]));
    check("concat x x", &[&[3, 5]], |t, v| t.concat(v[0], v[0]));
    check("bmm x x^T", &[&[2, 3, 5]], |t, v| t.bmm(v[0], v[0], true));
    check("bmm x x", &[&[2, 4, 4]], |t, v| t.bmm(v[0], v[0], false));
    check("ramos", &[&[4, 6], &[6, 6]], |t, v| {
        let a = t.matmul_w(v[0], v[1]);
        let b = t.activation(a, 3);
        let c = t.normalize(a, false);
        let d = t.add_b(b, c, 24);
        t.free(b);
        t.free(c);
        let e = t.mul_b(d, a);
        let f = t.concat(e, a);
        t.free(a);
        t.free(e);
        t.free(d);
        let r = t.reshape(f, vec![2, 24]);
        t.free(f);
        let q = t.activation(r, 4);
        t.free(r);
        q
    });
    check("reshape free", &[&[4, 6]], |t, v| {
        let a = t.scale(v[0], 2.0);
        let r = t.reshape(a, vec![2, 12]);
        t.free(a);
        let q = t.mul_b(r, r);
        let z = t.reshape(q, vec![24]);
        t.free(q);
        t.free(r);
        z
    });
    for (h, w, c) in [(5, 7, 2), (3, 2, 1), (2, 3, 1), (7, 7, 3), (2, 2, 1)] {
        check("pool ímpar", &[&[3, h, w, c]], |t, v| t.maxpool(v[0]));
    }
    for k in [1, 2, 3, 4, 5, 7] {
        for (h, w) in [(1, 1), (3, 5), (2, 7), (6, 1)] {
            check(&format!("im2col {k} {h}x{w}"), &[&[2, h, w, 3]], |t, v| t.im2col(v[0], k));
        }
    }
}

#[test]
fn grad_tamanhos() {
    for (m, k, n) in [(1, 1, 1), (1, 17, 1), (33, 1, 33), (31, 16, 32), (65, 33, 1), (1, 1, 65), (32, 15, 64), (64, 64, 31)] {
        check(&format!("mm {m} {k} {n}"), &[&[m, k], &[k, n]], |t, v| t.matmul_w(v[0], v[1]));
        check(&format!("bmm {m} {k} {n}"), &[&[3, m, k], &[3, k, n]], |t, v| t.bmm(v[0], v[1], false));
        check(&format!("bmmT {m} {k} {n}"), &[&[3, m, k], &[3, n, k]], |t, v| t.bmm(v[0], v[1], true));
    }
    for (r, d) in [(1, 1), (1, 7), (65, 3), (130, 1), (300, 4), (7, 129)] {
        check(&format!("norm {r} {d}"), &[&[r, d]], |t, v| t.normalize(v[0], false));
        check(&format!("soft {r} {d}"), &[&[r, d]], |t, v| t.softmax(v[0], false, 0.7));
        check(&format!("gelu {r} {d}"), &[&[r, d]], |t, v| t.activation(v[0], 2));
        check(&format!("addb {r} {d}"), &[&[r, d], &[d]], |t, v| t.add_b(v[0], v[1], d));
        check(&format!("mulb {r} {d}"), &[&[r, d], &[d]], |t, v| t.mul_b(v[0], v[1]));
        check(&format!("concat {r} {d}"), &[&[r, d], &[r, 3]], |t, v| t.concat(v[0], v[1]));
    }
    for t0 in [1, 2, 9] {
        check("causal", &[&[3, t0, t0]], |t, v| t.softmax(v[0], true, 0.4));
    }
    check("pos lote1 curto", &[&[1, 3, 4], &[8, 4]], |t, v| t.add_b(v[0], v[1], 12));
    check("heads 3", &[&[3, 5, 9]], |t, v| { let h = t.split_heads(v[0], 3); let h = t.mul_b(h, h); t.merge_heads(h, 3) });
    check("heads 1", &[&[2, 1, 4]], |t, v| t.split_heads(v[0], 1));
}

#[test]
fn dropout() {
    let (g, _l) = gpu();
    let n = 100_000;
    for p in [0.1f32, 0.5, 0.9] {
        let mut t = Tape::new(g.clone(), true, 7);
        let x = t.leaf(Arc::new(g.upload(&vec![1.0; n])), vec![n], true);
        let a = t.dropout(x, p);
        let b = t.dropout(a, p);
        let (va, vb) = (t.read(a), t.read(b));
        let keep = va.iter().filter(|v| **v > 0.0).count() as f32 / n as f32;
        let keep2 = vb.iter().filter(|v| **v > 0.0).count() as f32 / n as f32;
        println!("p={p} mantém {keep} e depois {keep2} (esperado {})", (1.0 - p) * (1.0 - p));
        t.backward(b, g.upload(&vec![1.0; n]));
        let gr = g.read(&t.take_grad(x).unwrap(), n);
        assert!(gr.iter().zip(&vb).all(|(a, b)| (a - b).abs() < 1e-5 * b.abs().max(1.0)));
    }
}

#[test]
fn dispatch_grande() {
    let (g, _l) = gpu();
    println!("limite {}", g.device.limits().max_compute_workgroups_per_dimension);
    println!("binding {} buffer {}", g.device.limits().max_storage_buffer_binding_size, g.device.limits().max_buffer_size);
    let (n, d) = (4097usize, 4096usize);
    let w: Vec<f32> = (0..2 * d).map(|i| i as f32).collect();
    let ids: Vec<u32> = (0..n as u32).map(|i| i % 2).collect();
    let mut t = Tape::new(g.clone(), false, 0);
    let w = t.leaf(Arc::new(g.upload(&w)), vec![2, d], false);
    let e = t.embed(w, &ids, vec![1, n]);
    let y = t.read(e);
    let ok = y.iter().enumerate().all(|(i, v)| *v == ((i / d % 2) * d + i % d) as f32);
    let err = g.check();
    drop(t);
    g.trim();
    println!("erro: {err:?}");
    assert!(ok && err.is_ok());
}

/// Redes que usam as entradas e saídas extras dos blocos.
fn portas(nome: &str) -> serde_json::Value {
    let mut blocks = vec![];
    let mut links = vec![];
    let mut add = |id: &str, kind: &str, p: serde_json::Value, ins: &[(&str, usize)]| {
        blocks.push(json!({"id": id, "type": kind, "params": p}));
        for (i, (from, out)) in ins.iter().enumerate() {
            links.push(json!({"from": from, "to": id, "port": i, "out": out}));
        }
    };
    if nome == "+portas-texto" {
        add("d", "dados_texto", json!({}), &[]);
        add("e", "embedding", json!({"dim": 24}), &[("d", 0)]);
        add("g", "gru", json!({"oculto": 24}), &[("e", 0)]);
        add("a", "atencao", json!({"cabecas": 2, "posicao": "rope"}), &[("e", 0), ("g", 0)]);
        add("s", "somar", json!({}), &[("e", 0), ("g", 0), ("a", 0)]);
        add("p", "dividir", json!({"partes": 3}), &[("s", 0)]);
        add("m", "multiplicar", json!({}), &[("p", 0), ("p", 1), ("p", 2)]);
        add("c", "concatenar", json!({}), &[("p", 2), ("m", 0), ("p", 0)]);
        add("w", "swiglu", json!({}), &[("c", 0)]);
        add("n", "rmsnorm", json!({}), &[("w", 0)]);
        add("l", "linear", json!({}), &[("n", 0), ("e", 1)]);
        add("o", "saida", json!({}), &[("l", 0)]);
    } else {
        add("d", "dados_imagem", json!({}), &[]);
        add("k", "conv2d", json!({"filtros": 4}), &[("d", 0)]);
        add("q", "maxpool", json!({}), &[("k", 0)]);
        add("r", "residual_conv", json!({}), &[("q", 0)]);
        add("v", "patches", json!({"lado": 4}), &[("d", 0)]);
        add("g", "gru", json!({"oculto": 8}), &[("v", 0)]);
        add("m", "media", json!({}), &[("r", 0)]);
        add("m2", "media", json!({}), &[("g", 0)]);
        add("c", "concatenar", json!({}), &[("m", 0), ("g", 1), ("m2", 0)]);
        add("h", "mlp", json!({"camadas": 2, "largura": 16, "funcao": "tanh"}), &[("c", 0)]);
        add("l", "linear", json!({"saida": 0}), &[("h", 0)]);
        add("o", "saida", json!({}), &[("l", 0)]);
    }
    json!({"blocks": blocks, "links": links})
}

fn exemplo(nome: &str, f: impl Fn(&mut serde_json::Value)) -> crate::model::Graph {
    let mut v: serde_json::Value = std::fs::read_to_string(format!("exemplos/{nome}.json")).map_or(json!({}), |t| serde_json::from_str(&t).unwrap());
    f(&mut v);
    serde_json::from_value(v).unwrap()
}

#[test]
fn modelos() {
    use crate::data::{Input, Target};
    let (g, _l) = gpu();
    for (nome, drop) in [("digitos", 0.0), ("espiral", 0.0), ("mini-llm", 0.0), ("mini-llm", 0.2), ("transformer-pecas", 0.0), ("mini-llama", 0.0), ("gru-texto", 0.0), ("vit-digitos", 0.0), ("curva", 0.0), ("+portas-texto", 0.0), ("+portas-imagem", 0.0), ("+rede", 0.0)] {
        let graph = exemplo(nome, |v| {
            if nome == "+rede" {
                *v = json!({"blocks": [{"id": "d", "type": "dados_imagem"}, {"id": "r", "type": "rede", "params": {"camadas": "3", "c1": 5, "c2": 9, "c3": "4", "funcao": "gelu"}},
                    {"id": "t", "type": "treino"}], "links": [{"from": "d", "to": "r"}, {"from": "r", "to": "t"}]});
            } else if v["blocks"].is_null() { *v = portas(nome); }
            for b in v["blocks"].as_array_mut().unwrap() {
                match b["type"].as_str().unwrap() {
                    "dados_texto" => b["params"]["contexto"] = 16.into(),
                    "transformer" => { b["params"]["dropout"] = drop.into(); b["params"]["n"] = 2.into() }
                    _ => {}
                }
            }
        });
        let (data, plan) = crate::train::prepare(&graph).unwrap_or_else(|e| panic!("{e:?}"));
        let mut rng = Rng(77);
        let (input, target): (Input, Target) = data.batch(false, 4, &mut rng);
        let mut model = crate::model::Model::new(&g, plan, 42);
        // pesos maiores, para a curvatura e o sinal ficarem mensuráveis
        let base: Vec<Vec<f32>> = model.plan.specs.iter().map(|s| (0..s.len).map(|_| if s.shape.len() > 1 { rng.normal() / (s.shape[0] as f32).sqrt() } else { 1.0 + 0.1 * rng.normal() }).collect()).collect();
        let set = |m: &mut crate::model::Model, w: &[Vec<f32>]| m.params.iter_mut().zip(w).for_each(|(p, v)| p.value = Arc::new(g.upload(v)));
        let run = |m: &crate::model::Model, back: bool| {
            let mut t = Tape::new(g.clone(), true, 5);
            let (out, pv) = m.forward(&mut t, &input);
            let (loss, grad) = match &target { Target::Ids(y) => t.cross_entropy(out, y), Target::Floats(y) => t.mse(out, y) };
            let y = t.read(out);
            // perda em f64 para a diferença finita não sofrer com o f32
            let precisa: f64 = match &target {
                Target::Ids(ids) => { let d = y.len() / ids.len(); y.chunks(d).zip(ids).map(|(r, &i)| {
                    let mx = r.iter().cloned().fold(f32::MIN, f32::max) as f64;
                    r.iter().map(|v| (*v as f64 - mx).exp()).sum::<f64>().ln() - (r[i as usize] as f64 - mx) }).sum::<f64>() / ids.len() as f64 }
                Target::Floats(q) => y.iter().zip(q).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / q.len() as f64,
            };
            assert!((precisa - loss as f64).abs() < 1e-3 * precisa.max(1.0), "{loss} {precisa}");
            let gr: Vec<Vec<f32>> = if back { t.backward(out, grad); pv.iter().zip(&m.plan.specs).map(|(&v, s)| g.read(&t.take_grad(v).unwrap(), s.len)).collect() } else { vec![] };
            (precisa, gr)
        };
        set(&mut model, &base);
        let (_, grads) = run(&model, true);
        for i in 0..base.len() {
            // direção do próprio gradiente: derivada = |g|
            let norm = grads[i].iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
            if norm < 1e-3 { println!("{nome} {i}: |g|={norm:.2e}"); continue; }
            let h = 4e-3f64;
            let mut l = [0.0; 2];
            for (k, sg) in [1.0, -1.0].iter().enumerate() {
                let mut w = base.clone();
                w[i].iter_mut().zip(&grads[i]).for_each(|(v, d)| *v += (sg * h * *d as f64 / norm) as f32);
                set(&mut model, &w);
                l[k] = run(&model, false).0;
            }
            let num = (l[0] - l[1]) / (2.0 * h);
            assert!((num - norm).abs() / norm < 0.05, "{nome} drop {drop} param {i} {:?}: {num} x {norm}", model.plan.specs[i].shape);
        }
        println!("{nome} drop {drop}: ok, {} parâmetros", base.len());
        g.check().unwrap();
    }
    g.trim();
}

#[test]
fn numeros_por_fio() {
    let graph = |extra: serde_json::Value| -> crate::model::Graph {
        let mut v = json!({"blocks": [
            {"id": "k", "type": "constante", "params": {"valor": "12"}},
            {"id": "x", "type": "conta", "params": {"op": "vezes", "b": 4}},
            {"id": "d", "type": "dados_tabela", "params": {}},
            {"id": "h", "type": "linear", "params": {"saida": 5}},
            {"id": "l", "type": "linear", "params": {"saida": 7}},
            {"id": "o", "type": "saida"},
            {"id": "t", "type": "treino", "params": {"passos": 3, "lote": 10}}],
          "links": [{"from": "k", "to": "x", "param": "a"}, {"from": "x", "to": "h", "param": "saida"},
            {"from": "d", "to": "l", "out": 1, "param": "saida"}, {"from": "k", "to": "t", "param": "passos"},
            {"from": "d", "to": "h"}, {"from": "h", "to": "l"}, {"from": "l", "to": "o"}, {"from": "o", "to": "t"}]});
        v["links"].as_array_mut().unwrap().extend(extra.as_array().unwrap().clone());
        serde_json::from_value(v).unwrap()
    };
    let g = graph(json!([]));
    let (data, plan) = crate::train::prepare(&g).unwrap();
    // 2 entradas -> 12*4 -> 3 classes
    assert_eq!(plan.param_count(), 2 * 48 + 48 + 48 * 3 + 3);
    assert_eq!(crate::train::Config::new(&g, &data.meta, data.samples()).unwrap().steps, 12);
    // ciclo de números, tensor em entrada de número e número em entrada de tensor
    for bad in [json!([{"from": "x", "to": "k", "param": "valor"}]), json!([{"from": "h", "to": "l", "param": "saida"}]), json!([{"from": "k", "to": "l", "port": 1}])] {
        assert!(crate::train::prepare(&graph(bad)).is_err());
    }
}

/// Grafos ao acaso: plan() nunca pode dar panic, e todo plano aceito precisa rodar ida e volta.
#[test]
fn grafos_ao_acaso() {
    let (g, _l) = gpu();
    let kinds = ["embedding", "posicional", "linear", "ativacao", "layernorm", "rmsnorm", "dropout", "atencao", "transformer", "gru", "mlp",
        "swiglu", "conv2d", "residual_conv", "maxpool", "patches", "achatar", "media", "somar", "multiplicar", "concatenar", "dividir", "constante", "conta", "rede"];
    let (seq, img, flat) = ([24, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 18, 19, 20, 21], [24, 2, 3, 6, 10, 12, 12, 13, 14, 14, 15, 15, 17, 17, 16, 18, 21, 9, 8], [24, 24, 2, 2, 3, 4, 6, 10, 11, 18, 19, 20, 21]);
    let mut rng = Rng(2026);
    let mut ran = 0;
    for round in 0..1500 {
        let data = ["dados_texto", "dados_tabela", "dados_imagem"][round % 3];
        let mut blocks = vec![json!({"id": "d", "type": data, "params": {"contexto": 8}})];
        let mut links = vec![];
        let n = 1 + rng.below(6);
        for i in 0..n {
            let kind = if round % 3 == 0 && i == 0 { "embedding" } else { kinds[match round % 3 { 0 => seq[rng.below(seq.len())], 1 => flat[rng.below(flat.len())], _ => img[rng.below(img.len())] }] };
            let mut p = json!({"funcao": (["relu", "softmax", "silu", "leaky"][rng.below(4)]), "estilo": (["gpt", "llama"][rng.below(2)]), "posicao": (["rope", ""][rng.below(2)]), "final": (["sim", "nao"][rng.below(2)])});
            for k in ["dim", "saida", "cabecas", "n", "mlp", "oculto", "camadas", "largura", "filtros", "kernel", "lado", "partes", "p", "c1", "c2", "c3"] {
                let top = if rng.below(6) == 0 { 9 } else { 6 };
                let v = [1.0, 2.0, 2.0, 4.0, 4.0, 8.0, 0.0, -3.0, 0.5][rng.below(top)];
                p[k] = json!(v);
            }
            blocks.push(json!({"id": format!("b{i}"), "type": kind, "params": p}));
            let prev = |rng: &mut Rng| if i == 0 || rng.below(12) == 0 { "d".to_string() } else { format!("b{}", i - 1 - rng.below(i.min(2))) };
            let extra = match kind { "somar" | "multiplicar" | "concatenar" => 1 + rng.below(2), "atencao" | "linear" => usize::from(rng.below(4) == 0), _ => 0 };
            for port in 0..=extra {
                links.push(json!({"from": prev(&mut rng), "to": format!("b{i}"), "port": port, "out": if rng.below(5) == 0 { 1 } else { 0 }}));
            }
            if rng.below(15) == 0 {
                links.push(json!({"from": format!("b{}", rng.below(n)), "to": format!("b{}", rng.below(n)), "port": rng.below(3)}));
            }
        }
        let last = format!("b{}", n - 1);
        blocks.push(json!({"id": "l", "type": "linear", "params": {"saida": 0}}));
        blocks.push(json!({"id": "o", "type": "saida"}));
        if round % 3 == 2 {
            blocks.push(json!({"id": "m", "type": "achatar"}));
            links.push(json!({"from": last, "to": "m"}));
            links.push(json!({"from": "m", "to": "l"}));
        } else {
            links.push(json!({"from": last, "to": "l"}));
        }
        links.push(json!({"from": "l", "to": "o"}));
        let text = json!({"blocks": blocks, "links": links});
        let graph: crate::model::Graph = serde_json::from_value(text.clone()).unwrap();
        static DATA: OnceLock<Vec<crate::data::Dataset>> = OnceLock::new();
        let sets = DATA.get_or_init(|| ["dados_texto", "dados_tabela", "dados_imagem"].iter().map(|k| crate::data::load(k, &json!({"contexto": 8})).unwrap()).collect());
        let set = &sets[round % 3];
        let Ok(plan) = crate::model::plan(&graph, &set.meta) else { continue };
        if plan.memory(3) > 80_000_000 {
            continue;
        }
        ran += 1;
        let model = crate::model::Model::new(&g, plan, round as u64);
        let (input, target) = set.batch(false, 3, &mut rng);
        let mut t = Tape::new(g.clone(), true, 1);
        let (out, vars) = model.forward(&mut t, &input);
        let crate::data::Target::Ids(ids) = target else { unreachable!() };
        assert_eq!(t.len(out), ids.len() * set.meta.outputs(), "{text}");
        let (loss, grad) = t.cross_entropy(out, &ids);
        assert!(loss.is_finite(), "perda {loss}: {text}");
        t.backward(out, grad);
        for (v, s) in vars.iter().zip(&model.plan.specs) {
            if let Some(gr) = t.take_grad(*v) {
                assert!(g.read(&gr, s.len).iter().all(|x| x.is_finite()), "gradiente de {}: {text}", s.name);
            }
        }
        g.check().unwrap_or_else(|e| panic!("{e}: {text}"));
    }
    println!("{ran} redes executadas");
    assert!(ran > 200, "só {ran} grafos válidos");
    g.trim();
}

#[test]
fn regressao_em_escala_real() {
    let path = std::env::temp_dir().join(format!("tensorblok-teste-{}.csv", std::process::id()));
    // formato do Excel em português: BOM, ';' e vírgula decimal
    let rows: String = (0..400).map(|i| { let x = (i as f32 * 0.37) % 10.0; format!("{};{}\n", x.to_string().replace('.', ","), 3000.0 * x + 500_000.0) }).collect();
    std::fs::write(&path, format!("\u{feff}x;preço\n{rows}")).unwrap();
    let graph = serde_json::from_value(json!({"blocks": [
        {"id": "d", "type": "dados_tabela", "params": {"fonte": "csv", "tarefa": "regressao", "arquivo": path}},
        {"id": "l", "type": "linear", "params": {"saida": 0}}, {"id": "o", "type": "saida"},
        {"id": "t", "type": "treino", "params": {"passos": 300, "lr": 0.05}}],
        "links": [{"from": "d", "to": "l"}, {"from": "l", "to": "o"}]})).unwrap();
    let (g, _l) = gpu();
    let mut s = crate::train::Session::new(&g, graph).unwrap();
    let _ = std::fs::remove_file(&path);
    let cfg = s.config().unwrap();
    for _ in 0..cfg.steps {
        s.train_step(&g, &cfg).unwrap();
    }
    let y = s.predict(&g, &[2.0], None).unwrap()["valor"].as_f64().unwrap();
    assert!((y - 506_000.0).abs() < 500.0, "previu {y}");
}

#[test]
fn inteiros_ida_e_volta() {
    use crate::pipeline::{quantize, QTensor};
    let mut rng = crate::data::Rng(77);
    for (rows, cols) in [(1, 1), (3, 5), (7, 9), (16, 33)] {
        let mut v: Vec<f32> = (0..rows * cols).map(|_| rng.normal()).collect();
        v[0] = 0.0;
        for (bits, limit) in [(16, 1e-4), (8, 0.01), (4, 0.2)] {
            let q = quantize(&v, rows, cols, bits);
            let mut raw = vec![];
            q.encode(&mut raw);
            raw.extend([1, 2, 3]); // o próximo tensor do arquivo
            let (back, used) = QTensor::decode(q.info, rows, cols, &raw).unwrap();
            assert_eq!(used, raw.len() - 3);
            assert_eq!((&back.q, &back.scales), (&q.q, &q.scales), "{bits} bits {rows}x{cols}");
            let err: f32 = back.floats(cols).iter().zip(&v).map(|(a, b)| (a - b).powi(2)).sum();
            let all: f32 = v.iter().map(|x| x * x).sum();
            assert!((err / all.max(1e-9)).sqrt() < limit, "{bits} bits {rows}x{cols}: erro {}", (err / all).sqrt());
            assert!(QTensor::decode(q.info, rows, cols, &raw[..used - 1]).is_none());
        }
    }
    // linha toda em zero não divide por zero
    assert!(quantize(&[0.0; 6], 2, 3, 8).floats(3).iter().all(|&x| x == 0.0));
}

#[test]
fn depois_do_treino() {
    let dir = std::env::temp_dir().join(format!("tensorblok-saida-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let at = |n: &str| dir.join(n).to_str().unwrap().to_string();
    let graph: crate::model::Graph = serde_json::from_value(json!({"blocks": [
        {"id": "d", "type": "dados_tabela", "params": {"fonte": "luas"}},
        {"id": "h", "type": "mlp", "params": {"camadas": 1, "largura": 32}}, {"id": "l", "type": "linear", "params": {"saida": 0}},
        {"id": "t", "type": "treino", "params": {"passos": 120, "lote": 64, "lr": 0.02}},
        {"id": "q8", "type": "quantizar", "params": {"bits": "8"}}, {"id": "q4", "type": "quantizar", "params": {"bits": "4"}},
        {"id": "p", "type": "podar", "params": {"porcento": 50}}, {"id": "a", "type": "avaliar", "params": {"lotes": 4}},
        {"id": "x", "type": "testar", "params": {"entrada": "0.5, -0.2"}},
        {"id": "s8", "type": "salvar_modelo", "params": {"arquivo": at("m8")}}, {"id": "s4", "type": "salvar_modelo", "params": {"arquivo": at("m4.tblk")}},
        {"id": "sm", "type": "salvar_modelo", "params": {"arquivo": at("melhor.tblk")}},
        {"id": "e", "type": "exportar", "params": {"arquivo": at("m8"), "formato": "safetensors"}},
        {"id": "c", "type": "exportar", "params": {"arquivo": at("m4.safetensors"), "formato": "c"}},
        {"id": "r", "type": "salvar_relatorio", "params": {"arquivo": at("r.csv")}},
        {"id": "solto", "type": "quantizar"}],
        "links": [{"from": "d", "to": "h"}, {"from": "h", "to": "l"}, {"from": "l", "to": "t"}, {"from": "t", "to": "q8"}, {"from": "t", "to": "q4"},
            {"from": "t", "to": "p"}, {"from": "t", "to": "a"}, {"from": "q8", "to": "a", "port": 1}, {"from": "q4", "to": "a", "port": 2},
            {"from": "p", "to": "a", "port": 3}, {"from": "t", "out": 1, "to": "a", "port": 4}, {"from": "q8", "to": "x"}, {"from": "q8", "to": "s8"},
            {"from": "q4", "to": "s4"}, {"from": "t", "out": 1, "to": "sm"}, {"from": "q8", "to": "e"}, {"from": "q4", "to": "c"}, {"from": "t", "out": 2, "to": "r"}]})).unwrap();
    crate::pipeline::check(&graph).map_err(|e| e.1).unwrap();
    let (g, _l) = gpu();
    let mut s = crate::train::Session::new(&g, graph.clone()).unwrap();
    let cfg = s.config().unwrap();
    for i in 0..cfg.steps {
        let (loss, ..) = s.train_step(&g, &cfg).unwrap();
        let val = if (i + 1) % 20 == 0 { Some(s.validate(&g, 64).unwrap()) } else { None };
        s.record(&g, loss, val).unwrap();
    }
    let least = s.curve.iter().filter_map(|c| c.2).fold(f32::MAX, f32::min);
    assert_eq!(s.best.as_ref().unwrap().1, least);
    let run = |s: &mut crate::train::Session, only: Option<&str>| {
        let mut out = std::collections::HashMap::new();
        crate::pipeline::run(&g, s, &graph, only, &Default::default(), &mut |id, v| { out.insert(id.to_string(), v); });
        out
    };
    let out = run(&mut s, None);
    for (id, v) in &out {
        println!("{id}: {v}");
        assert!(v["error"].is_null(), "{id}: {v}");
    }
    assert_eq!(out.len(), 11, "o bloco solto não roda");
    assert_eq!(out["a"]["text"].as_str().unwrap().lines().count(), 5);

    // o arquivo quantizado abre, responde igual ao quantizado na memória e é regravado igual
    let mut back = crate::train::Session::load(&g, &at("m8.tblk")).unwrap();
    let first = back.predict_text(&g, "0.5, -0.2").unwrap()["probs"][0]["p"].as_f64().unwrap();
    back.save(&g, &at("m8b.tblk")).unwrap();
    assert_eq!(std::fs::read(at("m8.tblk")).unwrap(), std::fs::read(at("m8b.tblk")).unwrap());
    let shown = out["x"]["text"].as_str().unwrap().to_string();
    assert!(shown.contains(&format!("{:.1}%", first * 100.0).replace('.', ",")), "{shown} x {first}");
    back.need_data().unwrap();
    assert!(back.validate(&g, 256).unwrap().1.unwrap() > 0.9);
    assert!(run(&mut back, Some("sm"))["sm"]["error"].is_string(), "modelo carregado não tem 'melhor'");
    // não sobrescreve
    assert!(run(&mut s, Some("s4"))["s4"]["text"].as_str().unwrap().contains("m4-2.tblk"));
    // relatório e safetensors
    assert_eq!(std::fs::read_to_string(at("r.csv")).unwrap().lines().count(), 121);
    let raw = std::fs::read(at("m8.safetensors")).unwrap();
    let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let head: serde_json::Value = serde_json::from_slice(&raw[8..8 + n]).unwrap();
    assert_eq!(head["l.linear.weight"]["dtype"].as_str().or(head["l.weight"]["dtype"].as_str()), Some("I8"), "{head}");
    // cabeçalho C: compila e o tamanho confere
    std::fs::write(at("t.c"), "#include \"m4.h\"\nint main(void){return 0;}\n").unwrap();
    let gcc = std::process::Command::new("gcc").args(["-Wall", "-Werror", "-Wno-unused-const-variable", "-Wno-unused-variable", "-o", &at("t"), &at("t.c")]).output().unwrap();
    assert!(gcc.status.success(), "{}", String::from_utf8_lossy(&gcc.stderr));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn ligacoes_do_treinamento() {
    let base = |extra: serde_json::Value, links: serde_json::Value| {
        let mut b = vec![json!({"id": "d", "type": "dados_tabela"}), json!({"id": "l", "type": "linear", "params": {"saida": 0}}), json!({"id": "t", "type": "treino"})];
        b.extend(extra.as_array().unwrap().clone());
        let mut k = vec![json!({"from": "d", "to": "l"}), json!({"from": "l", "to": "t"})];
        k.extend(links.as_array().unwrap().clone());
        let g: crate::model::Graph = serde_json::from_value(json!({"blocks": b, "links": k})).unwrap();
        crate::train::prepare(&g).map(|_| ()).and_then(|_| crate::pipeline::check(&g))
    };
    assert!(base(json!([]), json!([])).is_ok());
    let q = json!([{"id": "q", "type": "quantizar"}, {"id": "p", "type": "podar"}, {"id": "r", "type": "salvar_relatorio", "params": {"arquivo": "~/x"}}, {"id": "k", "type": "linear"}]);
    for (ok, links) in [
        (true, json!([{"from": "t", "to": "p"}, {"from": "p", "to": "q"}, {"from": "t", "out": 2, "to": "r"}])),
        (false, json!([{"from": "l", "to": "q"}])),
        (false, json!([{"from": "t", "out": 2, "to": "q"}])),
        (false, json!([{"from": "t", "to": "r"}])),
        (false, json!([{"from": "t", "to": "k"}])),
        (false, json!([{"from": "t", "to": "q"}, {"from": "q", "to": "p"}])),
        (false, json!([{"from": "p", "to": "q"}, {"from": "q", "to": "p"}])),
        (false, json!([{"from": "t", "to": "l", "port": 1}])),
    ] {
        let r = base(q.clone(), links.clone());
        assert_eq!(r.is_ok(), ok, "{links}: {r:?}");
    }
}

#[test]
fn bloco_rede() {
    let make = |camadas: &str, c1: serde_json::Value, fim: &str| {
        let g: crate::model::Graph = serde_json::from_value(json!({"blocks": [{"id": "d", "type": "dados_tabela"},
            {"id": "k", "type": "constante", "params": {"valor": 7}},
            {"id": "r", "type": "rede", "params": {"camadas": camadas, "c1": c1, "c2": 5, "final": fim}}, {"id": "t", "type": "treino"}],
            "links": [{"from": "d", "to": "r"}, {"from": "r", "to": "t"}, {"from": "k", "to": "r", "param": "c3"}]})).unwrap();
        crate::train::prepare(&g).map(|x| x.1.specs.iter().filter(|s| s.shape.len() == 2).map(|s| s.shape.clone()).collect::<Vec<_>>()).map_err(|e| e.1)
    };
    // espiral: 2 colunas, 3 classes; a camada 3 vem por fio
    assert_eq!(make("4", json!(2), "sim").unwrap(), [[2, 2], [2, 5], [5, 7], [7, 64], [64, 3]]);
    assert_eq!(make("1", json!("3"), "nao").unwrap(), [[2, 3]]);
    assert!(make("1", json!(2), "nao").is_err(), "sem a camada de resposta o tamanho não bate");
    assert!(make("2", json!(0), "sim").unwrap_err().contains("camada 1"));
}
