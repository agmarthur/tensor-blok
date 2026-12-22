//! Servidor local (só 127.0.0.1) que entrega o editor e executa os pedidos.
use crate::gpu::Gpu;
use crate::model::Graph;
use crate::pipeline;
use crate::train::{prepare, Config, Sampling, Session, VRAM_BUDGET};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tiny_http::{Header, Method, Response, Server};

const HTML: &str = include_str!("../web/index.html");
const EXAMPLES: [(&str, &str); 8] = [
    ("Mini LLM (Transformer)", include_str!("../exemplos/mini-llm.json")),
    ("Classificar espiral (MLP)", include_str!("../exemplos/espiral.json")),
    ("Reconhecer dígitos (CNN)", include_str!("../exemplos/digitos.json")),
    ("Transformer montado peça por peça", include_str!("../exemplos/transformer-pecas.json")),
    ("Mini Llama (RoPE, RMSNorm, SwiGLU)", include_str!("../exemplos/mini-llama.json")),
    ("Texto com rede recorrente (GRU)", include_str!("../exemplos/gru-texto.json")),
    ("Dígitos com Vision Transformer", include_str!("../exemplos/vit-digitos.json")),
    ("Regressão: aprender uma curva", include_str!("../exemplos/curva.json")),
];

#[derive(Default)]
struct Status {
    running: bool,
    step: usize,
    total: usize,
    /// (passo, perda)
    losses: Vec<(usize, f32)>,
    vals: Vec<(usize, f32)>,
    accuracy: Option<f32>,
    speed: f32,
    eta: f32,
    lr: f32,
    message: String,
    error: String,
    sample: String,
    run: usize,
    /// resultado mostrado em cada bloco
    blocks: HashMap<String, Value>,
    /// muda a cada resultado novo
    stamp: usize,
}
impl Status {
    fn result(&mut self, id: &str, v: Value) {
        self.stamp += 1;
        self.blocks.insert(id.into(), v);
    }
}

struct App {
    gpu: Arc<Gpu>,
    session: Mutex<Option<Session>>,
    status: Mutex<Status>,
    stop: AtomicBool,
    busy: AtomicBool,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn train_thread(app: Arc<App>, graph: Graph, resume: bool) -> Result<(), String> {
    pipeline::check(&graph).map_err(|e| e.1)?;
    // parte demorada (ler arquivos, BPE) sem travar quem usa o modelo atual
    let ready = Session::check(&graph)?;
    let project = graph.clone();
    let cfg = ready.config.clone();
    if app.stop.load(Ordering::SeqCst) {
        return Ok(());
    }
    {
        let mut slot = lock(&app.session);
        if resume {
            slot.as_mut().ok_or("não há modelo para continuar: treine do zero ou carregue um")?.attach_data(&app.gpu, &graph, ready)?;
        } else {
            *slot = None;
            *slot = Some(Session::build(&app.gpu, graph, ready)?);
        }
    }
    lock(&app.status).total = cfg.steps;
    lock(&app.status).message = "treinando".into();
    let start = Instant::now();
    let mut tokens = 0usize;
    let every = if cfg.validate > 0 { cfg.validate } else { (cfg.steps / 20).clamp(10, 200) };
    for i in 0..cfg.steps {
        if app.stop.load(Ordering::SeqCst) {
            break;
        }
        {
            let mut slot = lock(&app.session);
            let s = slot.as_mut().ok_or("sessão perdida")?;
            let (loss, _, lr) = s.train_step(&app.gpu, &cfg)?;
            tokens += cfg.batch * cfg.accumulate * s.meta.context.max(1);
            let val = if (i + 1) % every == 0 || i + 1 == cfg.steps { Some(s.validate(&app.gpu, if s.meta.kind == "texto" { cfg.batch } else { cfg.batch.max(64) })?) } else { None };
            let sample = if s.meta.kind == "texto" && ((i + 1) % (every * 2) == 0 || i + 1 == cfg.steps) {
                Some(s.generate(&app.gpu, "O ", 120, Sampling::default())?)
            } else {
                None
            };
            s.record(&app.gpu, loss, val)?;
            let text = s.meta.kind == "texto";
            drop(slot);
            let mut st = lock(&app.status);
            st.step = i + 1;
            st.losses.push((i + 1, loss));
            st.lr = lr;
            let rate = tokens as f32 / start.elapsed().as_secs_f32().max(1e-3);
            st.speed = rate;
            st.eta = start.elapsed().as_secs_f32() / (i + 1) as f32 * (cfg.steps - i - 1) as f32;
            st.message = format!("treinando · {:.0} {}/s", rate, if text { "tokens" } else { "exemplos" });
            if let Some((v, a)) = val {
                st.vals.push((i + 1, v));
                st.accuracy = a;
            }
            if let Some(s) = sample {
                st.sample = s;
            }
        }
        // dá a vez para pedidos de geração
        std::thread::sleep(std::time::Duration::from_micros(300));
    }
    if let (Some((step, loss, _)), Ok(b)) = (lock(&app.session).as_ref().and_then(|s| s.best.as_ref()), project.train_block()) {
        let text = format!("melhor: passo {step} · {}", format!("{loss:.4}").replace('.', ","));
        lock(&app.status).result(&b.id, json!({"text": text, "type": "treino"}));
    }
    if app.stop.load(Ordering::SeqCst) {
        return Ok(());
    }
    run_blocks(&app, &project, None)
}

/// Executa os blocos ligados depois do treino (todos ou só um).
fn run_blocks(app: &App, graph: &Graph, only: Option<&str>) -> Result<(), String> {
    lock(&app.status).message = "executando os blocos de saída".into();
    let mut slot = lock(&app.session);
    let s = slot.as_mut().ok_or("treine ou carregue um modelo primeiro")?;
    pipeline::run(&app.gpu, s, graph, only, &app.stop, &mut |id, mut v| {
        // o tipo evita mostrar o resultado em um bloco de outro projeto
        v["type"] = json!(graph.blocks.iter().find(|b| b.id == id).map(|b| &b.kind));
        lock(&app.status).result(id, v);
    });
    Ok(())
}

/// Roda um trabalho em segundo plano; quem chama já marcou `busy`.
fn background(app: &Arc<App>, done: &'static str, work: impl FnOnce(Arc<App>) -> Result<(), String> + Send + 'static) {
    let app = app.clone();
    std::thread::spawn(move || {
        let inner = app.clone();
        let result = std::thread::spawn(move || work(inner)).join();
        let mut st = lock(&app.status);
        st.running = false;
        match result {
            Ok(Ok(())) => st.message = if app.stop.load(Ordering::SeqCst) { "parado" } else { done }.into(),
            Ok(Err(e)) => st.error = e,
            Err(_) => st.error = "falha interna (veja o terminal)".into(),
        }
        app.busy.store(false, Ordering::SeqCst);
    });
}

fn handle(app: &Arc<App>, path: &str, body: Value) -> Result<Value, String> {
    let graph = || -> Result<Graph, String> {
        serde_json::from_value(body.get("graph").cloned().unwrap_or(Value::Null)).map_err(|e| format!("projeto inválido: {e}"))
    };
    let text = |k: &str| body.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let model_path = |ext: &str| -> Result<String, String> {
        let p = text("path");
        let p = p.trim();
        if !p.ends_with(ext) {
            return Err(format!("o caminho precisa terminar em {ext}"));
        }
        Ok(match p.strip_prefix("~/") {
            Some(rest) => format!("{}/{rest}", std::env::var("HOME").unwrap_or_default()),
            None => p.to_string(),
        })
    };
    match path {
        "/api/info" => Ok(json!({"gpu": app.gpu.name, "budget": VRAM_BUDGET,
            "examples": EXAMPLES.iter().map(|(n, g)| json!({"name": n, "graph": serde_json::from_str::<Value>(g).unwrap_or(Value::Null)})).collect::<Vec<_>>()})),
        "/api/validate" => {
            let g = graph()?;
            Ok(match prepare(&g).and_then(|ok| pipeline::check(&g).map(|_| ok)) {
                Ok((data, plan)) => {
                    let cfg = match Config::new(&g, &data.meta, data.samples()) {
                        Ok(c) => c,
                        Err((block, msg)) => return Ok(json!({"ok": false, "block": block, "error": msg})),
                    };
                    let mut r = plan.report();
                    r["ok"] = json!(true);
                    r["memory"] = json!(plan.memory(cfg.batch));
                    r["steps"] = json!(cfg.steps);
                    r["epochs"] = json!((cfg.steps * cfg.batch * cfg.accumulate) as f64 / data.samples().max(1) as f64);
                    r["size"] = json!(if data.meta.kind == "texto" { data.meta.context } else { data.meta.features });
                    r["vocab"] = json!(data.meta.outputs());
                    r
                }
                Err((block, msg)) => json!({"ok": false, "block": block, "error": msg}),
            })
        }
        "/api/train/start" => {
            let g = graph()?;
            let resume = body.get("resume").and_then(Value::as_bool).unwrap_or(false);
            if app.busy.swap(true, Ordering::SeqCst) {
                return Err("já há um treino rodando".into());
            }
            app.stop.store(false, Ordering::SeqCst);
            {
                let mut st = lock(&app.status);
                *st = Status { running: true, run: st.run + 1, stamp: st.stamp + 1, message: "preparando dados".into(), ..Default::default() };
            }
            background(app, "treino terminado", move |app| train_thread(app, g, resume));
            Ok(json!({"ok": true}))
        }
        "/api/blocks/run" => {
            let (g, id) = (graph()?, text("id"));
            pipeline::check(&g).map_err(|e| e.1)?;
            if lock(&app.session).is_none() {
                return Err("treine ou carregue um modelo primeiro".into());
            }
            if app.busy.swap(true, Ordering::SeqCst) {
                return Err("espere o treino terminar (ou pare)".into());
            }
            app.stop.store(false, Ordering::SeqCst);
            {
                let mut st = lock(&app.status);
                st.running = true;
                st.eta = 0.0;
                st.error.clear();
            }
            background(app, "pronto", move |app| run_blocks(&app, &g, Some(&id)));
            Ok(json!({"ok": true}))
        }
        "/api/train/stop" => {
            app.stop.store(true, Ordering::SeqCst);
            Ok(json!({"ok": true}))
        }
        "/api/status" => {
            let st = lock(&app.status);
            let run = body.get("run").and_then(Value::as_u64).unwrap_or(0) as usize;
            let since = if run == st.run { body.get("since").and_then(Value::as_u64).unwrap_or(0) as usize } else { 0 };
            Ok(json!({"running": st.running, "run": st.run, "step": st.step, "total": st.total,
                "losses": st.losses.get(since.min(st.losses.len())..), "vals": st.vals, "accuracy": st.accuracy,
                "speed": st.speed, "eta": st.eta, "lr": st.lr, "message": st.message, "error": st.error, "sample": st.sample,
                "stamp": st.stamp, "blocks": st.blocks}))
        }
        "/api/generate" => {
            let mut slot = lock(&app.session);
            let s = slot.as_mut().ok_or("treine ou carregue um modelo primeiro")?;
            let n = |k: &str, d: f64| crate::data::num(&body, k, d);
            if s.meta.kind == "texto" {
                let how = Sampling {
                    temp: n("temp", 0.7) as f32, topk: n("topk", 20.0) as usize, topp: n("topp", 1.0) as f32, penalty: n("penalidade", 1.0) as f32,
                };
                let prompt = text("prompt");
                let (id, (tok, mut ids)) = (s.id, s.start(&prompt)?);
                let start = ids.len();
                drop(slot);
                // solta a sessão entre tokens: o treino e o Parar continuam respondendo
                for _ in 0..(n("max", 200.0) as usize).min(2000) {
                    let next = {
                        let mut slot = lock(&app.session);
                        let s = slot.as_mut().filter(|s| s.id == id).ok_or("o modelo foi trocado durante a geração")?;
                        s.next_token(&app.gpu, &ids, how)?
                    };
                    ids.push(next);
                    std::thread::sleep(std::time::Duration::from_micros(300));
                }
                Ok(json!({"texto": format!("{prompt}{}", tok.decode(&ids[start..]))}))
            } else {
                s.predict_text(&app.gpu, &text("prompt"))
            }
        }
        "/api/map" => lock(&app.session).as_mut().ok_or("treine ou carregue um modelo primeiro")?.map(&app.gpu),
        "/api/export" => {
            let p = model_path(".safetensors")?;
            lock(&app.session).as_ref().ok_or("não há modelo para exportar")?.export(&app.gpu, &p)?;
            Ok(json!({"ok": true, "path": p}))
        }
        "/api/save" => {
            let p = model_path(".tblk")?;
            let slot = lock(&app.session);
            slot.as_ref().ok_or("não há modelo para salvar")?.save(&app.gpu, &p)?;
            Ok(json!({"ok": true, "path": p}))
        }
        "/api/load" => {
            let p = model_path(".tblk")?;
            if app.busy.swap(true, Ordering::SeqCst) {
                return Err("pare o treino antes de carregar".into());
            }
            let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let s = Session::load(&app.gpu, &p)?;
                let g = serde_json::to_value(&s.graph).map_err(|e| e.to_string())?;
                *lock(&app.session) = Some(s);
                app.gpu.trim();
                Ok(json!({"ok": true, "graph": g}))
            }));
            app.busy.store(false, Ordering::SeqCst);
            out.unwrap_or_else(|_| Err("falha interna ao carregar (veja o terminal)".into()))
        }
        _ => Err("rota desconhecida".into()),
    }
}

pub fn serve(gpu: Arc<Gpu>, port: u16, open: bool) -> Result<(), String> {
    let server = Server::http(("127.0.0.1", port))
        .map_err(|e| format!("porta {port} ocupada ({e}); o Tensor Blok já está aberto? use --porta N"))?;
    let url = format!("http://127.0.0.1:{port}/");
    println!("Tensor Blok em {url}\nGPU: {}\nCtrl+C para sair.", gpu.name);
    // número da rodada diferente a cada execução: páginas já abertas percebem o reinício
    let run = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_secs() as usize);
    let status = Mutex::new(Status { run, ..Default::default() });
    let app = Arc::new(App { gpu, session: Mutex::new(None), status, stop: Default::default(), busy: Default::default() });
    if open {
        use std::{os::unix::process::CommandExt, process::Stdio};
        // grupo próprio: fechar o terminal não derruba o navegador
        let chrome = std::process::Command::new("google-chrome").arg(format!("--app={url}"))
            .process_group(0).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
        if chrome.is_err() {
            let _ = std::process::Command::new("xdg-open").arg(&url).spawn();
        }
    }
    let hosts = [format!("127.0.0.1:{port}"), format!("localhost:{port}")];
    for mut req in server.incoming_requests() {
        let app = app.clone();
        let hosts = hosts.clone();
        std::thread::spawn(move || {
            let header = |name: &'static str| req.headers().iter().find(|h| h.field.equiv(name)).map(|h| h.value.as_str().to_string()).unwrap_or_default();
            // só aceita a própria página (bloqueia outros sites e DNS rebinding)
            let host_ok = hosts.contains(&header("Host"));
            let json_ok = header("Content-Type").starts_with("application/json");
            let path = req.url().split('?').next().unwrap_or("/").to_string();
            let ctype = |v: &str| Header::from_bytes("Content-Type", v).unwrap();
            let res = if !host_ok {
                Response::from_string("proibido").with_status_code(403)
            } else if *req.method() == Method::Get && path == "/" {
                Response::from_string(HTML).with_header(ctype("text/html; charset=utf-8"))
            } else if *req.method() == Method::Post && json_ok {
                const LIMIT: u64 = 16_000_000;
                let mut raw = Vec::new();
                let read = req.as_reader().take(LIMIT + 1).read_to_end(&mut raw);
                let body: Result<Value, String> = if raw.len() as u64 > LIMIT {
                    Err("projeto grande demais: use o campo Arquivo em vez de colar o texto".into())
                } else {
                    read.map_err(|e| e.to_string()).and_then(|_| serde_json::from_slice(&raw).map_err(|e| format!("pedido inválido: {e}")))
                };
                let out = body.and_then(|body| {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle(&app, &path, body)))
                        .unwrap_or_else(|_| Err("falha interna (veja o terminal)".into()))
                });
                let (code, v) = match out {
                    Ok(v) => (200, v),
                    Err(e) => (400, json!({"error": e})),
                };
                Response::from_string(v.to_string()).with_status_code(code).with_header(ctype("application/json"))
            } else {
                Response::from_string("não encontrado").with_status_code(404)
            };
            let _ = req.respond(res);
        });
    }
    Ok(())
}
