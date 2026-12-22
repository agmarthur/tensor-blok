mod autograd;
mod data;
mod gpu;
mod kernels;
mod model;
mod pipeline;
mod server;
mod train;
#[cfg(test)]
mod tests;

use gpu::Gpu;
use model::Graph;
use train::Session;

const HELP: &str = "Tensor Blok — redes neurais e LLMs em blocos (Vulkan)

  tensorblok [--porta 7777] [--sem-navegador]     abre o editor
  tensorblok treinar projeto.json [--passos N] [--salvar m.tblk]
  tensorblok gerar modelo.tblk \"começo do texto\" [quantos]
  tensorblok gpu                                  mostra a GPU usada";

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    match args.first().map(String::as_str) {
        Some("treinar") => {
            let path = args.get(1).ok_or("informe o projeto .json")?;
            let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            let graph: Graph = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
            pipeline::check(&graph).map_err(|e| e.1)?;
            let gpu = Gpu::new()?;
            println!("GPU: {}", gpu.name);
            let mut s = Session::new(&gpu, graph.clone())?;
            let mut cfg = s.config()?;
            if let Some(n) = flag("--passos") {
                cfg.steps = n.parse().ok().filter(|&n| n > 0).ok_or("--passos precisa ser um número maior que zero")?;
            }
            let out = flag("--salvar");
            if let Some(dir) = out.as_ref().and_then(|o| std::path::Path::new(o).parent()).filter(|d| !d.as_os_str().is_empty() && !d.is_dir()) {
                return Err(format!("--salvar: a pasta {} não existe", dir.display()));
            }
            println!("{} parâmetros, estimativa {} MB", s.model.plan.param_count(), s.model.plan.memory(cfg.batch) / 1_000_000);
            let start = std::time::Instant::now();
            let every = (cfg.steps / 20).max(1);
            for i in 0..cfg.steps {
                let (loss, norm, lr) = s.train_step(&gpu, &cfg)?;
                let mut checked = None;
                if i == 0 || (i + 1) % every == 0 {
                    let (val, acc) = s.validate(&gpu, if s.meta.kind == "texto" { cfg.batch } else { cfg.batch.max(64) })?;
                    checked = Some((val, acc));
                    let acc = acc.map(|a| format!("  acerto {:.1}%", a * 100.0)).unwrap_or_default();
                    println!("passo {:5}  perda {loss:.4}  validação {val:.4}{acc}  |g| {norm:.2}  lr {lr:.5}  {:.1}s", i + 1, start.elapsed().as_secs_f32());
                }
                s.record(&gpu, loss, checked)?;
            }
            let per = start.elapsed().as_secs_f64() / cfg.steps as f64;
            println!("{} MB de vídeo em uso", gpu.allocated() / 1_000_000);
            println!("{:.1} ms/passo, {:.0} {}/s", per * 1000.0, (cfg.batch * cfg.accumulate * s.meta.context.max(1)) as f64 / per,
                if s.meta.kind == "texto" { "tokens" } else { "exemplos" });
            if s.meta.kind == "texto" {
                println!("--- amostra ---\n{}", s.generate(&gpu, "O ", 200, train::Sampling::default())?);
            }
            if let Some(out) = out {
                s.save(&gpu, &out)?;
                println!("salvo em {out}");
            }
            pipeline::run(&gpu, &mut s, &graph, None, &Default::default(), &mut |id, v| {
                let kind = graph.blocks.iter().find(|b| b.id == id).map_or("", |b| &b.kind);
                match (v["text"].as_str(), v["error"].as_str()) {
                    (Some("executando…"), _) => {}
                    (Some(t), _) => println!("--- {kind} ({id}) ---\n{t}"),
                    (_, e) => println!("--- {kind} ({id}) ---\nerro: {}", e.unwrap_or("?")),
                }
            });
            Ok(())
        }
        Some("gerar") => {
            let path = args.get(1).ok_or("informe o modelo .tblk")?;
            let gpu = Gpu::new()?;
            let mut s = Session::load(&gpu, path)?;
            let n = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(200);
            let start = std::time::Instant::now();
            println!("{}", s.generate(&gpu, args.get(2).map_or("", String::as_str), n, train::Sampling::default())?);
            eprintln!("({:.0} tokens/s)", n as f64 / start.elapsed().as_secs_f64());
            Ok(())
        }
        Some("gpu") => {
            println!("{}", Gpu::new()?.name);
            Ok(())
        }
        Some("--help" | "-h" | "ajuda") => {
            println!("{HELP}");
            Ok(())
        }
        Some(a) if !a.starts_with("--") => Err(format!("comando desconhecido: {a}\n\n{HELP}")),
        _ => {
            let (mut port, mut open) = (7777u16, true);
            let mut it = args.iter();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--sem-navegador" => open = false,
                    "--porta" => {
                        port = it.next().and_then(|p| p.parse().ok()).filter(|&p| p > 0).ok_or("--porta precisa ser um número de 1 a 65535")?;
                    }
                    _ => return Err(format!("opção desconhecida: {a}\n\n{HELP}")),
                }
            }
            server::serve(Gpu::new()?, port, open)
        }
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("erro: {e}");
        std::process::exit(1);
    }
}
