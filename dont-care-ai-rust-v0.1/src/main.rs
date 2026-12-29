mod config;
pub mod arch;
mod core;
pub mod model;
pub mod tensor;
pub mod fast;
mod bpe;
pub mod realtime;
pub mod tools;
pub mod sandbox;
pub mod computer;
pub mod checkpoint_v4;
pub mod train_transformer;
pub mod agent;
pub mod search;
mod reasoning;
mod coding;
mod trigno;
pub mod data;
pub mod checkpoint;
pub mod openrouter;
pub mod train;
pub mod generate;
pub mod eval;
pub mod harvest_docs;

use std::{env, process::ExitCode};
const VERSION: &str = env!("CARGO_PKG_VERSION");

fn help() {
    println!("Don't Care AI {VERSION}\n\nUSAGE:\n  dont-care-ai [--help] [--version] [--config PATH]\n  dont-care-ai train2 --data FILE.jsonl [--config P] [--out DIR] [--steps N] [--lr F]\n                     [--seed N] [--clip F] [--eval-every N] [--resume FILE]\n  dont-care-ai computer [check|exec|write|read|ls|launch|screenshot|vnc]\n  dont-care-ai tool --request JSON [--store FILE]\n  dont-care-ai web --query TEXT [--limit N] [--read IDX]\n  dont-care-ai harvest [--out FILE.jsonl] [--std-version V]\n  dont-care-ai generate --ckpt FILE --tokenizer FILE --prompt TEXT [--max-new N]\n                      [--greedy | --temp F --top-k N] [--tool-with JSON]\n  dont-care-ai train [--out DIR] [--steps N] [--lr F] [--seed N] [--clip F]\n                      [--data FILE.jsonl] [--resume FILE]\n\nRust-only scaffold. `train` runs the SFT/distillation loop on either the\nhand-authored local seed dataset (default) or a --data JSONL corpus\n(no teacher API called, no credits spent).\nLive web search and sandboxed code execution are not implemented yet.");
}

fn arg_opt(args: &[String], key: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].clone())
}

fn train_cmd(args: &[String]) -> ExitCode {
    let out = arg_opt(args, "--out").unwrap_or_else(|| "runs/pilot01".to_string());
    let steps: usize = arg_opt(args, "--steps").and_then(|v| v.parse().ok()).unwrap_or(300);
    let lr: f32 = arg_opt(args, "--lr").and_then(|v| v.parse().ok()).unwrap_or(3e-4);
    let seed: u64 = arg_opt(args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(42);
    let clip: f32 = arg_opt(args, "--clip").and_then(|v| v.parse().ok())
        .unwrap_or(train::MAX_GRAD_NORM);
    if let Err(e) = std::fs::create_dir_all(&out) {
        eprintln!("cannot create {out}: {e}");
        return ExitCode::FAILURE;
    }

    // Dataset source: an explicit JSONL file, or the built-in hand-authored
    // seeds.  `--data` is never silently ignored: a missing or unparsable file
    // is a hard failure, not a fallback to the seed corpus.
    let rows = match arg_opt(args, "--data") {
        Some(path) => match data::load_jsonl(&path) {
            Ok(r) => {
                println!("data: loaded {} examples from {path}", r.len());
                if r.is_empty() {
                    eprintln!("data file {path} contained zero examples");
                    return ExitCode::FAILURE;
                }
                r
            }
            Err(e) => {
                eprintln!("data: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => train::local_seed_examples(),
    };
    let n_seed = rows.len();
    let (clean, log) = data::clean(rows);
    let (tr, va, te) = data::split(&clean);
    println!("seed {n_seed} -> clean {} (dropped {})", clean.len(), log.len());
    let (ntr, ctr, cattr) = data::stats(&tr);
    println!("split: train {ntr} ({ctr} chars, {cattr} categories) / val {} / test {}",
             va.len(), te.len());
    for l in log.iter().take(5) { println!("  filter: {l}"); }

    let write = |name: &str, rows: &[data::Example]| {
        if let Err(e) = data::write_jsonl(&format!("{out}/{name}"), rows) {
            eprintln!("write {name}: {e}");
        }
    };
    write("train.jsonl", &tr);
    write("val.jsonl", &va);
    write("test.jsonl", &te);

    let bpe = match train::build_tokenizer(&tr, &format!("{out}/tokenizer.bpe")) {
        Ok(b) => b,
        Err(e) => { eprintln!("tokenizer: {e}"); return ExitCode::FAILURE; }
    };
    println!("tokenizer: vocab {} (ctx {})", bpe.vocab_size(), train::CTX);

    let resume = arg_opt(args, "--resume");
    match train::run(&out, &tr, &va, &bpe, steps, lr, seed, clip, resume.as_deref()) {
        Ok(r) => {
            println!("\n--- training report ---");
            println!("params            {}", r.params);
            println!("tokens seen       {}", r.tokens);
            println!("steps             {}", r.steps);
            println!("train loss        {:.4} -> {:.4}", r.train_loss_first, r.train_loss_last);
            println!("val loss          {:.4} -> {:.4}", r.val_loss_first, r.val_loss_last);
            println!("best val loss     {:.4}", r.best_val_loss);
            println!("best checkpoint   {}", r.best_checkpoint);
            println!("checkpoint bytes  {}", r.checkpoint_bytes);
            println!("fp16 / int8 / q4  {} / {} / {} bytes", r.fp16_bytes, r.int8_bytes, r.q4_bytes);
            println!("grad clip events  {}", r.grad_clip_events);
            println!("elapsed           {:.1}s", r.elapsed_secs);
            println!("note: pipeline validation only. No capability is claimed.");
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("training failed: {e}"); ExitCode::FAILURE }
    }
}

fn generate_cmd(args: &[String]) -> ExitCode {
    let ckpt = match arg_opt(args, "--ckpt") {
        Some(v) => v,
        None => { eprintln!("generate: --ckpt FILE is required"); return ExitCode::FAILURE; }
    };
    let tok = match arg_opt(args, "--tokenizer") {
        Some(v) => v,
        None => { eprintln!("generate: --tokenizer FILE is required"); return ExitCode::FAILURE; }
    };
    let prompt = arg_opt(args, "--prompt").unwrap_or_default();
    let n: usize = arg_opt(args, "--max-new")
        .and_then(|v| v.parse().ok())
        .unwrap_or(50);

    // Optional retrieval: run the tool, inject evidence, then generate.
    let mut context = String::new();
    if let Some(req_json) = arg_opt(args, "--tool-with") {
        match realtime::parse_request(&req_json) {
            Ok(req) => {
                let mut rt = tools::Retriever::new();
                let (res, t) = rt.run(&req);
                match res {
                    Ok(items) => {
                        eprintln!("retrieved {} sources in {} ms (cache_hit={})",
                                  items.len(), t.retrieval_ms, t.cache_hit);
                        context = tools::injection_block(&items, 1200);
                    }
                    Err(e) => eprintln!("retrieval failed, generating without context: {e}"),
                }
            }
            Err(e) => { eprintln!("generate: invalid --tool-with request: {e}"); return ExitCode::FAILURE; }
        }
    }

    let sampling = if let Some(t) = arg_opt(args, "--temp").and_then(|v| v.parse::<f32>().ok()) {
        generate::Sampling::Temperature { temp: t, top_k: arg_opt(args, "--top-k").and_then(|v| v.parse().ok()).unwrap_or(40) }
    } else if args.iter().any(|a| a == "--greedy") {
        generate::Sampling::Greedy
    } else {
        generate::Sampling::default()
    };
    match generate::generate_with(&ckpt, &tok, &prompt, n, &context, sampling) {
        Ok(r) => {
            println!("ckpt {ckpt}");
            println!("prompt tokens {} (truncated: {})", r.prompt_tokens, r.truncated_input);
            println!("new tokens    {}", r.new_tokens);
            if r.context_chars > 0 { println!("context chars {}", r.context_chars); }
            println!("--- generated ---");
            print!("{}", r.text);
            if !r.text.ends_with('\n') { println!(); }
            println!("--- end ---");
            println!("stopped: {} | distinct tokens {}/{} | diversity {:.2}",
                     r.stopped_reason, r.distinct_tokens, r.new_tokens, r.diversity);
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("generate failed: {e}"); ExitCode::FAILURE }
    }
}

fn harvest_cmd(args: &[String]) -> ExitCode {
    use std::io::Write;
    let out = arg_opt(args, "--out").unwrap_or_else(|| "data/docs.jsonl".to_string());
    let version = arg_opt(args, "--std-version").unwrap_or_else(|| "latest".to_string());
    if let Some(dir) = std::path::Path::new(&out).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let mut f = match std::fs::File::create(&out) {
        Ok(f) => f,
        Err(e) => { eprintln!("cannot create {out}: {e}"); return ExitCode::FAILURE; }
    };
    let mut ok = 0usize;
    let mut skip = 0usize;
    for (module, item, kind) in harvest_docs::ITEMS {
        // doc.rust-lang.org serves the rendered std docs; docs.rs does not
        // expose a /std/<version>/std/<module>/<Item>.html route at all.
        // rustdoc file naming: struct.X / enum.X / trait.X / primitive.X
        let file = if *kind == "primitive" {
            item.to_string()
        } else {
            format!("{kind}.{item}")
        };
        let url = format!("https://doc.rust-lang.org/std/{module}/{file}.html");
        // Plain curl subprocess: no credentials, no redirect following into
        // unknown hosts beyond what curl's default policy allows.
        let out_html = std::process::Command::new("curl")
            .arg("-sSL").arg("--max-time").arg("30")
            .arg("-w").arg("\n%{http_code}")
            .arg("-A").arg("dont-care-ai-harvester/0.1 (offline training corpus)")
            .arg(&url)
            .output();
        let html = match out_html {
            Ok(o) if o.status.success() => {
                let raw = String::from_utf8_lossy(&o.stdout).to_string();
                // curl -w appends the HTTP status; a 404 body must never be
                // treated as documentation.
                let (body, status) = match raw.rfind('\n') {
                    Some(i) => (raw[..i].to_string(), raw[i + 1..].trim().to_string()),
                    None => (raw.clone(), "000".to_string()),
                };
                if status != "200" {
                    skip += 1;
                    eprintln!("http {status}: {url}");
                    continue;
                }
                body
            }
            _ => { skip += 1; eprintln!("fetch failed: {url}"); continue; }
        };
        match harvest_docs::example_from_page(module, item, &url, &html, &version,
                                              "2026-12-28T00:00:00Z") {
            Some(e) => {
                if let Err(msg) = e.validate() {
                    skip += 1;
                    eprintln!("validate reject {item}: {msg}");
                    continue;
                }
                if let Err(err) = writeln!(f, "{}", e.to_jsonl()) {
                    eprintln!("write error: {err}");
                    return ExitCode::FAILURE;
                }
                ok += 1;
            }
            None => { skip += 1; eprintln!("no docblock: {url}"); }
        }
        // Be a polite client: one request per second.
        std::thread::sleep(std::time::Duration::from_millis(1000));
    }
    println!("harvested {ok} examples -> {out} (skipped {skip})");
    if ok == 0 { ExitCode::FAILURE } else { ExitCode::SUCCESS }
}

fn web_cmd(args: &[String]) -> ExitCode {
    let query = match arg_opt(args, "--query").or_else(|| args.first().cloned()) {
        Some(q) => q,
        None => { eprintln!("web: --query TEXT required"); return ExitCode::FAILURE; }
    };
    let limit: usize = arg_opt(args, "--limit").and_then(|v| v.parse().ok()).unwrap_or(5);
    match search::search(&query, limit) {
        Ok(rs) => {
            println!("{} results for {query:?}", rs.len());
            for (i, r) in rs.iter().enumerate() {
                println!("[{i}] {}", r.title);
                println!("    {}", r.url);
                if !r.snippet.is_empty() { println!("    {}", r.snippet); }
            }
            if let Some(read) = arg_opt(args, "--read") {
                let idx: usize = read.parse().unwrap_or(0);
                if let Some(r) = rs.get(idx) {
                    println!("\n=== reading {} ===", r.url);
                    match search::fetch_page(&r.url) {
                        Ok(p) => {
                            println!("title: {}", p.title);
                            println!("chars: {} (truncated: {})", p.text.len(), p.truncated);
                            println!("---");
                            for line in p.text.lines().take(25) { println!("{line}"); }
                            println!("---");
                        }
                        Err(e) => { eprintln!("read failed: {e}"); return ExitCode::FAILURE; }
                    }
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("search failed: {e}"); ExitCode::FAILURE }
    }
}

fn tool_cmd(args: &[String]) -> ExitCode {
    let raw = match arg_opt(args, "--request").or_else(|| args.first().cloned()) {
        Some(r) => r,
        None => { eprintln!("tool: --request '{{\"tool\":...}}' required"); return ExitCode::FAILURE; }
    };
    let req = match realtime::parse_request(&raw) {
        Ok(r) => r,
        Err(e) => { eprintln!("invalid tool request: {e}"); return ExitCode::FAILURE; }
    };
    let mut rt = tools::Retriever::new();
    let (res, t) = rt.run(&req);
    match res {
        Ok(items) => {
            println!("tool {} -> {} results ({} ms, cache_hit={})",
                     req.tool.name(), items.len(), t.retrieval_ms, t.cache_hit);
            for (i, r) in items.iter().enumerate() {
                println!("[{i}] {}", r.title);
                println!("    url: {}", r.url);
                let pubdate = r.published.map(realtime::format_utc).unwrap_or_else(|| "undated".into());
                println!("    published: {pubdate}");
                println!("    snippet_chars={} first_line={:?}", r.snippet.len(),
                         r.snippet.lines().next().unwrap_or(""));
            }
            if let Some(store_path) = arg_opt(args, "--store") {
                let mut st = match realtime::KnowledgeStore::open(std::path::Path::new(&store_path)) {
                    Ok(s) => s,
                    Err(e) => { eprintln!("store: {e}"); return ExitCode::FAILURE; }
                };
                match st.append(&items) {
                    Ok(n) => println!("stored {n} records (store now {} total)", st.len()),
                    Err(e) => { eprintln!("store append: {e}"); return ExitCode::FAILURE; }
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("retrieval failed: {e}"); ExitCode::FAILURE }
    }
}

fn train2_cmd(args: &[String]) -> ExitCode {
    let data_path = match arg_opt(args, "--data") {
        Some(v) => v,
        None => { eprintln!("train2: --data FILE.jsonl is required"); return ExitCode::FAILURE; }
    };
    let cfg_path = arg_opt(args, "--config").unwrap_or_else(|| "config/default.toml".to_string());
    let cfg = match config::load(&cfg_path) {
        Ok(c) => c,
        Err(e) => { eprintln!("Configuration error: {e}"); return ExitCode::FAILURE; }
    };
    if !cfg.model.fits_target() {
        eprintln!("warning: {} MB at {} exceeds the {} MB target",
                  cfg.model.serialized_mb(), cfg.model.quantization, cfg.model.target_weight_size_mb);
    }
    let ta = train_transformer::TrainArgs {
        out_dir: arg_opt(args, "--out").unwrap_or_else(|| "runs/transformer".to_string()),
        steps: arg_opt(args, "--steps").and_then(|v| v.parse().ok()).unwrap_or(200),
        lr: arg_opt(args, "--lr").and_then(|v| v.parse().ok()).unwrap_or(3e-4),
        seed: arg_opt(args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(42),
        clip: arg_opt(args, "--clip").and_then(|v| v.parse().ok()).unwrap_or(1.0),
        eval_every: arg_opt(args, "--eval-every").and_then(|v| v.parse().ok()).unwrap_or(25),
        resume: arg_opt(args, "--resume"),
    };
    let (tr, va) = match train_transformer::load_corpus(&data_path) {
        Ok(v) => v,
        Err(e) => { eprintln!("data: {e}"); return ExitCode::FAILURE; }
    };
    println!("corpus: {} train / {} val examples", tr.len(), va.len());
    println!("arch:   {}L x {}d x {}h/{}kv, ffn {}, ctx {}, vocab {}",
             cfg.model.num_layers, cfg.model.hidden_size, cfg.model.num_heads, cfg.model.num_kv_heads,
             cfg.model.ffn_hidden_size, cfg.model.context_length, cfg.model.vocab_size);
    match train_transformer::run(&cfg.model, &tr, &va, &ta) {
        Ok(r) => {
            println!("\n--- training report ---");
            println!("params            {}", r.params);
            println!("windows           {} train / {} val", r.windows_train, r.windows_val);
            println!("positions trained {}", r.positions_trained);
            println!("train loss        {:.4} -> {:.4}", r.first_train, r.last_train);
            println!("val loss          {:.4} -> {:.4} (best {:.4} at step {})",
                     r.first_val, r.final_val, r.best_val, r.best_step);
            println!("checkpoint        {} bytes", r.checkpoint_bytes);
            println!("model size        fp16 {} / int8 {} / q4 {} bytes",
                     r.model_bytes_fp16, r.model_bytes_int8, r.model_bytes_q4);
            println!("grad clip events  {}", r.clip_events);
            println!("non-finite steps  {}", r.nonfinite_events);
            println!("elapsed           {:.1}s", r.elapsed_secs);
            println!("note: loss curves measure corpus fit, not capability.");
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("training failed: {e}"); ExitCode::FAILURE }
    }
}

fn computer_cmd(args: &[String]) -> ExitCode {
    let comp = computer::Computer::new(
        std::path::Path::new(&arg_opt(args, "--root").unwrap_or_else(|| computer::DEFAULT_ROOT.to_string())),
        &arg_opt(args, "--display").unwrap_or_else(|| computer::DEFAULT_DISPLAY.to_string()),
    );
    let action = args.first().map(|s| s.as_str()).unwrap_or("check");
    match action {
        "check" => match comp.check() {
            Ok(os) => { println!("computer: {os}"); println!("root: {}", comp.root().display()); ExitCode::SUCCESS }
            Err(e) => { eprintln!("computer unavailable: {e}"); ExitCode::FAILURE }
        },
        "exec" => {
            let cmd = match arg_opt(args, "--cmd") {
                Some(c) => c,
                None => { eprintln!("exec needs --cmd '...'"); return ExitCode::FAILURE; }
            };
            match comp.exec(&cmd, 30) {
                Ok(o) => {
                    print!("{}", o.stdout);
                    if !o.stderr.is_empty() { eprint!("{}", o.stderr); }
                    println!("[exit={:?} {}ms]", o.exit_code, o.duration_ms);
                    if o.exit_code == Some(0) { ExitCode::SUCCESS } else { ExitCode::FAILURE }
                }
                Err(e) => { eprintln!("exec failed: {e}"); ExitCode::FAILURE }
            }
        }
        "write" => {
            let (Some(path), Some(text)) = (arg_opt(args, "--path"), arg_opt(args, "--text")) else {
                eprintln!("write needs --path and --text");
                return ExitCode::FAILURE;
            };
            match comp.write_file(&path, &text) {
                Ok(n) => { println!("wrote {n} bytes to {path}"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("write failed: {e}"); ExitCode::FAILURE }
            }
        }
        "read" => {
            let path = arg_opt(args, "--path").unwrap_or_default();
            match comp.read_file(&path) {
                Ok(t) => { print!("{t}"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("read failed: {e}"); ExitCode::FAILURE }
            }
        }
        "ls" => {
            let path = arg_opt(args, "--path").unwrap_or_else(|| "/".to_string());
            match comp.list_dir(&path) {
                Ok(v) => { for n in v { println!("{n}"); } ExitCode::SUCCESS }
                Err(e) => { eprintln!("ls failed: {e}"); ExitCode::FAILURE }
            }
        }
        "launch" => {
            let prog = arg_opt(args, "--program").unwrap_or_default();
            match comp.launch(&prog, &[]) {
                Ok(pid) => { println!("launched {prog} pid={pid}"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("launch failed: {e}"); ExitCode::FAILURE }
            }
        }
        "screenshot" => {
            let out = arg_opt(args, "--out").unwrap_or_else(|| "/var/minis/workspace/aios/desktop.png".to_string());
            match comp.screenshot(&out) {
                Ok(n) => { println!("captured {n} bytes -> {out}"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("screenshot failed: {e}"); ExitCode::FAILURE }
            }
        }
        "vnc" => {
            let port: u16 = arg_opt(args, "--port").and_then(|v| v.parse().ok()).unwrap_or(5900);
            match comp.vnc_alive(port) {
                Ok(b) => { println!("VNC live on :{port} ({b})"); ExitCode::SUCCESS }
                Err(e) => { eprintln!("VNC not available: {e}"); ExitCode::FAILURE }
            }
        }
        other => { eprintln!("computer: unknown action {other:?}"); ExitCode::FAILURE }
    }
}

fn eval_cmd(args: &[String]) -> ExitCode {
    let ckpt = match arg_opt(args, "--ckpt") {
        Some(v) => v,
        None => { eprintln!("eval: --ckpt FILE is required"); return ExitCode::FAILURE; }
    };
    let tok = match arg_opt(args, "--tokenizer") {
        Some(v) => v,
        None => { eprintln!("eval: --tokenizer FILE is required"); return ExitCode::FAILURE; }
    };
    let bench = arg_opt(args, "--benchmark").unwrap_or_else(|| "data/eval_benchmark.txt".to_string());
    let refs = arg_opt(args, "--references").unwrap_or_else(|| "data/eval_reference.txt".to_string());
    let max_new: usize = arg_opt(args, "--max-new").and_then(|v| v.parse().ok()).unwrap_or(64);
    let json = format!("{}.items.json", ckpt);
    let bm = match eval::load(&bench, &refs) {
        Ok(b) => b,
        Err(e) => { eprintln!("benchmark: {e}"); return ExitCode::FAILURE; }
    };
    let t0 = std::time::Instant::now();
    let scored = if ckpt.ends_with(".i8.bin") {
        eval::run_int8(&ckpt, &tok, &bm, max_new)
    } else {
        eval::run(&ckpt, &tok, &bm, max_new)
    };
    match scored {
        Ok(s) => {
            println!("checkpoint      {ckpt}");
            println!("questions       {}", s.total);
            println!("correct         {}", s.correct);
            println!("accuracy        {:.3}", s.accuracy());
            println!("empty outputs   {}", s.empty_outputs);
            println!("elapsed         {:.1}s", t0.elapsed().as_secs_f64());
            for it in &s.items {
                let mark = if it.correct { "PASS" } else { "fail" };
                let first = eval::first_answer_line(&it.output);
                let shown: String = first.chars().take(70).collect();
                println!("{mark} | {:<58} | ref {:<18} | got {:?}", trunc(&it.question, 58), trunc(&it.reference, 18), shown);
            }
            let items: Vec<String> = s.items.iter().map(|i| {
                format!("{{\"question\":{},\"reference\":{},\"output\":{},\"correct\":{}}}",
                    jstr(&i.question), jstr(&i.reference), jstr(&i.output), i.correct)
            }).collect();
            if let Err(e) = std::fs::write(&json, format!("{{\"checkpoint\":{},\"correct\":{},\"total\":{},\"items\":[{}]}}",
                    jstr(&ckpt), s.correct, s.total, items.join(","))) {
                eprintln!("warning: could not write {json}: {e}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("eval failed: {e}"); ExitCode::FAILURE }
    }
}

fn trunc(s: &str, n: usize) -> String {
    let t: String = s.chars().take(n).collect();
    if s.chars().count() > n { format!("{t}…") } else { t }
}

fn jstr(s: &str) -> String {
    format!("\"{}\"", openrouter::serde_jsonish::escape(s))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") { help(); return ExitCode::SUCCESS; }
    if args.iter().any(|a| a == "--version" || a == "-V") { println!("Don't Care AI {VERSION}"); return ExitCode::SUCCESS; }
    if args.len() > 1 && args[1] == "train" { return train_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "train2" { return train2_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "generate" { return generate_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "eval" { return eval_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "harvest" { return harvest_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "web" { return web_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "tool" { return tool_cmd(&args[2..]); }
    if args.len() > 1 && args[1] == "computer" { return computer_cmd(&args[2..]); }
    // An explicit --config path must exist; only the absent-flag case defaults.
    let path = match arg_opt(&args, "--config") {
        Some(p) => p,
        None => "config/default.toml".to_string(),
    };
    match config::load(&path) {
        Ok(c) => {
            println!("{} v{VERSION}", c.name);
            let m = &c.model;
            println!("config: {path}");
            println!("params: {}  ({:.2} MB at {})", m.param_count(), m.serialized_mb(), m.quantization);
            println!("target: {} MB -> {}", m.target_weight_size_mb,
                     if m.fits_target() { "fits" } else { "OVER BUDGET" });
            println!("arch:   {layers}L x {d}d x {heads}h/{kv}kv, ffn {ff}, ctx {ctx}, vocab {v}",
                     layers = m.num_layers, d = m.hidden_size, heads = m.num_heads, kv = m.num_kv_heads,
                     ff = m.ffn_hidden_size, ctx = m.context_length, v = m.vocab_size);
            println!("norm {}, act {}, pos {}, tied {}, quant {}",
                     m.norm, m.activation, m.positional_encoding,
                     m.tie_embeddings, m.quantization);
            core::orchestrator::status(&c);
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("Configuration error: {e}"); ExitCode::FAILURE }
    }
}
