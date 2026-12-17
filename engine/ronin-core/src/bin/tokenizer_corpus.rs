use ronin_core::gguf::{MappedFile, ReadOptions};
use ronin_core::tokenizer::{Qwen35Tokenizer, TokenizerMetadata};
use std::env;
use std::process::ExitCode;

const CORPUS: [&str; 12] = [
    "Hello, world!",
    "¿Qué tal? Español: acción, pingüino, niño.",
    "Qwen3.5 uses 4B parameters; version 2026-12-17.",
    "line one\nline two\t  trailing  ",
    "你好，世界！",
    "こんにちは、世界！",
    "Cafe\u{301} and café",
    "emoji 🧪🚀 — symbols <> {} []",
    "don't we're I'LL",
    "1234567890 00042",
    "<|im_start|>assistant\n<think>\nReady.",
    "Mix: ñ, e\u{301}, 漢字, 42, tabs\tand spaces.",
];

fn run(path: &str) -> Result<(), String> {
    let mapping = MappedFile::open(path).map_err(|error| error.to_string())?;
    let gguf = ronin_core::gguf::parse(mapping.as_bytes(), ReadOptions::default())
        .map_err(|error| error.to_string())?;
    let metadata = TokenizerMetadata::from_gguf(&gguf)?;
    let tokenizer = Qwen35Tokenizer::from_metadata(metadata)?;
    for (index, text) in CORPUS.iter().enumerate() {
        let ids = tokenizer.encode_with_options(text, false, true)?;
        let rendered = ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
        println!("case{index}={rendered}");
    }
    Ok(())
}

fn main() -> ExitCode {
    let Some(path) = env::args().nth(1) else {
        eprintln!("usage: tokenizer_corpus MODEL.gguf");
        return ExitCode::from(64);
    };
    match run(&path) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("tokenizer corpus failed: {error}");
            ExitCode::FAILURE
        }
    }
}
