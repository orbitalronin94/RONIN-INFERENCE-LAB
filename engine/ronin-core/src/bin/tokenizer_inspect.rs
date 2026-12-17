use ronin_core::gguf::{MappedFile, ReadOptions};
use ronin_core::tokenizer::{Qwen35Tokenizer, TokenizerMetadata};
use std::env;
use std::process::ExitCode;

fn inspect(path: &str) -> Result<(), String> {
    let mapping = MappedFile::open(path).map_err(|e| e.to_string())?;
    let gguf = ronin_core::gguf::parse(mapping.as_bytes(), ReadOptions::default())
        .map_err(|e| e.to_string())?;
    let tokenizer = TokenizerMetadata::from_gguf(&gguf)?;
    let executable = Qwen35Tokenizer::from_metadata(tokenizer.clone())?;
    let smoke_ids = executable.encode("Ronin Qwen35 tokenizer smoke test. 123\\n", false)?;
    if smoke_ids.is_empty() { return Err("executable tokenizer returned no tokens for non-empty input".into()); }

    println!("tokenizer_model={}", tokenizer.model);
    println!("tokenizer_pre={}", tokenizer.pre);
    println!("vocab_size={}", tokenizer.vocab_size());
    println!("merge_count={}", tokenizer.merges.len());
    println!("bos_token_id={:?}", tokenizer.bos_token_id);
    println!("eos_token_id={}", tokenizer.eos_token_id);
    println!("padding_token_id={:?}", tokenizer.padding_token_id);
    println!("add_bos_token={}", tokenizer.add_bos_token);
    println!("add_eos_token={}", tokenizer.add_eos_token);
    println!("chat_template_bytes={}", tokenizer.chat_template.len());
    println!("executable_tokenizer=PASS");
    println!("smoke_token_count={}", smoke_ids.len());
    println!("status=PASS");
    Ok(())
}

fn main() -> ExitCode {
    let mut args = env::args();
    let program = args.next().unwrap_or_else(|| "ronin-tokenizer-inspect".into());
    let Some(path) = args.next() else {
        eprintln!("usage: {program} MODEL.gguf");
        return ExitCode::from(64);
    };
    if args.next().is_some() {
        eprintln!("usage: {program} MODEL.gguf");
        return ExitCode::from(64);
    }
    match inspect(&path) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("tokenizer metadata audit failed: {error}");
            ExitCode::FAILURE
        }
    }
}
