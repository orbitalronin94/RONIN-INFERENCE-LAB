//! Text-only renderer for the embedded Qwen3.5 GGUF chat template.
//!
//! This intentionally implements a strict subset: system/user/assistant text
//! messages and generation prompts. Tool calls, tool responses, image/video
//! payloads and arbitrary Jinja execution are rejected/not represented here.

use crate::tokenizer::TokenizerMetadata;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

impl ChatRole {
    fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    pub fn new(role: ChatRole, content: impl Into<String>) -> Self {
        Self { role, content: content.into(), reasoning_content: None }
    }

    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning_content = Some(reasoning.into());
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChatTemplateOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: bool,
}

impl Default for ChatTemplateOptions {
    fn default() -> Self {
        Self { add_generation_prompt: true, enable_thinking: true }
    }
}

#[derive(Debug)]
pub struct Qwen35ChatTemplate;

impl Qwen35ChatTemplate {
    /// Refuse templates that do not contain the structural features of the
    /// audited Qwen3.5 template; this is not a general Jinja interpreter.
    pub fn from_metadata(metadata: &TokenizerMetadata) -> Result<Self, String> {
        let template = &metadata.chat_template;
        for marker in [
            "{%- macro render_content",
            "No user query found in messages.",
            "message.reasoning_content",
            "add_generation_prompt",
            "enable_thinking",
            "<|im_start|>",
            "<|im_end|>",
        ] {
            if !template.contains(marker) {
                return Err(format!("GGUF chat template is not the supported Qwen3.5 contract: missing {marker:?}"));
            }
        }
        Ok(Self)
    }

    pub fn render(
        &self,
        messages: &[ChatMessage],
        options: ChatTemplateOptions,
    ) -> Result<String, String> {
        if messages.is_empty() {
            return Err("Qwen3.5 chat template requires at least one message".into());
        }
        if messages.iter().enumerate().any(|(index, message)| {
            message.role == ChatRole::System && index != 0
        }) {
            return Err("Qwen3.5 chat template requires the system message to be first".into());
        }
        let last_query_index = messages.iter().rposition(|message| message.role == ChatRole::User)
            .ok_or_else(|| "No user query found in messages.".to_owned())?;

        let mut output = String::new();
        for (index, message) in messages.iter().enumerate() {
            let content = message.content.trim();
            match message.role {
                ChatRole::System => {
                    output.push_str("<|im_start|>system\n");
                    output.push_str(content);
                    output.push_str("<|im_end|>\n");
                }
                ChatRole::User => {
                    output.push_str("<|im_start|>");
                    output.push_str(message.role.as_str());
                    output.push('\n');
                    output.push_str(content);
                    output.push_str("<|im_end|>\n");
                }
                ChatRole::Assistant => {
                    let (reasoning, visible_content) = split_reasoning(message);
                    if index > last_query_index {
                        output.push_str("<|im_start|>assistant\n<think>\n");
                        output.push_str(reasoning.trim());
                        output.push_str("\n</think>\n\n");
                        output.push_str(visible_content);
                    } else {
                        output.push_str("<|im_start|>assistant\n");
                        output.push_str(visible_content);
                    }
                    output.push_str("<|im_end|>\n");
                }
            }
        }

        if options.add_generation_prompt {
            output.push_str("<|im_start|>assistant\n");
            if options.enable_thinking {
                output.push_str("<think>\n");
            } else {
                output.push_str("<think>\n\n</think>\n\n");
            }
        }
        Ok(output)
    }
}

fn split_reasoning(message: &ChatMessage) -> (String, String) {
    if let Some(reasoning) = message.reasoning_content.as_deref() {
        return (reasoning.to_owned(), message.content.trim().to_owned());
    }
    if let Some(end) = message.content.find("</think>") {
        let before = &message.content[..end];
        let reasoning = before
            .split("<think>")
            .last()
            .unwrap_or(before)
            .trim_matches(['\r', '\n'])
            .trim();
        let after = &message.content[end + "</think>".len()..];
        return (Box::leak(reasoning.to_owned().into_boxed_str()), after.trim_start_matches(['\r', '\n']).to_owned());
    }
    (String::new(), message.content.trim().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::TokenizerMetadata;

    fn template() -> Qwen35ChatTemplate {
        let metadata = TokenizerMetadata {
            model: "gpt2".into(),
            pre: "qwen35".into(),
            tokens: vec!["a".into()],
            merges: vec![],
            token_types: vec![1],
            bos_token_id: None,
            eos_token_id: 0,
            padding_token_id: None,
            add_bos_token: false,
            add_eos_token: false,
            chat_template: "{%- macro render_content %} No user query found in messages. message.reasoning_content add_generation_prompt enable_thinking <|im_start|> <|im_end|>".into(),
        };
        Qwen35ChatTemplate::from_metadata(&metadata).unwrap()
    }

    #[test]
    fn renders_system_user_and_generation_prompt_exactly() {
        let messages = [
            ChatMessage::new(ChatRole::System, "  You are helpful. \n"),
            ChatMessage::new(ChatRole::User, "\nHello Ronin.  "),
        ];
        let rendered = template().render(&messages, ChatTemplateOptions::default()).unwrap();
        assert_eq!(rendered, "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHello Ronin.<|im_end|>\n<|im_start|>assistant\n<think>\n");
    }

    #[test]
    fn wraps_reasoning_only_after_the_latest_user_query() {
        let messages = [
            ChatMessage::new(ChatRole::User, "First"),
            ChatMessage::new(ChatRole::Assistant, "Earlier answer"),
            ChatMessage::new(ChatRole::User, "Second"),
            ChatMessage::new(ChatRole::Assistant, "Reason\n</think>\nVisible"),
        ];
        let rendered = template().render(&messages, ChatTemplateOptions { add_generation_prompt: false, enable_thinking: true }).unwrap();
        assert_eq!(rendered, "<|im_start|>user\nFirst<|im_end|>\n<|im_start|>assistant\nEarlier answer<|im_end|>\n<|im_start|>user\nSecond<|im_end|>\n<|im_start|>assistant\n<think>\nReason\n</think>\n\nVisible<|im_end|>\n");
    }

    #[test]
    fn supports_explicit_reasoning_content_and_disabled_thinking() {
        let messages = [
            ChatMessage::new(ChatRole::User, "Question"),
            ChatMessage::new(ChatRole::Assistant, "Answer").with_reasoning("  hidden rationale  "),
        ];
        let rendered = template().render(&messages, ChatTemplateOptions { add_generation_prompt: true, enable_thinking: false }).unwrap();
        assert!(rendered.contains("<think>\nhidden rationale\n</think>\n\nAnswer<|im_end|>\n"));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn rejects_missing_user_and_late_system_messages() {
        assert!(template().render(&[ChatMessage::new(ChatRole::Assistant, "x")], ChatTemplateOptions::default()).unwrap_err().contains("No user query"));
        let messages = [
            ChatMessage::new(ChatRole::User, "x"),
            ChatMessage::new(ChatRole::System, "late"),
        ];
        assert!(template().render(&messages, ChatTemplateOptions::default()).unwrap_err().contains("system message"));
    }

    #[test]
    fn rejects_unrecognized_template_contract() {
        let mut metadata = TokenizerMetadata {
            model: "gpt2".into(), pre: "qwen35".into(), tokens: vec!["a".into()],
            merges: vec![], token_types: vec![1], bos_token_id: None, eos_token_id: 0,
            padding_token_id: None, add_bos_token: false, add_eos_token: false,
            chat_template: "generic template".into(),
        };
        assert!(Qwen35ChatTemplate::from_metadata(&metadata).unwrap_err().contains("Qwen3.5"));
        metadata.chat_template = "{%- macro render_content %} No user query found in messages. message.reasoning_content add_generation_prompt enable_thinking <|im_start|> <|im_end|>".into();
        assert!(Qwen35ChatTemplate::from_metadata(&metadata).is_ok());
    }
}
