//! A model answers a question with the four tools, through genai's Client: each call it makes and its last text.
//!
//! `cargo run --example model -- <model> "<question>"`, like `qwen2.5:3b "Which email finder API is the best?"`.
//! `OLLAMA_ENDPOINT=http://127.0.0.1:11434/` points genai's Ollama adapter at another Ollama, `OPENAI_ENDPOINT` its
//! OpenAI adapter (an `openai::<model>`) at another server with the OpenAI API, like Ollama's `http://127.0.0.1:11434/v1/`.

use genai::{
    Client, ServiceTarget,
    adapter::AdapterKind,
    chat::ChatRequest,
    resolver::{Endpoint, ServiceTargetResolver},
};
use genai_datacircle::Datacircle;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model = args.next().ok_or("a model")?;
    let question = args.next().ok_or("a question")?;
    let mut client = Client::builder();
    let (ollama, openai) = (
        std::env::var("OLLAMA_ENDPOINT").ok(),
        std::env::var("OPENAI_ENDPOINT").ok(),
    );
    client = client.with_service_target_resolver(ServiceTargetResolver::from_resolver_fn(
        move |mut target: ServiceTarget| -> Result<ServiceTarget, genai::resolver::Error> {
            let endpoint = match target.model.adapter_kind {
                AdapterKind::Ollama => ollama.clone(),
                AdapterKind::OpenAI => openai.clone(),
                _ => None,
            };
            if let Some(endpoint) = endpoint {
                target.endpoint = Endpoint::from_owned(endpoint);
            }
            Ok(target)
        },
    ));
    let client = client.build()?;
    let datacircle = Datacircle::new();
    let mut request = ChatRequest::from_user(question).with_tools(datacircle.tools());
    for _ in 0..6 {
        let response = client.exec_chat(&model, request.clone(), None).await?;
        let text = response.first_text().unwrap_or_default().to_owned();
        for call in response.tool_calls() {
            println!("call: {} {}", call.fn_name, call.fn_arguments);
        }
        let answers = datacircle.tool_responses(response.tool_calls()).await;
        for answer in &answers {
            println!("answer: {}", answer.content.chars().take(300).collect::<String>());
        }
        let Some(assistant) = response.into_assistant_message_for_tool_use() else {
            println!("text: {text}");
            return Ok(());
        };
        request = request.append_message(assistant).append_messages(answers);
    }
    Err("the model kept calling tools".into())
}
