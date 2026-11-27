# Datacircle tools for genai

Find the best GTM APIs. We benchmark all the GTM APIs and we put the results on our website: https://datacircle.dev

This Rust crate gives [genai](https://github.com/jeremychone/rust-genai) four tools on Datacircle's open API, https://api.datacircle.dev/v1. They work with every provider genai supports. You need no key and no account.

| Tool | What the tool gives | Call |
| --- | --- | --- |
| `datacircle_list_apis` | Every GTM API on Datacircle, with the API's slug, number of plans, number of providers and best plan | `GET /apis` |
| `datacircle_best_plans` | One API's plans, sorted by score out of 100, best first. Each plan comes with a rank and a price per 1,000 calls | `GET /apis/{slug}/best` |
| `datacircle_search_plans` | Plans that match a provider or plan name, on all APIs or on one API. Sort by score, provider or price | `GET /plans` |
| `datacircle_provider` | The APIs a provider sells, and the provider's rank on each API | `GET /providers/{slug}` |

## Install

```sh
cargo add genai-datacircle --git https://github.com/waynehamadi/genai-datacircle --tag v0.1.0
```

It works with genai 0.7 and Rust 1.88 or later. The crate uses your app's own genai `Client` to call the model.

## Use

`tools` gives the four tools for a request's `with_tools`. `tool_responses` runs the model's calls of the four and gives the `ToolResponse`s that answer them:

```rust,no_run
use genai::{Client, chat::ChatRequest};
use genai_datacircle::Datacircle;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = Client::new()?; // OPENAI_API_KEY, or the key of the model's provider
    let datacircle = Datacircle::new();
    let mut request = ChatRequest::from_user("Which 3 providers are best for an email finder API?")
        .with_tools(datacircle.tools());
    loop {
        let response = client.exec_chat("gpt-5-mini", request.clone(), None).await?;
        let text = response.first_text().unwrap_or_default().to_owned();
        let answers = datacircle.tool_responses(response.tool_calls()).await;
        let Some(assistant) = response.into_assistant_message_for_tool_use() else {
            println!("{text}");
            break;
        };
        request = request.append_message(assistant).append_messages(answers);
    }
    Ok(())
}
```

`append_messages` sends each answer as its own tool message. Use it rather than `append_message(answers)`, because genai's Ollama adapter keeps only the last answer of a message.

Your own tools go beside the four: `datacircle.tools()` is a `Vec<Tool>` you can push your tools onto, or call `append_tool` on the request. `tool_responses` answers only the calls of the four, and `Datacircle::handles(&call.fn_name)` tells you whether a call is one of them, so you answer the others yourself and add your answers to the same `Vec`.

For a stream, set `ChatOptions::default().with_capture_tool_calls(true)`. At the stream's `End`, give `end.captured_tool_calls()` to `tool_responses` and add `end.into_assistant_message_for_tool_use()` to the request, then the answers.

Any model genai supports works the same way, like a local one on Ollama: `client.exec_chat("qwen2.5:3b", ...)`.

## Call a tool yourself

`call` answers one `ToolCall`. `call_fn` runs one call by its name and its arguments, and gives the text to send back. The typed calls give the JSON:

```rust,no_run
use genai_datacircle::{BestPlansArgs, Datacircle};
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), genai_datacircle::Error> {
    let datacircle = Datacircle::new();
    println!("{}", datacircle.call_fn("datacircle_best_plans", &json!({"slug": "email-finder", "limit": 3})).await);
    let plans = datacircle
        .best_plans(BestPlansArgs { slug: Some("email-finder".into()), limit: Some(3) })
        .await?;
    println!("{plans}");
    Ok(())
}
```

## What a tool gives

Each tool gives back a JSON object. Each plan comes with its rank, provider, plan, score, price per 1,000 (`perThousand`, in dollars) and its page on datacircle.dev. That page lists every field. A tool also takes an API's or a provider's name where it asks for a slug.

When the API gives no data, like for a slug it doesn't know, the model gets `{"error": "..."}` with the API's own words and what to send instead, so the model can call again. A network failure is given the same way. The typed calls give it as an `Error`, with `status()` and `is_retryable()`.

## Settings

```rust,no_run
use std::time::Duration;
use genai_datacircle::Datacircle;

let datacircle = Datacircle::builder()
    .timeout(Duration::from_secs(10)) // 30 s when left out
    .build();
```

`.http_client(...)` takes a `reqwest::Client` of your own (a proxy, your TLS). The crate's calls use rustls. The `native-tls` feature uses your system's TLS instead: `default-features = false, features = ["native-tls"]`.

## Network

Each tool call makes one HTTPS GET request to https://api.datacircle.dev/v1, or a few when `datacircle_search_plans` tries a name again another way, and nothing else. The request holds only the tool's own arguments: no key, no config, nothing from your chats. The API takes up to 60 calls a minute from one IP address. The tool waits once, for a minute at most, when the API asks the tool to wait. The crate stores nothing.

## Links

- Datacircle: https://datacircle.dev
- The API: https://datacircle.dev/api
- The API's spec: https://api.datacircle.dev/v1/openapi.json
- What each key means: https://datacircle.dev/fields

MIT license.
