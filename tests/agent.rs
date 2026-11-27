//! genai's own Client, as an app uses it, with the four tools beside an app's own: a scripted model on 127.0.0.1 calls
//! all five in one turn through genai's OpenAI adapter (plain and streamed) and its Ollama adapter (plain and
//! streamed), and the test reads the results the app sent back. The tools call a stub of the API, or the API itself
//! with `DATACIRCLE_LIVE=1`.

mod common;

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use common::{Answer, Request, serve};
use futures::StreamExt;
use genai::{
    Client, ModelIden, ServiceTarget,
    adapter::AdapterKind,
    chat::{ChatMessage, ChatOptions, ChatRequest, ChatStreamEvent, Tool, ToolCall, ToolResponse},
    resolver::{AuthData, Endpoint, ServiceTargetResolver},
};
use genai_datacircle::Datacircle;
use serde_json::{Value, json};

/// The calls the scripted model makes in its first turn: an id, a tool, its arguments.
const SCRIPT: [(&str, &str, &str); 6] = [
    ("c1", "datacircle_list_apis", r#"{"query":"email finder","limit":2}"#),
    ("c2", "datacircle_best_plans", r#"{"slug":"email-finder","limit":2}"#),
    (
        "c3",
        "datacircle_search_plans",
        r#"{"query":"bright data","sort":"price","limit":2}"#,
    ),
    ("c4", "datacircle_provider", r#"{"slug":"Bright Data","limit":2}"#),
    ("c5", "datacircle_best_plans", r#"{"slug":"bright-data"}"#),
    ("c6", "get_weather", r#"{"city":"Paris"}"#),
];

/// What each result must hold, in the script's order.
const WANT: [&str; 6] = [
    r#""slug":"email-finder""#,
    r#""rank":1"#,
    r#""provider":"Bright Data""#,
    r#""about":"Bright Data has plans on"#,
    r#"{"error":"Bright Data is a provider, not an API"#,
    "sunny in Paris",
];

/// The app's own tool, beside the four.
fn weather() -> Tool {
    Tool::new("get_weather")
        .with_description("The weather in a city")
        .with_schema(json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}))
}

/// The app's own answer to its own tool.
fn weather_in(call: &ToolCall) -> ToolResponse {
    let city = call.fn_arguments["city"].as_str().unwrap_or("nowhere");
    ToolResponse::from_tool_call(call, format!("sunny in {city}"))
}

/// A request the scripted model got: the tools it was given, and the results it carried, in their order.
#[derive(Clone, Debug, Default)]
struct Seen {
    path: String,
    tools: Vec<String>,
    results: Vec<String>,
    /// The tool messages' call ids, where the adapter sends them (Ollama's sends none).
    ids: Vec<String>,
    stream: bool,
}

async fn scripted_model(seen: Arc<Mutex<Vec<Seen>>>) -> String {
    serve(move |request: Request| {
        let seen = Arc::clone(&seen);
        async move {
            let body = request.json();
            let ollama = match (request.method.as_str(), request.path()) {
                ("POST", "/v1/chat/completions") => false,
                ("POST", "/api/chat") => true,
                _ => return Answer::json(404, r#"{"error":{"message":"not scripted"}}"#),
            };
            let mut got = Seen {
                path: request.path().to_owned(),
                stream: body["stream"] == true,
                ..Seen::default()
            };
            for tool in body["tools"].as_array().into_iter().flatten() {
                got.tools.push(tool["function"]["name"].as_str().unwrap_or_default().to_owned());
            }
            for message in body["messages"].as_array().into_iter().flatten() {
                if message["role"] == "tool" {
                    got.results.push(message["content"].as_str().unwrap_or_default().to_owned());
                    if let Some(id) = message["tool_call_id"].as_str() {
                        got.ids.push(id.to_owned());
                    }
                }
            }
            let (first, stream) = (got.results.is_empty(), got.stream);
            seen.lock().unwrap().push(got);
            match (ollama, first, stream) {
                (false, true, false) => {
                    let calls: Vec<Value> = SCRIPT
                        .iter()
                        .map(|(id, name, args)| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}))
                        .collect();
                    completion(json!({"role": "assistant", "content": null, "tool_calls": calls}), "tool_calls")
                }
                (false, false, false) => completion(json!({"role": "assistant", "content": "DONE"}), "stop"),
                (false, true, true) => {
                    let mut chunks = vec![json!({"role": "assistant", "content": null})];
                    for (index, (id, name, args)) in SCRIPT.iter().enumerate() {
                        // Each call's name first, then its arguments in two pieces.
                        let half = args.len() / 2;
                        chunks.push(json!({"tool_calls": [{"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]}));
                        chunks.push(json!({"tool_calls": [{"index": index, "function": {"arguments": &args[..half]}}]}));
                        chunks.push(json!({"tool_calls": [{"index": index, "function": {"arguments": &args[half..]}}]}));
                    }
                    streamed(chunks, "tool_calls")
                }
                (false, false, true) => {
                    streamed(vec![json!({"role": "assistant", "content": "DO"}), json!({"content": "NE"})], "stop")
                }
                // Ollama's own API: arguments as JSON objects, no call ids, one JSON object a line when streamed.
                (true, true, _) => {
                    let calls: Vec<Value> = SCRIPT
                        .iter()
                        .map(|(_, name, args)| {
                            json!({"function": {"name": name, "arguments": serde_json::from_str::<Value>(args).unwrap()}})
                        })
                        .collect();
                    ollama_answer(json!({"role": "assistant", "content": "", "tool_calls": calls}), stream)
                }
                (true, false, _) => ollama_answer(json!({"role": "assistant", "content": "DONE"}), stream),
            }
        }
    })
    .await
}

fn completion(message: Value, finish: &str) -> Answer {
    Answer::json(
        200,
        json!({
            "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "scripted",
            "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": null}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })
        .to_string(),
    )
}

fn streamed(deltas: Vec<Value>, finish: &str) -> Answer {
    let chunk = |choices: Value| json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "scripted", "choices": choices});
    let mut body = String::new();
    for delta in deltas {
        body.push_str(&format!(
            "data: {}\n\n",
            chunk(json!([{"index": 0, "delta": delta, "finish_reason": null}]))
        ));
    }
    body.push_str(&format!(
        "data: {}\n\n",
        chunk(json!([{"index": 0, "delta": {}, "finish_reason": finish}]))
    ));
    let mut usage = chunk(json!([]));
    usage["usage"] = json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15});
    body.push_str(&format!("data: {usage}\n\ndata: [DONE]\n\n"));
    Answer {
        status: 200,
        headers: vec![("Content-Type".into(), "text/event-stream".into())],
        body: body.into_bytes(),
        delay: None,
    }
}

/// An answer of Ollama's /api/chat: one object, or streamed as the message's line then a done line.
fn ollama_answer(message: Value, stream: bool) -> Answer {
    let done = json!({"model": "scripted", "created_at": "2026-11-28T00:00:00Z", "done": true, "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 5});
    let mut whole = done.clone();
    whole["message"] = message.clone();
    if !stream {
        return Answer::json(200, whole.to_string());
    }
    let mut line = json!({"model": "scripted", "created_at": "2026-11-28T00:00:00Z", "done": false});
    line["message"] = message;
    let mut last = done;
    last["message"] = json!({"role": "assistant", "content": ""});
    Answer {
        status: 200,
        headers: vec![("Content-Type".into(), "application/x-ndjson".into())],
        body: format!("{line}\n{last}\n").into_bytes(),
        delay: None,
    }
}

/// genai's Client on the scripted model: `openai::...` through its OpenAI adapter, `ollama::...` its Ollama one.
fn client(base: &str) -> Client {
    let base = base.to_owned();
    let resolver = ServiceTargetResolver::from_resolver_fn(
        move |target: ServiceTarget| -> Result<ServiceTarget, genai::resolver::Error> {
            let ServiceTarget { model, .. } = target;
            let (endpoint, kind) = match model.adapter_kind {
                AdapterKind::Ollama => (format!("{base}/"), AdapterKind::Ollama),
                _ => (format!("{base}/v1/"), AdapterKind::OpenAI),
            };
            Ok(ServiceTarget {
                endpoint: Endpoint::from_owned(endpoint),
                auth: AuthData::from_single("scripted"),
                model: ModelIden::new(kind, model.model_name),
            })
        },
    );
    Client::builder()
        .with_service_target_resolver(resolver)
        .build()
        .expect("a genai Client")
}

fn tools(datacircle: &Datacircle) -> Vec<Tool> {
    let mut tools = datacircle.tools();
    tools.push(weather());
    tools
}

/// The README's loop, the app's own tool answered beside the four: the model's last text.
async fn run(client: &Client, model: &str, datacircle: &Datacircle) -> String {
    let mut request = ChatRequest::from_user("Which email finder API is the best?").with_tools(tools(datacircle));
    for _ in 0..3 {
        let response = client.exec_chat(model, request.clone(), None).await.expect("an answer");
        let text = response.first_text().unwrap_or_default().to_owned();
        let calls = response.tool_calls();
        let mut answers = datacircle.tool_responses(calls.iter().copied()).await;
        answers.extend(
            calls
                .iter()
                .filter(|call| !Datacircle::handles(&call.fn_name))
                .map(|call| weather_in(call)),
        );
        let Some(assistant) = response.into_assistant_message_for_tool_use() else {
            return text;
        };
        request = request.append_message(assistant).append_messages(answers);
    }
    panic!("the model kept calling tools");
}

/// The same loop streamed: the tool calls captured at the stream's end.
async fn run_streamed(client: &Client, model: &str, datacircle: &Datacircle) -> String {
    let options = ChatOptions::default()
        .with_capture_tool_calls(true)
        .with_capture_content(true);
    let mut request = ChatRequest::from_user("Which email finder API is the best?").with_tools(tools(datacircle));
    for _ in 0..3 {
        let mut stream = client
            .exec_chat_stream(model, request.clone(), Some(&options))
            .await
            .expect("a stream")
            .stream;
        let (mut text, mut end) = (String::new(), None);
        while let Some(event) = stream.next().await {
            match event.expect("an event") {
                ChatStreamEvent::Chunk(chunk) => text.push_str(&chunk.content),
                ChatStreamEvent::End(last) => end = Some(last),
                _ => {}
            }
        }
        let end = end.expect("the stream's end");
        let calls: Vec<ToolCall> = end
            .captured_tool_calls()
            .unwrap_or_default()
            .into_iter()
            .cloned()
            .collect();
        if calls.is_empty() {
            return text;
        }
        let mut answers = datacircle.tool_responses(&calls).await;
        answers.extend(
            calls
                .iter()
                .filter(|call| !Datacircle::handles(&call.fn_name))
                .map(weather_in),
        );
        let assistant = end
            .into_assistant_message_for_tool_use()
            .unwrap_or_else(|| ChatMessage::from(calls));
        request = request.append_message(assistant).append_messages(answers);
    }
    panic!("the model kept calling tools");
}

/// What the scripted model saw: two requests, all five tools in each, every call's result in the second.
fn check(seen: &[Seen], path: &str, stream: bool, ids: bool) {
    assert_eq!(seen.len(), 2, "{seen:?}");
    for request in seen {
        assert_eq!(request.path, path);
        assert_eq!(request.stream, stream);
        assert_eq!(
            request.tools,
            [
                "datacircle_list_apis",
                "datacircle_best_plans",
                "datacircle_search_plans",
                "datacircle_provider",
                "get_weather"
            ]
        );
    }
    assert!(seen[0].results.is_empty());
    let results = &seen[1].results;
    assert_eq!(
        results.len(),
        SCRIPT.len(),
        "each answer its own tool message: {results:?}"
    );
    let by_id: BTreeMap<&str, &str> = if ids {
        seen[1]
            .ids
            .iter()
            .map(String::as_str)
            .zip(results.iter().map(String::as_str))
            .collect()
    } else {
        SCRIPT
            .iter()
            .map(|(id, _, _)| *id)
            .zip(results.iter().map(String::as_str))
            .collect()
    };
    for ((id, name, _), want) in SCRIPT.iter().zip(WANT) {
        let result = by_id.get(id).unwrap_or_else(|| panic!("{id}: no result"));
        if std::env::var("DATACIRCLE_LIVE").as_deref() == Ok("1") && *id == "c2" {
            // The live API's ranks: its first plan's.
            assert!(result.contains(r#""rank":"#), "{name}: {result}");
            continue;
        }
        assert!(result.contains(want), "{id} {name}: {result}");
    }
}

async fn datacircle() -> Datacircle {
    if std::env::var("DATACIRCLE_LIVE").as_deref() == Ok("1") {
        return Datacircle::new();
    }
    let api = serve(|request: Request| async move {
        match request.path() {
            "/apis" => Answer::json(
                200,
                r#"[{"api":"Employee email","slug":"email-finder","plans":3,"providers":2,"best":{"provider":"A"}}]"#,
            ),
            "/apis/email-finder/best" => Answer::json(
                200,
                r#"{"api":"Employee email","slug":"email-finder","total":1,"plans":[{"provider":"A","rank":1,"score":70.5}]}"#,
            ),
            "/plans" => Answer::json(200, r#"{"total":1,"offset":0,"plans":[{"provider":"Bright Data","rank":2}]}"#),
            "/providers/bright-data" => Answer::json(
                200,
                r#"{"provider":"Bright Data","slug":"bright-data","apis":[{"api":"Employee email","slug":"email-finder","rank":4,"plans":[{"plan":"A","rank":4}]}]}"#,
            ),
            _ => Answer::json(404, r#"{"error":"no API has the slug bright-data"}"#),
        }
    })
    .await;
    Datacircle::builder().base_url(api).build()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn openai_adapter() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let client = client(&scripted_model(Arc::clone(&seen)).await);
    let datacircle = datacircle().await;
    assert_eq!(run(&client, "openai::scripted", &datacircle).await, "DONE");
    check(&seen.lock().unwrap(), "/v1/chat/completions", false, true);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn openai_adapter_streamed() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let client = client(&scripted_model(Arc::clone(&seen)).await);
    let datacircle = datacircle().await;
    assert_eq!(run_streamed(&client, "openai::scripted", &datacircle).await, "DONE");
    check(&seen.lock().unwrap(), "/v1/chat/completions", true, true);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ollama_adapter() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let client = client(&scripted_model(Arc::clone(&seen)).await);
    let datacircle = datacircle().await;
    assert_eq!(run(&client, "ollama::scripted", &datacircle).await, "DONE");
    check(&seen.lock().unwrap(), "/api/chat", false, false);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ollama_adapter_streamed() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let client = client(&scripted_model(Arc::clone(&seen)).await);
    let datacircle = datacircle().await;
    assert_eq!(run_streamed(&client, "ollama::scripted", &datacircle).await, "DONE");
    check(&seen.lock().unwrap(), "/api/chat", true, false);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_message_of_many_answers_on_ollama() {
    // Why the README sends each answer as a message of its own: genai's Ollama adapter keeps the last of a message's
    // tool responses.
    let seen = Arc::new(Mutex::new(Vec::new()));
    let client = client(&scripted_model(Arc::clone(&seen)).await);
    let datacircle = datacircle().await;
    let request = ChatRequest::from_user("Which email finder API is the best?").with_tools(tools(&datacircle));
    let response = client
        .exec_chat("ollama::scripted", request.clone(), None)
        .await
        .unwrap();
    let answers = datacircle.tool_responses(response.tool_calls()).await;
    assert_eq!(answers.len(), 5);
    let request = request
        .append_message(response.into_assistant_message_for_tool_use().unwrap())
        .append_message(answers);
    client.exec_chat("ollama::scripted", request, None).await.unwrap();
    assert_eq!(seen.lock().unwrap()[1].results.len(), 1);
}
