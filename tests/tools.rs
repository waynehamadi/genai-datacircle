//! The four tools as genai takes them: their definitions as each adapter reads them, each call by name with a model's
//! arguments, and the tool responses that carry the answers back. On a stub of the API on 127.0.0.1: its answers, its
//! failures (404, 400, 429, 502, HTML, down, a timeout) and what the model reads of each. `DATACIRCLE_LIVE=1` calls the
//! API itself too.

mod common;

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use common::{Answer, Request, closed_address, serve};
use genai::chat::{ChatMessage, ChatRole, ContentPart, ToolCall};
use genai_datacircle::{BestPlansArgs, Datacircle, NAMES, ProviderArgs};
use serde_json::{Value, json};

async fn stub(paths: Arc<Mutex<Vec<String>>>) -> String {
    let tries = Arc::new(AtomicUsize::new(0));
    serve(move |request: Request| {
        let (paths, tries) = (Arc::clone(&paths), Arc::clone(&tries));
        async move {
            paths.lock().unwrap().push(request.target.clone());
            let api = request.query("api").unwrap_or_default();
            let query = request.query("query").unwrap_or_default();
            match request.path() {
                "/apis" => Answer::json(
                    200,
                    r#"[{"api":"Employee profile","slug":"linkedin-profile","plans":4,"sheetPage":"s","best":null},{"api":"Employee email","slug":"email-finder","plans":3,"providers":2,"best":{"provider":"A","plan":"P","score":70.5,"perThousand":1.5}}]"#,
                ),
                "/apis/email-finder/best" => Answer::json(
                    200,
                    r#"{"api":"Employee email","slug":"email-finder","sheetPage":"s","bestPage":null,"total":3,"plans":[{"provider":"A","rank":1,"score":70.5,"perThousand":1.5,"terms":"long","website":null}]}"#,
                ),
                "/plans" if ["Bright Data", "bright-data", "Email-finder", "employee email"].contains(&api.as_str()) => {
                    Answer::json(400, r#"{"error":"api must be one of: Employee email"}"#)
                }
                "/plans" if query.contains('-') => Answer::json(200, r#"{"total":0,"offset":0,"plans":[]}"#),
                "/plans" => Answer::json(
                    200,
                    r#"{"total":1,"offset":0,"plans":[{"provider":"Bright Data","rank":2,"pay":49.99,"page":"p"}]}"#,
                ),
                "/providers/bright-data" => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","slug":"bright-data","website":null,"apis":[{"api":"Employee profile","slug":"linkedin-profile","rank":null,"plans":[{"plan":"C"}]},{"api":"Employee email","slug":"email-finder","rank":4,"plans":[{"plan":"B","rank":9},{"plan":"A","rank":4,"score":60}]}]}"#,
                ),
                "/providers/down" => Answer::status(502),
                "/providers/html" => Answer::status(200).header("Content-Type", "text/html"),
                "/providers/slow" => Answer::json(200, "{}").after(Duration::from_secs(5)),
                "/providers/busy" => {
                    if tries.fetch_add(1, Ordering::SeqCst) % 2 == 0 {
                        Answer::json(429, r#"{"error":"too many calls"}"#).header("Retry-After", "1")
                    } else {
                        Answer::json(200, r#"{"provider":"Busy","apis":[]}"#)
                    }
                }
                "/providers/full" => Answer::json(429, r#"{"error":"60 calls a minute at most"}"#).header("Retry-After", "1"),
                path if path.starts_with("/apis/") => Answer::json(404, r#"{"error":"no API has the slug nope"}"#),
                _ => Answer::json(404, r#"{"error":"no provider has the slug nope"}"#),
            }
        }
    })
    .await
}

fn datacircle(base: &str) -> Datacircle {
    Datacircle::builder()
        .base_url(base)
        .timeout(Duration::from_secs(2))
        .build()
}

/// A model's arguments as genai gives them: their JSON, or the text it could not read as JSON.
fn arguments(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_owned()))
}

fn tool_call(id: &str, name: &str, text: &str) -> ToolCall {
    ToolCall {
        call_id: id.to_owned(),
        fn_name: name.to_owned(),
        fn_arguments: arguments(text),
        thought_signatures: None,
    }
}

/// A call's text as JSON.
async fn call(datacircle: &Datacircle, name: &str, arguments: &str) -> Value {
    let text = datacircle.call_fn(name, &self::arguments(arguments)).await;
    serde_json::from_str(&text).unwrap_or_else(|_| panic!("{name}: its text is JSON: {text}"))
}

/// The words of a call that gave no data.
async fn failure(datacircle: &Datacircle, name: &str, arguments: &str) -> String {
    let answer = call(datacircle, name, arguments).await;
    assert_eq!(answer.as_object().map(|object| object.len()), Some(1), "{answer}");
    answer["error"]
        .as_str()
        .unwrap_or_else(|| panic!("an error: {answer}"))
        .to_owned()
}

#[test]
fn definitions() {
    let tools = Datacircle::new().tools();
    assert_eq!(tools.len(), 4);
    for (tool, name) in tools.iter().zip(NAMES) {
        assert_eq!(tool.name.as_str(), name);
        assert!(
            tool.description.as_deref().unwrap().contains("https://datacircle.dev"),
            "{name}"
        );
        let schema = tool.schema.as_ref().unwrap();
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"].is_object());
        assert!(tool.strict.is_none(), "each provider's own default, not strict");
        assert!(tool.config.is_none() && tool.custom_format.is_none(), "a function tool");
        assert!(Datacircle::handles(name));
        // As genai serializes it for a request kept on disk: the name a bare string.
        assert_eq!(serde_json::to_value(tool).unwrap()["name"], name);
    }
    assert!(!Datacircle::handles("get_weather"));
    let required = |i: usize| tools[i].schema.as_ref().unwrap().get("required").cloned();
    assert_eq!(required(0), None);
    assert_eq!(required(1), Some(json!(["slug"])));
    assert_eq!(required(2), None);
    assert_eq!(required(3), Some(json!(["slug"])));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn calls() {
    let paths = Arc::new(Mutex::new(Vec::new()));
    let base = stub(Arc::clone(&paths)).await;
    let datacircle = datacircle(&base);

    let apis = call(&datacircle, "datacircle_list_apis", r#"{"query": "email"}"#).await;
    assert_eq!(apis["total"], 1);
    assert_eq!(apis["apis"][0]["slug"], "email-finder");
    let all = call(&datacircle, "datacircle_list_apis", "").await;
    assert_eq!(all["total"], 2, "no arguments at all, as some models send");
    assert!(all["apis"][0].get("best").is_none(), "a best of null left out");
    let none = call(&datacircle, "datacircle_list_apis", r#"{"query": "Bright Data"}"#).await;
    assert!(none["note"].as_str().unwrap().contains("datacircle_search_plans"));

    let best = call(
        &datacircle,
        "datacircle_best_plans",
        r#"{"slug": "Email Finder", "limit": "2"}"#,
    )
    .await;
    assert_eq!(best["plans"][0]["provider"], "A");
    assert!(
        best["plans"][0].get("terms").is_none(),
        "only the keys that choose a plan"
    );
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/apis/email-finder/best?limit=2")
    );

    let named = call(&datacircle, "datacircle_search_plans", r#"{"api": "Bright Data"}"#).await;
    assert!(named["note"].as_str().unwrap().contains("No API is named"));
    let cased = call(
        &datacircle,
        "datacircle_search_plans",
        r#"{"api": "Email-finder", "sort": "price"}"#,
    )
    .await;
    assert_eq!(cased["total"], 1);
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/plans?api=email-finder&sort=price")
    );
    let slug = call(
        &datacircle,
        "datacircle_search_plans",
        r#"{"query": "bright-data", "limit": null}"#,
    )
    .await;
    assert_eq!(slug["plans"][0]["provider"], "Bright Data");
    assert!(
        slug["note"]
            .as_str()
            .unwrap()
            .contains(r#"whose name holds "bright data""#)
    );
    assert_eq!(
        failure(
            &datacircle,
            "datacircle_search_plans",
            r#"{"api": "Bright Data", "query": "growth"}"#
        )
        .await,
        r#"No API is named "Bright Data". datacircle_list_apis gives every API's name and slug."#
    );

    let provider = call(&datacircle, "datacircle_provider", r#"{"slug": "Bright Data"}"#).await;
    assert_eq!(provider["apis"][0]["api"], "Employee email", "its best rank first");
    assert_eq!(provider["apis"][0]["best"]["plan"], "A");
    assert_eq!(provider["ranked"], 1);
    assert!(
        provider["about"]
            .as_str()
            .unwrap()
            .starts_with("Bright Data has plans on 2 APIs")
    );

    // The typed calls give the same.
    let typed = datacircle
        .provider(ProviderArgs {
            slug: Some("bright-data".into()),
            limit: None,
        })
        .await
        .unwrap();
    assert_eq!(typed, provider);

    // Failures, as the model reads them.
    let unknown = failure(&datacircle, "datacircle_best_plans", r#"{"slug": "nope"}"#).await;
    assert!(
        unknown.starts_with("no API has the slug nope. datacircle_list_apis gives every API's slug."),
        "{unknown}"
    );
    assert_eq!(
        failure(&datacircle, "datacircle_best_plans", r#"{"slug": "Bright Data"}"#).await,
        "Bright Data is a provider, not an API: datacircle_provider with slug bright-data gives the APIs it sells, \
         datacircle_search_plans with its name as query its plans"
    );
    assert!(
        failure(&datacircle, "datacircle_best_plans", "{}")
            .await
            .starts_with("Give an API's slug")
    );
    assert!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "  "}"#)
            .await
            .starts_with("Give a provider's slug")
    );
    let unknown = failure(&datacircle, "datacircle_provider", r#"{"slug": "nope"}"#).await;
    assert!(unknown.ends_with("datacircle_search_plans with words of its name as query gives each plan's provider."));
    assert_eq!(
        failure(&datacircle, "datacircle_search_plans", r#"{"limit": [1]}"#).await,
        "datacircle_search_plans: a whole number"
    );
    for bad in ["[1]", "not json", r#""text""#] {
        assert_eq!(
            failure(&datacircle, "datacircle_list_apis", bad).await,
            r#"datacircle_list_apis takes its arguments as a JSON object, like {"limit": 3}"#
        );
    }
    assert!(
        failure(&datacircle, "get_weather", "{}")
            .await
            .starts_with(r#"No Datacircle tool is named "get_weather""#)
    );
    assert_eq!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "down"}"#).await,
        "Datacircle's API answered 502: try again later"
    );
    assert!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "html"}"#)
            .await
            .starts_with("Datacircle's API answered no JSON")
    );
    let started = Instant::now();
    assert_eq!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "slow"}"#).await,
        "Datacircle's API did not answer in time: try again later"
    );
    assert!(started.elapsed() < Duration::from_secs(4));
    // One 429 waited for, as its Retry-After says; a second one given to the model.
    let started = Instant::now();
    assert_eq!(
        call(&datacircle, "datacircle_provider", r#"{"slug": "busy"}"#).await["provider"],
        "Busy"
    );
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert_eq!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "full"}"#).await,
        "60 calls a minute at most"
    );
    let error = datacircle
        .provider(ProviderArgs {
            slug: Some("full".into()),
            limit: None,
        })
        .await
        .unwrap_err();
    assert_eq!(error.status(), Some(429));
    assert!(error.is_retryable());

    let down = Datacircle::builder().base_url(closed_address().await).build();
    assert!(
        failure(&down, "datacircle_list_apis", "{}")
            .await
            .starts_with("Datacircle's API could not be reached")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn answers_carried_back() {
    let base = stub(Arc::new(Mutex::new(Vec::new()))).await;
    let datacircle = datacircle(&base);

    // A response's tool calls, as genai's adapters give them: two of ours, one of the app's, and arguments genai
    // could not read as JSON.
    let calls = vec![
        tool_call("a", "datacircle_best_plans", r#"{"slug":"email-finder"}"#),
        tool_call("b", "get_weather", "{}"),
        tool_call("c", "datacircle_provider", r#"{"slug":"nope"}"#),
        tool_call("d", "datacircle_list_apis", r#"{"query": "email""#),
    ];
    let answers = datacircle.tool_responses(&calls).await;
    assert_eq!(answers.len(), 3, "the app's own call left to it");
    assert_eq!(answers[0].call_id, "a");
    assert_eq!(
        answers[0].fn_name.as_deref(),
        Some("datacircle_best_plans"),
        "Gemini's functionResponse name"
    );
    assert!(answers[0].content.contains(r#""provider":"A""#));
    assert_eq!(answers[1].call_id, "c");
    assert!(
        answers[1]
            .content
            .starts_with(r#"{"error":"no provider has the slug nope"#)
    );
    assert_eq!(answers[2].call_id, "d");
    assert!(answers[2].content.contains("takes its arguments as a JSON object"));

    // The same from the references a ChatResponse's tool_calls() gives.
    let borrowed: Vec<&ToolCall> = calls.iter().collect();
    assert_eq!(datacircle.tool_responses(borrowed).await.len(), 3);

    // One call answered, whatever its tool.
    let other = datacircle.call(&calls[1]).await;
    assert_eq!(other.call_id, "b");
    assert!(other.content.contains(r#"No Datacircle tool is named \"get_weather\""#));

    // Each answer a tool message of its own.
    let messages: Vec<ChatMessage> = answers.into_iter().map(ChatMessage::from).collect();
    assert!(messages.iter().all(|message| message.role == ChatRole::Tool));
    let parts: Vec<&ContentPart> = messages.iter().flat_map(|message| message.content.parts()).collect();
    assert_eq!(parts.len(), 3);
    assert!(matches!(parts[0], ContentPart::ToolResponse(response) if response.call_id == "a"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live() {
    if std::env::var("DATACIRCLE_LIVE").as_deref() != Ok("1") {
        return;
    }
    let datacircle = Datacircle::new();
    let apis = call(
        &datacircle,
        "datacircle_list_apis",
        r#"{"query": "email finder", "limit": 3}"#,
    )
    .await;
    assert!(apis["total"].as_u64().unwrap() >= 1, "{apis}");
    let slug = apis["apis"][0]["slug"].as_str().unwrap().to_owned();
    let best = datacircle
        .best_plans(BestPlansArgs {
            slug: Some(slug.clone()),
            limit: Some(3),
        })
        .await
        .unwrap();
    assert_eq!(best["slug"], slug.as_str());
    assert!(best["plans"][0]["perThousand"].is_number(), "{best}");
    let plans = call(
        &datacircle,
        "datacircle_search_plans",
        r#"{"query": "bright data", "sort": "price", "limit": 3}"#,
    )
    .await;
    assert!(
        plans["plans"]
            .as_array()
            .unwrap()
            .iter()
            .all(|plan| plan["provider"] == "Bright Data"),
        "{plans}"
    );
    let provider = call(
        &datacircle,
        "datacircle_provider",
        r#"{"slug": "Bright Data", "limit": 3}"#,
    )
    .await;
    assert!(
        provider["about"]
            .as_str()
            .unwrap()
            .starts_with("Bright Data has plans on"),
        "{provider}"
    );
    let wrong = failure(&datacircle, "datacircle_best_plans", r#"{"slug": "bright data"}"#).await;
    assert!(wrong.starts_with("Bright Data is a provider, not an API"), "{wrong}");
    let unknown = failure(&datacircle, "datacircle_best_plans", r#"{"slug": "no-such-api"}"#).await;
    assert!(unknown.starts_with("no API has the slug no-such-api"), "{unknown}");
    println!(
        "live: {slug} best {} at ${}",
        best["plans"][0]["provider"], best["plans"][0]["perThousand"]
    );
}
