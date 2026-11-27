//! Four [genai](https://github.com/jeremychone/rust-genai) tools on Datacircle's open API: find the best GTM APIs.
//!
//! We benchmark all the GTM APIs and we put the results on our website, <https://datacircle.dev>. The API needs no key
//! and no account: <https://api.datacircle.dev/v1> (its spec: <https://api.datacircle.dev/v1/openapi.json>).
//!
//! | Tool | Call | What it gives |
//! |---|---|---|
//! | `datacircle_list_apis` | `GET /apis` | every API on the sheet, its slug and its best plan |
//! | `datacircle_best_plans` | `GET /apis/{slug}/best` | an API's plans, best first |
//! | `datacircle_search_plans` | `GET /plans` | plans by API, provider or plan name, by score, name or price |
//! | `datacircle_provider` | `GET /providers/{slug}` | the APIs one provider sells and its rank on each |
//!
//! [`Datacircle::tools`] gives them for a [`ChatRequest`](genai::chat::ChatRequest)'s `with_tools`, on any of genai's
//! providers, and [`Datacircle::tool_responses`] answers the model's calls of them with the
//! [`ToolResponse`]s the next request carries. [`Datacircle::call`] answers one [`ToolCall`], and
//! [`Datacircle::call_fn`] runs one by its name and arguments, for a loop of the app's own.
//!
//! ```no_run
//! use genai::{Client, chat::ChatRequest};
//! use genai_datacircle::Datacircle;
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let client = Client::new()?;
//! let datacircle = Datacircle::new();
//! let mut request = ChatRequest::from_user("Which email finder API is the best?").with_tools(datacircle.tools());
//! loop {
//!     let response = client.exec_chat("gpt-5-mini", request.clone(), None).await?;
//!     let text = response.first_text().unwrap_or_default().to_owned();
//!     let answers = datacircle.tool_responses(response.tool_calls()).await;
//!     let Some(assistant) = response.into_assistant_message_for_tool_use() else {
//!         println!("{text}");
//!         break;
//!     };
//!     request = request.append_message(assistant).append_messages(answers);
//! }
//! # Ok(())
//! # }
//! ```

// The README's examples, compiled as doc tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

mod client;
mod error;
mod logic;
mod tools;

pub use client::BASE_URL;
pub use error::Error;
pub use logic::{BestPlansArgs, ListApisArgs, ProviderArgs, SearchPlansArgs};

use std::{sync::Arc, time::Duration};

use genai::chat::{Tool, ToolCall, ToolResponse};
use serde_json::Value;

/// The four tools' names, in the order the crate gives them.
pub const NAMES: [&str; 4] = [
    tools::LIST_APIS,
    tools::BEST_PLANS,
    tools::SEARCH_PLANS,
    tools::PROVIDER,
];

/// Datacircle's open API: its tools as genai takes them, and its calls as a model asks for them. Cheap to clone: its
/// clones share one HTTP client.
#[derive(Clone, Debug)]
pub struct Datacircle {
    client: Arc<client::Client>,
}

impl Default for Datacircle {
    fn default() -> Self {
        Self::new()
    }
}

impl Datacircle {
    /// Calls [`BASE_URL`], each call waiting 30 s at most.
    pub fn new() -> Self {
        Self::builder().build()
    }

    /// Sets where the tools call, and how long a call may take.
    pub fn builder() -> DatacircleBuilder {
        DatacircleBuilder::default()
    }

    /// The four tools for a request's `with_tools`, beside an app's own (`append_tool` adds them one by one).
    pub fn tools(&self) -> Vec<Tool> {
        tools::ABOUT
            .iter()
            .map(|(name, about)| {
                Tool::new(*name)
                    .with_description(*about)
                    .with_schema(tools::parameters(name))
            })
            .collect()
    }

    /// Whether a tool call's function is one of the four.
    pub fn handles(name: &str) -> bool {
        NAMES.contains(&name)
    }

    /// Answers one tool call: the [`ToolResponse`] that carries the answer's JSON back, or `{"error": ...}` saying
    /// what to send instead (an unknown tool, arguments no call takes, the API's refusal or no answer).
    pub async fn call(&self, call: &ToolCall) -> ToolResponse {
        ToolResponse::from_tool_call(call, self.call_fn(&call.fn_name, &call.fn_arguments).await)
    }

    /// The tool responses that answer the model's calls of the four, in their order, the calls run at once, each for a
    /// message of its own (`append_messages`: genai's Ollama adapter keeps only the last of a message's responses). A
    /// call of another tool is left to the app, which answers it with a response of its own.
    pub async fn tool_responses<'a>(&self, calls: impl IntoIterator<Item = &'a ToolCall>) -> Vec<ToolResponse> {
        let ours = calls.into_iter().filter(|call| Self::handles(&call.fn_name));
        futures_util::future::join_all(ours.map(|call| self.call(call))).await
    }

    /// Runs one call by its function's name and its arguments as the model wrote them: the text to send the model
    /// back, the answer's JSON or `{"error": ...}`.
    pub async fn call_fn(&self, name: &str, arguments: &Value) -> String {
        tools::output(tools::call(&self.client, name, arguments).await)
    }

    /// `datacircle_list_apis`: the APIs on the sheet, those whose name holds the most of `query`'s words first.
    pub async fn list_apis(&self, args: ListApisArgs) -> Result<Value, Error> {
        logic::list_apis(&self.client, args).await
    }

    /// `datacircle_best_plans`: an API's plans, best first.
    pub async fn best_plans(&self, args: BestPlansArgs) -> Result<Value, Error> {
        logic::best_plans(&self.client, args).await
    }

    /// `datacircle_search_plans`: the plans of every API or one, by provider or plan name.
    pub async fn search_plans(&self, args: SearchPlansArgs) -> Result<Value, Error> {
        logic::search_plans(&self.client, args).await
    }

    /// `datacircle_provider`: the APIs one provider sells and its rank on each, its best rank first.
    pub async fn provider(&self, args: ProviderArgs) -> Result<Value, Error> {
        logic::provider(&self.client, args).await
    }
}

/// Builds a [`Datacircle`]: where it calls and how long a call may take.
#[derive(Debug, Default)]
pub struct DatacircleBuilder {
    base_url: Option<String>,
    timeout: Option<Duration>,
    http: Option<reqwest::Client>,
}

impl DatacircleBuilder {
    /// The API's address, [`BASE_URL`] when left out.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// How long one call may take, 30 s when left out. A 429 is waited for once on top of it, as its Retry-After
    /// says, a minute at most.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// An HTTP client of the app's own (its proxy, its TLS): its own timeout then holds, [`Self::timeout`] none.
    pub fn http_client(mut self, http: reqwest::Client) -> Self {
        self.http = Some(http);
        self
    }

    /// The [`Datacircle`] these settings make.
    pub fn build(self) -> Datacircle {
        let base = self
            .base_url
            .unwrap_or_else(|| BASE_URL.to_owned())
            .trim_end_matches('/')
            .to_owned();
        let http = self.http.unwrap_or_else(|| {
            reqwest::Client::builder()
                .timeout(self.timeout.unwrap_or(Duration::from_secs(30)))
                .build()
                .unwrap_or_default()
        });
        Datacircle {
            client: Arc::new(client::Client::new(base, http)),
        }
    }
}
