//! The four tools: each one's name, description and JSON schema, and a call by name with the arguments a model wrote.

use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::{Error, client::Client, logic};

pub(crate) const LIST_APIS: &str = "datacircle_list_apis";
pub(crate) const BEST_PLANS: &str = "datacircle_best_plans";
pub(crate) const SEARCH_PLANS: &str = "datacircle_search_plans";
pub(crate) const PROVIDER: &str = "datacircle_provider";

/// Each tool's name and description, in the order the crate gives them.
pub(crate) const ABOUT: [(&str, &str); 4] = [
    (
        LIST_APIS,
        "Lists the GTM APIs on Datacircle's sheet (https://datacircle.dev), with each API's slug, how many plans and providers it has and its best plan. Call it for an API's slug you don't know: datacircle_best_plans takes a slug, like email-finder. A provider's plans are in datacircle_search_plans and datacircle_provider.",
    ),
    (
        BEST_PLANS,
        "Gives an API's plans best first by their score out of 100 on Datacircle's benchmark (https://datacircle.dev), each with its rank, provider, plan, $ per 1,000 calls and its page. It takes an API's slug, never a provider's: a provider's plans are in datacircle_search_plans. One provider may hold several of the best plans. perThousand is a plan's price of 1,000 items in dollars, pay the plan's whole price in its currency.",
    ),
    (
        SEARCH_PLANS,
        "Searches every plan on Datacircle's sheet (https://datacircle.dev), or one API's, by provider or plan name, sorted by score, provider or price. A provider's plans: its name as query, like bright data, and sort price for its cheapest. Gives how many were found and up to limit of them. perThousand is a plan's price of 1,000 items in dollars, pay the plan's whole price in its currency.",
    ),
    (
        PROVIDER,
        "Gives the APIs one provider sells and its rank on each on Datacircle's benchmark (https://datacircle.dev), with its best plan there, its best rank first. total counts the APIs it sells, ranked those where it has a rank (its place among the API's providers, 1 the best).",
    ),
];

fn text(about: &str) -> Value {
    json!({ "type": "string", "description": about })
}

fn count(low: i64, high: Option<i64>, default: i64, about: &str) -> Value {
    let mut field = json!({ "type": "integer", "minimum": low, "default": default, "description": about });
    if let Some(high) = high {
        field["maximum"] = json!(high);
    }
    field
}

fn object(properties: Value, required: &[&str]) -> Value {
    let mut schema = json!({ "type": "object", "properties": properties });
    if !required.is_empty() {
        schema["required"] = json!(required);
    }
    schema
}

/// A tool's arguments as a JSON schema.
pub(crate) fn parameters(name: &str) -> Value {
    match name {
        LIST_APIS => object(
            json!({
                "query": text("Words of the API's name or slug, like email or linkedin profile: the APIs that hold the most of them come first. The sheet's order when left out"),
                "limit": count(1, Some(200), 10, "How many APIs to give, 1 to 200. 10 when left out"),
            }),
            &[],
        ),
        BEST_PLANS => object(
            json!({
                "slug": text("The API's slug, like email-finder or linkedin-profile, as datacircle_list_apis gives it"),
                "limit": count(1, Some(50), 10, "How many plans to give, 1 to 50. 10 when left out"),
            }),
            &["slug"],
        ),
        SEARCH_PLANS => object(
            json!({
                "api": text("Only this API's plans: its name or slug, like email-finder. A provider's name goes in query, never here. Every API when left out"),
                "query": text("Words that must all appear in the provider's or plan's name, like bright data"),
                "sort": {
                    "type": "string",
                    "enum": ["score", "provider", "price"],
                    "default": "score",
                    "description": "score (best first, the default), provider (A to Z) or price ($ per 1,000, lowest first)",
                },
                "limit": count(1, Some(50), 10, "How many plans to give, 1 to 50. 10 when left out"),
                "offset": count(0, None, 0, "How many found plans to skip first. 0 when left out"),
            }),
            &[],
        ),
        _ => object(
            json!({
                "slug": text("The provider's slug, like bright-data, or its name, like Bright Data: the name is made a slug"),
                "limit": count(1, Some(200), 10, "How many of its APIs to give, its best rank first, 1 to 200. 10 when left out"),
            }),
            &["slug"],
        ),
    }
}

/// A model's arguments as one tool takes them: null, an empty text or an empty object is no argument, a JSON object
/// written as text (as genai keeps arguments it could not read) is read, anything else is told back as such.
fn args<T: DeserializeOwned + Default>(name: &str, arguments: &Value) -> Result<T, Error> {
    let not_an_object = || {
        Error::Advice(format!(
            "{name} takes its arguments as a JSON object, like {{\"limit\": 3}}"
        ))
    };
    let value = match arguments {
        Value::Null => return Ok(T::default()),
        Value::String(text) => match text.trim() {
            "" | "null" => return Ok(T::default()),
            text => serde_json::from_str::<Value>(text).map_err(|_| not_an_object())?,
        },
        other => other.clone(),
    };
    if !value.is_object() {
        return Err(not_an_object());
    }
    serde_json::from_value(value).map_err(|error| Error::Advice(format!("{name}: {error}")))
}

/// Runs the tool `name` with a model's arguments, a JSON object.
pub(crate) async fn call(client: &Client, name: &str, arguments: &Value) -> Result<Value, Error> {
    match name {
        LIST_APIS => logic::list_apis(client, args(name, arguments)?).await,
        BEST_PLANS => logic::best_plans(client, args(name, arguments)?).await,
        SEARCH_PLANS => logic::search_plans(client, args(name, arguments)?).await,
        PROVIDER => logic::provider(client, args(name, arguments)?).await,
        _ => Err(Error::Advice(format!(
            "No Datacircle tool is named {name:?}: its tools are {LIST_APIS}, {BEST_PLANS}, {SEARCH_PLANS} and {PROVIDER}"
        ))),
    }
}

/// What the model reads back: the answer's JSON, or `{"error": ...}` with what to send instead.
pub(crate) fn output(result: Result<Value, Error>) -> String {
    match result {
        Ok(answer) => answer.to_string(),
        Err(error) => json!({ "error": error.to_string() }).to_string(),
    }
}
