use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use maki_config::providers::{Protocol, ProvidersConfig, resolve_api_key_env, resolve_base_url};
use maki_storage::id::SessionRef;
use reqwest::header::HeaderMap;
use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;

use crate::model::{Model, ModelFamily, ModelInfo};
use crate::provider::{BoxFuture, Provider};
use crate::spec::{AuthDoc, Build, CatalogDoc, GeneratedDocs, LoginConfig, Native, ProviderSpec};
use crate::types::dialect;
use crate::{AgentError, Message, ProviderEvent, RequestOptions, StreamResponse};

use super::openai_compat::{OpenAiCompatConfig, OpenAiCompatProvider};
use super::{KeyHeader, KeyPool, KeyRotation, ResolvedAuth, Timeouts};

pub(crate) const SLUG: &str = "nvidia";
const DISPLAY_NAME: &str = "NVIDIA NIM";
const ENV_VAR: &str = "NVIDIA_API_KEY";
const BASE_URL: &str = "https://integrate.api.nvidia.com/v1";
const DEFAULT_MODEL: &str = "nvidia/moonshotai/kimi-k3.1-pro";
const LOGIN_URL: &str = "https://build.nvidia.com";
const FEATURES: &str = "NVIDIA NIM OpenAI-compatible API with reasoning effort support";
const CONFIG_NOTE: &str = r#"Set `NVIDIA_API_KEY` or add the key to `providers.toml`:

```toml
[nvidia]
api_key = "YOUR_NVIDIA_API_KEY"
```

The default model is `moonshotai/kimi-k3.1-pro`. Override the endpoint with `NVIDIA_BASE_URL` or `base_url` in `providers.toml` when using a compatible NIM gateway."#;

static CONFIG: OpenAiCompatConfig = OpenAiCompatConfig {
    slug: Cow::Borrowed(SLUG),
    api_key_env: Cow::Borrowed(ENV_VAR),
    base_url: Cow::Borrowed(BASE_URL),
    max_tokens_field: Cow::Borrowed("max_tokens"),
    include_stream_usage: true,
    usage_cost: false,
    provider_name: Cow::Borrowed(DISPLAY_NAME),
};

pub(crate) const SPEC: ProviderSpec = ProviderSpec {
    slug: SLUG,
    display_name: DISPLAY_NAME,
    api_key_env: ENV_VAR,
    family: ModelFamily::Gpt,
    supports_thinking: true,
    supports_deferred_tools: false,
    sends_thinking: |_, choice| dialect::STANDARD.sends(choice),
    thinking_fields_fallback: |_| None,
    accepts_arbitrary_models: false,
    catalog_is_authoritative: false,
    fallback_max_output: Some(16_384),
    fallback_context_window: 131_072,
    models_toml: include_str!("../../models/nvidia.toml"),
    pricing_schedule: None,
    build: Build::Native(Native {
        new: create,
        with_auth: create_with_auth,
    }),
    aperture: None,
    login: Some(LoginConfig {
        protocol: Protocol::Openai,
        default_base_url: BASE_URL,
        default_model: DEFAULT_MODEL,
        plans: None,
        login_url: Some(LOGIN_URL),
        needs_url: false,
    }),
    docs: GeneratedDocs {
        api_urls: &[BASE_URL],
        features: Some(FEATURES),
        auth: AuthDoc::EnvVar,
        catalog: CatalogDoc::Table,
        trailing_notes: &[CONFIG_NOTE],
    },
};

inventory::submit!(SPEC.config_row());

fn create(timeouts: Timeouts) -> Result<Box<dyn Provider>, AgentError> {
    Ok(Box::new(Nvidia::new(timeouts)?))
}

fn create_with_auth(
    auth: Arc<Mutex<ResolvedAuth>>,
    timeouts: Timeouts,
    system_prefix: Option<String>,
) -> Box<dyn Provider> {
    Box::new(Nvidia::with_auth(auth, timeouts).with_system_prefix(system_prefix))
}

pub struct Nvidia {
    compat: OpenAiCompatProvider,
    auth: Arc<Mutex<ResolvedAuth>>,
    key_pool: Option<KeyPool>,
    system_prefix: Option<String>,
}

impl Nvidia {
    pub fn new(timeouts: Timeouts) -> Result<Self, AgentError> {
        let config = ProvidersConfig::load();
        let api_key_env = resolve_api_key_env(SLUG, config.get(SLUG));
        let key_pool = KeyPool::resolve(SLUG, &api_key_env)?;
        let auth = ResolvedAuth::bearer(SLUG, key_pool.current())?
            .with_base_url(resolve_base_url(SLUG, config.get(SLUG)));
        Ok(Self {
            compat: OpenAiCompatProvider::new(&CONFIG, timeouts),
            auth: Arc::new(Mutex::new(auth)),
            key_pool: Some(key_pool),
            system_prefix: None,
        })
    }

    fn with_auth(auth: Arc<Mutex<ResolvedAuth>>, timeouts: Timeouts) -> Self {
        Self {
            compat: OpenAiCompatProvider::new(&CONFIG, timeouts),
            auth,
            key_pool: None,
            system_prefix: None,
        }
    }

    fn with_system_prefix(mut self, prefix: Option<String>) -> Self {
        self.system_prefix = prefix;
        self
    }
}

impl Provider for Nvidia {
    fn stream_message<'a>(
        &'a self,
        model: &'a Model,
        messages: &'a [Message],
        system: &'a str,
        tools: &'a Value,
        event_tx: &'a UnboundedSender<ProviderEvent>,
        opts: RequestOptions,
        _session_id: Option<&'a SessionRef>,
    ) -> BoxFuture<'a, Result<StreamResponse, AgentError>> {
        Box::pin(async move {
            let auth = self.auth.lock().unwrap().clone();
            let mut buffer = String::new();
            let system = super::with_prefix(&self.system_prefix, system, &mut buffer);
            let mut body =
                self.compat
                    .build_body(model, messages, system, tools, opts.thinking, auth.top_p);
            if model.supports_thinking() {
                opts.thinking
                    .apply_reasoning_effort(&mut body, &dialect::STANDARD, model);
            }
            self.compat
                .do_stream(model, &HeaderMap::new(), &body, event_tx, &auth)
                .await
        })
    }

    fn list_models(&self) -> BoxFuture<'_, Result<Vec<ModelInfo>, AgentError>> {
        Box::pin(async move {
            let auth = self.auth.lock().unwrap().clone();
            self.compat.do_list_models(&auth).await
        })
    }

    fn keys(&self) -> Option<KeyRotation<'_>> {
        KeyRotation::over(&self.key_pool, &self.auth, KeyHeader::Bearer)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{Effort, ThinkingConfig};

    #[test]
    fn builds_nim_chat_completion_body() {
        let model = Model::from_spec(DEFAULT_MODEL).unwrap();
        let compat = OpenAiCompatProvider::new(&CONFIG, Timeouts::default());
        let mut body = compat.build_body(
            &model,
            &[],
            "",
            &json!([]),
            ThinkingConfig::Effort(Effort::Low),
            None,
        );
        ThinkingConfig::Effort(Effort::Low).apply_reasoning_effort(
            &mut body,
            &dialect::STANDARD,
            &model,
        );

        assert_eq!(body["model"], "moonshotai/kimi-k3.1-pro");
        assert_eq!(body["max_tokens"], 16_384);
        assert_eq!(body["reasoning_effort"], "low");
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_options"]["include_usage"], true);
    }
}
