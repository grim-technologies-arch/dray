use super::claude_code::commands::{first_sentence, SlashCommand};
use super::codex::rpc::RpcClient;
use super::opencode::parser::AvailableCommand;
use super::{Harness, ProbeCache};
use crate::events::ApprovalPolicy;
use crate::models::{Model, ModelId};
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use std::process::Stdio;
use std::sync::LazyLock;
use std::time::Duration;

static MODELS: LazyLock<ProbeCache<Vec<Model>>> = LazyLock::new(|| ProbeCache::new(Duration::from_secs(60)));
static COMMANDS: LazyLock<ProbeCache<Vec<SlashCommand>>> = LazyLock::new(|| ProbeCache::new(Duration::MAX));

/// The model variants Antigravity makes available to the current account.
pub async fn models() -> Vec<Model> {
    MODELS.get_or_probe("", probe_models).await.unwrap_or_default()
}

/// Lets the CLI name a model that appeared after the cached list was read.
pub async fn find_model(id: &ModelId) -> Option<Model> {
    if id.is_unset() {
        return None;
    }
    Some(models().await.into_iter().find(|model| &model.id == id).unwrap_or_else(|| model(id.as_str(), id.as_str())))
}

/// Forces the next list to reflect changes in the Google account.
pub fn forget_models() {
    MODELS.forget();
}

async fn probe_models() -> Result<Vec<Model>> {
    let bin = crate::binpath::agent_binary(Harness::Antigravity).await;
    let result = tokio::time::timeout(
        Duration::from_secs(10),
        crate::binpath::command(&bin).arg("models").stdin(Stdio::null()).kill_on_drop(true).output(),
    )
    .await??;
    ensure!(result.status.success(), "agy models failed");
    Ok(parse_models(&String::from_utf8_lossy(&result.stdout)))
}

fn parse_models(output: &str) -> Vec<Model> {
    output
        .lines()
        .filter_map(|line| line.trim().split_once('\t'))
        .filter(|(id, label)| !id.contains(char::is_whitespace) && !label.trim().is_empty())
        .map(|(id, label)| model(id, label.trim()))
        .collect()
}

fn model(id: &str, label: &str) -> Model {
    Model {
        id: ModelId::new(id),
        label: label.into(),
        efforts: Vec::new(),
        default_effort: None,
        arg: id.into(),
        provider: String::new(),
        accepts_images: true,
        secondary: false,
        supports_fast: false,
    }
}

/// Exposes the commands the CLI advertises for this workspace.
pub fn commands(cwd: &str) -> Vec<SlashCommand> {
    COMMANDS.peek(cwd).unwrap_or_default()
}

/// Keeps the CLI's published commands available after the first turn.
pub fn remember_commands(cwd: &str, published: Vec<AvailableCommand>) {
    COMMANDS.insert(
        cwd,
        published
            .into_iter()
            .map(|command| SlashCommand {
                description: first_sentence(&command.description),
                argument_hint: String::new(),
                aliases: Vec::new(),
                name: command.name,
            })
            .collect(),
    );
}

/// Adapts Antigravity's tool fields to the transcript's existing display fields.
pub(crate) fn normalize_tool_input(input: &mut Value) {
    if let Some(map) = input.as_object_mut() {
        for (source, field) in [("Path", "file_path"), ("CommandLine", "command")] {
            if let Some(value) = map.get(source).cloned() {
                map.entry(field).or_insert(value);
            }
        }
    }
}

/// Appends Dray's session instructions through Antigravity's ACP extension.
pub async fn session_meta(session_id: &str, cwd: &str) -> Value {
    let rules = crate::bots::system_prompt(
        "Follow the user's instructions and use Dray's tools when the user asks you to work with other sessions.",
        session_id,
        cwd,
        Harness::Antigravity,
    )
    .await;
    json!({"antigravity": {"systemPrompt": {"append": rules}}})
}

/// Selects the complete model variant, including its reasoning level.
pub async fn set_model(client: &RpcClient, session: &str, model: &Model) -> Result<()> {
    client.request("session/set_model", json!({"sessionId": session, "modelId": model.arg})).await?;
    Ok(())
}

/// Uses the ACP execution modes offered by Antigravity.
pub async fn set_mode(client: &RpcClient, session: &str, mode: ApprovalPolicy) -> Result<()> {
    let mode_id = match mode {
        ApprovalPolicy::Auto => "accept-edits",
        ApprovalPolicy::Plan => "plan",
        _ => "default",
    };
    client.request("session/set_mode", json!({"sessionId": session, "modeId": mode_id})).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_agy_model_variants_and_ignores_status_lines() {
        let models = parse_models("Fetching available models...\r\ngemini-4-hydrogen-low\tGemini 4 Hydrogen (Low)\r\n");
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].arg, "gemini-4-hydrogen-low");
        assert_eq!(models[0].label, "Gemini 4 Hydrogen (Low)");
    }
}
