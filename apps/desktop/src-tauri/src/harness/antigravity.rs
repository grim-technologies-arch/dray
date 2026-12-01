use super::claude_code::commands::{first_sentence, SlashCommand};
use super::codex::rpc::RpcClient;
use super::opencode::parser::AvailableCommand;
use super::{Harness, ProbeCache};
use crate::events::ApprovalPolicy;
use crate::models::{Effort, Model, ModelId};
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
    let mut models: Vec<Model> = Vec::new();
    let rows = output.lines().filter_map(|line| line.trim().split_once('\t'));
    for (id, label) in rows {
        let label = label.trim();
        if id.contains(char::is_whitespace) || label.is_empty() {
            continue;
        }
        let (id, label, effort) = match variant(id, label) {
            Some((family, label, effort)) => (family, label, Some(effort)),
            None => (id, label, None),
        };
        if let Some(existing) = models.iter_mut().find(|model| model.arg == id) {
            if let Some(effort) = effort.filter(|level| !existing.efforts.contains(level)) {
                existing.efforts.push(effort);
                existing.default_effort = existing.default_effort.or(Some(effort));
            }
        } else {
            let mut entry = model(id, label);
            entry.efforts.extend(effort);
            entry.default_effort = effort;
            models.push(entry);
        }
    }
    for model in &mut models {
        model.efforts.sort_by_key(|level| *level as u8);
    }
    models
}

/// The CLI lists a row per thinking level. Its label confirms the id suffix.
fn variant<'a>(id: &'a str, label: &'a str) -> Option<(&'a str, &'a str, Effort)> {
    let (family, level) = id.rsplit_once('-')?;
    let effort = Effort::from_arg(level)?;
    let (label, qualifier) = label.strip_suffix(')')?.rsplit_once(" (")?;
    (qualifier.eq_ignore_ascii_case(level)
        || (effort == Effort::Xhigh && matches!(qualifier, "Extra High" | "Extra")))
        .then_some((family, label, effort))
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

/// Selects the model and reads back the thinking level the session is on.
pub async fn set_model(client: &RpcClient, session: &str, model: &Model) -> Result<Option<Effort>> {
    if model.efforts.is_empty() {
        // Existing sessions can still name a complete model variant.
        client.request("session/set_model", json!({"sessionId": session, "modelId": model.arg})).await?;
        return Ok(None);
    }
    let reply = client.request("session/set_config_option", json!({
        "sessionId": session, "configId": "model", "value": model.arg
    })).await?;
    Ok(reply["configOptions"].as_array()
        .and_then(|options| options.iter().find(|option| option["id"] == "thought_level"))
        .and_then(|option| option["currentValue"].as_str())
        .and_then(Effort::from_arg))
}

/// Applies the level independently of the model.
pub async fn set_effort(client: &RpcClient, session: &str, effort: Effort) -> Result<()> {
    client.request("session/set_config_option", json!({
        "sessionId": session, "configId": "thought_level", "value": effort.as_arg()
    })).await?;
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
    fn groups_only_the_variants_the_account_reports() {
        let models = parse_models(concat!(
            "Fetching available models...\n",
            "gemini-4-hydrogen-high\tGemini 4 Hydrogen (High)\n",
            "gemini-4-hydrogen-xhigh\tGemini 4 Hydrogen (XHigh)\n",
            "gemini-4-hydrogen-low\tGemini 4 Hydrogen (Low)\n",
            "gemini-lite\tGemini Lite\n"
        ));
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].arg, "gemini-4-hydrogen");
        assert_eq!(models[0].label, "Gemini 4 Hydrogen");
        assert_eq!(models[0].default_effort, Some(Effort::High));
        assert_eq!(models[0].efforts, [Effort::Low, Effort::High, Effort::Xhigh]);
        assert!(models[1].efforts.is_empty());
    }
}
