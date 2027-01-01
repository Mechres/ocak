//! Real chat templates of popular model families (copied from their tokenizer_config.json),
//! rendered through the Jinja path.
use ocak_tok::template::{render_resolved, render_resolved_effort, resolve_template, JinjaTemplate};
use ocak_tok::{ChatMessage, TemplateFamily};

fn conv(system: bool) -> Vec<ChatMessage> {
    let mut v = Vec::new();
    if system {
        v.push(ChatMessage {
            role: "system".into(),
            content: "SYSMSG".into(),
            ..Default::default()
        });
    }
    for (r, c) in [("user", "FIRSTQ"), ("assistant", "FIRSTA"), ("user", "SECONDQ")] {
        v.push(ChatMessage {
            role: r.into(),
            content: c.into(),
            ..Default::default()
        });
    }
    v
}

fn render(name: &str, bos: &str, eos: &str, add_bos: bool) -> (TemplateFamily, String) {
    let src = std::fs::read_to_string(format!("{}/tests/templates/{name}.jinja", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let (fam, j) = resolve_template(Some(&src), bos, eos, add_bos);
    let out = render_resolved(fam, j.as_deref(), &conv(true), true, true);
    (fam, out.replace(['\u{E000}', '\u{E001}'], ""))
}

fn in_order(out: &str) {
    let pos: Vec<_> = ["SYSMSG", "FIRSTQ", "FIRSTA", "SECONDQ"]
        .iter()
        .map(|k| out.find(k).unwrap_or_else(|| panic!("{k} missing in {out}")))
        .collect();
    assert!(pos.windows(2).all(|w| w[0] < w[1]), "{out}");
}

#[test]
fn gemma2_folds_system() {
    let (fam, out) = render("gemma-2-2b-it", "<bos>", "<eos>", true);
    assert_eq!(fam, TemplateFamily::Jinja);
    in_order(&out);
    assert!(out.starts_with("<start_of_turn>user\nSYSMSG"), "{out}");
    assert!(out.ends_with("<start_of_turn>model\n"), "{out}");
}

#[test]
fn gemma3() {
    let (fam, out) = render("gemma-3-4b-it", "<bos>", "<eos>", false);
    assert_eq!(fam, TemplateFamily::Jinja);
    in_order(&out);
    assert!(out.starts_with("<bos><start_of_turn>user\nSYSMSG"), "{out}");
}

#[test]
fn phi3() {
    let (fam, out) = render("Phi-3-mini-4k-instruct", "<s>", "<|endoftext|>", true);
    assert_eq!(fam, TemplateFamily::Jinja);
    in_order(&out);
    assert!(out.ends_with("<|assistant|>\n"), "{out}");
}

#[test]
fn mistral_v03() {
    let (fam, out) = render("Mistral-7B-Instruct-v0.3", "<s>", "</s>", true);
    assert_eq!(fam, TemplateFamily::Jinja);
    // Mistral v0.3 puts the system message in front of the last user turn, not first.
    assert!(
        out.find("FIRSTQ") < out.find("FIRSTA") && out.find("FIRSTA") < out.find("SYSMSG") && out.find("SYSMSG") < out.find("SECONDQ"),
        "{out}"
    );
    assert!(out.contains("[INST]") && out.contains("[/INST]"), "{out}");
}

#[test]
fn glm4() {
    let (fam, out) = render("glm-4-9b-chat", "", "<|endoftext|>", true);
    assert_eq!(fam, TemplateFamily::Jinja);
    in_order(&out);
    assert!(out.ends_with("<|assistant|>"), "{out}");
}

#[test]
fn deepseek_r1_distill() {
    let (fam, out) = render(
        "DeepSeek-R1-Distill-Qwen-7B",
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        true,
    );
    assert_eq!(fam, TemplateFamily::Jinja);
    in_order(&out);
    assert!(out.contains("<｜User｜>") && out.ends_with("<｜Assistant｜><think>\n"), "{out}");
}

#[test]
fn llama3_stays_builtin() {
    let (fam, _) = render("Llama-3.2-1B-Instruct", "<|begin_of_text|>", "<|eot_id|>", true);
    assert_eq!(fam, TemplateFamily::Llama3);
}

/// As in Python: a tool definition or a state reaches the model the way its sender wrote it.
#[test]
fn json_keys_keep_their_order() {
    let t = JinjaTemplate::new("{{ v | tojson }}{% for k in v %} {{ k }}{% endfor %}", "", "").unwrap();
    let v = serde_json::json!({ "v": { "b": { "z": 1, "y": 2 }, "a": 3 } });
    assert_eq!(t.render_values(&v).unwrap(), r#"{"b": {"z": 1, "y": 2}, "a": 3} b a"#);
}

/// Qwen4's template raises for OpenAI's `medium`, and for an effort while thinking is off.
#[test]
fn an_effort_the_template_refuses_is_left_out() {
    let src = include_str!("templates/Qwen4-35B-A3B.jinja");
    let (fam, j) = resolve_template(Some(src), "", "<|im_end|>", false);
    assert_eq!(fam, TemplateFamily::Jinja);
    for (think, effort, used) in [
        (true, None, "high"),
        (true, Some("low"), "low"),
        (true, Some("medium"), "high"),
        (false, Some("high"), "off"),
    ] {
        let out = render_resolved_effort(fam, j.as_deref(), &conv(true), true, think, effort);
        let head = format!("<|im_start|>system\nReasoning effort is set to {used}.");
        assert!(out.starts_with(&head), "{think} {effort:?}: {out}");
        in_order(&out);
    }
}
