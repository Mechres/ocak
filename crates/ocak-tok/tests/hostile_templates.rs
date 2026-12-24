//! Chat templates come from the model file: a broken one must give an error, not take the server down.
use ocak_tok::template::{ChatMessage, JinjaTemplate};

fn cases() -> Vec<(&'static str, String)> {
    let deep = |a: &str, z: &str, n: usize| format!("{}1{}", a.repeat(n), z.repeat(n));
    vec![
        ("a huge repeat", "{{ 'a' * 100000000000 }}".into()),
        ("a huge json indent", "{{ messages | tojson(indent=100000000000) }}".into()),
        ("a macro calling itself", "{% macro m() %}{{ m() }}{% endmacro %}{{ m() }}".into()),
        (
            "a macro calling itself inside loops",
            "{% macro m() %}{% for i in [1] %}{% if true %}{{ m() | trim }}{% endif %}{% endfor %}{% endmacro %}{{ m() }}".into(),
        ),
        (
            "a loop calling itself",
            "{% for i in [1] recursive %}{{ loop([1]) }}{% endfor %}".into(),
        ),
        (
            "nested loops",
            "{% for a in range(99999) %}{% for b in range(99999) %}{% for c in range(99999) %}x{% endfor %}{% endfor %}{% endfor %}".into(),
        ),
        ("nested brackets", format!("{{{{ {} }}}}", deep("[", "]", 100_000))),
        ("nested parentheses", format!("{{{{ {} }}}}", deep("(", ")", 100_000))),
        ("nested nots", format!("{{{{ {}1 }}}}", "not ".repeat(100_000))),
        ("nested minus", format!("{{{{ {}1 }}}}", "-".repeat(100_000))),
        ("a long chain", format!("{{{{ 1{} }}}}", "+1".repeat(100_000))),
        ("a long filter chain", format!("{{{{ 'a'{} }}}}", "|trim".repeat(100_000))),
        ("nested ifs", deep("{% if true %}", "{% endif %}", 100_000)),
        (
            "a value nested in itself",
            "{% set ns = namespace(x=[]) %}{% for i in range(90000) %}{% set ns.x = [ns.x] %}{% endfor %}{{ ns.x | tojson }}".into(),
        ),
        (
            "a printed nested value",
            "{% set ns = namespace(x=[]) %}{% for i in range(90000) %}{% set ns.x = [ns.x] %}{% endfor %}{{ ns.x }}".into(),
        ),
        (
            "a nested value dropped",
            "{% set ns = namespace(x=[]) %}{% for i in range(90000) %}{% set ns.x = [ns.x] %}{% endfor %}done".into(),
        ),
        ("bad dates", "{{ strftime_now('%') }}{{ strftime_now('%Q%-d%é') }}".into()),
    ]
}

fn render(t: &str) -> Result<String, String> {
    let m = |role: &str, c: &str| ChatMessage {
        role: role.into(),
        content: c.into(),
        ..Default::default()
    };
    JinjaTemplate::new(t, "<s>", "</s>")?.render(&[m("user", "hello")], true, false)
}

#[test]
fn hostile_templates_do_not_crash() {
    for (what, t) in cases() {
        let at = std::time::Instant::now();
        let _ = render(&t);
        assert!(at.elapsed().as_secs() < 30, "{what} took {:?}", at.elapsed());
    }
}
