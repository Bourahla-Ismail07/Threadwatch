//! `tw shell`: a prompt where you type commands one after another. `tw` with no command on a terminal opens it.
//! Commands are the normal ones, with or without a leading `tw`: `run -d syn_1M --detector mad --mode omp -t 4`.
//! Extra words: `help`, `menu`, `clear`, `exit`. With piped input there is no prompt and no banner (for scripts and tests).
use std::borrow::Cow;
use std::io::BufRead;

use clap::CommandFactory;
use rustyline::completion::{Completer, Pair};
use rustyline::error::ReadlineError;
use rustyline::highlight::Highlighter;
use rustyline::hint::Hinter;
use rustyline::history::DefaultHistory;
use rustyline::validate::Validator;
use rustyline::{Context, Editor, Helper};

use crate::app;
use crate::cli::Cli;
use crate::config::Project;
use crate::error::{TwError, TwResult};
use crate::runner;
use crate::ui::{banner, plain_seg, seg, Seg, Ui, ACCENT};

pub const PROMPT: &str = "threadwatch-cli> ";
const EXTRA_WORDS: [&str; 4] = ["exit", "quit", "clear", "menu"];

/// What one input line asks for.
#[derive(Debug, PartialEq, Eq)]
pub enum Step {
    Nothing,
    Exit,
    Clear,
    Menu,
    Run(Vec<String>),
}

/// Splits a line into words. Single or double quotes group words; there are no escapes, so Windows paths work.
pub fn split_line(line: &str) -> Result<Vec<String>, String> {
    let (mut words, mut cur, mut quote, mut has) = (Vec::new(), String::new(), None::<char>, false);
    for ch in line.chars() {
        match (quote, ch) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => cur.push(c),
            (None, '"' | '\'') => {
                quote = Some(ch);
                has = true;
            }
            (None, c) if c.is_whitespace() => {
                if has || !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                    has = false;
                }
            }
            (None, c) => cur.push(c),
        }
    }
    if quote.is_some() {
        return Err("unbalanced quote".into());
    }
    if has || !cur.is_empty() {
        words.push(cur);
    }
    Ok(words)
}

/// `tw run ...`, `./tw.exe run ...` and `.\tw.exe run ...` mean `run ...`.
pub fn strip_program(mut words: Vec<String>) -> Vec<String> {
    if let Some(first) = words.first() {
        let name = first.rsplit(['/', '\\']).next().unwrap_or(first).to_lowercase();
        if name == "tw" || name == "tw.exe" || name == "threadwatch" {
            words.remove(0);
        }
    }
    words
}

pub fn interpret(line: &str) -> Result<Step, String> {
    let words = strip_program(split_line(line)?);
    let Some(first) = words.first() else { return Ok(Step::Nothing) };
    Ok(match first.to_lowercase().as_str() {
        "exit" | "quit" => Step::Exit,
        "clear" | "cls" => Step::Clear,
        "menu" => Step::Menu,
        "help" | "?" | "-h" | "--help" | "-help" | "/?" => {
            let mut a = vec!["help".to_string()];
            a.extend(words[1..].iter().cloned());
            Step::Run(a)
        }
        _ => Step::Run(words),
    })
}

fn clear_screen() {
    use ratatui::crossterm::cursor::MoveTo;
    use ratatui::crossterm::execute;
    use ratatui::crossterm::terminal::{Clear, ClearType};
    let _ = execute!(std::io::stdout(), Clear(ClearType::All), MoveTo(0, 0));
}

/// Runs one line. Returns false when the shell should end.
fn step(ui: &Ui, line: &str) -> bool {
    match interpret(line) {
        Err(msg) => ui.error(&msg),
        Ok(Step::Nothing) => {}
        Ok(Step::Exit) => return false,
        Ok(Step::Clear) => clear_screen(),
        Ok(Step::Menu) => match app::main_menu(ui) {
            Ok(()) | Err(TwError::Cancelled) => {}
            Err(e) => ui.error(&e.to_string()),
        },
        Ok(Step::Run(args)) => {
            runner::reset_interrupted(); // a Ctrl-C that cancelled the previous command must not cancel this one
            let _ = app::run_args(&args, true);
        }
    }
    true
}

fn hint_row() -> Vec<Seg> {
    let c = |t: &str| seg(t, Some(ACCENT));
    vec![plain_seg("  Type "), c("help"), plain_seg(" for commands · "), c("menu"), plain_seg(" for the menu · "), c("exit"), plain_seg(" to quit")]
}

pub fn run(ui: &Ui) -> TwResult<()> {
    if ui.tty { interactive(ui) } else { piped(ui) }
}

fn piped(ui: &Ui) -> TwResult<()> {
    for line in std::io::stdin().lock().lines() {
        let line = line.map_err(TwError::from)?;
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if !step(ui, t) {
            break;
        }
    }
    Ok(())
}

fn interactive(ui: &Ui) -> TwResult<()> {
    banner::show(ui, &hint_row());
    println!();
    let mut rl: Editor<TwHelper, DefaultHistory> = Editor::new().map_err(|e| TwError::Failed(e.to_string()))?;
    rl.set_helper(Some(TwHelper { color: ui.color }));
    loop {
        runner::reset_interrupted();
        match rl.readline(PROMPT) {
            Ok(line) => {
                if line.trim().is_empty() {
                    continue;
                }
                let _ = rl.add_history_entry(line.as_str());
                if !step(ui, &line) {
                    break;
                }
            }
            Err(ReadlineError::Interrupted) => println!("{}", ui.dim("(Ctrl-C clears the line - type exit to leave)")),
            Err(ReadlineError::Eof) => break,
            Err(e) => return Err(TwError::Failed(e.to_string())),
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- completion (Tab)

/// Candidates for the word being typed. Returns the start of that word and the matching texts.
pub fn complete_words(before_cursor: &str, datasets: &dyn Fn() -> Vec<String>) -> (usize, Vec<String>) {
    let start = before_cursor.rfind(char::is_whitespace).map(|i| i + 1).unwrap_or(0);
    let word = &before_cursor[start..];
    let toks = strip_program(before_cursor[..start].split_whitespace().map(String::from).collect());
    let mut cmd = Cli::command();
    cmd.build();
    let names = |extra: bool| -> Vec<String> {
        let mut v: Vec<String> = cmd.get_subcommands().map(|c| c.get_name().to_string()).collect();
        if extra {
            v.extend(EXTRA_WORDS.iter().map(|s| s.to_string()));
        }
        v
    };
    let mut out: Vec<String> = if toks.is_empty() {
        names(true)
    } else if toks[0] == "help" {
        names(false)
    } else if let Some(sub) = cmd.find_subcommand(&toks[0]) {
        let prev = toks.last().map(String::as_str).unwrap_or("");
        let owner = sub.get_arguments().find(|a| a.get_long().is_some_and(|l| format!("--{l}") == prev) || a.get_short().is_some_and(|s| format!("-{s}") == prev));
        if let Some(a) = owner.filter(|_| !word.starts_with('-')) {
            let values: Vec<String> = a.get_possible_values().iter().map(|v| v.get_name().to_string()).collect();
            if !values.is_empty() {
                values
            } else if a.get_long() == Some("dataset") {
                datasets()
            } else {
                vec![]
            }
        } else if word.starts_with('-') {
            sub.get_arguments().flat_map(|a| {
                let mut f = Vec::new();
                if let Some(l) = a.get_long() {
                    f.push(format!("--{l}"));
                }
                if let Some(s) = a.get_short() {
                    f.push(format!("-{s}"));
                }
                f
            }).collect()
        } else {
            vec![]
        }
    } else {
        vec![]
    };
    out.retain(|c| c.starts_with(word));
    out.sort();
    out.dedup();
    (start, out)
}

struct TwHelper {
    color: bool,
}

impl Helper for TwHelper {}
impl Hinter for TwHelper {
    type Hint = String;
}
impl Validator for TwHelper {}

impl Highlighter for TwHelper {
    fn highlight_prompt<'b, 's: 'b, 'p: 'b>(&'s self, prompt: &'p str, _default: bool) -> Cow<'b, str> {
        if self.color { Cow::Owned(format!("\x1b[38;2;45;212;191m{prompt}\x1b[0m")) } else { Cow::Borrowed(prompt) }
    }
}

impl Completer for TwHelper {
    type Candidate = Pair;
    fn complete(&self, line: &str, pos: usize, _ctx: &Context<'_>) -> rustyline::Result<(usize, Vec<Pair>)> {
        let datasets = || -> Vec<String> {
            Project::discover().map(|p| crate::prompts::datasets::list(&p.data_root()).into_iter().map(|d| d.name).collect()).unwrap_or_default()
        };
        let (start, c) = complete_words(&line[..pos], &datasets);
        Ok((start, c.into_iter().map(|t| Pair { display: t.clone(), replacement: t }).collect()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn lines_split_into_words_with_quotes() {
        assert_eq!(split_line("run -d syn_1M  --mode omp").unwrap(), v(&["run", "-d", "syn_1M", "--mode", "omp"]));
        assert_eq!(split_line(r#"bench -- --out "C:\my data\x.csv""#).unwrap(), v(&["bench", "--", "--out", r"C:\my data\x.csv"]));
        assert_eq!(split_line("a ''  b").unwrap(), v(&["a", "", "b"]));
        assert!(split_line("run \"oops").is_err());
        assert!(split_line("   ").unwrap().is_empty());
    }

    #[test]
    fn a_leading_tw_is_optional() {
        for l in ["run -t 4", "tw run -t 4", "./tw.exe run -t 4", r".\tw.exe run -t 4", "TW.EXE run -t 4"] {
            assert_eq!(interpret(l).unwrap(), Step::Run(v(&["run", "-t", "4"])), "{l}");
        }
    }

    #[test]
    fn shell_words() {
        assert_eq!(interpret("exit").unwrap(), Step::Exit);
        assert_eq!(interpret("tw quit").unwrap(), Step::Exit);
        assert_eq!(interpret("cls").unwrap(), Step::Clear);
        assert_eq!(interpret("menu").unwrap(), Step::Menu);
        assert_eq!(interpret("").unwrap(), Step::Nothing);
        assert_eq!(interpret("tw").unwrap(), Step::Nothing);
        for h in ["help", "?", "-h", "--help", "-help", "tw -help", "tw --help"] {
            assert_eq!(interpret(h).unwrap(), Step::Run(v(&["help"])), "{h}");
        }
        assert_eq!(interpret("help run").unwrap(), Step::Run(v(&["help", "run"])));
    }

    #[test]
    fn tab_completes_commands_flags_and_values() {
        let none = || Vec::<String>::new();
        let (s, c) = complete_words("ra", &none);
        assert_eq!((s, c), (0, v(&["race"])));
        let (_, c) = complete_words("e", &none);
        assert_eq!(c, v(&["exit"]));
        let (s, c) = complete_words("run --det", &none);
        assert_eq!((s, c), (4, v(&["--detector"])));
        let (_, c) = complete_words("run --detector i", &none);
        assert_eq!(c, v(&["iforest"]));
        let ds = || v(&["syn_1M", "syn_5M"]);
        let (s, c) = complete_words("tw run -d syn_5", &ds);
        assert_eq!((s, c), (10, v(&["syn_5M"])));
        let (_, c) = complete_words("help r", &none);
        assert_eq!(c, v(&["race", "results", "run"]));
    }
}
