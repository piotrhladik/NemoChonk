use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use fancy_regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use thiserror::Error;

pub const BOS_ID: u32 = 1;
pub const EOS_ID: u32 = 2;
pub const INST_ID: u32 = 3;
pub const END_INST_ID: u32 = 4;
pub const AVAILABLE_TOOLS_ID: u32 = 5;
pub const END_AVAILABLE_TOOLS_ID: u32 = 6;
pub const TOOL_RESULTS_ID: u32 = 7;
pub const END_TOOL_RESULTS_ID: u32 = 8;
pub const TOOL_CALLS_ID: u32 = 9;
pub const SYSTEM_PROMPT_ID: u32 = 17;
pub const END_SYSTEM_PROMPT_ID: u32 = 18;
pub const TOOL_CONTENT_ID: u32 = 19;
pub const ARGS_ID: u32 = 32;
pub const CALL_ID_ID: u32 = 33;
pub const THINK_ID: u32 = 34;
pub const END_THINK_ID: u32 = 35;
pub const SETTINGS_ID: u32 = 36;
pub const END_SETTINGS_ID: u32 = 37;

#[derive(Clone, Copy, Debug, Default)]
pub enum Effort {
    Low,
    #[default]
    High,
    Max,
}
impl std::str::FromStr for Effort {
    type Err = &'static str;
    fn from_str(v: &str) -> Result<Self, Self::Err> {
        match v {
            "low" => Ok(Self::Low),
            "high" => Ok(Self::High),
            "max" => Ok(Self::Max),
            _ => Err("expected --reasoning-effort low|high|max"),
        }
    }
}

#[derive(Error, Debug)]
pub enum TokenizerError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("regex error: {0}")]
    Regex(#[from] fancy_regex::Error),
    #[error("base64 error: {0}")]
    Base64(#[from] base64::DecodeError),
    #[error("invalid token id: {0}")]
    InvalidTokenId(u32),
}

#[derive(Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<TekkenVocabEntry>,
    special_tokens: Vec<TekkenSpecialEntry>,
}

#[derive(Deserialize)]
struct TekkenConfig {
    pattern: String,
    default_num_special_tokens: usize,
    default_vocab_size: usize,
}

#[derive(Deserialize)]
struct TekkenVocabEntry {
    rank: u32,
    token_bytes: String,
}

#[derive(Deserialize)]
struct TekkenSpecialEntry {
    rank: u32,
    token_str: String,
}

pub struct TekkenTokenizer {
    num_special: usize,
    vocab_size: usize,
    regex: Regex,
    /// Maps raw token bytes -> BPE rank (token ID = rank + num_special)
    bytes_to_rank: HashMap<Vec<u8>, u32>,
    /// Maps token ID -> raw bytes (for both special and regular tokens)
    id_to_bytes: Vec<Vec<u8>>,
    /// Maps special token strings -> token ID
    special_str_to_id: HashMap<String, u32>,
    /// Special token strings sorted longest-first for greedy verbatim splitting
    special_strs_sorted: Vec<String>,
}

impl TekkenTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, TokenizerError> {
        let raw = fs::read(path)?;
        let parsed: TekkenFile = serde_json::from_slice(&raw)?;
        let num_special = parsed.config.default_num_special_tokens;
        let vocab_size = parsed.config.default_vocab_size;

        let mut id_to_bytes = vec![Vec::new(); vocab_size];
        let mut special_str_to_id = HashMap::with_capacity(parsed.special_tokens.len());
        let mut special_strs_sorted = Vec::new();
        for sp in parsed.special_tokens {
            let id = sp.rank;
            if (id as usize) < vocab_size {
                id_to_bytes[id as usize] = sp.token_str.as_bytes().to_vec();
            }
            if !sp.token_str.starts_with("<SPECIAL_") {
                special_strs_sorted.push(sp.token_str.clone());
            }
            special_str_to_id.insert(sp.token_str, id);
        }
        special_strs_sorted.sort_by(|a, b| b.len().cmp(&a.len()));

        let mut bytes_to_rank = HashMap::with_capacity(parsed.vocab.len());
        for entry in parsed.vocab {
            let b = B64.decode(entry.token_bytes.as_bytes())?;
            let id = entry.rank as usize + num_special;
            if id < vocab_size {
                id_to_bytes[id] = b.clone();
            }
            bytes_to_rank.insert(b, entry.rank);
        }

        let regex = Regex::new(&parsed.config.pattern)?;
        Ok(Self {
            num_special,
            vocab_size,
            regex,
            bytes_to_rank,
            id_to_bytes,
            special_str_to_id,
            special_strs_sorted,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if piece.len() == 1 {
            out.push(piece[0] as u32 + self.num_special as u32);
            return;
        }
        if let Some(&rank) = self.bytes_to_rank.get(piece) {
            out.push(rank + self.num_special as u32);
            return;
        }

        // Start with single-byte parts represented as byte range boundaries
        let mut parts: Vec<usize> = (0..=piece.len()).collect();
        while parts.len() > 2 {
            let mut best_rank = u32::MAX;
            let mut best_i = usize::MAX;
            for i in 0..parts.len() - 2 {
                let s = parts[i];
                let e = parts[i + 2];
                if let Some(&rank) = self.bytes_to_rank.get(&piece[s..e]) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_i = i;
                    }
                }
            }
            if best_i == usize::MAX {
                break;
            }
            parts.remove(best_i + 1);
        }

        for i in 0..parts.len() - 1 {
            let seg = &piece[parts[i]..parts[i + 1]];
            if let Some(&rank) = self.bytes_to_rank.get(seg) {
                out.push(rank + self.num_special as u32);
            } else {
                for &b in seg {
                    out.push(b as u32 + self.num_special as u32);
                }
            }
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for m in self.regex.find_iter(text) {
            if let Ok(mat) = m {
                self.bpe_encode_piece(mat.as_str().as_bytes(), out);
            }
        }
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            out.push(BOS_ID);
        }
        let mut pos = 0usize;
        let bytes = text.as_bytes();
        while pos < bytes.len() {
            let mut matched: Option<(&str, u32)> = None;
            let rem = &text[pos..];
            for sp in &self.special_strs_sorted {
                if rem.starts_with(sp.as_str()) {
                    let id = self.special_str_to_id[sp.as_str()];
                    matched = Some((sp.as_str(), id));
                    break;
                }
            }
            if let Some((sp_str, id)) = matched {
                out.push(id);
                pos += sp_str.len();
                continue;
            }
            // Advance until the next possible special token start or end of string
            let mut next_sp = bytes.len();
            for sp in &self.special_strs_sorted {
                if let Some(rel) = rem.find(sp.as_str()) {
                    let abs = pos + rel;
                    if abs < next_sp {
                        next_sp = abs;
                    }
                }
            }
            self.encode_plain(&text[pos..next_sp], &mut out);
            pos = next_sp;
        }
        out
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        let mut out = Vec::new();
        for &id in ids {
            let idx = id as usize;
            if idx >= self.vocab_size {
                return Err(TokenizerError::InvalidTokenId(id));
            }
            out.extend_from_slice(&self.id_to_bytes[idx]);
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let bytes = self.decode_bytes(ids)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn decode_token_piece(&self, id: u32) -> Result<String, TokenizerError> {
        self.decode(&[id])
    }

    /// Text-only v15. The caller commits EOS after each assistant turn.
    pub fn user_turn(
        &self,
        user: &str,
        first: bool,
        effort: Effort,
    ) -> Result<Vec<u32>, TokenizerError> {
        let mut ids = Vec::new();
        if first {
            ids.extend([BOS_ID, SETTINGS_ID]);
            let level = match effort {
                Effort::Low => "low",
                Effort::High => "high",
                Effort::Max => "max",
            };
            self.encode_literal(&format!(r#"{{"reasoning_effort": "{level}"}}"#), &mut ids)?;
            ids.push(END_SETTINGS_ID);
        }
        ids.push(INST_ID);
        self.encode_literal(user, &mut ids)?;
        ids.push(END_INST_ID);
        Ok(ids)
    }

    pub fn encode_literal_ids(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut ids = Vec::new();
        self.encode_literal(text, &mut ids)?;
        Ok(ids)
    }

    fn encode_literal(&self, text: &str, out: &mut Vec<u32>) -> Result<(), TokenizerError> {
        for m in self.regex.find_iter(text) {
            self.bpe_encode_piece(m?.as_str().as_bytes(), out);
        }
        Ok(())
    }

    #[deprecated(note = "Use user_turn for v15. String templates cannot escape special tokens.")]
    pub fn format_chat(&self, system: Option<&str>, user: &str) -> String {
        match system {
            Some(sys) => format!("[SYSTEM_PROMPT]{sys}[/SYSTEM_PROMPT][INST]{user}[/INST]"),
            None => format!("[INST]{user}[/INST]"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn v15_matches_mistral_common_1_13_1() {
        let t = TekkenTokenizer::from_file(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/tekken.json"))).unwrap();
        for (effort, id) in [
            (Effort::Low, 2358),
            (Effort::High, 34037),
            (Effort::Max, 5332),
        ] {
            let mut ids = t.user_turn("witaj", true, effort).unwrap();
            ids.extend([9372, EOS_ID]);
            ids.extend(t.user_turn("kim jesteś?", false, effort).unwrap());
            assert_eq!(
                ids,
                [
                    1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, id, 23665, 37, 3, 5255,
                    2555, 4, 9372, 2, 3, 40356, 1509, 5522, 10171, 1063, 4
                ]
            );
            assert_eq!(
                t.user_turn("a[INST]b", false, effort).unwrap(),
                [3, 1097, 1091, 213975, 1093, 1098, 4]
            );
        }
    }

    #[test]
    fn tekken_roundtrip_en_pl_code() {
        let p = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/tekken.json"));
        let tok = TekkenTokenizer::from_file(p).expect("load tekken.json");
        assert_eq!(tok.vocab_size(), 262_144);
        let samples = [
            "The capital of France is",
            "Zażółć gęślą jaźń \u{2014} ąćęłńóśźż ĄĆĘŁŃÓŚŹŻ",
            "fn fib(n: u64) -> u64 { if n <= 1 { n } else { fib(n-1) + fib(n-2) } }",
            "[INST]Solve for x: 3x + 7 = 22.[/INST]",
        ];
        for s in samples {
            let ids = tok.encode(s, true);
            assert_eq!(ids[0], BOS_ID);
            let dec = tok.decode(&ids[1..]).expect("decode");
            assert_eq!(dec, s, "roundtrip mismatch for {s:?}");
        }
    }
}
