# NemoChonk-Nano-95B-A7B-Preview - Verified Tokenizer Spec

> Source: `G:\nemochonk_raw\tekken.json` (`34 MB`, downloaded from `mistralai/NemoChonk-Nano-95B-A7B-Preview`).
> Evidence tag: All values are `[measured]` directly from `tekken.json`.

## 1. Format Summary
- **Tokenizer format:** Mistral **Tekken v15** (`tekken.json`, byte-level BPE with regex pre-tokenization).
- **Top-level JSON keys:** `["config", "vocab", "special_tokens", "image", "model_settings_builder"]`.
- **Total vocabulary size (`default_vocab_size` / `num_vocab_tokens`):** `262,144` (matches `tok_embeddings.weight` and `output.weight` shape `[262144, 3072]`).
- **Special tokens (`default_num_special_tokens`):** `1,000` (IDs `0..=999`).
- **Regular BPE vocab entries:** `261,144` (offset by `+1000`, so BPE rank `r` maps to token ID `r + 1000`, IDs `1000..=262143`).
  - Entries `0..=255` are single raw bytes (`\x00`..=`\xff`).
- **Pre-tokenization regex (`config.pattern`):**
  ```regex
  [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
  ```

## 2. Key Special Tokens (IDs `0..=999`)

| Token ID | `token_str` | `is_control` | Role |
| ---: | --- | --- | --- |
| `0` | `<unk>` | `true` | Unknown |
| `1` | `<s>` | `true` | **BOS** (beginning of sequence) |
| `2` | `</s>` | `true` | **EOS** (end of sequence) |
| `3` | `[INST]` | `true` | User turn start |
| `4` | `[/INST]` | `true` | User turn end |
| `5` | `[AVAILABLE_TOOLS]` | `true` | Tool declarations start |
| `6` | `[/AVAILABLE_TOOLS]` | `true` | Tool declarations end |
| `7` | `[TOOL_RESULTS]` | `true` | Tool results start |
| `8` | `[/TOOL_RESULTS]` | `true` | Tool results end |
| `9` | `[TOOL_CALLS]` | `true` | Assistant tool calls |
| `10` | `[IMG]` | `true` | Image placeholder (unused in text-only engine) |
| `11` | `<pad>` | `true` | Padding |
| `12` | `[IMG_BREAK]` | `true` | Image row break |
| `13` | `[IMG_END]` | `true` | Image end |
| `14` | `[PREFIX]` | `true` | FIM prefix |
| `15` | `[MIDDLE]` | `true` | FIM middle |
| `16` | `[SUFFIX]` | `true` | FIM suffix |
| `17` | `[SYSTEM_PROMPT]` | `true` | System prompt start |
| `18` | `[/SYSTEM_PROMPT]` | `true` | System prompt end |
| `19` | `[TOOL_CONTENT]` | `true` | Tool content |
| `24` | `[AUDIO]` | `true` | Audio placeholder |
| `25` | `[BEGIN_AUDIO]` | `true` | Audio start |
| `32` | `[ARGS]` | `true` | Tool call args |
| `33` | `[CALL_ID]` | `true` | Tool call ID |
| `34` | `[THINK]` | `false` | Reasoning block start |
| `35` | `[/THINK]` | `false` | Reasoning block end |
| `36` | `[MODEL_SETTINGS]` | `true` | Model settings start |
| `37` | `[/MODEL_SETTINGS]` | `true` | Model settings end |

IDs `20..=23`, `26..=31`, and `38..=999` are reserved `<SPECIAL_N>` control tokens.

## 3. Chat Template Format (Mistral Tekken v15)
```text
<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]{user}[/INST]{assistant}</s>
```
For multi-turn without system prompt:
```text
<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]{user_1}[/INST]{assistant_1}</s>[INST]{user_2}[/INST]
```
Text-only chat uses the v15 settings block once. User content is encoded as literal text. The assistant may generate a THINK block. The CLI shows only the final answer by default. The opt-in `--direct` extension appends an empty THINK prefix. The CLI does not implement tools, media or system messages.

The golden token sequences come from mistral-common 1.13.1 with the local v15 model file. Run `scripts/v15_oracle.py` in an isolated Python environment to regenerate them.

## 4. Stage 3B Rust Tokenizer Implementation Notes
- Parse `tekken.json` once at startup:
  - Build `special_map: HashMap<String, u32>` for `special_tokens`.
  - Build `bytes_to_id: HashMap<Vec<u8>, u32>` from `vocab` where `id = entry.rank + 1000`.
  - Build `id_to_bytes: Vec<Vec<u8>>` of length `262,144` for O(1) decode.
- Encoding: split special control tokens verbatim, regex pre-tokenize remaining text, run byte-pair merge by lowest `rank`.
