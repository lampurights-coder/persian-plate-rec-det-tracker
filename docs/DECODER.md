# OCR decoder (`src/decoder.py`)

**Source:** [`src/decoder.py`](../src/decoder.py)

PaddleOCR-style label decoding for RobustScanner (SAR) recognition outputs.

---

## UML class diagram

```mermaid
classDiagram
    class BaseRecLabelDecode {
        +dict dict
        +list character
        +bool reverse
        +__init__(character_dict_path, use_space_char)
        +decode(preds) str
        +get_ignored_tokens()
    }
    class SARLabelDecode {
        +add_special_char(dict_character)
        +decode(preds) tuple
        +__call__(preds) List~tuple~
    }
    BaseRecLabelDecode <|-- SARLabelDecode
```

---

## Flowchart

```mermaid
flowchart TD
    LOGITS["preds [B, T, num_classes]"] --> ARG["argmax per timestep"]
    ARG --> FILT["Remove duplicates + ignored tokens"]
    FILT --> REV{"reverse dict?"}
    REV -->|yes| REVERSE["pred_reverse (Arabic)"]
    REV -->|no| JOIN["Join character indices → string"]
    REVERSE --> CONF["Mean softmax confidence"]
    JOIN --> CONF
    CONF --> OUT["(text, confidence) per batch item"]
```

---

## Time series table

Per batch item in `SARLabelDecode.__call__(preds)`:

| Step | Time (rel.) | Operation |
|------|-------------|-----------|
| 1 | T+0 | `argmax` along class axis for each timestep |
| 2 | T+0.1 ms | Collapse consecutive duplicate indices |
| 3 | T+0.2 ms | Drop SOS/EOS/blank tokens |
| 4 | T+0.3 ms | Map index → character via `dict90.txt` |
| 5 | T+0.4 ms | Optional Arabic reversal |
| 6 | T+0.5 ms | Average selected-step confidences |
| 7 | T+0.6 ms | Return `(text, float_confidence)` |

Pure CPU / numpy — no GPU or threading.

**Related:** [RECOGNIZER_GPU.md](RECOGNIZER_GPU.md), [RECOGNIZER.md](RECOGNIZER.md)
