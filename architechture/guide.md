# Transformer Block – Data Flow & Dimensions

A Transformer Block processes token representations through two major stages:

1. Multi-Head Attention – allows tokens to exchange information.
2. Feed Forward Network – transforms each token's representation independently.

## 1. How a sentence passes through the Transformer Block

Consider the sentence:

**"The cat sat on the mat"**

Assume:
- Sequence length = 6 tokens
- Embedding dimension = 128
- Attention heads = 4
- Head dimension = 32
- FFN hidden dimension = 512

```mermaid
flowchart TD
    A["INPUT SENTENCE<br/>The | cat | sat | on | the | mat"]
    A --> B["TOKEN EMBEDDINGS<br/>6 tokens × 128 features"]
    B --> C["INPUT X<br/>(6, 128)"]

    C --> D["LAYER NORM 1<br/>(6, 128)"]
    D --> E["MULTI-HEAD ATTENTION"]

    E --> F["Q, K, V<br/>(6, 128)"]
    F --> G["SPLIT INTO 4 HEADS<br/>(4, 6, 32)"]
    G --> H["ATTENTION SCORES<br/>(4, 6, 6)"]
    H --> I["ATTENTION OUTPUT<br/>CONCATENATE + PROJECT<br/>(6, 128)"]

    C --> J["RESIDUAL ADDITION"]
    I --> J
    J --> K["INTERMEDIATE Y<br/>(6, 128)"]

    K --> L["LAYER NORM 2<br/>(6, 128)"]
    L --> M["FEED FORWARD NETWORK"]
    M --> N["LINEAR 1: EXPANSION<br/>(6, 512)"]
    N --> O["GELU ACTIVATION<br/>(6, 512)"]
    O --> P["LINEAR 2: PROJECTION<br/>(6, 128)"]

    K --> Q["RESIDUAL ADDITION"]
    P --> Q
    Q --> R["FINAL OUTPUT Z<br/>(6, 128)"]

    style A fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style C fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style E fill:#fef3c7,stroke:#d97706,color:#78350f
    style G fill:#fef3c7,stroke:#d97706,color:#78350f
    style H fill:#fef3c7,stroke:#d97706,color:#78350f
    style I fill:#dcfce7,stroke:#16a34a,color:#14532d
    style J fill:#dcfce7,stroke:#16a34a,color:#14532d
    style K fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style M fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    style N fill:#fef3c7,stroke:#d97706,color:#78350f
    style O fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    style P fill:#dcfce7,stroke:#16a34a,color:#14532d
    style Q fill:#dcfce7,stroke:#16a34a,color:#14532d
    style R fill:#cffafe,stroke:#0891b2,color:#164e63
```

## 2. What happens to the sentence?

**Stage 1 – Multi-Head Attention**

Each token can gather contextual information from previous tokens.

For example, when processing `sat`, attention can use information from `The` and `cat` to build a more contextual representation.

GPT uses causal masking, so a token cannot attend to future tokens.

Each token still has 128 features after MHA.

**Stage 2 – Residual Connection**

The original input is added to the attention output.

\[
Y=X+MHA(LN_1(X))
\]

Shape: `(6, 128)`

**Stage 3 – Feed Forward Network**

Each token is independently processed:

```text
128 features
      |
      v
512 features
      |
     GELU
      |
      v
128 features
```

The same FFN weights are applied to all six tokens.

**Stage 4 – Second Residual Connection**

\[
Z=Y+FFN(LN_2(Y))
\]

Final shape: `(6, 128)`

## 3. Complete Dimension Summary

| Operation | Shape |
|---|---|
| Input embeddings | `(6, 128)` |
| LayerNorm 1 | `(6, 128)` |
| Q, K, V | `(6, 128)` each |
| Split into heads | `(4, 6, 32)` |
| Attention scores | `(4, 6, 6)` |
| MHA output | `(6, 128)` |
| First residual | `(6, 128)` |
| LayerNorm 2 | `(6, 128)` |
| FFN expansion | `(6, 512)` |
| GELU | `(6, 512)` |
| FFN projection | `(6, 128)` |
| Second residual | `(6, 128)` |
| **Final output** | **`(6, 128)`** |

**Key takeaway:** The six tokens remain six tokens throughout the Transformer Block. Their feature dimension temporarily expands from 128 to 512 inside the FFN, then returns to 128.

