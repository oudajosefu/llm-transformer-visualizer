# LLM Transformer Visualizer — Build-Ready Technical Spec

## 1. Product summary

Build a web app that teaches how transformer-based language models work under the hood by visualizing:

**Implementation requirement:** the app must use **Manim Community Edition (Manim CE)** as the primary animation engine for the explanatory visual sequences. The React web app remains the orchestration and inspection layer, while Manim generates the polished step-by-step mathematical animations that are embedded in the web experience.

* the forward pass of a canonical encoder-decoder Transformer,
* the forward pass of a modern decoder-only autoregressive LLM,
* the backward pass and optimizer updates used during training,
* how vectors, matrices, and gradients change at every layer, sublayer, and computational step,
* the mathematical formulas that correspond to each transformation.

The app must run real PyTorch computations on a small, inspectable model and expose a structured execution trace to the frontend for visualization.

## 2. Primary goals

1. Show tensor transformations concretely at every step.
2. Make residual connections, normalization, attention, MLP, masking, logits, loss, and gradients visually understandable.
3. Support both historical and modern transformer variants.
4. Keep the underlying implementation faithful to real PyTorch modules.
5. Let users step forward and backward through a single inference or training example.
6. Let users inspect both exact tensor values for tiny models and summarized statistics for larger ones.

## 3. Non-goals for v1

* Distributed training
* Quantization internals
* FlashAttention kernel internals
* Mixture-of-Experts routing
* Speculative decoding
* Full production checkpoint serving for large public models
* Multi-user collaboration

## 4. User stories

### 4.1 Learner

* As a learner, I want to click a transformer block and see each tensor before and after every sublayer.
* As a learner, I want the math shown next to the visualization.
* As a learner, I want to compare pre-norm vs post-norm.
* As a learner, I want to compare LayerNorm vs RMSNorm.
* As a learner, I want to understand how causal masking changes attention.
* As a learner, I want to see how the loss creates gradients and how gradients update weights.

### 4.2 Instructor

* As an instructor, I want a mode that uses the canonical 2017 Transformer.
* As an instructor, I want a mode that uses a modern decoder-only architecture.
* As an instructor, I want to toggle architectural features such as RoPE, GQA, and SwiGLU.

### 4.3 Builder

* As a builder, I want a stable backend trace schema so frontend visualizations are decoupled from PyTorch internals.
* As a builder, I want deterministic example runs for tests and demos.

## 5. Modes

### 5.1 Canonical Transformer mode

Supports:

* token embedding
* positional encoding
* encoder stack
* decoder stack
* encoder self-attention
* decoder masked self-attention
* decoder cross-attention
* LayerNorm
* residual connections
* FFN with ReLU or GELU
* logits and softmax
* teacher-forced training with shifted targets

### 5.2 Modern decoder-only mode

Default stack:

* token embedding
* optional learned position embeddings or RoPE
* repeated decoder blocks
* pre-norm RMSNorm by default
* masked self-attention
* MHA or GQA
* MLP with SwiGLU by default
* residual connections
* final norm
* LM head and logits
* autoregressive next-token training
* KV cache in inference mode

### 5.3 Training microscope mode

Shows:

* shifted inputs and targets
* forward pass
* cross-entropy loss
* backward pass
* gradients by module and parameter
* AdamW update
* parameter values before and after optimizer step

## 6. Core mathematical objects

The frontend must present all tensors with both shape and semantic labels.

### 6.1 Base symbols

* `B`: batch size
* `T`: sequence length
* `V`: vocabulary size
* `d_model`: model width
* `h`: number of query heads
* `h_kv`: number of key/value heads
* `d_head = d_model / h`
* `d_ff`: feed-forward hidden dimension
* `L`: number of layers

### 6.2 Tensor conventions

* token ids: `[B, T]`
* embeddings: `[B, T, d_model]`
* Q: `[B, h, T, d_head]`
* K: `[B, h_kv or h, T, d_head]`
* V: `[B, h_kv or h, T, d_head]`
* attention scores: `[B, h, T, T]`
* attention weights: `[B, h, T, T]`
* attention output per head: `[B, h, T, d_head]`
* block output: `[B, T, d_model]`
* logits: `[B, T, V]`

## 7. Mathematical formulas to render in the UI

### 7.1 Embedding lookup

`X_0 = E[token_ids]`

Where `E ∈ R^(V × d_model)`.

### 7.2 Positional encoding (canonical)

Show sinusoidal encoding formula and the additive update:

`X = X_0 + P`

### 7.3 LayerNorm

`LN(x) = ((x - mean(x)) / sqrt(var(x) + eps)) ⊙ gamma + beta`

### 7.4 RMSNorm

`RMSNorm(x) = x / sqrt(mean(x^2) + eps) ⊙ gamma`

### 7.5 Linear projection

`Y = X W^T + b`

Important implementation note: bias is a separate parameter in PyTorch. The app may optionally show an augmented-matrix educational view, but the backend must store and update actual `(weight, bias)` parameters.

### 7.6 QKV projections

`Q = X W_Q^T + b_Q`

`K = X W_K^T + b_K`

`V = X W_V^T + b_V`

### 7.7 RoPE

Show RoPE as a position-dependent rotation applied to Q and K before attention score computation.

### 7.8 Scaled dot-product attention

`Attn(Q, K, V) = softmax((Q K^T / sqrt(d_head)) + M) V`

Where `M` is the mask.

### 7.9 Multi-head attention

`head_i = Attn(Q_i, K_i, V_i)`

`MHA(X) = Concat(head_1, ..., head_h) W_O`

### 7.10 Grouped-query attention

Same as multi-head attention except multiple query heads share the same key/value head group. The UI must explicitly display the query-to-KV grouping map.

### 7.11 Canonical FFN

`FFN(x) = W_2 φ(W_1 x + b_1) + b_2`

### 7.12 SwiGLU

`SwiGLU(x) = (Swish(x W) ⊙ x V) W_2`

### 7.13 Residual add

`y = x + f(x)`

### 7.14 Logits

`z = h_L W_vocab^T + b_vocab`

### 7.15 Cross-entropy loss

For each position:

`loss = -log softmax(z)[target]`

### 7.16 AdamW update

Display:

* gradient
* first moment
* second moment
* decoupled weight decay
* final parameter update

## 8. Functional requirements

### 8.1 Inference visualization

The app must:

1. Accept a short token sequence or raw text.
2. Tokenize the input.
3. Run a traced forward pass.
4. Display every computational step.
5. Allow step-by-step traversal.
6. Show exact tensors for tiny models.
7. Show summarized views for larger tensors.
8. Display formulas next to tensor transformations.
9. Let the user click any tensor and inspect:

   * shape
   * exact values
   * min/max/mean/std
   * semantic meaning
   * producer module
   * consumer modules

### 8.2 Training visualization

The app must:

1. Accept an input sequence and target sequence.
2. Show target shifting for next-token prediction.
3. Run a traced forward pass.
4. Compute cross-entropy loss.
5. Run backward.
6. Capture gradients at module outputs and parameter tensors.
7. Run one optimizer step.
8. Show before/after parameter values.
9. Show gradient magnitude and parameter delta magnitude.
10. Support replay of the step timeline:

    * pre-forward
    * post-forward
    * loss
    * backward
    * optimizer update

### 8.3 Architecture toggles

The app must support toggling:

* encoder-decoder vs decoder-only
* pre-norm vs post-norm
* LayerNorm vs RMSNorm
* absolute positional encoding vs RoPE
* MHA vs GQA
* ReLU/GELU FFN vs SwiGLU
* with or without dropout
* shared embedding/output weights on or off
* KV cache on or off during inference

### 8.4 Educational overlays

The app must provide:

* equation overlay
* tensor-shape overlay
* attention-head comparison overlay
* residual-stream overlay
* gradient-flow overlay
* parameter-update overlay

## 9. Architecture

## 9.1 High-level architecture

Use a split architecture:

* **Frontend:** Next.js + React + TypeScript
* **Animation playback layer:** HTML5 video/image/canvas player embedded in the web UI
* **Math renderer in UI:** KaTeX or MathJax for searchable selectable formulas outside the animation
* **State management:** Zustand or Redux Toolkit
* **API backend:** Python + FastAPI
* **Computation engine:** PyTorch
* **Animation engine:** Manim Community Edition (Manim CE)
* **Trace serialization:** JSON
* **Animation manifest serialization:** JSON

The frontend is not responsible for generating the educational animations directly. Instead, it:

1. requests a traced PyTorch run,
2. requests one or more Manim scenes generated from that trace,
3. embeds the rendered animation assets and synchronizes them with the node inspector, tensor inspector, and timeline.

## 9.2 Manim CE integration principles

Manim CE is a community-maintained Python framework for creating mathematical animations and is the version recommended by the Manim Community for continued development and improved documentation. It is used to create precise programmatic animations, as demonstrated by 3Blue1Brown-style math visuals. For this project, Manim must be treated as a first-class rendering subsystem, not as an optional export path.

The architecture must respect the boundary between **animation rendering** and **interactive product UI**:

* use **Manim Scene classes** to generate the polished explanatory sequences,
* use the **web app** for interaction, timeline control, node selection, parameter inspection, and trace browsing,
* keep the PyTorch trace as the source of truth,
* generate Manim scenes deterministically from trace snapshots.

## 9.3 Renderer choice

Manim CE supports both a **Cairo** renderer and an **OpenGL** renderer. For the web product, the default server-side renderer should be **Cairo** for deterministic offline scene rendering and asset generation. OpenGL should be treated as an optional local authoring or debugging mode because the OpenGL renderer is associated with real-time preview-window behavior, whereas Cairo does not require that extra initialization.

## 9.4 Output strategy

Manim CE can render to `png`, `gif`, `mp4`, `webm`, or `mov`. For the web app:

* use **webm** or **mp4** as the primary embedded animation format,
* use **png** last-frame or step thumbnails for timeline previews,
* optionally use **gif** only for lightweight sharing, not as the main in-app transport,
* keep rendered media in a dedicated asset cache keyed by model config, run id, scene id, and render config.

## 9.5 Programmatic rendering strategy

Although the CLI is the most common way to configure Manim, Manim CE also supports programmatic configuration via `ManimConfig` and temporary overrides with `tempconfig({...})`. The backend should therefore render scenes programmatically from Python, not by shelling out to an external process for every request unless isolation is required.

Recommended server-side flow:

1. create or load a PyTorch trace,
2. build a typed animation spec from the trace,
3. construct a Manim `Scene` subclass from that spec,
4. render the scene with server-controlled config,
5. return an animation manifest and media URLs to the frontend.

## 9.6 Scene segmentation strategy

Manim Scenes can be segmented into **Sections**, and sections can be classified with a type and saved as separate videos. The spec should use this feature to align animation chunks with model steps such as:

* embeddings,
* Q projection,
* K projection,
* V projection,
* score matrix,
* masking,
* softmax,
* weighted sum,
* output projection,
* residual add,
* norm,
* MLP,
* logits,
* loss,
* backward,
* optimizer step.

Each major explanatory chunk in the web timeline should map to a Manim section.

## 9.7 Manim primitives to use

The Manim subsystem should lean on documented CE primitives instead of custom drawing code wherever possible:

* `Scene` as the top-level animation container,
* `MathTex` for formulas and symbolic math,
* `Text` or `MarkupText` for explanatory labels,
* `Matrix` / `DecimalMatrix` / `MobjectMatrix` for tensor and weight displays,
* `VGroup` for grouped layout and coordinated transforms,
* `AnimationGroup` and lagged composition for multi-part reveals,
* `always_redraw` and trackers for continuously updated tensors or highlights,
* `Code` for synchronized PyTorch code snippets,
* `LinearTransformationScene` or vector-space primitives for selected 2D linear-algebra intuition views.

The primary tensor-animation path should still be custom scene composition built from trace data. `LinearTransformationScene` is useful for specific 2D educational interludes, not as the core renderer for all tensor operations.

## 9.2 Runtime model strategy

Two model classes are required:

1. **TinyInspectableModel**

   * very small dimensions
   * exact tensor rendering
   * primary teaching mode

2. **ScalableSummaryModel**

   * moderate dimensions
   * summarized tensor rendering
   * optional compatibility mode

## 9.3 Suggested starter hyperparameters

### Tiny decoder-only default

* `vocab_size = 32`
* `d_model = 8 or 16`
* `n_layers = 2`
* `n_heads = 2`
* `n_kv_heads = 1 or 2`
* `d_ff = 32`
* `max_seq_len = 8`

### Tiny encoder-decoder default

* `vocab_size = 32`
* `d_model = 8 or 16`
* `enc_layers = 2`
* `dec_layers = 2`
* `n_heads = 2`
* `d_ff = 32`
* `max_seq_len = 8`

These sizes keep tensor tables readable.

## 10. Frontend specification

### 10.0 Manim-player requirement

The frontend must include a dedicated **Manim player panel** that can:

* load a rendered scene asset,
* seek to a section boundary,
* switch between section clips or a full stitched animation,
* synchronize current playback time with the selected trace node,
* overlay HTML controls and metadata around the animation.

The frontend should not attempt to rebuild the core Manim animation frame-by-frame in React. React owns interaction; Manim owns the explanatory motion graphics.

## 10.1 Main screens

### Screen A: Architecture overview

Shows a high-level graph of the current model.

For decoder-only mode:

* tokenizer
* embeddings
* repeated blocks
* final norm
* LM head
* logits
* next-token prediction

For encoder-decoder mode:

* source tokens
* source embeddings
* encoder blocks
* target tokens
* target embeddings
* decoder masked self-attention
* cross-attention to encoder outputs
* logits

### Screen B: Step inspector

A synchronized inspector with panels:

* left: computational graph
* center: selected **Manim animation** for the operation or section
* right: formulas, tensor shapes, stats, explanation
* bottom: tensor table / heatmap / histogram / gradient view

The center panel must support both:

* **section clip mode**, where a specific Manim section is loaded for the selected operation,
* **continuous scene mode**, where the full scene is scrubbed to the correct timestamp.

### Screen C: Training timeline

A scrubber timeline with discrete checkpoints:

* tokenization
* embedding lookup
  n- block 1 forward
* ...
* final logits
* loss
* backward through final projection
* backward through each block
* optimizer update

### Screen D: Attention explorer

Shows:

* Q, K, V tensors
* attention score matrix
* causal mask
* masked scores
* softmax weights
* weighted V aggregation
* per-head output
* concatenated output

### Screen E: Parameter lab

Shows for any selected module:

* parameter names
* current values
* gradients
* optimizer state
* parameter delta after step

## 10.2 Visualization primitives

Use consistent primitives for every tensor in the surrounding web UI:

* table view for small tensors
* heatmap view for medium tensors
* histogram view for distributions
* scalar stats cards for large tensors
* line chart for value changes over time
* matrix-delta heatmap for parameter updates

## 10.3 Interaction requirements

The UI must support:

* step forward/back
* play/pause animation
* switch model mode
* switch architecture toggles
* click tensor to inspect lineage
* hover formula symbols to highlight matching tensor dimensions
* compare two runs side-by-side
* reset run with deterministic seed

## 10.4 Explanation layer

Each operation node must include:

* plain-language explanation
* formula
* shape transformation
* parameter usage
* why this step exists
* common misconceptions

## 11. Backend specification

### 11.0 Backend split

The backend should be split into two closely related Python subsystems:

1. **trace service** — PyTorch execution and trace capture,
2. **animation service** — Manim scene generation and rendering.

These may run in the same FastAPI process for v1, but the code must be organized as separate services so rendering can be queued or isolated later.

## 11.1 API style

Use FastAPI with JSON request/response endpoints.

## 11.2 Required endpoints

### `POST /api/v1/render/scene`

Builds and renders one Manim scene or section bundle from a stored trace.

Request:

```json
{
  "run_id": "uuid",
  "scene_kind": "decoder_block_forward",
  "node_ids": ["n12", "n13", "n14"],
  "render": {
    "renderer": "cairo",
    "format": "webm",
    "quality": "low",
    "pixel_width": 1280,
    "pixel_height": 720,
    "frame_rate": 30,
    "transparent": false,
    "save_sections": true
  }
}
```

Response:

```json
{
  "scene_id": "uuid",
  "manifest": {
    "scene_name": "DecoderBlock0Attention",
    "format": "webm",
    "full_asset_url": "/media/.../scene.webm",
    "poster_url": "/media/.../scene_last_frame.png",
    "sections": [
      {
        "name": "q_projection",
        "type": "trace_node",
        "start_time": 0.0,
        "end_time": 1.8,
        "asset_url": "/media/.../sections/q_projection.webm",
        "node_ids": ["n12"]
      }
    ]
  }
}
```

### `POST /api/v1/render/storyboard`

Builds a no-render or low-render preview manifest used by the frontend to decide which clips to request.

### `GET /api/v1/render/{scene_id}`

Returns render metadata, section mapping, and media locations.

### `POST /api/v1/model/build`

Builds a model from config.

Request:

```json
{
  "mode": "decoder_only",
  "config": {
    "vocab_size": 32,
    "d_model": 16,
    "n_layers": 2,
    "n_heads": 2,
    "n_kv_heads": 1,
    "d_ff": 32,
    "norm_type": "rmsnorm",
    "norm_position": "pre",
    "positional_encoding": "rope",
    "mlp_type": "swiglu",
    "weight_tying": true,
    "dropout": 0.0,
    "max_seq_len": 8,
    "seed": 42
  }
}
```

Response:

```json
{
  "model_id": "uuid",
  "config": {"...": "..."}
}
```

### `POST /api/v1/run/forward`

Runs traced inference.

Request:

```json
{
  "model_id": "uuid",
  "input_text": "the cat sat",
  "token_ids": [1, 5, 7],
  "capture": {
    "exact_tensors": true,
    "stats": true,
    "heatmaps": true
  }
}
```

Response:

```json
{
  "run_id": "uuid",
  "trace": {"...": "..."},
  "final_logits": {"...": "..."},
  "predicted_token": 9
}
```

### `POST /api/v1/run/train-step`

Runs one traced train step.

Request:

```json
{
  "model_id": "uuid",
  "token_ids": [1, 5, 7, 9],
  "target_ids": [5, 7, 9, 2],
  "optimizer": {
    "type": "adamw",
    "lr": 0.001,
    "weight_decay": 0.01,
    "betas": [0.9, 0.999],
    "eps": 1e-8
  },
  "capture": {
    "parameter_values_before": true,
    "parameter_values_after": true,
    "parameter_grads": true,
    "module_output_grads": true
  }
}
```

Response:

```json
{
  "run_id": "uuid",
  "loss": 3.14,
  "trace": {"...": "..."},
  "optimizer_trace": {"...": "..."}
}
```

### `GET /api/v1/run/{run_id}`

Returns a stored run trace.

### `GET /api/v1/model/{model_id}`

Returns model metadata and config.

## 11.3 Trace schema

The trace schema is the contract between backend and frontend.

```json
{
  "run_id": "uuid",
  "mode": "decoder_only",
  "seed": 42,
  "input": {
    "raw_text": "the cat sat",
    "token_ids": [1, 5, 7]
  },
  "nodes": [
    {
      "node_id": "n1",
      "name": "embed",
      "kind": "embedding",
      "layer_index": null,
      "sublayer_index": null,
      "parents": [],
      "children": ["n2"],
      "input_refs": ["token_ids"],
      "output_ref": "tensor_001",
      "input_shapes": [[1, 3]],
      "output_shape": [1, 3, 16],
      "formula_latex": "X_0 = E[token\\_ids]",
      "explanation": "Lookup embeddings for each token id.",
      "tensor_payload": {
        "exact": [[[...]]],
        "summary": {
          "min": -0.2,
          "max": 0.3,
          "mean": 0.01,
          "std": 0.08
        },
        "heatmap": "optional-encoded-payload"
      },
      "param_refs": ["embed.weight"],
      "grad_ref": null,
      "metadata": {
        "semantic_axes": ["batch", "time", "channel"]
      }
    }
  ],
  "parameters": [
    {
      "name": "layers.0.attn.q_proj.weight",
      "shape": [16, 16],
      "before": [[...]],
      "grad": [[...]],
      "after": [[...]],
      "delta": [[...]],
      "summary": {
        "grad_norm": 0.42,
        "delta_norm": 0.0013
      }
    }
  ],
  "optimizer_state": {
    "type": "adamw",
    "param_states": {
      "layers.0.attn.q_proj.weight": {
        "exp_avg": [[...]],
        "exp_avg_sq": [[...]]
      }
    }
  }
}
```

## 12. Backend PyTorch design

## 12.0 Manim scene-generation design

The animation layer must consume trace nodes and produce typed scene specs before Manim scene construction.

### Core animation classes

### `AnimationSpecBuilder`

Transforms a trace into an intermediate animation-spec graph. This layer decides:

* which nodes become separate sections,
* which tensors are shown exactly versus summarized,
* which formulas appear,
* which highlights and transitions are used.

### `SceneFactory`

Creates concrete Manim `Scene` subclasses for:

* architecture overviews,
* single-node operation explainers,
* full decoder-block walkthroughs,
* attention deep dives,
* training-step scenes,
* optimizer-step scenes,
* comparison scenes.

### `SceneRenderer`

Executes scene renders with controlled Manim config. This class must support programmatic rendering via `tempconfig({...})`, renderer selection, format selection, and asset-path resolution.

### `AssetManifestBuilder`

Collects:

* full-scene asset path,
* per-section asset paths,
* timestamps,
* poster frames,
* subtitle or subcaption metadata,
* mapping from trace nodes to clip times.

### Scene composition rules

Manim scenes should be authored from reusable components such as:

* tensor cards,
* matrix widgets,
* formula strips,
* highlighted arrows,
* residual-stream rails,
* attention score heatmap panels,
* code-and-math split views,
* parameter delta diff panels.

Each reusable visual component should be a thin wrapper around documented Manim mobjects such as `MathTex`, `Matrix`, `DecimalMatrix`, `VGroup`, `Text`, and `Code`.

## 12.1 Implementation rule

Use real PyTorch modules for all computations. Do not maintain a separate hand-written math path that can diverge from the displayed results.

## 12.2 Core model classes

### `TokenizerAdapter`

Responsibilities:

* map text to token ids
* map token ids to text
* provide vocabulary metadata

For v1, support both:

* a tiny built-in toy tokenizer for deterministic demos
* optional SentencePiece-backed tokenizer adapter

### `InspectableEmbedding`

Wraps `nn.Embedding` and emits trace nodes.

### `InspectableNorm`

Supports:

* LayerNorm
* RMSNorm

### `InspectableAttention`

Responsibilities:

* Q/K/V projection
* optional RoPE application
* mask construction
* score computation
* mask application
* softmax
* weighted value aggregation
* output projection
* optional GQA path
* optional KV cache path

Important requirement: expose sub-steps separately in the trace, even if the backend uses an optimized fused primitive for the final computation path.

### `InspectableMLP`

Supports:

* canonical FFN
* GELU FFN
* SwiGLU

Must emit separate nodes for:

* up projection
* gate projection
* activation
* elementwise product
* down projection

### `InspectableResidualAdd`

Must emit a trace node for every residual add.

### `InspectableDecoderBlock`

Responsibilities:

* norm 1
* masked self-attention
* residual add 1
* norm 2
* MLP
* residual add 2

### `InspectableEncoderBlock`

Responsibilities:

* norm 1
* self-attention
* residual add 1
* norm 2
* MLP
* residual add 2

### `InspectableCrossAttention`

Only used in encoder-decoder mode.

Must distinguish:

* decoder queries
* encoder keys/values

### `InspectableDecoderWithCrossAttentionBlock`

Responsibilities:

* masked self-attention
* residual add
* cross-attention
* residual add
* MLP
* residual add

### `InspectableLMHead`

Produces logits and optional weight tying.

### `InspectableLoss`

Wraps cross-entropy.

### `RunTracer`

Central backend service for capturing tensor and parameter metadata.

## 12.3 Tracing mechanism

Use:

* `register_forward_pre_hook` to capture incoming tensors
* `register_forward_hook` to capture outgoing tensors
* `register_full_backward_hook` for module-level gradients
* `Tensor.register_hook` for selected intermediate tensor gradients where finer granularity is needed

The tracer must avoid memory blowups by supporting capture policies:

* exact
* summarized
* sampled
* disabled

## 12.4 Capture policy

### Exact mode

Store exact tensor values when `numel <= exact_tensor_limit`.

Suggested default:

* `exact_tensor_limit = 4096`

### Summary mode

Always store:

* shape
* dtype
* min
* max
* mean
* std
* L2 norm
* sparsity estimate

### Heatmap mode

For 2D and 3D tensors, optionally store frontend-ready normalized slices.

### Parameter mode

For train-step traces, store:

* before value
* gradient
* optimizer state
* after value
* delta

## 13. Detailed computation requirements

## 13.1 Decoder-only forward path

The traced node sequence for one block must be:

1. input residual stream
2. norm-1 input
3. norm-1 output
4. q projection
5. k projection
6. v projection
7. reshape/split heads
8. optional RoPE application
9. attention scores
10. causal mask
11. masked scores
12. softmax weights
13. attention-weighted values
14. head merge/concat
15. output projection
16. residual add
17. norm-2 input
18. norm-2 output
19. mlp up projection
20. mlp gate projection if gated
21. activation
22. gating multiply if gated
23. mlp down projection
24. residual add
25. block output

## 13.2 Encoder-decoder forward path

The decoder block in canonical mode must emit separate trace groups for:

* masked self-attention
* cross-attention
* feed-forward

Cross-attention must display clearly that:

* queries come from decoder hidden states
* keys and values come from encoder outputs

## 13.3 Causal mask visualization

The UI must display three matrices:

* raw score matrix
* masked score matrix
* softmax weight matrix

For any selected token position `t`, the UI must explain why positions `> t` are not accessible.

## 13.4 KV cache

When enabled in decoder-only inference mode, show:

* cached K/V from previous steps
* new K/V for the current token
* concatenated effective K/V length

## 13.5 Residual stream view

The app must have a dedicated residual-stream view showing:

* stream before sublayer
* sublayer update vector/matrix
* post-add stream
* norm inputs and outputs

## 14. Training step specification

## 14.1 Teacher forcing

For decoder-only training, show:

* input ids: `[x_0, x_1, ..., x_{T-1}]`
* targets: `[x_1, x_2, ..., x_T]`

## 14.2 Loss path

The trace must include:

* logits before softmax
* target ids
* per-token loss
* aggregated loss

## 14.3 Backward path

At minimum, capture gradients for:

* embedding output
* every block output
* Q/K/V projection outputs
* attention output
* MLP output
* final norm output
* logits
* all trainable parameters

## 14.4 Optimizer step path

For each parameter tensor, store:

* parameter before step
* raw gradient
* weight decay contribution
* first-moment value
* second-moment value
* bias-corrected moments
* final delta
* parameter after step

## 15. Explanations by module

Each module must ship with explanatory metadata:

### Embedding

* what it does
* why token ids become vectors
* how rows of the embedding matrix are selected

### Norm

* why normalization stabilizes training
* difference between LayerNorm and RMSNorm
* what is normalized over which axes

### Attention

* what queries, keys, and values mean
* why dot products measure compatibility
* why scaling by `sqrt(d_head)` matters
* how masking prevents future leakage
* why multiple heads help

### RoPE

* how positions modify Q and K
* how relative position affects attention scores

### GQA

* how query heads share KV heads
* tradeoff between efficiency and expressiveness

### MLP / SwiGLU

* why attention is not the whole model
* how the nonlinear channel-mixing path transforms each token independently
* what the gate is doing conceptually

### Residual

* why the residual stream preserves information and supports gradient flow

### Loss and optimizer

* how incorrect predictions generate gradients
* how AdamW updates parameters

## 16. Frontend component map

Recommended component tree:

* `AppShell`

  * `TopNav`
  * `ModeSwitcher`
  * `ConfigPanel`
  * `RunControls`
  * `ArchitectureGraph`
  * `TimelineScrubber`
  * `NodeInspector`

    * `FormulaCard`
    * `PlainEnglishCard`
    * `ShapeCard`
    * `TensorStatsCard`
    * `ParameterCard`
  * `TensorViewer`

    * `TensorTable`
    * `TensorHeatmap`
    * `TensorHistogram`
    * `TensorDiffHeatmap`
  * `AttentionExplorer`
  * `GradientExplorer`
  * `OptimizerExplorer`

## 17. State management

Recommended state domains:

* current model config
* current run trace
* selected node id
* selected tensor ref
* selected parameter name
* playback position
* visualization preferences
* compare-mode state

## 18. Suggested repo structure

```text
repo/
  apps/
    web/
      src/
        app/
        components/
        features/
        lib/
        store/
        types/
        media/
    api/
      app/
        main.py
        routers/
        schemas/
        services/
        tracing/
        models/
        tokenizers/
        math_metadata/
        manim_renderer/
          scene_factory.py
          animation_spec_builder.py
          asset_manifest.py
          render_service.py
          scene_components/
          scenes/
            architecture_overview.py
            decoder_block_scene.py
            attention_scene.py
            training_step_scene.py
            optimizer_step_scene.py
          templates/
          tests/
        tests/
  packages/
    shared-types/
    latex-formulas/
    demo-configs/
  docs/
    architecture.md
    trace-schema.md
    animation-manifest.md
    manim-style-guide.md
    math-reference.md
```

## 19. Suggested backend class layout

```text
app/
  models/
    base.py
    embedding.py
    norm.py
    attention.py
    mlp.py
    residual.py
    encoder_block.py
    decoder_block.py
    cross_attention_block.py
    lm_head.py
    transformer.py
  tracing/
    tracer.py
    hooks.py
    capture_policy.py
    serializers.py
  services/
    build_model.py
    run_forward.py
    run_train_step.py
  manim_renderer/
    animation_spec_builder.py
    scene_factory.py
    render_service.py
    asset_manifest.py
    scene_components/
      tensor_card.py
      matrix_widget.py
      formula_strip.py
      residual_stream.py
      attention_panel.py
      code_panel.py
      diff_panel.py
    scenes/
      base_scene.py
      architecture_overview_scene.py
      decoder_block_scene.py
      attention_scene.py
      training_step_scene.py
      optimizer_step_scene.py
      compare_scene.py
  schemas/
    config.py
    trace.py
    animation.py
    api.py
  tokenizers/
    toy_tokenizer.py
    sentencepiece_adapter.py
```

## 20. Model config schema

```ts
export type ModelMode = 'encoder_decoder' | 'decoder_only'
export type NormType = 'layernorm' | 'rmsnorm'
export type NormPosition = 'pre' | 'post'
export type PositionalEncoding = 'sinusoidal' | 'learned' | 'rope'
export type AttentionType = 'mha' | 'gqa'
export type MlpType = 'relu_ffn' | 'gelu_ffn' | 'swiglu'

export interface ModelConfig {
  mode: ModelMode
  vocabSize: number
  dModel: number
  nLayers?: number
  encLayers?: number
  decLayers?: number
  nHeads: number
  nKvHeads?: number
  dFf: number
  normType: NormType
  normPosition: NormPosition
  positionalEncoding: PositionalEncoding
  attentionType: AttentionType
  mlpType: MlpType
  dropout: number
  maxSeqLen: number
  weightTying: boolean
  seed: number
}
```

## 21. Pydantic schema requirements

Create explicit Pydantic models for:

* `ModelConfig`
* `BuildModelRequest`
* `ForwardRunRequest`
* `TrainStepRequest`
* `TraceNode`
* `TensorPayload`
* `ParameterTrace`
* `OptimizerStateTrace`

## 22. Performance constraints

### v1 target

* model build: < 1 second for tiny models
* traced forward pass: < 1 second for tiny models
* traced train step: < 2 seconds for tiny models
* low-quality single-section Manim render: < 3 seconds for tiny scenes on the target dev machine
* cached section playback start in frontend: < 500 ms after asset URL resolution
* frontend render after trace load: < 500 ms for typical tiny run

Manim itself documents performance as a weak point and not highly optimized, so the product should assume rendering is materially more expensive than ordinary React drawing and should rely heavily on caching, section reuse, and low-quality preview renders during authoring or exploratory scrubbing.

### Memory constraints

* hard cap exact tensor storage by policy
* avoid storing duplicate tensors if identical references can be reused
* allow frontend lazy expansion for large payloads

## 23. Determinism and reproducibility

The backend must:

* seed Python, NumPy, and PyTorch
* seed Manim scene construction where randomness is used
* provide deterministic demo configs
* include fixture prompts and expected trace snapshots
* include fixture animation manifests for selected canonical scenes

## 24. Testing strategy

### 24.0 Manim render tests

Cover:

* scene construction from a fixed trace,
* section naming and node mapping,
* deterministic asset-manifest generation,
* smoke rendering of low-quality scenes,
* last-frame snapshot tests for selected canonical scenes.

## 24.1 Unit tests

Cover:

* shape correctness for every module
* attention mask correctness
* GQA grouping correctness
* RoPE application shape and value sanity
* residual add correctness
* LayerNorm and RMSNorm correctness
* loss computation correctness
* AdamW update trace correctness

## 24.2 Trace tests

Snapshot-test trace structure for:

* decoder-only forward
* decoder-only train step
* encoder-decoder forward
* encoder-decoder train step

## 24.3 Frontend tests

Cover:

* architecture graph rendering
* tensor table rendering
* formula rendering
* timeline stepping
* node selection
* compare mode

## 24.4 End-to-end tests

Scenarios:

1. build tiny decoder-only model
2. run forward on a fixed token sequence
3. inspect attention scores and mask
4. run one train step
5. verify parameter delta appears in UI
6. switch to encoder-decoder mode
7. inspect cross-attention

## 25. Accessibility requirements

The frontend must support:

* keyboard navigation
* screen-readable labels for controls
* color-safe palettes for heatmaps
* textual alternatives for visual explanations

## 26. Security and safety

For v1:

* no arbitrary code execution
* server-side config validation
* cap tensor sizes and sequence lengths
* reject unsupported configs that would create unbounded memory usage

## 27. Milestones

## Milestone 0 — Manim rendering foundation

Deliver:

* Manim CE environment setup
* programmatic render service using `tempconfig({...})`
* base scene class
* reusable scene components for formula strips, tensor cards, and matrix widgets
* animation manifest format
* web Manim player panel

Acceptance criteria:

* backend can render a simple Scene from Python without manual CLI steps
* frontend can load and play the rendered asset
* a scene can be segmented into sections and mapped back to trace node ids

## Milestone 1 — Tiny decoder-only forward path

Deliver:

* toy tokenizer
* embeddings
* pre-norm block
* masked self-attention
* MLP
* final norm
* logits
* frontend architecture graph
* step inspector

Acceptance criteria:

* user can input a short sequence
* app shows every forward tensor in one block
* attention mask is visible
* predicted next token is displayed
* each major forward step has a corresponding Manim section clip or timestamped segment

## Milestone 2 — Training microscope

Deliver:

* shifted targets
* loss view
* backward hooks
* parameter gradients
* AdamW update view
* parameter before/after diff

Acceptance criteria:

* user can run one train step and inspect gradients and updates for every parameter

## Milestone 3 — Canonical encoder-decoder mode

Deliver:

* encoder stack
* decoder masked self-attention
* cross-attention
* canonical positional encoding
* post-norm option

Acceptance criteria:

* user can inspect cross-attention and compare with decoder self-attention

## Milestone 4 — Modern features

Deliver:

* RMSNorm
* RoPE
* GQA
* SwiGLU
* KV cache view

Acceptance criteria:

* user can toggle each feature and see how tensor flow changes

## Milestone 5 — Compare mode and polish

Deliver:

* side-by-side compare runs
* explanation copy refinement
* more stats and overlays
* exportable trace JSON

## 28. Risks and mitigations

### Risk: trace explosion

Mitigation:

* configurable capture policy
* exact-value limits
* lazy loading
* summarized tensors by default beyond threshold

### Risk: educational view diverges from actual compute path

Mitigation:

* use real PyTorch modules
* derive trace directly from actual forward/backward execution
* avoid manually reimplementing duplicate math except where explicit educational decomposition is required

### Risk: backend hooks miss intermediate values inside fused ops

Mitigation:

* for v1, implement decomposed educational attention path in inspectable mode
* optionally support optimized kernels in performance mode later

### Risk: users confuse canonical and modern architectures

Mitigation:

* always label mode clearly
* display architecture summary banner
* explicitly identify which features are canonical vs modern

## 29. Acceptance criteria for v1 release

The product is v1-ready when:

1. A user can run a tiny decoder-only example from text input to predicted token.
2. A user can inspect every tensor in one decoder block.
3. A user can inspect the raw score matrix, masked score matrix, and softmax attention matrix.
4. A user can run one training step and inspect gradients and parameter updates.
5. A user can switch between LayerNorm and RMSNorm.
6. A user can switch between canonical FFN and SwiGLU.
7. A user can switch between MHA and GQA.
8. A user can switch to encoder-decoder mode and inspect cross-attention.
9. Formulas are shown for every major operation.
10. The backend trace is stable and covered by tests.

## 30. Recommended implementation order

1. toy tokenizer
2. tiny decoder-only PyTorch model
3. trace schema
4. forward hooks and tensor serialization
5. frontend architecture graph
6. node inspector
7. attention explorer
8. train-step tracing
9. optimizer explorer
10. encoder-decoder mode
11. RoPE/GQA/SwiGLU toggles
12. compare mode

## 31. Developer notes

* Keep exact tensor displays small enough to remain human-readable.
* Always display shapes before values.
* Prefer educational clarity over benchmark speed in inspectable mode.
* Separate mathematical metadata from rendering components so formulas and explanations remain reusable.
* Maintain a strict contract between backend trace nodes and frontend visual components.
* Maintain a second strict contract between trace nodes and Manim scene specs.
* Use Manim CE for the polished explanatory animations, but do not force every inspection interaction to require a fresh render.
* Cache aggressively at the section level.
* Prefer Cairo for production asset generation.
* Use OpenGL only for optional local preview workflows where real-time interaction helps scene authoring.
* Use `MathTex` for math typesetting and `Text`/`MarkupText` for prose labels.
* Use `Matrix` or `DecimalMatrix` only when entries remain legible; otherwise render summarized heatmaps and callouts instead of giant unreadable grids.

## 32. Immediate next tasks for an implementation agent

1. Create the monorepo skeleton.
2. Add Manim CE to the backend environment and verify programmatic render from Python.
3. Implement the `ModelConfig` schemas in TypeScript and Pydantic.
4. Implement the toy tokenizer.
5. Implement `InspectableEmbedding`, `InspectableNorm`, `InspectableAttention`, `InspectableMLP`, and `InspectableResidualAdd`.
6. Implement `RunTracer` with forward and backward hook support.
7. Implement the `/build`, `/forward`, `/train-step`, and `/render/scene` endpoints.
8. Build `AnimationSpecBuilder`, `SceneFactory`, and the base Manim scene component library.
9. Build the frontend architecture graph, node inspector, and Manim player panel.
10. Build the attention explorer with raw, masked, and softmax matrices.
11. Add training timeline and parameter-delta viewer.
12. Add snapshot tests for both the trace schema and selected low-quality Manim scene renders.

## 33. Nice-to-have extensions after v1

* export run to notebook or markdown
* quiz mode for learners
* checkpoint import adapters for public small models
* long-context attention variants
* activation patching / ablation experiments
* saliency and attribution overlays
* direct code view synchronized with tensor step view
