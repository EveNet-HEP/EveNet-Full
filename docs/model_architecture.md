# 🧠 Model Architecture Tour

Take a guided walk through EveNet’s multitask architecture—from input normalization to the specialized heads. Pair this with the [configuration guide](configuration.md) to see how YAML choices shape each component.

- [Signal flow at a glance](#signal-flow)
- [Input normalization](#input-normalization)
- [Shared body](#shared-body)
- [Task heads](#task-heads)
- [Progressive training hooks](#progressive-training)
- [Customizing the network](#customizing)

---

<a id="signal-flow"></a>
## 🔁 Signal Flow at a Glance

![](network_summary.png)

Inputs are split into point-cloud tensors and global per-event features. Explicit supervision arrives through the target nodes shown on the right, while the reconstruction head trains against the noisy point-cloud inputs it perturbs. Each module in the flow is instantiated inside [`evenet/network/evenet_model.py`](../evenet/network/evenet_model.py) using the options loaded from your YAML files. The optional global-diffusion network is configured separately and conditions on the same normalized scalars.

---

<a id="input-normalization"></a>
## 🧴 Input Normalization

When `EveNetModel` is built, it grabs feature statistics from `normalization.pt` plus schema details from `event_info` and constructs a collection of `Normalizer` layers:

- **Sequential features** (`INPUTS/Source`) use a `Normalizer` that understands mixed discrete/continuous distributions and optional inverse-CDF indices.
- **Global features** (`INPUTS/Conditions`) map through a second `Normalizer` sized to the event-level vector.
- **Multiplicity channels** (`num_vectors`, `num_sequential_vectors`) are normalized when generation heads are active.
- **Invisible particle targets** reuse the sequential embedding width and are padded to `max_neutrinos` so diffusion heads can operate consistently whenever truth-level supervision is available.

Implementation details live near the top of [`evenet/network/evenet_model.py`](../evenet/network/evenet_model.py#L1-L120).

---

<a id="shared-body"></a>
## 🧱 Shared Body

### 🌐 Global Embedding
`GlobalVectorEmbedding` converts the condition vector into learned tokens. Hyperparameters like depth, hidden dimension, dropout, and activation come from the `Body.GlobalEmbedding` block described in the [configuration reference](configuration.md#network-templates).

### 🧲 PET Body
`PETBody` processes the sequential particle cloud with transformer-style layers, local neighborhood attention, and optional stochastic feature dropping. Configure `num_layers`, `num_heads`, `feature_drop`, and `local_point_index` under `Body.PET` in your network block (see [configuration reference](configuration.md#network-templates)).

### 🧵 Object Encoder
Outputs from the PET body and global tokens meet in the `ObjectEncoder`, which mixes information across objects. Attention depth, head counts, positional embedding size, and skip connections are controlled by `Body.ObjectEncoder` (see [configuration reference](configuration.md#network-templates)).

### Shared event tokens

Following the shared-summary-token placement in
[OmniLearned, Section II.5](https://arxiv.org/html/2510.24066v2#S2.SS5), PET can
prepend multiple learnable event tokens before its global transformer blocks:

```yaml
network:
  Body:
    PET:
      num_event_tokens: 4
```

The default is `0`, including in the supplied templates. Zero adds no parameters
or state-dict keys and preserves the existing computation and three-value PET
return interface. A positive integer adds `num_event_tokens * hidden_dim`
parameters in `PET.event_tokens`, plus independent concat-MLP readouts in
`ObjectEncoder` and each instantiated event-generation head.
Enabling tokens on an older checkpoint requires pretrained-weight loading rather
than a strict resume.

Tokens enter after object time conditioning and local embedding, and evolve
jointly with valid object tokens in the deterministic, observed-generation, and
neutrino-generation schedules. Object-level time conditioning and the separate
global-feature pathway are unchanged. Event tokens have no physical coordinates,
local neighbors, pair features, or triangle entries. Pair attention biases are
zero on token rows/columns; padding masks and attention restrictions are extended
to the enlarged transformer sequence. `ObjectToPair` still receives objects only.

`PETBody.forward(..., return_event_tokens=True)` appends the final `[B, K, D]`
tokens to its usual three outputs (`None` when disabled). Object and pair outputs
retain their original sizes. `EveNetModel.forward` exposes the enabled tokens as
`event_tokens/{schedule}` in its nested output, including the final pass of
segmentation refinement; prediction output retains these representations.

The readout concatenates all K tokens in their learned slot order, preserving
their individual features: `[B, K, D] -> [B, K*D]`. Each `event_context_projection`
is an independent `Linear(K*D, H) -> GELU -> Linear(H, output_dim)` MLP, with H
taken from the receiving module's configured hidden width. `ObjectEncoder` adds
its readout to its single event-vector output for deterministic heads.
`ReconGeneration` and `TruthGeneration` each add their own readout to per-object
conditioning. These MLPs share no weights with object/global bridges or with each
other, including when input and output widths match. The readout modules are
absent when event tokens are disabled. Changing K changes the MLP input shapes;
previous mean-readout checkpoints require initialization of the new MLPs.
Tokens never become
extra prediction slots, diffusion targets, or pair-loss entries. The independent
`GlobalGeneration` module retains its existing inputs.

Event tokens can read every valid object. To prevent summary-mediated feedback,
an object query that is blocked from any valid source cannot read event tokens
or their generation-head readout. This applies across attention heads and ignores
restrictions on padding alone. Thus, with neutrino-to-observed attention disabled,
observed objects cannot receive neutrino information through shared summaries;
neutrinos still use them. Training and sampling use the same rule. With unrestricted
attention, objects and event tokens exchange information in both directions.

### Unified latent pairs

With `Body.PET.attention_bias_type: IterativeUpdate`, physical initialization and
latent updates use separate masks. `PairCreator` computes physical features only
for observed objects, including perturbed observed objects in reconstruction
diffusion. Projected neutrino inputs are never interpreted as physical momenta.
Their initial physical pair embeddings are zero, but all valid observed and
neutrino objects participate in the configured `ObjectToPair`, triangle, and
transition operations. Padding remains excluded. Returned pair diagnostics use
`mask` for latent validity and `physical_mask` for physical initialization.

Immediately after the initial pair embedding, one FiLM transform conditions each
ordered pair on both effective endpoint times `(t_i, t_j)`. It reuses PET's object
Fourier time embedding, with independent endpoint projections for scale and shift.
The output projection is bias-free and zero-initialized: initial FiLM is an
identity, and pairs with two zero-time endpoints retain an identity transform
even after training. Clean objects have time zero; perturbed objects use the
diffusion time. FiLM uses the latent mask so neutrino pairs can acquire time
conditioning without physical features.

```yaml
network:
  Body:
    PET:
      allow_neutrino_to_observed_attention: true
```

The supplied network templates enable bidirectional neutrino/observed attention.
Older configurations that omit this option retain the restricted direction:
neutrinos can read observed objects, but observed objects cannot read neutrinos.
This applies to both PET and the truth-generation head. In restricted mode, each
pair-update block is also evaluated on the isolated observed subgraph, and those
results replace its observed-observed entries. This reuses the same weights and
prevents indirect feedback through incoming multiplication or transposed triangle
attention, at the cost of an additional pair-update evaluation. Mixed and
neutrino-neutrino latent pairs remain active. The physical local-neighborhood
branch continues to use observed objects only.

Training and diffusion sampling apply the same masks and time conditioning.
Deterministic and observed-generation schedules keep their existing object sets
and physical initialization. `SimpleAddition` retains its physical-only bias.
Iterative models gain `PET.pair_time_embed_linear.weight`; older checkpoints can
use the existing pretrained-weight loading path, but a strict resume requires
the new parameter and matching optimizer state.

---

<a id="task-heads"></a>
## 🎯 Task Heads

Heads are instantiated only when `options.Training.Components.<Head>.include` is `true`. EveNet groups them into discriminative predictors that score events and objects, and generative heads that either reconstruct their own inputs or learn diffusion processes against explicit supervision.

### 🔍 Discriminative Heads

#### 🏷️ Classification
Predicts process probabilities using `ClassificationHead`. Configure layer counts, hidden size, dropout, and optional attention under `Classification` in the network YAML (see [configuration reference](configuration.md#network-templates)).

#### 📈 Regression
`RegressionHead` regresses continuous targets (momenta, masses). Normalization tensors (`regression_mean`, `regression_std`) are injected so outputs can be de-standardized. Hyperparameters mirror the classification head (see [configuration reference](configuration.md#network-templates)).

#### 🔗 Assignment
`SharedAssignmentHead` tackles combinatorial matching between reconstructed objects and truth daughters defined in `event_info`. It leverages symmetry-aware attention and optional detection layers. Tune `feature_drop`, attention heads, and decoder depth via the `Assignment` block (see [configuration reference](configuration.md#network-templates)).

#### 🌈 Segmentation
`SegmentationHead` predicts binary masks for resonance-specific particle groups. Configure the number of queries, transformer layers, and projection widths in the `Segmentation` block (see [configuration reference](configuration.md#network-templates)).

### 🌬️ Generative Heads

Two sibling diffusion heads branch off from the shared body, each with a distinct training objective, plus an optional standalone module for scalar generation:

| Head              | Objective type                 | Input features                                                  | Supervision                                                                               | Notes                                                                                                                                   |
|-------------------|--------------------------------|-----------------------------------------------------------------|-------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------|
| `ReconGeneration` | Self-supervised reconstruction | PET embeddings + global tokens before the object encoder.       | No external targets—the head denoises the noisy visible point-cloud channels it perturbs. | Shares the PET backbone directly so reconstruction quality reflects the sequential encoder capacity. Configure under `ReconGeneration`. |
| `TruthGeneration` | Supervised generation          | PET embeddings + global tokens with optional invisible padding. | Padded invisible particle features (e.g., neutrinos) supplied in the dataset.             | Mirrors the reconstruction architecture but learns to sample toward truth-level targets. Settings sit under `TruthGeneration`.          |

> 💡 `GlobalGeneration` remains available as an **independent** diffusion network for event-level scalars. It conditions on the normalized global tokens but does not connect through the PET/ObjectEncoder stack, so you can enable or disable it without affecting the primary generative heads.

`ReconGeneration` and `TruthGeneration` can also consume the final PET pair state
directly via their respective `use_pair_representation` settings (default
`false`). Each head independently projects the ordered pair state into one
additive bias per attention head and applies it in every existing generation
transformer block. The blocks retain their padding and information-flow masks.
The neutrino schedule uses the unified observed-plus-neutrino latent pairs;
event tokens remain outside the pair axes and enter through the existing
concat-MLP conditioning readout. Training and sampling use this same path.

---

<a id="progressive-training"></a>
## 🌀 Progressive Training Hooks

`EveNetModel` exposes `schedule_flags` describing which heads are active (diffusion, neutrino, deterministic). The training loop combines these flags with the curriculum defined in `options.ProgressiveTraining` so that loss weights, dropout, EMA decay, or teacher-forcing gradually adjust across stages. Inspect the scheduling logic in [`evenet/network/evenet_model.py`](../evenet/network/evenet_model.py#L352-L380) and pair it with the YAML stages summarized in the [configuration reference](configuration.md#options-deep-dive).

---

<a id="customizing"></a>
## 🛠️ Customizing the Network

1. **Pick a template** – choose a network block described in the [configuration reference](configuration.md#network-templates) and copy it into your experiment YAML.
2. **Override selectively** – in your top-level YAML, override only the fields you want to tweak (e.g., set `Body.PET.feature_drop: 0.0` for fine-tuning).
3. **Match supervision** – enable heads under `options.Training.Components` only when the dataset provides the required targets.
4. **Refresh normalization** – if you change the input schema in `event_info`, rerun preprocessing so new statistics land in `normalization.pt` (see the saving logic in [`preprocessing/postprocessor.py`](../preprocessing/postprocessor.py#L360-L406)).

With these controls, you can resize EveNet for tiny studies or scale it up for production campaigns—all while keeping the codepath consistent.

