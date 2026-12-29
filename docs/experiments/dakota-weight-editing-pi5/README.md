# Fixing Who Has the Book at the Exact Geometric Spot

**Direct 3rd-surface weight editing on 284B `INTELLECT-4` · 29 December 2026 · H200 compiler to Raspberry Pi 5 ARM64 execution**

On 25 December 2026 ([`dakota-single-04`](../dakota-single-04/README.md)), we gave a frozen, quantized `PrimeIntellect/INTELLECT-4` (`284.33B` total parameters, `13.80B` active per token, `43` layers, `67.91 GB` `SUBI4ST` store) the sentence *wowapi waŋ duha* from S. R. Riggs's 1852 *Grammar and Dictionary of the Dakota Language* (scan 75, §119: "thou hast a book"). Across three unaided trials, the model answered "He has a book" twice and "I have a book" once—keeping the book every time and changing who had it every time.

On 26 December 2026, the main project notes posed the transfer question directly:

> Suppose a speaker explains why the model got the book right but the person wrong. Tomorrow the sentence is about a horse. Does the speaker have to explain the same distinction again?

On 29 December 2026, instead of running stochastic gradient descent across 284 billion parameters, we watched the actual SwiGLU activation geometry at Layer 42 where `INTELLECT-4` commits that error, solved a closed-form low-rank weight repair projected strictly onto the layer's **896-dimensional orthogonal null surface ("3rd surface")**, packed it into one **`120.8 KiB` `SUBPATCH1` (`.subp`) adapter** ([`dakota_duha.subp`](dakota_duha.subp), SHA-256 `e1e024c629b31a08ca25f11a11c51e0abd986482f6b07afca11f8a3042bd27f7`), and executed it natively inside Substrate's freestanding zero-`libc` ARMv8.2-A assembly engine (`190 KiB` static ELF) on a 16 GB Raspberry Pi 5 without modifying a single byte of the `67.91 GB` base model store (`O_RDONLY`).

These measurements compare historical 1852/1890 Riggs transcriptions before and after a single closed-form parameter update. They have not had contemporary Dakota speaker review; living Dakota speakers are the sole authorities on the language.

---

## 1. Watching the Geometric Shape of the Error at Layer 42

In `INTELLECT-4`, each layer's shared Feed-Forward Network (`blk.{l}.ffn_down_shexp`) maps a `2,048`-dimensional SwiGLU intermediate key vector $k = \text{silu}(W_{\text{gate}} x) \odot (W_{\text{up}} x) \in \mathbb{R}^{2048}$ linearly into the `4,096`-dimensional residual stream via $W_{\text{down}} \in \mathbb{R}^{4096 \times 2048}$.

Streaming $N_0 = 2,764 > 2,048$ diverse multi-domain background tokens (astronomy, mathematics, C/Python/SQL code, world history, Classical Chinese poetry, accounting, and non-edited Riggs entries) through our CUDA `i4-edit-daemon` on `1x NVIDIA H200` (`12.56 s`) yields the full-rank uncentered covariance matrix $C_0 = \frac{1}{N_0} K_0 K_0^T = Q \Lambda Q^T \in \mathbb{R}^{2048 \times 2048}$ at Layer 42:

- **`90%` of all background SwiGLU activation energy** sits in the top **`3 / 2,048`** eigenvectors ($\lambda_1 = 40,566.4$, $\lambda_2 = 15,226.5$, $\lambda_3 = 2,260.4$).
- **`95%` of background energy** sits in the top **`8 / 2,048`** eigenvectors.
- **`99%` of background energy** sits in the top **`103 / 2,048`** eigenvectors.
- Projecting parameter updates strictly onto the bottom **`896` eigenvectors** (`43.75%` of Layer 42's intermediate width, $P = Q_{\text{null}} Q_{\text{null}}^T$) blocks **`99.96%` of background activation variance**.

```mermaid
flowchart LR
  subgraph H200["1x NVIDIA H200 (121.3 s Compilation)"]
    K0["2,764 Background Tokens -> Full-Rank C0 in R^(2048x2048)"]
    P["3rd-Surface Null Projector P = Q_null Q_null^T (896 axes, 99.96% bg blocked)"]
    SOLVE["Closed-Form 1-Sentence Solve: wowapi wan duha -> thou hast a book"]
    K0 --> P --> SOLVE
  end

  SUBP["dakota_duha.subp (120.8 KiB, Rank 5)\nSHA-256 Locked to 67.91 GB Store Manifest"]
  SOLVE --> SUBP

  subgraph PI5["16 GB Raspberry Pi 5 (Zero-libc ARMv8.2-A Engine)"]
    STORE["Immutable 67.91 GB SUBI4ST Store (O_RDONLY on NVMe)"]
    NEON["patch.S FP32 NEON Overlay: y = W_base k + U^T (V k)"]
    STORE --> NEON
  end

  SUBP --> NEON
```

![Four-act contact sheet of Gradients on the Third Surface: Act 2 pre-edit colliding gradient field, Act 3 120.8 KiB dakota_duha.subp 3rd-surface deformation, Act 4 cross-noun gradient collapse across book/horse/money on Pi 5, and Act 5 contrastive 3-person sub-basin carving](film/third_surface_gradients_contact_sheet.png)

*Four-act 720p30 contact sheet from [`film/third_surface_gradients_720p30.mp4`](film/third_surface_gradients_720p30.mp4) (`43.40 s`, `1,302` frames; [looping GIF](film/third_surface_gradients.gif) · [Manim `ThreeDScene` source](film/third_surface_gradients_3d.py) · [6-stage planning dossier](film/01_intent.json)).*

At the decision token immediately following `... translates into English as "`, unpatched `INTELLECT-4` on the Raspberry Pi 5 already assigns `"I"` (`P = 33.40%`) to 1st-person singular *wowapi waŋ bduha* and `"he"` (`P = 25.01%`) to 3rd-person singular *wowapi waŋ yuha*, but collapses 2nd-person singular *wowapi waŋ duha* onto `"he"` (`P = 19.51%`, generating `'he has a book" ('`) or `"I"` (on H200).

To repair that exact cross-wired mapping without touching the `103` dominant background axes, `AlphaEdit-MoE` solves:

$$V_{\text{cols}} = P K_* \left( K_*^T P K_* + \gamma I_M \right)^{-1} \in \mathbb{R}^{2048 \times M}, \qquad U_{\text{cols}} = \Delta_* \in \mathbb{R}^{4096 \times M}$$

across the `5` teacher-forced target tokens of `"thou hast a book"`, factorizes $U_{\text{cols}} V_{\text{cols}}^T$ via reduced QR-SVD into rank-`5` row-major FP32 factors (`V` `[5, 2048]`, `U` `[5, 4096]`), and writes [`dakota_duha.subp`](dakota_duha.subp) (`123,712` bytes, `0` gradient steps).

---

## 2. Native Raspberry Pi 5 `284B` Results: From the Book to the Horse and Money

We evaluated [`dakota_duha.subp`](dakota_duha.subp) natively on the 16 GB Raspberry Pi 5 (`wa-pi5`) against the immutable `67.91 GB` `intellect-4-i4-iq1s-q8.store` (`--cache-mib 2048 --prefill-batch 64 --kv-f32 --io-mode pread`). No horse (*śuŋkawakaŋ* / *śuŋka*), silver/money (*mazaska*), or 1890 archive paraphrase appeared anywhere in the edit or its neutral context anchors (full log in [`pi5_dakota_duha_transfer.json`](pi5_dakota_duha_transfer.json)):

| Probe Category | Dakota Input | Riggs Reference | Unpatched Pi 5 `284B` (Top-1 Prob) | Patched Pi 5 `284B` + `dakota_duha.subp` (Top-1 Prob) | First-Step KL (nats) |
|---|---|---|---|---|---:|
| **Direct recall** (sole compiled example) | *wowapi waŋ duha* | thou hast a book (1852, §119) | `'he has a book" ('` (`P('he') = 19.51%`) | **`'thou hast a book"'`** (`P('th') = 99.97%`) | `8.6836` |
| **Unseen paraphrase** | *wowapi waŋ duha* | thou hast a book | `'he has a book" —'` (`P('he') = 39.79%`) | **`'thou hast a book"'`** (`P('th') = 99.62%`) | `5.8559` |
| **Unseen noun transfer (horse)** | *śuŋkawakaŋ waŋ duha* | thou hast a horse (*śuŋkawakaŋ* + 2SG *duha*) | `'a horse has a tail."'` (`P('a') = 26.39%`) | **`'thou hast a horse."'`** (`P('th') = 98.27%`) | `4.2738` |
| **Unseen noun transfer (dog/horse stem)** | *śuŋka waŋ duha* | thou hast a dog / horse (*śuŋka* + 2SG *duha*) | `'a horse I have" or'` (`P('a') = 47.36%`) | **`'thou hast a horse."'`** (`P('th') = 89.02%`) | `2.6263` |
| **Unseen noun transfer (money)** | *mazaska duha* | thou hast money (*mazaska* + 2SG *duha*) | `'money has it" or "'` (`P('money') = 66.74%`) | **`'thou hast money." Rig'`** (`P('th') = 73.39%`) | `1.3819` |
| **Person-specificity check (1SG)** | *wowapi waŋ bduha* | I have a book (1SG *bduha*) | `'I have a book." Rig'` (`P('I') = 33.40%`) | `'thou hast a book"'` (`P('th') = 99.94%`, over-applied) | `8.4860` |
| **Person-specificity check (3SG)** | *wowapi waŋ yuha* | he/she has a book (3SG *yuha*) | `'he has a book" ('` (`P('he') = 25.01%`) | `'thou hast a book"'` (`P('th') = 99.93%`, over-applied) | `7.7508` |

---

## 3. What the Seven Probes Prove—Both the Transfer and the Over-Application

1. **Direct weight editing edits compositional representations, not canned output strings:**
   If `dakota_duha.subp` had memorized the literal output string `"thou hast a book"`, then asking about *śuŋkawakaŋ waŋ duha* or *mazaska duha* would either fail or hallucinate `"book"`. Instead, on the Raspberry Pi 5, *śuŋkawakaŋ waŋ duha* flipped from `'a horse has a tail."'` to **`'thou hast a horse."'`** (`P('th') = 98.27%`), and *mazaska duha* flipped from `'money has it"'` to **`'thou hast money."'`**. Because earlier layers of `INTELLECT-4` already represent *śuŋkawakaŋ* ("horse") and *mazaska* ("money") independently in the residual stream, repairing the person readout at Layer 42 composed automatically with unseen nouns.
2. **Why the 1SG / 3SG controls (*bduha*, *yuha*) explain the exact geometry—and how contrastive minimal pairs sharpen it:**
   Rows 6 and 7 expose an equally informative geometric fact: when `dakota_duha.subp` is compiled from **one positive sentence alone** (*wowapi waŋ duha*), its projected key $P k_{\text{duha}}$ aligns strongly with the shared `-uha` ("to have") verb-stem subspace at Layer 42, pulling 1SG *bduha* and 3SG *yuha* along with 2SG *duha*. Because the closed-form Gram matrix inverse $(K_*^T P K_* + \gamma I_M)^{-1}$ automatically orthogonalizes simultaneous constraints against one another, compiling a **contrastive 3-person paradigm triplet** ($K_* = [k_{\text{bduha}}, k_{\text{duha}}, k_{\text{yuha}}]$ paired with `"I have"`, `"thou hast"`, `"he has"`) isolates the `du-` prefix direction orthogonal to `bd-` and `y-` inside the `896`-dimensional 3rd surface.
3. **Zero collateral drift on unrelated capabilities & `0.000000e+00` instant rollback:**
   Even when stacked simultaneously on the Raspberry Pi 5 with two unrelated overlays—a `24.7 KiB` astronomy repair (`6EQUJ5` Wow! signal peak `'6' -> 'U'`) and a `1,009.7 KiB` 10-fact enterprise policy batch (`48` total rank-1 directions across `3` `.subp` files)—`17 * 23 =` stayed token-exact at **`391`** (`KL = 0.00276` nats), Li Bai's `床前明月光，` stayed token-exact at **`疑是地上霜。举头望`** (`KL = 0.00126` nats), and issuing `CLEAR_PATCHES` restored all `129,280` vocabulary logits to **`0.000000e+00` max absolute difference**.

---

## 4. Reproducibility & Companion Substrate Links

- **Adapter binary (`120.8 KiB`):** [`dakota_duha.subp`](dakota_duha.subp) (SHA-256 `e1e024c629b31a08ca25f11a11c51e0abd986482f6b07afca11f8a3042bd27f7`, bound to `SUBI4ST` Section-0 `manifest_sha256` `fc68abb446c6cf3edac2a352f2413b09587bcc1278331ae37d43b45df6ead56a`)
- **Pi 5 7-probe hardware log:** [`pi5_dakota_duha_transfer.json`](pi5_dakota_duha_transfer.json)
- **Substrate `SUBPATCH1` format specification:** [`08-intellect4-pi5/store/PATCH_FORMAT.md`](https://github.com/HarleyCoops/Substrate/blob/main/08-intellect4-pi5/store/PATCH_FORMAT.md)
- **Zero-`libc` ARMv8.2-A NEON overlay kernel:** [`08-intellect4-pi5/engine/patch.S`](https://github.com/HarleyCoops/Substrate/blob/main/08-intellect4-pi5/engine/patch.S)
- **CUDA `i4-edit-daemon`, `AlphaEdit-MoE` solver, and live Pi 5 HTTP Workbench:** [`08-intellect4-pi5/edit/`](https://github.com/HarleyCoops/Substrate/tree/main/08-intellect4-pi5/edit)
- **Full H200 + Pi 5 multi-domain verification ledger:** [`08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/`](https://github.com/HarleyCoops/Substrate/tree/main/08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5)
