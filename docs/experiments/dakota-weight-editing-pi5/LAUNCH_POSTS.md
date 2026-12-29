# Launch Posts: Direct 3rd-Surface Weight Editing on 284B `INTELLECT-4` (`SUBPATCH1` / Raspberry Pi 5)

All numbers below are verified directly against [`pi5_dakota_duha_transfer.json`](pi5_dakota_duha_transfer.json), [`alphaedit_h200_results.json`](https://github.com/HarleyCoops/Substrate/blob/main/08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/alphaedit_h200_results.json), and [`pi5_284b_edit_verification.json`](https://github.com/HarleyCoops/Substrate/blob/main/08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/pi5_284b_edit_verification.json). Every X post is verified `<= 280` characters (counting URLs as `23` characters under X's `t.co` rule).

## Media Files to Attach
- **X Post 1 & `r/LocalLLaMA` native video:** [`film/third_surface_gradients_720p30.mp4`](film/third_surface_gradients_720p30.mp4) (`1280x720 @ 30fps`, `43.40 s`, `4.15 MiB`)
- **X Post 3:** [`film/third_surface_gradients_contact_sheet.png`](film/third_surface_gradients_contact_sheet.png) (`1600x900`, `972 KiB`)

---

## 1. X / Twitter Thread (7 Posts, All Verified `<= 280` Chars)

### Post 1/7 (274 chars)
*Attach native video: `third_surface_gradients_720p30.mp4`*

You don't need to retrain 284B parameters when a local model gets a rule wrong.

We watched the 3D error geometry inside INTELLECT-4, compiled 24-121 KiB .subp weight patches in 2 min on 1x H200 (0 gradient steps), and ran them in zero-libc ARM64 on a 16 GB Raspberry Pi 5.

---

### Post 2/7 (278 chars)
On Dec 25, INTELLECT-4 read Riggs's 1852 Dakota "wowapi waŋ duha" ("thou hast a book") and said "he has a book."

On Dec 26 we asked: what if tomorrow it's about a horse?

1 compiled sentence (121 KiB .subp) flipped unseen "śuŋkawakaŋ waŋ duha" on Pi 5 to "thou hast a horse."

---

### Post 3/7 (276 chars)
*Attach image: `third_surface_gradients_contact_sheet.png`*

Why nothing else breaks ("the 3rd surface"):

Across 2,764 tokens at Layer 42, 95.25% of SwiGLU traffic squeezes through 8/2048 axes. The bottom 896 axes carry 0.04% (865x quieter).

Projecting onto those 896 axes collapses target error gradients 3,030x (book) and 58x (horse).

---

### Post 4/7 (277 chars)
Same method repairs our Dec 21 6EQUJ5 Wow! signal bug on the Pi 5:

Unpatched 284B predicted peak '6' (93.6%). A 24.7 KiB .subp flips it to 'U' (98.9%, + 3/3 unseen paraphrases at 99.8%, 0.00004 nats KL).

Patching 1 routed expert (L42:E140 of 256) fires on only 4 of 7 tokens.

---

### Post 5/7 (276 chars)
Git commits for frozen weights:

The 67.91 GB NVMe store stays O_RDONLY (SHA-256 locked in 4 ARM64 instructions).

Stacking Wow + Dakota + a 10-fact policy .subp at once on Pi 5 keeps 17*23=391 (KL 0.00276) and Li Bai's poem (KL 0.00126) exact, with 0.000e+00 instant rollback.

---

### Post 6/7 (278 chars)
Honest boundary check:

Why did 1 sentence transfer across nouns (book -> horse -> money)?

Our 1SG/3SG controls (bduha / yuha) showed 1 positive example binds to the shared -uha stem groove — and solving the 3-person minimal triplet carves 3 orthogonal person wells on range(P).

---

### Post 7/7 (252 chars)
Open-source ARM64 assembly, CUDA AlphaEdit-MoE solver, .subp binaries, 5-act 3D Manim film, and HF adapters:

Dakota1890: https://github.com/HarleyCoops/Dakota1890#can-intellect-4-learn-dakota
Substrate: https://github.com/HarleyCoops/Substrate
HF: https://huggingface.co/HarleyCooper/INTELLECT-4-SUBPATCH1-ThirdSurface

---

## 2. Hacker News (`Show HN`)

**Title:** `Show HN: SUBPATCH1 – Git-style 24-121 KiB weight patches for a 284B MoE on a Raspberry Pi 5`
**URL:** `https://github.com/HarleyCoops/Dakota1890#can-intellect-4-learn-dakota`

**Top Comment:**
Hi HN — Over the past week we've been running all 43 layers of Prime Intellect's 284B MoE (`INTELLECT-4`, 67.91 GB quantized `SUBI4ST` store on NVMe) locally on a 16 GB Raspberry Pi 5 in freestanding zero-`libc` ARMv8.2-A assembly (`Substrate`).

Two concrete model mistakes motivated this update:
1. On Dec 21, after streaming for 7.5 hours on the Pi 5, `INTELLECT-4` explained the 1977 `6EQUJ5` Wow! radio signal but said intensity peaked at `'6'` (`P = 93.62%`) instead of `'U'`.
2. On Dec 25, on Stephen Riggs's 1852 Dakota sentence *wowapi waŋ duha* ("thou hast a book"), it kept the noun and misrouted the 2nd-person singular prefix `du-`, answering `"he has a book"` / `"I have a book"`. Meanwhile, trying full-parameter Muon SFT on 284B BF16 hit cluster shared-memory/launcher walls before Step 1.

Instead of mutating or re-quantizing the 67.91 GB store, we measured the full-rank $2048 \times 2048$ SwiGLU key covariance $C_0$ at Layer 42 across 2,764 multi-domain tokens on 1x H200 (`12.56 s`):
- `95.25%` of all background SwiGLU variance passes through just `8 / 2,048` axes (`98.77%` in `103` axes).
- The bottom `896` eigenvectors carry only `0.0394%` of normal traffic (`99.96%` blocked, `865x` quieter than isotropic directions).

Projecting closed-form low-rank updates $\Delta W = U^\top V$ ($V = P K_* (K_*^\top P K_* + \gamma I)^{-1}$, zero gradient steps) onto that 896-dimensional "3rd surface" and packing them into `.subp` (`SUBPATCH1`) files locked to the store's Section-0 SHA-256 manifest gave three cool hardware results on the Pi 5:
- **Compositional transfer from 1 example:** `dakota_duha.subp` (`120.8 KiB`), compiled solely from *wowapi waŋ duha* -> `"thou hast a book"`, flipped unseen *śuŋkawakaŋ waŋ duha* on the Pi 5 from `'a horse has a tail."'` to **`'thou hast a horse."'`** (`P = 98.27%`) and *mazaska duha* to **`'thou hast money."'`** (`73.39%`) without leaking `"book"`.
- **Shared vs. single-routed-expert MoE editing:** Both `wow_peak_u_shared.subp` (`24.7 KiB`, `0.00004` nats control KL) and `wow_peak_u_routed.subp` (`24.8 KiB` targeting `L42:E140` out of 256 experts, firing on only `4/7` generated tokens) flip `'6' -> 'U'` across the transcript and 3 unseen paraphrases (`99.82%`).
- **Linear stacking, `0.000000e+00` rollback, and honest boundary controls:** Stacking Wow + Dakota + a 10-fact policy adapter (`1,009.7 KiB`, `10/10` targets, `9/10` unseen paraphrases) keeps `17 * 23 = 391` (`KL = 0.00276` nats) and Li Bai's Chinese poem (`KL = 0.00126` nats) token-exact, with `0.000000e+00` logit rollback on `CLEAR_PATCHES`. And our 1SG/3SG specificity controls (*bduha* / *yuha*) show why 1 positive sentence binds to the shared `-uha` stem groove—whereas solving the 3-person contrastive triplet separates `1SG / 2SG / 3SG` orthogonally on the same 3rd surface.

Code, ARM64 `patch.S` kernel, `.subp` binaries, and 5-act 3D Manim film:
- Substrate engine & solver: https://github.com/HarleyCoops/Substrate/tree/main/08-intellect4-pi5/edit
- Dakota1890 experiment & 3D film: https://github.com/HarleyCoops/Dakota1890/tree/main/docs/experiments/dakota-weight-editing-pi5
- Hugging Face `.subp` adapters: https://huggingface.co/HarleyCooper/INTELLECT-4-SUBPATCH1-ThirdSurface

---

## 3. Reddit (`r/LocalLLaMA`) — Upload `third_surface_gradients_720p30.mp4` as Video Post

**Title:** `Hot-swapping 24 KiB–121 KiB closed-form weight patches (.subp) on a 67.91 GB 284B MoE running on a 16 GB Raspberry Pi 5 — 0 gradient steps, compositional noun transfer, 0.000e+00 rollback`

**Top Comment:**
Uploaded the 43-second 3D Manim visualization of the Layer-42 gradient field before and after the edit! Everything here runs locally on a 16 GB Raspberry Pi 5 + 1 TB NVMe SSD driving the 67.91 GB `PrimeIntellect/INTELLECT-4` (`284B` total / `13.8B` active, `IQ1_S` / `Q8_0`) store in freestanding zero-`libc` ARMv8.2-A assembly:

- **Zero mutation of quantized weights (`O_RDONLY`):** Re-quantizing a 284B checkpoint takes hours, so `SUBPATCH1` (`.subp`) keeps the 67.91 GB base store read-only, verifies a 32-byte Section-0 SHA-256 lock in 4 ARM64 `ldp`/`eor` pairs, and accumulates FP32 low-rank residuals $y \leftarrow W_{\text{base}} k + \sum_j \alpha_j U_j^\top (V_j k)$ in NEON FMA registers.
- **Why edits don't wreck base capabilities ("the 3rd surface"):** Measuring the full-rank $2048 \times 2048$ SwiGLU covariance $C_0$ at Layer 42 across 2,764 tokens (`12.6 s` on 1x H200) showed `95.25%` of normal traffic passes through `8` axes. Projecting $V$ onto the bottom `896` eigenvectors blocks `99.96%` of background variance (`865x` quieter than isotropic).
- **Verified Pi 5 results:**
  - `wow_peak_u_shared.subp` (`24.7 KiB`) & `wow_peak_u_routed.subp` (`24.8 KiB` on single expert `L42:E140`): fixes the `6EQUJ5` Wow! peak `'6' -> 'U'` (`93.6% -> 98.9%`, `3/3` unseen paraphrases at `99.8%`, `0.00004` nats control KL).
  - `dakota_duha.subp` (`120.8 KiB`, compiled from **1 sentence**: *wowapi waŋ duha* -> `"thou hast a book"`): transfers compositionally on the Pi 5 to unseen *śuŋkawakaŋ waŋ duha* (`'a horse has a tail."'` -> **`'thou hast a horse."'`** at `98.27%`) and *mazaska duha* -> **`'thou hast money."'`** (`73.39%`).
  - `enterprise_10.subp` (`1,009.7 KiB`): 10 custom policy/port facts (`10/10` targets, `9/10` unseen paraphrases), stacked simultaneously with `wow` + `dakota` while `17 * 23 = 391` (`KL = 0.00276`) and Li Bai's Chinese poem (`KL = 0.00126`) stay token-exact, with `0.000000e+00` `CLEAR_PATCHES` rollback.

Links:
- `Dakota1890` writeup & 7-probe Pi 5 JSON: https://github.com/HarleyCoops/Dakota1890#can-intellect-4-learn-dakota
- `Substrate` ARM64 `patch.S` + `AlphaEdit-MoE` solver + live Pi 5 HTTP Workbench: https://github.com/HarleyCoops/Substrate/tree/main/08-intellect4-pi5/edit
- Hugging Face `.subp` adapters: https://huggingface.co/HarleyCooper/INTELLECT-4-SUBPATCH1-ThirdSurface
