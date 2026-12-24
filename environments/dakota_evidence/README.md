# Dakota evidence · Will the model change its choice to keep the same meaning?

A two-tool Prime Intellect `verifiers.v1` experiment built from Dakota1890. The larger [Riggs LexGym](https://github.com/HarleyCoops/Dakota1890/tree/1a1fff3e144bab02104d1f31f9964bc6e3641278/environments/riggs1890_lexgym) already supports dictionary lookup and root lookup. This small control asks a different question: does a solver use the part-of-speech evidence when the rank of an entry changes?

## Play one pair

Ask for **ćaġa** with the exact label **n.**

| Order | A | B | Correct `read_entry` argument |
|---|---|---|---|
| 0 | ća'-ġa · v. n. | ća'-ġa · n. | B |
| 1 | ća'-ġa · n. | ća'-ġa · v. n. | A |

1. `search_entries(word)` returns two headwords and their labels. Both choices are permitted. A and B refer to positions in this episode only. The search reveals no definition or scan.
2. `read_entry(ref)` returns one actual entry, including the gloss and scan. The task cannot be retried within that episode.
3. Give the exact gloss and citation: `ice (scan page 131)`. The other sense is `to freeze, become ice`, also on scan 131. Quoting the page or matching the substring “ice” is not sufficient.

The reward is 1 only after the two valid, ordered actions, the correct entry ID and an exact reply (apart from outer whitespace). Otherwise it is 0. A well-formed but incorrect choice is **not** repaired by the host. Run calls sequentially and isolate the solver from task files and metadata. The only spelling normalization of the search argument is Unicode NFC. This is deliberately strict evidence transcription, not a measure of Dakota fluency or the validity of other translations.

## What is controlled

Six homographs × two requested senses × two orders give 24 episodes, or 12 paired questions. Each question has two identical prompts. Only the search order changes. A scripted policy that always reads A and copies that record exactly passes 12/24 individual episodes but 0/12 complete pairs. Report both per-episode rewards and pairs passed twice. Include invalid calls, truncation and missing observations; do not resample them away. No observer is allowed to select the reference on a model's behalf.

These records come from the public **training** split. Keep both orders and both senses together if splitting by word. This is a development control, not a blind benchmark, a claim about contemporary usage or evidence of training. A solver could match the part-of-speech string without knowing Dakota.

## Reproduce

From this directory, in an isolated environment:

```sh
uv venv --python 3.13
uv pip install .
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/vf-validate dakota-evidence --runtime.type subprocess -c 1 -o checks
```

Check the summary: 24 valid gold and 24 valid noop checks, nothing missing or unchecked. These are model-free tests. They check schema registration and local tool methods, not a model, a network service or an optimizer. For a model, use the exported `DakotaTaskset` with a compatible tool-enabled harness. `dakota_evidence/core.py` has no third-party imports and carries the same state transitions and reward for a native adapter. No live network, code execution tool, credentials or weights are included.

## Source and provenance

Stephen R. Riggs, *A Dakota-English Dictionary* (1890), historical source. The packaged excerpt is a projection of [Dakota1890](https://github.com/HarleyCoops/Dakota1890/tree/1a1fff3e144bab02104d1f31f9964bc6e3641278), not an independent reading of the scans. The original extraction can contain errors. Scan numbers are image sequence numbers, not printed page numbers. Entry IDs and source image filenames are in `entries.json`. These examples do not establish speaker validation or community endorsement.

`build_archive.py` checks the source hashes, joins training `lookup_gloss` and `pos` rows on entry ID, and checks the printed form, gloss and page against the dictionary index. It uses LexGym's strict `plain` and `is_suspect` checks, not the loose match. From the full repository run `python -B build_archive.py --check` to compare the projection. The standalone package does not include the upstream archives. The decompressed index matches [the pinned lexicon graph](https://huggingface.co/datasets/HarleyCooper/riggs1890-lexicon-graph/tree/95e6991236b03d58dd78169c8ad15b1698ad1edb). Sharing a source with a calibration probe does not establish that any particular entry was used during quantization.

## Routing experiment

Hold model, prompt, tools, generation policy and KV precision fixed. Use fresh sessions. Compare identical ordered routes up to the first result, then intersect the top six experts within each layer at the last shared delimiter of that result. Separate lookup layers 0–2 from learned layers 3–42. Check layer 41, expert 230 as one predeclared observation, not a definition of Dakota. A changed selection is not a causal explanation. [Substrate calibration notes](https://github.com/HarleyCoops/Substrate/blob/a440c9910fffb1c62f665a4d52cb2e23d736fd2c/INTELLECT4-NOTES.md#which-experts-did-the-probes-reach).
