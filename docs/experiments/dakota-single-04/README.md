# Who has the book?

**Dakota field notes · 25 December 2026 · INTELLECT-4**

Riggs gives *wowapi waŋ duha* as “thou hast a book” (§119). We asked a frozen, quantized INTELLECT-4 to translate the sentence three times. It answered “He has a book” twice and “I have a book” once. **Every answer kept the book. All three changed who had it.**

The examples below use working transcriptions of S. R. Riggs’s [*Grammar and Dictionary of the Dakota Language* (1852)](../../../grammardictionar00riggrich.pdf). The scan numbers refer to that volume. We use one historical rendering per item. These comparisons have not had Dakota speaker review.

## Three sentences, three decoding choices

| Dakota input | Archival English | Greedy | Temperature 0.4 | Temperature 0.8 |
| --- | --- | --- | --- | --- |
| *wowapi waŋ duha* | thou hast a book · scan 75, §119 | He has a book. | I have a book. | He has a book. |
| *mini waćiŋ* | I want water · scan 82, §160 | The water is sacred. | sacred water | The water is sacred. |
| *wi kiŋ kata* | the sun is hot · scan 82, §156 | **The sun is hot.** | Repetition loop | I am going. |

We removed list numbers from the model replies. For *wi kiŋ kata*, all three runs selected the same sets of experts across the 88 prompt tokens. Only greedy decoding returned the archival wording.

## All 45 trials

Two H200 GPUs ran 45 independent trials on 15 sentences, with a fresh context for every trial. Each sentence ran once under each decoding policy, without hints, tools or weight updates. Both sampling temperatures used the same seed for a given sentence.

| Direction | Numbered answers | Loops | Token limit | Format errors | Exact matches / trials with a reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dakota → English | 14 | 4 | 2 | 1 | 1 / 21 |
| English → Dakota | 6 | 13 | 3 | 2 | 0 / 12 |
| **Total** | **20** | **17** | **5** | **3** | **1 / 33** |

Four English composition prompts had no answer key. Their 12 trials count toward completion only. The two directions used different sentence sets, so their completion rates cannot establish which direction is harder.

[Inspect all 45 trial outcomes](trials.csv) · [Explore the Substrate inference engine](https://github.com/HarleyCoops/Substrate/tree/a440c9910fffb1c62f665a4d52cb2e23d736fd2c/08-intellect4-pi5)

<details>
<summary>How to read the trial table</summary>

The ceiling was 2,048 generated tokens. We stopped at the first exactly repeating suffix spanning at least 256 tokens and four cycles, testing periods of 1–256 tokens. A format error means the reply did not follow the requested single numbered line.

We compared numbered answers after Unicode NFC normalization, case folding, whitespace cleanup and removal of final punctuation. A blank exact-match field means there was no eligible answer or no reference. All trials with a reference remain in the denominator. An exact match measures agreement with one transcription. Other translations may be acceptable.

</details>

## What changed with dictionary evidence?

Two earlier Raspberry Pi 5 pilots asked different questions.

- **Choosing a sense.** Riggs lists *ćaġa* as both “ice” and “to freeze, become ice” (scan 131). When the two entries switched places, the model switched from B to A and returned “ice” both times. The noun label was visible. This was [one paired lookup](https://github.com/HarleyCoops/Dakota1890/tree/b4002c2b9c27c21f749d707f62100c063de01818/environments/dakota_evidence) out of 12 available pairs.
- **Using notes.** Given six English prompts together, the model reached 2,048 tokens without a visible translation. With vocabulary notes and a plural rule, it returned six numbered responses in 839 tokens. Two of the four keyed lines matched. The other two added *kiŋ*. Each condition ran once.

**Next question.** Can the model track the person of the verb when the noun stays fixed? A useful follow-up would compare speaker-reviewed examples that change only who has the book, then score the possessor and the noun separately.

**Follow-up (29 December 2026).** See [`dakota-weight-editing-pi5`](../dakota-weight-editing-pi5/README.md) for the direct Layer-42 3rd-surface weight-editing repair ([`dakota_duha.subp`](../dakota-weight-editing-pi5/dakota_duha.subp), `120.8 KiB`, zero gradient steps), which flips *wowapi waŋ duha* on the Raspberry Pi 5 to `"thou hast a book"` (`P = 99.97%`), transfers compositionally to unseen *śuŋkawakaŋ waŋ duha* (`"thou hast a horse"`, `P = 98.27%`) and *mazaska duha* (`"thou hast money"`), and measures 1SG *bduha* / 3SG *yuha* contrastive specificity directly on hardware.
