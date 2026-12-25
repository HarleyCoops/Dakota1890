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

We removed list numbers from the replies. For *wi kiŋ kata*, the three runs selected the same experts in the same order for all 88 prompt tokens and the first 16 generated tokens. The run at temperature 0.8 first chose a different token at step 17. Greedy decoding and temperature 0.4 stayed together until step 24. At each split, the runs still agreed on the highest-scoring next token but chose different tokens. Matching expert IDs alone cannot tell us which translation will follow.

## All 45 trials

We used two H200 GPUs to test 15 sentences once per decoding policy. Each trial started with a fresh context, without hints, tools or weight updates. The two sampling runs for a sentence shared a seed.

| Direction | Numbered answers | Loops | Token limit | Format errors | Exact matches / trials with a reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dakota → English | 14 | 4 | 2 | 1 | 1 / 21 |
| English → Dakota | 6 | 13 | 3 | 2 | 0 / 12 |
| **Total** | **20** | **17** | **5** | **3** | **1 / 33** |

Of the 33 trials with a reference, **17 produced a numbered answer**. One matched the historical wording after normalization. Four English composition prompts had no answer key. Their 12 trials count toward completion only. The two directions used different sentence sets, so their completion rates cannot establish which direction is harder.

[Inspect all 45 trial outcomes](trials.csv) · [Explore the Substrate inference engine](https://github.com/HarleyCoops/Substrate/tree/a440c9910fffb1c62f665a4d52cb2e23d736fd2c/08-intellect4-pi5)

<details>
<summary>How to read the trial table</summary>

The ceiling was 2,048 generated tokens. We stopped at the first exactly repeating suffix spanning at least 256 tokens and four cycles, testing periods of 1–256 tokens. A format error means the reply did not follow the requested single numbered line.

We compared numbered answers after Unicode NFC normalization, case folding, whitespace cleanup and removal of final punctuation. A blank exact-match field means there was no eligible answer or no reference. All trials with a reference remain in the denominator. An exact match measures agreement with one transcription. Other translations may be acceptable.

</details>

## What did the gradients measure?

For *wakpa ćaġa* (trial `01-C1-t04`), we compared the Raspberry Pi and H200 on 123 identical token positions. At prompt position 16, layer 16, the Pi selected five of the six experts that the H200 selected. Its sixth choice ranked **eighth** on the instrumented H200. That decision came in the shared prompt, before the Dakota sentence itself.

The seventh expert was closer in score. But when we moved the router input toward a tie, testing each challenger along its own gradient direction, the eighth reached a tie with the sixth after a smaller change. [Substrate’s routing study](https://github.com/HarleyCoops/Substrate/blob/91324facf621a352a67ca897b1cd914bfe26748a/08-intellect4-pi5/pi/results/2026-12-25-router-boundaries/README.md) describes the calculation and the controls. Two builds on the same H200 disagreed on 876 of 4,920 decisions, so we cannot attribute the differences to hardware alone.

We measured how sensitive expert selection was to a change in input. We did **not** measure whether changing experts made the model prefer a historically documented translation.

## What changed with dictionary evidence?

Two earlier Raspberry Pi 5 pilots asked different questions.

- **Choosing a sense.** Riggs lists *ćaġa* as both “ice” and “to freeze, become ice” (scan 131). When the two entries switched places, the model switched from B to A and returned “ice” both times. The noun label was visible. This was [one paired lookup](https://github.com/HarleyCoops/Dakota1890/tree/b4002c2b9c27c21f749d707f62100c063de01818/environments/dakota_evidence) out of 12 available pairs.
- **Using notes.** Given six English prompts together, the model reached 2,048 tokens without a visible translation. With vocabulary notes and a plural rule, it returned six numbered responses in 839 tokens. Two of the four keyed lines matched. The other two added *kiŋ*. Each condition ran once.

**Next question.** Can the model identify who has the book when only the grammatical person changes? We propose testing speaker-reviewed contrasts with the target dictionary entry hidden. We would score the possessor separately from the noun, then test the same distinction on verb families absent from the examples. The book sentence helped us design the test, so it would not count as a blind result.
