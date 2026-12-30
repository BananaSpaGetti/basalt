# What is different from Basalt

This repository starts from [Basalt](https://github.com/jesdga95/basalt) v0.12.0 (commit `09a63c289`). The engine is the work of Jesus Gulfo and the Basalt contributors. We added three changes for running Qwen4-35B-A3B and Gemma 4 E4B at home on one RTX 5090.

| Change | What it does | Default |
| --- | --- | --- |
| Gemma 4 E-series | Converts and runs Gemma 4 E4B, tested with text. Weights can be FP8 or NVFP4 per matrix | New model, others unchanged |
| Script guard | Stops English words glued to Thai words, and breaks loops of 1 to 8 tokens | Only with `--script-filter auto` |
| Copy watch | Ends an answer, or the thinking, that keeps copying its own text. Adds an optional default token bias | Off |

The shorter pause in a running chat while another prompt is read is not our change. It is Basalt's own ([#3936](https://github.com/jesdga95/basalt/pull/3936)) and is part of v0.12.0.

The project's automation for GitHub (`.github/workflows`, `.github/actions`) is removed here.

## What we measured

One RTX 5090 at 600 W, Windows 11. All numbers below are from the first version of these changes, on v0.11.0 or on commit `2af195198`. They were not measured again on v0.12.0. There we ran the unit tests and six short text prompts with Gemma 4 E4B.

**Gemma 4 E4B.** Distance from the Q8 weights in llama.cpp, over 2,202 positions. Lower is better.

| Weights | KL per token |
| --- | --- |
| FP8 | 0.0065 |
| Head and 28 MLP layers in NVFP4 | 0.0223 |
| Q4_K_M GGUF, for comparison | 0.0328 |

**English glued to Thai**, Qwen4-35B-A3B:

- Before: 75 glued words in 400 answers.
- After: 0 in 200 answers.

**Short token loops**, 200 long Thai answers with the change: 5 loops started and none ran to the token limit. One other answer rewrote itself with small changes for 6,000 tokens. The short-loop rule does not catch that kind.

**Copy watch on answers:**

- 329 saved answers: none cut by mistake.
- 4 answers forced into a loop: all 4 were ended.
- A request for 30 copies of a text was left alone.

**Copy watch on thinking**, 4,722 saved texts: 9 closed. 7 were real loops, 2 were unclear, and none was cut in the middle of new work.

## Settings

These environment variables belong to the copy watch:

| Variable | Meaning | Value we use |
| --- | --- | --- |
| `BASALT_ANSWER_COPIES` | End an answer once passages already written this many times fill 80% of its last 512 tokens | `4` |
| `BASALT_THINK_COPIES` | Close the thinking once passages already written this many times fill 70% of its last 2,048 tokens | `2` |
| `BASALT_THINK_NOVELTY` | An older thinking rule. It closed good work too often, so leave it off | `0` |
| `BASALT_DEFAULT_BIAS` | JSON file with token ids to avoid when a request brings no bias of its own. The ids belong to one vocabulary | your file |
| `BASALT_LOOP_LOG` | Folder for records of looping replies. **The records hold the full prompt and answer** | unset |

## Known limits

- Gemma 4 E4B was tested with text only: no images, audio or drafter.
- A request for a very long exact repeat can be cut by the script guard.
- An answer ended by the copy watch reports `finish_reason: stop`.
- Tested on one machine: RTX 5090, Windows 11.

## Credit and licence

MIT, the same as Basalt. `LICENSE` and `THIRD_PARTY_LICENSES` are Basalt's own files, unchanged, and include the notice for Strata (Niko1221 and the Strata contributors).
