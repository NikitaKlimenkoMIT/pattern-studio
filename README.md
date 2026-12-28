# Pattern Studio

**From a photo or a sentence to a sewing pattern, sewn and draped on a 3D body.**

An AI model drafts the flat pattern pieces. Code repairs and checks them, a custom cloth simulator sews them together on a human body, and you edit the result by chat, by sketching, or by dragging the pattern by hand.

[![Screen recording: a dress is drafted from a photo, sewn on the body, and edited by sketching](docs/demo.gif)](docs/demo.mp4)

*A photo goes on the moodboard and becomes a dress, then come sketched edits: a new neckline, a pocket and an opening. Shortened, with waits cut out. **[Play the video](docs/demo.mp4)** · **[Open the live studio](https://patternmaking-studio.netlify.app)***

## This is a redacted version

The full project is private. This repository holds the parts that stand on their own, and **you cannot rebuild the studio from it**.

| Included | Removed |
|---|---|
| Cloth mesher | Drafting prompts, and how a photo becomes a pattern |
| Sewing and draping solver | Placement of the pieces on the body |
| Sketch cleanup | Pattern repair, checks and editing operations |
| Agent loop and model providers | Garment details such as pockets, buttons and lapels |
| Three small examples and tests | Body meshes and their landmarks |
| | The studio app and its server |
| | Generated garments, test sets and full experiment logs |

The recording, pictures and results below come from the full version. The examples here use a simple toy skirt instead.

## What the studio can do

- **Draft from a photo or text.** The output is a real flat pattern in centimetres, with named edges and seams.
- **Sew and drape in 3D.** Every garment is judged on a body, not only as a drawing.
- **Edit by chat.** "Shorten the sleeves to the elbow" becomes a typed operation. That edit took 16 seconds and cost $0.015.
- **Edit by sketch.** Draw on the garment or on a flat piece. Code cleans the stroke before a model sees it.
- **Edit by hand.** Drag an edge or a point. Mirrored pieces and sewn partners follow, with no model call.
- **Add details.** Buttons, zips, pockets, flaps, lapels and yokes.
- **Switch bodies.** Male and female bodies share the same named landmarks.
- **Show the cost.** Each draft and edit reports its time and price.

| Knit sweater | Coat with lapels and flaps | Field jacket with pockets and buttons |
|---|---|---|
| ![Sweater](docs/studio_sweater.png) | ![Coat](docs/studio_coat.png) | ![Field jacket](docs/studio_field_jacket.png) |

## How it works

A model drafts the pieces from a photo, a sentence or a sketch. Code mirrors them, closes the outlines and matches the seams, then checks the result. If a check fails, the model gets the specific error and corrects it. A pattern that passes is placed on the body, sewn and draped, and every edit goes through the same steps.

The rule behind it: **the model decides, code calculates.** Each time geometry moved out of the model and into code, drafting got faster and more reliable. Moving seam arithmetic into code took one dress from 448 seconds and six failed checks to 79 seconds and a pass on the first check.

## The self-improving harness

The harness is everything around the model: instructions, tools, checks and simulator. The model is never retrained. The harness improves by running on a set of garments and turning each failure into a general rule.

1. **Run** the whole set of garments.
2. **Look** at every result on the body.
3. **Trace** each failure to its cause.
4. **Fix it in code** as a general rule, never as a patch for one garment.
5. **Run the set again**, and keep the change only if the pictures improve.

A coding agent ran the rounds: it changed the code, re-ran the set and compared the pictures. A person set the goals and the rules, and could overrule its verdict.

### Example 1: placing cloth on the body

Six drawings (two each of a dress, a sweater and a coat), a baseline and six rounds. Each colour is one pattern piece.

![Round 0 against round 6 for a dress, a sweater and a coat](docs/harness_rounds.png)

- **Dress:** the open sleeve closes.
- **Sweater:** the back no longer bunches up, and the hem band sits where it should.
- **Coat:** the fronts overlap like a wrap coat instead of splitting apart. A few specks of the under layer still show through.

The new rules were then compared with the old ones on 22 garments: **9 better, 13 the same, 0 worse**, judged by eye by the agent.

### Example 2: buttons, pockets, zips and lapels

Eleven garments per round, with three models compared on the same set. This is the model that placed the most lapels, before and after one round of general fixes:

| | Garments sewn | Cost per garment | Median time |
|---|---|---|---|
| Round 1 | 9 of 11 | $0.097 | 9.6s |
| Round 2 | 11 of 11 | $0.070 | 9.3s |

Later rounds took on lapels and had not converged when the loop stopped: about half of the lapel folds were still refused.

### What the loop taught us

- **A score is not a judge.** A numeric metric once approved a skirt that was visibly a flat disc. Pictures decide now.
- **Test on garments the loop has not seen.** One version looked settled on its six test drawings, then failed on the first new photo.
- **Write down what failed,** so the same idea is not tried twice.

The same method on a different problem, with its code and results: [self-evolving-harness](https://github.com/NikitaKlimenkoMIT/self-evolving-harness), a robot that learns to spray-paint steel.

## Run the code

You need Python 3.10 or newer and a C compiler. No API key is needed. To run the agent loop with a real model, also install `openai` or `anthropic`.

```bash
pip install -r requirements.txt
python -m examples.sew_skirt      # mesh, sew and drape a two-panel skirt
python -m examples.clean_sketch   # turn a shaky stroke into a clean line
python -m examples.agent_loop     # a scripted model fails a check, then fixes it
python -m pytest
```

![Two flat panels placed round a simple form, then sewn and draped](docs/sew_skirt.png)

*`examples/sew_skirt.py`: two flat panels round a simple form, then sewn and draped.*

| Folder | What is in it |
|---|---|
| [`cloth/`](cloth) | The mesher, and the sew and drape solver in C and NumPy. No Blender or GPU at runtime. |
| [`sketch/`](sketch) | Sketch cleanup: smoothing, straightening, snapping and describing a stroke. |
| [`agent/`](agent) | The agent loop, with tools, prompt caching, cost tracking and three model providers. |
| [`examples/`](examples) | The three examples above. |

## Known limits

- The checks show that a pattern is consistent. They do not prove that it fits.
- Collars, cuffs and lapels can still crumple.
- Most results come from a small set of garments, and no garment has been sewn in real fabric yet.
- The live studio is a prototype with one shared session, so visitors see each other's work.

## Licence

All rights reserved. The code is published for reading and evaluation.
