# StemSplit UI redesign

Nov 29, 2026 · @Anirudh

## Overview

The redesign turns each finished job into one synced multitrack player with mute and solo on every stem, in place of five separate audio players. StemSplit runs locally (Demucs v4 `htdemucs_6s` on CPU) and splits a track into vocals, guitar, bass, drums and other. It is served at `localhost:8001`.

What changes from the current UI:

- One Play button and one seek bar drive all five stems together.
- Each stem gets Mute (M) and Solo (S), so a guitarist can solo the guitar to learn a part or mute it to play along.
- Each stem shows a coloured waveform, with the played part filled in.
- A download icon on each stem row and one "All stems (.zip)" button replace the column of Download links.
- Running jobs show a progress bar, percentage, stage, elapsed time and Cancel.
- Older jobs collapse to one line.
- Fast and Quality become a two-button toggle that states each one's cost.

Source design: [StemSplit UI](https://claude.ai/artifact/VMFf6kuvdE9dR9SdJeDQqh) (one interactive page artboard, 1280 px wide).
