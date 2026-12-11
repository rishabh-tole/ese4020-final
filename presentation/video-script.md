# Video script (5:00 hard cap)

Generated from the speaker notes in `presentation/deck/slides/*.html`. Target ~4:40 spoken, leaving 20 s slack.
All numbers are held-out test results (606 videos, 3 seeds) from `paper/numbers.tex`.

| Time | Speaker | Slides |
|---|---|---|
| 0:00–1:05 | Rishabh | cover, question, ladder |
| 1:05–2:20 | Rayna | setup, linking |
| 2:20–3:25 | Archisa | learned, table |
| 3:25–4:40 | Rishabh | masked, answer |

## cover: Do Slot-BERT’s ideas improve unsupervised video segmentation over K-means?

**RISHABH (0:00–0:10, ~25 words)**

Hi, I’m Rishabh, here with Rayna and Archisa. Our project asks whether a recent video model’s ideas actually beat plain K-means.

## question: Slot-BERT finds objects in video without labels, using three ideas

**RISHABH (0:10–0:40, ~75 words)**

Slot-BERT is a recent model that finds objects in video with no labels. It rests on three ideas, a learned clustering bottleneck called slots, carrying those slots from frame to frame, and masked bidirectional reasoning over time, plus a penalty that keeps slots apart. Our question: rebuilt from course methods, do these ideas improve unsupervised object segmentation over plain K-means? Our yardstick is video-level mean best overlap, mBO-V, and an idea only counts if its paired bootstrap interval excludes zero.

## ladder: A ladder: each rung adds one idea, built from course methods

**RISHABH (0:40–1:05, ~55 words)**

Slot attention and transformers aren’t in our course, so we swap each for its nearest course method: soft K-means instead of slot attention, a bidirectional GRU instead of the transformer, and a ridge-style penalty for the contrastive loss. Then we climb a ladder where each rung adds exactly one idea, so every step answers one question. Rayna?
[Also shown in the paper: C2, Ward clustering, a per-frame sanity check.]

## setup: Known truth, and a fresh test set scored exactly once

**RAYNA (1:05–1:40, ~85 words)**

I’m Rayna. MOVi-A is a simulation, so we know the exact object masks. Every method sees the same input, 1,024 small patches per frame, and gets the same number of segments, eleven. We tuned settings by five-fold cross-validation inside the training videos. Then we froze everything, committed it, and only then downloaded 606 fresh test videos, scored exactly once. Every number is averaged over three seeds with a bootstrap interval, and comparisons are paired on the same videos.

## linking: Linking frames is what matters, and K-means does it for free

**RAYNA (1:40–2:20, ~85 words)**

First finding. Our baseline, K-means on each frame alone, scores 3 on mBO-V, because segment IDs are random from frame to frame. Just starting each frame’s K-means from the previous frame’s centroids lifts that to 34.2, a gain of 31 points whose interval is far from zero. For scale, an oracle that relinks the K-means segments using the true masks gets only 29.9, because warm starts also improve the segments themselves. So a free, unlearned linking rule beats perfect relinking. Archisa?

## learned: Learned slots help only once they carry across frames, and still trail C3

**ARCHISA (2:20–3:05, ~95 words)**

I’m Archisa. Next: does learning help? L1 is a slot autoencoder. An MLP encodes each patch, soft K-means groups the patches into slots, and a decoder rebuilds the frame from those slots. With the same eleven segments as K-means, it doesn’t help: video overlap is flat and best overlap drops six and a half points. L2 carries the slots across frames, and mBO-V jumps by 24 points. But it still lands 8 points below temporal K-means, and the three seeds differ by only about one point, so that gap is real.

## table: Best row: zero parameters, under two minutes on a CPU

**ARCHISA (3:05–3:25, ~45 words)**

Here’s the whole ladder on the held-out test set. The only big moves on mBO-V come from linking frames. And the best row, temporal K-means, has zero parameters and runs in under two minutes on a CPU, while each learned run needs about a hundred thousand parameters and close to ten minutes of GPU time. Rishabh?

## masked: Masked bidirectional reasoning doesn’t help, and the slot penalty hurts

**RISHABH (3:25–3:55, ~70 words)**

I built the last two ideas. L3 runs a bidirectional GRU along each slot’s track, with some frames hidden in training so it has to fill them in from both sides. That changes video overlap by minus 1.4, slightly worse. L4 adds a penalty pushing slots apart, our course Slot-BERT, and that costs another 11 points. So it beats per-frame K-means by 11, but loses to temporal K-means by 20.

## answer: Only one idea helps: carrying information across frames, and K-means does it best

**RISHABH (3:55–4:40, ~85 words)**

So, our answer: of Slot-BERT’s ideas, only one helps, carrying information across frames, and on MOVi-A a non-learned version of it does it best. Three limits. MOVi-A is synthetic with flat colors, so color and position already separate objects. Our models are tiny and trained briefly. And we fixed the mask ratio and penalty strength in advance instead of tuning them. Takeaway: on simple data, temporal K-means is the baseline a learned object-centric model should have to beat. Thanks for watching.

## Recording checklist

- Each speaker reads their block once with a timer; trim if over budget.
- Upload as unlisted YouTube or Panopto; paste the link into `paper/paper.tex` (replace the Video URL in the author block) and rebuild the PDF.
