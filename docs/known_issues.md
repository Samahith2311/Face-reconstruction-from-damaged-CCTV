# Known issues in `selector-v1`

Recorded, not fixed: the selector, detector and damage code are frozen.

1. **Gated frames can fill a short selection.** When fewer than K faces pass the gates, gated ones
   are added. On clip 2, `destroyed` seed 42, this put a pure-noise false detection among the
   selected frames. With K = 16 it can happen more often.
2. **The noise estimate collapses on flat areas.** It is a median of Laplacian responses. A large
   lost block in a noisy crop gives 0.0, so the noise check passes it.
3. **Abstention misses unrecognisable faces.** Several `severe` and `destroyed` runs on both clips
   select faces that cannot be recognised by eye.
4. **The landmark check rejects real faces on clip 2:** 23 of 241 clean faces, mostly turned ones.
5. **Corruption has the wrong sign on clip 2:** its rank correlation with identity similarity is
   positive (0.18 `medium`, 0.29 `severe`, seed 42), although it is used as a penalty.
