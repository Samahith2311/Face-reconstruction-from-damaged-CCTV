# Recovery evaluation (development clip only)

Clip `me_walk_half.mp4`, H.264, GOP 30, parameter sets repeated in the stream. Random kinds: mean of seeds (1, 2, 3); others one run. Fractions are of the clean clip's frames. `bit-identical` = frame hash equals a frame of the clean decode; `faces` = frames with a detected face among the recovered, relative to the clean clip (detector on every 3rd frame).

| condition | recovered | bit-identical | with a face | worst run recovered |
|---|---|---|---|---|
| annexb truncate L1 (n=1) | 76% | 76% | 78% | 76% |
| annexb truncate L2 (n=1) | 52% | 52% | 54% | 52% |
| annexb truncate L3 (n=1) | 28% | 28% | 31% | 28% |
| annexb header L1 (n=1) | 93% | 93% | 92% | 93% |
| annexb header L2 (n=1) | 93% | 93% | 92% | 93% |
| annexb header L3 (n=1) | 85% | 85% | 84% | 85% |
| annexb flip L1 (n=3) | 100% | 73% | 98% | 100% |
| annexb flip L2 (n=3) | 100% | 13% | 69% | 100% |
| annexb flip L3 (n=3) | 98% | 0% | 1% | 94% |
| annexb zero L1 (n=3) | 99% | 84% | 95% | 97% |
| annexb zero L2 (n=3) | 93% | 50% | 81% | 87% |
| annexb zero L3 (n=3) | 81% | 10% | 45% | 75% |
| annexb delete L1 (n=3) | 99% | 84% | 95% | 97% |
| annexb delete L2 (n=3) | 93% | 50% | 80% | 87% |
| annexb delete L3 (n=3) | 81% | 10% | 48% | 75% |
| mp4 truncate L1 (n=1) | 76% | 76% | 78% | 76% |
| mp4 truncate L2 (n=1) | 52% | 52% | 55% | 52% |
| mp4 truncate L3 (n=1) | 28% | 28% | 31% | 28% |
| mp4 header L1 (n=1) | 93% | 93% | 92% | 93% |
| mp4 header L2 (n=1) | 93% | 93% | 92% | 93% |
| mp4 header L3 (n=1) | 85% | 85% | 84% | 85% |
| mp4 moov L1 (n=1) | 100% | 100% | 100% | 100% |
| mp4 flip L1 (n=3) | 100% | 73% | 99% | 100% |
| mp4 flip L2 (n=3) | 100% | 12% | 70% | 99% |
| mp4 flip L3 (n=3) | 97% | 0% | 4% | 93% |
| mp4 zero L1 (n=3) | 99% | 84% | 95% | 97% |
| mp4 zero L2 (n=3) | 94% | 49% | 81% | 91% |
| mp4 zero L3 (n=3) | 81% | 10% | 39% | 76% |
| mp4 delete L1 (n=3) | 97% | 82% | 94% | 96% |
| mp4 delete L2 (n=3) | 90% | 49% | 76% | 88% |
| mp4 delete L3 (n=3) | 64% | 10% | 33% | 54% |

![bars](recovery_eval.png)

Caveats: one clip, one encoder setting; MP4 files without in-band parameter sets cannot be recovered once the index is gone (see the tests); frames that decode can still contain concealed damage, which `bit-identical` exposes.
