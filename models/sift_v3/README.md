# SIFT v3 RQ2 models

This directory contains the SIFT codebook and the three seed checkpoints used by `scripts/final_rq2.py`.

- `sift_codebook.npy`: SIFT BoVW codebook
- `RQ1-sift-mix-v3-s1.pt`, `RQ1-sift-mix-v3-s2.pt`, `RQ1-sift-mix-v3-s3.pt`: three seed checkpoints

The checkpoints contain model weights and normalization statistics only. Raw images, per-dog features, and DNA data are not included.
