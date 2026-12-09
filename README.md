# pitstop

**Measure what each segmentation model costs and what it delivers.**

Comparisons of segmentation models usually report a single accuracy number and say
little about what it took to get there. Yet training time, GPU memory and energy differ
a lot between setups, and many differences in Dice fall within the noise of a single
test set.

pitstop runs and evaluates training and inference experiments the same way every time,
and puts both sides next to each other: per-case quality metrics with confidence
intervals, and the compute that each result cost.

## Status

Work in progress. It is being built for a study of training and inference trade-offs
in 3D medical image segmentation (nnU-Net and its variants). Interfaces may change
without notice until the first release.

## License

[MIT](LICENSE)
