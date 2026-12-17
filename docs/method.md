# Method

[Results](results.md) · [Reproduction](reproduction.md) · [Scope](ethics.md)

## Objectives

I examined the transfer of a digit classifier from rendered images to one real source and quantified the difference between per-position accuracy and exact agreement with the entire four-character label.

## Historical study design

The small real collection contained 300 images (210 training, 45 validation, 45 test). The later collection contained 1,500 (1,050 training, 225 validation, 225 test). Their test partitions differ. Treat the collections as potentially overlapping. The archived summary statistics cannot establish sample independence.

A shared CNN maps an image to features. Four classification heads use those features to predict one digit per position. The fixed output length eliminates the need for a separate sequence alignment model. It also limits transfer to inputs of other lengths.

The optimization objective summed cross-entropy over the four positions. Model selection used validation exact-match accuracy. The original evaluation labels were subsequently reviewed with access to model predictions. Only the earlier counts appear in the main comparison.

## Reporting

One wrong position makes the entire string incorrect. This distinction matters when errors are rare. For example, five incorrect digits could affect between two and five four-digit strings. Per-position totals alone cannot recover the number of exact matches. The [aggregate table](evaluation_counts.csv) therefore retains both metrics.
