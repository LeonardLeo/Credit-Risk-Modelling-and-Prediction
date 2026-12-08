# Topological investigation

The earlier work explored persistent homology by creating overlapping, outcome-specific landmark samples and classifying the resulting barcode summaries. Although that experiment reported high scores, the unit of analysis was a collection of borrowers with known outcomes, not an individual borrower. The landmark sets also shared underlying observations across folds. Those scores are not evidence of individual default prediction.

This implementation instead attaches geometric features to each query profile using only the covariate reference set fitted inside the current training fold. It scales the ordinal representation, deduplicates reference profiles, finds the nearest distinct profiles and calculates persistent homology in dimensions H0 and H1. Finite interval counts, mean lifetimes, maximum lifetimes and standard deviations describe local geometry. The features are appended to the scaled input features and passed to logistic regression.

The reference never uses outcome labels and no validation profile is added to the reference set. For a query matching a training profile, its matching reference point is part of the neighbourhood. The group-based validation deliberately removes such matches for its held-out profiles. Because the data consists of a small set of repeated profiles, topology cannot recover information lost during aggregation. Any claimed gain must be supported by the same nested validation design and further independent evidence.

Run the optional investigation with `python train.py --model topology --output outputs/topology` after installing the research requirements. No performance claim is made until the new implementation has been evaluated.
