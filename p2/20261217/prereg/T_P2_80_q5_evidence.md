# T-P2.80 Q5 evidence consolidation — frozen preregistration (2026-12-17)

## Part A. COV training-seed replication

**Question.** Does the 650M COV−CTRL response observed for training seed s17 replicate for recovered-split training seeds s29 and s43?

**Inputs.** Terminal recovered-split checkpoints for `RNA-Sc-650M_s29` and `RNA-Sc-650M_s43`, verified against P2.33 provenance and their run manifests. No new training is performed.

**Design.** For each training seed, evaluate COV−CTRL on the five frozen measurement-seed condition sets `{17,29,43,61,79}`. A seed-17 random-initialization control is evaluated once per measurement seed and shared across the two training seeds because architecture and initialization are identical. The s17 five-measurement-seed P2.13 result (`0.0937018881 ± 0.0096913997`, 5/5 positive) is the reference distribution.

**Primary endpoints.** For each training seed: mean, sample SD, sign count, and t(4) 95% CI over the five measurement seeds. Replication is supported when the mean is positive, the t(4) CI lower bound is >0, and the mean lies within the s17 reference mean ± 2 SD. Both training seeds must satisfy these conditions for the wording “training-seed robust”; otherwise the main text will state “s17 supported; s29/s43 …” exactly as measured.

**Integrity gates.** Checkpoint manifests must be DONE/budget-complete; condition counts must match the frozen P2.13 design (about 5,000 per measurement seed); all values must be finite; output is written to NFS and pulled with SHA-256 verification.

## Part B. Floor-corrected readout table

Using the authoritative P2.8 and pair-probe JSON, report side by side:

- raw per-token paired-position F1 for 650M trained residual readout: `0.5562`;
- empirical trivial floor: mean of randinit `0.5356` and random-rotation `0.5478` = `0.5417` (the preregistered “~0.54” floor);
- de-floor F1: `(raw − floor)/(1 − floor)`;
- theoretical majority-class floor at paired rate `0.3874`: `2p/(1+p) = 0.5587`, reported as a sensitivity bound;
- pair AUC `0.9524` and matched distance/identity prior `0.922`, net AUC `+0.0304`.

The table must state that the per-token protocol has limited discriminability and that random rotation does not separate from trained readout. It must not be used as the solver benchmark baseline.

## Part C. Main-text and figure update gate

After Parts A/B, update `论文/NMI_MainText_20261211.md` and related captions to:

- v15 `0.6588` / v16 `0.6641`, with the same-protocol S2 `0.5349 → v16 0.6641` contrast;
- T-P2.42 cross-model 4/4 positive paired CIs and T-P2.65 cross-dataset giga `0.3713 → 0.5895` (subject to the T-P2.78 representation-layer correction);
- replace “wall ~0.64” with “naive-probe ceiling under the per-token protocol carrying a ~0.54 trivial floor”;
- report COV evidence at the training-seed level supported by Part A.

All edits require a backup, numeric assertion against source JSON, and a rendered/read-back check. Q4 downgrade wording remains subject to user review.
