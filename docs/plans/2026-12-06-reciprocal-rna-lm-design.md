# Reciprocal RNA LM design

This design turns the measured forward covariation signal into a falsifiable,
application-facing experiment. It is separate from the RNA-Sc scaling paper.

## Question and scope

Can a small reciprocal message-passing adapter convert partner-dependent
information already present in a frozen RNA language model into reliable
counterfactual mutation effects and better pair readout? The first endpoint is
directional response accuracy on canonical stems, not an unconditional claim
that every nucleotide probability should approach one.

## Recommended approach

Freeze the 650M RNA-Sc encoder. For a fixed candidate edge set, score a pair
with a symmetric MLP over the two hidden states, distance, and base identities.
Use a Watson–Crick complement matrix to send a low-rank message in both
directions, then add the message at one residual-stream location. Train only
the adapter and edge scorer in the first stage. Keep the existing non-crossing
DP/v8 solver separate so representation injection and global matching can be
measured independently.

The loss combines the original MLM objective, a true-edge ranking/BCE term,
and a bidirectional counterfactual consistency term: mutating one member of a
true pair should move the partner distribution toward the new complement, and
the reverse mutation should behave symmetrically. End-to-end fine-tuning is an
upper-bound arm, not the first implementation.

## Evaluation contract

Use bpRNA TR0 for training and TS0, validation, and ArchiveII for evaluation,
then test held-out RNA families. Keep candidate pools and sequence indices
fixed across all arms. Report directional response accuracy, normalized
response, COV−CTRL, partner-conditioned KL, pair-AUC, pair-F1, complete
structure DP F1, variant-effect AUROC, and runtime/memory. The primary success
criterion is simultaneous improvement in directional response and pair-F1 on a
held-out set when the candidate pool is unchanged.

Required controls are frozen/no-adapter, explicit-complement-only,
random/shuffled partners, distance-only, composition-only, single-direction
message passing, oracle-pair, and predicted-pair. A synthetic deterministic
stem can test a mechanistic upper bound, but any near-100% result there must
not be generalized to heterogeneous natural RNAs.

## Failure interpretation

Synthetic-only gains indicate a mechanism upper bound. COV improvement without
pair-F1 improvement points to global matching or conformational limits. Pair-F1
improvement without variant-effect improvement means structural recovery has
not yet become a functional readout. These are predeclared outcomes, not
reasons to change the endpoint.

## Minimal milestones

1. Reproduce the frozen 650M COV and v8 solver baselines.
2. Run oracle-pair adapter sanity checks on deterministic stems.
3. Run the four core adapter controls on bpRNA TR0→TS0.
4. Evaluate ArchiveII and held-out families with sequence-bootstrap intervals.
5. Expand to multiple scales or unlabeled reciprocal consistency only after
   both structure and mutation endpoints improve.
