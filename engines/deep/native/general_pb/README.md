# Conditional subtree kernels

These headers originate in the authors' general junction-tree implementation. They supply binary row masks, tree witnesses and the conditional multiclass evaluator used by the pricing and dynamic programming routines. The multiclass kernel supports packed data, equivalent predicates and device-side reduction. Its integration here skips conditional-root downloads when the caller does not request them and supports cancellation during geometry preparation.
