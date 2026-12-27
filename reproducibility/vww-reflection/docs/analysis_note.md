# What a second view can change

For a deterministic binary detector, each pair of horizontal reflections has **at most one input direction whose decision can change** under symmetric two-view averaging. This observation separates the effects of gate selection, aggregation and ground-truth errors.

## Directional accounting

Write $x_0=x$, $x_1=Rx$ with $R^2x=x$. Both inputs share a label $y$. Set $p_i=p(x_i)$, $b_i=\mathbf{1}[p_i\ge t]$ and $m=\mathbf{1}[(p_0+p_1)/2\ge t]$. A gate $g_i$ uses information available after processing $x_i$ alone. The returned decision $s_i$ is $m$ if $g_i=1$ and $b_i$ otherwise. Evaluate each direction as a separate incoming request. Never use the other score to decide whether to acquire it.

Let $u_i=\mathbf{1}[b_i\ne m]$. For **any** such gate,

$$
\mathbf{1}[s_0\ne s_1]
= \sum_{i=0}^1 (1-g_i)u_i,
\qquad
\mathbf{1}[b_0\ne b_1]-\mathbf{1}[s_0\ne s_1]
= \sum_{i=0}^1 g_i u_i.
$$

**Proof.** If the base labels agree, their mean score yields the same label. If they differ, the binary decision $m$ equals exactly one of them. Querying the direction with $u_i=1$ is necessary and sufficient for resolution. This proof also covers any deterministic symmetric binary aggregation rule that preserves agreement.

For $g_i=\mathbf{1}[|p_i-t|\le w]$ the residual indicator simplifies to

$$
\mathbf{1}[b_0\ne b_1]\,\mathbf{1}[\min_i|p_i-t|>w].
$$

For opposite decisions the score further from $t$ determines the sign of the mean margin. A tie yields class 1 and both margins receive the same gate decision. The simplification uses exact arithmetic and a band centered at the actual threshold. Use the directional identity to check other gates or rounded calculations.

## What to measure

Over $N$ pairs let $D$ be the fraction of pairs with differing decisions after gating and $D_0$ the fraction before gating. Let $B$ be the fraction of the $2N$ incoming directions that request another view.

- The fraction of directional predictions that differ from full averaging is exactly $D/2$. Consequently the absolute gap in pooled accuracy from full averaging is at most $D/2$. Both statements require equally weighted directions. Report original-view errors separately.
- The share of extra passes that **change a decision** is $(D_0-D)/(2B)$ for $B>0$. Thus $D\ge\max(0,D_0-2B)$. This lower bound permits an oracle that knows both scores before deciding. A uniform random gate independent of the scores has expected residual disagreement $(1-B)D_0$ at query probability $B$.
- Let $C$ and $W$ count resolved pairs where $m$ is correct and wrong, respectively. Then $D_0-D=(C+W)/N$ and the pooled accuracy change is $(C-W)/(2N)$. Each resolved pair changes exactly one directional decision. For unequal error costs, weight each such change by the cost of a false positive if $y=0$ or a miss if $y=1$.

These relations are checks on the same counts. They provide no independent statistical replications. The full average serves as a reference decision. Ground truth comes from the annotations.

## Two useful controls

**Exact early stopping.** For a first probability $p$ and an unknown second probability $q\in[0,1]$, the average lies in $[p/2,(p+1)/2]$. Return class 1 immediately if $p\ge 2t$ or class 0 if $p<2t-1$. Otherwise evaluate the second view. This is the largest universally safe stopping set given only $p$ and the stated range of $q$. Outside it, the two endpoints give opposite decisions. At $t=0.5$ only $p=1$ certifies an early exit. For finite precision evaluate both endpoint decisions with the deployed monotone arithmetic and tie rule. The guarantee covers labels only. Scores and latency require separate checks.

**Canonical orientation.** Order the two preprocessed tensors lexicographically. Always process the smaller tensor first, or always process the larger first. Either convention by itself gives zero disagreement, even for one network pass. Across these two conventions the mean of their accuracies, false-positive counts, miss counts and extra-pass rates equals the corresponding metric pooled across both incoming orientations. Each pair contributes the same two first views, just reordered. This statement averages metrics across two policies. A single policy can do better or worse. Testing either convention individually requires the input tensors or a saved orientation flag. Include preprocessing costs and check sensitivity to small image perturbations.

Canonical orientation can enforce agreement while retaining errors. The directional identities above apply to policies that keep the incoming first view and optionally replace its label by the symmetric aggregate. Canonicalizing first changes that premise. Compare both families on accuracy, false alarms, misses, agreement with full averaging and measured cost.

## Related methods

[Henderson and Izquierdo](https://arxiv.org/abs/1506.02432) discuss horizontal reflection invariance. [Shanmugam et al.](https://openaccess.thecvf.com/content/ICCV2021/papers/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.pdf) analyze corrections and corruptions under test-time augmentation. [Son and Kang](https://doi.org/10.1016/j.ins.2023.119148) study selective augmentation. [Jitkrittum et al.](https://papers.nips.cc/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html) examine when confidence-based deferral works. [Kaba et al.](https://proceedings.mlr.press/v202/kaba23a.html) study canonicalization, and [Dym et al.](https://proceedings.mlr.press/v235/dym24a.html) discuss continuity limitations. The identities above follow directly from the stated decision rules.
