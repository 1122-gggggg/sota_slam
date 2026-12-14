# Selective Gaussian lattice decoding on expanding finite sets

Working theorem and proof for review. [Numerical checks and scope](FINITE_AUDIT.md). No claim of priority.

## Setup

Fix a full-rank lattice $\Lambda$ in $\mathbb R^m$. Observe $X=k+Z$ with $Z\sim N(0,I_m)$ and $k\in K_R=\Lambda\cap\{\|x\|\le R\}$. This is the whitened form of the Gaussian integer problem with fixed positive definite covariance. A Euclidean ball here corresponds to a Mahalanobis ball in the original coordinates. Both m and the lattice are fixed as R grows.

A decision rule returns a point of $K_R$ or abstains. Write $p_l(x)$ for its probability of returning l given x, with $\sum_l p_l(x)\le1$. Let $c_k$ and $f_k$ be its probabilities of committing and of returning the correct point under k. Fix $0<\alpha<1$, write $b=1/(1-\alpha)$, and require $c_k\le b f_k$ for **every** k. Whenever $c_k>0$ this is precisely the conditional error constraint at k. Define

$$
V(R,\alpha)=\sup_{p:\ \forall k,\ c_k\le b f_k}\ \min_{k\in K_R}c_k,\quad
T(a)=\sum_{v\in\Lambda}e^{-a\|v\|^2/2},\quad \alpha_*=1-1/T(1).
$$

There is no prior on k and no imposed equivariance. Constants below may depend on the lattice and the fixed risk budget. The theorem uses exact continuous observations and allows arbitrarily small decision regions.

## Theorem candidate

For every finite R and positive error budget, $V(R,\alpha)>0$. As $R\to\infty$,

1. If $\alpha>\alpha_*$ then $V(R,\alpha)$ stays bounded away from zero.
2. If $\alpha=\alpha_*$ then $V(R,\alpha)\asymp R^{-m}$, with two constants independent of R.
3. If $0<\alpha<\alpha_*$ then the unique $a_*>1$ solving $T(a_*)=b$ satisfies
$$
\lim_{R\to\infty}\frac{-\log V(R,\alpha)}{R^2}=\frac{a_*(a_*-1)}2 .
$$

The sum converges for positive a, decreases strictly and continuously, and tends to 1. The upper bounds below allow randomized rules. The constructions are deterministic.

## I. Constructive lower bounds

Let d be the shortest nonzero lattice length and $\phi$ the standard normal density. Center the decision ball for l at $al$, with radius

$$
r_l=r\exp\!\left(\frac{a(a-1)}{2m}(\|l\|^2-R^2)\right),\quad 2r<ad,\quad a\ge1.
$$

Abstain outside the union. Denote the unit-ball volume by $\omega_m$. Write $P_k(l)=\omega_m r_l^m \phi(al-k) H_{kl}$, where $H_{kl}$ is the average of $\exp[-(al-k)\cdot u-\|u\|^2/2]$ on the radius-$r_l$ ball. The chosen volume cancels the first-order cross term exactly,

$$
\frac{P_k(l)}{P_k(k)}=
e^{-a\|l-k\|^2/2}\frac{H_{kl}}{H_{kk}},\qquad
f_k=\omega_m r^m\phi(0)
e^{-a(a-1)R^2/2+(a-1)\|k\|^2/2}H_{kk}.
$$

For finite R choose $a>1$ with $T(a)<b$ and then take r small. All H tend uniformly to 1, so $c_k/f_k<b$. The same calculation works for **any fixed finite subset** inside the ball.

Below the threshold choose any fixed $a>a_*$ and $r=R^{-2}$ for large R. Since $\|al-k\|\le(a+1)R$, all H tend uniformly to 1. This gives $\limsup(-\log V)/R^2\le a(a-1)/2$. Let a decrease to $a_*$. Above the threshold take $a=1$ and a fixed sufficiently small r. Indeed, $H_{kl}/H_{kk}\le\exp(\|l-k\|r+r^2/2)$, a summable perturbation after multiplication by the Gaussian weight. Dominated convergence gives a feasible radius independent of R.

At the threshold take $a=1+R^{-2}$ and $r=\epsilon/R$. For $l\ne k$ write $v=l-k$. For $R\ge\max(1,1/d)$ we have $\|al-k\|\le2\|v\|$ and $\|ak-k\|\le1/R$. By symmetry and $\cosh z\le e^{z^2/2}$,

$$
H_{kl}\le\exp(2r^2\|v\|^2),\qquad H_{kk}\ge e^{-r^2/2}.
$$

Choose $\epsilon$ with $\epsilon^2(2+1/(2d^2))<1/2$. Each wrong-to-correct ratio is then bounded by $e^{-\|v\|^2/2}$, so $c_k/f_k\le T(1)$. The expression for $f_k$ gives $\min_k f_k\gtrsim R^{-m}$.

## II. Converse below threshold

For arbitrary nonnegative weights $w_k$, let $G(x)=\sum_{k\in K_R}w_k\phi(x-k)$. The constraints imply

$$
0\le\sum_k w_k(bf_k-c_k)
=\int\sum_l p_l(x)\,[b w_l\phi(x-l)-G(x)]\,dx.
$$

Choose $1<a<a_*$, $w_k=e^{-(a-1)\|k\|^2/2}$ and fixed h such that $T_h(a)=\sum_{\|v\|\le h}e^{-a\|v\|^2/2}>b$. For any $l\in K_{R-h}$,

$$
\frac{G(x)}{w_l\phi(x-l)}\ge
\sum_{\|v\|\le h}e^{-a\|v\|^2/2+v\cdot(x-al)}
\ge T_h(a).
$$

The second inequality pairs opposite offsets. The bracket for $l=0$ therefore contributes at most $-(T_h(a)-b)f_0$ after integration. By completing the square,

$$
w_l\phi(x-l)=(2\pi)^{-m/2}
\exp\left[-\frac{a-1}{2a}\|x\|^2-\frac a2\|l-x/a\|^2\right].
$$

Let $\rho$ be a covering radius of $\Lambda$. If $\|x\|\le a(R-h-\rho)$, a maximizer of the weighted density lies in $K_{R-h}$. Hence every bracket is nonpositive there. Outside, the sum of all positive contributions is at most $b(2\pi)^{-m/2}e^{-(a-1)\|x\|^2/(2a)}$, since $\sum_l p_l\le1$. Consequently

$$
V(R,\alpha)\le \frac{b^2}{T_h(a)-b}
\left(\frac a{a-1}\right)^{m/2}
P\!\left(\chi_m\ge\sqrt{a(a-1)}(R-h-\rho)\right)
$$

for $R\ge h+\rho$, where $\chi_m$ is the norm of a standard Gaussian. One b comes from the bracket and another from $c_0\le bf_0$. The Gaussian tail exponent gives $\liminf(-\log V)/R^2\ge a(a-1)/2$. Let a increase to $a_*$.

## III. Converse at the threshold

Set $b=T(1)$, $\eta=R^{-2}$ and choose a smooth interior taper $w_l=(1-\|l\|^2/R^2)_+^{m+2}$. Then

$$
\frac{\eta}{b}\,(\min_k c_k)\sum_k w_k
\le \sum_k w_k((b+\eta)f_k-c_k)
\le\sum_{l:w_l>0} w_l\int\phi(u)
\left[b+\eta-\frac{G(l+u)}{w_l\phi(u)}\right]_+du.
$$

The left side follows from $bf_k\ge c_k$. The right side discards negative terms and bounds each $p_l$ by one. We show the right side is $O(R^{-2})$.

Put $s=R-\|l\|$ and $g_l=\nabla\log w(l)$. On the ball of radius $s/2$ around l, the Hessian of $\log w$ has norm at most $A/s^2$, by differentiating $(m+2)\log(1-\|x\|^2/R^2)$. Taylor's inequality and pairing offsets yield, after increasing A if needed,

$$
\frac{G(l+u)}{w_l\phi(u)}\ge
\sum_{\|v\|\le s/2}e^{-\|v\|^2/2-A\|v\|^2/s^2}\cosh(v\cdot(u+g_l))
\ge b-B/s^2+D\|u+g_l\|^2
$$

for fixed positive B,D and $s\ge s_0$. Indeed the omitted Gaussian tail is bounded by $4s^{-2}\sum_v\|v\|^2e^{-\|v\|^2/2}$, and the exponential penalty costs at most A times the same second moment divided by $s^2$. Take $s_0$ large enough to include a fixed lattice basis. Its cosh terms supply a uniform positive definite quadratic form.

Since $\eta\le s^{-2}$, the positive part has height $O(s^{-2})$ and support in a ball of radius $O(s^{-1})$. The integral is $O(s^{-m-2})$. As $w_l\le(2s/R)^{m+2}$, each weighted term is $O(R^{-m-2})$. For $0<s<s_0$, use the trivial integral bound $b+\eta$ and $w_l=O(R^{-m-2})$. The ball contains $O(R^m)$ lattice points and $\sum_k w_k\asymp R^m$ by counting points inside $R/2$. Substitution gives $\min_k c_k=O(R^{-m})$ uniformly over feasible rules.

## IV. Three-state optimality check

Take means −1, 0, 1, standard deviation 0.34, and $\alpha=0.01$. Put $\xi=\alpha/(1-\alpha)$ and $e_k=c_k-f_k$. Try the rule returning 0 on $|y|<a$, the sign on $|y|>t$, and abstaining elsewhere. Let $Q_s(z)=P(N(0,s^2)>z)$ with $s=0.34$. The four relevant masses are

$$
f_0=1-2Q_s(a),\qquad e_0=2Q_s(t),\qquad
f_1=Q_s(t-1),\qquad e_1=Q_s(1-a)-Q_s(1+a)+Q_s(1+t).
$$

Solve $e_i=\xi f_i$ for both i. The first equation gives t as a function of a and the second changes sign between 0.01 and 0.25. The root used here is $a\approx0.133440425285$ and $t\approx1.006149988236$.

For any feasible rule, its minimum coverage is at most
$c_0+u(\xi f_0-e_0)+v\sum_{k=\pm1}(\xi f_k-e_k)$
for nonnegative u,v. Maximize this expression pointwise over all outputs, including abstention. Divide the scores by the state-zero density and define $A(y)=\exp((y-1/2)/s^2)$. On $y\ge0$ the score of +1 dominates that of −1. The remaining scores are

$$
S_0=1+u\xi-v[A(y)+A(-y)],\qquad
S_+=1-u+v[\xi A(y)-A(-y)],\qquad S_{\bot}=0.
$$

Choose $G=\xi A(t)-A(-t)$, $v=(1+\xi)/(A(a)+A(-a)-\xi G)$ and $u=1+vG$. The computed multipliers are positive (22.4023 and 26.5800 for u and v respectively). The first score decreases through zero at a, the second increases through zero at t. Reflection covers negative y. Thus the trial rule maximizes the dual objective globally. Since both constraints bind and $c_1>c_0$, its worst-state coverage equals the dual optimum. This optimality argument applies when the indicated root has the verified signs and ordering. Numerical bounds for this parameter choice are in [three_state.json](results/three_state.json).

## Interpretation and open checks

For $Y=k+N(0,\sigma^2)$ with $k=-L,\ldots,L$, whiten to $R=L/\sigma$, $\Lambda=\sigma^{-1}\mathbb Z$. The subcritical exponent per $L^2$ is $a_*(a_*-1)/(2\sigma^2)$. General boxes after whitening can be sandwiched by inner and outer balls since extra outputs can be discarded when restricting a feasible rule to fewer states. This yields the critical order for fixed aspect ratios, but the two exponential constants can differ.

This claim concerns one fixed observation dimension and expanding allowed offsets. It does not establish a large-dimension coding exponent, a guarantee with uncertain covariance or period, or the same upper bound when risk is averaged over prior probabilities. Very small gates can be far below machine resolution. The mathematical construction is a lower-bound witness, not a practical high-coverage decoder.
