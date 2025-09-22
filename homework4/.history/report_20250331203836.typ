#import "template.typ": *
// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Deep Learning: Homework 3",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
= Q & A
== Problem 3
=== 1
$
"JSD"(p||q) &= 1/2("KL"(p||(p+q)/2) + "KL"(q||(p+q)/2)) \
&= 1/2(sum_i p_i log((2p_i)/(p_i+q_i)) + sum_i q_i log((2q_i)/(p_i+q_i))) \
&= 1/2(sum_i p_i log(2) + sum_i p_i log(p_i) - sum_i p_i log(p_i+q_i) \
&+ sum_i q_i log(2) + sum_i q_i log(q_i) - sum_i q_i log(p_i+q_i)) \
$
Since $sum_i p_i = sum_i q_i = 1$ for valid probability distributions:
$
"JSD"(p||q) &= 1/2(2log(2) + sum_i p_i log(p_i) + sum_i q_i log(q_i) - sum_i (p_i + q_i) log(p_i+q_i))\
&= 1/2(2log(2) - H(p) - H(q) - sum_i (p_i + q_i) log(p_i+q_i))
$

Let's define $m = (p+q)/2$, so $p_i + q_i = 2m_i$:
$
"JSD"(p||q) &= 1/2(2log(2) - H(p) - H(q) - sum_i 2m_i log(2m_i)) \
&= 1/2(2log(2) - H(p) - H(q) - 2sum_i m_i log(2) - 2sum_i m_i log(m_i))
$

Since $sum_i m_i = 1$ (as $m$ is also a probability distribution):
$
"JSD"(p||q) &= 1/2(2log(2) - H(p) - H(q) - 2log(2) - 2(-H(m))) \
&= 1/2(- H(p) - H(q) + 2H(m)) \
&= H((p + q)/2) - 1/2(H(p) + H(q))
$

=== 2
==== method 1
For the lower bound, we know JSD is an average of two KL divergences. Since KL divergence is always non-negative ($"KL"(p||q) = - integral_x p(x) log(q(x)/p(x)) >= - integral p(x) (q(x)/p(x) - 1) = 0$), JSD must also be non-negative:
$
"JSD"(p||q) >= 0
$
For the upper bound, since
$
"KL"(p || (p + q)/2) = integral_x p(x) log(p(x)/((p(x) + q(x))/2)) d x <= integral_x p(x) log((2p(x))/p(x)) d x = log 2
$
We can get the upper bound:
$
"JSD"(p||q) <= 1/2 (log 2 + log 2) = log 2
$
==== method 2
For the lower bound, we know JSD is an average of two KL divergences. Since KL divergence is always non-negative (by Jensen's inequality), JSD must also be non-negative:
$
"JSD"(p||q) >= 0
$

For the upper bound, we'll use the entropy-based formula we just proved:
$
"JSD"(p||q) = H((p + q)/2) - 1/2(H(p) + H(q))
$

Now, introduce a binary random variable $Z$ that takes values 0 and 1 with equal probability $1/2$.

Define a joint distribution where:
- If $Z = 0$, we sample from distribution $p$
- If $Z = 1$, we sample from distribution $q$
Let $X$ be the random variable with marginal distribution $(p + q)/2$.

By properties of conditional entropy:
$
H(X|Z) = 1/2 H(p) + 1/2 H(q)
$

Using the chain rule of entropy:
$
H(X,Z) = H(Z) + H(X|Z) = H(X) + H(Z|X)
$

Rearranging:
$
H(X) - H(X|Z) = H(Z) - H(Z|X)
$

The left side is the mutual information $I(X;Z)$, which equals:
$
I(X;Z) = H(X) - H(X|Z) = H((p + q)/2) - 1/2(H(p) + H(q)) = "JSD"(p||q)
$

The right side gives us:
$
I(X;Z) = H(Z) - H(Z|X)
$
Since $Z$ is binary with equal probabilities, $H(Z) = log 2$.

Additionally, $H(Z|X) <= 0$ (since entropy is always non-negative).

Therefore:
$
"JSD"(p||q) = I(X;Z) = H(Z) - H(Z|X) <= H(Z) = log 2
$

The upper bound $log 2$ is achieved when $H(Z|X) = 0$, which occurs if and only if knowing $X$ completely determines $Z$. This happens precisely when $p$ and $q$ have disjoint supports.

=== 3

Let $f(p, q) = p/2 log (p/((p + q)/2)) + q/2 log (q/((p + q)/2))$

We can show that $sqrt(f(p, r)) <= sqrt(f(p, q)) + sqrt(f(q, r))$

_Proof._ Take partial derivatives with respect to $q$:
$
  gradient_q (sqrt(f(p, q)) + sqrt(f(q, r))) = log(q/((p + q)/2))/(4sqrt(f(p, q))) + log(r/((q + r)/2))/(4sqrt(f(q, r))) = 0
$
Solve this and we know the minimum is achieved when $q = p = r$.
Thus $sqrt(f(p, r)) <= sqrt(f(p, q)) + sqrt(f(q, r))$

Back to the original problem, using Minkowski's inequality, we have:
$
sqrt("JSD"(p_1||p_2)) + sqrt("JSD"(p_2||p_3)) = sqrt(integral_z (sqrt(f(p_1, p_2)))^2) + sqrt(integral_z (sqrt(f(p_2, p_3)))^2) \
>= sqrt(integral_z (sqrt(f(p_1, p_2)) + sqrt(f(p_2, p_3)))^2) >= sqrt(integral_z (sqrt(f(p_1, p_3)))^2) = sqrt("JSD"(p_1||p_3))
$

= Problem 4
=== 1
The Kantorovich-Rubinstein duality theorem states that the Wasserstein distance can be expressed as:
$
W(p, q) = sup_(||f||_L <= 1) ( E_(x~p)[f(x)] - E_(y~q)[f(y)] )
$
Let $f^*$ be the optimal 1-Lipschitz function that achieves the supremum for $W(p, q)$:
$
W(p, q) = E_(x~p)[f^*(x)] - E_(y~q)[f^*(y)]
$

We can introduce distribution $r$ by adding and subtracting the expectation of $f^*$ under $r$:
$
W(p, q) = E_(x~p)[f^*(x)] - E_(z~r)[f^*(z)] + E_(z~r)[f^*(z)] - E_(y~q)[f^*(y)]
$

Since $f^*$ is 1-Lipschitz, it's a valid candidate for the supremum in both $W(p, r)$ and $W(r, q)$, though not necessarily optimal. Therefore:
$
E_(x~p)[f^*(x)] - E_(z~r)[f^*(z)] <= W(p, r)
$
$
E_(z~r)[f^*(z)] - E_(y~q)[f^*(y)] <= W(r, q)
$

Adding these two inequalities, we get:
$
W(p, q) <= W(p, r) + W(r, q)
$

=== 2

We have that
$
W(p_x, p_(x+epsilon)) = inf_(gamma in Gamma) E_(x,y ~ gamma)[ ||x-y||_2]
$
where $Gamma$ is the set of all joint distributions with marginals $p_x$ and $p_(x+epsilon)$.

Consider the specific coupling where we sample $x ~ p_x$ and then set $y = x + epsilon$.
This is a valid coupling with the correct marginals.

Under this coupling, the expected distance is:
$
E[ ||x-y||_2] = E[ ||x-(x+epsilon)||_2] = E[ ||epsilon||_2]
$

Since the Wasserstein distance is the infimum over all possible couplings, we have:
$
W(p_x, p_(x+epsilon)) <= E[ ||epsilon||_2]
$

By Jensen's inequality, since square root is concave:
$
E[ ||epsilon||_2] <= sqrt(E[ ||epsilon||_2^2]) = V^(1/2)
$

Therefore:
$
W(p_x, p_(x+epsilon)) <= V^(1/2)
$

=== 3

We first prove a lemma (Pinsker’s inequality): 
$ V_(x_k)(x_(k+1)) >= 1/2 norm(x_k - x_(k+1))_1^2 $

First, recall that for our Bregman divergence:
$ V_(x_k)(x_(k+1)) = sum_(i=1)^n x_(k+1)^i log(x_(k+1)^i/x_k^i) $
Classify according to the sign of $x_(k+1)^i - x_k^i$. Let's say for $1 <= i <= m$, $x_(k+1)^i > x_k^i$, and for other $i$, $x_(k+1)^i <= x_k^i$.
Then:
$
norm(x_k - x_(k+1))_1^2 = (sum_(i=1)^m (x_(k+1)^i - x_k^i) + sum_(i=m+1)^n (x_k^i - x_(k+1)^i))^2
$
For the Bregman divergence terms, by AM-GM inequality:
$
sum_(i=1)^m x_(k+1)^i log(x_(k+1)^i/x_k^i) &= -(sum_(i=1)^m x_(k+1)^i) log product_(i=1)^m (x_k^i/x_(k+1)^i)^(x_(k+1)^i/(sum_(j=1)^m x_(k+1)^j))
&>= -(sum_(i=1)^m x_(k+1)^i) log (sum_(i=1)^m x_k^i)/(sum_(i=1)^m x_(k+1)^i)
$

Similarly for $i > m$:
$
sum_(i=m+1)^n x_(k+1)^i log(x_(k+1)^i/x_k^i) >= -(sum_(i=m+1)^n x_(k+1)^i) log (sum_(i=m+1)^n x_k^i)/(sum_(i=m+1)^n x_(k+1)^i)
$
Let:


$p = sum_(i=1)^m x_(k+1)^i$,
$q = sum_(i=1)^m x_k^i$,
$sum_(i=m+1)^n x_(k+1)^i = 1-p$,
$sum_(i=m+1)^n x_k^i = 1-q$


Then our goal reduces to proving:
$ p log(p/q) + (1 - p) log((1 - p)/(1 - q)) >= 2(p-q)^2 $
We define $f(x) = p log(x) + (1 - p) log(1 - x)$ for $x in (0, 1)$.
Then 
$
  "LHS" = f(p) - f(q) = integral_q^p f'(x) d x = integral_q^p ((p - x)/(x(1-x))) d x >= 4 integral_q^p (p - x) d x = 2(p - q)^2 = "RHS"
$

Therefore, $ V_(x_k)(x_(k+1)) >= 1/2 norm(x_k - x_(k+1))_1^2 $

Back to the original problem

$
E_(x ~ p_x)[f(x)] - E_(y ~ p_y)[f(y)] = integral_z (p_x (z) - p_y (z)) f(z) d z \
<= sup_x f(x) integral_(z in 1(p_x (z) >= p_y (z))) (p_x (z) - p_y (z)) d z - inf_y f(y) integral_(z in 1(p_x (z) < p_y (z))) (p_x (z) - p_y (z)) d z \
<= sup |p_x - p_y|(sup_x f(x) - inf_y f(y))\
<= sup |p_x - p_y| norm(y - x)_2 <= C delta(p_x, p_y)
$
From Pinsker's inequality, we have:
$
  C delta(p_x, p_y) <= C sqrt(1/2 D_("KL")(p_x, p_y))
$
Thus
$
W(p_r, p_g) <= W(p_r, p_(r + epsilon)) + W(p_(r + epsilon), p_(g + epsilon)) + W(p_(g + epsilon), p_g) <= 2V^(1/2) + C delta(p_(r + epsilon), p_(g + epsilon))
$
Since
$
C delta(p_x, p_y) <= C delta(p_x, (p_x + p_y)/2) + C delta((p_x + p_y)/2, p_y) \
<= C sqrt(1/2 D_("KL")(p_x, (p_x + p_y)/2)) + C sqrt(1/2 D_("KL")((p_x + p_y)/2, p_y)) \
<= C sqrt(D_("KL")(p_x, (p_x + p_y)/2) + D_("KL")((p_x + p_y)/2, p_y)) \
= C sqrt(2"JSD"(p_x||p_y))
$
Therefore,
$
W(p_r, p_g) <= 2V^(1/2) + C sqrt(2"JSD"(p_(r + epsilon)||p_(g + epsilon)))
$
=== 4
Add small Gaussian noise to both real and generated samples while constraining them within a ball of certain diameter. Because $W(p_m, p_n) ≤ sqrt("JSD"(p_(m+epsilon)||p_(n+epsilon)))$, optimizing JSD between the noisy distributions implicitly optimizes an upper bound on the Wasserstein distance. This makes the objective function smoother and helps address vanishing gradient problems in traditional GAN training.

Potential Issues:
- Noisy distributions can be harder for the model to fit accurately.
- Requires careful tuning of the noise level - too little won't help, too much will overly distort the target distribution.







