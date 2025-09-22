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

$sqrt("JSD")$ can be represented as an $L_2$ norm of a function of the distributions. Let $f(p,q)$ represent a point-wise divergence measure between distributions $p$ and $q$.

For the Jensen-Shannon divergence, we can express:
$
sqrt("JSD"(p||q)) = ||sqrt(f(p,q))||_2
$

where $||dot||_2$ denotes the $L_2$ norm, and $sqrt(f(p,q))$ is applied element-wise.

// ## Step 2: Apply Minkowski's inequality

// Minkowski's inequality states that for vectors u and v:
// ||u + v||₂ ≤ ||u||₂ + ||v||₂

// We can apply this to our context:

// √JSD(p₁||p₂) + √JSD(p₂||p₃) = ||√f(p₁,p₂)||₂ + ||√f(p₂,p₃)||₂

// By Minkowski's inequality:
// ||√f(p₁,p₂)||₂ + ||√f(p₂,p₃)||₂ ≥ ||√f(p₁,p₂) + √f(p₂,p₃)||₂

// ## Step 3: Establish the key lemma

// We need to prove a crucial lemma: for any distributions p, q, and r:
// √f(p,q) + √f(q,r) ≥ √f(p,r)

// To prove this, we take the partial derivative with respect to q:

// ∇ₑ(√f(p,q) + √f(q,r)) = (log(2q/(p+q)))/(4√f(p,q)) + (log(2q/(r+q)))/(4√f(r,q)) = 0

// Solving this equation, we find that the minimum occurs when q = p or q = r. This implies that for any other value of q, the expression √f(p,q) + √f(q,r) will be larger.

// When q = p: 
// √f(p,p) + √f(p,r) = 0 + √f(p,r) = √f(p,r)

// When q = r:
// √f(p,r) + √f(r,r) = √f(p,r) + 0 = √f(p,r)

// Therefore:
// √f(p,q) + √f(q,r) ≥ √f(p,r)

// ## Step 4: Complete the proof

// Now we can continue from Step 2:

// ||√f(p₁,p₂)||₂ + ||√f(p₂,p₃)||₂ ≥ ||√f(p₁,p₂) + √f(p₂,p₃)||₂

// Using our lemma from Step 3, we know that point-wise:
// √f(p₁,p₂) + √f(p₂,p₃) ≥ √f(p₁,p₃)

// Therefore:
// ||√f(p₁,p₂) + √f(p₂,p₃)||₂ ≥ ||√f(p₁,p₃)||₂ = √JSD(p₁||p₃)

// Combining these inequalities:
// √JSD(p₁||p₂) + √JSD(p₂||p₃) ≥ √JSD(p₁||p₃)

// This completes the proof that the square root of Jensen-Shannon Divergence satisfies the triangle inequality, making it a proper metric on the space of probability distributions.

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
W(p_x, p_(x+epsilon)) = inf_(gamma in Gamma) E_(x,y ~ gamma)[||x-y||_2]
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
W(p_x, p_(x+epsilon)) <= E[||epsilon||_2]
$

// 5) Now, by Jensen's inequality (since square root is concave):
//    E[||ε||_2] ≤ √(E[||ε||_2²]) = √V = V^{1/2}

// 6) Therefore:
//    W(p_x, p_{x+ε}) ≤ V^{1/2}

// This proves the required inequality. The proof leverages a natural coupling between the original distribution and its noisy version, then applies Jensen's inequality to establish the upper bound.


