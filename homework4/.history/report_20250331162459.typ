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
We can embed probability distributions in a Hilbert space in such a way that the Jensen-Shannon Divergence between two distributions corresponds to the squared Euclidean distance between their embeddings.

For a discrete probability distribution $p$, we define the embedding $phi$ as:
$
// $$\phi(p) = 2\sqrt{p}$$

// Where $\sqrt{p}$ means taking the square root of each component of p. So if p = (p₁, p₂, ..., pₙ), then:

// $$\phi(p) = 2(\sqrt{p_1}, \sqrt{p_2}, ..., \sqrt{p_n})$$

// **Step 2: Relation between JSD and the embedding**

// A crucial mathematical result is that the JSD between two distributions can be expressed in terms of this embedding:

// $$\text{JSD}(p\|q) = \frac{1}{4}\|\phi(p) - \phi(q)\|^2$$

// Where $\|\cdot\|$ represents the Euclidean norm in the Hilbert space.

// This means that:

// $$\sqrt{\text{JSD}(p\|q)} = \frac{1}{2}\|\phi(p) - \phi(q)\|$$

// **Step 3: Applying the triangle inequality**

// In Euclidean space, the triangle inequality states that for any three points a, b, and c:

// $$\|a - c\| \leq \|a - b\| + \|b - c\|$$

// Applying this to our embedded probability distributions:

// $$\|\phi(p_1) - \phi(p_3)\| \leq \|\phi(p_1) - \phi(p_2)\| + \|\phi(p_2) - \phi(p_3)\|$$

// **Step 4: Rewriting in terms of JSD**

// Using the relationship established in Step 2:

// $$2\sqrt{\text{JSD}(p_1\|p_3)} \leq 2\sqrt{\text{JSD}(p_1\|p_2)} + 2\sqrt{\text{JSD}(p_2\|p_3)}$$

// Dividing both sides by 2:

// $$\sqrt{\text{JSD}(p_1\|p_3)} \leq \sqrt{\text{JSD}(p_1\|p_2)} + \sqrt{\text{JSD}(p_2\|p_3)}$$

// This proves that the square root of JSD satisfies the triangle inequality, making it a proper metric on the space of probability distributions.

// **Mathematical Justification**

// The embedding approach provides a rigorous connection between information theory and geometry. The embedding transforms the problem from analyzing divergences between probability distributions to measuring distances in a Hilbert space, where the triangle inequality is a fundamental property.

// This result has significant implications for applications in machine learning, statistical inference, and information geometry, as it allows us to use √JSD as a proper distance metric between probability distributions.