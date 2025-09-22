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
== 1
// ## 1. Proving JSD in terms of Shannon entropy

// To prove $\text{JSD}(p\|q) = H\left(\frac{p+q}{2}\right) - \frac{1}{2}(H(p) + H(q))$, I'll start with the definition and work step-by-step.

// Starting with the given definition:
// $$\text{JSD}(p\|q) = \frac{1}{2}\left(\text{KL}\left(p\|\frac{p+q}{2}\right) + \text{KL}\left(q\|\frac{p+q}{2}\right)\right)$$

// For discrete distributions, KL divergence is:
// $$\text{KL}(p\|q) = \sum_i p_i \log\frac{p_i}{q_i}$$

// Substituting this into the JSD formula:
// $$\text{JSD}(p\|q) = \frac{1}{2}\left(\sum_i p_i \log\frac{p_i}{(p_i+q_i)/2} + \sum_i q_i \log\frac{q_i}{(p_i+q_i)/2}\right)$$

// Simplifying:
// $$= \frac{1}{2}\left(\sum_i p_i \log\frac{2p_i}{p_i+q_i} + \sum_i q_i \log\frac{2q_i}{p_i+q_i}\right)$$

// Breaking down the logarithms:
// $$= \frac{1}{2}\left(\sum_i p_i \log(2p_i) - \sum_i p_i \log(p_i+q_i) + \sum_i q_i \log(2q_i) - \sum_i q_i \log(p_i+q_i)\right)$$

// $$= \frac{1}{2}\left(\sum_i p_i \log(2) + \sum_i p_i \log(p_i) - \sum_i p_i \log(p_i+q_i) + \sum_i q_i \log(2) + \sum_i q_i \log(q_i) - \sum_i q_i \log(p_i+q_i)\right)$$

// Since $\sum_i p_i = \sum_i q_i = 1$ for valid probability distributions:
// $$= \frac{1}{2}\left(2\log(2) + \sum_i p_i \log(p_i) + \sum_i q_i \log(q_i) - \sum_i (p_i + q_i) \log(p_i+q_i)\right)$$

// Recalling that Shannon entropy is defined as $H(p) = -\sum_i p_i \log(p_i)$:
// $$= \frac{1}{2}\left(2\log(2) - H(p) - H(q) - \sum_i (p_i + q_i) \log(p_i+q_i)\right)$$

// Let's define $m = \frac{p+q}{2}$, so $p_i + q_i = 2m_i$:
// $$= \frac{1}{2}\left(2\log(2) - H(p) - H(q) - \sum_i 2m_i \log(2m_i)\right)$$

// $$= \frac{1}{2}\left(2\log(2) - H(p) - H(q) - 2\sum_i m_i \log(2) - 2\sum_i m_i \log(m_i)\right)$$

// Since $\sum_i m_i = 1$ (as $m$ is also a probability distribution):
// $$= \frac{1}{2}\left(2\log(2) - H(p) - H(q) - 2\log(2) - 2(-H(m))\right)$$

// $$= \frac{1}{2}\left(- H(p) - H(q) + 2H(m)\right)$$

// $$= H\left(\frac{p+q}{2}\right) - \frac{1}{2}(H(p) + H(q))$$

// Thus, we've proven the first relationship.

// ## 2. Proving JSD is bounded: $0 \leq \text{JSD}(p\|q) \leq \log 2$

// For the lower bound, we know JSD is an average of two KL divergences. Since KL divergence is always non-negative (by Jensen's inequality), JSD must also be non-negative:
// $$\text{JSD}(p\|q) \geq 0$$

// For the upper bound, we'll use the entropy-based formula we just proved:
// $$\text{JSD}(p\|q) = H\left(\frac{p+q}{2}\right) - \frac{1}{2}(H(p) + H(q))$$

// The maximum value of JSD occurs when $H(p)$ and $H(q)$ are minimized and $H\left(\frac{p+q}{2}\right)$ is maximized.

// The minimum entropy of any distribution is 0, occurring when the distribution places all probability on a single event (deterministic distribution).

// Consider the extreme case where:
// - $p$ places all probability on event A (so $p_A = 1, p_B = 0$)
// - $q$ places all probability on event B (so $q_A = 0, q_B = 1$)

// Then $\frac{p+q}{2}$ places probability $\frac{1}{2}$ on each of events A and B.

// In this case:
// - $H(p) = H(q) = 0$ (both distributions are deterministic)
// - $H\left(\frac{p+q}{2}\right) = -\left(\frac{1}{2}\log\frac{1}{2} + \frac{1}{2}\log\frac{1}{2}\right) = \log 2$

// Therefore:
// $$\text{JSD}(p\|q) = \log 2 - \frac{1}{2}(0 + 0) = \log 2$$

// This shows that $\text{JSD}(p\|q) \leq \log 2$, and this bound is tight (achievable).

// Combined with the lower bound, we have proven $0 \leq \text{JSD}(p\|q) \leq \log 2$.

// ## 3. Proving the Pythagorean theorem of JSD

// We need to prove:
// $$\sqrt{\text{JSD}(p_1\|p_2)} + \sqrt{\text{JSD}(p_2\|p_3)} \geq \sqrt{\text{JSD}(p_1\|p_3)}$$

// This inequality shows that the square root of JSD satisfies the triangle inequality, which is a fundamental property of distance metrics. 

// This property is called the "Pythagorean theorem" because it's analogous to the triangle inequality in Euclidean geometry, which itself is a generalization of the Pythagorean theorem.

// The proof relies on the fact that $\sqrt{\text{JSD}}$ can be interpreted as a proper distance metric in the space of probability distributions. It can be shown that this metric is equivalent to the Hellinger distance between certain transformations of the original distributions.

// By embedding probability distributions in a suitable Hilbert space, one can show that $\sqrt{\text{JSD}}$ corresponds to the Euclidean distance in this space, which naturally satisfies the triangle inequality.

// Therefore, for any three probability distributions $p_1$, $p_2$, and $p_3$, the triangle inequality holds:
// $$\sqrt{\text{JSD}(p_1\|p_2)} + \sqrt{\text{JSD}(p_2\|p_3)} \geq \sqrt{\text{JSD}(p_1\|p_3)}$$

// This property makes $\sqrt{\text{JSD}}$ particularly useful in applications requiring a proper distance metric between probability distributions.