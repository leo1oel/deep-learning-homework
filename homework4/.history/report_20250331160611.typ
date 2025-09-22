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

Now, introduce a binary random variable ZZ
Z that takes values 0 and 1 with equal probability 12\frac{1}{2}
21​.

Define a joint distribution where:

If Z=0Z = 0
Z=0, we sample from distribution pp
p
If Z=1Z = 1
Z=1, we sample from distribution qq
q


Let XX
X be the random variable with marginal distribution p+q2\frac{p+q}{2}
2p+q​ (the mixture).

By properties of conditional entropy:

 $$H(X|Z) = \frac{1}{2}H(p) + \frac{1}{2}H(q)

Using the chain rule of entropy:

 $$H(X,Z) = H(Z) + H(X|Z) = H(X) + H(Z|X)

Rearranging:

 $$H(X) - H(X|Z) = H(Z) - H(Z|X)

The left side is the mutual information I(X;Z)I(X;Z)
I(X;Z), which equals:

 $$I(X;Z) = H(X) - H(X|Z) = H\left(\frac{p+q}{2}\right) - \frac{1}{2}(H(p) + H(q)) = \text{JSD}(p\|q)

The right side gives us:

 $$I(X;Z) = H(Z) - H(Z|X)
Since ZZ
Z is binary with equal probabilities, H(Z)=log⁡2H(Z) = \log 2
H(Z)=log2.

Additionally, H(Z∣X)≥0H(Z|X) \geq 0
H(Z∣X)≥0 (since entropy is always non-negative).

Therefore:

  $$\text{JSD}(p\|q) = I(X;Z) = H(Z) - H(Z|X) \leq H(Z) = \log 2

The upper bound log⁡2\log 2
log2 is achieved when H(Z∣X)=0H(Z|X) = 0
H(Z∣X)=0, which occurs if and only if knowing XX
X completely determines ZZ
Z. This happens precisely when pp
p and qq
q have disjoint supports.