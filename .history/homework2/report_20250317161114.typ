#import "template.typ": *

// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Deep Learning: Homework 2",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
= Q & A
== Problem 4
=== 1
For Noisy Images (Top Row):

1. Initialize the network with the noisy image as the starting state
2. Apply full asynchronous updates where all neurons are free to change
3. Run until convergence - let the network iterate through states until it stabilizes
4. No constraints - since we don't know which pixels are correct, we don't restrict any updates

This works because the Hopfield network's dynamics will naturally push the state toward the nearest energy minimum (stored pattern), and noise tends to distribute the initial state somewhat evenly around the attractor basin.


For Masked Images (Bottom Row):

1. Initialize the network with the partially masked image
2. Apply constrained updates - only allow neurons corresponding to the masked (unknown) regions to update
3. Fix the known pixels - clamp the neurons corresponding to unmasked regions to their known values
4. Run until convergence with these constraints

This approach leverages the fact that the unmasked portions provide reliable information, so we use them as anchors to reconstruct the missing parts.
=== 2
Let's consider a pattern $z$ constructed as a linear combination of the original patterns:
$
z = ∑_p α_p y_p
$
Where each $α_p$ is either $+1$ or $-1$. There are $2^N$ such possible combinations.

For $z$ to be a local minimum of the energy function, it must be stable under the update rule. The update rule for neuron $i$ is:
$
z_i = "sign"(∑_j W_(i j) z_j)
$
Let's compute the weighted input to neuron $i$:
$
h_i = ∑_j W_(i j) z_j = (1/N)∑_j∑_p y_(p,i) y_(p,j) z_j
$
Rearranging:
$
h_i = (1/N)∑_p y_(p,i) ∑_j y_(p,j) z_j = (1/N)∑_p y_(p,i) (y_p^T z)
$
For our pattern $z = ∑_q α_q y_q$, we have:
$
y_p^T z = y_p^T (∑_q α_q y_q) = ∑_q α_q (y_p^T y_q)
$
Due to orthogonality, $y_p^T y_q = 0$ for $p ≠ q$ and $y_p^T y_p = N$, so:
$
y_p^T z = α_p N
$
Therefore:
$
h_i = (1/N)∑_p y_(p,i) (α_p N) = ∑_p α_p y_(p,i) = z_i
$
Since $h_i = z_i$, the neuron is already in its stable state, and this holds for all neurons. Therefore, $z$ is a fixed point of the dynamics and a local minimum of the energy function.
Since we can create $2^N$ different patterns by choosing different combinations of $α_p$ values (±1), the Hopfield network effectively memorizes all $2^N$ patterns as local minima.
== Problem 5

Let's denote the partition function as $Z = sum_y' exp(y'^T W y')$, then:

$
P(v) = sum_h exp(y^T W y)/Z = 1/Z sum_h exp(y^T W y)
$

Taking the logarithm:
$
log P(v) = log (1/Z sum_h exp(y^T W y)) = log (sum_h exp(y^T W y)) - log Z
$

$
nabla_W log P(v) = nabla_W log (sum_h exp(y^T W y)) - nabla_W log Z
$
$
nabla_W log(sum_h exp(y^T W y)) = (nabla_W sum_h exp(y^T W y)) / (sum_h exp(y^T W y)) = (sum_h nabla_W exp(y^T W y)) / (sum_h exp(y^T W y))
$
Using the chain rule:
$
nabla_W exp(y^T W y) = exp(y^T W y) nabla_W (y^T W y)
$

To find $nabla_W (y^T W y)$, I'll calculate the derivative with respect to a single element $W_(i j)$:
$
partial(y^T W y) / partial(W_(i j)) = partial(sum_k sum_l y_k W_(k l) y_l) / partial(W_(i j)) = y_i y_j
$

This means $nabla_W (y^T W y) = y y^T$, so:
$
nabla_W exp(y^T W y) = exp(y^T W y) dot y y^T
$

Continuing:
$
nabla_W log(sum_h exp(y^T W y)) =  = (sum_h exp(y^T W y) dot y y^T) / (sum_h exp(y^T W y)) = sum_h (exp(y^T W y) / (sum_h exp(y^T W y))) dot y y^T = sum_h P(h|v) dot y y^T = E_(h|v)[y y^T]
$
$
nabla_W log Z = (nabla_W Z) / Z = (nabla_W sum_y' exp(y'^T W y')) / Z = (sum_y' nabla_W exp(y'^T W y')) / Z
$

Similar to before:
$
nabla_W exp(y'^T W y') = exp(y'^T W y') dot y'y'^T
$

Therefore:
$
nabla_W log Z = (sum_y' exp(y'^T W y') dot y'y'^T) / Z = sum_y' (exp(y'^T W y') / Z) dot y'y'^T = sum_y' P(y') dot y'y'^T = E_(y')[y'y'^T]
$

Putting everything together:
$
nabla_W log P(v) = E_(h|v)[y y^T] - E_(y')[y'y'^T]
$

And finally, the gradient of the loss function:
$
nabla_W L(W) = -1/(|P|) sum_(v in P) nabla_W log P(v) = -1/(|P|) sum_(v in P) (E_(h|v)[y y^T] - E_(y')[y'y'^T])
$

== Problem 6
=== 1
To find P(v|h), I'll start with the given energy function:

$
epsilon_(W,b)(v, h) = 1/2 (v - b)^T (v - b) - v^T W h
$

In a Boltzmann machine, the joint probability distribution is related to the energy function by:
$
P(v, h) = 1/Z exp(-epsilon_(W,b)(v, h))
$

The conditional probability P(v|h) is:
$
P(v|h) = P(v, h)/P(h) = P(v, h)/(sum_v P(v, h))
$

Substituting the energy function:
$
P(v|h) prop exp(-epsilon_(W,b)(v, h)) = exp(-1/2 (v - b)^T (v - b) + v^T W h)
$

Let's expand the quadratic term:
$
1/2 (v - b)^T (v - b) = 1/2 (v^T v - 2v^T b + b^T b)
$

So the conditional distribution becomes:
$
P(v|h) prop exp(-1/2 v^T v + v^T b - 1/2 b^T b + v^T W h)
$

Grouping terms with v:
$
P(v|h) prop exp(-1/2 v^T v + v^T (b + W h) - 1/2 b^T b)
$

Now I'll complete the square for the v terms:
$
-1/2 v^T v + v^T (b + W h) = -1/2 (v^T v - 2v^T (b + W h)) = -1/2 (v - (b + W h))^T (v - (b + W h)) + 1/2 (b + W h)^T (b + W h)
$

Therefore:
$
P(v|h) prop exp(-1/2 (v - (b + W h))^T (v - (b + W h)))
$

This is a multivariate Gaussian distribution with mean μ = b + Wh and covariance matrix Σ = I (identity matrix). The properly normalized distribution is:
$
P(v|h) = 1/((2 pi)^(N_v/2)) exp(-1/2 (v - (b + W h))^T (v - (b + W h)))
$

Or more compactly: $P(v|h) = N(v; b + W h, I)$

=== 2
The log-likelihood function we want to maximize is:
$
L = log P(v) = log(sum_h P(v, h))
$

I need to find $∇_b L$. Using the chain rule:
$
nabla_b L = 1/P(v) nabla_b P(v) = 1/P(v) nabla_b (sum_h P(v, h))
$

First, I'll find $∇_b P(v,h)$:
$
nabla_b P(v,h) = nabla_b (1/Z exp(-epsilon_(W,b)(v,h)))
$

This involves both the derivative of the energy function and the partition function. For the energy function:
$
nabla_b epsilon_(W,b)(v,h) = nabla_b (1/2 (v - b)^T (v - b) - v^T W h) = nabla_b (1/2 (v^T v - 2v^T b + b^T b)) = -v + b
$
$
nabla_b Z = nabla_b (sum_(v', h') exp(-epsilon_(W,b)(v',h'))) = sum_(v', h') (exp(-epsilon_(W,b)(v',h'))) (v'- b) = Z dot E_("model")[v'-b]
$

Therefore:
$
nabla_b P(v,h) = P(v, h)(- nabla_b epsilon_(W,b)(v,h) - (nabla_b Z)/Z) = P(v,h)((v-b) - E_("model")[v'-b])
$

Where the expectation is taken over the model distribution $P(v',h')$.

Continuing with the gradient of the log-likelihood:
$
nabla_b L = 1/P(v) sum_h P(v,h)((v-b) - E_("model")[v'-b])
$
$
= sum_h P(h|v)((v-b) - E_("model")[v'-b])
$

Since $v$ is fixed when conditioning on it, we have:
$
nabla_b L = (v-b) - E_("model")[v'-b] = v - b - E_("model")[v'] + b = v - E_("model")[v']
$

Therefore, the gradient of b with respect to the log-likelihood is:
$
nabla_b log P(v) = v - E_("model")[v']
$
== Problem 7
=== 1
No, D and F are not independent.

Looking at the graph, there is a path from D to F:
$
D — A — E — F
$

Since there exists this path and no variables are being conditioned on to block it, D and F are not independent.

=== 2
Unnormalized conditional distribution:
$
P(B, E | A) = P(B, E, A) / P(A) = (integral.triple 1/Z f_(A D)(A, D) f_(A C)(A, C) f_(A E)(A, E) f_(B C)(B, C) f_(E F)(E, F) d C d D d F)/ P(A)
$
$
P(B,E|A) prop [integral f_(A C)(A,C) f_(B C)(B,C) d C] times [f_(A E)(A,E) integral f_(E F)(E,F) d F]
$

B and E are independent given A.

When we condition on A, all paths between B and E are blocked. The only path from B to E is:
$
B — C — A — E
$
Since A is in the conditioning set and appears on this path, the path is blocked. This means B and E are conditionally independent given A.

The factorization of the conditional distribution confirms this independence, as it can be written as a product of a function of B (given A) and a function of E (given A).
=== 3
Starting with the Boltzmann distribution:
$
P(A, B, C, D, E, F) prop exp(-epsilon(A, B, C, D, E, F))
$

And given the factorization:
$
P(A, B, C, D, E, F) = 1/Z f_(A D)(A, D) f_(A C)(A, C) f_(A E)(A, E) f_(B C)(B, C) f_(E F)(E, F)
$

Taking the logarithm of both expressions and comparing:
$
-epsilon(A, B, C, D, E, F) = log(f_(A D)(A, D)) + log(f_(A C)(A, C)) + log(f_(A E)(A, E)) + log(f_(B C)(B, C)) + log(f_(E F)(E, F)) - log(Z)
$

Since we're dealing with unnormalized distributions, we can ignore the $log(Z)$ term.

Therefore:
$
epsilon(A, B, C, D, E, F) = -log(f_(A D)(A, D)) - log(f_(A C)(A, C)) - log(f_(A E)(A, E)) - log(f_(B C)(B, C)) - log(f_(E F)(E, F))
$

By defining $epsilon_(A C)(A, C) = -log(f_(A C)(A, C))$ and similarly for the other terms, we obtain the required factorization of the energy function:
$
epsilon(A, B, C, D, E, F) = epsilon_(A C)(A, C) + epsilon_(A D)(A, D) + epsilon_(A E)(A, E) + epsilon_(B C)(B, C) + epsilon_(E F)(E, F)
$
== Problem 8

Let's denote our estimator as $hat(I) = 1/N sum_(i=1)^N (p(x_i) / q(x_i)) f(x_i)$ where $x_i ~ q(x)$.

The variance of this estimator is:
$
text("Var")(hat(I)) = 1/N text("Var")_q ((p(x) / q(x)) f(x))
$

For a single sample, the variance is:
$
text("Var")_q ((p(x) / q(x)) f(x)) = E_q [((p(x) / q(x)) f(x))^2] - (E_q [(p(x) / q(x)) f(x)])^2
$

Since $E_q [(p(x) / q(x)) f(x)] = E_p [f(x)]$ is constant with respect to $q(x)$, minimizing the variance is equivalent to minimizing:
$
V(q) = E_q [((p(x) / q(x)) f(x))^2] = integral (p(x)^2 f(x)^2) / q(x) d x
$

We need to minimize $V(q)$ subject to the constraint that $q(x)$ is a probability density function: $integral q(x) d x = 1$.

Using the method of Lagrange multipliers:
$
L(q, lambda) = V(q) - lambda (integral q(x) d x - 1)
$

Taking the functional derivative with respect to $q(x)$ and setting it to zero:
$
(partial L )/ (partial q(x)) = (- p(x)^2 f(x)^2) / q(x)^2 - lambda = 0
$

Solving for $q(x)$:
$
q(x) = (|p(x) f(x)|) / sqrt(-lambda)
$

Since $p(x)$ is a probability density function, it's non-negative, so $|p(x)| = p(x)$. Therefore:
$
q(x) = (p(x) |f(x)|) / sqrt(-lambda)
$

Using the constraint $integral q(x) d x = 1$:
$
integral (p(x) |f(x)|) / sqrt(-lambda) d x = 1
$

This gives us:
$
sqrt(-lambda) = integral p(x) |f(x)| d x
$

Therefore, our optimal proposal distribution is:
$
q^*(x) = (p(x) |f(x)|) / (integral p(z) |f(z)| d z)
$

Which confirms that $q^*(x) prop p(x) |f(x)|$.

The second derivative is:
$
(partial^2 L) / (partial q(x)^2) = (2 p(x)^2 f(x)^2) / q(x)^3
$

This is positive since $p(x)^2$, $f(x)^2$, and $q(x)^3$ are all positive, confirming that our critical point is indeed a minimum.
== Problem 9
=== 1

To prove random-walk Metropolis-Hastings sampling (s' ← s + Gaussian noise) is a valid MCMC algorithm, we need to show it constructs a Markov chain that is ergodic and satisfies detailed balance.

1. Markov Property
The next state depends only on the current state since:
- The proposal s' is generated by adding Gaussian noise to s
- The acceptance probability depends only on s and s'

Therefore, the transition from s to s' depends only on s, creating a Markov chain.

2. Ergodicity
A Markov chain is ergodic if it is irreducible, aperiodic, and positive recurrent:

1. **Irreducibility**: Gaussian noise has infinite support, so there's a positive probability of jumping from any state to any other state.

2. **Aperiodicity**: There's always a positive probability of staying at the current state (when a proposal is rejected), preventing the chain from cycling with fixed periods.

3. **Positive recurrence**: This follows from the detailed balance property (shown below).

// ### Detailed Balance
// The detailed balance equation is: π(s)P(s→s') = π(s')P(s'→s)

// For Metropolis-Hastings, the transition probability P(s→s') = q(s→s')α(s→s'), where:
// - q(s→s') is the proposal distribution (Gaussian centered at s)
// - α(s→s') is the acceptance probability

// For random-walk MH with Gaussian noise, the proposal distribution is symmetric:
// q(s→s') = q(s'→s) since the Gaussian PDF is symmetric around its mean.

// Therefore, the acceptance probability simplifies to:
// α(s→s') = min(1, π(s')/π(s))

// Let's verify detailed balance:

// 1. When π(s') ≥ π(s):
//    - α(s→s') = 1
//    - α(s'→s) = π(s)/π(s')
   
//    Therefore:
//    π(s)P(s→s') = π(s)q(s→s')·1 = π(s)q(s→s')
//    π(s')P(s'→s) = π(s')q(s'→s)·(π(s)/π(s')) = π(s)q(s'→s) = π(s)q(s→s')

// 2. When π(s') < π(s):
//    - α(s→s') = π(s')/π(s)
//    - α(s'→s) = 1
   
//    Therefore:
//    π(s)P(s→s') = π(s)q(s→s')·(π(s')/π(s)) = π(s')q(s→s')
//    π(s')P(s'→s) = π(s')q(s'→s')·1 = π(s')q(s→s')

// In both cases, detailed balance is satisfied: π(s)P(s→s') = π(s')P(s'→s)

// Therefore, random-walk Metropolis-Hastings sampling is a valid MCMC algorithm.

// ## 2. Proof that Gibbs Sampling is a Special Case of MH with Acceptance Rate 1

// In Gibbs sampling, we:
// 1. Randomly select a coordinate index i
// 2. Sample coordinate s_i from the conditional distribution p(s_i'|s_j≠i)

// Let's denote:
// - s = (s₁, s₂, ..., sₙ) as the current state
// - s' = (s₁, s₂, ..., s_i', ..., sₙ) as the proposed state, differing only in coordinate i

// The MH acceptance probability is:
// α(s→s') = min(1, [π(s')q(s'→s)]/[π(s)q(s→s')])

// For Gibbs sampling:
// - q(s→s') = p(s_i'|s_j≠i) is the proposal distribution
// - q(s'→s) = p(s_i|s_j≠i') is the reverse proposal

// Using properties of conditional probability:
// p(s_i'|s_j≠i) = p(s')/p(s_j≠i)
// p(s_i|s_j≠i') = p(s)/p(s_j≠i')

// Since s and s' differ only in coordinate i, p(s_j≠i) = p(s_j≠i'). Substituting into the acceptance formula:

// α(s→s') = min(1, [π(s')p(s_i|s_j≠i')]/[π(s)p(s_i'|s_j≠i)])
//         = min(1, [π(s')(p(s)/p(s_j≠i'))]/[π(s)(p(s')/p(s_j≠i))])

// Since p(s_j≠i) = p(s_j≠i'), and π(s) ∝ p(s), this simplifies to:

// α(s→s') = min(1, [p(s')/Z·p(s)]/[p(s)/Z·p(s')])
//         = min(1, 1)
//         = 1

// Therefore, the acceptance probability for Gibbs sampling is always 1, proving it is a special case of Metropolis-Hastings with guaranteed acceptance.

// ## 3. Cyclic vs. Random-Order Gibbs Sampling (Optional Question)

// To prove cyclic Gibbs sampling yields the same stationary distribution as random-order Gibbs sampling:

// Let π(s) be the target distribution, and let T_i represent the transition operator for updating the i-th coordinate according to p(s_i|s_j≠i).

// For random-order Gibbs, we've already shown it satisfies detailed balance with respect to π, making π its stationary distribution.

// For cyclic Gibbs, the transition kernel is P_cyclic = T_n ∘ T_{n-1} ∘ ... ∘ T_1 (composition of operators).

// Each operator T_i preserves the target distribution π. This is because sampling from the exact conditional distribution p(s_i|s_j≠i) maintains the joint distribution π.

// Since each T_i preserves π, their composition P_cyclic also preserves π, meaning:
// - If s ~ π, then P_cyclic(s) ~ π

// Given the assumption that "the Markov chain can access all states under the fixed ordering," the cyclic Gibbs chain is irreducible and aperiodic, making it ergodic.

// Since both random-order and cyclic Gibbs chains are ergodic and have the same stationary distribution π, they will both converge to the same distribution regardless of starting state.

// While both methods yield the same stationary distribution, they may have different convergence rates, with random-order typically mixing faster in practice.