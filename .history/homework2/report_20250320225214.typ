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
== Problem 5
Let's prove that the given optimization process is equivalent to the standard Expectation-Maximization algorithm.

=== Analysis of the E-step
We need to find $q^t = arg max_q F(theta^t, q)$. Let's expand $F(theta^t, q)$:

$
F(theta^t, q) &= EE_(z ~ q)[log p_(theta^t)(x, z)] + H(q) \
&= EE_(z ~ q)[log p_(theta^t)(x, z)] - EE_(z ~ q)[log q(z)] \
&= EE_(z ~ q)[log p_(theta^t)(x, z) - log q(z)] \
&= EE_(z ~ q)[log (p_(theta^t)(x, z))/q(z)]
$

To maximize $F(theta^t, q)$, we need to find the optimal distribution $q$. Using the method of Lagrange multipliers:

$
cal(L)(q, lambda) &= EE_(z ~ q)[log (p_(theta^t)(x, z))/q(z)] - lambda(EE_(z ~ q)[q(z)] - 1) \
$
Taking the derivative with respect to $q(z)$ and setting it to zero:

$
(partial L)/(partial q(z)) &= log (p_(theta^t)(x, z))/q(z) - 1 - lambda = 0 \
$
Solving for $q(z)$:

$
q(z) &= (p_(theta^t)(x, z))/e^(1+lambda) \
$

Since $sum_z q(z) = 1$, we can determine:

$
e^(1+lambda) = sum_z p_(theta^t)(x, z) = p_(theta^t)(x)
$

Therefore:

$
q^t (z) = (p_(theta^t)(x, z))/(p_(theta^t)(x)) = p(z|x, theta^t)
$

This shows that the optimal distribution $q^t$ obtained in the E-step is precisely the posterior distribution of the latent variables $z$ given the current parameter estimates $theta^t$, which aligns with the standard EM algorithm's E-step.

=== Analysis of the M-step

In the M-step, we fix $q = q^t = p(z|x, theta^t)$ and maximize $F(theta, q^t)$ with respect to $theta$:

$
F(theta, q^t) = EE_(z ~ q^t)[log p_(theta)(x, z)] + H(q^t)
$

Since $H(q^t)$ is independent of $theta$, it can be treated as a constant during the maximization. Therefore, the M-step simplifies to:

$
theta^(t+1) = arg max_theta EE_(z ~ p(z|x, theta^t))[log p_(theta)(x, z)]
$

This is exactly the same as the M-step in the standard EM algorithm, which maximizes the Q-function:

$
theta^(t+1) = arg max_theta Q(theta, theta^t)
$

Therefore, the optimization process described in the problem is indeed equivalent to the EM algorithm.

== Problem 6
=== 1
The Kullback-Leibler divergence between two probability distributions with densities $p_0(x)$ and $p_1(x)$ is defined as:

$
text("KL")(cal(N)_0 || cal(N)_1) = integral p_0(x) log (p_0(x))/(p_1(x)) d x
$

For a d-dimensional Gaussian with mean $mu$ and covariance matrix $Sigma$, the probability density function is:

$
p(x) = 1/((2pi)^(d/2)|Sigma|^(1/2)) exp(-1/2(x-mu)^T Sigma^(-1)(x-mu))
$

So for our two distributions $cal(N)_0(mu_0, Sigma_0)$ and $cal(N)_1(mu_1, Sigma_1)$:

$
p_0(x) = 1/((2pi)^(d/2)|Sigma_0|^(1/2)) exp(-1/2(x-mu_0)^T Sigma_0^(-1)(x-mu_0))
$

$
p_1(x) = 1/((2pi)^(d/2)|Sigma_1|^(1/2)) exp(-1/2(x-mu_1)^T Sigma_1^(-1)(x-mu_1))
$

Substituting and simplifying:

$
log (p_0(x))/(p_1(x)) = 1/2 log (|Sigma_1|)/(|Sigma_0|) - 1/2 (x-mu_0)^T Sigma_0^(-1)(x-mu_0) + 1/2 (x-mu_1)^T Sigma_1^(-1)(x-mu_1)
$

Now we need to compute the expected value of this expression with respect to $p_0(x)$:

$
text("KL")(cal(N)_0 || cal(N)_1) = EE_(x ~ p_0)[log (p_0(x))/(p_1(x))]
$
We prove a lemma first:

$
EE_(x ~ cal(N)(mu, Sigma))[(x-m)^T A(x-m)] = (mu - m)^T A(mu - m) + tr(A Sigma)
$

Proof:
$
EE_(x ~ cal(N)(mu, Sigma))[(x-m)^T A(x-m)] = EE_(x ~ cal(N)(mu, Sigma))[tr((x-m)^T A(x-m))] \
= EE_(x ~ cal(N)(mu, Sigma))[tr(A (x-m)(x-m)^T)] \
= tr(A EE_(x ~ cal(N)(mu, Sigma))[(x-m)(x-m)^T]) \
= tr(A EE_(x ~ cal(N)(mu - m, Sigma))[x x^T])
$
Since $"Cov"(x, x^T) = EE[x x^T] - EE[x] EE[x^T]$, we have:
$
tr(A EE_(x ~ cal(N)(mu - m, Sigma))[x x^T]) = tr(A (Sigma + (mu - m)(mu - m)^T)) \
= tr(A Sigma) + tr(A (mu - m)(mu - m)^T) \
= tr(A Sigma) + (mu - m)^T A (mu - m)
$

Back to the original problem, we have:

$
text("KL")(cal(N)_0 || cal(N)_1) = 1/2 log (|Sigma_1|)/(|Sigma_0|) - 1/2 (tr(Sigma_0^(-1) Sigma_0) + 0) + 1/2 (tr(Sigma_1^(-1) Sigma_0) + (mu_0 - mu_1)^T Sigma_1^(-1) (mu_0 - mu_1)) \
= 1/2 (log (|Sigma_1|)/(|Sigma_0|) + tr(Sigma_1^(-1) Sigma_0) + (mu_1 - mu_0)^T Sigma_1^(-1) (mu_1 - mu_0) - d)
$
=== 2
$
"KL"(lambda p_1 + (1-lambda) p_2 || lambda q_1 + (1-lambda) q_2) &= sum_(x in cal(y)) (lambda p_1(x) + (1-lambda) p_2(x)) dot log (lambda p_1(x) + (1-lambda) p_2(x))/(lambda q_1(x) + (1-lambda) q_2(x)) \
&<= sum_(x in cal(y)) (lambda p_1(x) dot log (lambda p_1(x))/(lambda q_1(x)) + (1-lambda) p_2(x) dot log ((1-lambda) p_2(x))/((1-lambda) q_2(x))) \
&= lambda sum_(x in cal(y)) p_1(x) dot log (p_1(x))/(q_1(x)) + (1-lambda) sum_(x in cal(y)) p_2(x) dot log (p_2(x))/(q_2(x)) \
&= lambda "KL"(p_1 || q_1) + (1-lambda) "KL"(p_2 || q_2)
$
where the inequality holds because of the log sum inequality.
==== log sum inequality
$
sum_(i = 1)^n a_i log (a_i/b_i) = (sum_(i = 1)^n a_i) log (sum_(i = 1)^n a_i)/(sum_(i = 1)^n b_i)
$
Proof:

$f(x) = x log x$ is convex, so by Jensen's inequality:
$
sum_(i = 1)^n a_i log (a_i/b_i) &= sum_(i = 1)^n b_i sum_(i = 1)^n b_i/(sum_(i = 1)^n b_i) f(a_i/b_i) \
&>= sum_(i = 1)^n b_i f(sum_(i = 1)^n b_i/(sum_(i = 1)^n b_i) a_i/b_i) \
&= sum_(i = 1)^n b_i f((sum_(i = 1)^n a_i)/(sum_(i = 1)^n b_i)) \
&= (sum_(i = 1)^n a_i) log (sum_(i = 1)^n a_i)/(sum_(i = 1)^n b_i)
$
=== 3
#image("kl_comparison.png")
=== 4
When using forward KL-divergence $"KL"(p(z|x) || q_ψ (z|x))$ in variational inference, the objective would be:

$
"KL"(p(z|x) || q_ψ (z|x)) = ∫ p(z|x) log(p(z|x)/(q_ψ (z|x))) d z
$

We can rewrite it as:

$
"KL"(p(z|x) || q_ψ (z|x)) = EE_(z ~ p(z|x))[log(p(z|x)/(q_ψ (z|x)))] \
= EE_(z ~ p(z|x))[log p(z|x) - log q_ψ (z|x)]
$

This means our objective would be to minimize:

$
J(ψ) = -EE_(z ~ p(z|x))[log q_ψ (z|x)] + "constant"
$
where the constant term $EE_(z ~ p(z|x))[log p(z|x)]$ doesn't depend on $ψ$.

==== Pros of Using Forward KL in VAEs

1. Mode-covering behavior: Forward KL encourages $q_ψ (z|x)$ to cover all modes of $p(z|x)$, potentially capturing multimodal latent distributions better.

2. Diversity in generated samples: The mode-covering property would lead to more diverse generated samples, as the model tries to represent all modes of the true distribution.

3. Better representation of uncertainty: The approximation would better represent uncertainty by covering more of the probability space where $p(z|x)$ has mass.

4. Reduced mode collapse: It could help mitigate the common problem of mode collapse in generative models.

==== Cons of Using Forward KL in VAEs

1. Intractable sampling: The fundamental issue is that we can't directly sample from $p(z|x)$ to compute the expectation, making direct optimization impossible without additional techniques.

2. Computational complexity: Any workaround to address the sampling issue (like importance sampling) would likely increase computational complexity.

3. Diffuse approximations: The mode-covering behavior might lead to overly diffuse approximations, placing probability mass in regions between modes where the true distribution has little mass.

4. Poor individual samples: While capturing more modes, the quality of individual samples might be lower, as the approximation could place probability mass in low-density regions of the true distribution.

5. Harder optimization landscape: The optimization problem might be more challenging, potentially requiring sophisticated sampling techniques or alternative formulations.

== Problem 7
In the GM-VAE model, we have a generative process with two latent variables:
- $z ~ "Categorical"(π)$, where $P(z=k) = π_k$
- $w|z ~ product_k cal(N)(μ_k, σ²_k I)^I(z=k)$
- $x|w ~ cal(N)(μ_θ (w), σ²_θ (w))$

The joint distribution is factorized as:
$
p_(μ,σ,θ)(x,w,z) = p(z)p_(μ,σ)(w|z)p_θ (x|w)
$

To derive the ELBO, we'll start with the log marginal likelihood and introduce the variational distribution $q_(ψ,φ)(w,z|x)$:

$
log p_(μ,σ,θ)(x) = log ∫∑_z p_(μ,σ,θ)(x,w,z) d w
$

Using Jensen's inequality and the variational distribution:

$
log p_(μ,σ,θ)(x) ≥ EE_(q_(ψ,φ) (w,z|x))[log((p_(μ,σ,θ) (x,w,z))/(q_(ψ,φ) (w,z|x)))]
$

Expanding using the factorizations $p_(μ,σ,θ)(x,w,z) = p(z)p_(μ,σ)(w|z)p_θ (x|w)$ and $q_(ψ,φ)(w,z|x) = q_ψ (w|x)q_φ (z|w,x)$:

$
log p_(μ,σ,θ)(x) ≥ EE_(q_(ψ,φ) (w,z|x))[log p(z) + log p_(μ,σ)(w|z) + log p_θ (x|w) - log q_ψ (w|x) - log q_φ (z|w,x)]
$

This gives us the ELBO with the three requested terms containing $p(z)$, $p_(μ,σ) (w|z)$, and $p_θ (x|w)$:

1. Term containing $p(z)$:
$
EE_(q_(ψ,φ) (w,z|x))[log p(z)] = EE_(q_ψ (w|x))[EE_(q_φ (z|w,x))[log p(z)]]
$
2. Term containing $p_(μ,σ) (w|z)$:
$
EE_(q_(ψ,φ) (w,z|x))[log p_(μ,σ) (w|z)] = EE_(q_ψ (w|x))[EE_(q_φ (z|w,x))[log p_(μ,σ) (w|z)]]
$
3. Term containing $p_θ (x|w)$:
$
EE_(q_(ψ,φ) (w,z|x))[log p_θ (x|w)] = EE_(q_ψ (w|x))[EE_(q_φ (z|w,x))[log p_θ (x|w)]]
$

// ## 2. Designing a Training Procedure for GM-VAE

// Here's a comprehensive training procedure for the GM-VAE:

// ### Model Architecture
// 1. **Encoder networks**:
//    - A neural network that outputs parameters for q_ψ(w|x) = N(μ_ψ(x), σ²_ψ(x))
//    - A neural network that outputs parameters for q_φ(z|w,x) = Categorical(π_φ(w,x))

// 2. **Decoder network**:
//    - A neural network that outputs parameters for p_θ(x|w) = N(μ_θ(w), σ²_θ(w))

// 3. **Prior parameters**:
//    - Mixture component means μ_k and variances σ²_k for each k ∈ {1,...,K}
//    - Categorical prior parameters π = (π₁,...,πₖ)

// ### Training Algorithm
// 1. **Initialize** all model parameters: θ, ψ, φ, μ, σ

// 2. **For each training iteration**:
//    a. Sample a batch of data points {x₁, x₂, ..., x_B}
   
//    b. **Forward pass**:
//       - Compute variational parameters μ_ψ(x), σ_ψ(x) and π_φ(w,x)
//       - Sample w ~ q_ψ(w|x) using the reparameterization trick: w = μ_ψ(x) + σ_ψ(x)·ε, where ε ~ N(0,I)
//       - Sample z ~ q_φ(z|w,x) using the Gumbel-Softmax trick for backpropagation through discrete samples
   
//    c. **Compute ELBO components**:
//       - Reconstruction term: E_q_ψ(w|x)[log p_θ(x|w)]
//       - Prior term for z: E_q_ψ(w|x)q_φ(z|w,x)[log p(z)]
//       - Prior term for w given z: E_q_ψ(w|x)q_φ(z|w,x)[log p_μ,σ(w|z)]
//       - Entropy terms: -E_q_ψ(w|x)[log q_ψ(w|x)] - E_q_ψ(w|x)q_φ(z|w,x)[log q_φ(z|w,x)]
   
//    d. **Compute the negative ELBO loss**:
//       L = -ELBO = -(reconstruction term + prior terms + entropy terms)
   
//    e. **Backward pass**:
//       - Compute gradients ∇L with respect to all parameters
//       - Update parameters using an optimizer (e.g., Adam)

// 3. **Implementation considerations**:
//    - Use KL annealing to gradually increase the weight of KL divergence terms
//    - Add regularization to prevent mixture component collapse
//    - Monitor the individual terms of the ELBO during training
//    - Implement early stopping based on validation performance

// This training procedure allows the GM-VAE to learn a rich latent representation with a mixture of Gaussians as the prior, enabling more complex data modeling compared to standard VAEs with their single Gaussian prior.