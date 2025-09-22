#import "template.typ": *
// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Deep Learning: Homework 5",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
= Q & A
== Problem 2
= Solution to Problem 2 (DDPM Objective)

== Proving the Reparameterization Formula

Given the diffusion model where $epsilon_theta$ takes $x_t$ and step $t$ as input to parameterize $mu_theta$, with:

1. Reverse process defined as:
   $
   p_theta (x_(t-1) | x_t) = cal(N) (x_(t-1); mu_theta (x_t, t), Sigma_theta (x_t, t))
   $

2. Forward process defined as:
   $
   q(x_t|x_(t-1)) = cal(N)(x_t; sqrt(alpha_t)x_(t-1), (1 - alpha_t)I)
   $
   $
   q(x_(1:T)|x_0) = product_(t=1)^T q(x_t|x_(t-1))
   $

3. Reparameterization trick:
   $
   x_t = sqrt(alpha_t)x_(t-1) + sqrt(1-alpha_t)epsilon_(t-1), "where" epsilon_(t-1), epsilon_(t-2), ... sim cal(N)(0, I)
   $

=== Part 1: Proving the Direct Relationship Between $x_t$ and $x_0$

We need to prove:
$
x_t = sqrt(bar(alpha)_t)x_0 + sqrt(1-bar(alpha)_t)epsilon, "where" epsilon sim cal(N)(0, I)
$

Let's use mathematical induction to derive this relationship:

For $t = 1$:
$
x_1 = sqrt(alpha_1)x_0 + sqrt(1-alpha_1)epsilon_0
$

Since $bar(alpha)_1 = alpha_1$, this matches our target formula for $t = 1$.

For $t = 2$:
$
x_2 = sqrt(alpha_2)x_1 + sqrt(1-alpha_2)epsilon_1
$

Substituting $x_1$:
$
x_2 = sqrt(alpha_2)(sqrt(alpha_1)x_0 + sqrt(1-alpha_1)epsilon_0) + sqrt(1-alpha_2)epsilon_1
$
$
x_2 = sqrt(alpha_2 alpha_1)x_0 + sqrt(alpha_2(1-alpha_1))epsilon_0 + sqrt(1-alpha_2)epsilon_1
$

Let $bar(alpha)_2 = alpha_2 alpha_1$. Then:
$
x_2 = sqrt(bar(alpha)_2)x_0 + sqrt(alpha_2(1-alpha_1))epsilon_0 + sqrt(1-alpha_2)epsilon_1
$

Now we need to show that the noise term can be expressed as $sqrt(1-bar(alpha)_2)epsilon$ for some $epsilon sim cal(N)(0, I)$.

$
sqrt(alpha_2(1-alpha_1))epsilon_0 + sqrt(1-alpha_2)epsilon_1 = sqrt(1-bar(alpha)_2) cdot (frac(sqrt(alpha_2(1-alpha_1))epsilon_0 + sqrt(1-alpha_2)epsilon_1)(sqrt(1-bar(alpha)_2)))
$

For the term in parentheses to be distributed as $cal(N)(0, I)$, the weights must satisfy:
$
frac(alpha_2(1-alpha_1) + (1-alpha_2))(1-alpha_2 alpha_1) = frac(alpha_2 - alpha_2 alpha_1 + 1 - alpha_2)(1-alpha_2 alpha_1) = frac(1-alpha_2 alpha_1)(1-alpha_2 alpha_1) = 1
$

Thus, we can replace the weighted sum with a single standard normal variable $epsilon'$:
$
x_2 = sqrt(bar(alpha)_2)x_0 + sqrt(1-bar(alpha)_2)epsilon'
$

Extending this pattern by induction for any $t$, we get:
$
x_t = sqrt(bar(alpha)_t)x_0 + sqrt(1-bar(alpha)_t)epsilon
$

Where $bar(alpha)_t = product_(i=1)^t alpha_i$ and $epsilon sim cal(N)(0, I)$.

=== Part 2: Deriving the Conditional Distribution

Given the above relationship, we can directly determine that:
$
q(x_t|x_0) = cal(N)(x_t; sqrt(bar(alpha)_t)x_0, (1-bar(alpha)_t)I)
$

Where $\{a_t\}$ is a given array and $bar(alpha)_t = product_(i=1)^t alpha_i$.

== Conclusion

We have successfully proven that with the reparameterization trick:
$
x_t = sqrt(bar(alpha)_t)x_0 + sqrt(1-bar(alpha)_t)epsilon
$

And consequently:
$
q(x_t|x_0) = cal(N)(x_t; sqrt(bar(alpha)_t)x_0, (1-bar(alpha)_t)I)
$

This allows us to directly sample $x_t$ given only $x_0$ without having to sample the intermediate states, which is computationally more efficient for training diffusion models.