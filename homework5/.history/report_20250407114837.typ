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


=== 1

We need to prove:
$
x_t = sqrt(overline(alpha)_t)x_0 + sqrt(1-overline(alpha)_t)epsilon, "where" epsilon ~ cal(N)(0, I)
$

We know that:
$
  x_t &= sqrt(alpha_t)x_(t-1) + sqrt(1-alpha_t)epsilon_(t-1) \
  &= sqrt(alpha_t)sqrt(alpha_(t-1))x_(t-2) + sqrt(alpha_t)sqrt(1-alpha_(t-1))epsilon_(t-2) + sqrt(1-alpha_t)epsilon_(t-1) \
$
Let $w = sqrt(alpha_t)sqrt(1-alpha_(t-1))epsilon_(t-2) + sqrt(1-alpha_t)epsilon_(t-1)$, the mean remains $0$ and the covariance matrix of $w$ is:
$
  E[w w^T] &= E[sqrt(alpha_t)sqrt(1-alpha_(t-1))epsilon_(t-2) epsilon_(t-2)^T sqrt(alpha_t)sqrt(1-alpha_(t-1))^T] + E[sqrt(1-alpha_t)epsilon_(t-1) epsilon_(t-1)^T sqrt(1-alpha_t)] \
  &= alpha_t (1-alpha_(t-1))E[epsilon_(t-2) epsilon_(t-2)^T] + (1-alpha_t)E[epsilon_(t-1) epsilon_(t-1)^T] \
  &= alpha_t (1-alpha_(t-1))I + (1-alpha_t)I \
  &= (1 - alpha_t alpha_(t-1))I
$
Thus, $w$ is a Gaussian random variable with mean $0$ and covariance matrix $(1 - alpha_t alpha_(t-1))I$.
$
  x_t &= sqrt(alpha_t alpha_(t-1))x_(t-2) + sqrt(1-alpha_t alpha_(t-1))epsilon_(t-2)\
  &= sqrt(alpha_t alpha_(t - 1) alpha_(t - 2))x_(t-3) + sqrt(1-alpha_t alpha_(t - 1) alpha_(t - 2))epsilon_(t-3) \
  &= ... \
  &= sqrt(overline(alpha)_t)x_0 + sqrt(1-overline(alpha)_t)epsilon_0
$
So we have proved that $x_t ~ cal(N)(sqrt(overline(alpha)_t)x_0, (1-overline(alpha)_t)I)$.
=== 2
$
  q(x_(t - 1) | x_t, x_0) = (q(x_t | x_(t - 1), x_0)q(x_(t - 1) | x_0)) / q(x_t | x_0)\
  = (cal(N)(x_t | sqrt(alpha_t)x_(t - 1), (1-alpha_t)I) cal(N)(x_(t - 1) | sqrt(overline(alpha)_(t - 1))x_0, (1-overline(alpha)_(t - 1))I)) / (cal(N)(x_t | sqrt(overline(alpha)_t)x_0, (1-overline(alpha)_t)I)) \
  prop exp(-1/2(x_t - sqrt(alpha_t)x_(t - 1))^2 / (1-alpha_t) - 1/2(x_(t - 1) - sqrt(overline(alpha)_(t - 1))x_0)^2 / (1-overline(alpha)_(t - 1)) + 1/2(x_t - sqrt(overline(alpha)_t)x_0)^2 / (1-overline(alpha)_t))
$
We let $x = x_t, y = x_(t - 1), z = x_0, a = alpha_t, b = overline(alpha)_(t - 1), c = overline(alpha)_t$, then we consider
$
  f(y) = -(x - sqrt(a)y)^2 / (2(1-a)) - (y - sqrt(b)z)^2 / (2(1-b)) + (x - sqrt(c)z)^2 / (2(1-c))
$
Let $f'(y) = 0$, we have
$
  y = ((1-b)sqrt(a))/(1 - a b) x + ((1-a)sqrt(b))/(1 - a b) z
$
Thus
$
tilde(mu)_t = ((1 - overline(alpha)_(t - 1)) sqrt(alpha_t))/(1 - alpha_t overline(alpha)_(t - 1)) x_t + ((1 - alpha_t) sqrt(overline(alpha)_(t - 1)))/(1 - alpha_t overline(alpha)_(t - 1)) x_0 = ((1 - overline(alpha)_(t - 1)) sqrt(alpha_t))/(1 - overline(alpha)_(t)) x_t + ((1 - alpha_t) sqrt(overline(alpha)_(t - 1)))/(1 - overline(alpha)_(t)) x_0
$
We also know that
$
  x_t = sqrt(overline(alpha)_t)x_0 + sqrt(1-overline(alpha)_t)epsilon_0
$
So we have
$
  tilde(mu)_t &= ((1 - overline(alpha)_(t - 1)) sqrt(alpha_t) x_t +  (1 - alpha_t) sqrt(overline(alpha)_(t - 1)) (x_t - sqrt(1-overline(alpha)_t)epsilon_0)/sqrt(overline(alpha)_t))/(1 - overline(alpha)_(t)) \
&= ((1 - overline(alpha)_(t - 1)) sqrt(alpha_t) + (1 - alpha_t) sqrt(overline(alpha)_(t - 1))/sqrt(overline(alpha)_t))/(1 - overline(alpha)_(t)) x_t - (1 - alpha_t) sqrt(overline(alpha)_(t - 1)) sqrt(1-overline(alpha)_t)/((1 - overline(alpha)_(t)) sqrt(overline(alpha)_t)) epsilon_0 \
&= 1/(sqrt(alpha_t)) x_t - (1 - alpha_t)/(sqrt(1 - overline(alpha)_t) sqrt(alpha_t)) epsilon_0 \
&= 1/(sqrt(alpha_t)) (x_t - (1-alpha_t)/sqrt(1-overline(alpha)_t)epsilon_0)
$
=== 3
Since
$
  -log p_theta (x_0) <= - log p_theta (x_0) + D_("KL")(q(x_(1:T)|x_0)||p_theta (x_(1:T)|x_0))
$
Take expectation on both sides, we have
$
  E_(q(x_0))[-log p_theta (x_0)] <= E_(q(x_0))[-log p_theta (x_0) + D_("KL")(q(x_(1:T)|x_0)||p_theta (x_(1:T)|x_0))]
$
RHS is
$
  E_(q(x_0))[-log p_theta (x_0) + D_("KL")(q(x_(1:T)|x_0)||p_theta (x_(1:T)|x_0))] = E_(q(x_0))[- log p_theta (x_0) + E_(q(x_(1:T)|x_0))[log (q(x_(1:T)|x_0))/(p_theta (x_(1:T)|x_0))]]\
  = E_(q(x_(0:T)))[- log p_theta (x_0)] + E_(q(x_0))[E_(q(x_(1:T)|x_0))[log (q(x_(1:T)|x_0))/(p_theta (x_(1:T)|x_0))]] \
  = E_(q(x_(0:T)))[- log p_theta (x_0) + log (q(x_(1:T)|x_0))/(p_theta (x_(1:T)|x_0))]\
  = E_(q(x_(0:T)))[log (q(x_(1:T)|x_0))/(p_theta (x_(0:T)))]\
$
Thus
$
  E_(q(x_(0:T)))[log (q(x_(1:T)|x_0))/(p_theta (x_(0:T)))] >= - E_(q(x_0))[log p_theta (x_0)]
$

$
L & = E_q [- log frac(p_theta (bold(x)_(0:T)), q(bold(x)_(1:T)|bold(x)_0))] #h(1fr) (17) \
& = E_q [- log p(bold(x)_T) - sum_(t>=1) log frac(p_theta (bold(x)_(t-1)|bold(x)_t), q(bold(x)_t|bold(x)_(t-1)))] #h(1fr) (18) \
& = E_q [- log p(bold(x)_T) - sum_(t>=1) log frac(p_theta (bold(x)_(t-1)|bold(x)_t), q(bold(x)_t|bold(x)_(t-1))) - log frac(p_theta (bold(x)_0|bold(x)_1), q(bold(x)_1|bold(x)_0))] #h(1fr) (19) \
& = E_q [- log p(bold(x)_T) - sum_(t>1) log (frac(p_theta (bold(x)_(t-1)|bold(x)_t), q(bold(x)_(t-1)|bold(x)_t, bold(x)_0)) dot frac(q(bold(x)_(t-1)|bold(x)_0), q(bold(x)_t|bold(x)_0))) - log frac(p_theta (bold(x)_0|bold(x)_1), q(bold(x)_1|bold(x)_0))] #h(1fr) (20) \
& = E_q [log frac(p(bold(x)_T), q(bold(x)_T|bold(x)_0)) - sum_(t>1) log frac(p_theta (bold(x)_(t-1)|bold(x)_t), q(bold(x)_(t-1)|bold(x)_t, bold(x)_0)) - log p_theta (bold(x)_0|bold(x)_1)] #h(1fr) (21) \ \
& = E_q [ D_"KL"(q(bold(x)_T|bold(x)_0) || p(bold(x)_T)) + sum_(t>1) D_"KL"(q(bold(x)_(t-1)|bold(x)_t, bold(x)_0) || p_theta (bold(x)_(t-1)|bold(x)_t)) - log p_theta (bold(x)_0|bold(x)_1) ] #h(1fr) (22)
$


