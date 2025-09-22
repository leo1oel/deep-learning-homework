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
== Problem 1
Since $x' = x + u$ where $x ~ p_("data")(x)$ and $u ~ "Uniform"([0,1]^d)$, we can rewrite this as:
$
cal(L)(theta) = E_(x ~ p_("data")(x)) E_(u ~ "Uniform"([0,1]^d)) [log hat(p)(x + u)]
$

Now, looking at the definition of $p(x)$:
$
p(x) = integral_([0,1]^d) hat(p)(x + u) d u
$

This can be rewritten as an expectation:
$
p(x) = E_(u ~ "Uniform"([0,1]^d)) [hat(p)(x + u)]
$

Taking the logarithm of both sides:
$
log p(x) = log(E_(u ~ "Uniform"([0,1]^d)) [hat(p)(x + u)])
$

Since the logarithm is a concave function, we can apply Jensen's inequality:
$
log(E_(u ~ "Uniform"([0,1]^d)) [hat(p)(x + u)]) >= E_(u ~ "Uniform"([0,1]^d)) [log hat(p)(x + u)]
$

Therefore:
$
log p(x) >= E_(u ~ "Uniform"([0,1]^d)) [log hat(p)(x + u)]
$

Taking the expectation with respect to $p_("data")(x)$ on both sides:
$
E_(x ~ p_("data")(x)) [log p(x)] >= E_(x ~ p_("data")(x)) E_(u ~ "Uniform"([0,1]^d)) [log hat(p)(x + u)]
$

The right side is exactly our training objective $cal(L)(theta)$, so:
$
E_(x ~ p_("data")(x)) [log p(x)] >= cal(L)(theta)
$
== Problem 2

