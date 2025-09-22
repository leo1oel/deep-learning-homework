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
  &= sqrt(alpha_t)sqrt(alpha_(t-1))x_(t-2) + sqrt(1-alpha_t)sqrt(1-alpha_(t-1))epsilon_(t-2) + sqrt(1-alpha_t)epsilon_(t-1) \

$