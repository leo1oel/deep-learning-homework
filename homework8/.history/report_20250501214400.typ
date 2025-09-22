#import "template.typ": *
// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Deep Learning: Homework 8",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
= Q & A
== Problem 1
We prove that when $epsilon_i ~ Q(0,1)$ are i.i.d. Gumbel random variables, the random variable $k = arg max_i (x_i + epsilon_i)$ follows the softmax distribution with logits $x_i$.

The probability that $k = i$ is:

$
P(k = i) = P(x_i + epsilon_i > x_j + epsilon_j "for all" j != i)
$

This is equivalent to:

$
P(k = i) = integral_(-infinity)^(infinity) p(epsilon_i)  P(epsilon_i > (x_j - x_i) + epsilon_j "for all" j != i | epsilon_i) d epsilon_i
$

Since the $epsilon_j$ are independent with CDF, $F(epsilon_j) = exp(-exp(-epsilon_j))$:

$
P(epsilon_i > (x_j - x_i) + epsilon_j "for all" j != i | epsilon_i) &= product_(j != i) exp(-exp(-epsilon_i + (x_j - x_i)))\
&= exp(-sum_(j != i) exp(-epsilon_i + (x_j - x_i)))
$

Substituting into our integral:

$
P(k = i) = integral_(-infinity)^(infinity) exp(-epsilon_i - exp(-epsilon_i)) exp(-sum_(j != i) exp(-epsilon_i + (x_j - x_i))) d epsilon_i \
= integral_(-infinity)^(infinity) exp(-epsilon_i - exp(-epsilon_i) (1 + sum_(j != i) exp(x_j - x_i))) d epsilon_i
$

Using the substitution $u = exp(-epsilon_i)$, we get:
- $epsilon_i = -ln(u)$
- $d epsilon_i = -1/u d u$

This transforms our integral:

$
P(k = i) = integral_0^infinity exp(ln(u) - u ((sum_(j=0)^(K-1) exp(x_j)) / exp(x_i))) 1/u d u
$

With another substitution $v = u (sum_(j=0)^(K-1) exp(x_j)) / exp(x_i)$:

$
P(k = i) = exp(x_i) / (sum_(j=0)^(K-1) exp(x_j)) integral_0^infinity exp(-v) d v
= exp(x_i) / (sum_(j=0)^(K-1) exp(x_j))
$

Therefore, we've proven that $k$ follows the softmax distribution with logits $x_i$.

== Problem 2
Since vanilla GCNs struggle with this structural distinction, here are effective approaches:

We can augment each node with structural features that capture cycle information:
- Add a feature that represents the length of the shortest cycle each node participates in
- For Graph A nodes: this value would be 3
- For Graph B nodes: this value would be 4

// Implementation approaches:
// 1. **Preprocessing step**: Before applying the GCN, compute these cycle-based features
// 2. **Enhanced message passing**: Modify the GCN to track path information during message passing, allowing it to detect when messages return to the source node (indicating a cycle)
// 3. **Higher-order graph convolution**: Use k-hop neighborhood information (where k ≥ diameter of the graph)

// ## 2. Generalization to K-Cycles and More Complex Graphs

// This solution generalizes to broader settings with some considerations:

// **Assumptions:**
// - The cycle structure is a discriminative feature for the task
// - Computing cycle information is feasible for the graph size

// **Expressiveness Power:**
// - This approach increases the expressive power of GNNs beyond the limitations of 1-WL test
// - It enables distinguishing structures that standard GCNs find indistinguishable
// - For more complex structures, subgraph-based GNNs that explicitly model k-node subgraphs would provide even greater expressiveness

// **Limitations:**
// 1. **Computational complexity**: Finding all cycles becomes expensive for larger graphs (O(n³) for basic cycle enumeration)
// 2. **Feature engineering dependence**: Requires domain knowledge to determine which structural features are relevant
// 3. **Scalability issues**: For very large graphs, exact cycle enumeration may be prohibitive
// 4. **Generalization challenges**: While effective for cycles, may require different structural features for other graph patterns

// For very general graph classification problems, approaches like Graph Isomorphism Networks (GIN) or subgraph-based GNNs that are more expressive than standard GCNs would be more appropriate as they can automatically learn to distinguish complex topological structures.