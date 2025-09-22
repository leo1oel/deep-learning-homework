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
When dealing with noisy images where most pixels differ from ground truth (as shown in the Bugs Bunny image), the appropriate process would be:

Initialize the network with the noisy image as the starting state
Apply full asynchronous updates where all neurons are free to change
Run until convergence - let the network iterate through states until it stabilizes
No constraints - since we don't know which pixels are correct, we don't restrict any updates

This works because the Hopfield network's dynamics will naturally push the state toward the nearest energy minimum (stored pattern), and noise tends to distribute the initial state somewhat evenly around the attractor basin.
For Masked Images (Bottom Row):
When handling masked images where unmasked parts match the ground truth exactly (as shown in the Chip and Dale image), the appropriate process would be:

Initialize the network with the partially masked image
Apply constrained updates - only allow neurons corresponding to the masked (unknown) regions to update
Fix the known pixels - clamp the neurons corresponding to unmasked regions to their known values
Run until convergence with these constraints

This approach leverages the fact that the unmasked portions provide reliable information, so we use them as anchors to reconstruct the missing parts.
== Problem 5
== Problem 6
== Problem 7
== Problem 8
== Problem 9
