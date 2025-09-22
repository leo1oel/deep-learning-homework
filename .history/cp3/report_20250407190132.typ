#import "template.typ": *

// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Deep Learning Coding Project 3 Report",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
= EBM
- The mean squared difference between the corrupted images and the ground truth images is 0.0001.
- The mean squared difference between the recovered images and the ground truth images is 0.0001.
examples: Corrupted and Ground Truth and Recovered
#grid(
  columns: 3,
  gutter: 10pt,
  image("ebm/1/corrupted.png"),
  image("ebm/1/groundtruth.png"),
  image("ebm/recovered.png"),
)
= VAE
Some examples:
#grid(
  columns: 10,
  gutter: 10pt,
  image("vae/generated/0/0_000.png"),
  image("vae/generated/1/1_000.png"),
  image("vae/generated/2/2_000.png"),
  image("vae/generated/3/3_000.png"),
  image("vae/generated/4/4_000.png"),
  image("vae/generated/5/5_000.png"),
  image("vae/generated/6/6_000.png"),
  image("vae/generated/7/7_000.png"),
  image("vae/generated/8/8_000.png"),
  image("vae/generated/9/9_000.png"),
)
FID score for 10 classes:

[ 4.520819   6.0729394  8.754173   8.653528   6.846101  14.801728
 11.6117325 16.121384  22.812616   5.6668396]
