# The mathematics

Every step is described here as the code does it ([codec.py](../textkv/codec.py), [calibrate.py](../textkv/calibrate.py), [_rans.py](../textkv/_rans.py)). Ideas that come from others are named.

## The quantity to store

For token $t$ let $x_t \in \mathbb{R}^{N}$ hold the keys (without the rotary position) and values of all layers after the first ones. For Qwen2.5-7B with $m=2$: 25 layers, 512 numbers for the keys of
a layer and 512 for its values, so $N = 25{,}600$.
The first 4 tokens are left out; they are recomputed exactly.

## 1. Prediction from the text

Loading runs the first $m$ layers anyway, so the hidden state $h_t$ at their end costs no bytes. With the features $\varphi_t = (h_t,\ h_{t-1},\ 1)$ the prediction is

$$\hat x_t = \mu + \varphi_t A_1 A_2 ,$$

a linear map of low rank $r$. The full map solves a least-squares problem over the calibration texts with a small ridge term. Its rank is then reduced: $r$ is the smallest of 64, 128, …, 4096 whose
remaining error is at most 1 % above that of the full map.

## 2. Weights: where an error hurts

An error of the same size does more harm in some layers than in others. During calibration a little noise is added to the keys, or the values, of one layer at a time, and the change of the next words is
measured as a KL divergence. Let $\lambda_\ell$ be that KL per unit of noise energy (a geometric mean over the texts). Keys and values of layer $\ell$ get the weight $w_\ell \propto \lambda_\ell^{1/2}$. The error is scaled with $s=\sqrt{w}$:

$$e_t = (x_t - \hat x_t) \odot s .$$

Idea and formula: EmbedKV (arXiv 2612.30841).

## 3. One basis over all layers

Let $C$ be the covariance of $e$ over the calibration texts and $U$ its leading eigenvectors, at most 8,192 by default. The coefficients $y_t = e_t U$ are uncorrelated on the calibration texts, and their spreads
$\sigma_1 \ge \sigma_2 \ge \dots$ fall quickly. Keys and values of all layers share the basis, so what repeats between layers is stored once. This is classical transform coding (Karhunen-Loève), used for KV caches by KVTC
(arXiv 2511.01815) and EmbedKV.

## 4. One step for everything

All coefficients are rounded with the same step $\Delta$: $q_{t,j} = \mathrm{round}(y_{t,j}/\Delta)$. Because the basis is orthonormal, the squared error of $e$ is the sum of the squared errors of the kept coefficients
plus the energy of what the basis leaves out. For fine steps an equal step is the textbook optimum: every direction then has the error $\Delta^2/12$, and a direction with spread $\sigma_j$ costs about

$$\tfrac12 \log_2\!\left(\frac{2\pi e\,\sigma_j^2}{\Delta^2}\right) \text{ bits per token.}$$

For coarse steps, which we use, this is only an approximation. The program starts from the estimate $\tfrac12\log_2(1+2\pi e\,\sigma_j^2/\Delta^2)$, where $2\pi e \approx 17.08$. Directions with $\sigma_j < 0.3\,\Delta$ are dropped.
Then it searches for the smallest $\Delta$ whose real file fits the budget, so the file is never larger than you asked for.

A consequence: the number of kept directions changes in whole steps. Two almost equal steps can therefore keep one direction more or less, which is visible with tiny models and disappears with thousands of directions.

## 5. Entropy coding

Each direction gets one of two probability models, a Gaussian or a Laplace curve, with a mean and a spread rounded to a coarse grid: 16 bits per direction in the file. The one with fewer estimated bits is taken.
Values far outside the curve are written with an escape code. The coder is rANS. Every group of 128 directions is a stream of its own, so CPU threads decode them in parallel. The tables are computed with the same arithmetic on every
machine; [a test](../tests/test_same_bytes.py) compares the bytes with a recorded checksum.

## 6. Going back

$$x'_t = \mu + \varphi_t A_1 A_2 + (\Delta\, q_t\, U^{\mathsf T}) \oslash s .$$

The three terms are one matrix product per 2,048 tokens. Then the keys are rotated to their positions.

## Where the error comes from

- **Rounding:** controlled by $\Delta$, so by the ratio.
- **Dropped directions:** controlled by the ratio too.
- **16-bit arithmetic on the GPU:** small against the other two. The tests read the same file in 16 and in 32 bits and allow a difference of 10 % in the error.

No bound on the change of the model's *answers* is proved. It is measured: [benchmarks](benchmarks.md).

## What is ours

The parts above are known one by one. What we did not find in the works we know is to start the prediction from the text itself by running the first layers again, so that the input of the predictor costs almost no bytes.
AQUA-KV (arXiv 2501.19392) and CORAL-KV (arXiv 2610.12514) predict later layers from earlier ones that are themselves stored. HCache (arXiv 2410.05004) stores hidden states and recomputes from them.
