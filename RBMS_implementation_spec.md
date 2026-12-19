# Implement Ray-Bundle Surface Metric Supervision (RBMS) for DUSt3R

## 1. Goal and scope

Implement RBMS as an optional auxiliary training loss for the existing DUSt3R model. It preserves local surface geometry by penalizing relative metric deformation and incorrect signed ray-length variation. Neither loss requires cross-view point correspondences.

Preserve the original architecture, pointmap and confidence heads, baseline loss, pair sampling, and image-only inference. Do not implement rendering, meshing, point matching, triangulation, scene fusion, global matrix assembly, scene caches, or additional network heads. Use the existing training pair and all eligible local pixel stencils.

Implement the main method first, test it, then add the optional ablations. Inspect the repository and training criterion before changing code; the notation below describes interfaces, not assumed identifiers in a particular fork.

## 2. Inputs and conventions

For an ordered pair, DUSt3R predicts \(X^{1,1},X^{2,1}\), both expressed in camera 1's frame. Reference pointmaps are \(\bar X^{1,1},\bar X^{2,1}\). Let \(v\in\{1,2\}\) index the view; a pixel is \(\mathbf u=(u_1,u_2)^\top=(x,y)^\top\).

Required post-augmentation inputs:

| Symbol | Shape per view | Meaning |
|---|---|---|
| \(X^{v,1}\) | \(H_v\times W_v\times3\) | Predicted pointmap |
| \(\bar X^{v,1}\) | \(H_v\times W_v\times3\) | Reference pointmap in camera 1 frame |
| \(\mathcal D^v\) | \(H_v\times W_v\) | Valid reference-pixel mask |
| \(D_v\) | \(H_v\times W_v\) | Reference optical-axis depth |
| \(K_v\) | \(3\times3\) | Post-augmentation intrinsics |
| \((R_v,\mathbf t_v)\) | \(3\times3,\ 3\) | Camera-to-world pose |
| \(C^v\) | \(H_v\times W_v\) | Confidence (optional ablation only) |

A minibatch adds a leading batch dimension. The two view resolutions need not match. Process each view separately and reduce across both views per pair.

If needed, construct the reference pointmaps:

$$
\bar X^{v,1}(\mathbf u)=R_1^\top
(R_vD_v(\mathbf u)K_v^{-1}\tilde{\mathbf u}+\mathbf t_v-\mathbf t_1),
\qquad \tilde{\mathbf u}=(u_1,u_2,1)^\top.
$$

Inspect pose/depth conventions; invert world-to-camera poses if necessary. If depth is absent but reference pointmaps and camera poses exist, derive optical-axis depth from the third coordinate in the observing camera frame, not Euclidean range. Preserve the dataset's pixel-center convention. Cropping/resizing must be reflected in intrinsics, masks and depth maps. Do not transform the second pointmap again if already in camera 1 coordinates.

If required metadata is unavailable or inconsistent, report the blocker; do not invent intrinsics or poses.

### Shared scale normalization

Reuse DUSt3R's joint average-distance scale factors and reference-valid masks before auxiliary filtering:

$$
z=\frac{\sum_{v=1}^2\sum_{\mathbf u\in\mathcal D^v}\|X^{v,1}(\mathbf u)\|_2}
{|\mathcal D^1|+|\mathcal D^2|},
\qquad
\bar z=\operatorname{norm}(\bar X^{1,1},\bar X^{2,1}).
$$

$$
Y^v=X^{v,1}/z,\qquad \bar Y^v=\bar X^{v,1}/\bar z.
$$

The two predictions share \(z\); the two references share \(\bar z\). Do not independently normalize views, stencils, or patches. Preserve autograd through \(z\); reference data are fixed. Reuse baseline numerical validity safeguards. Never include NaNs outside the mask via multiplication by zero. If the repository uses a different normalization mode, report the incompatibility instead of silently changing it.

## 3. Local stencils and reference-only masks

Each \(2\times2\) pixel cell supplies two ordered three-point stencils:

    A -- B
    |    |
    C -- D

    Upper-left:  (u0,u1,u2) = (A,B,C), sigma = +1
    Lower-right: (u0,u1,u2) = (D,C,B), sigma = -1

The first difference is horizontal, the second vertical. Use identical ordering in prediction and reference. All eligible stencils are gathered by grid slicing, not a constructed mesh or an explicit point search.

Reference tangent and metric:

$$
\bar T_p=[\bar Y(\mathbf u_1)-\bar Y(\mathbf u_0),\
\bar Y(\mathbf u_2)-\bar Y(\mathbf u_0)]\in\mathbb R^{3\times2},
\qquad\bar G_p=\bar T_p^\top\bar T_p.
$$

Reject a stencil if any of these fails:

1. All three pixels are valid, with finite reference coordinates and finite positive optical-axis depths.
2. Every edge, including the diagonal, satisfies \(|D_i-D_j|/\min(D_i,D_j)\le\tau_D\).
3. The reference Gram matrix satisfies \(\lambda_{\min}(\bar G_p)\ge\tau_G>0\) and \(\lambda_{\max}/\lambda_{\min}\le\kappa_{\max}\).
4. Its anchor off-axis angle \(\theta\le\theta_{\max}\) and acute incidence angle \(\psi\le\psi_{\max}\).

For angles, compute the calibrated anchor direction:

$$
q=K_v^{-1}\tilde{\mathbf u}_0,\quad
d_c=q/\|q\|_2,\quad \cos\theta=d_{c,z},
\qquad \bar d=R_1^\top R_v d_c.
$$

If \(\bar t_1,\bar t_2\) are the columns of \(\bar T_p\), use the unit stencil normal
\(\bar n=(\bar t_1\times\bar t_2)/\|\bar t_1\times\bar t_2\|_2\)
and \(\cos\psi=|\bar n^\top\bar d|\). Reject zero-area stencils. Compare the cosines directly to the configured angle limits; no inverse trigonometric evaluation is necessary.

Use all checks together. The continuous square-pixel pinhole bound \(\kappa(G_{\mathbf x})\le\sec^2\theta\,\sec^2\psi\) motivates the angle limits, but it cannot detect discontinuities or guarantee finite-stencil numerical stability. Do not remove the depth-jump and discrete numerical checks. Existing reference depth-edge masks may be applied as additional filters. No planarity assumption. Do not select stencils using predictions or learned confidence.

Record accepted-stencil counts, fractions, and rejection reasons per view.

## 4. Loss A: reference-relative intrinsic metric

For every retained stencil \(p\):

$$
T_p=[Y(\mathbf u_1)-Y(\mathbf u_0),\
     Y(\mathbf u_2)-Y(\mathbf u_0)],\qquad G_p=T_p^\top T_p.
$$

The target relative strain is

$$
E_p=\tfrac12(\bar G_p^{-1/2}G_p\bar G_p^{-1/2}-I_2).
$$

Evaluate it without a symmetric inverse square root. Let \(\bar G_p=L_pL_p^\top\) be the reference Cholesky factorization. Use triangular solves:

$$
W_p=L_p^{-1}T_p^\top,\qquad E_p^{(L)}=\tfrac12(W_pW_p^\top-I_2).
$$

Here \(L_p\in\mathbb R^{2\times2}\), \(T_p\in\mathbb R^{3\times2}\), \(W_p\in\mathbb R^{2\times3}\), and \(\|E_p^{(L)}\|_F=\|E_p\|_F\). The reference factor is fixed; \(T_p\) is differentiable. Only factor eligible reference matrices.

Per-stencil error:

$$
\ell_{G,p}=\sqrt{\sum_{i,j=1}^2(E_{p,ij}^{(L)})^2+\epsilon_G^2}-\epsilon_G.
$$

Implement the radicand via squared entries directly. Do not calculate an unregularized square root and then square it again. No predicted-metric inversion or SVD. Singular predicted tangents are allowed; the original regression remains necessary to anchor geometry.

**Interpretation:** the metric measures two local squared lengths and their inner product (equivalently, all three stencil edge lengths). Relative strain penalizes local stretch, compression and shear, while preserving a rigid motion of the normalized patch. It does not constrain every isometric bending mode.

## 5. Loss B: camera-calibrated signed ray slope

Observing camera center in the normalized reference gauge of camera 1:

$$
\tilde o_v=\frac{R_1^\top(\mathbf t_v-\mathbf t_1)}{\bar z},\qquad
\tilde o_1=0.
$$

Calculate stable log ray length (not optical-axis depth):

$$
h_v(\mathbf u)=\tfrac12\log(\|Y^v(\mathbf u)-\tilde o_v\|_2^2+\eta^2),
\qquad
\bar h_v(\mathbf u)=\tfrac12\log(\|\bar Y^v(\mathbf u)-\tilde o_v\|_2^2+\eta^2).
$$

Use the identical fixed center and positive \(\eta\) for prediction and reference. Do not project predictions onto reference rays.

For the same retained stencils, calculate signed slope vectors:

$$
g_p=\sigma_p
\begin{bmatrix}h(\mathbf u_1)-h(\mathbf u_0)\\h(\mathbf u_2)-h(\mathbf u_0)\end{bmatrix},
\quad
\bar g_p=\sigma_p
\begin{bmatrix}\bar h(\mathbf u_1)-\bar h(\mathbf u_0)\\\bar h(\mathbf u_2)-\bar h(\mathbf u_0)\end{bmatrix}.
$$

The calibrated angular metric at the reference anchor is

$$
A=K_v^{-1}
\begin{bmatrix}1&0\\0&1\\0&0\end{bmatrix},\qquad
J_d=\frac{(I_3-d_cd_c^\top)A}{\|q\|_2},\qquad
G_{d,p}=J_d^\top J_d.
$$

Use this general intrinsics formula, including unequal focal lengths/skew; camera rotation cancels in the Gram matrix. A per-view solve/inverse of the fixed \(K_v\) is sufficient. Keep the angular metric reference-only, never prediction-dependent.

With \(G_{d,p}=L_{d,p}L_{d,p}^\top\) via Cholesky,

$$
a_p=L_{d,p}^{-1}(g_p-\bar g_p),\qquad
\ell_{s,p}=\sqrt{a_p^\top a_p+\epsilon_s^2}-\epsilon_s.
$$

Use a triangular solve with a \(2\times1\) right-hand side and compute the radicand directly. A failed reference factorization is a data/numerical diagnostic, not a prediction-dependent eligibility rule.

**Interpretation:** the angular metric converts log-range derivatives in pixel coordinates to calibrated relative-range variation in angular coordinates. On a smooth ray-adherent surface,

$$
G_{\mathbf x}=\nabla r\nabla r^\top+r^2G_d,\qquad
\|\nabla\log r\|_{G_d^{-1}}=\tan\psi,\qquad
\sqrt{\det G_{\mathbf x}}=r^2\sqrt{\det G_d}/\cos\psi.
$$

The exact discrete endpoint identity is

$$
\|\mathbf x_j-\mathbf x_i\|_2^2=(r_j-r_i)^2+r_ir_j\|d_j-d_i\|_2^2.
$$

These identities motivate the method; only the finite-difference and Gram operations above are needed in training. The slope penalty generally responds at first order to planar normal-direction perturbation, whereas intrinsic strain responds at second order. For unrestricted pointmaps it is a calibrated range penalty, not an exact predicted-normal-angle error. Both have blind spots.

## 6. Reduction and integration

For a pair let \(\mathcal P^v\) be eligible stencils in view \(v\), \(m=\sum_v|\mathcal P^v|\). Reduce both losses over the same stencils:

$$
\mathcal L_G=\frac{\sum_v\sum_{p\in\mathcal P^v}\ell_{G,p}}{m},
\qquad
\mathcal L_s=\frac{\sum_v\sum_{p\in\mathcal P^v}\ell_{s,p}}{m}.
$$

Use uniform weights by default. If \(m=0\), both auxiliary losses are finite differentiable zeros; keep ordinary baseline supervision. Average pair losses over the minibatch, including zero-stencil pairs.

$$
\boxed{\mathcal L_{\rm total}=\mathcal L_{\rm DUSt3R}+
\lambda(\mathcal L_G+\beta\mathcal L_s)}
$$

Preserve the existing baseline loss, confidence weighting/regularization, and reduction. Reuse its normalization factors. With the feature disabled or \(\lambda=0\), bypass all auxiliary computations and metadata requirements to guarantee baseline parity.

Implement a standalone loss helper/module integrated through the current criterion/configuration. Conceptual pseudocode (adapt to the actual repository):

    baseline_loss, info = original_criterion(...)
    if rbms_enabled and lambda_rbms != 0:
        metric_per_pair, slope_per_pair, stats = rbms_auxiliary(...)
        aux = lambda_rbms * (metric_per_pair + beta * slope_per_pair).mean()
        total_loss = baseline_loss + aux
    else:
        total_loss = baseline_loss

### Numerical and performance requirements

- Use batched grid slicing, gathers, products and triangular solves. No Python loops over individual pixels/stencils or global matrices.
- Reference matrices, calibration, masks and Cholesky factors are fixed. Calculate factors once per post-augmentation batch, not an offline scene cache.
- Disable mixed-precision autocasting for sensitive geometry operations; FP32 minimum, FP64 for diagnostic comparison.
- Filter invalid reference inputs before normalizing normals, evaluating eigenspectra or factorizing. Gather eligible stencils; never rely on masking undefined operations afterwards. Use factorization diagnostics.
- Nonfinite predictions on valid pixels must be diagnosed; do not silently exclude them or clamp the loss.
- Additional time and memory are linear in pixel count. Measure actual GPU time, memory, and retained coverage.

### Suggested pilot configuration

These are provisional engineering defaults, not empirically tuned hyperparameters. Expose all of them through the current configuration.

| Setting | Starting value | Purpose |
|---|---:|---|
| rbms_enabled | False | Baseline by default |
| lambda_rbms | 0.01 when enabled | Auxiliary weight |
| beta | 1.0 | Relative slope weight |
| theta_max_deg | 70 | Reference off-axis limit |
| psi_max_deg | 75 | Reference incidence limit |
| tau_D | 0.05 | Relative depth-jump threshold |
| tau_G | 1e-12 | Min eigenvalue in normalized squared-length units |
| kappa_max | 1e4 | Finite-stencil condition cap |
| eta | 1e-6 | Log-range safeguard in normalized units |
| epsilon_G, epsilon_s | 1e-3 each | Smoothed robust penalty |

Calibrate \(\lambda,\beta\) from baseline/auxiliary gradient magnitudes and validation results, not only raw loss values. No activation gate or warm-up initially; if needed, add a fixed warm-up after documenting pilot instability. Tune angle/depth filters using reference coverage; a strict depth-jump threshold may reject steep but legitimate smooth patches.

## 7. Required verification before training

Include deterministic synthetic unit tests (FP64 reference and FP32 implementation) and an actual training smoke test.

| Test | Acceptance criteria |
|---|---|
| Reference equality | \(Y=\bar Y\): both auxiliary losses zero within tolerance; gradients finite and zero |
| Invalid/empty | All-invalid, NaNs outside valid mask, no eligible stencils, degenerate reference and dimensions below \(2\times2\): safe zero auxiliary, original baseline preserved |
| Rigid invariance | Translate/rotate normalized patch: metric unchanged; slope need not be invariant |
| Stretch | Stretch one local tangent by \(s\): principal metric eigenvalues \(s^2,1\); analytic strain agrees |
| Ray identity | Direct squared edges agree with the discrete ray identity for nonzero unsmoothed ranges |
| Planar geometry | Square-pixel fronto-parallel plane: \(G_{\mathbf x}=(Z_0^2/f^2)I_2\); incidence/area identities and continuous condition bound agree off-axis |
| General intrinsics | Analytic \(J_d\) agrees with finite differences for unequal focal lengths and skew |
| Camera conventions | Known nontrivial relative pose: both losses zero for GT pointmaps; camera 2 uses correct normalized observing center |
| Shared scale | Multiply both raw predicted maps by the same positive scalar: losses unchanged away from normalization safeguards |
| Gradient check | Autograd agrees with central finite differences including \(z\); gradients reach both predictions |
| Mask guard | Known discontinuities, degenerate and grazing stencils rejected; valid stencils remain |
| Baseline parity | Disabled RBMS or zero weight: original loss, gradients and inference unchanged |
| Training smoke | Several actual minibatch forward/backward updates finite; report runtime, memory, coverage and auxiliary magnitude |

Report numerical tolerances, dtype, and failures. Passing these tests does not establish reconstruction improvement.

## 8. Optional ablations after core correctness

| Run | Additional loss |
|---|---|
| A | None (original DUSt3R) |
| B | Direct tangent differences \(\rho(\|T-\bar T\|_F/\|\bar T\|_F)\) using the same masks |
| C | Intrinsic metric only (\(\beta=0\)) |
| D | Angular slope only (disable the metric term explicitly) |
| E | Combined RBMS |
| F | E with detached confidence-weighted stencil means |

For F only, define \(w_p=\operatorname{sg}[\frac13\sum_{k=0}^{2}C(\mathbf u_k)/(1+C(\mathbf u_k))]\). Use \(\sum w_p\ell_p/\sum w_p\) for both terms, with safe empty handling. Stop gradients into the weights, retain the existing confidence loss and never use confidence for eligibility. This is an experimental weighting choice, not a calibrated uncertainty model.

Keep data splits and other settings controlled. Evaluate reconstruction accuracy/completeness, normal agreement, local metric distortion, plane deviation on known planar patches, reconstruction after standard global alignment, time and memory. Report a null result honestly; decreasing auxiliary losses alone does not prove improved geometry.

## 9. Required deliverables from the implementing agent

1. Identify the actual repository's prediction, GT, pose, depth and scale conventions, and the minimal integration point.
2. Implement the vectorized optional loss and configuration with baseline parity.
3. Add and run unit tests and a training smoke test; report pass/fail, numerical tolerances, and missing metadata if any.
4. Provide the changed-file list, reproducible commands for A–F (identify unimplemented optional controls), and initial coverage/time/memory measurements.

Complete correctness and integration before launching expensive full training. Do not silently deviate from the equations or expand scope.

---

Source methodology: *Ray-Bundle Surface Metric Supervision for DUSt3R*, revised proposal, version 1. This document is the implementation-focused specification. The configuration defaults above are additional pilot choices, not results.
