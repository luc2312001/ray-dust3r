import Lean

/-!
Checks the algebra of the cached loss and compares the augmented objective with
the original confidence-aware objective. The latter is an arbitrary function:
no squared-loss replacement of DUSt3R, learned-confidence bound, or optimizer
convergence is assumed. The ordered-field results are not restricted to a
particular precision. Rational examples show that their regimes are nonempty.
-/

namespace PathTransport

open Lean.Grind Std

section Objectives

variable {R : Type} {Model : Type}
variable [CommRing R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

def joint (base cache : Model → R) (weight : R) (model : Model) : R :=
  base model + weight * cache model

/-- For exact minimizers, adding a positive auxiliary weight cannot increase
the optimized cache loss, and cannot improve the already minimized base loss. -/
theorem exact_tradeoff (base cache : Model → R) (weight : R) (baseline trained : Model)
    (active : 0 < weight)
    (baseOptimal : ∀ x, base baseline ≤ base x)
    (jointOptimal : ∀ x, joint base cache weight trained ≤ joint base cache weight x) :
    base baseline ≤ base trained ∧ cache trained ≤ cache baseline := by
  refine ⟨baseOptimal trained, ?_⟩
  have hBase := baseOptimal trained
  have hJoint := jointOptimal baseline
  unfold joint at hJoint
  apply Classical.byContradiction
  intro h
  have hWorse : cache baseline < cache trained := LinearOrder.lt_of_not_le h
  have hWeighted := OrderedRing.mul_lt_mul_of_pos_left hWorse active
  grind

/-- Only two one-sided calibration bounds are needed. Validation over the whole
candidate set is one way to ensure them even after the model adapts to its cache.
The two optimizer gaps may be zero. The witness need not be the trained model. -/
theorem target_gain_bound (base cache target : Model → R)
    (weight eps baseGap jointGap : R) (baseline trained witness : Model)
    (active : 0 < weight)
    (baseNear : base baseline ≤ base trained + baseGap)
    (jointNear : joint base cache weight trained ≤ joint base cache weight witness + jointGap)
    (calibratedBaseline : cache baseline ≤ target baseline + eps)
    (calibratedTrained : target trained ≤ cache trained + eps) :
    weight * (target baseline - target trained) ≥
      weight * (cache baseline - cache witness - 2 * eps) -
        (base witness - base baseline + baseGap + jointGap) := by
  have hBaseline := OrderedRing.mul_le_mul_of_nonneg_left
    calibratedBaseline (Std.le_of_lt active)
  have hTrained := OrderedRing.mul_le_mul_of_nonneg_left
    calibratedTrained (Std.le_of_lt active)
  unfold joint at jointNear
  grind

/-- Strict improvement over the original comparator, if a feasible witness
trades a sufficient drop in cached loss for its base-loss cost. -/
theorem strict_target_gain (base cache target : Model → R)
    (weight eps baseGap jointGap : R) (baseline trained witness : Model)
    (active : 0 < weight)
    (baseNear : base baseline ≤ base trained + baseGap)
    (jointNear : joint base cache weight trained ≤ joint base cache weight witness + jointGap)
    (calibratedBaseline : cache baseline ≤ target baseline + eps)
    (calibratedTrained : target trained ≤ cache trained + eps)
    (margin : base witness - base baseline + baseGap + jointGap <
      weight * (cache baseline - cache witness - 2 * eps)) :
    target trained < target baseline := by
  have bound := target_gain_bound base cache target weight eps baseGap jointGap
    baseline trained witness active baseNear jointNear calibratedBaseline calibratedTrained
  apply Classical.byContradiction
  intro h
  have hOrder : target baseline ≤ target trained := LinearOrder.le_of_not_lt h
  have hWeighted := OrderedRing.mul_le_mul_of_nonneg_left hOrder (Std.le_of_lt active)
  grind

/-- A finite-step alternative to optimality: for the same learning rate, the
additional transport direction must align with the target gradient sufficiently
to beat both step remainder bounds. The caller supplies the Taylor bounds. -/
theorem strict_one_step_gain
    (targetHere targetBaseStep targetJointStep rate weight baseAlignment extraAlignment
      baseRemainder jointRemainder : R)
    (baseLower : targetHere - rate * baseAlignment - baseRemainder ≤ targetBaseStep)
    (jointUpper : targetJointStep ≤
      targetHere - rate * (baseAlignment + weight * extraAlignment) + jointRemainder)
    (margin : baseRemainder + jointRemainder < rate * weight * extraAlignment) :
    targetJointStep < targetBaseStep := by
  grind

end Objectives

section Sketch

variable {R : Type}
variable [Field R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

attribute [local instance] Semiring.natCast

/-- Squared norm of the list of scalar row responses of the pulled-back sketch. -/
def energy : List R → R
  | [] => 0
  | x :: xs => x ^ 2 + energy xs

theorem energy_nonneg (responses : List R) : 0 ≤ energy responses := by
  induction responses with
  | nil => exact Std.le_refl _
  | cons x xs ih =>
    have hs : 0 ≤ x ^ 2 := OrderedRing.sq_nonneg
    unfold energy
    grind

theorem energy_zero_iff (responses : List R) :
    energy responses = 0 ↔ ∀ x ∈ responses, x = 0 := by
  induction responses with
  | nil => simp [energy]
  | cons x xs ih =>
    simp only [energy, List.mem_cons, forall_eq_or_imp, ← ih]
    have hs : 0 ≤ x ^ 2 := OrderedRing.sq_nonneg
    have hr := energy_nonneg xs
    constructor
    · intro hz
      have hx : x ^ 2 = 0 := by grind
      exact ⟨by grind, by grind⟩
    · rintro ⟨rfl, ht⟩
      grind

/-- In the proposal, `rows` produces the entries of S M e for an input e.
Any fixed linear pullback or fixed block normalization can be composed in rows. -/
def sketch {Residual : Type} (rows : Residual → List R) (e : Residual) : R :=
  let response := rows e
  energy response * ((response.length : R)⁻¹)

/-- The nonempty hypothesis is the physical precondition K > 0. Lean defines
inverse at zero, but that convention does not make an empty cache an estimator. -/
theorem sketch_nonneg_and_zero_iff {Residual : Type} (rows : Residual → List R)
    (e : Residual) (nonempty : 0 < (rows e).length) :
    0 ≤ sketch rows e ∧ (sketch rows e = 0 ↔ ∀ x ∈ rows e, x = 0) := by
  have hCount : (0 : R) < ((rows e).length : R) :=
    OrderedRing.pos_natCast_of_pos _ nonempty
  have hInverse := Field.IsOrdered.inv_pos_iff.mpr hCount
  have hEnergy := energy_nonneg (rows e)
  simp only [sketch]
  refine ⟨OrderedRing.mul_nonneg hEnergy (Std.le_of_lt hInverse), ?_⟩
  rw [← energy_zero_iff]
  constructor
  · intro h
    apply Classical.byContradiction
    intro hn
    have hp : 0 < energy (rows e) := by grind
    have hProduct := OrderedRing.mul_pos hp hInverse
    grind
  · intro h
    rw [h, Semiring.zero_mul]

end Sketch

section LocalReconstruction

variable {R : Type} [Field R] [LE R] [LT R] [LawfulOrderLT R]

/-- Local restriction of the joint loss, omitting terms independent of the fit. -/
def localJoint (curvature sensitivity weight center leakage x : R) : R :=
  curvature * x ^ 2 + weight * (sensitivity * (x - center) ^ 2 + 2 * leakage * (x - center))

def localFit (curvature sensitivity weight center leakage : R) : R :=
  (weight * (sensitivity * center - leakage)) * (curvature + weight * sensitivity)⁻¹

/-- Completing the square gives the objective gap, including arbitrary (signed) leakage. -/
theorem local_fit_gap (b A w d G x : R) (positive : 0 < b + w * A) :
    localJoint b A w d G x - localJoint b A w d G (localFit b A w d G) =
      (b + w * A) * (x - localFit b A w d G) ^ 2 := by
  have hStationary : (b + w * A) * localFit b A w d G = w * (A * d - G) := by
    have hUnit := Field.mul_inv_cancel (Preorder.ne_of_gt positive)
    unfold localFit
    calc
      _ = w * (A * d - G) * ((b + w * A) * (b + w * A)⁻¹) := by grind
      _ = _ := by rw [hUnit, Semiring.mul_one]
  generalize localFit b A w d G = fit at *
  unfold localJoint
  calc
    _ = (b + w * A) * (x - fit) ^ 2 +
        2 * (x - fit) * ((b + w * A) * fit - w * (A * d - G)) := by grind
    _ = _ := by rw [hStationary]; grind

/-- Reconstruction error of the fitted coordinate before squaring. -/
theorem local_fit_error (b A w d G : R) (positive : 0 < b + w * A) :
    localFit b A w d G - d = -(b * d + w * G) * (b + w * A)⁻¹ := by
  have hUnit := Field.mul_inv_cancel (Preorder.ne_of_gt positive)
  unfold localFit
  calc
    _ = (w * (A * d - G)) * (b + w * A)⁻¹ - d * ((b + w * A) * (b + w * A)⁻¹) := by
      rw [hUnit, Semiring.mul_one]
    _ = _ := by grind

variable [IsLinearOrder R] [OrderedRing R]

theorem local_fit_minimizes (b A w d G x : R) (positive : 0 < b + w * A) :
    localJoint b A w d G (localFit b A w d G) ≤ localJoint b A w d G x := by
  apply OrderedAdd.sub_nonneg_iff.mp
  rw [local_fit_gap b A w d G x positive]
  exact OrderedRing.mul_nonneg (Std.le_of_lt positive) OrderedRing.sq_nonneg

/-- Strict expected gain exactly when the centered conditional variance fits
within the threshold. This is the algebra after taking conditional moments;
it does not assume that any particular lighting law makes leakage centered. -/
theorem centered_risk_threshold (b A w d variance : R) (active : 0 < w) :
    (b * d) ^ 2 + w ^ 2 * variance < d ^ 2 * (b + w * A) ^ 2 ↔
      w * variance < d ^ 2 * (2 * b * A + w * A ^ 2) := by
  have hExpand : d ^ 2 * (b + w * A) ^ 2 - ((b * d) ^ 2 + w ^ 2 * variance) =
      w * (d ^ 2 * (2 * b * A + w * A ^ 2) - w * variance) := by grind
  constructor
  · intro h
    have hPos := OrderedAdd.sub_pos_iff.mpr h
    rw [hExpand] at hPos
    apply OrderedAdd.sub_pos_iff.mp
    apply (Field.IsOrdered.mul_lt_mul_iff_of_pos_left active).mp
    simpa [Semiring.mul_zero] using hPos
  · intro h
    apply OrderedAdd.sub_pos_iff.mp
    rw [hExpand]
    exact OrderedRing.mul_pos active (OrderedAdd.sub_pos_iff.mpr h)

/-- Without leakage, observable modes give a strictly smaller squared
reconstruction error, expressed with the positive denominator cleared. -/
theorem observable_mode_improves (b A w d : R) (curved : 0 < b)
    (visible : 0 < A) (active : 0 < w) (biased : d ≠ 0) :
    (b * d) ^ 2 < d ^ 2 * (b + w * A) ^ 2 := by
  have hdNonneg : 0 ≤ d ^ 2 := OrderedRing.sq_nonneg
  have hd : 0 < d ^ 2 := by grind
  have hA : 0 < A ^ 2 := by
    rw [Semiring.pow_two]
    exact OrderedRing.mul_pos visible visible
  have hLeft := OrderedRing.mul_pos
    (OrderedRing.mul_pos (show (0 : R) < 2 by grind) curved) visible
  have hRight := OrderedRing.mul_pos active hA
  have hSum : 0 < 2 * b * A + w * A ^ 2 := by grind
  have hGain := OrderedRing.mul_pos hd hSum
  have h := (centered_risk_threshold b A w d 0 active).mpr (by
    simpa [Semiring.mul_zero] using hGain)
  simpa [Semiring.mul_zero, Semiring.add_zero] using h

/-- The positive response certificate once the weighted norm inequality
has been established for the diffuse finite-bounce derivative. -/
theorem diffuse_response_pos (rho direct indirectBound full : R)
    (lit : 0 < rho) (dominates : rho * indirectBound < direct)
    (lower : rho * (direct - rho * indirectBound) ≤ full) : 0 < full := by
  have h := OrderedRing.mul_pos lit (OrderedAdd.sub_pos_iff.mpr dominates)
  exact Std.lt_of_lt_of_le h lower

end LocalReconstruction

section Analytic

variable {R : Type} [Field R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

/-- A two-sided error bound, written without a choice of absolute-value notation. -/
def Within (x radius : R) : Prop := -radius ≤ x ∧ x ≤ radius

private theorem within_add {x y a b : R} (hx : Within x a) (hy : Within y b) :
    Within (x + y) (a + b) := by
  obtain ⟨hx₁, hx₂⟩ := hx
  obtain ⟨hy₁, hy₂⟩ := hy
  unfold Within
  constructor <;> grind

private theorem within_mono {x a b : R} (h : Within x a) (hab : a ≤ b) :
    Within x b := by
  obtain ⟨hl, hu⟩ := h
  unfold Within
  constructor <;> grind

private theorem within_mul {x y a b : R} (hx : Within x a) (hy : Within y b) :
    Within (x * y) (a * b) := by
  obtain ⟨hxl, hxu⟩ := hx
  obtain ⟨hyl, hyu⟩ := hy
  have ha : 0 ≤ a := by grind
  have bounds (u v : R) (hu : 0 ≤ u) (hua : u ≤ a)
      (hvl : -b ≤ v) (hvu : v ≤ b) : Within (u * v) (a * b) := by
    have hb : 0 ≤ b := by grind
    have h1 := OrderedRing.mul_le_mul_of_nonneg_left hvl hu
    have h2 := OrderedRing.mul_le_mul_of_nonneg_left hvu hu
    have h3 := OrderedRing.mul_le_mul_of_nonneg_right hua hb
    unfold Within
    constructor <;> grind
  by_cases h : 0 ≤ x
  · exact bounds x y h hxu hyl hyu
  · have hneg : Within ((-x) * y) (a * b) :=
      bounds (-x) y (by grind) (by grind) hyl hyu
    obtain ⟨hl, hu⟩ := hneg
    unfold Within
    constructor <;> grind

private theorem within_nonneg {x : R} (hx : 0 ≤ x) : Within x x := by
  unfold Within
  constructor <;> grind

/-- A local expansion along a specified direction; the variable is the nonnegative
step length. Use the reflected trajectory to cover the opposite direction. -/
def QuadraticExpansion (f : R → R) (slope constant radius : R) : Prop :=
  ∀ t, 0 ≤ t → t ≤ radius → Within (f t - f 0 - slope * t) (constant * t ^ 2)

/-- An O(t²) remainder implies convergence of the one-sided difference
quotient, expressed directly in epsilon-delta form. -/
theorem directional_derivative_of_expansion {f : R → R} {slope C radius : R}
    (h : QuadraticExpansion f slope C radius) (hC : 0 ≤ C) (hRadius : 0 < radius) :
    ∀ eps : R, 0 < eps → ∃ step : R, 0 < step ∧
      ∀ t, 0 < t → t ≤ step →
        Within ((f t - f 0) * t⁻¹ - slope) eps := by
  classical
  intro eps heps
  have hc : 0 < C + 1 := by
    have := OrderedRing.zero_lt_one (R := R)
    grind
  let step := eps * (C + 1)⁻¹
  have hstep : 0 < step := OrderedRing.mul_pos heps (Field.IsOrdered.inv_pos_iff.mpr hc)
  let cutoff := if step ≤ radius then step else radius
  have hCut : 0 < cutoff ∧ cutoff ≤ step ∧ cutoff ≤ radius := by
    dsimp [cutoff]
    split <;> grind
  refine ⟨cutoff, hCut.1, ?_⟩
  intro t ht htCut
  have hts := Std.le_trans htCut hCut.2.1
  have htr := Std.le_trans htCut hCut.2.2
  have hT := Std.le_of_lt ht
  have hScale := OrderedRing.mul_le_mul_of_nonneg_right hts (Std.le_of_lt hc)
  have heq : step * (C + 1) = eps := by
    dsimp [step]
    rw [Semiring.mul_assoc, Field.inv_mul_cancel (Preorder.ne_of_gt hc), Semiring.mul_one]
  rw [heq] at hScale
  have hCt : C * t ≤ eps := by grind
  have hm := OrderedRing.mul_le_mul_of_nonneg_right hCt hT
  have hRem : Within (f t - f 0 - slope * t) (eps * t) :=
    within_mono (h t hT htr) (by simpa [Semiring.pow_two, Semiring.mul_assoc] using hm)
  have hInv := Field.IsOrdered.inv_pos_iff.mpr ht
  have hScaled := within_mul hRem (within_nonneg (Std.le_of_lt hInv))
  have hUnit := Field.mul_inv_cancel (Preorder.ne_of_gt ht)
  have hError : (f t - f 0 - slope * t) * t⁻¹ = (f t - f 0) * t⁻¹ - slope := by grind
  rwa [hError, Semiring.mul_assoc, hUnit, Semiring.mul_one] at hScaled

/-- Analytic counterpart of the path-throughput product rule. The bounds are
on values and slopes at the reference, not on moving visibility decisions. -/
theorem path_product_expansion {f g : R → R} {df dg Cf Cg radius F G D E : R}
    (hf : QuadraticExpansion f df Cf radius) (hg : QuadraticExpansion g dg Cg radius)
    (hF : Within (f 0) F) (hG : Within (g 0) G)
    (hD : Within df D) (hE : Within dg E) (hCf : 0 ≤ Cf) (hCg : 0 ≤ Cg)
    (hRadius : radius ≤ 1) :
    QuadraticExpansion (fun t => f t * g t) (g 0 * df + f 0 * dg)
      (G * Cf + F * Cg + (D + Cf) * (E + Cg)) radius := by
  intro t ht htr
  let rf := f t - f 0 - df * t
  let rg := g t - g 0 - dg * t
  have hfR : Within rf (Cf * t ^ 2) := hf t ht htr
  have hgR : Within rg (Cg * t ^ 2) := hg t ht htr
  have hSmall : t ^ 2 ≤ t := by
    have h := OrderedRing.mul_le_mul_of_nonneg_left (show t ≤ 1 by grind) ht
    simpa [Semiring.pow_two, Semiring.mul_one] using h
  have hRf := OrderedRing.mul_le_mul_of_nonneg_left hSmall hCf
  have hRg := OrderedRing.mul_le_mul_of_nonneg_left hSmall hCg
  have hDf := within_add (within_mul hD (within_nonneg ht)) (within_mono hfR hRf)
  have hDg := within_add (within_mul hE (within_nonneg ht)) (within_mono hgR hRg)
  have hSum := within_add (within_add (within_mul hG hfR) (within_mul hF hgR))
    (within_mul hDf hDg)
  have hError : g 0 * rf + f 0 * rg + (df * t + rf) * (dg * t + rg) =
      f t * g t - f 0 * g 0 - (g 0 * df + f 0 * dg) * t := by
    dsimp [rf, rg]
    grind
  have hBound : G * (Cf * t ^ 2) + F * (Cg * t ^ 2) +
      (D * t + Cf * t) * (E * t + Cg * t) =
      (G * Cf + F * Cg + (D + Cf) * (E + Cg)) * t ^ 2 := by grind
  rwa [hError, hBound] at hSum

open Classical in
/-- With a frozen positive cosine branch, a scalar radiance response has
the same expansion up to the nonnegative lighting/material gain. -/
theorem frozen_lit_expansion {cosine : R → R} {slope C radius gain : R}
    (h : QuadraticExpansion cosine slope C radius) (hg : 0 ≤ gain)
    (lit : ∀ t, 0 ≤ t → t ≤ radius → 0 < cosine t) (radiusNonneg : 0 ≤ radius) :
    QuadraticExpansion (fun t => gain * (if 0 < cosine t then cosine t else 0))
      (gain * slope) (gain * C) radius := by
  intro t ht htr
  simp only [ite_eq_left (lit t ht htr), ite_eq_left (lit 0 (Std.le_refl _) radiusNonneg)]
  have hb := within_mul (within_nonneg hg) (h t ht htr)
  have hError : gain * (cosine t - cosine 0 - slope * t) =
      gain * cosine t - gain * cosine 0 - gain * slope * t := by grind
  rwa [hError, ← Semiring.mul_assoc] at hb

open Classical in
/-- The frozen back-facing branch is zero, even when the underlying normal moves. -/
theorem frozen_dark_expansion {cosine : R → R} {radius gain : R}
    (dark : ∀ t, 0 ≤ t → t ≤ radius → ¬ 0 < cosine t) (radiusNonneg : 0 ≤ radius) :
    QuadraticExpansion (fun t => gain * (if 0 < cosine t then cosine t else 0)) 0 0 radius := by
  intro t ht htr
  simp only [ite_eq_right (dark t ht htr), ite_eq_right (dark 0 (Std.le_refl _) radiusNonneg), Within]
  constructor <;> grind

/-- The scalar Gauss--Newton remainder is genuinely cubic, with explicit
constant. A finite weighted sum can aggregate these per-response bounds. -/
theorem squared_discrepancy_cubic {f : R → R} {slope C radius D t : R}
    (h : QuadraticExpansion f slope C radius) (hs : Within slope D)
    (ht : 0 ≤ t) (htr : t ≤ radius) (htOne : t ≤ 1) :
    Within ((f t - f 0) ^ 2 - (slope * t) ^ 2) ((2 * D * C + C ^ 2) * t ^ 3) := by
  let r := f t - f 0 - slope * t
  have hr : Within r (C * t ^ 2) := h t ht htr
  have hSlope := within_mul hs (within_nonneg ht)
  have hTwo : (0 : R) ≤ 2 := by grind
  have hMixed := within_mul (within_nonneg hTwo) (within_mul hSlope hr)
  have ht2 : 0 ≤ t ^ 2 := OrderedRing.sq_nonneg
  have ht3 : 0 ≤ t ^ 3 := by
    have hp := OrderedRing.mul_nonneg ht2 ht
    have heq : t ^ 2 * t = t ^ 3 := by grind
    rwa [heq] at hp
  have hPow : t ^ 4 ≤ t ^ 3 := by
    have hb := OrderedRing.mul_le_mul_of_nonneg_left htOne ht3
    have heq : t ^ 3 * t = t ^ 4 := by grind
    rwa [heq, Semiring.mul_one] at hb
  have hSquareBound := OrderedRing.mul_le_mul_of_nonneg_left hPow
    (show 0 ≤ C ^ 2 from OrderedRing.sq_nonneg)
  have hSquare : Within (r * r) (C ^ 2 * t ^ 3) := by
    apply within_mono (within_mul hr hr)
    have heq : (C * t ^ 2) * (C * t ^ 2) = C ^ 2 * t ^ 4 := by grind
    rwa [heq]
  have hSum := within_add hMixed hSquare
  have hError : 2 * ((slope * t) * r) + r * r = (f t - f 0)^2 - (slope * t)^2 := by
    dsimp [r]
    grind
  have hBound : 2 * ((D * t) * (C * t ^ 2)) + C ^ 2 * t ^ 3 =
      (2 * D * C + C ^ 2) * t ^ 3 := by grind
  rwa [hError, hBound] at hSum

/-- Nonnegative weights preserve the analytic bound when stacking pixels,
channels or finitely many camera/light measurements. -/
theorem finite_weighted_bound {Index : Type} (rows : List Index) (weight error bound : Index → R)
    (hw : ∀ i ∈ rows, 0 ≤ weight i) (he : ∀ i ∈ rows, Within (error i) (bound i)) :
    Within ((rows.map fun i => weight i * error i).foldr (· + ·) 0)
      ((rows.map fun i => weight i * bound i).foldr (· + ·) 0) := by
  induction rows with
  | nil =>
    simp only [List.map_nil, List.foldr_nil, Within]
    constructor <;> grind
  | cons i rows ih =>
    simp only [List.map_cons, List.foldr_cons]
    exact within_add (within_mul (within_nonneg (hw i (List.mem_cons_self ..)))
      (he i (List.mem_cons_self ..)))
      (ih (fun j hj => hw j (List.mem_cons_of_mem i hj))
        (fun j hj => he j (List.mem_cons_of_mem i hj)))

/-- Cubic error for a finite weighted transport measurement. The left side is
written as a sum of differences, so the nonlinear and linearized scores use the
same pixels, channel weights and fixed visibility support. -/
theorem finite_transport_cubic {Index : Type} (rows : List Index)
    (f : Index → R → R) (weight slope C D : Index → R) (radius t : R)
    (hw : ∀ i ∈ rows, 0 ≤ weight i)
    (hf : ∀ i ∈ rows, QuadraticExpansion (f i) (slope i) (C i) radius)
    (hd : ∀ i ∈ rows, Within (slope i) (D i))
    (ht : 0 ≤ t) (htr : t ≤ radius) (htOne : t ≤ 1) :
    Within ((rows.map fun i =>
        weight i * ((f i t - f i 0) ^ 2 - (slope i * t) ^ 2)).foldr (· + ·) 0)
      ((rows.map fun i => weight i * ((2 * D i * C i + C i ^ 2) * t ^ 3)).foldr (· + ·) 0) :=
  finite_weighted_bound rows weight _ _ hw
    (fun i hi => squared_discrepancy_cubic (hf i hi) (hd i hi) ht htr htOne)

/-- Exact reciprocal expansion. Here `x` is the perturbed positive depth or
scale and `m` is its positive reference value. Keeping both bounded away from
zero bounds the quadratic remainder; the linear coefficient is `-1 / m²`. -/
theorem reciprocal_remainder (x m : R) (hx : x ≠ 0) (hm : m ≠ 0) :
    x⁻¹ - m⁻¹ + (x - m) * m⁻¹ ^ 2 =
      (x - m) ^ 2 * x⁻¹ * m⁻¹ ^ 2 := by
  have hx' := Field.mul_inv_cancel hx
  have hm' := Field.mul_inv_cancel hm
  grind

/-- Exact tangent gap for the inverse square, used for the matched-sensitivity
expected error comparison. No differentiability or Jensen axiom is needed for
this pointwise identity; the population comparison still needs integration. -/
theorem inverse_square_tangent (x m : R) (hx : x ≠ 0) (hm : m ≠ 0) :
    x⁻¹ ^ 2 - m⁻¹ ^ 2 + 2 * (x - m) * m⁻¹ ^ 3 =
      (x - m) ^ 2 * (2 * x + m) * x⁻¹ ^ 2 * m⁻¹ ^ 3 := by
  have hx' := Field.mul_inv_cancel hx
  have hm' := Field.mul_inv_cancel hm
  grind

/-- The tangent is a lower bound, strict away from the reference when both
denominators are positive. Substitute `x = b + w*A` and `m = b + w*meanA`. -/
theorem inverse_square_strict_tangent (x m : R) (hx : 0 < x) (hm : 0 < m) (hne : x ≠ m) :
    m⁻¹ ^ 2 - 2 * (x - m) * m⁻¹ ^ 3 < x⁻¹ ^ 2 := by
  have heq := inverse_square_tangent x m (Preorder.ne_of_gt hx) (Preorder.ne_of_gt hm)
  have hd : 0 < (x - m) ^ 2 := by
    rw [Semiring.pow_two]
    rcases LinearOrder.trichotomy 0 (x - m) with hp | hz | hn
    · exact OrderedRing.mul_pos hp hp
    · exact False.elim (hne (by grind))
    · exact OrderedRing.mul_pos_of_neg_of_neg hn hn
  have hxi := Field.IsOrdered.inv_pos_iff.mpr hx
  have hmi := Field.IsOrdered.inv_pos_iff.mpr hm
  have hX2 : 0 < x⁻¹ ^ 2 := by
    rw [Semiring.pow_two]
    exact OrderedRing.mul_pos hxi hxi
  have hM3 : 0 < m⁻¹ ^ 3 := by
    have hprod := OrderedRing.mul_pos (OrderedRing.mul_pos hmi hmi) hmi
    have hp : (m⁻¹ * m⁻¹) * m⁻¹ = m⁻¹ ^ 3 := by grind
    rwa [hp] at hprod
  have hterm : 0 < 2 * x + m := by grind
  have hpos := OrderedRing.mul_pos
    (OrderedRing.mul_pos (OrderedRing.mul_pos hd hterm) hX2) hM3
  grind

/-- Weighted sum over a finite list of measurements or light outcomes. -/
def weightedSum {Index : Type} (rows : List Index) (weight f : Index → R) : R :=
  (rows.map fun i => weight i * f i).foldr (· + ·) 0

private theorem weighted_linear {Index : Type} (rows : List Index) (weight f g : Index → R)
    (a b : R) :
    weightedSum rows weight (fun i => a * f i + b * g i) =
      a * weightedSum rows weight f + b * weightedSum rows weight g := by
  induction rows with
  | nil => simp [weightedSum, Semiring.mul_zero, Semiring.add_zero]
  | cons i rows ih =>
    simp only [weightedSum, List.map_cons, List.foldr_cons] at ih ⊢
    grind

private theorem weighted_positive {Index : Type} (rows : List Index) (weight gap : Index → R)
    (nonnegative : ∀ i ∈ rows, 0 ≤ weight i * gap i)
    (strict : ∃ i ∈ rows, 0 < weight i * gap i) :
    0 < weightedSum rows weight gap := by
  have nonneg (xs : List Index) (h : ∀ i ∈ xs, 0 ≤ weight i * gap i) :
      0 ≤ weightedSum xs weight gap := by
    induction xs with
    | nil => exact Std.le_refl _
    | cons i xs ih =>
      have hTail := ih (fun j hj => h j (List.mem_cons_of_mem i hj))
      have hHead := h i (List.mem_cons_self ..)
      simp only [weightedSum, List.map_cons, List.foldr_cons] at hTail ⊢
      grind
  induction rows with
  | nil => simp at strict
  | cons i rows ih =>
    have hTail := nonneg rows (fun j hj => nonnegative j (List.mem_cons_of_mem i hj))
    have hHead := nonnegative i (List.mem_cons_self ..)
    obtain ⟨j, hj, hpos⟩ := strict
    rcases List.mem_cons.mp hj with hij | hjTail
    · subst j
      simp only [weightedSum, List.map_cons, List.foldr_cons] at hTail ⊢
      grind
    · have hStrictTail := ih (fun k hk => nonnegative k (List.mem_cons_of_mem i hk))
        ⟨j, hjTail, hpos⟩
      simp only [weightedSum, List.map_cons, List.foldr_cons] at hStrictTail ⊢
      grind

/-- Exact finite-law comparison: a deterministic sensitivity equal to the
mean has strictly lower leakage-free expected error than a nonconstant
sensitivity. Here `x i = b + w*A_i`, `m = b + w*meanA`, and the omitted
prefactor in the reconstruction error is common and positive. -/
theorem finite_inverse_square_gain {Index : Type} (rows : List Index) (weight x : Index → R)
    (m : R) (hm : 0 < m)
    (hw : ∀ i ∈ rows, 0 ≤ weight i) (hx : ∀ i ∈ rows, 0 < x i)
    (normalized : weightedSum rows weight (fun _ => 1) = 1)
    (centered : weightedSum rows weight (fun i => x i - m) = 0)
    (varies : ∃ i ∈ rows, 0 < weight i ∧ x i ≠ m) :
    m⁻¹ ^ 2 < weightedSum rows weight (fun i => (x i)⁻¹ ^ 2) := by
  let gap i := (x i)⁻¹ ^ 2 - m⁻¹ ^ 2 + 2 * (x i - m) * m⁻¹ ^ 3
  have nonneg (i : Index) (hi : i ∈ rows) : 0 ≤ weight i * gap i := by
    by_cases h : x i = m
    · dsimp [gap]
      rw [h]
      grind
    · have hg := inverse_square_strict_tangent (x i) m (hx i hi) hm h
      exact OrderedRing.mul_nonneg (hw i hi) (show 0 ≤ gap i by dsimp [gap]; grind)
  obtain ⟨i, hi, hwi, hxi⟩ := varies
  have hg := inverse_square_strict_tangent (x i) m (hx i hi) hm hxi
  have hpos : 0 < weight i * gap i :=
    OrderedRing.mul_pos hwi (show 0 < gap i by dsimp [gap]; grind)
  have hSum := weighted_positive rows weight gap nonneg ⟨i, hi, hpos⟩
  have hForm : gap = fun j =>
      1 * (x j)⁻¹ ^ 2 + 1 * ((-m⁻¹ ^ 2) * 1 + (2 * m⁻¹ ^ 3) * (x j - m)) := by
    funext j
    dsimp [gap]
    grind
  rw [hForm, weighted_linear, weighted_linear, normalized, centered] at hSum
  grind

end Analytic

section LightingStatistics

variable {R : Type} [Field R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

/-- Mean of the squared fitted displacement, before multiplying by the
positive reconstruction weight. The law is a finite conditional law at
fixed sensitivity A; the inverse factor is therefore fixed across outcomes. -/
theorem conditional_reconstruction_error {Index : Type} (rows : List Index)
    (weight G : Index → R) (b A w d m variance : R)
    (normalized : weightedSum rows weight (fun _ => 1) = 1)
    (centered : weightedSum rows weight (fun i => G i - m) = 0)
    (second : weightedSum rows weight (fun i => (G i - m) ^ 2) = variance)
    (curvature : 0 < b + w * A) :
    weightedSum rows weight (fun i => (localFit b A w d (G i) - d) ^ 2) =
      ((b * d + w * m) ^ 2 + w ^ 2 * variance) * (b + w * A)⁻¹ ^ 2 := by
  let q := (b + w * A)⁻¹
  have hForm : (fun i => (localFit b A w d (G i) - d) ^ 2) = fun i =>
      ((b * d + w * m) ^ 2 * q ^ 2) * 1 +
        1 * ((2 * (b * d + w * m) * w * q ^ 2) * (G i - m) +
          (w ^ 2 * q ^ 2) * (G i - m) ^ 2) := by
    funext i
    rw [local_fit_error b A w d (G i) curvature]
    dsimp [q]
    grind
  rw [hForm, weighted_linear, weighted_linear, normalized, centered, second]
  dsimp [q]
  grind

/-- The affine fit commutes with the conditional mean at fixed sensitivity. -/
theorem conditional_fit_mean {Index : Type} (rows : List Index)
    (weight G : Index → R) (b A w d m : R)
    (normalized : weightedSum rows weight (fun _ => 1) = 1)
    (centered : weightedSum rows weight (fun i => G i - m) = 0) :
    weightedSum rows weight (fun i => localFit b A w d (G i)) = localFit b A w d m := by
  have hForm : (fun i => localFit b A w d (G i)) = fun i =>
      localFit b A w d m * 1 + (-(w * (b + w * A)⁻¹)) * (G i - m) := by
    funext i
    unfold localFit
    grind
  rw [hForm, weighted_linear, normalized, centered]
  grind

/-- Variance of the fitted coordinate, about its conditional mean. -/
theorem conditional_fit_variance {Index : Type} (rows : List Index)
    (weight G : Index → R) (b A w d m variance : R)
    (second : weightedSum rows weight (fun i => (G i - m) ^ 2) = variance) :
    weightedSum rows weight (fun i => (localFit b A w d (G i) - localFit b A w d m) ^ 2) =
      w ^ 2 * (b + w * A)⁻¹ ^ 2 * variance := by
  have hForm : (fun i => (localFit b A w d (G i) - localFit b A w d m) ^ 2) = fun i =>
      (w ^ 2 * (b + w * A)⁻¹ ^ 2) * (G i - m) ^ 2 + 0 * (G i - m) ^ 2 := by
    funext i
    unfold localFit
    grind
  rw [hForm, weighted_linear, second]
  grind

open Classical in
/-- Finite-law Chebyshev bound in denominator-cleared form. The indicator is
the indicator of a deviation of at least radius from the supplied mean. -/
theorem finite_chebyshev {Index : Type} (rows : List Index)
    (weight x : Index → R) (mean radius variance : R)
    (hw : ∀ i ∈ rows, 0 ≤ weight i) (hr : 0 ≤ radius)
    (second : weightedSum rows weight (fun i => (x i - mean) ^ 2) = variance) :
    radius ^ 2 * weightedSum rows weight
      (fun i => if radius ≤ x i - mean ∨ x i - mean ≤ -radius then 1 else 0) ≤ variance := by
  let indicator : Index → R := fun i =>
    if radius ≤ x i - mean ∨ x i - mean ≤ -radius then 1 else 0
  have hPoint (i : Index) : radius ^ 2 * indicator i ≤ (x i - mean) ^ 2 := by
    dsimp [indicator]
    split
    next h =>
      rcases h with hp | hn
      · have hnon : 0 ≤ x i - mean := by grind
        have h1 := OrderedRing.mul_le_mul_of_nonneg_left hp hr
        have h2 := OrderedRing.mul_le_mul_of_nonneg_right hp hnon
        grind
      · have hp : radius ≤ -(x i - mean) := by grind
        have hnon : 0 ≤ -(x i - mean) := by grind
        have h1 := OrderedRing.mul_le_mul_of_nonneg_left hp hr
        have h2 := OrderedRing.mul_le_mul_of_nonneg_right hp hnon
        grind
    next =>
      have : 0 ≤ (x i - mean) ^ 2 := OrderedRing.sq_nonneg
      grind
  let gap : Index → R := fun i => (x i - mean) ^ 2 - radius ^ 2 * indicator i
  have hGap : 0 ≤ weightedSum rows weight gap := by
    clear second
    induction rows with
    | nil => exact Std.le_refl _
    | cons i rows ih =>
      have hTail := ih (fun j hj => hw j (List.mem_cons_of_mem i hj))
      have hi := OrderedRing.mul_nonneg (hw i (List.mem_cons_self ..))
        (show 0 ≤ gap i by dsimp [gap]; have := hPoint i; grind)
      simp only [weightedSum, List.map_cons, List.foldr_cons] at hTail ⊢
      grind
  have hForm : gap = fun i => 1 * (x i - mean) ^ 2 + (-radius ^ 2) * indicator i := by
    funext i
    dsimp [gap]
    grind
  rw [hForm, weighted_linear, second] at hGap
  change radius ^ 2 * weightedSum rows weight indicator ≤ variance
  grind

attribute [local instance] Semiring.natCast

/-- Zero sensitivity of an average of nonnegative responses requires every
response to vanish; there is no cancellation in this event. -/
theorem nonnegative_sum_zero (xs : List R) (hn : ∀ x ∈ xs, 0 ≤ x) :
    xs.foldr (· + ·) 0 = 0 ↔ ∀ x ∈ xs, x = 0 := by
  have sum_nonneg (ys : List R) (h : ∀ y ∈ ys, 0 ≤ y) : 0 ≤ ys.foldr (· + ·) 0 := by
    induction ys with
    | nil => exact Std.le_refl _
    | cons y ys ih =>
      have hHead := h y (List.mem_cons_self ..)
      have hTail := ih (fun j hj => h j (List.mem_cons_of_mem y hj))
      simp only [List.foldr_cons]
      grind
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have hHead := hn x (List.mem_cons_self ..)
    have hTail : ∀ j ∈ xs, 0 ≤ j := fun j hj => hn j (List.mem_cons_of_mem x hj)
    have hs := sum_nonneg xs hTail
    simp only [List.foldr_cons, List.mem_cons, forall_eq_or_imp, ← ih hTail]
    constructor
    · intro h
      exact ⟨by grind, by grind⟩
    · rintro ⟨rfl, h⟩
      grind

/-- The strict improvement event, in the leakage-free setting with positive
weight and a nonzero baseline error, is exactly positive sensitivity. -/
theorem directional_gain_event (b A w d : R) (hb : 0 < b)
    (ha : 0 ≤ A) (hw : 0 < w) (hd : d ≠ 0) :
    (b * d) ^ 2 < d ^ 2 * (b + w * A) ^ 2 ↔ 0 < A := by
  constructor
  · intro h
    apply Classical.byContradiction
    intro hn
    have hz : A = 0 := by grind
    rw [hz] at h
    grind
  · exact fun hp => observable_mode_improves b A w d hb hp hw hd

/-- The two uniform component moments enter from the spherical calculation:
E[U²] = 1/3 and E[U⁴] = 1/5. Antipodal symmetry halves both masked
moments. This checks the constants without claiming a sphere measure in Lean. -/
theorem directional_row_moments
    (half second fourth maskedSecond maskedFourth : R)
    (hHalf : 2 * half = 1) (hSecond : 3 * second = 1) (hFourth : 5 * fourth = 1)
    (hMask2 : maskedSecond = half * second) (hMask4 : maskedFourth = half * fourth) :
    6 * maskedSecond = 1 ∧ 10 * maskedFourth = 1 ∧
      180 * (maskedFourth - maskedSecond ^ 2) = 13 := by
  constructor
  · grind
  constructor <;> grind

/-- The moments of the unnormalized sum of K IID nonnegative rows. The
recurrences are respectively linearity, factorization of the mixed moment
with the new independent row, and independence of zero events. The latter
uses that a sum of nonnegative rows vanishes iff all its terms vanish. -/
theorem iid_directional_sum (mean second zeroMass : Nat → R)
    (rowMean rowSecond half : R)
    (hMean : 6 * rowMean = 1) (hSecond : 10 * rowSecond = 1)
    (m0 : mean 0 = 0) (s0 : second 0 = 0) (p0 : zeroMass 0 = 1)
    (ms : ∀ k, mean (k + 1) = mean k + rowMean)
    (ss : ∀ k, second (k + 1) = second k + 2 * mean k * rowMean + rowSecond)
    (ps : ∀ k, zeroMass (k + 1) = half * zeroMass k) (k : Nat) :
    mean k = (k : R) * rowMean ∧
      180 * (second k - mean k ^ 2) = 13 * (k : R) ∧ zeroMass k = half ^ k := by
  have hVar : 180 * (rowSecond - rowMean ^ 2) = 13 := by grind
  induction k with
  | zero => simp [m0, s0, p0]; grind
  | succ k ih =>
    obtain ⟨hm, hv, hp⟩ := ih
    rw [ms k, ss k, ps k, hp, Semiring.natCast_succ]
    constructor
    · grind
    constructor
    · grind
    · grind

/-- Rescaling the sum by C/K gives the exact mean and variance constants,
written with positive denominators cleared. -/
theorem directional_average_constants (K : Nat) (C mean second : R) (hk : 0 < K)
    (hMean : 6 * mean = (K : R))
    (hVariance : 180 * (second - mean ^ 2) = 13 * (K : R)) :
    6 * (C * (K : R)⁻¹ * mean) = C ∧
      180 * (K : R) * ((C * (K : R)⁻¹) ^ 2 * (second - mean ^ 2)) = 13 * C ^ 2 := by
  have hCount : (0 : R) < (K : R) := OrderedRing.pos_natCast_of_pos K hk
  have hUnit := Field.mul_inv_cancel (Preorder.ne_of_gt hCount)
  constructor <;> grind

/-- The positive-sensitivity event has the complement of the all-zero mass.
This is the gain probability once the leakage-free observability theorem
identifies that event with strict improvement. -/
theorem directional_gain_probability (zeroMass : Nat → R) (half : R)
    (hHalf : 2 * half = 1) (h0 : zeroMass 0 = 1)
    (hStep : ∀ k, zeroMass (k + 1) = half * zeroMass k) (k : Nat) :
    1 - zeroMass k = 1 - ((2 : R)⁻¹) ^ k := by
  have hTwo : (0 : R) < 2 := by grind
  have hUnit := Field.mul_inv_cancel (Preorder.ne_of_gt hTwo)
  have hh : half = (2 : R)⁻¹ := by grind
  have hz : zeroMass k = half ^ k := by
    induction k with
    | zero => rw [h0]; grind
    | succ k ih => rw [hStep k, ih]; grind
  rw [hz, hh]

end LightingStatistics

section ExpectedErrorBounds

variable {R : Type} [Field R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

private theorem unit_inv {x : R} (hx : 1 ≤ x) : 0 ≤ x⁻¹ ∧ x⁻¹ ≤ 1 := by
  have hxPos : 0 < x := Std.lt_of_lt_of_le OrderedRing.zero_lt_one hx
  have hInv := Std.le_of_lt (Field.IsOrdered.inv_pos_iff.mpr hxPos)
  have hm := OrderedRing.mul_le_mul_of_nonneg_left hx hInv
  rw [Semiring.mul_one, Field.inv_mul_cancel (Preorder.ne_of_gt hxPos)] at hm
  exact ⟨hInv, hm⟩

private theorem unit_mul {a b : R} (ha : 0 ≤ a ∧ a ≤ 1) (hb : 0 ≤ b ∧ b ≤ 1) :
    0 ≤ a * b ∧ a * b ≤ 1 := by
  have h := OrderedRing.mul_le_mul_of_nonneg_left hb.2 ha.1
  rw [Semiring.mul_one] at h
  exact ⟨OrderedRing.mul_nonneg ha.1 hb.1, Std.le_trans h ha.2⟩

/-- Exact algebraic substitute for the second-derivative estimate in
Theorem 6. Use x=1+(w/b)A and m=1+(w/b)E[A]. -/
theorem inverse_square_error_bounds (x m : R) (hx : 1 ≤ x) (hm : 1 ≤ m) :
    let remainder := x⁻¹ ^ 2 - m⁻¹ ^ 2 + 2 * (x - m) * m⁻¹ ^ 3
    0 ≤ remainder ∧ remainder ≤ 3 * (x - m) ^ 2 := by
  have hxPos : 0 < x := Std.lt_of_lt_of_le OrderedRing.zero_lt_one hx
  have hmPos : 0 < m := Std.lt_of_lt_of_le OrderedRing.zero_lt_one hm
  have hxn := Preorder.ne_of_gt hxPos
  have hmn := Preorder.ne_of_gt hmPos
  have hxInv := unit_inv hx
  have hmInv := unit_inv hm
  have hx2 := unit_mul hxInv hxInv
  have hm2 := unit_mul hmInv hmInv
  have hm3 := unit_mul hm2 hmInv
  have h1 := unit_mul hxInv hm3
  have h2 := unit_mul hx2 hm2
  have hCoeff : 0 ≤ 2 * (x⁻¹ * ((m⁻¹ * m⁻¹) * m⁻¹)) +
      (x⁻¹ * x⁻¹) * (m⁻¹ * m⁻¹) ∧
      2 * (x⁻¹ * ((m⁻¹ * m⁻¹) * m⁻¹)) + (x⁻¹ * x⁻¹) * (m⁻¹ * m⁻¹) ≤ 3 := by
    obtain ⟨h1l, h1u⟩ := h1
    obtain ⟨h2l, h2u⟩ := h2
    constructor <;> grind
  have hFormula := inverse_square_tangent x m hxn hmn
  have hxUnit := Field.mul_inv_cancel hxn
  have hmUnit := Field.mul_inv_cancel hmn
  have hRewrite : x⁻¹ ^ 2 - m⁻¹ ^ 2 + 2 * (x - m) * m⁻¹ ^ 3 =
      (x - m) ^ 2 *
        (2 * (x⁻¹ * ((m⁻¹ * m⁻¹) * m⁻¹)) + (x⁻¹ * x⁻¹) * (m⁻¹ * m⁻¹)) := by grind
  have hSq : 0 ≤ (x - m) ^ 2 := OrderedRing.sq_nonneg
  rw [hRewrite]
  refine ⟨OrderedRing.mul_nonneg hSq hCoeff.1, ?_⟩
  have h := OrderedRing.mul_le_mul_of_nonneg_left hCoeff.2 hSq
  grind

/-- Pointwise Lipschitz constant 2 for t ↦ 1/t² on t ≥ 1. Combining this
with finite_chebyshev transports an input deviation bound to the error. -/
theorem inverse_square_deviation (x m radius : R) (hx : 1 ≤ x) (hm : 1 ≤ m)
    (hRadius : Within (x - m) radius) : Within (x⁻¹ ^ 2 - m⁻¹ ^ 2) (2 * radius) := by
  have hxPos : 0 < x := Std.lt_of_lt_of_le OrderedRing.zero_lt_one hx
  have hmPos : 0 < m := Std.lt_of_lt_of_le OrderedRing.zero_lt_one hm
  have hxUnit := Field.mul_inv_cancel (Preorder.ne_of_gt hxPos)
  have hmUnit := Field.mul_inv_cancel (Preorder.ne_of_gt hmPos)
  have hxInv := unit_inv hx
  have hmInv := unit_inv hm
  have h1 := unit_mul hxInv (unit_mul hmInv hmInv)
  have h2 := unit_mul (unit_mul hxInv hxInv) hmInv
  obtain ⟨h1l, h1u⟩ := h1
  obtain ⟨h2l, h2u⟩ := h2
  have hCoeff : Within (x⁻¹ * (m⁻¹ * m⁻¹) + (x⁻¹ * x⁻¹) * m⁻¹) (2 : R) := by
    unfold Within
    constructor <;> grind
  have hNeg : Within (m - x) radius := by
    obtain ⟨hl, hu⟩ := hRadius
    unfold Within
    constructor <;> grind
  have h := within_mul hCoeff hNeg
  have hFormula : (x⁻¹ * (m⁻¹ * m⁻¹) + (x⁻¹ * x⁻¹) * m⁻¹) * (m - x) =
      x⁻¹ ^ 2 - m⁻¹ ^ 2 := by grind
  rwa [hFormula] at h

private theorem weighted_le {Index : Type} (rows : List Index) (weight f g : Index → R)
    (hw : ∀ i ∈ rows, 0 ≤ weight i) (hfg : ∀ i ∈ rows, f i ≤ g i) :
    weightedSum rows weight f ≤ weightedSum rows weight g := by
  induction rows with
  | nil => exact Std.le_refl _
  | cons i rows ih =>
    have hi := OrderedRing.mul_le_mul_of_nonneg_left (hfg i (List.mem_cons_self ..))
      (hw i (List.mem_cons_self ..))
    have hTail := ih (fun j hj => hw j (List.mem_cons_of_mem i hj))
      (fun j hj => hfg j (List.mem_cons_of_mem i hj))
    simp only [weightedSum, List.map_cons, List.foldr_cons] at hTail ⊢
    grind

/-- Expected error is between the matched-mean error and that error plus
three times the variance of the normalized positive denominator. The
separate unit upper bound corresponds to the original (unshrunk) error. -/
theorem finite_expected_error_bounds {Index : Type} (rows : List Index)
    (weight x : Index → R) (m variance : R)
    (hw : ∀ i ∈ rows, 0 ≤ weight i) (hx : ∀ i ∈ rows, 1 ≤ x i) (hm : 1 ≤ m)
    (normalized : weightedSum rows weight (fun _ => 1) = 1)
    (centered : weightedSum rows weight (fun i => x i - m) = 0)
    (second : weightedSum rows weight (fun i => (x i - m) ^ 2) = variance) :
    let err := weightedSum rows weight (fun i => (x i)⁻¹ ^ 2)
    m⁻¹ ^ 2 ≤ err ∧ err ≤ m⁻¹ ^ 2 + 3 * variance ∧ err ≤ 1 := by
  let gap : Index → R := fun i =>
    (x i)⁻¹ ^ 2 - m⁻¹ ^ 2 + 2 * (x i - m) * m⁻¹ ^ 3
  have hPoint (i : Index) (hi : i ∈ rows) :
      0 ≤ gap i ∧ gap i ≤ 3 * (x i - m) ^ 2 := inverse_square_error_bounds (x i) m (hx i hi) hm
  have hl := weighted_le rows weight (fun _ => 0) gap hw (fun i hi => (hPoint i hi).1)
  have hu := weighted_le rows weight gap (fun i => 3 * (x i - m) ^ 2 + 0 * (x i - m)) hw
    (fun i hi => by have := (hPoint i hi).2; grind)
  have hZero : weightedSum rows weight (fun _ => 0) = 0 := by
    rw [show (fun _ : Index => (0 : R)) = (fun _ => 0 * 1 + 0 * 1) by funext i; grind]
    rw [weighted_linear, normalized]
    grind
  have hForm : gap = fun i =>
      1 * (x i)⁻¹ ^ 2 + 1 * ((-m⁻¹ ^ 2) * 1 + (2 * m⁻¹ ^ 3) * (x i - m)) := by
    funext i
    dsimp [gap]
    grind
  rw [hZero, hForm, weighted_linear, weighted_linear, normalized, centered] at hl
  rw [hForm, weighted_linear, weighted_linear, normalized, centered, weighted_linear, second,
    centered] at hu
  have hUnit := weighted_le rows weight (fun i => (x i)⁻¹ ^ 2) (fun _ => 1) hw
    (fun i hi => by rw [Semiring.pow_two]; exact (unit_mul (unit_inv (hx i hi)) (unit_inv (hx i hi))).2)
  rw [normalized] at hUnit
  refine ⟨?_, ?_, hUnit⟩ <;> grind

end ExpectedErrorBounds

section CacheAlgorithm

variable {R Sample Vertex : Type} [Field R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
private theorem weighted_cons {I : Type} (i : I) (xs : List I) (w f : I → R) :
    weightedSum (i :: xs) w f = w i * f i + weightedSum xs w f := rfl

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
private theorem weighted_zero {I : Type} (xs : List I) (w : I → R) :
    weightedSum xs w (fun _ => 0) = 0 := by
  induction xs with
  | nil => rfl
  | cons i xs ih => rw [weighted_cons, ih]; grind

private theorem weighted_swap {I J : Type} (is : List I) (js : List J)
    (w : I → R) (r : J → R) (a : I → J → R) :
    weightedSum is w (fun i => weightedSum js (a i) r) =
      weightedSum js r (fun j => weightedSum is w (fun i => a i j)) := by
  induction js with
  | nil =>
    change weightedSum is w (fun _ => 0) = 0
    exact weighted_zero is w
  | cons j js ih =>
    have h : (fun i => weightedSum (j :: js) (a i) r) =
        fun i => r j * a i j + 1 * weightedSum js (a i) r := by
      funext i
      rw [weighted_cons]
      grind
    rw [h, weighted_linear, ih, weighted_cons]
    grind

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
private theorem weighted_congr_on {I : Type} (xs : List I) (w f g : I → R)
    (h : ∀ i ∈ xs, f i = g i) : weightedSum xs w f = weightedSum xs w g := by
  induction xs with
  | nil => rfl
  | cons i xs ih =>
    rw [weighted_cons, weighted_cons, h i (List.mem_cons_self ..)]
    rw [ih (fun j hj => h j (List.mem_cons_of_mem i hj))]

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
private theorem weighted_comm {I : Type} (xs : List I) (f g : I → R) :
    weightedSum xs f g = weightedSum xs g f := by
  induction xs with
  | nil => rfl
  | cons i xs ih => rw [weighted_cons, weighted_cons, ih]; grind

variable [DecidableEq Vertex]
attribute [local instance] Semiring.natCast

/-- Number of selected observations sent to a vertex. Count slots, not unique
observation values: multiple views can legitimately hit the same vertex. -/
def bucketCount (slots : List Sample) (id : Sample → Vertex) (v : Vertex) : Nat :=
  (slots.filter fun i => decide (id i = v)).length

theorem selected_bucket_nonempty (slots : List Sample) (id : Sample → Vertex) (i : Sample)
    (selected : i ∈ slots) : 0 < bucketCount slots id (id i) := by
  have hi : i ∈ slots.filter (fun j => decide (id j = id i)) :=
    List.mem_filter.mpr ⟨selected, by simp⟩
  exact List.length_pos_of_mem hi

/-- Each selected slot contributes with the inverse count of its bucket.
Unmatched slots contribute zero, including at a vertex with no support. -/
def scatterCoefficient (slots : List Sample) (id : Sample → Vertex) (v : Vertex)
    (i : Sample) : R :=
  if id i = v then ((bucketCount slots id v : Nat) : R)⁻¹ else 0

def scatterAverage (slots : List Sample) (id : Sample → Vertex) (residual : Sample → R)
    (v : Vertex) : R :=
  weightedSum slots (scatterCoefficient slots id v) residual

def gatheredCoefficient (slots : List Sample) (id : Sample → Vertex) (row : Vertex → R)
    (i : Sample) : R :=
  row (id i) * ((bucketCount slots id (id i) : Nat) : R)⁻¹

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
private theorem weighted_one_hot (vertices : List Vertex) (row : Vertex → R)
    (v : Vertex) (c : R) (unique : vertices.Nodup) (present : v ∈ vertices) :
    weightedSum vertices row (fun j => if v = j then c else 0) = row v * c := by
  induction vertices with
  | nil => simp at present
  | cons j js ih =>
    have h := List.nodup_cons.mp unique
    rw [weighted_cons]
    rcases List.mem_cons.mp present with heq | ht
    · subst j
      have hz := weighted_congr_on js row (fun k => if v = k then c else 0) (fun _ => 0)
        (fun k hk => by
          have hne : v ≠ k := fun e => h.1 (e ▸ hk)
          simp [hne])
      rw [hz, weighted_zero]
      simp [Semiring.add_zero]
    · have hne : v ≠ j := fun e => h.1 (e ▸ ht)
      simp only [ite_eq_right hne]
      rw [ih h.2 ht]
      grind

/-- Gathering a row at selected vertex IDs, with the inverse duplicate
counts, is exactly row multiplication after dense scatter-averaging. -/
theorem gather_equals_scatter (slots : List Sample) (id : Sample → Vertex)
    (vertices : List Vertex) (row : Vertex → R) (residual : Sample → R)
    (unique : vertices.Nodup) (support : ∀ i ∈ slots, id i ∈ vertices) :
    weightedSum slots residual (gatheredCoefficient slots id row) =
      weightedSum vertices row (scatterAverage slots id residual) := by
  unfold scatterAverage
  rw [weighted_swap]
  apply weighted_congr_on
  intro i hi
  unfold gatheredCoefficient
  rw [← weighted_one_hot vertices row (id i) _ unique (support i hi)]
  apply weighted_congr_on
  intro v _
  unfold scatterCoefficient
  by_cases h : id i = v
  · subst v; simp
  · simp [h]

/-- The complete row-response lists (and hence their squared energies) are
identical, keeping the same cache order, row count, gate and batch reduction. -/
theorem gathered_rows_equal (slots : List Sample) (id : Sample → Vertex)
    (vertices : List Vertex) (rows : List (Vertex → R)) (residual : Sample → R)
    (unique : vertices.Nodup) (support : ∀ i ∈ slots, id i ∈ vertices) :
    rows.map (fun row => weightedSum slots residual (gatheredCoefficient slots id row)) =
      rows.map (fun row => weightedSum vertices row (scatterAverage slots id residual)) := by
  induction rows with
  | nil => rfl
  | cons row rows ih =>
    simp only [List.map_cons]
    rw [gather_equals_scatter slots id vertices row residual unique support, ih]

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
/-- A vertex receiving no slot stays fixed. The proof does not use division
by zero: every coefficient in that row is zero before summation. -/
theorem unsampled_vertex_zero (slots : List Sample) (id : Sample → Vertex)
    (residual : Sample → R) (v : Vertex) (absent : ∀ i ∈ slots, id i ≠ v) :
    scatterAverage slots id residual v = 0 := by
  unfold scatterAverage
  rw [weighted_comm]
  calc
    _ = weightedSum slots residual (fun _ => 0) :=
      weighted_congr_on slots residual _ _ (fun i hi => by simp [scatterCoefficient, absent i hi])
    _ = 0 := weighted_zero slots residual

/-- The online residual derivative for fixed cache, lift, and gate follows
from the exact square expansion, including the quadratic step remainder. -/
theorem cached_update_expansion (rows : List (Sample → R)) (slots : List Sample)
    (residual step : Sample → R) (gate invCount t : R) :
    let q := fun row => weightedSum slots row residual
    let dq := fun row => weightedSum slots row step
    let loss := fun e => gate * invCount * weightedSum rows (fun _ => 1)
      (fun row => (weightedSum slots row e) ^ 2)
    loss (fun i => residual i + t * step i) - loss residual =
      2 * gate * invCount * t * weightedSum rows (fun _ => 1) (fun row => q row * dq row) +
      gate * invCount * t ^ 2 * weightedSum rows (fun _ => 1) (fun row => (dq row) ^ 2) := by
  dsimp
  have hf : (fun row : Sample → R => (weightedSum slots row (fun i => residual i + t * step i)) ^ 2) =
      fun row => 1 * (weightedSum slots row residual) ^ 2 +
        1 * ((2 * t) * (weightedSum slots row residual * weightedSum slots row step) +
          t ^ 2 * (weightedSum slots row step) ^ 2) := by
    funext row
    have h : (fun i => residual i + t * step i) = (fun i => 1 * residual i + t * step i) := by
      funext i
      grind
    rw [h, weighted_linear]
    grind
  rw [hf, weighted_linear, weighted_linear]
  grind

end CacheAlgorithm

section CacheAdjoints

variable {R Input Output : Type} [Field R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

/-- Right-fold form of the path-throughput recurrence, retaining the primal
value and its directional derivative. The last factor can be the emitter. -/
def pathThroughput : List (R × R) → R × R
  | [] => (1, 0)
  | (value, slope) :: tail =>
    let rest := pathThroughput tail
    (value * rest.1, slope * rest.1 + value * rest.2)

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
/-- For affine perturbations of the local factors, the finite-bounce
recurrence computes the exact constant and linear coefficients, with
all interactions of order two or higher in the remainder. -/
theorem path_throughput_recurrence (factors : List (R × R)) (t : R) :
    ∃ remainder : R,
      (factors.map (fun p => p.1 + t * p.2)).foldr (· * ·) 1 =
        (pathThroughput factors).1 + t * (pathThroughput factors).2 + t ^ 2 * remainder := by
  induction factors with
  | nil =>
    refine ⟨0, ?_⟩
    simp only [List.map_nil, List.foldr_nil, pathThroughput]
    grind
  | cons p factors ih =>
    obtain ⟨remainder, hr⟩ := ih
    refine ⟨p.1 * remainder + p.2 * (pathThroughput factors).2 + t * p.2 * remainder, ?_⟩
    simp only [List.map_cons, List.foldr_cons]
    rw [hr]
    rcases p with ⟨value, slope⟩
    simp only [pathThroughput]
    grind

/-- The offline transpose (VJP) acts on every direction like the forward
Jacobian paired with the image probe. This is a finite-sum identity; the
renderer must supply the actual frozen-visibility Jacobian. -/
theorem offline_vjp_duality (pixels : List Output) (vertices : List Input)
    (jacobian : Output → Input → R) (probe : Output → R) (step : Input → R) :
    weightedSum pixels probe (fun j => weightedSum vertices (jacobian j) step) =
      weightedSum vertices step (fun i => weightedSum pixels probe (fun j => jacobian j i)) :=
  weighted_swap pixels vertices probe step jacobian

/-- Backpropagating through the online cache needs no renderer call: sum
the cached column at a slot against the row responses. All prefactors
(auxiliary weight, fixed gate, and inverse row count) are scalar. -/
theorem online_cache_adjoint (rows : List Output) (slots : List Input)
    (cache : Output → Input → R) (q : Output → R) (step : Input → R) :
    weightedSum rows (fun _ => 1) (fun k => q k * weightedSum slots (cache k) step) =
      weightedSum slots step (fun i => weightedSum rows q (fun k => cache k i)) := by
  have h : weightedSum rows (fun _ => 1) (fun k => q k * weightedSum slots (cache k) step) =
      weightedSum rows q (fun k => weightedSum slots (cache k) step) := by
    induction rows with
    | nil => rfl
    | cons k rows ih => rw [weighted_cons, weighted_cons, ih]; grind
  rw [h, offline_vjp_duality]

omit [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R] in
private theorem weighted_scale {I : Type} (xs : List I) (weight f : I → R) (c : R) :
    weightedSum xs weight (fun i => c * f i) = c * weightedSum xs weight f := by
  induction xs with
  | nil => change 0 = c * 0; grind
  | cons i xs ih => rw [weighted_cons, weighted_cons, ih]; grind

/-- The offline estimator preserves the squared pixel norm in expectation
for a fixed response under the conditional identity second moment. This
proves the finite probe calculation; it does not assume independence
between cache rows or unbiasedness after adaptive fitting. -/
theorem offline_probe_second_moment [DecidableEq Output] (pixels : List Output)
    (outcomes : List Input) (prob : Input → R) (xi : Input → Output → R)
    (response : Output → R) (unique : pixels.Nodup)
    (moment : ∀ i ∈ pixels, ∀ j ∈ pixels,
      weightedSum outcomes prob (fun k => xi k i * xi k j) = if i = j then 1 else 0) :
    weightedSum outcomes prob (fun k => (weightedSum pixels response (xi k)) ^ 2) =
      weightedSum pixels response response := by
  let dot := fun k => weightedSum pixels response (xi k)
  have hOuter : weightedSum outcomes prob (fun k => (dot k) ^ 2) =
      weightedSum pixels response (fun i => weightedSum outcomes prob (fun k => dot k * xi k i)) := by
    calc
      _ = weightedSum outcomes prob
          (fun k => weightedSum pixels response (fun i => dot k * xi k i)) := by
        apply weighted_congr_on
        intro k _
        rw [weighted_scale]
        change (dot k) ^ 2 = dot k * dot k
        rw [Semiring.pow_two]
      _ = _ := by
        have h := weighted_swap outcomes pixels prob response (fun k i => dot k * xi k i)
        simpa only [weighted_comm pixels response] using h
  change weightedSum outcomes prob (fun k => (dot k) ^ 2) = _
  rw [hOuter]
  apply weighted_congr_on
  intro i hi
  calc
    _ = weightedSum outcomes prob
        (fun k => weightedSum pixels response (fun j => xi k i * xi k j)) := by
      apply weighted_congr_on
      intro k _
      rw [weighted_scale]
      change dot k * xi k i = xi k i * dot k
      grind
    _ = weightedSum pixels response
        (fun j => weightedSum outcomes prob (fun k => xi k i * xi k j)) := by
      have h := weighted_swap outcomes pixels prob response (fun k j => xi k i * xi k j)
      simpa only [weighted_comm pixels response] using h
    _ = weightedSum pixels response (fun j => if i = j then 1 else 0) :=
      weighted_congr_on pixels response _ _ (moment i hi)
    _ = response i := by
      rw [weighted_one_hot pixels response i 1 unique hi, Semiring.mul_one]

end CacheAdjoints

section Examples

-- Finite feasible set: false = original model, true = alternative model.
private def toyBase (alt : Bool) : Rat := if alt then 1 else 0
private def toyCache (alt : Bool) : Rat := sketch (fun a => [if a then 0 else 2]) alt

/-- The witness pays one unit of original loss for a four-unit cache reduction.
Taking the target equal to the cache makes calibration exact in this example. -/
theorem toy_strict_improvement : toyCache true < toyCache false := by
  apply strict_target_gain toyBase toyCache toyCache 1 0 0 0 false true true
  all_goals decide +kernel

/-- Same two models and same cache, but a different target: even strict cache
improvement need not improve an uncalibrated benchmark. -/
theorem toy_uncalibrated_target_worsens :
    (∀ x, toyBase false ≤ toyBase x) ∧
    (∀ x, joint toyBase toyCache 1 true ≤ joint toyBase toyCache 1 x) ∧
    toyCache true < toyCache false ∧ toyBase false < toyBase true := by
  decide +kernel

/-- All row responses can vanish on a nonzero residual, even with a nonempty,
nonzero sketch: this sketch sees the first coordinate only. -/
theorem toy_blind_direction :
    sketch (fun e : Rat × Rat => [e.1]) (0, 1) = 0 ∧
    sketch (fun e : Rat × Rat => [e.1]) (1, 0) = 1 ∧
    ((0, 1) : Rat × Rat) ≠ (0, 0) := by
  decide +kernel

/-- A full derivative is a sum, not a stack of direct and indirect responses.
Indirect transport can cancel a direct response exactly. -/
theorem toy_indirect_cancellation : energy [(1 : Rat) + (-1)] < energy [(1 : Rat)] := by
  decide +kernel

end Examples

end PathTransport
