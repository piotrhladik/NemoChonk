/-
  NemoChonk-Nano-95B Algebraic Invariants (Self-Contained Lean 4 Proof)
  Zero external Mathlib dependency.
  NOTE: If `lean` is not installed on the build host, companion symbolic
  verification runs via `scripts/verify_math_spec.py` (SymPy 1.14.0).
-/

namespace NemoChonk

/-- Integer Sylvester Walsh-Hadamard matrix entry H_{2^k}(i, j) in {-1, +1}. -/
def hadamardEntry : Nat -> Nat -> Nat -> Int
  | 0, _, _ => 1
  | k + 1, i, j =>
      let half := 2 ^ k
      let sign : Int := if i >= half && j >= half then -1 else 1
      sign * hadamardEntry k (i % half) (j % half)

/-- Symmetry: H_{2^k}(i, j) = H_{2^k}(j, i). -/
theorem hadamard_sym (k i j : Nat) :
    hadamardEntry k i j = hadamardEntry k j i := by
  induction k generalizing i j with
  | zero => rfl
  | succ k ih =>
      simp [hadamardEntry, Bool.and_comm, ih]

/-- Row dot-product sum over 0..n-1. -/
def dotSum (f : Nat -> Int) : Nat -> Int
  | 0 => 0
  | n + 1 => dotSum f n + f n

/-- Square of any Hadamard entry is 1. -/
theorem hadamard_sq_one (k i j : Nat) :
    hadamardEntry k i j * hadamardEntry k i j = 1 := by
  induction k generalizing i j with
  | zero => decide
  | succ k ih =>
      simp only [hadamardEntry]
      split
      · rw [show (-1 * hadamardEntry k (i % 2 ^ k) (j % 2 ^ k)) *
               (-1 * hadamardEntry k (i % 2 ^ k) (j % 2 ^ k)) =
               hadamardEntry k (i % 2 ^ k) (j % 2 ^ k) *
               hadamardEntry k (i % 2 ^ k) (j % 2 ^ k) by omega]
        exact ih _ _
      · simp [ih]

/-- Diagonal orthogonality: (H_{2^k}^T * H_{2^k})(i, i) = 2^k. -/
theorem hadamard_diag (k i : Nat) :
    dotSum (fun t => hadamardEntry k t i * hadamardEntry k t i) (2 ^ k) = (2 ^ k : Int) := by
  have hsq : ∀ n, dotSum (fun t => hadamardEntry k t i * hadamardEntry k t i) n = (n : Int) := by
    intro n
    induction n with
    | zero => rfl
    | succ n ih =>
        simp [dotSum, ih, hadamard_sq_one]
  exact hsq (2 ^ k)

/-- Exactness of output-side Hadamard + ReLU^2 Zero-Skip:
    When a post-activation scalar z = 0, omitting its column contribution changes the output by 0. -/
theorem zeroskip_column_exact (acc w z : Int) (hz : z = 0) :
    acc + z * w = acc := by
  subst hz
  simp

/-- Exact algebraic identity for unsigned-shift AVX-512 VNNI dot product.
    For 4-level Lloyd-Max codes mapped to U = {0, 7, 13, 20} (offset = 10):
    sum_i (U_i - 10) * q_i = sum_i (U_i * q_i) - 10 * sum_i q_i. -/
theorem vnni_unsigned_shift_step (acc u q : Int) :
    acc + (u - 10) * q = (acc + u * q) - 10 * q := by
  have h : (u - 10) * q = u * q - 10 * q := Int.sub_mul u 10 q
  omega

/-- Exact group-64 VNNI i32 accumulator bound (no overflow possible in vpdpbusd):
    64 elements * max unsigned code 20 * max |int8| activation 127 = 162,560 < 2^31 - 1. -/
theorem vnni_i32_group64_no_overflow :
    64 * 20 * 127 = 162560 ∧ 162560 < (2 ^ 31 - 1 : Nat) := by
  decide

/-- Single 4-byte vpdpbusd lane worst case: 4 * 20 * 127 = 10,160 < 2^31 - 1. -/
theorem vnni_lane4_no_overflow :
    4 * 20 * 127 = 10160 ∧ 10160 < (2 ^ 31 - 1 : Nat) := by
  decide

/-- Exact MXFP4/KV+DSA+scores byte scaling per token across 8 MQA layers (C32 prefill). -/
theorem kv_bytes_per_token_exact :
    8 * (256 + 4 + 256 + 4 + 128 + 4) = 5216 ∧
    5216 + 32 * 4 = 5344 := by
  decide

/-- Hot-expert VRAM pool byte count: 28 MoE layers * 157 hot experts * 2 matrices * (1572864 + 98304). -/
theorem hot_pool_bytes_exact :
    28 * 157 * 2 * (1572864 + 98304) = 14692909056 := by
  decide

end NemoChonk
