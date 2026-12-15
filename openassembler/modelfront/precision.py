"""Opt-in matrix operand precision for native FP32-storage model plans."""

FP16_MATH = "f16_rne_f32_accum"
BF16_MATH = "bf16_rne_f32_accum"
TF32X3_MATH = "tf32x3_f32_accum"
MATRIX_OPERANDS = {FP16_MATH: "f16", BF16_MATH: "bf16"}
MODEL_MATH_MODES = ("fp32", *MATRIX_OPERANDS, TF32X3_MATH)
