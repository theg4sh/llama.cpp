; Run with Z3 and Bitwuzla. Expected results are sat and unsat.
; ggml_dot_bf16_blocks promotes the final AVX lane to ggml_float and adds +0.
; Compare assignment and accumulation using an initially zero double accumulator.
; SMT equality distinguishes signed zeros. NaN payloads and FP exception flags are outside the model.
(set-logic QF_FP)
(declare-const lane (_ FloatingPoint 8 24))
(declare-const rm RoundingMode)
(define-fun zero () (_ FloatingPoint 11 53) (_ +zero 11 53))
(define-fun blocks () (_ FloatingPoint 11 53) (fp.add rm zero ((_ to_fp 11 53) rm lane)))
(push 1)
(assert (and (= lane (_ -zero 8 24)) (= rm RTN) (= blocks (_ -zero 11 53))))
(check-sat)
(pop 1)
(assert (distinct blocks (fp.add rm zero blocks)))
(check-sat)
(exit)
