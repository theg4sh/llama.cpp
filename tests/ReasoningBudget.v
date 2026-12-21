From Stdlib Require Import ZArith Lia.
Open Scope Z_scope.

(* Request budget after resolving the thinking_budget_tokens alias. A missing value is -1. *)
Definition budget (requested default : Z) (disabled opened has_end : bool) : option Z :=
  if has_end then
    Some (if requested =? -1 then
            if andb disabled opened then 0 else default
          else requested)
  else None.

Theorem explicit_budget_wins n default disabled opened :
  n <> -1 -> budget n default disabled opened true = Some n.
Proof. intros H. apply Z.eqb_neq in H. unfold budget. now rewrite H. Qed.

Theorem force_close default disabled opened has_end : default <> 0 ->
  (budget (-1) default disabled opened has_end = Some 0 <->
    disabled = true /\ opened = true /\ has_end = true).
Proof.
  intros H. destruct disabled, opened, has_end; cbn; intuition congruence.
Qed.

Theorem preserve_default default disabled opened :
  (disabled = false \/ opened = false) ->
  budget (-1) default disabled opened true = Some default.
Proof. destruct disabled, opened; cbn; intuition congruence. Qed.

(* The template may require a level in its prompt even with a zero reasoning budget. *)
Inductive effort := Off | Minimal | Low.
Definition fallback (supported : effort -> bool) :=
  if supported Off then Some Off
  else if supported Minimal then Some Minimal
  else if supported Low then Some Low
  else None.
Definition priority e := match e with Off => 0 | Minimal => 1 | Low => 2 end.

Theorem choose_lowest supported e :
  fallback supported = Some e ->
  supported e = true /\ (forall x, supported x = true -> priority e <= priority x).
Proof.
  unfold fallback.
  destruct (supported Off) eqn:O; [|destruct (supported Minimal) eqn:M; [|destruct (supported Low) eqn:L]];
    intros H; inversion H; subst; split; try assumption; intros [] S; cbn; try congruence; lia.
Qed.

Theorem no_fallback supported :
  fallback supported = None <-> forall x, supported x = false.
Proof.
  unfold fallback. split.
  - destruct (supported Off) eqn:O, (supported Minimal) eqn:M, (supported Low) eqn:L;
      intros H; try discriminate; intros []; assumption.
  - intros H. now rewrite !H.
Qed.
