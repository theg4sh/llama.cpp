From Stdlib Require Import ZArith Lia List.
Open Scope Z_scope.

Module Routing.

(* ggml_mmid_decode_range counts groups of 16 adjacent outputs. *)
Definition cut (g t i : Z) := i * (g / t) + Z.min i (g mod t).

Lemma cut_step g t i :
  cut g t (i+1) = cut g t i + g/t + (if i <? g mod t then 1 else 0).
Proof.
  unfold cut. destruct (i <? g mod t) eqn:E.
  - apply Z.ltb_lt in E. nia.
  - apply Z.ltb_ge in E. nia.
Qed.

Lemma cut_bounds g t : 0 < t -> cut g t 0 = 0 /\ cut g t t = g.
Proof.
  intros T. pose proof (Z.mod_pos_bound g t T).
  pose proof (Z.div_mod g t ltac:(lia)). unfold cut. lia.
Qed.

Lemma cut_mono g t i j :
  0 <= g -> 0 < t -> i <= j -> cut g t i <= cut g t j.
Proof.
  intros G T H. pose proof (Z.div_pos g t G T). unfold cut. nia.
Qed.

Theorem unique_worker g t p :
  0 < t -> 0 <= p < 16*g ->
  exists! i, 0 <= i < t /\ 16*cut g t i <= p < 16*cut g t (i+1).
Proof.
  intros T P. destruct (cut_bounds g t T) as [L R].
  assert (cover : forall n, 0 <= n -> p < 16*cut g t n ->
          exists i, 0 <= i < n /\ 16*cut g t i <= p < 16*cut g t (i+1)).
  { apply (Z.le_ind (fun n => p < 16*cut g t n -> exists i, 0 <= i < n /\ 16*cut g t i <= p < 16*cut g t (i+1)) _ 0).
    - lia.
    - intros n H IH E. destruct (Z_lt_ge_dec p (16*cut g t n)).
      + destruct (IH ltac:(lia)) as [i B]. exists i. lia.
      + exists n. unfold Z.succ in E. lia. }
  destruct (cover t ltac:(lia) ltac:(lia)) as [i I].
  exists i. split; [exact I|]. intros j J.
  destruct (Z.lt_trichotomy i j) as [A|[A|A]].
  - pose proof (cut_mono g t (i+1) j ltac:(lia) T ltac:(lia)). lia.
  - exact A.
  - pose proof (cut_mono g t (j+1) i ltac:(lia) T ltac:(lia)). lia.
Qed.

Lemma whole_groups g t i : 0 <= g -> 0 < t -> 0 <= i < t ->
  0 <= 16*cut g t i <= 16*cut g t (i+1) /\ 16*cut g t (i+1) <= 16*g.
Proof.
  intros G T I. destruct (cut_bounds g t T).
  pose proof (cut_mono g t 0 i G T ltac:(lia)).
  pose proof (cut_mono g t i (i+1) G T ltac:(lia)).
  pose proof (cut_mono g t (i+1) t G T ltac:(lia)). lia.
Qed.

Section Decode.
Variable ids : Z -> Z.
Definition selected slot := negb (ids slot =? -1).
Definition active slots := map (fun s => (s, ids s)) (filter selected slots).

Theorem fits_workspace slots : (length (active slots) <= length slots)%nat.
Proof.
  unfold active. rewrite length_map. induction slots as [|s l IH]; cbn; [lia|]. destruct (selected s); cbn; lia.
Qed.

Theorem compact_slots slots : NoDup slots -> NoDup (map (@fst Z Z) (active slots)).
Proof.
  unfold active. rewrite map_map. cbn. rewrite map_id. apply NoDup_filter.
Qed.

Theorem membership slots slot expert :
  In (slot, expert) (active slots) <->
  In slot slots /\ ids slot = expert /\ expert <> -1.
Proof.
  unfold active. rewrite in_map_iff. split.
  - intros [s [E H]]. inversion E; subst. apply filter_In in H.
    unfold selected in H. rewrite Bool.negb_true_iff, Z.eqb_neq in H. tauto.
  - intros [H [<- E]]. exists slot. split; [reflexivity|].
    apply filter_In. unfold selected. rewrite Bool.negb_true_iff, Z.eqb_neq. tauto.
Qed.

(* Each selected slot is evaluated once per row, even when expert IDs repeat. *)
Theorem single_write slots g t slot p :
  In slot slots -> ids slot <> -1 -> 0 < t -> 0 <= p < 16*g ->
  exists! pair : Z * Z,
    In (slot, fst pair) (active slots) /\ 0 <= snd pair < t /\
    16*cut g t (snd pair) <= p < 16*cut g t (snd pair + 1).
Proof.
  intros S H T P. destruct (unique_worker g t p T P) as [i [I U]].
  exists (ids slot, i). split.
  - cbn. rewrite membership. tauto.
  - intros [e j]. cbn. rewrite membership. intros [[_ [<- _]] J].
    f_equal. apply U. exact J.
Qed.

Theorem skipped_zero slots slot :
  ids slot = -1 -> forall e, ~ In (slot, e) (active slots).
Proof. intros H e. rewrite membership. lia. Qed.

Theorem dot_equivalent {A : Type} (dot : Z -> Z -> Z -> A) zero slots slot expert inputs row :
  In (slot, expert) (active slots) ->
  dot expert (slot mod inputs) row =
    if ids slot =? -1 then zero else dot (ids slot) (slot mod inputs) row.
Proof.
  rewrite membership. intros [_ [<- H]]. apply Z.eqb_neq in H. now rewrite H.
Qed.
End Decode.

End Routing.

Module BlockOrder.
Section Dot.
Context {A B : Type} (step : A -> B -> A).

(* The original Q4_K loop consumes pairs followed by one optional block. *)
Fixpoint paired (blocks : list B) (a : A) :=
  match blocks with
  | nil => a
  | cons b nil => step a b
  | cons b (cons c rest) => paired rest (step (step a b) c)
  end.

(* The accumulator can include both floating-point vectors. No reassociation is required. *)
Theorem single_block_order : forall blocks a, paired blocks a = fold_left step blocks a.
Proof.
  fix IH 1. intros [|b [|c rest]] a; cbn; try reflexivity. apply IH.
Qed.
End Dot.
End BlockOrder.
