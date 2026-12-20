From Stdlib Require Import ZArith Lia List.
Open Scope Z_scope.

Module RowPages.

(* Half-open byte ranges, including the last partial page. *)
Definition page x := 4096 * (x / 4096).
Definition covers a b x := page a <= x < page (b + 4095).

Lemma bounds x : page x <= x < page x + 4096.
Proof.
  unfold page. pose proof (Z.div_mod x 4096 ltac:(lia)).
  pose proof (Z.mod_pos_bound x 4096 ltac:(lia)). lia.
Qed.

Theorem exact_pages a b x : a < b ->
  (covers a b x <-> page x < b /\ a < page x + 4096).
Proof.
  intros H. unfold covers.
  pose proof (bounds a). pose proof (bounds (b+4095)). pose proof (bounds x).
  unfold page in *. lia.
Qed.

Theorem merge a b c d x : a < b -> a <= c <= b -> c < d ->
  (a <= x < Z.max b d <-> a <= x < b \/ c <= x < d).
Proof. lia. Qed.

(* Only a full reply within the cap lets the experiment omit the original hint. *)
Definition full total reply := andb (total <=? 1048576) (reply =? total).

Theorem fallback total reply i : 0 <= i < total ->
  full total reply = false \/ (0 <= i < reply /\ reply = total /\ total <= 1048576).
Proof.
  intros I. destruct (full total reply) eqn:E.
  - unfold full in E. apply Bool.andb_true_iff in E as [T R].
    apply Z.leb_le in T. apply Z.eqb_eq in R. right. lia.
  - left. reflexivity.
Qed.

(* One fixed page, no eviction. A true entry means a request will read this page. *)
Fixpoint misses (present : bool) (trace : list bool) : Z :=
  match trace with
  | nil => 0
  | use :: rest =>
      (if andb use (negb present) then 1 else 0) + misses (orb present use) rest
  end.

Theorem first_use present trace :
  misses present trace = if andb (existsb (fun b => b) trace) (negb present) then 1 else 0.
Proof.
  revert present. induction trace as [|use tail IH].
  - intros p. reflexivity.
  - intros p. cbn. rewrite IH. destruct p, use, (existsb (fun b => b) tail); reflexivity.
Qed.

Theorem population present populated trace :
  let installed := orb present populated in
  0 <= misses installed trace <= misses present trace /\
  (populated = true -> misses installed trace = 0).
Proof.
  intros installed. rewrite !first_use. unfold installed.
  destruct present, populated, (existsb (fun b => b) trace); cbn; intuition congruence || lia.
Qed.

(* Count pages, including both endpoints. A large page spans 512 small pages. *)
Definition count size lo hi := hi / size - lo / size + 1.

Theorem coarse_pages lo hi : 0 <= lo <= hi ->
  let small := count 4096 lo hi in
  let large := count 2097152 lo hi in
  1 <= large <= small /\ small <= 512 * large.
Proof.
  intros H small large. unfold small, large, count.
  pose proof (Z.div_mod lo 4096 ltac:(lia)).
  pose proof (Z.mod_pos_bound lo 4096 ltac:(lia)).
  pose proof (Z.div_mod hi 4096 ltac:(lia)).
  pose proof (Z.mod_pos_bound hi 4096 ltac:(lia)).
  pose proof (Z.div_mod lo 2097152 ltac:(lia)).
  pose proof (Z.mod_pos_bound lo 2097152 ltac:(lia)).
  pose proof (Z.div_mod hi 2097152 ltac:(lia)).
  pose proof (Z.mod_pos_bound hi 2097152 ltac:(lia)).
  destruct (Z.eq_dec (lo/2097152) (hi/2097152)); lia.
Qed.

Theorem capped_total bytes len : 0 <= bytes <= 1048576 -> 0 <= len ->
  let next := if 1048576 - bytes <? len then 1048577 else bytes + len in
  (next <= 1048576 <-> bytes + len <= 1048576) /\
  (next <= 1048576 -> next = bytes + len).
Proof.
  intros B L next. unfold next. destruct (1048576 - bytes <? len) eqn:E.
  - apply Z.ltb_lt in E. lia.
  - apply Z.ltb_ge in E. lia.
Qed.

End RowPages.
