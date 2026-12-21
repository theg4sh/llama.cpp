From Stdlib Require Import ZArith Lia List.
Open Scope Z_scope.

Module Routing.

(* ggml_mmid_next counts groups of 16 adjacent outputs. *)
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

Module GroupedQ4.
Local Open Scope bool_scope.
(* Byte offsets in block_q4_0x8x4. One group holds 8 rows of 4 blocks of 18 bytes. *)
Definition delta b lane := 16*b + 2*lane.
Definition payload b stripe := 64 + 128*b + 32*stripe.
Definition byte b stripe lane j := payload b stripe + 4*lane + j.

Theorem group_size groups : groups * (8*4*18) = groups * (64 + 4*4*32).
Proof. lia. Qed.

Theorem offsets b s l j : 0 <= b < 4 -> 0 <= s < 4 -> 0 <= l < 8 -> 0 <= j < 4 ->
  0 <= delta b l /\ delta b l + 2 <= 64 /\
  64 <= byte b s l j < 576 /\ 0 <= s*4+j < 16.
Proof. unfold delta, byte, payload. lia. Qed.

Theorem no_alias b s l j b' s' l' j' :
  0 <= s < 4 -> 0 <= s' < 4 -> 0 <= l < 8 -> 0 <= l' < 8 ->
  0 <= j < 4 -> 0 <= j' < 4 -> byte b s l j = byte b' s' l' j' ->
  b = b' /\ s = s' /\ l = l' /\ j = j'.
Proof. unfold byte, payload. lia. Qed.

Theorem one_cache_line base group b stripe :
  (32 | base) -> let p := base + 576*group + payload b stripe in
  p / 64 = (p+31) / 64.
Proof.
  intros [q ->] p. unfold p, payload.
  pose proof (Z.div_mod (q+stripe) 2 ltac:(lia)).
  pose proof (Z.mod_pos_bound (q+stripe) 2 ltac:(lia)).
  transitivity ((q+stripe)/2 + 9*group + 1 + 2*b).
  - symmetry. apply (Z.div_unique _ _ _ (32*((q+stripe) mod 2))); lia.
  - apply (Z.div_unique _ _ _ (32*((q+stripe) mod 2)+31)); lia.
Qed.

Theorem scale_load base group b :
  (32 | base) -> let p := base + 576*group + delta b 0 in
  p / 64 = (p+15) / 64.
Proof.
  intros [q ->] p. unfold p, delta.
  pose proof (Z.div_mod (2*q+b) 4 ltac:(lia)).
  pose proof (Z.mod_pos_bound (2*q+b) 4 ltac:(lia)).
  transitivity ((2*q+b)/4 + 9*group).
  - symmetry. apply (Z.div_unique _ _ _ (16*((2*q+b) mod 4))); lia.
  - apply (Z.div_unique _ _ _ (16*((2*q+b) mod 4)+15)); lia.
Qed.

(* Signed nibble lookup after the packer's XOR, including both halves of each byte. *)
Definition signed4 n := if n <? 8 then n else n-16.
Definition lo x := Z.land x 15.
Definition hi x := Z.land (Z.shiftr x 4) 15.
Definition pack x := Z.lxor x 136.

Theorem decode_byte x : 0 <= x < 256 ->
  signed4 (lo (pack x)) = x mod 16 - 8 /\ signed4 (hi (pack x)) = x / 16 - 8.
Proof.
  intros X.
  assert (table : forallb (fun i =>
    let v := Z.of_nat i in
    (signed4 (lo (pack v)) =? v mod 16 - 8) &&
    (signed4 (hi (pack v)) =? v / 16 - 8)) (seq 0 256) = true) by (vm_compute; reflexivity).
  rewrite forallb_forall in table.
  specialize (table (Z.to_nat x) ltac:(apply in_seq; lia)).
  rewrite Z2Nat.id in table by lia.
  now rewrite Bool.andb_true_iff, !Z.eqb_eq in table.
Qed.

(* The Q8_0x4 input interleaves eight consecutive bytes from each of four rows. *)
Definition q8_index row k := (k/8)*32 + row*8 + k mod 8.
Definition broadcast row stripe half j :=
  (stripe/2)*32 + row*8 + (stripe mod 2)*4 + half*64 + j.

Theorem four_rows row stripe half j :
  0 <= row < 4 -> 0 <= stripe < 4 -> 0 <= half < 2 -> 0 <= j < 4 ->
  broadcast row stripe half j = q8_index row (4*stripe + 16*half + j) /\
  0 <= broadcast row stripe half j < 128.
Proof.
  intros R S H J. unfold broadcast, q8_index.
  pose proof (Z.div_mod stripe 2 ltac:(lia)).
  pose proof (Z.mod_pos_bound stripe 2 ltac:(lia)).
  assert (D : (4*stripe + 16*half + j)/8 = stripe/2 + 2*half).
  { symmetry. apply (Z.div_unique _ _ _ (4*(stripe mod 2)+j)); lia. }
  rewrite (Z.mod_eq (4*stripe + 16*half + j) 8) by lia. rewrite D. lia.
Qed.

Theorem no_saturation x y a b :
  -8 <= x <= 7 -> -8 <= y <= 7 -> -128 <= a <= 127 -> -128 <= b <= 127 ->
  -32768 <= x*a + y*b <= 32767.
Proof. nia. Qed.

Theorem partial_sum count total x a :
  0 <= count < 32 -> -1024*count <= total <= 1024*count ->
  -8 <= x <= 7 -> -128 <= a <= 127 ->
  -1024*(count+1) <= total+x*a <= 1024*(count+1) /\
  -2147483648 <= total+x*a <= 2147483647.
Proof. nia. Qed.

(* VPSIGNB takes an absolute value in its unsigned operand. Its signed operand must be safe to negate. *)
Definition sign_byte x y := if x <? 0 then -y else if x =? 0 then 0 else y.
Theorem signed_product x y : -128 <= x <= 127 -> -127 <= y <= 127 ->
  0 <= Z.abs x <= 255 /\ -128 <= sign_byte x y <= 127 /\ Z.abs x * sign_byte x y = x*y.
Proof.
  intros X Y. unfold sign_byte. destruct (x <? 0) eqn:E.
  - apply Z.ltb_lt in E. rewrite Z.abs_neq by lia. nia.
  - apply Z.ltb_ge in E. rewrite Z.abs_eq by lia. destruct (x =? 0) eqn:H.
    + apply Z.eqb_eq in H. nia.
    + nia.
Qed.

Definition four (f : Z -> Z) i := f i + f (i+1) + f (i+2) + f (i+3).
Definition sixteen f := four f 0 + four f 4 + four f 8 + four f 12.
Definition stripe_sum (f g : Z -> Z) s := four f (4*s) + four g (4*s).
Definition striped f g := four (stripe_sum f g) 0.

Theorem stripe_order f g : striped f g = sixteen f + sixteen g.
Proof. unfold striped, sixteen, stripe_sum, four. cbn. lia. Qed.

Theorem sixteen_ext f g : (forall i, 0 <= i < 16 -> f i = g i) -> sixteen f = sixteen g.
Proof.
  intros E. unfold sixteen, four. repeat (rewrite E by lia). reflexivity.
Qed.

(* For each lane, recover the original 32-term dot from the signed bytes in the four loads. *)
Theorem grouped_dot (w a : Z -> Z) : (forall i, 0 <= i < 16 -> 0 <= w i < 256) ->
  striped (fun i => signed4 (lo (pack (w i))) * a i)
          (fun i => signed4 (hi (pack (w i))) * a (16+i)) =
  sixteen (fun i => (w i mod 16 - 8) * a i) + sixteen (fun i => (w i / 16 - 8) * a (16+i)).
Proof.
  intros W. rewrite stripe_order. f_equal.
  - apply sixteen_ext. intros i I. rewrite (proj1 (decode_byte _ (W i I))). reflexivity.
  - apply sixteen_ext. intros i I. rewrite (proj2 (decode_byte _ (W i I))). reflexivity.
Qed.

Section ScaleOrder.
Context {A B : Type} (step : A -> B -> A).

Definition group4 (a : A) (q : B * B * B * B) :=
  let '(b0,b1,b2,b3) := q in step (step (step (step a b0) b1) b2) b3.
Definition unpack (q : B * B * B * B) :=
  let '(b0,b1,b2,b3) := q in b0 :: b1 :: b2 :: b3 :: nil.

Theorem group_order blocks a :
  fold_left group4 blocks a = fold_left step (flat_map unpack blocks) a.
Proof.
  revert a. induction blocks as [|[[[x y] z] w] rest IH]; intros a; cbn.
  - reflexivity.
  - apply IH.
Qed.
End ScaleOrder.
End GroupedQ4.

Module Rotation.
(* Rotate the assignment once per active slot. *)
Definition longer r extra := if r <? extra then 1 else 0.
Definition next r extra t := r - extra + longer r extra * t.

Lemma next_rank r e t : 0 <= r < t -> 0 <= e < t -> 0 <= next r e t < t.
Proof.
  intros R E. unfold next, longer. destruct (r <? e) eqn:B.
  - apply Z.ltb_lt in B. lia.
  - apply Z.ltb_ge in B. lia.
Qed.

Lemma bijection e t j : 0 <= e < t -> 0 <= j < t ->
  exists! r, 0 <= r < t /\ next r e t = j.
Proof.
  intros E J. exists (if j+e <? t then j+e else j+e-t).
  unfold next, longer. split.
  - repeat match goal with
    | |- context[if ?x <? ?y then _ else _] =>
      destruct (Z.ltb_spec x y)
    end; lia.
  - intros r [R H]. destruct (Z.ltb_spec r e); destruct (Z.ltb_spec (j+e) t); lia.
Qed.

Fixpoint final_rank (n : nat) r e t :=
  match n with
  | O => r
  | S k => final_rank k (next r e t) e t
  end.
Fixpoint extras (n : nat) r e t :=
  match n with
  | O => 0
  | S k => longer r e + extras k (next r e t) e t
  end.

Theorem rank_permutation n e t j : 0 <= e < t -> 0 <= j < t ->
  exists! r, 0 <= r < t /\ final_rank n r e t = j.
Proof.
  intros E J. induction n as [|n IH]; cbn.
  - exists j. split; [tauto|]. intros x [_ ->]. reflexivity.
  - destruct IH as [k [[K V] U]]. destruct (bijection e t k E K) as [r [[R F] W]].
    exists r. split; [rewrite F; tauto|]. intros p [P H]. apply W. split; [exact P|].
    symmetry. apply U. split; [apply next_rank; assumption|assumption].
Qed.

Theorem balance n r e t : 0 <= r < t -> 0 <= e < t ->
  0 <= r - Z.of_nat n*e + extras n r e t*t < t.
Proof.
  intros R E. revert r R. induction n as [|n IH]; intros r R.
  - cbn. lia.
  - rewrite Nat2Z.inj_succ. cbn [extras].
    specialize (IH _ (next_rank _ _ _ R E)). unfold next, Z.succ in *. nia.
Qed.

Theorem work_skew n r s e t : 0 <= r < t -> 0 <= s < t -> 0 <= e < t ->
  -1 <= extras n r e t - extras n s e t <= 1.
Proof.
  intros R S E. pose proof (balance n r e t R E).
  pose proof (balance n s e t S E). nia.
Qed.

(* The worker ID is fixed, but its rank changes after each active slot. *)
Definition owns n g t worker row :=
  let rank := final_rank n worker (g mod t) t in
  let first := 16 * Routing.cut g t rank in
  0 <= worker < t /\ first <= row < first + 16 * (g/t + longer rank (g mod t)).

Theorem unique_owner n g t row : 0 < t -> 0 <= row < 16*g ->
  exists! worker, owns n g t worker row.
Proof.
  intros T R. pose proof (Z.mod_pos_bound g t T) as E.
  destruct (Routing.unique_worker g t row T R) as [rank [[K B] U]].
  destruct (rank_permutation n (g mod t) t rank E K) as [w [[W F] V]].
  exists w. unfold owns, longer. split.
  - rewrite F. rewrite Routing.cut_step in B. lia.
  - intros j [J H]. apply V. split; [exact J|]. symmetry. apply U. split.
    + clear H. revert j J. clear F V. induction n as [|n IH]; cbn; intros j J.
      * exact J.
      * apply IH. now apply next_rank.
    + rewrite Routing.cut_step. lia.
Qed.

Section Decode.
Context {A : Type} (dot : Z -> Z -> Z -> A) (zero : A) (ids : Z -> Z).

(* Thread zero clears skipped slots. Every active slot uses the input row selected by its slot index. *)
Definition writes slots n g t slot inputs row (result : Z * A) :=
  if ids slot =? -1 then result = (0, zero)
  else exists expert, In (slot, expert) (Routing.active ids slots) /\
         owns n g t (fst result) row /\ snd result = dot expert (slot mod inputs) row.

Theorem decoded_row slots n g t slot inputs row :
  In slot slots -> 0 < t -> 0 <= row < 16*g ->
  let reference := if ids slot =? -1 then zero else dot (ids slot) (slot mod inputs) row in
  exists worker, 0 <= worker < t /\
    (forall result, writes slots n g t slot inputs row result <-> result = (worker, reference)).
Proof.
  intros S T R. unfold writes. destruct (ids slot =? -1) eqn:E.
  - exists 0. split; [lia|tauto].
  - apply Z.eqb_neq in E.
    destruct (unique_owner n g t row T R) as [w [W U]].
    exists w. split; [exact (proj1 W)|].
    intros [j v]. cbn [fst snd]. split.
    + intros [e [M [O D]]]. apply Routing.membership in M.
      destruct M as [_ [<- _]]. now rewrite <- (U j O), D.
    + intros H. inversion H; subst. exists (ids slot).
      split; [rewrite Routing.membership; tauto|]. tauto.
Qed.
End Decode.

Example deepseek_projection : forall r, 0 <= r < 32 ->
  (8*4 + extras 8 r 16 32)*16 = 8*2304/32.
Proof.
  intros r R. pose proof (balance 8 r 16 32 R ltac:(lia)). change (Z.of_nat 8) with 8 in H. change (8*2304/32) with 576. lia.
Qed.

Example deepseek_decode : forall r, 0 <= r < 16 ->
  (8*9 + extras 8 r 0 16)*16 = 8*2304/16 /\
  (8*20 + extras 8 r 0 16)*16 = 8*5120/16.
Proof.
  intros r R. pose proof (balance 8 r 0 16 R ltac:(lia)).
  change (8*2304/16) with 1152. change (8*5120/16) with 2560. lia.
Qed.
End Rotation.

Module Q2Rows.
(* The direct AVX2 kernel advances the original byte stride and applies the same dot to each row. *)
Definition weights (base stride row : Z) := base + row * stride.

Theorem row_start base stride first row :
  weights (weights base stride first) stride row = weights base stride (first+row).
Proof. unfold weights. ring. Qed.

Theorem row_bounds base stride nb rows r b :
  0 <= r < rows -> 0 <= b < nb -> 84*nb <= stride ->
  base <= weights base stride r + 84*b /\
  weights base stride r + 84*b + 84 <= base + rows*stride.
Proof. unfold weights. nia. Qed.

Section Matmul.
Context {A : Type} (dot : Z -> Z -> A).

(* The previous scalar wrapper writes the same row results via a temporary vector. *)
Fixpoint direct (base stride input : Z) (n : nat) :=
  match n with
  | O => nil
  | S k => dot base input :: direct (base+stride) stride input k
  end.

Theorem same_outputs n base stride input first :
  direct (weights base stride first) stride input n =
  map (fun i => dot (weights base stride (first + Z.of_nat i)) input) (seq 0 n).
Proof.
  revert first. induction n as [|n IH]; intros first; [reflexivity|].
  cbn [direct seq map]. f_equal.
  - now rewrite Nat2Z.inj_0, Z.add_0_r.
  - replace (weights base stride first + stride) with (weights base stride (first+1)) by (unfold weights; ring).
    rewrite IH, <- seq_shift, map_map. apply map_ext. intro i. rewrite Nat2Z.inj_succ.
    replace (first + Z.succ (Z.of_nat i)) with (first+1+Z.of_nat i) by lia. reflexivity.
Qed.
End Matmul.
End Q2Rows.

Module SharedInput.
(* The queue first hands out [0,nth) and then successive atomic tickets starting at nth. *)
Inductive source := Initial (worker : Z) | Dynamic (index : Z).
Definition valid t x := match x with Initial w => 0 <= w < t | Dynamic i => 0 <= i end.
Definition ticket t x := match x with Initial w => w | Dynamic i => t+i end.

Lemma ticket_unique t p : 0 < t -> 0 <= p -> exists! x, valid t x /\ ticket t x = p.
Proof.
  intros T P. destruct (Z_lt_ge_dec p t).
  - exists (Initial p). split; [cbn; lia|]. intros [w|i]; cbn; intros H; [f_equal|]; lia.
  - exists (Dynamic (p-t)). split; [cbn; lia|]. intros [w|i]; cbn; intros H; [|f_equal]; lia.
Qed.

(* Split a ticket into a product index and a tile of 128 output columns. *)
Theorem index_bounds chunks i j : 0 < chunks -> 0 <= i < 2*chunks -> 0 <= j < 128 ->
  0 <= i / chunks < 2 /\ 0 <= i mod chunks * 128 + j < 128*chunks.
Proof.
  intros C I J. pose proof (Z.mod_pos_bound i chunks C).
  pose proof (Z.div_mod i chunks ltac:(lia)). nia.
Qed.

Theorem unique_ticket chunks out col : 0 < chunks -> 0 <= out < 2 -> 0 <= col < 128*chunks ->
  exists! pair : Z * Z,
    0 <= fst pair < 2*chunks /\ 0 <= snd pair < 128 /\
    fst pair / chunks = out /\ fst pair mod chunks * 128 + snd pair = col.
Proof.
  intros C O P. pose proof (Z.div_mod col 128 ltac:(lia)).
  pose proof (Z.mod_pos_bound col 128 ltac:(lia)).
  exists (out*chunks + col/128, col mod 128). split.
  - cbn [fst snd].
    assert (D : (out*chunks + col/128)/chunks = out).
    { symmetry. apply (Z.div_unique _ _ _ (col/128)); nia. }
    rewrite (Z.mod_eq (out*chunks + col/128) chunks) by lia. rewrite D. nia.
  - intros [i j]. cbn [fst snd]. intros [I [J [D F]]].
    pose proof (Z.div_mod i chunks ltac:(lia)) as DE. rewrite D in DE. f_equal; nia.
Qed.

Theorem no_overlap p q n m i j : 0 <= i < n -> 0 <= j < m ->
  (if p <? q then n <= q-p else m <= p-q) -> p+i <> q+j.
Proof. destruct (p <? q); lia. Qed.

Section Matmul.
Context {X Q W Y : Type} (quantize : X -> Q) (gem : W -> Q -> Z -> Y).
Definition fused (w : Z -> W) q chunks ticket offset :=
  gem (w (ticket/chunks)) q (ticket mod chunks * 128 + offset).

Theorem shared_conversion w input chunks out col :
  0 < chunks -> 0 <= out < 2 -> 0 <= col < 128*chunks ->
  exists ticket offset, 0 <= ticket < 2*chunks /\ 0 <= offset < 128 /\
    fused w (quantize input) chunks ticket offset = gem (w out) (quantize input) col.
Proof.
  intros C O P. destruct (unique_ticket chunks out col C O P) as [[i j] [B _]].
  cbn [fst snd] in B. destruct B as [I [J [D F]]].
  exists i, j. unfold fused. now rewrite D, F.
Qed.
End Matmul.
End SharedInput.

Module PackedWords.
(* x86 words are little endian. A byte copy does not require the source address to be word-aligned. *)
Fixpoint load_le (mem : Z -> Z) (addr : Z) (n : nat) : Z :=
  match n with
  | O => 0
  | S k => mem addr + 256 * load_le mem (addr + 1) k
  end.

Theorem copy_word (src dst : Z -> Z) base addr n :
  (forall i, 0 <= i < Z.of_nat n -> dst (addr+i) = src (base+i)) ->
  load_le dst addr n = load_le src base n.
Proof.
  revert base addr. induction n as [|n IH]; intros base addr H; [reflexivity|].
  rewrite Nat2Z.inj_succ in H. cbn [load_le].
  pose proof (H 0 ltac:(lia)) as B. rewrite !Z.add_0_r in B. rewrite B.
  rewrite (IH (base+1) (addr+1)); [reflexivity|].
  intros i I. rewrite <- !Z.add_assoc. apply H. lia.
Qed.

(* Loading four sign bytes recovers both unsigned halves even if bit 31 is set. *)
Theorem signs (mem : Z -> Z) p :
  (forall i, p <= i < p + 4 -> 0 <= mem i < 256) ->
  let word := load_le mem p 4 in
  0 <= word < 4294967296 /\
  word mod 65536 = load_le mem p 2 /\ word / 65536 = load_le mem (p+2) 2.
Proof.
  intros B. pose proof (B p ltac:(lia)). pose proof (B (p+1) ltac:(lia)).
  pose proof (B (p+2) ltac:(lia)). pose proof (B (p+3) ltac:(lia)).
  cbn [load_le]. replace (p+1+1) with (p+2) by lia. replace (p+2+1) with (p+3) by lia.
  split; [lia|]. split; symmetry.
  - apply (Z.mod_unique _ _ (mem (p+2) + 256*mem (p+3))); lia.
  - apply (Z.div_unique _ _ _ (mem p + 256*mem (p+1))); lia.
Qed.

(* IQ2_S and IQ3_S read two words per iteration from a 32-byte sign field. *)
Theorem sign_index group pair :
  0 <= group < 4 -> 0 <= pair < 2 ->
  8*group + 4*pair = 2*(4*group + 2*pair) /\
  0 <= 8*group + 4*pair /\ 8*group + 4*pair + 4 <= 32.
Proof. lia. Qed.

(* Field starts and exclusive ends for Q1_0, Q3_K, IQ1_S, IQ3_XXS, IQ1_M and the even-sign table. *)
Theorem field_bounds i : 0 <= i ->
  (i < 4 -> 2 + 4*i + 4 <= 18) /\
  (i < 3 -> 96 + 4*i + 4 <= 108) /\
  (i < 8 -> 2 + 4*i + 4 <= 34) /\
  (i < 8 -> 66 + 4*i + 4 <= 98) /\
  (i < 4 -> 48 + 2*i + 2 <= 56) /\
  (i < 128 -> 8*i + 8 <= 1024).
Proof. lia. Qed.
End PackedWords.

Module BlockPipeline.
Local Open Scope nat_scope.

Section Order.
Context {Block Acc : Type}.
Variable prepare : nat -> Block.
Variable consume : Acc -> Block -> Acc.
Variable n d : nat.

Definition slot k := k mod (S d).
Definition ring := nat -> option Block.
Definition fill : ring := fun k =>
  if k <? Nat.min n d then Some (prepare k) else None.

(* Reserve a future slot before reading the current one. *)
Definition issue (r : ring) k : ring :=
  if k <? n then fun j => if j =? slot k then Some (prepare k) else r j
  else r.

Fixpoint pipeline i len (r : ring) acc :=
  match len with
  | 0 => Some acc
  | S m =>
      let next := issue r (i+d) in
      match next (slot i) with
      | None => None
      | Some block => pipeline (S i) m next (consume acc block)
      end
  end.

Fixpoint serial i len acc :=
  match len with
  | 0 => acc
  | S m => serial (S i) m (consume acc (prepare i))
  end.

Lemma distinct_slots a b : a < b <= a+d -> slot a <> slot b.
Proof.
  unfold slot. intros H E.
  pose proof (Nat.div_mod a (S d) ltac:(lia)).
  pose proof (Nat.div_mod b (S d) ltac:(lia)).
  destruct (Nat.lt_ge_cases (a / S d) (b / S d)); nia.
Qed.

(* With one fewer slot the first issue can overwrite block zero. *)
Lemma too_few : 0 < d -> d < n -> d mod d = 0 mod d.
Proof. intros. rewrite Nat.Div0.mod_same, Nat.Div0.mod_0_l; lia. Qed.

Definition ready i (r : ring) :=
  forall k, i <= k < i+d -> k < n -> r (slot k) = Some (prepare k).

Lemma filled : ready 0 fill.
Proof.
  intros k H Hk. unfold fill, slot. rewrite Nat.mod_small by lia.
  rewrite (proj2 (Nat.ltb_lt k (Nat.min n d)) ltac:(lia)). reflexivity.
Qed.

Lemma issued i r k : ready i r -> i <= k <= i+d -> k < n ->
  issue r (i+d) (slot k) = Some (prepare k).
Proof.
  intros Hr H Hk. unfold issue.
  destruct (i+d <? n) eqn:E.
  - destruct (Nat.eq_dec k (i+d)) as [-> | Hne].
    + rewrite Nat.eqb_refl. reflexivity.
    + rewrite (proj2 (Nat.eqb_neq _ _) (distinct_slots k (i+d) ltac:(lia))).
      apply Hr; lia.
  - apply Nat.ltb_ge in E. apply Hr; lia.
Qed.

Lemma ordered len i r acc : i+len = n -> ready i r ->
  pipeline i len r acc = Some (serial i len acc).
Proof.
  revert i r acc. induction len as [|m IH]; intros i r acc H Hr.
  - reflexivity.
  - cbn [pipeline serial]. rewrite (issued i r i Hr ltac:(lia) ltac:(lia)).
    apply IH; [lia | ]. intros k Hk Hn. apply issued; [assumption | lia | lia].
Qed.

Theorem same_result acc : pipeline 0 n fill acc = Some (serial 0 n acc).
Proof. apply ordered; [lia | apply filled]. Qed.

Theorem exactly_once k : k < n ->
  (k < Nat.min n d /\ ~ exists i, i < n /\ i+d = k) \/
  (Nat.min n d <= k /\ exists! i, i < n /\ i+d = k).
Proof.
  intros. destruct (Nat.lt_ge_cases k d).
  - left. split; [lia | intros [i Hbad]; lia].
  - right. split; [lia | ]. exists (k-d). unfold unique. split; [lia | intros; lia].
Qed.
End Order.

(* A launch at k*ii must finish before use. The next launch in that slot
   must wait for consumption to finish. Times use the same integer unit. *)
Local Open Scope Z_scope.
Definition legal (latency gap cost d ii : Z) :=
  forall k : Z, 0 <= k ->
    k*ii + gap <= (k+1)*ii /\
    k*ii + latency <= (k+d)*ii /\
    (k+d)*ii + cost <= (k+d+1)*ii.

Theorem legal_iff latency gap cost d ii :
  legal latency gap cost d ii <->
  gap <= ii /\ cost <= ii /\ latency <= d*ii.
Proof.
  unfold legal. split.
  - intros H. specialize (H 0 ltac:(lia)). nia.
  - intros H k Hk. nia.
Qed.

Definition ceiling (x y : Z) := (x+y-1)/y.

Lemma ceiling_bound x y k : 0 < y -> (ceiling x y <= k <-> x <= y*k).
Proof.
  intros Hy. unfold ceiling.
  pose proof (Z.div_mod (x+y-1) y ltac:(lia)).
  pose proof (Z.mod_pos_bound (x+y-1) y Hy). split; intros; nia.
Qed.

(* Find the shortest interval for a given number of live blocks. *)
Theorem interval_bound latency gap cost d ii : 0 < d ->
  (legal latency gap cost d ii <->
   Z.max (Z.max gap cost) (ceiling latency d) <= ii).
Proof. intros. rewrite legal_iff, !Z.max_lub_iff, ceiling_bound by lia. tauto. Qed.

(* At the resource limit, further lookahead cannot shorten the interval. *)
Theorem least_distance latency gap cost d :
  let ii := Z.max gap cost in
  0 < ii -> (legal latency gap cost d ii <-> ceiling latency ii <= d).
Proof.
  intros ii H. rewrite legal_iff, ceiling_bound by lia.
  unfold ii. rewrite (Z.mul_comm d). lia.
Qed.

(* Independent resources can start using a result as soon as it is ready.
   A slot is occupied from launch until the last read by the consumer. *)
Definition feasible (latency gap cost slots ii phase : Z) :=
  gap <= ii /\ cost <= ii /\ latency <= phase /\ phase+cost <= slots*ii.

Theorem whole_intervals latency gap cost d ii :
  legal latency gap cost d ii <-> feasible latency gap cost (d+1) ii (d*ii).
Proof. rewrite legal_iff. unfold feasible. nia. Qed.

Definition elapsed (n cost ii phase : Z) :=
  if n <=? 0 then 0 else phase + (n-1)*ii + cost.

Theorem optimal_schedule n latency gap cost slots :
  0 < slots ->
  let best := Z.max (Z.max gap cost) (ceiling (latency+cost) slots) in
  feasible latency gap cost slots best latency /\
  forall ii phase, feasible latency gap cost slots ii phase ->
    elapsed n cost best latency <= elapsed n cost ii phase.
Proof.
  intros Hs best.
  assert (Hb : forall i, best <= i <->
    (gap <= i /\ cost <= i) /\ latency+cost <= slots*i).
  { intros. unfold best. rewrite !Z.max_lub_iff, ceiling_bound by lia. tauto. }
  split.
  - specialize (Hb best). unfold feasible. lia.
  - intros ii phase H. unfold feasible in H. specialize (Hb ii).
    unfold elapsed. destruct (n <=? 0) eqn:E; [lia | ].
    apply Z.leb_gt in E. nia.
Qed.

Theorem double_buffer n latency cost :
  0 < n -> 0 < latency -> 0 < cost ->
  let ii := Z.max latency cost in
  feasible latency latency cost 2 ii latency /\
  n*(latency+cost) - elapsed n cost ii latency = (n-1)*Z.min latency cost.
Proof.
  intros Hn Hl Hc ii. unfold feasible, elapsed, ii.
  rewrite (proj2 (Z.leb_gt n 0) Hn).
  destruct (Z.le_ge_cases latency cost).
  - rewrite Z.max_r, Z.min_l by lia. split; [lia | ring].
  - rewrite Z.max_l, Z.min_r by lia. split; [lia | ring].
Qed.

Theorem guarded_block base n i d stride limit :
  0 <= base -> 0 <= i < n -> 0 <= d < n-i ->
  0 < stride -> base+n*stride <= limit ->
  base <= base+(i+d)*stride /\
  base+(i+d)*stride + stride <= base+n*stride <= limit.
Proof. intros. nia. Qed.

(* One address for each intersecting cache line, even at unaligned ends. *)
Definition first_byte (base x : Z) := Z.max base (x/64*64).

Theorem canonical_line base x y limit :
  0 <= base <= x -> x < limit -> base <= y < limit ->
  base <= first_byte base x <= x /\ first_byte base x < limit /\
  first_byte base x / 64 = x / 64 /\
  (first_byte base x = first_byte base y <-> x / 64 = y / 64).
Proof.
  intros. unfold first_byte.
  pose proof (Z.div_mod x 64 ltac:(lia)).
  pose proof (Z.mod_pos_bound x 64 ltac:(lia)).
  pose proof (Z.div_mod y 64 ltac:(lia)).
  pose proof (Z.mod_pos_bound y 64 ltac:(lia)).
  pose proof (Z.div_mod (Z.max base (x/64*64)) 64 ltac:(lia)).
  pose proof (Z.mod_pos_bound (Z.max base (x/64*64)) 64 ltac:(lia)).
  lia.
Qed.
End BlockPipeline.

Module Ssse3Row.

(* A Q4_0 block has one 16-byte load after its scale. A Q8_0 block has two. *)
Definition block_fits (nb k : Z) :=
  0 <= 18*k /\ 18*k+2+16 <= 18*nb /\
  0 <= 34*k /\ 34*k+2+16+16 <= 34*nb.

Theorem pair_and_tail n i :
  0 <= n <= 2147483647 ->
  let nb := n / 32 in
  0 <= i <= nb ->
  i+1 <= 2147483647 /\
  (i+1 < nb -> block_fits nb i /\ block_fits nb (i+1) /\ i+2 <= nb) /\
  (nb <= i+1 -> i = nb \/
    (i+1 = nb /\ forall j, 0 <= j < 16 ->
      0 <= 18*i+2+j < 18*nb /\
      0 <= 34*i+2+j < 34*nb /\
      0 <= 34*i+2+16+j < 34*nb)).
Proof.
  intros Hn nb Hi. unfold block_fits.
  pose proof (Z.div_mod n 32 ltac:(lia)).
  pose proof (Z.mod_pos_bound n 32 ltac:(lia)).
  unfold nb in *.
  split; [lia | ]. split; [lia | ].
  intros. destruct (Z.eq_dec i nb); [left; lia | ].
  right. split; [lia | intros; lia].
Qed.

Example former_hints :
  18*18 > 18*2 /\ 34*34 > 34*2 /\
  36*18 > 18*2 /\ 68*34 > 34*2.
Proof. lia. Qed.

End Ssse3Row.
