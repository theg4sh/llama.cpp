From Stdlib Require Import ZArith Lia List.
Require Import CpuKernels.
Open Scope Z_scope.

Module DenseRows.

(* The static range is [floor(rows*i/t), floor(rows*(i+1)/t)). *)
Definition split rows t i := rows*i/t.

Lemma split_bounds rows t i : 0 <= rows -> 0 < t -> 0 <= i < t ->
  0 <= split rows t i <= split rows t (i+1) /\ split rows t (i+1) <= rows.
Proof.
  intros R T I. unfold split. split.
  - split; [apply Z.div_pos; nia|apply Z.div_le_mono; nia].
  - apply Z.div_le_upper_bound; nia.
Qed.

Lemma owner_test rows t i row : 0 < t ->
  (split rows t i <= row < split rows t (i+1) <->
    rows*i < (row+1)*t <= rows*(i+1)).
Proof.
  intros T. unfold split.
  pose proof (Z.div_mod (rows*i) t ltac:(lia)).
  pose proof (Z.mod_pos_bound (rows*i) t T).
  pose proof (Z.div_mod (rows*(i+1)) t ltac:(lia)).
  pose proof (Z.mod_pos_bound (rows*(i+1)) t T).
  split; intros [A B]; split; nia.
Qed.

Theorem static_owner rows t row : 0 < t -> 0 <= row < rows ->
  exists! i, 0 <= i < t /\ split rows t i <= row < split rows t (i+1).
Proof.
  intros T R. set (u := (row+1)*t - 1).
  pose proof (Z.div_mod u rows ltac:(lia)).
  pose proof (Z.mod_pos_bound u rows ltac:(lia)).
  exists (u/rows). split.
  - split; [unfold u in *; nia|]. rewrite owner_test by lia. unfold u in *. nia.
  - intros j [J O]. rewrite owner_test in O by lia. unfold u in *. nia.
Qed.

Definition covers width rows ticket row :=
  0 <= ticket /\ width * ticket <= row < width * ticket + Z.min width (rows - width * ticket).

Theorem dynamic_owner width rows t row : 0 < width -> 0 < t -> 0 <= row < rows ->
  exists! worker, SharedInput.valid t worker /\ covers width rows (SharedInput.ticket t worker) row.
Proof.
  intros W T R. pose proof (Z.div_pos row width ltac:(lia) W) as Q.
  pose proof (Z.div_mod row width ltac:(lia)).
  pose proof (Z.mod_pos_bound row width W).
  destruct (SharedInput.ticket_unique t (row/width) T Q) as [worker [[V E] U]].
  exists worker. unfold covers. split.
  - rewrite E. split; [exact V|]. nia.
  - intros p [P B]. apply U. split; [exact P|]. nia.
Qed.

Theorem scheduler_fits_int64 rows t i :
  0 <= rows <= 2147483647 -> 0 <= i < t -> t <= 2147483647 ->
  0 <= rows*i <= rows*(i+1) /\ rows*(i+1) <= 9223372036854775807.
Proof. nia. Qed.

Inductive format := Q6K | Q8.
Definition block_bytes f := match f with Q6K => 210 | Q8 => 34 end.
Definition block_width f := match f with Q6K => 256 | Q8 => 32 end.

Theorem byte_range f rows stride n r b :
  0 <= r < rows -> 0 <= b < n / block_width f ->
  block_bytes f * (n / block_width f) <= stride ->
  0 <= r*stride + b*block_bytes f /\
  r*stride + (b+1)*block_bytes f <= rows*stride.
Proof. destruct f; cbn [block_bytes block_width]; nia. Qed.

(* The specialized kernels call the same dot in row order and write directly to the destination. *)
Theorem row_results {A : Type} (dot : Z -> Z -> A) base stride input first count :
  Q2Rows.direct dot (base + first*stride) stride input count =
  map (fun i => dot (base + (first + Z.of_nat i)*stride) input) (seq 0 count).
Proof. apply Q2Rows.same_outputs. Qed.

End DenseRows.

Module ExpertPair.
(* The input has one broadcast row. A skipped slot clears both outputs. *)
Section Outputs.
Context {X Q A : Type} (quantize : X -> Q) (gate up : Q -> Z -> Z -> A) (zero : A) (ids : Z -> Z).
Definition separate (dot : Q -> Z -> Z -> A) x slot row :=
  if ids slot =? -1 then zero else dot (quantize x) (ids slot) row.
Definition fused (q : Q) expert (_ : Z) row := (gate q expert row, up q expert row).

Theorem pair_equivalent x slots n groups t slot row :
  In slot slots -> 0 < t -> 0 <= row < 16*groups ->
  exists worker, 0 <= worker < t /\
    (forall result,
      Rotation.writes (fused (quantize x)) (zero, zero) ids slots n groups t slot 1 row result <->
      result = (worker, (separate gate x slot row, separate up x slot row))).
Proof.
  intros S T R.
  pose proof (Rotation.decoded_row (fused (quantize x)) (zero, zero) ids slots n groups t slot 1 row S T R) as H.
  unfold fused, separate in *. destruct (ids slot =? -1); exact H.
Qed.
End Outputs.

(* The paired call uses a count and one mapping per active slot from the existing workspace. *)
Theorem fits_workspace bytes experts slots index :
  0 <= bytes -> 0 < experts -> 0 <= index < slots ->
  let start := bytes + 8 + 8*index in
  bytes + 8 <= start /\ start + 8 <= bytes + 2*experts*8 + slots*8.
Proof. lia. Qed.

Theorem interleaved rows r blocks :
  0 <= r < rows -> 0 < blocks ->
  let addr := r * 16 * (144 * blocks) in
  0 <= addr /\ addr + 2*(1152*blocks) <= 16*rows*(144*blocks) /\
  (64 | addr).
Proof.
  intros R B. split; [nia|]. split; [nia|].
  exists (r * 36 * blocks). ring.
Qed.
End ExpertPair.

Module PackedVector.

Definition index r stride group lane := r*stride + group*8 + lane.

Theorem covers_row r stride nc col :
  0 <= col < nc -> nc mod 8 = 0 ->
  exists g l, 0 <= g < nc/8 /\ 0 <= l < 8 /\ index r stride g l = r*stride + col.
Proof.
  intros C M. exists (col/8), (col mod 8). unfold index.
  pose proof (Z.div_mod col 8 ltac:(lia)).
  pose proof (Z.div_mod nc 8 ltac:(lia)).
  pose proof (Z.mod_pos_bound col 8 ltac:(lia)). lia.
Qed.

Theorem inside_row r stride groups g lane :
  8*groups <= stride -> 0 <= g < groups -> 0 <= lane < 8 ->
  r*stride <= index r stride g lane < (r+1)*stride.
Proof. unfold index. nia. Qed.

Theorem disjoint_rows r s stride groups g h i j :
  r < s -> 8*groups <= stride ->
  0 <= g < groups -> 0 <= i < 8 -> 0 <= h < groups -> 0 <= j < 8 ->
  index r stride g i < index s stride h j.
Proof. unfold index. nia. Qed.

Theorem first_row stride g l : index 0 stride g l = g*8+l.
Proof. reflexivity. Qed.

Theorem input_block r rows blocks b :
  0 <= r < rows -> 0 <= b < blocks ->
  0 <= r*blocks+b < rows*blocks.
Proof. nia. Qed.

End PackedVector.

Module DensePair.

Definition second chunks i := if i <? chunks then 0 else 1.
Definition local chunks i := i - second chunks i * chunks.

Theorem dispatch chunks i :
  0 < chunks -> 0 <= i < 2*chunks ->
  second chunks i = i/chunks /\ local chunks i = i mod chunks.
Proof.
  intros C I. unfold local, second. destruct (i <? chunks) eqn:B.
  - apply Z.ltb_lt in B. rewrite Z.div_small, Z.mod_small by lia. lia.
  - apply Z.ltb_ge in B. assert (E: i/chunks = 1).
    { symmetry. apply (Z.div_unique _ _ _ (i-chunks)); lia. }
    rewrite Z.mod_eq by lia. rewrite E. lia.
Qed.

Theorem alignment width tile i :
  width mod 128 = 0 -> (tile = 128 \/ tile = 64 \/ tile = 16) ->
  (width/tile)*tile = width /\ (4*(i*tile)) mod 64 = 0.
Proof.
  intros M T. pose proof (Z.div_mod width 128 ltac:(lia)) as D.
  destruct T as [T|[T|T]]; subst tile; split;
    [pose proof (Z.div_mod width 128 ltac:(lia)); lia|
     replace (4*(i*128)) with (i*8*64) by ring; apply Z.mod_mul; lia|
     pose proof (Z.div_mod width 64 ltac:(lia)); pose proof (Z.mod_pos_bound width 64 ltac:(lia)); lia|
     replace (4*(i*64)) with (i*4*64) by ring; apply Z.mod_mul; lia|
     pose proof (Z.div_mod width 16 ltac:(lia)); pose proof (Z.mod_pos_bound width 16 ltac:(lia)); lia|
     replace (4*(i*16)) with (i*64) by ring; apply Z.mod_mul; lia].
Qed.

Theorem covers_twice tile chunks out col :
  0 < tile -> 0 < chunks -> 0 <= out < 2 -> 0 <= col < tile*chunks ->
  exists! pair : Z*Z, 0 <= fst pair < 2*chunks /\ 0 <= snd pair < tile /\
    second chunks (fst pair) = out /\ local chunks (fst pair)*tile + snd pair = col.
Proof.
  intros T C O P. pose proof (Z.div_mod col tile ltac:(lia)).
  pose proof (Z.mod_pos_bound col tile T).
  assert (Q : 0 <= col/tile < chunks).
  { split; [apply Z.div_pos; lia|apply Z.div_lt_upper_bound; nia]. }
  exists (out*chunks + col/tile, col mod tile). split.
  - cbn [fst snd]. assert (I : 0 <= out*chunks + col/tile < 2*chunks) by nia.
    assert (D : (out*chunks + col/tile)/chunks = out).
    { symmetry. apply (Z.div_unique _ _ _ (col/tile)); nia. }
    destruct (dispatch chunks _ C I) as [E _]. unfold local. rewrite E, D. nia.
  - intros [i j]. cbn [fst snd]. intros [I [J [D F]]].
    unfold local in F. rewrite D in F.
    assert (E : col/tile = i-out*chunks) by (symmetry; apply (Z.div_unique _ _ _ j); nia).
    f_equal; nia.
Qed.

Theorem conversion {X Q W Y : Type} (quantize : X -> Q) (gem : W -> Q -> Z -> Y)
    (w : Z -> W) input tile chunks out col :
  0 < tile -> 0 < chunks -> 0 <= out < 2 -> 0 <= col < tile*chunks ->
  exists i j, 0 <= i < 2*chunks /\ 0 <= j < tile /\
    gem (w (second chunks i)) (quantize input) (local chunks i * tile + j) =
    gem (w out) (quantize input) col.
Proof.
  intros T C O P. destruct (covers_twice tile chunks out col T C O P) as [[i j] [B _]].
  cbn [fst snd] in B. destruct B as [I [J [D F]]]. exists i, j. now rewrite D, F.
Qed.

End DensePair.
