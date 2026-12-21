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

(* Flatten the input slots and tokens. Either partition writes each block once. *)
Theorem activation_owner (by_row : bool) slots tokens blocks t slot token block :
  0 < t -> 0 <= slot < slots -> 0 <= token < tokens -> 0 <= block < blocks ->
  let row := token*slots + slot in
  let work := if by_row then slots*tokens else blocks in
  let item := if by_row then row else block in
  row/slots = token /\ row mod slots = slot /\
  exists! i, 0 <= i < t /\ split work t i <= item < split work t (i+1).
Proof.
  intros T S N B row work item.
  pose proof (Z.div_mod row slots ltac:(lia)).
  pose proof (Z.mod_pos_bound row slots ltac:(lia)).
  assert (D : row/slots = token) by (unfold row in *; nia).
  split; [exact D|]. split; [unfold row in *; nia|].
  apply static_owner; [exact T|]. unfold work, item, row. destruct by_row; nia.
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

Inductive format := Q6K | Q8 | BF16 | F32.
Definition block_bytes f := match f with Q6K => 210 | Q8 => 34 | BF16 => 64 | F32 => 128 end.
Definition block_width f := match f with Q6K => 256 | Q8 | BF16 | F32 => 32 end.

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

Module FloatBlocks.

Theorem no_tail n : n mod 32 = 0 -> Z.land n (-32) = n.
Proof.
  intros M. pose proof (Z.lor_ldiff_and n (Z.ones 5)) as E.
  rewrite Z.land_ones in E by lia. change (2^5) with 32 in E.
  rewrite M, Z.lor_0_r, Z.ldiff_land in E. exact E.
Qed.

Definition index b v lane := 32*b + 8*v + lane.

Theorem covers n i : 0 <= i < n -> n mod 32 = 0 ->
  exists! coord : Z * Z * Z, let '(b,v,l) := coord in
    0 <= b < n/32 /\ 0 <= v < 4 /\ 0 <= l < 8 /\ index b v l = i.
Proof.
  intros I M. pose proof (Z.div_mod n 32 ltac:(lia)).
  pose proof (Z.div_mod i 32 ltac:(lia)).
  pose proof (Z.mod_pos_bound i 32 ltac:(lia)).
  pose proof (Z.div_mod (i mod 32) 8 ltac:(lia)).
  pose proof (Z.mod_pos_bound (i mod 32) 8 ltac:(lia)).
  exists (i/32, (i mod 32)/8, (i mod 32) mod 8). split.
  - unfold index. lia.
  - intros [[b v] l]. unfold index. intros Hc. f_equal; [f_equal|]; lia.
Qed.

(* step includes the four vector accumulators. No reordering or associativity is assumed. *)
Theorem same_reduction {A B : Type} (step : A -> nat -> A) (reduce : A -> B) zero n :
  n mod 32 = 0 ->
  reduce (fold_left step (seq 0 (Z.to_nat (Z.land n (-32) / 32))) zero) =
  reduce (fold_left step (seq 0 (Z.to_nat (n / 32))) zero).
Proof. intros M. now rewrite no_tail. Qed.

End FloatBlocks.

Module StaticInput.

Definition sync (dynamic converted internal : bool) := orb dynamic (orb converted internal).

(* A direct graph input has been published by its producer. A conversion or a queue needs synchronization. *)
Theorem synchronized {X Y : Type} (dot : X -> Z -> Y) before after rows t row dynamic converted internal :
  (converted = false -> internal = false -> before = after) ->
  0 < t -> 0 <= row < rows ->
  let wait := sync dynamic converted internal in
  (dynamic = true -> wait = true) /\
  (dynamic = false ->
    exists! worker, 0 <= worker < t /\
      DenseRows.split rows t worker <= row < DenseRows.split rows t (worker+1) /\
      dot (if wait then after else before) row = dot after row).
Proof.
  intros P T R wait. split.
  - intros D. unfold wait, sync. now rewrite D.
  - intros D. destruct (DenseRows.static_owner rows t row T R) as [w [[W O] U]].
    exists w. split.
    + split; [exact W|]. split; [exact O|].
      unfold wait, sync. rewrite D. destruct converted, internal; try reflexivity.
      now rewrite (P eq_refl eq_refl).
    + intros j [J [B _]]. apply U. now split.
Qed.

End StaticInput.

Module PackedTiles.

Definition size rows t :=
  if rows <=? 8*t then 8 else Z.land ((rows+4*t-1)/(4*t) + 15) (-16).

Lemma pad n : Z.land (n + 15) (-16) = (n+15)/16*16.
Proof.
  change (-16) with (Z.lnot (Z.ones 4)).
  rewrite <- Z.ldiff_land, Z.ldiff_ones_r, Z.shiftl_mul_pow2, Z.shiftr_div_pow2 by lia.
  reflexivity.
Qed.

Lemma shape rows t : 0 < t -> 0 < rows ->
  0 < size rows t /\ exists groups, size rows t = 8*groups.
Proof.
  intros T R. unfold size. destruct (rows <=? 8*t).
  - split; [lia|exists 1; lia].
  - rewrite pad. set (k := (rows+4*t-1)/(4*t)).
    assert (K : 1 <= k) by (unfold k; apply Z.div_le_lower_bound; nia).
    assert (Q : 1 <= (k+15)/16) by (apply Z.div_le_lower_bound; lia).
    split; [lia|exists (2*((k+15)/16)); lia].
Qed.

Theorem tiles_once rows t row :
  0 < t -> 0 <= row < rows ->
  exists! worker, SharedInput.valid t worker /\
    DenseRows.covers (size rows t) rows (SharedInput.ticket t worker) row.
Proof.
  intros T R. destruct (shape rows t T ltac:(lia)) as [S _].
  now apply DenseRows.dynamic_owner.
Qed.

Theorem whole_groups blocks t i :
  0 < t -> 0 < blocks -> 0 <= i -> size (8*blocks) t * i < 8*blocks ->
  let tile := size (8*blocks) t in
  (tile*i) mod 8 = 0 /\
  (Z.min tile (8*blocks - tile*i)) mod 8 = 0 /\
  0 < Z.min tile (8*blocks - tile*i) <= 8*blocks - tile*i.
Proof.
  intros T B I A tile. destruct (shape (8*blocks) t T ltac:(lia)) as [S [g G]].
  unfold tile. rewrite G in *. split.
  - replace (8*g*i) with (g*i*8) by ring. apply Z.mod_mul; lia.
  - split; [|lia]. destruct (Z.min_spec (8*g) (8*blocks-8*g*i)) as [[_ H]|[_ H]]; rewrite H.
    + rewrite Z.mul_comm. apply Z.mod_mul; lia.
    + replace (8*blocks-8*g*i) with ((blocks-g*i)*8) by ring. apply Z.mod_mul; lia.
Qed.

End PackedTiles.

Module IntegerLanes.

(* Four stripes add two signed Q4_0 pairs each before widening to 32 bits. *)
Theorem q4_0_pair_step count total x y a b :
  0 <= count < 8 -> -2048*count <= total <= 2048*count ->
  -128 <= x <= 127 -> -128 <= y <= 127 -> -8 <= a <= 7 -> -8 <= b <= 7 ->
  let p := Z.abs x * GroupedQ4.sign_byte x a + Z.abs y * GroupedQ4.sign_byte y b in
  p = x*a+y*b /\ -2048 <= p <= 2048 /\
  -2048*(count+1) <= total+p <= 2048*(count+1) /\ -32768 <= total+p <= 32767.
Proof.
  intros C T X Y A B p.
  destruct (GroupedQ4.signed_product x a X ltac:(lia)) as [_ [_ E]].
  destruct (GroupedQ4.signed_product y b Y ltac:(lia)) as [_ [_ F]].
  unfold p. rewrite E, F. nia.
Qed.

(* The Q8_0 sign adjustment requires an activation in [-127,127]. *)
Theorem q8_pair x y a b :
  -128 <= x <= 127 -> -128 <= y <= 127 -> -127 <= a <= 127 -> -127 <= b <= 127 ->
  let p := Z.abs x * GroupedQ4.sign_byte x a + Z.abs y * GroupedQ4.sign_byte y b in
  p = x*a + y*b /\ -32768 <= p <= 32767.
Proof.
  intros X Y A B p.
  destruct (GroupedQ4.signed_product x a X A) as [_ [_ E]].
  destruct (GroupedQ4.signed_product y b Y B) as [_ [_ F]].
  unfold p. rewrite E, F. nia.
Qed.

(* Q4_K accumulates eight unsigned nibble pairs before applying a six-bit scale. *)
Theorem q4_step count sum x y a b :
  0 <= count < 8 -> -3840*count <= sum <= 3840*count ->
  0 <= x <= 15 -> 0 <= y <= 15 -> -128 <= a <= 127 -> -128 <= b <= 127 ->
  -3840 <= x*a+y*b <= 3840 /\
  -3840*(count+1) <= sum+(x*a+y*b) <= 3840*(count+1) /\
  -32768 <= sum+(x*a+y*b) <= 32767.
Proof. nia. Qed.

Theorem q6_pair x y a b :
  0 <= x <= 63 -> 0 <= y <= 63 -> -128 <= a <= 127 -> -128 <= b <= 127 ->
  -16128 <= x*a+y*b <= 16128.
Proof. nia. Qed.

(* Eight scaled pairs per 32-bit lane, including the Q6_K zero point correction. *)
Theorem scaled_step count sum p q s t :
  0 <= count < 8 -> -8388608*count <= sum <= 8388608*count ->
  -32768 <= p <= 32767 -> -32768 <= q <= 32767 ->
  -128 <= s <= 127 -> -128 <= t <= 127 ->
  -8388608*(count+1) <= sum+(p*s+q*t) <= 8388608*(count+1) /\
  -2147483648 <= sum+(p*s+q*t) <= 2147483647.
Proof. nia. Qed.

Theorem q6_correction sum a b s t :
  -67108864 <= sum <= 67108864 -> -2048 <= a <= 2032 -> -2048 <= b <= 2032 ->
  -128 <= s <= 127 -> -128 <= t <= 127 ->
  -16777216 <= 32*(a*s+b*t) <= 16777216 /\
  -2147483648 <= sum-32*(a*s+b*t) <= 2147483647.
Proof. nia. Qed.

End IntegerLanes.

Module ExpertLayout.

(* One descriptor per observed expert projection shape. *)
Inductive shape := QwenGateUp | QwenDown4 | QwenDown6 | GLMGateUp | GLMDown.
Definition rows s := match s with
| QwenGateUp => 512 | GLMDown => 4096 | _ => 2048 end.
Definition inputs s := match s with
| QwenDown4 | QwenDown6 => 512 | GLMGateUp => 4096 | _ => 2048 end.
Definition bytes s := (inputs s / 256) * match s with QwenDown6 => 210 | _ => 144 end.
Definition half s := rows s / 2.
Definition pages s := match s with
| QwenDown6 => 105 | GLMGateUp | GLMDown => 576 | _ => 72 end.

Theorem layout s :
  rows s = 2*half s /\ half s mod 16 = 0 /\
  half s * bytes s = 4096 * pages s /\ pages s > 0.
Proof. destruct s; vm_compute; repeat split; reflexivity. Qed.

Theorem independent_halves s r : 0 <= r < rows s ->
  exists! side, 0 <= side < 2 /\ side*half s <= r < (side+1)*half s.
Proof.
  intros R. pose proof (proj1 (layout s)) as H.
  destruct (Z_lt_ge_dec r (half s)).
  - exists 0. split; [lia|intros x [X Y]; nia].
  - exists 1. split; [lia|intros x [X Y]; nia].
Qed.

(* The two arenas use disjoint page-aligned intervals. *)
Theorem pages_disjoint s e f base :
  0 <= e < f -> base mod 4096 = 0 ->
  (base+e*half s*bytes s) mod 4096 = 0 /\
  base + (e+1)*half s*bytes s <= base + f*half s*bytes s.
Proof.
  intros E B. destruct (layout s) as [_ [_ [S P]]].
  rewrite <- !Z.mul_assoc. rewrite S. split.
  - rewrite Z.add_mod by lia. rewrite B.
    replace (e*(4096*pages s)) with ((e*pages s)*4096) by ring.
    rewrite Z.mod_mul by lia. reflexivity.
  - nia.
Qed.

(* For two or more workers, each local rank maps to one global worker. *)
Theorem local_rank workers side rank :
  2 <= workers -> 0 <= side < 2 ->
  (0 <= rank < (workers + 1 - side) / 2 <-> 0 <= 2 * rank + side < workers).
Proof.
  intros W S.
  pose proof (Z.div_mod (workers + 1 - side) 2 ltac:(lia)).
  pose proof (Z.mod_pos_bound (workers + 1 - side) 2 ltac:(lia)).
  lia.
Qed.

Theorem half_index experts side expert :
  0 < experts -> 0 <= side < 2 -> 0 <= expert < experts ->
  let index := side * experts + expert in
  0 <= index < 2 * experts /\ index / experts = side /\ index mod experts = expert.
Proof.
  intros N S E index. unfold index.
  split; [nia|]. split.
  - symmetry. apply Z.div_unique with (r := expert); [left; lia|ring].
  - symmetry. apply Z.mod_unique with (q := side); [left; lia|ring].
Qed.

(* Q6_K decode assigns one team to each active slot. Each team starts at rotation zero. *)
Theorem team_owner threads slots slot groups row :
  0 < threads -> 0 < slots -> threads mod slots = 0 ->
  0 <= slot < slots -> 0 <= row < 16 * groups ->
  let workers := threads / slots in
  exists! i, 0 <= i < threads /\ i / workers = slot /\ Rotation.owns O groups workers (i mod workers) row.
Proof.
  intros T S D L R workers.
  assert (E : threads = slots * workers) by (unfold workers; pose proof (Z.div_mod threads slots ltac:(lia)); lia).
  assert (W : 0 < workers) by nia.
  destruct (Rotation.unique_owner O groups workers row W R) as [rank [H U]].
  assert (K : 0 <= rank < workers) by (unfold Rotation.owns in H; tauto).
  exists (slot * workers + rank). split.
  - split; [nia|]. split.
    + symmetry. apply Z.div_unique with (r := rank); [left; lia|ring].
    + replace ((slot * workers + rank) mod workers) with rank; [exact H|].
      apply Z.mod_unique with (q := slot); [left; lia|ring].
  - intros i [_ [Q A]]. specialize (U _ A).
    pose proof (Z.div_mod i workers ltac:(lia)). nia.
Qed.

End ExpertLayout.

Module PackedQ4K.

(* Each byte contributes its top two bits in positions 4 and 5. *)
Theorem compact_scale x : 0 <= x < 256 ->
  16 * (x / 64) = 16 * ((x / 4) / 16) /\ 0 <= (x / 4) / 16 < 4.
Proof.
  intros X. rewrite Z.div_div by lia. change (4 * 16) with 64.
  pose proof (Z.div_mod x 64 ltac:(lia)).
  pose proof (Z.mod_pos_bound x 64 ltac:(lia)). lia.
Qed.

(* h selects a 128-bit half. f selects the load and p the column within that half. *)
Definition old_column lane := 4 * (lane mod 2) + 2 * (lane / 4) + (lane / 2) mod 2.
Definition new_column lane := 4 * ((lane / 2) mod 2) + 2 * (lane / 4) + lane mod 2.

Theorem same_column f h p : 0 <= f < 2 -> 0 <= h < 2 -> 0 <= p < 2 ->
  let col := 4*f + 2*h + p in
  old_column (4*h + 2*p + f) = col /\ new_column (4*h + 2*f + p) = col.
Proof.
  intros F H P.
  assert (f = 0 \/ f = 1) as [-> | ->] by lia;
  assert (h = 0 \/ h = 1) as [-> | ->] by lia;
  assert (p = 0 \/ p = 1) as [-> | ->] by lia;
  split; reflexivity.
Qed.

Theorem interleave sb stripe c part byte high :
  0 <= sb < 4 -> 0 <= stripe < 4 -> 0 <= c < 8 ->
  0 <= part < 2 -> 0 <= byte < 4 -> 0 <= high < 2 ->
  let k := 8*stripe + 4*part + byte in
  let w := 256*sb + 64*stripe + 8*c + 4*part + byte in
  let q := 64*sb + 8*stripe + 4*part + 32*high + byte in
  0 <= w < 1024 /\ (w/8) mod 8 = c /\ 8*(w/64) + w mod 8 = 32*sb + k /\
  0 <= q < 256 /\ q = 32*(2*sb + high) + k.
Proof.
  intros S T C P B H k w q.
  assert (D : w/8 = 32*sb + 8*stripe + c).
  { symmetry. apply Z.div_unique with (r := 4*part + byte); unfold w; lia. }
  assert (E : w/64 = 4*sb + stripe).
  { symmetry. apply Z.div_unique with (r := 8*c + 4*part + byte); unfold w; lia. }
  pose proof (Z.div_mod w 8 ltac:(lia)).
  rewrite D, E. split; [unfold w; lia|]. split.
  - symmetry. apply Z.mod_unique with (q := 4*sb + stripe); lia.
  - unfold k, w, q in *. lia.
Qed.

Theorem min_pair s t : -2048 <= s <= 2032 -> -2048 <= t <= 2032 ->
  -4096 <= s+t <= 4064.
Proof. lia. Qed.

End PackedQ4K.

Module SignedQ8.

(* PSIGNB keeps the bit pattern 0x80 when negating -128. *)
Definition signed_byte x y :=
  if andb (x <? 0) (y =? -128) then -128 else GroupedQ4.sign_byte x y.

Theorem failure_set x y : -128 <= x <= 127 -> -128 <= y <= 127 ->
  (Z.abs x * signed_byte x y <> x*y <-> x < 0 /\ y = -128).
Proof.
  intros X Y. unfold signed_byte, GroupedQ4.sign_byte.
  destruct (x <? 0) eqn:S.
  - apply Z.ltb_lt in S. rewrite Z.abs_neq by lia.
    destruct (y =? -128) eqn:E.
    + apply Z.eqb_eq in E. cbn. nia.
    + apply Z.eqb_neq in E. cbn. nia.
  - apply Z.ltb_ge in S. rewrite Z.abs_eq by lia.
    destruct (x =? 0) eqn:E.
    + apply Z.eqb_eq in E. subst. cbn. lia.
    + cbn. lia.
Qed.

End SignedQ8.

Module PackedShifts.

(* Each field uses either the raw input or its shifted copy, then either accumulator. *)
Definition reachable early late pos := pos = early \/ pos = late \/ pos = early + late.
Definition covers early late :=
  reachable early late 2 /\ reachable early late 4 /\ reachable early late 6.

Theorem schedules a b late :
  covers a late /\ covers b late <->
  a = b /\ ((a = 4 /\ late = 2) \/ (a = 2 /\ late = 4)).
Proof. unfold covers, reachable. lia. Qed.

Theorem q2_pair x y u v factor :
  0 <= x <= 3 -> 0 <= y <= 3 -> -128 <= u <= 127 -> -128 <= v <= 127 ->
  1 <= factor <= 16 ->
  let p := x*u + y*v in
  -768 <= p <= 768 /\ -12288 <= factor*p <= 12288 /\
  (factor*x)*u + (factor*y)*v = factor*p.
Proof.
  intros X Y U V F p.
  assert (B : -768 <= p <= 768) by (unfold p; nia).
  split; [exact B|]. split; [nia|unfold p; ring].
Qed.

Theorem q2_step k total p q scale factor :
  0 <= k < 4 -> -23040*k <= total <= 23040*k ->
  -768 <= p <= 768 -> -768 <= q <= 768 -> 0 <= scale <= 15 -> 1 <= factor <= 16 ->
  let next := total + (p+q)*scale in
  -23040*(k+1) <= next <= 23040*(k+1) /\
  -1474560 <= factor*next <= 1474560 /\
  factor*total + (factor*p)*scale + (factor*q)*scale = factor*next.
Proof.
  intros K T P Q S F next.
  assert (B : -23040 <= (p+q)*scale <= 23040) by nia.
  assert (N : -92160 <= next <= 92160) by (unfold next; lia).
  split; [unfold next; lia|]. split; [nia|unfold next; ring].
Qed.

Theorem q2_restore direct delayed shift :
  -92160 <= direct <= 92160 -> -92160 <= delayed <= 92160 ->
  shift = 2 \/ shift = 4 ->
  let result := direct + Z.shiftr (delayed * 2^shift) shift in
  result = direct + delayed /\ -184320 <= result <= 184320.
Proof.
  intros D A S result. unfold result. rewrite Z.shiftr_div_pow2 by lia.
  rewrite Z.div_mul by (apply Z.pow_nonzero; lia). lia.
Qed.

(* Each loaded vector starts with an even tag and an odd tag. Neither is already one stream. *)
Theorem q4_two_streams (raw0 raw1 extra x y : Z -> Z) :
  raw0 0 = 0 -> raw0 1 = 1 -> raw1 0 = 4 -> raw1 1 = 5 ->
  (forall i, 0 <= i < 4 -> x i mod 2 = 0 /\ y i = x i + 1) ->
  (x = raw0 \/ x = raw1 \/ x = extra) -> (y = raw0 \/ y = raw1 \/ y = extra) -> False.
Proof.
  intros A B C D H X Y.
  pose proof (H 0 ltac:(lia)) as [E F]. pose proof (H 1 ltac:(lia)) as [G I].
  pose proof (Z.div_mod (x 0) 2 ltac:(lia)). pose proof (Z.div_mod (x 1) 2 ltac:(lia)).
  destruct X as [-> | [-> | ->]]; destruct Y as [-> | [-> | ->]]; lia.
Qed.

End PackedShifts.
