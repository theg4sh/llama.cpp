From Stdlib Require Import ZArith Lia List.
Import ListNotations.
Open Scope Z_scope.

Module Scratch.

(* A graph reuses one buffer. Concurrent workers inside one op need separate slices. *)
Fixpoint peak (sizes : list Z) :=
  match sizes with [] => 0 | s :: rest => Z.max s (peak rest) end.

Theorem covers sizes s : In s sizes -> s <= peak sizes.
Proof.
  induction sizes as [|x xs IH]; cbn; [tauto|].
  intros [<-|H]; [lia|specialize (IH H); lia].
Qed.

Theorem minimal sizes cap :
  0 <= cap -> (forall s, In s sizes -> s <= cap) -> peak sizes <= cap.
Proof.
  induction sizes as [|s xs IH]; cbn; intros H B; [lia|].
  apply Z.max_lub; [apply B; auto|apply IH; auto].
Qed.

Theorem shrink small large :
  Forall2 Z.le small large -> peak small <= peak large.
Proof. induction 1; cbn; lia. Qed.

(* Total routed slots bound every per-expert count, even with repeated IDs and -1 holes. *)
Definition eligible (forced : bool) rows := forced = true \/ 8 <= rows.
Definition routed (expert : Z) ids := filter (Z.eqb expert) ids.

Lemma routed_bound expert ids :
  Z.of_nat (length (routed expert ids)) <= Z.of_nat (length ids).
Proof.
  unfold routed. induction ids as [|i rest IH]; cbn; [lia|].
  destruct (Z.eqb expert i); simpl length; lia.
Qed.

Theorem tile_bound forced selected limit :
  selected <= limit -> eligible forced selected -> eligible forced limit.
Proof. unfold eligible; intuition lia. Qed.

Theorem routed_tile forced expert ids :
  eligible forced (Z.of_nat (length (routed expert ids))) ->
  eligible forced (Z.of_nat (length ids)).
Proof. apply tile_bound, routed_bound. Qed.

Definition row dk dv := dk + 2*dv.
Definition tile dk dv := 64*dk + 2*64*64 + 64*dv + 64*dv + 64*dk + dk.
Definition split dk dv heads := row dk dv + heads*(2+dv).
Definition reserve dk dv heads queries (can_split : bool) :=
  if can_split then split dk dv heads else if queries <? 64 then row dk dv else tile dk dv.

Theorem attention_bound dk dv heads queries can_split :
  0 < dk -> 0 < dv -> 0 < heads -> (can_split = true -> queries = 1) ->
  let cap := reserve dk dv heads queries can_split in
  row dk dv <= cap /\ (can_split = true -> split dk dv heads <= cap) /\
  (64 <= queries -> tile dk dv <= cap) /\ cap <= Z.max (tile dk dv) (split dk dv heads).
Proof.
  unfold reserve, split, tile, row. destruct can_split, (queries <? 64) eqn:E;
    [apply Z.ltb_lt in E|apply Z.ltb_ge in E|apply Z.ltb_lt in E|apply Z.ltb_ge in E];
    intros D V H C; cbn zeta; repeat split; try nia; try (intros; congruence).
  all: specialize (C eq_refl); lia.
Qed.

(* Each worker writes its own scratch followed by the heads for one KV chunk. *)
Definition stride dk dv heads pad := split dk dv heads + pad.
Definition slot dk dv heads pad worker head :=
  worker * stride dk dv heads pad + row dk dv + head*(2+dv).

Theorem slot_bounds dk dv heads pad worker head workers :
  0 < dk -> 0 < dv -> 0 < pad -> 0 <= worker < workers -> 0 <= head < heads ->
  let size := stride dk dv heads pad in
  let addr := slot dk dv heads pad worker head in
  worker * size + row dk dv <= addr /\ addr + 2 + dv <= (worker+1)*size - pad /\
  (worker+1)*size <= workers*size.
Proof.
  intros D V P W H size addr.
  assert (0 < size) by (unfold size, stride, split, row; nia).
  unfold addr, slot. fold size. split; [nia|]. split; [unfold size, stride, split; nia|nia].
Qed.

Theorem private_lines start finish base line x y :
  0 < line -> x < finish -> finish + line <= start -> start <= y ->
  (base+x)/line < (base+y)/line.
Proof.
  intros L X Sep Y.
  pose proof (Z.mod_pos_bound (base+x) line L).
  pose proof (Z.div_mod (base+x) line ltac:(lia)).
  pose proof (Z.mod_pos_bound (base+y) line L).
  pose proof (Z.div_mod (base+y) line ltac:(lia)). nia.
Qed.

(* Production uses head-major storage. A call emits its half-open interval of heads in order. *)
Definition per_head n := flat_map (fun h => seq h 1) (seq 0 n).
Theorem group_heads n : per_head n = seq 0 n.
Proof.
  unfold per_head. generalize (seq 0 n). intros l. induction l as [|a l IH]; [reflexivity|].
  change (a :: flat_map (fun h => seq h 1) l = a :: l). rewrite IH. reflexivity.
Qed.

Definition record width nth head worker := worker*width + head*(nth*width).

Theorem record_access dv nth heads h i :
  0 < dv -> 0 <= i < nth -> 0 <= h < heads ->
  let width := 2+dv in
  let addr := record width nth h i in
  addr = (h*nth+i)*width /\ 0 <= addr /\ addr + width <= heads*nth*width.
Proof.
  intros V W H width addr.
  assert (E : addr = (h*nth+i)*width) by (unfold addr, record; ring).
  rewrite E. assert (L : h*nth+i+1 <= heads*nth) by nia.
  assert (W0 : 0 < width) by (unfold width; lia).
  split; [reflexivity|]. split; [apply Z.mul_nonneg_nonneg; nia|].
  replace ((h*nth+i)*width + width) with ((h*nth+i+1)*width) by ring.
  apply Z.mul_le_mono_nonneg_r; lia.
Qed.

Theorem separate_records width nth h i h' i' :
  0 < width -> 0 <= i < nth -> 0 <= i' < nth ->
  (h < h' \/ (h = h' /\ i < i')) ->
  record width nth h i + width <= record width nth h' i'.
Proof.
  intros W I J L. assert (h*nth+i+1 <= h'*nth+i') by nia.
  unfold record. replace (i*width + h*(nth*width) + width) with ((h*nth+i+1)*width) by ring.
  replace (i'*width + h'*(nth*width)) with ((h'*nth+i')*width) by ring. apply Z.mul_le_mono_nonneg_r; lia.
Qed.

(* Fold an arbitrary reducer over active chunks. Unwritten chunks need no sentinel. *)
Section Reduction.
  Context {A B : Type} (combine : B -> A -> B) (initial : B).
  Variables width keys : Z.
  Definition active (c : Z) := c*width <? keys.
  Definition reduce (get : Z -> A) chunks :=
    fold_left combine (map get (filter active chunks)) initial.

  Theorem preserve_order chunks (old new : Z -> A) :
    (forall c, In c chunks -> c*width < keys -> old c = new c) ->
    reduce old chunks = reduce new chunks.
  Proof.
    intros H. unfold reduce. f_equal. apply map_ext_in. intros c C.
    apply filter_In in C as [I E]. apply H; auto. apply Z.ltb_lt; exact E.
  Qed.
End Reduction.

End Scratch.

Module Lifetime.

(* Name physical regions. A view and its base use the same name. Distinct slots may be live at once. *)
Inductive area :=
| File | Vocab | Weights | Pack | Input | Plan | Transfer | Arena | Workspace
| Mask | Act | Proj | Key (i pos : nat) | Val (i pos : nat) | State (i : nat) | Route | Expert
| Logits | Host | Sampler | Output | Saved (i : nat).
Definition equal : forall x y : area, {x = y} + {x <> y}.
Proof. decide equality; apply Nat.eq_dec. Defined.

Inductive cell := Free | Pending (version : nat) | Live (version readers : nat).
Inductive op := Start | Publish | Acquire | Finish | Retire.
Definition event := (area * op * nat)%type.
Definition memory := area -> cell.
Definition empty : memory := fun _ => Free.
Definition put (m : memory) k c : memory := fun j => if equal j k then c else m j.

Definition change c action v :=
  match action, c with
  | Start, Free => Some (Pending v)
  | Publish, Pending u => if Nat.eqb u v then Some (Live v 0) else None
  | Acquire, Live u n => if Nat.eqb u v then Some (Live v (S n)) else None
  | Finish, Live u (S n) => if Nat.eqb u v then Some (Live v n) else None
  | Retire, Live u O => if Nat.eqb u v then Some Free else None
  | _, _ => None
  end.

Definition step (m : memory) (e : event) :=
  let '(k, action, v) := e in option_map (put m k) (change (m k) action v).

Fixpoint run (m : memory) (events : list event) : option memory :=
  match events with
  | [] => Some m
  | e :: tail => match step m e with Some m' => run m' tail | None => None end
  end.

Theorem compose first last m :
  run m (first ++ last) = match run m first with Some m' => run m' last | None => None end.
Proof.
  revert m. induction first as [|e es IH]; intros m; cbn; auto.
  destruct (step m e); auto.
Qed.

Lemma update m k action v m' :
  step m (k, action, v) = Some m' ->
  change (m k) action v = Some (m' k) /\ forall j, j <> k -> m' j = m j.
Proof.
  unfold step. destruct (change (m k) action v); cbn; [|discriminate].
  intros E. inversion E; subst. unfold put. split.
  - destruct (equal k k); congruence.
  - intros j N. destruct (equal j k); congruence.
Qed.

Theorem initialized_read before after m k v final :
  run m (before ++ (k, Acquire, v) :: after) = Some final ->
  exists at_read n, run m before = Some at_read /\ at_read k = Live v n.
Proof.
  rewrite compose. destruct (run m before) as [s|]; [|discriminate].
  cbn [run]. unfold step. destruct (s k) as [|u|u n] eqn:C; cbn; try discriminate.
  destruct (Nat.eqb u v) eqn:E; [|discriminate].
  apply Nat.eqb_eq in E. subst. intros. exists s, n. auto.
Qed.

(* An outstanding read pins the version, even if unrelated operations run before completion. *)
Theorem pinned events k v n m m' :
  m k = Live v (S n) -> ~ In (k, Finish, v) events -> run m events = Some m' ->
  exists r, m' k = Live v (S r).
Proof.
  revert n m. induction events as [|[[j action] u] es IH]; intros n m C H R.
  - inversion R; subst. eauto.
  - cbn [run] in R. destruct (step m (j, action, u)) as [s|] eqn:E; [|discriminate].
    apply update in E as [D F]. simpl in H.
    destruct (equal k j) as [->|N].
    + rewrite C in D. destruct action; simpl in D; try discriminate;
        destruct (Nat.eqb v u) eqn:U; try discriminate;
        apply Nat.eqb_eq in U; subst; [|tauto].
      eapply (IH (S n) s); [congruence|tauto|assumption].
    + eapply (IH n s); [rewrite (F k N); auto|tauto|assumption].
Qed.

Definition make k v : list event := [(k, Start, v); (k, Publish, v)].
Definition use k v : list event := [(k, Acquire, v); (k, Finish, v)].
Definition drop k v : list event := [(k, Retire, v)].
Definition copy a b v : list event :=
  [(a, Acquire, v); (b, Start, v); (b, Publish, v); (a, Finish, v)].

(* The layer index separates persistent state. Transient regions are reused at last use. *)
Inductive layer := Attention (moe : bool) | Recurrence (moe : bool).
Definition indexed (ls : list layer) := combine (seq 0 (length ls)) ls.
Definition recurrent ls (f : nat -> list event) :=
  flat_map (fun '(i, kind) => match kind with Recurrence _ => f i | _ => [] end) (indexed ls).

Definition load (private : bool) ls :=
  make File 0 ++ copy File Vocab 0 ++
  (if private then copy File Weights 0 ++ drop File 0 else []) ++
  copy (if private then Weights else File) Pack 0 ++
  make Plan 0 ++ make Arena 0 ++ make Sampler 0 ++ recurrent ls (fun i => make (State i) 0).

Definition attend i history pos :=
  use Mask pos ++ make (Key i pos) pos ++ make (Val i pos) pos ++
  flat_map (fun j => use (Key i j) j ++ use (Val i j) j) (history ++ [pos]).
Definition recur i pos := use (State i) pos ++ drop (State i) pos ++ make (State i) (S pos).

Definition ffn (moe : bool) pos :=
  if moe then make Route pos ++ use Route pos ++ use Pack 0 ++ make Expert pos ++
              use Expert pos ++ drop Expert pos ++ drop Route pos
  else use Pack 0.

Definition block history pos (spec : nat * layer) :=
  let '(i, kind) := spec in
  use Arena 0 ++ make Workspace pos ++ use Act i ++ use Pack 0 ++ make Proj pos ++ use Proj pos ++
  (match kind with
   | Attention moe => attend i history pos ++ ffn moe pos
   | Recurrence moe => recur i pos ++ ffn moe pos
   end) ++
  drop Proj pos ++ drop Act i ++ make Act (S i) ++ drop Workspace pos.

(* A position represents one retained unit, a prompt block or one decoded token. *)
Definition evaluate ls history pos :=
  use Vocab 0 ++ make Input pos ++ use Plan 0 ++ copy Input Transfer pos ++ drop Input pos ++
  use Transfer pos ++ make Act 0 ++ make Mask pos ++ drop Transfer pos ++
  flat_map (block history pos) (indexed ls) ++ drop Mask pos ++
  use Act (length ls) ++ use Pack 0 ++ make Logits pos ++ drop Act (length ls) ++
  copy Logits Host pos ++ drop Logits pos ++ use Host pos ++ use Sampler 0 ++
  use Vocab 0 ++ make Output pos ++ drop Host pos ++ use Output pos ++ drop Output pos.

Definition discard ls pos :=
  flat_map (fun '(i, kind) =>
    match kind with
    | Attention _ => drop (Key i pos) pos ++ drop (Val i pos) pos
    | Recurrence _ => []
    end) (indexed ls).
Definition unload (private : bool) ls version :=
  recurrent ls (fun i => drop (State i) version) ++ drop Sampler 0 ++ drop Plan 0 ++ drop Arena 0 ++
  drop Pack 0 ++ drop Vocab 0 ++ drop (if private then Weights else File) 0.

(* Save, verify a draft, roll back and replay the same position, then release the context. *)
Definition session private ls :=
  load private ls ++ evaluate ls [] 0 ++ recurrent ls (fun i => copy (State i) (Saved i) 1) ++
  evaluate ls [0%nat] 1 ++ discard ls 1 ++
  recurrent ls (fun i => drop (State i) 2 ++ copy (Saved i) (State i) 1 ++ drop (Saved i) 1) ++
  evaluate ls [0%nat] 1 ++ discard ls 0 ++ discard ls 1 ++ unload private ls 2.

Definition accepted trace := match run empty trace with Some _ => true | None => false end.
(* Every region used by the trace must be released. The frame lemma covers untouched regions. *)
Definition drained events :=
  match run empty events with
  | None => false
  | Some m => forallb (fun '(k, _, _) => match m k with Free => true | _ => false end) events
  end.

Theorem untouched events m m' k :
  (forall a v, ~ In (k,a,v) events) -> run m events = Some m' -> m' k = m k.
Proof.
  revert m. induction events as [|[[j a] u] es IH]; intros m H R.
  - inversion R; auto.
  - cbn [run] in R. destruct (step m (j,a,u)) as [s|] eqn:E; [|discriminate].
    apply update in E as [_ F]. rewrite (IH s); [apply F| |exact R].
    + intros EQ. subst. apply (H a u). left. reflexivity.
    + intros b v I. apply (H b v). right. exact I.
Qed.

Theorem no_leak events :
  drained events = true -> exists m, run empty events = Some m /\ forall k, m k = Free.
Proof.
  unfold drained. destruct (run empty events) as [m|] eqn:R; [|discriminate].
  intros H. exists m. split; [reflexivity|]. intros k.
  destruct (existsb (fun '(j,_,_) => if equal j k then true else false) events) eqn:E.
  - apply existsb_exists in E as [[[j a] v] [I D]].
    apply forallb_forall with (x := (j,a,v)) in H; auto.
    destruct (equal j k); [subst|discriminate]. destruct (m k); congruence.
  - apply (untouched events empty m k); auto.
    intros a v I. assert (B : existsb (fun '(j,_,_) => if equal j k then true else false) events = true).
    { apply existsb_exists. exists (k,a,v). split; auto. destruct (equal k k); congruence. }
    congruence.
Qed.

Example mapped_draft : drained (session false [Recurrence true; Attention true; Attention false]) = true.
Proof. vm_compute. reflexivity. Qed.
Example private_dense : drained (session true [Attention false; Attention false]) = true.
Proof. vm_compute. reflexivity. Qed.
Example recurrent_only : drained (session true [Recurrence false]) = true.
Proof. vm_compute. reflexivity. Qed.
Example early_reuse : accepted (make Act 0 ++ [(Act, Acquire, 0%nat)] ++ drop Act 0 ++ make Act 1) = false.
Proof. vm_compute. reflexivity. Qed.
Example stale_state : accepted (load true [Attention true] ++ evaluate [Attention true] [0%nat] 1) = false.
Proof. vm_compute. reflexivity. Qed.
Example unsynchronized_copy : accepted ([(Host, Start, 0%nat)] ++ use Host 0) = false.
Proof. vm_compute. reflexivity. Qed.
End Lifetime.

Module Storage.

(* Half-open ranges apply to files, mapped buffers, packed rows, graph views and output slices. *)
Definition inside base size addr := base <= addr < base + size.
Definition fits capacity offset len := 0 <= offset /\ 0 <= len /\ offset + len <= capacity.

Theorem subview cap off len start size i :
  fits cap off len -> fits len start size -> 0 <= i < size ->
  inside off len (off+start+i) /\ 0 <= off+start+i < cap.
Proof. unfold inside, fits. lia. Qed.

Theorem reclaim_views base len offset size addr :
  fits len offset size -> inside (base+offset) size addr -> inside base len addr.
Proof. unfold inside, fits. lia. Qed.

Theorem transfer_row capacity first count row stride used i :
  fits capacity first count -> 0 <= row < count -> 0 <= i < used -> used <= stride ->
  let dst := (first+row)*stride+i in
  inside ((first+row)*stride) stride dst /\ 0 <= dst < capacity*stride.
Proof. unfold fits, inside. intros. cbn zeta. split; nia. Qed.

(* Logical positions are distinct from physical cell numbers. A rejected suffix loses its visibility. *)
Definition visible (belongs valid : bool) pos query prefix :=
  (belongs && valid && (pos <=? query) && (pos <? prefix))%bool.

Theorem retained valid member pos query old kept :
  kept <= old ->
  visible member valid pos query kept =
  (visible member valid pos query old && (pos <? kept))%bool.
Proof.
  unfold visible. intros L. destruct (pos <? kept) eqn:E.
  - apply Z.ltb_lt in E. rewrite (proj2 (Z.ltb_lt pos old) ltac:(lia)), !Bool.andb_true_r. reflexivity.
  - rewrite !Bool.andb_false_r. reflexivity.
Qed.

(* Each load covers complete compression blocks. The last row may stop before the next row stride. *)
Definition span rows stride bytes := (rows-1)*stride+bytes.
Theorem last_access rows stride bytes row offset :
  0 <= row < rows -> 0 <= offset < bytes -> bytes <= stride ->
  0 <= row*stride+offset < span rows stride bytes.
Proof. unfold span. nia. Qed.

Definition lines base bytes := (base+bytes-1)/64 - base/64 + 1.
Theorem boundary_shared base left right :
  0 < left -> 0 < right ->
  lines base left + lines (base+left) right - lines base (left+right) =
    if (base+left) mod 64 =? 0 then 0 else 1.
Proof.
  intros L R. unfold lines. replace (base+left+right) with (base+(left+right)) by ring.
  pose proof (Z.div_mod (base+left) 64 ltac:(lia)).
  pose proof (Z.div_mod (base+left-1) 64 ltac:(lia)).
  pose proof (Z.mod_pos_bound (base+left) 64 ltac:(lia)).
  pose proof (Z.mod_pos_bound (base+left-1) 64 ltac:(lia)).
  destruct ((base+left) mod 64 =? 0) eqn:E; [apply Z.eqb_eq in E|apply Z.eqb_neq in E]; lia.
Qed.

(* Count compulsory logical payload and streamed bytes separately from allocated capacity. *)
Record cost := { reads : Z; writes : Z; work : Z; syncs : Z }.
Definition serial a b :=
  {| reads := reads a + reads b; writes := writes a + writes b;
     work := Z.max (work a) (work b); syncs := syncs a + syncs b |}.
Definition transfer bytes := {| reads := bytes; writes := bytes; work := 0; syncs := 1 |}.
Definition dot weights input output scratch :=
  {| reads := weights + input; writes := output; work := scratch; syncs := 1 |}.
Definition attention q_heads kv_heads rows k v :=
  (kv_heads*rows*(k+v), q_heads*rows*(k+v)).

Theorem grouped_traffic q h n k v :
  0 < h <= q -> 0 <= n -> 0 <= k -> 0 <= v ->
  fst (attention q h n k v) <= snd (attention q h n k v).
Proof.
  intros. unfold attention. cbn.
  apply Z.mul_le_mono_nonneg_r; [lia|]. apply Z.mul_le_mono_nonneg_r; lia.
Qed.

Theorem copy_cost weights x y scratch bytes :
  let a := dot weights x y scratch in
  let b := serial a (transfer bytes) in
  reads b + writes b - (reads a + writes a) = 2*bytes /\ syncs b = syncs a + 1.
Proof. cbn [dot transfer serial reads writes syncs]. split; ring. Qed.

Theorem amortize bytes rows :
  0 <= bytes -> 1 <= rows -> bytes <= rows*bytes.
Proof. nia. Qed.

(* Replaying H singleton calls repeats the setup once per head. Row work is unchanged. *)
Theorem batch_setup heads chunks setup rows :
  1 <= heads -> 0 <= chunks -> 0 <= setup ->
  let old := chunks*heads*(setup+rows) in
  let new := chunks*(setup+heads*rows) in
  old-new = chunks*(heads-1)*setup /\ new <= old.
Proof.
  intros H C S old new. assert (E : old-new = chunks*(heads-1)*setup) by (unfold old, new; ring).
  assert (0 <= chunks*(heads-1)*setup) by (apply Z.mul_nonneg_nonneg; nia). lia.
Qed.

Example dense_decode :
  16 * (Scratch.reserve 128 128 12 1 false * 4 + 64) = 25600 /\
  16 * (Scratch.reserve 128 128 12 1 true * 4 + 64) = 125440.
Proof. vm_compute. auto. Qed.
Example routed_decode : 32 * (Scratch.reserve 256 256 16 1 false * 4 + 64) = 100352.
Proof. vm_compute. reflexivity. Qed.
End Storage.

Module Destination.

(* Dense GEMV and compact expert rows both store float. Other paths convert at writeback. *)
Definition width (f32 : bool) : Z := if f32 then 4 else 2.
Definition stores (candidate f32 : bool) :=
  if (candidate && f32)%bool then 4 else width f32.

Theorem typed_store candidate f32 count first rows :
  0 <= first -> 0 <= rows -> first + rows <= count ->
  let bytes := stores candidate f32 in
  bytes = width f32 /\ first*bytes + rows*bytes <= count*width f32.
Proof. unfold stores, width. destruct candidate, f32; cbn; intros; split; lia. Qed.

Theorem float_into_bf16 count :
  0 < count -> count*width false < count*4.
Proof. unfold width. lia. Qed.

End Destination.

Module LocalProjection.

(* Each worker visits the immutable routes in slot order. Only live slots rotate the row schedule. *)
Definition live (p : Z * Z) := negb (snd p =? -1).
Fixpoint visit (next : Z -> Z) (routes : list (Z*Z)) (rank : Z) :=
  match routes with
  | [] => []
  | p :: rest =>
      if live p then (p, rank) :: visit next rest (next rank)
      else visit next rest rank
  end.

Theorem compact_walk next routes rank :
  visit next routes rank = visit next (filter live routes) rank.
Proof.
  revert rank. induction routes as [|p rest IH]; intros rank; cbn; auto.
  destruct (live p) eqn:E; cbn; [rewrite E|]; now rewrite IH.
Qed.

Theorem stable_slots next routes rank :
  map fst (visit next routes rank) = filter live routes.
Proof.
  revert rank. induction routes as [|p rest IH]; intros rank; cbn; auto.
  destruct (live p); cbn; now rewrite IH.
Qed.

(* An inactive slot is zeroed only by worker zero. No active slice can write there. *)
Theorem skipped next routes rank slot :
  ~ In (slot, -1) (map fst (visit next routes rank)).
Proof.
  rewrite stable_slots. intro H. apply filter_In in H as [_ E]. discriminate.
Qed.

Section Convert.
Context {X A B : Type} (convert : X -> A) (product : A -> Z -> B).

Definition local (inputs : Z -> X) (p : (Z*Z)*Z) :=
  product (convert (inputs (fst (fst p)))) (snd p).
Definition shared (rows : Z -> A) (p : (Z*Z)*Z) :=
  product (rows (fst (fst p))) (snd p).

Theorem private_broadcast next routes rank x :
  map (local (fun _ => x)) (visit next routes rank) =
  map (shared (fun _ => convert x)) (visit next (filter live routes) rank).
Proof. rewrite compact_walk. reflexivity. Qed.

Theorem only_owner memory (worker other : Z) x :
  worker <> other ->
  let after := fun i => if i =? worker then convert x else memory i in
  after worker = convert x /\ after other = memory other.
Proof.
  intros N after. unfold after. rewrite Z.eqb_refl, (proj2 (Z.eqb_neq other worker) ltac:(congruence)). auto.
Qed.
End Convert.

(* One Q8_K block occupies 292 bytes and holds 256 converted values. *)
Theorem private_extent n block byte :
  0 < n <= 2048 -> 0 <= block < n / 256 -> 0 <= byte < 292 ->
  0 <= block*292 + byte < 8*292.
Proof.
  intros. assert (n / 256 <= 8) by (apply Z.div_le_upper_bound; lia). lia.
Qed.

End LocalProjection.

Module ExpertWindows.

(* On one NUMA node, g worker groups share 16 cores. Each slice holds 16*g rows. *)
Theorem owner g slot row :
  (g = 1 \/ g = 4 \/ g = 8) -> 0 <= slot < 8 -> 0 <= row < 256 ->
  let width := 16/g in
  let group := slot mod g in
  let lane := row / (16*g) in
  let worker := group*width + lane in
  0 <= worker < 16 /\ worker/width = group /\ worker mod width = lane /\
  group + g*(slot/g) = slot /\ 16*g*lane <= row < 16*g*(lane+1).
Proof.
  intros G S R width group lane worker.
  assert (W : 0 < width /\ width*g = 16) by (unfold width; destruct G as [E | [E | E]]; subst g; vm_compute; auto).
  assert (P : 0 < g) by lia.
  assert (H : 0 <= group < g) by (apply Z.mod_pos_bound; lia).
  assert (L : 0 <= lane < width).
  { unfold lane. split; [apply Z.div_pos | apply Z.div_lt_upper_bound]; nia. }
  assert (A : worker = width*group + lane) by (unfold worker; nia).
  split; [nia|]. split; [symmetry; apply (Z.div_unique _ _ _ lane); lia|].
  split; [symmetry; apply (Z.mod_unique _ _ group); lia|].
  split.
  - unfold group. pose proof (Z.div_mod slot g ltac:(lia)). lia.
  - unfold lane. pose proof (Z.div_mod row (16*g) ltac:(lia)).
    pose proof (Z.mod_pos_bound row (16*g) ltac:(lia)). nia.
Qed.

(* For four legacy blocks the 32-byte payload reads split four times per 16 reads. *)
Definition crosses (address : Z) := if (32 <? address mod 64) then 1 else 0.
Definition block (start : Z) :=
  crosses (start+16) + crosses (start+48) + crosses (start+80) + crosses (start+112).
Lemma shift start n : block (start+64*n) = block start.
Proof.
  unfold block, crosses.
  repeat match goal with
    | |- context[(start + 64*n + ?x) mod 64] =>
        replace (start+64*n+x) with (start+x+n*64) by ring;
        rewrite Z.mod_add by lia
    end. reflexivity.
Qed.

Definition cycle a := block a + block (a+144) + block (a+288) + block (a+432).
Theorem legacy_cycle q : cycle (32*q) = 4.
Proof.
  pose proof (Z.div_mod q 2 ltac:(lia)).
  replace (32*q) with (32*(q mod 2) + 64*(q/2)) by lia.
  unfold cycle. rewrite shift.
  repeat match goal with
    | |- context[block (?x + 64*?k + ?y)] =>
        replace (x+64*k+y) with (x+y+64*k) by ring; rewrite shift
    end.
  assert (q mod 2 = 0 \/ q mod 2 = 1) by (pose proof (Z.mod_pos_bound q 2 ltac:(lia)); lia).
  destruct H0 as [E | E]; rewrite E; reflexivity.
Qed.

End ExpertWindows.

Module DraftVerification.

(* One current token plus a short draft stays below both matrix dispatch thresholds. *)
Theorem short_batch draft :
  0 <= draft <= 2 -> 1 <= draft + 1 < 4 /\ draft + 1 < 8.
Proof. lia. Qed.

(* Argmax is stable when the leader beats every competitor by more than twice the per-logit error. *)
Theorem stable leader other batched rival error :
  -error <= batched - leader <= error -> -error <= rival - other <= error ->
  2*error < leader - other -> rival < batched.
Proof. lia. Qed.

Theorem can_flip :
  let serial := (29897476, 29725096) in
  let batch  := (29649679, 29955513) in
  fst serial > snd serial /\ fst batch < snd batch.
Proof. cbn. lia. Qed.

End DraftVerification.

Module NodeSlices.

Definition workers n parts side := Z.max 1 ((n + parts - 1 - side) / parts).
Definition owner n parts side rank := side mod (Z.min n parts) + rank * parts.

(* A small team visits every node by stepping through the sides with stride n. *)
Theorem small_team n parts side :
  0 < n < parts -> 0 <= side < parts ->
  workers n parts side = 1 /\
  0 <= owner n parts side 0 < n /\
  side = owner n parts side 0 + n * (side/n).
Proof.
  intros N S. unfold workers, owner. rewrite Z.min_l by lia.
  pose proof (Z.mod_pos_bound side n ltac:(lia)).
  pose proof (Z.div_mod side n ltac:(lia)).
  assert ((n+parts-1-side)/parts < 2) by (apply Z.div_lt_upper_bound; nia).
  lia.
Qed.

(* For a full team the inverse worker index determines both the side and its rank. *)
Theorem full_team n parts side rank :
  0 < parts <= n -> 0 <= side < parts -> 0 <= rank ->
  (rank < workers n parts side <-> owner n parts side rank < n) /\
  owner n parts side rank mod parts = side /\ owner n parts side rank / parts = rank.
Proof.
  intros N S R. unfold owner, workers.
  rewrite Z.min_r by lia. rewrite (Z.mod_small side) by lia.
  assert (W : 1 <= (n+parts-1-side)/parts) by (apply Z.div_le_lower_bound; nia).
  rewrite Z.max_r by lia. split.
  - pose proof (Z.div_mod (n+parts-1-side) parts ltac:(lia)).
    pose proof (Z.mod_pos_bound (n+parts-1-side) parts ltac:(lia)). split; intro; nia.
  - split.
    + symmetry. apply (Z.mod_unique _ _ rank); [lia|ring].
    + symmetry. apply (Z.div_unique _ _ _ side); [lia|ring].
Qed.

Definition index (width major minor : Z) := major * width + minor.
Lemma unpack width count major minor :
  0 <= major < count -> 0 <= minor < width ->
  let p := index width major minor in
  0 <= p < count * width /\ p / width = major /\ p mod width = minor.
Proof.
  intros A B p. unfold p, index. split; [nia|]. split.
  - symmetry. apply (Z.div_unique _ _ _ minor); [lia|ring].
  - symmetry. apply (Z.mod_unique _ _ major); [lia|ring].
Qed.

(* Reorder (expert, side, byte) to (side, expert, byte) without padding a single expert. *)
Theorem transposed parts experts stride side expert byte :
  0 <= side < parts -> 0 <= expert < experts -> 0 <= byte < stride ->
  let p := index stride (index experts side expert) byte in
  let src := index stride (index parts expert side) byte in
  0 <= p < parts * experts * stride /\ 0 <= src < experts * parts * stride /\
  p / stride / experts = side /\ p / stride mod experts = expert /\ p mod stride = byte.
Proof.
  intros S E B p src.
  destruct (unpack _ _ _ _ S E) as [P [Q R]].
  destruct (unpack _ _ _ _ E S) as [T _].
  destruct (unpack _ _ _ _ P B) as [D [L M]].
  destruct (unpack _ _ _ _ T B) as [A _].
  unfold p, src. rewrite L. auto 6.
Qed.

Theorem whole_pages parts pages size :
  0 < parts -> 0 <= pages -> size = parts * 4096 * pages ->
  size/parts = 4096*pages /\ (size/parts) mod 4096 = 0.
Proof.
  intros N P E. assert (H : size / parts = 4096*pages).
  { symmetry. apply (Z.div_unique _ _ _ 0); [lia|nia]. }
  rewrite H. split; [reflexivity|]. rewrite Z.mul_comm. now apply Z.mod_mul.
Qed.

End NodeSlices.

Module RowCallbacks.

Inductive Element := F32 | F16 | BF16 | I32.
Definition width t := match t with F16 | BF16 => 2 | _ => 4 end.
Definition rhs t := match t with BF16 => BF16 | _ => F32 end.

(* The last chunk writes exactly the remaining output elements. *)
Theorem tail t first block stop :
  0 <= first <= stop -> 0 < block ->
  let count := Z.min (first + block) stop - first in
  0 <= count <= block /\
  first * width t + count * width t = Z.min (first + block) stop * width t /\
  first * width t + count * width t <= stop * width t.
Proof. intros. destruct t; cbn; lia. Qed.

(* A half-precision weight row still uses a full-precision input. *)
Theorem operands t n i :
  t <> I32 -> 0 <= i < n ->
  let left := width t in let right := width (rhs t) in
  (i+1)*left <= n*left /\ (i+1)*right <= n*right /\
  (t = F16 -> right = 2*left).
Proof. intros. destruct t; cbn; intuition congruence || lia. Qed.

End RowCallbacks.

Module PackedRows.

(* Conversion takes an element count. Storage uses complete blocks. *)
Theorem extent blocks elements bytes i :
  0 < elements -> 0 < bytes -> 0 <= i < blocks ->
  let count := blocks * elements in
  bytes * count / elements = bytes * blocks /\
  0 <= i*bytes /\ (i+1)*bytes <= bytes*blocks /\
  (i+1)*elements*4 <= count*4.
Proof.
  intros E B I count. split.
  - unfold count. rewrite Z.mul_assoc. apply Z.div_mul. lia.
  - unfold count. nia.
Qed.

End PackedRows.

Module MiddleNodes.

(* The CPU-only peer of node 1 is 0. The peer of node 2 is 3. *)
Definition memory side := 1 + side.
Definition cpu_node side (peer : bool) := if peer then 3 * side else memory side.

Theorem same_half side peer :
  0 <= side < 2 ->
  1 <= memory side <= 2 /\ 0 <= cpu_node side peer < 4 /\
  cpu_node side peer / 2 = side /\
  (cpu_node side peer = memory side <-> peer = false).
Proof.
  intros S. unfold cpu_node, memory.
  assert (side = 0 \/ side = 1) by lia.
  destruct H as [-> | ->]; destruct peer; cbn; intuition (try lia; congruence).
Qed.

(* Interleave the allowed CPU lists by rank. Either list may end first. *)
Definition used a b rank := Z.min a rank + Z.min b rank.
Definition take a rank := if rank <? a then 1 else 0.

Lemma advance a rank :
  Z.min a (rank + 1) = Z.min a rank + take a rank.
Proof.
  unfold take. destruct (rank <? a) eqn:E.
  - apply Z.ltb_lt in E. lia.
  - apply Z.ltb_ge in E. lia.
Qed.

Theorem merge a b rank cap :
  0 < a -> 0 <= b -> a + b <= cap -> 0 <= rank ->
  used a b 0 = 0 /\ used a b (Z.max a b) = a + b /\
  used a b (rank+1) = used a b rank + take a rank + take b rank /\
  0 <= used a b rank /\ used a b (rank+1) <= cap.
Proof.
  intros. unfold used. split; [lia|]. split; [lia|]. split.
  - rewrite (advance a rank), (advance b rank). lia.
  - lia.
Qed.

End MiddleNodes.
