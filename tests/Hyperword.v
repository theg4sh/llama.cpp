(* Executable specification of the hyperword drafter on a bounded prompt
   window. Words are the unfoldings of immutable, interned DAG nodes. *)
From Coq Require Import List Arith Bool Lia.
Import ListNotations.

Inductive word :=
| Atom (id : nat)
| Join (left right : word).

Fixpoint spell (w : word) : list nat :=
  match w with
  | Atom id => [id]
  | Join a b => spell a ++ spell b
  end.

(* The iterative expansion stack visits a shared child once per edge.
   Its decreasing measure counts the nodes in the unfolded forest. *)
Fixpoint size (w : word) :=
  match w with
  | Atom _ => 1
  | Join a b => 1 + size a + size b
  end.

Fixpoint work (todo : list word) :=
  match todo with
  | [] => 0
  | w :: rest => size w + work rest
  end.

Fixpoint emit (fuel budget : nat) (todo : list word) : list nat :=
  match fuel, budget, todo with
  | S k, S n, Atom id :: rest => id :: emit k n rest
  | S k, S _, Join a b :: rest => emit k budget (a :: b :: rest)
  | _, _, _ => []
  end.

Theorem emit_exact fuel budget todo :
  work todo <= fuel ->
  emit fuel budget todo = firstn budget (flat_map spell todo).
Proof.
  revert budget todo. induction fuel as [|k IH]; intros budget todo H.
  - destruct todo as [|[id|a b] rest]; simpl in *; try lia.
    rewrite firstn_nil. reflexivity.
  - destruct budget as [|n]; [reflexivity|].
    destruct todo as [|[id|a b] rest]; [reflexivity| |].
    + simpl. f_equal. apply IH. simpl in H. lia.
    + cbn [emit]. rewrite IH by (simpl in *; lia).
      cbn [flat_map spell]. rewrite app_assoc. reflexivity.
Qed.

(* A compositional action has exactly the effect of the primitive steps. *)
Section Actions.
  Context {S : Type} (step : S -> nat -> S).
  Fixpoint act (w : word) (s : S) : S :=
    match w with
    | Atom id => step s id
    | Join a b => act b (act a s)
    end.

  Theorem act_exact w s : act w s = fold_left step (spell w) s.
  Proof.
    revert s. induction w; intros; simpl; auto.
    rewrite fold_left_app, IHw1, IHw2. reflexivity.
  Qed.
End Actions.

Fixpoint unpack (stack : list word) : list nat :=
  match stack with
  | [] => []
  | w :: rest => unpack rest ++ spell w
  end.

Definition eq_word (x y : word) : {x = y} + {x <> y}.
Proof. decide equality. apply Nat.eq_dec. Defined.

Section Mining.
  (* The two context tokens are supplied in reverse order. *)
  Variable key : list nat.
  Definition matches (xs : list nat) :=
    if list_eq_dec Nat.eq_dec (firstn 2 (rev xs)) key then true else false.

  Definition candidate (xs : list nat) (best : option word) :=
    match best with
    | None => True
    | Some w => exists p q, matches p = true /\ xs = (p ++ spell w) ++ q
    end.

  Definition width (best : option word) :=
    match best with None => 0 | Some w => length (spell w) end.

  (* The second occurrence of a pair enables a join. Each recursive call
     consumes one older stack entry. Prefer the latest equally long word. *)
  Fixpoint push (stack : list word) (w : word) (seen : list word) (best : option word)
      : list word * list word * option word :=
    match stack with
    | [] => ([w], seen, best)
    | a :: rest =>
        let pair := Join a w in
        if in_dec eq_word pair seen then
          let take := matches (unpack rest) && (width best <=? length (spell pair)) in
          push rest pair seen (if take then Some pair else best)
        else (w :: stack, pair :: seen, best)
    end.

  Lemma push_exact stack w seen best :
    let xs := unpack stack ++ spell w in
    candidate xs best ->
    let '(s, _, b) := push stack w seen best in
    unpack s = xs /\ candidate xs b.
  Proof.
    revert w best. induction stack as [|a rest IH]; intros w best; cbn [push unpack].
    - auto.
    - intros H. destruct (in_dec eq_word (Join a w) seen); [|auto].
      rewrite <- app_assoc in H |- *.
      apply IH. destruct (matches (unpack rest) && _) eqn:E; [|exact H].
      apply andb_true_iff in E as [M _].
      exists (unpack rest), []. rewrite app_nil_r. auto.
  Qed.

  Fixpoint scan (input : list nat) (stack seen : list word) (best : option word)
      : list word * option word :=
    match input with
    | [] => (stack, best)
    | id :: tail =>
        let '(s, d, b) := push stack (Atom id) seen best in
        scan tail s d b
    end.

  (* For each context key the dictionary retains its best word alongside the stack and rules. *)
  Definition extend (state : list word * list word * option word) (id : nat) :=
    let '(s, d, b) := state in push s (Atom id) d b.

  Theorem resume_exact prefix suffix stack seen best :
    let '(s, d, b) := fold_left extend prefix (stack, seen, best) in
    scan suffix s d b = scan (prefix ++ suffix) stack seen best.
  Proof.
    revert stack seen best. induction prefix as [|id tail IH]; intros stack seen best.
    - reflexivity.
    - cbn [fold_left extend app scan].
      destruct (push stack (Atom id) seen best) as [[s d] b]. apply IH.
  Qed.

  Lemma scan_exact input stack seen best :
    candidate (unpack stack) best ->
    let '(s, b) := scan input stack seen best in
    unpack s = unpack stack ++ input /\ candidate (unpack stack ++ input) b.
  Proof.
    revert stack seen best. induction input as [|id tail IH]; intros stack seen best H.
    - cbn [scan]. rewrite app_nil_r. auto.
    - assert (H' : candidate (unpack stack ++ [id]) best).
      { destruct best; [|exact I]. destruct H as (p & q & M & E).
        exists p, (q ++ [id]). rewrite E, app_assoc. auto. }
      pose proof (push_exact stack (Atom id) seen best H') as P.
      cbn [scan]. destruct (push stack (Atom id) seen best) as [[s d] b].
      destruct P as [E C]. rewrite <- E in C. specialize (IH s d b C).
      rewrite E, <- app_assoc in IH. exact IH.
  Qed.

  Theorem round_trip input :
    unpack (fst (scan input [] [] None)) = input.
  Proof.
    pose proof (scan_exact input [] [] None I) as H.
    destruct (scan input [] [] None). exact (proj1 H).
  Qed.

  Definition draft input limit :=
    match snd (scan input [] [] None) with
    | Some w => emit (size w) limit [w]
    | None => []
    end.

  Theorem draft_safe input limit :
    length (draft input limit) <= limit /\
    (draft input limit = [] \/
     exists p q, matches p = true /\ input = (p ++ draft input limit) ++ q).
  Proof.
    pose proof (scan_exact input [] [] None I) as H.
    unfold draft. destruct (scan input [] [] None) as [s [w|]]; cbn [snd].
    - rewrite emit_exact by (simpl; lia). cbn [flat_map]. rewrite app_nil_r.
      split; [apply firstn_le_length|]. right.
      destruct H as [_ (p & q & M & E)].
      exists p, (skipn limit (spell w) ++ q). split; [exact M|].
      rewrite app_assoc, <- (app_assoc p), firstn_skipn. exact E.
    - split; [apply Nat.le_0_l|auto].
  Qed.
End Mining.

(* All context keys share one stack and one set of pairs. *)
Lemma push_same_rules key key' stack w seen b b' :
  fst (push key stack w seen b) = fst (push key' stack w seen b').
Proof.
  revert w b b'. induction stack as [|a rest IH]; intros w b b'; cbn [push].
  - reflexivity.
  - destruct (in_dec eq_word (Join a w) seen); [apply IH|reflexivity].
Qed.

(* Target verification. A state can contain the entire accepted history.
   The target returns its next token and its successor state. *)
Section Verification.
  Context {S : Type} (target : S -> nat * S) (eog : nat -> bool).

  Fixpoint serial (n : nat) (s : S) : list nat :=
    match n with
    | 0 => []
    | Datatypes.S k => fst (target s) :: serial k (snd (target s))
    end.

  Fixpoint verify (proposal : list nat) (s : S) : list nat :=
    let '(t, next) := target s in
    match proposal with
    | [] => [t]
    | x :: tail =>
        if (x =? t) && negb (eog t && negb (length tail =? 0))
        then t :: verify tail next
        else [t]
    end.

  Theorem verify_exact proposal s :
    let out := verify proposal s in
    out <> [] /\ length out <= Datatypes.S (length proposal) /\
    out = serial (length out) s.
  Proof.
    revert s. induction proposal as [|x tail IH]; intros s; cbn [verify];
      destruct (target s) as [t next] eqn:E.
    - simpl. rewrite E. split; [discriminate|]. split; [apply Nat.le_refl|reflexivity].
    - destruct ((x =? t) && _) eqn:M; simpl; rewrite E; simpl.
      + destruct (IH next) as [_ [Hlen Heq]]. split; [discriminate|].
        split; [apply le_n_S; exact Hlen|f_equal; exact Heq].
      + split; [discriminate|]. split; [apply le_n_S, Nat.le_0_l|reflexivity].
  Qed.
End Verification.

Print Assumptions emit_exact.
Print Assumptions act_exact.
Print Assumptions push_same_rules.
Print Assumptions resume_exact.
Print Assumptions round_trip.
Print Assumptions draft_safe.
Print Assumptions verify_exact.

(* A terminal word names an earlier equal span. Back references may overlap. *)
Module Packed.
Inductive item := Literal (t : nat) | Back (distance width : nat).

Fixpoint copy (out : list nat) d n :=
  match n with
  | 0 => out
  | S k => copy (out ++ [nth (length out - d) out 0]) d k
  end.

Definition expand out w :=
  match w with
  | Literal t => out ++ [t]
  | Back d n => copy out d n
  end.

Lemma next_prefix (xs : list nat) p :
  p < length xs -> firstn (S p) xs = firstn p xs ++ [nth p xs 0].
Proof.
  revert p. induction xs as [|x xs IH]; intros [|p] H; simpl in *; try lia; auto.
  rewrite IH by lia. reflexivity.
Qed.

Lemma earlier (xs : list nat) p i :
  i < p -> nth i (firstn p xs) 0 = nth i xs 0.
Proof.
  revert p i. induction xs as [|x xs IH]; intros [|p] [|i] H; simpl in *; try lia; auto.
  apply IH. lia.
Qed.

Lemma back_exact (xs : list nat) n p d :
  0 < d <= p -> p + n <= length xs ->
  (forall i, p <= i < p + n -> nth (i - d) xs 0 = nth i xs 0) ->
  copy (firstn p xs) d n = firstn (p + n) xs.
Proof.
  revert p. induction n as [|n IH]; intros p D B E.
  - rewrite Nat.add_0_r. reflexivity.
  - cbn [copy]. rewrite firstn_length, Nat.min_l by lia.
    rewrite earlier by lia. rewrite E by lia. rewrite <- next_prefix by lia.
    replace (p + S n) with (S p + n) by lia.
    apply IH; try lia. intros i H. apply E. lia.
Qed.

Inductive encoded (xs : list nat) : list item -> nat -> Prop :=
| empty : encoded xs [] 0
| atom ws p :
    encoded xs ws p -> p < length xs ->
    encoded xs (ws ++ [Literal (nth p xs 0)]) (S p)
| join ws p d n :
    encoded xs ws p -> 0 < d <= p -> 2 <= n -> p + n <= length xs ->
    (forall i, p <= i < p + n -> nth (i - d) xs 0 = nth i xs 0) ->
    encoded xs (ws ++ [Back d n]) (p + n).

Theorem prefix_exact xs ws p :
  encoded xs ws p -> fold_left expand ws [] = firstn p xs /\ length ws <= p.
Proof.
  intro H. induction H as [|ws p H [IH L] B|ws p d n H [IH L] D N B E].
  - simpl. auto.
  - rewrite fold_left_app, IH, app_length. simpl. split; [symmetry; apply next_prefix; assumption|lia].
  - rewrite fold_left_app, IH, app_length. simpl. split; [apply back_exact; assumption|lia].
Qed.

Theorem prompt_exact xs ws :
  encoded xs ws (length xs) ->
  fold_left expand ws [] = xs /\ length ws <= length xs.
Proof.
  intro H. apply prefix_exact in H. rewrite firstn_all in H. exact H.
Qed.

(* Each newly interned pair ends at the current token. A later hit therefore has an earlier source. *)
Definition occurs w xs := exists p q, xs = (p ++ spell w) ++ q.

Definition backed prefix w :=
  match w with
  | Atom _ => True
  | Join _ _ => exists p q, prefix ++ spell w = (p ++ spell w) ++ q /\ q <> []
  end.

Fixpoint valid stack :=
  match stack with
  | [] => True
  | w :: rest => valid rest /\ backed (unpack rest) w
  end.

Definition dictionary xs seen := forall w, In w seen -> occurs w xs.

Lemma extend xs seen x : dictionary xs seen -> dictionary (xs ++ [x]) seen.
Proof.
  intros D w W. destruct (D w W) as [p [q H]].
  exists p, (q ++ [x]). rewrite H, app_assoc. reflexivity.
Qed.

Lemma push_backed key seen prior x stack w best :
  valid stack -> backed (unpack stack) w -> unpack stack ++ spell w = prior ++ [x] ->
  dictionary prior seen ->
  let '(s, d, _) := push key stack w seen best in
  unpack s = prior ++ [x] /\ valid s /\ dictionary (prior ++ [x]) d.
Proof.
  revert w best. induction stack as [|a rest IH]; intros w best V B E D; cbn [push].
  - split; [exact E|]. split; [exact (conj V B)|now apply extend].
  - destruct (in_dec eq_word (Join a w) seen) as [H|H].
    + cbn [unpack] in E. rewrite <- app_assoc in E. apply IH.
      * exact (proj1 V).
      * destruct (D _ H) as [p [q F]]. exists p, (q ++ [x]).
        split; [cbn [spell] in *; rewrite E, F; repeat rewrite app_assoc; reflexivity|].
        intro A. apply (f_equal (@length nat)) in A. rewrite app_length in A. simpl in A. lia.
      * exact E.
      * exact D.
    + split; [exact E|]. split; [exact (conj V B)|].
      intros v [H'|H']; [subst v|exact (extend prior seen x D v H')].
      exists (unpack rest), []. rewrite app_nil_r. cbn [spell unpack] in *.
      rewrite app_assoc. symmetry. exact E.
Qed.

Lemma scan_backed key input stack seen best :
  valid stack -> dictionary (unpack stack) seen ->
  valid (fst (scan key input stack seen best)).
Proof.
  revert stack seen best. induction input as [|x tail IH]; intros stack seen best V D.
  - exact V.
  - pose proof (push_backed key seen (unpack stack) x stack (Atom x) best V I eq_refl D) as H.
    cbn [scan]. destruct (push key stack (Atom x) seen best) as [[s d] b].
    destruct H as [E [V' D']]. apply IH; [exact V'|rewrite E; exact D'].
Qed.

Lemma copy_earlier (prefix w p q : list nat) :
  prefix ++ w = (p ++ w) ++ q -> q <> [] ->
  copy prefix (length q) (length w) = prefix ++ w.
Proof.
  intros E Q.
  pose proof (f_equal (@length nat) E) as L. repeat rewrite app_length in L.
  assert (P : 0 < length q) by (destruct q; simpl; [contradiction|lia]).
  pose proof (back_exact (prefix ++ w) (length w) (length prefix) (length q)) as C.
  rewrite firstn_app, firstn_all, Nat.sub_diag, firstn_O, app_nil_r in C.
  replace (length prefix + length w) with (length (prefix ++ w)) in C by apply app_length.
  rewrite firstn_all in C. apply C; try lia.
  intros i R. rewrite app_length in R. rewrite E at 1.
  rewrite app_nth1 by (rewrite app_length; lia).
  rewrite app_nth2 by lia. rewrite app_nth2 by lia. f_equal. lia.
Qed.

Theorem scan_replay key input :
  let stack := fst (scan key input [] [] None) in
  exists ws, length ws = length stack /\ fold_left expand ws [] = input.
Proof.
  assert (A : forall stack, valid stack ->
    exists ws, length ws = length stack /\ fold_left expand ws [] = unpack stack).
  { induction stack as [|w rest IH].
    - intro. exists []. auto.
    - intros [V B]. destruct (IH V) as [ws [L E]]. destruct w as [t|a b].
      + exists (ws ++ [Literal t]). rewrite fold_left_app, E, app_length. simpl. split; [lia|reflexivity].
      + destruct B as [p [q [F Q]]].
        exists (ws ++ [Back (length q) (length (spell (Join a b)))]).
        rewrite fold_left_app, E, app_length. split; [simpl; lia|].
        cbn [fold_left expand unpack]. exact (copy_earlier _ _ p q F Q). }
  specialize (A _ (scan_backed key input [] [] None I (fun _ H => False_rect _ H))).
  rewrite round_trip in A. exact A.
Qed.
End Packed.
Print Assumptions Packed.prompt_exact.
Print Assumptions Packed.scan_replay.

Module Consensus.

Definition prefix (p xs : list nat) := exists rest, xs = p ++ rest.

Fixpoint agree (budget : nat) (xs ys : list nat) : list nat :=
  match budget, xs, ys with
  | S k, x :: xt, y :: yt => if x =? y then x :: agree k xt yt else []
  | _, _, _ => []
  end.

Lemma empty xs : prefix [] xs.
Proof. exists xs. reflexivity. Qed.

Theorem safe k xs ys :
  length (agree k xs ys) <= k /\ prefix (agree k xs ys) xs /\ prefix (agree k xs ys) ys.
Proof.
  revert xs ys. induction k as [|k IH]; intros xs ys.
  - cbn [agree]. split; [apply Nat.le_refl|split; apply empty].
  - destruct xs as [|x xt], ys as [|y yt]; cbn [agree]; try (repeat split; [apply Nat.le_0_l|apply empty|apply empty]).
    destruct (x =? y) eqn:E.
    + apply Nat.eqb_eq in E. subst y.
      destruct (IH xt yt) as [H [ [u Hu] [v Hv] ]].
      split; [apply le_n_S; exact H|]. split.
      * exists u. simpl. f_equal. exact Hu.
      * exists v. simpl. f_equal. exact Hv.
    + repeat split; [apply Nat.le_0_l|apply empty|apply empty].
Qed.

Theorem longest k xs ys p :
  length p <= k -> prefix p xs -> prefix p ys -> prefix p (agree k xs ys).
Proof.
  revert k xs ys. induction p as [|x p IH]; intros k xs ys H [u Hu] [v Hv].
  - apply empty.
  - destruct k; [simpl in H; lia|]. subst xs ys.
    cbn [app agree]. rewrite Nat.eqb_refl.
    destruct (IH k (p ++ u) (p ++ v)) as [w Hw].
    + simpl in H. lia.
    + exists u. reflexivity.
    + exists v. reflexivity.
    + exists w. simpl. f_equal. exact Hw.
Qed.

End Consensus.

Print Assumptions Consensus.safe.
Print Assumptions Consensus.longest.

Module Fields.

(* Candidates are current values at offsets matching both older values. *)
Definition resolve (xs : list nat) : option nat :=
  match xs with
  | [] => None
  | x :: tail => if forallb (Nat.eqb x) tail then Some x else None
  end.

Theorem unique xs v :
  resolve xs = Some v <-> In v xs /\ (forall y, In y xs -> y = v).
Proof.
  destruct xs as [|x tail].
  - simpl. split; [discriminate | tauto].
  - unfold resolve. split.
    + destruct (forallb (Nat.eqb x) tail) eqn:E; [| discriminate].
      intros H. inversion H; subst. split; [left; reflexivity |].
      intros y [H1|H1]; [symmetry; exact H1|].
      rewrite forallb_forall in E. specialize (E y H1).
      symmetry. now apply Nat.eqb_eq.
    + intros [_ H]. assert (x = v) by (apply H; left; reflexivity). subst x.
      assert (forallb (Nat.eqb v) tail = true) as E.
      { rewrite forallb_forall. intros y Hy. apply Nat.eqb_eq. symmetry. apply H. right. exact Hy. }
      now rewrite E.
Qed.

Definition extend (budget : nat) (prior proposal : list nat) :=
  if (length prior <? length proposal) && (length proposal <=? budget) &&
     (if list_eq_dec Nat.eq_dec prior (firstn (length prior) proposal) then true else false)
  then proposal else prior.

Theorem preserves budget prior proposal :
  length prior <= budget ->
  length (extend budget prior proposal) <= budget /\ Consensus.prefix prior (extend budget prior proposal).
Proof.
  intros H. unfold extend.
  destruct (list_eq_dec Nat.eq_dec prior (firstn (length prior) proposal)) as [E|E].
  - rewrite Bool.andb_true_r. destruct ((length prior <? length proposal) && (length proposal <=? budget)) eqn:B.
    + apply Bool.andb_true_iff in B as [_ B]. apply Nat.leb_le in B.
      split; [exact B|]. exists (skipn (length prior) proposal). rewrite E at 1.
      symmetry. apply firstn_skipn.
    + split; [exact H|]. exists []. now rewrite app_nil_r.
  - rewrite Bool.andb_false_r. split; [exact H|]. exists []. now rewrite app_nil_r.
Qed.

(* For a fixed target continuation, an extension keeps every token that would have matched. *)
Theorem accepted_prefix budget prior proposal target :
  length prior <= budget ->
  Consensus.prefix (Consensus.agree budget prior target)
                   (Consensus.agree budget (extend budget prior proposal) target).
Proof.
  intros bound.
  destruct (Consensus.safe budget prior target) as [Hlen [[rest Hprior] Htarget]].
  destruct (preserves budget prior proposal bound) as [_ [extra Hext]].
  apply Consensus.longest; [exact Hlen| |exact Htarget].
  exists (rest ++ extra). rewrite Hext, app_assoc. now rewrite <- Hprior.
Qed.

End Fields.

Print Assumptions Fields.unique.
Print Assumptions Fields.preserves.
Print Assumptions Fields.accepted_prefix.

(* A source is a start position and its matching suffix length. *)
Module Ranking.

Definition source := (nat * nat)%type.
Definition score (x : source) := snd x.
Definition ranking := (source * source)%type.

Definition insert (r : ranking) (x : source) :=
  if score (fst r) <? score x then (x, fst r)
  else if score (snd r) <? score x then (fst r, x)
  else r.

Definition valid (xs : list source) (r : ranking) :=
  score (snd r) <= score (fst r) /\
  (0 < score (fst r) -> In (fst r) xs) /\
  (forall y, In y xs -> y = fst r \/ score y <= score (snd r)).

Lemma insert_valid xs r x :
  valid xs r -> valid (xs ++ [x]) (insert r x).
Proof.
  intros [H [Hin Hu]]. unfold insert.
  destruct (score (fst r) <? score x) eqn:E.
  - apply Nat.ltb_lt in E. unfold valid. cbn [fst snd].
    split; [lia |]. split.
    + intros _. apply in_or_app. right. now left.
    + intros y Hy. apply in_app_or in Hy. destruct Hy as [Hy | [<- | []]].
      * destruct (Hu y Hy) as [-> | Hs]; right; lia.
      * now left.
  - apply Nat.ltb_ge in E. destruct (score (snd r) <? score x) eqn:F.
    + apply Nat.ltb_lt in F. unfold valid. cbn [fst snd]. split; [lia |]. split.
      * intros Hs. apply in_or_app. left. now apply Hin.
      * intros y Hy. apply in_app_or in Hy. destruct Hy as [Hy | [<- | []]].
        -- destruct (Hu y Hy) as [-> | Hs]; [now left | right; lia].
        -- right. lia.
    + apply Nat.ltb_ge in F. split; [exact H |]. split.
      * intros Hs. apply in_or_app. left. now apply Hin.
      * intros y Hy. apply in_app_or in Hy. destruct Hy as [Hy | [<- | []]].
        -- now apply Hu.
        -- now right.
Qed.

Lemma scan_valid xs ys r :
  valid xs r -> valid (xs ++ ys) (fold_left insert ys r).
Proof.
  revert xs r. induction ys as [|y ys IH]; intros xs r H.
  - now rewrite app_nil_r.
  - change (valid (xs ++ [y] ++ ys) (fold_left insert ys (insert r y))).
    rewrite app_assoc. apply IH. now apply insert_valid.
Qed.

Definition rank (xs : list source) := fold_left insert xs ((0,0),(0,0)).

Theorem winner xs margin :
  0 < margin ->
  score (snd (rank xs)) + margin <= score (fst (rank xs)) ->
  In (fst (rank xs)) xs /\
  (forall y, In y xs -> y <> fst (rank xs) -> score y + margin <= score (fst (rank xs))).
Proof.
  assert (Hv : valid xs (rank xs)).
  { apply (scan_valid [] xs ((0,0),(0,0))). unfold valid, score. simpl. intuition lia. }
  destruct Hv as [H [Hin Hu]]. intros Hm Hs. split.
  - apply Hin. lia.
  - intros y Hy Hy'. destruct (Hu y Hy) as [He | Hl]; [contradiction | lia].
Qed.

Definition evidence (ids : list nat) (sample pos : nat) :=
  (pos, length (Consensus.agree 32 (rev (firstn pos ids)) (sample :: rev ids))).

Definition fragment (ids : list nat) last := firstn 12 (skipn (last - 12) ids).

Definition aligned (ids : list nat) cap (x : source) :=
  let left := fst x - score x in
  let right := length ids + 1 - score x in
  (fst x + cap + 15 <=? right) &&
    existsb (fun a =>
      (a + 12 <=? left) && existsb (fun b =>
        if list_eq_dec Nat.eq_dec (fragment ids (left - a)) (fragment ids (right - b))
        then true else false) [1;2;3]) [1;2;3].

Lemma support ids cap pos s :
  aligned ids cap (pos,s) = true ->
  exists a b,
    1 <= a <= 3 /\ 1 <= b <= 3 /\ s + a + 12 <= pos /\
    pos + cap + s + b + 12 <= length ids + 1 /\
    length (fragment ids (pos - s - a)) = 12 /\
    fragment ids (pos - s - a) = fragment ids (length ids + 1 - s - b).
Proof.
  unfold aligned, score. cbv zeta. cbn [fst snd].
  rewrite Bool.andb_true_iff. intros [Hright H].
  apply Nat.leb_le in Hright. apply existsb_exists in H as [a [Ha H]].
  apply Bool.andb_true_iff in H as [Hleft H]. apply Nat.leb_le in Hleft.
  apply existsb_exists in H as [b [Hb H]].
  destruct (list_eq_dec Nat.eq_dec (fragment ids (pos - s - a)) (fragment ids (length ids + 1 - s - b))) as [E | E]; [|discriminate].
  exists a, b. simpl in Ha, Hb. repeat split; try lia; try exact E.
  unfold fragment. rewrite firstn_length, skipn_length. lia.
Qed.

Definition lead x := if 16 <=? score x then 4 else 2.

Definition select ids cap (xs : list source) :=
  let '(best, second) := rank xs in
  if ((16 <=? score best) || ((4 <=? score best) && aligned ids cap best)) &&
     (score second + lead best <=? score best) then Some best else None.

Theorem qualified ids cap xs best :
  select ids cap xs = Some best ->
  In best xs /\ (16 <= score best \/ (4 <= score best /\ aligned ids cap best = true)) /\
  (forall y, In y xs -> y <> best -> score y + lead best <= score best).
Proof.
  unfold select. destruct (rank xs) as [a b] eqn:E.
  destruct (((16 <=? score a) || ((4 <=? score a) && aligned ids cap a)) &&
            (score b + lead a <=? score a)) eqn:B; [|discriminate].
  apply Bool.andb_true_iff in B as [H G]. apply Nat.leb_le in G.
  intros He. inversion He; subst best.
  assert (positive : 0 < lead a) by (unfold lead; destruct (16 <=? score a); lia).
  pose proof (winner xs _ positive) as W. rewrite E in W. cbn [fst snd] in W.
  destruct (W G) as [Hin Hgap]. split; [exact Hin|]. split; [|exact Hgap].
  now rewrite Bool.orb_true_iff, Bool.andb_true_iff, !Nat.leb_le in H.
Qed.

Definition draft ids sample positions n_prompt cap budget prior :=
  let xs := map (evidence ids sample) positions in
  let next := match select ids cap xs with
              | Some (pos, _) => if pos + cap <=? n_prompt then firstn budget (skipn pos ids) else []
              | None => []
              end in
  Fields.extend budget prior next.

Theorem safe ids sample positions n_prompt cap budget prior target :
  length prior <= budget ->
  let d := draft ids sample positions n_prompt cap budget prior in
  length d <= budget /\ Consensus.prefix prior d /\
    Consensus.prefix (Consensus.agree budget prior target) (Consensus.agree budget d target).
Proof.
  intros H. unfold draft. cbv zeta.
  split; [apply Fields.preserves; exact H |].
  split; [apply Fields.preserves | apply Fields.accepted_prefix]; exact H.
Qed.

Theorem fills ids sample positions n_prompt cap budget prior pos s :
  n_prompt <= length ids -> budget <= cap -> pos + cap <= n_prompt ->
  select ids cap (map (evidence ids sample) positions) = Some (pos,s) ->
  length prior < budget ->
  prior = firstn (length prior) (skipn pos ids) ->
  let d := draft ids sample positions n_prompt cap budget prior in
  d = firstn budget (skipn pos ids) /\ length d = budget.
Proof.
  intros bound limit eligible choice shorter matches.
  assert (size : length (firstn budget (skipn pos ids)) = budget).
  { rewrite firstn_length, skipn_length. lia. }
  unfold draft. rewrite choice, (proj2 (Nat.leb_le _ _) eligible). cbv zeta. unfold Fields.extend.
  rewrite size, Nat.leb_refl, (proj2 (Nat.ltb_lt _ _) shorter).
  rewrite firstn_firstn, Nat.min_l by lia.
  destruct (list_eq_dec Nat.eq_dec prior (firstn (length prior) (skipn pos ids))).
  - split; [reflexivity | exact size].
  - contradiction.
Qed.

(* A changed draft comes from a warm source with the claimed suffix. *)
Theorem origin ids sample positions n_prompt cap budget prior :
  n_prompt <= length ids -> budget <= cap ->
  let d := draft ids sample positions n_prompt cap budget prior in
  d <> prior ->
  exists pos suffix,
    In pos positions /\ pos + cap <= n_prompt /\
    select ids cap (map (evidence ids sample) positions) = Some (pos, length suffix) /\
    length suffix <= 32 /\
    (exists before, firstn pos ids = before ++ suffix) /\
    (exists before, ids ++ [sample] = before ++ suffix) /\
    length d = budget /\ d = firstn budget (skipn pos (firstn n_prompt ids)).
Proof.
  intros bound limit.
  assert (empty : Fields.extend budget prior [] = prior).
  { unfold Fields.extend. cbn [length]. rewrite (proj2 (Nat.ltb_ge _ _) (Nat.le_0_l (length prior))). reflexivity. }
  unfold draft. cbv zeta.
  destruct (select ids cap (map (evidence ids sample) positions)) as [[pos s]|] eqn:E; [|contradiction].
  destruct (pos + cap <=? n_prompt) eqn:B; [|contradiction].
  apply Nat.leb_le in B.
  set (next := firstn budget (skipn pos ids)).
  intros changed. assert (copied : Fields.extend budget prior next = next).
  { unfold Fields.extend in changed |- *. destruct ((length prior <? length next) && (length next <=? budget) && _); [reflexivity|contradiction]. }
  rewrite copied. destruct (qualified _ _ _ _ E) as [Hin _].
  apply in_map_iff in Hin as [p [Ev Hp]]. unfold evidence in Ev.
  injection Ev as P S. subst p s.
  pose proof (Consensus.safe 32 (rev (firstn pos ids)) (sample :: rev ids)) as [Hlen [[u Hu] [v Hv]]].
  exists pos, (rev (Consensus.agree 32 (rev (firstn pos ids)) (sample :: rev ids))).
  rewrite rev_length. repeat split; try assumption.
  - exists (rev u). apply (f_equal (@rev nat)) in Hu. now rewrite rev_involutive, rev_app_distr in Hu.
  - exists (rev v). apply (f_equal (@rev nat)) in Hv. rewrite rev_app_distr in Hv.
    rewrite <- (rev_involutive (ids ++ [sample])). rewrite rev_app_distr. exact Hv.
  - unfold next. rewrite firstn_length, skipn_length. lia.
  - rewrite skipn_firstn_comm, firstn_firstn, Nat.min_l by lia. reflexivity.
Qed.

End Ranking.

Print Assumptions Ranking.support.
Print Assumptions Ranking.qualified.
Print Assumptions Ranking.safe.
Print Assumptions Ranking.fills.
Print Assumptions Ranking.origin.

Module Prompt.

Definition retain (previous next count : nat) := count - (next - previous).

(* The prefix is stored relative to the retained window. *)
Theorem eligible previous next count n pos cap :
  previous <= next -> previous + count <= next + n -> 0 < cap ->
  retain previous next count <= n /\
  (pos + cap <= retain previous next count <-> next + pos + cap <= previous + count).
Proof. unfold retain. lia. Qed.

Theorem prompt_only previous next count pos cap i :
  previous <= next -> i < cap -> pos + cap <= retain previous next count ->
  previous <= next + pos + i < previous + count.
Proof. unfold retain. lia. Qed.

Theorem evictions first second third count :
  first <= second -> second <= third ->
  retain second third (retain first second count) = retain first third count.
Proof. unfold retain. lia. Qed.

(* A rebuild can reuse prompt evidence only when the retained prefix still matches. *)
Definition carry (previous next count : nat) (old now : list nat) :=
  let n := retain previous next count in
  if previous <? next then
    if list_eq_dec Nat.eq_dec (firstn n now) (skipn (next - previous) (firstn count old))
    then n else 0
  else 0.

Theorem advanced size history stride k :
  0 < stride ->
  k * stride < ((size - history + stride - 1) / stride) * stride ->
  k * stride + history < size.
Proof.
  intros positive moved. destruct (le_lt_dec size (k * stride + history)); [| assumption].
  assert (bound : (size - history + stride - 1) / stride < S k).
  { apply Nat.div_lt_upper_bound; nia. }
  assert (small : (size - history + stride - 1) / stride * stride <= k * stride).
  { apply Nat.mul_le_mono_r. lia. }
  lia.
Qed.

Theorem compared previous next count history size i :
  previous < next -> count <= history -> previous + history < next + size ->
  i < retain previous next count -> i < size /\ next - previous + i < count.
Proof. unfold retain. lia. Qed.

Theorem carried previous next count old now :
  count <= length old ->
  let n := carry previous next count old now in
  n <= length now /\ (0 < n ->
    previous < next /\ next + n = previous + count /\
    firstn n now = skipn (next - previous) (firstn count old)).
Proof.
  intros bound. unfold carry. cbv zeta.
  destruct (previous <? next) eqn:later; [apply Nat.ltb_lt in later | lia].
  destruct (list_eq_dec Nat.eq_dec _ _) as [match_ids | mismatch]; [| lia].
  pose proof (f_equal (@length nat) match_ids) as len.
  rewrite skipn_length, !firstn_length in len.
  unfold retain in *. split; [lia |]. intros. repeat split; auto; lia.
Qed.

(* A failed draft clears the window. Only an explicit warmup can restore a known boundary. *)
Definition step (primed warmup valid : bool) (available kept : nat) :=
  (primed || warmup || valid,
   if valid then if warmup || negb primed then available else kept else 0).

Theorem no_promotion (valid : bool) available kept count :
  kept <= count ->
  let '(known, n) := step true false valid available kept in known = true /\ n <= count.
Proof. unfold step. destruct valid; simpl; auto with arith. Qed.

Theorem invalid_reset primed warmup available kept :
  step primed warmup false available kept = (primed || warmup, 0).
Proof. unfold step. now rewrite Bool.orb_false_r. Qed.

Theorem first_prompt warmup available kept :
  step false warmup true available kept = (true, available).
Proof. destruct warmup; reflexivity. Qed.

(* Relate a retained window to the initial prompt, even after several shifts. *)
Definition sourced (warm : list nat) start ids count :=
  count <= length ids /\ (0 < count -> firstn count ids = skipn start warm).

Lemma loaded warm start :
  sourced warm start (skipn start warm) (length (skipn start warm)).
Proof. split; [lia | intros; apply firstn_all]. Qed.

Lemma cleared warm start ids : sourced warm start ids 0.
Proof. unfold sourced. lia. Qed.

Lemma appended warm start ids count more :
  sourced warm start ids count -> sourced warm start (ids ++ more) count.
Proof.
  intros [bound same]. split; [rewrite app_length; lia |].
  rewrite firstn_app. replace (count - length ids) with 0 by lia.
  now rewrite firstn_O, app_nil_r.
Qed.

Lemma rebuilt warm previous next old now count :
  sourced warm previous old count ->
  sourced warm next now (carry previous next count old now).
Proof.
  intros [bound same]. destruct (carried previous next count old now bound) as [size kept].
  split; [exact size |]. intros positive.
  destruct (kept positive) as [moved [endpos prefix]].
  rewrite prefix, same by lia. rewrite skipn_skipn. f_equal. lia.
Qed.

Theorem copied warm start ids sample positions count cap budget prior :
  sourced warm start ids count -> 0 < cap -> budget <= cap ->
  let d := Ranking.draft ids sample positions count cap budget prior in
  d <> prior ->
  exists pos, In pos positions /\ start + pos + cap <= length warm /\
    length d = budget /\ d = firstn budget (skipn (start + pos) warm).
Proof.
  intros [bound same] positive limit d changed.
  destruct (Ranking.origin ids sample positions count cap budget prior bound limit changed)
    as [pos [suffix [member [room [_ [_ [_ [_ [size source]]]]]]]]].
  specialize (same ltac:(lia)).
  rewrite same, skipn_skipn, Nat.add_comm in source.
  apply (f_equal (@length nat)) in same. rewrite firstn_length, skipn_length in same.
  exists pos. repeat split; try assumption; lia.
Qed.

End Prompt.

Print Assumptions Prompt.eligible.
Print Assumptions Prompt.prompt_only.
Print Assumptions Prompt.evictions.
Print Assumptions Prompt.compared.
Print Assumptions Prompt.carried.
Print Assumptions Prompt.advanced.
Print Assumptions Prompt.no_promotion.
Print Assumptions Prompt.invalid_reset.
Print Assumptions Prompt.first_prompt.
Print Assumptions Prompt.loaded.
Print Assumptions Prompt.cleared.
Print Assumptions Prompt.appended.
Print Assumptions Prompt.rebuilt.
Print Assumptions Prompt.copied.
