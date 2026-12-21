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
