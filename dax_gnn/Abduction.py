from __future__ import annotations

import time
from collections import defaultdict, deque
from copy import deepcopy
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch


Edge = Tuple[str, str]
GAF = Dict[str, Any]
_EPS = 1e-12


# ---------------------------------------------------------------------------
# GAF structure / terminal evidence
# ---------------------------------------------------------------------------

def gaf_edges(gaf: GAF) -> Set[Edge]:
    return set(gaf.get("support", set())) | set(gaf.get("attack", set()))


def is_bias_arg(arg: Any) -> bool:
    name = str(arg)
    return (
        name.startswith("alpha_bias_")
        or "__bias_" in name
        or name.startswith("bias_")
    )


def is_input_feature_arg(arg: Any) -> bool:
    return str(arg).startswith("alpha_input_feat_")


def is_neighbor_arg(arg: Any) -> bool:
    name = str(arg)
    return ("alpha_nbr" in name) or ("alpha_input_feat_n" in name)


def _expanded_arguments(gaf: GAF) -> Set[Any]:
    """Identifies arguments that receive at least one support or attack edge from another argument."""
    args = set(gaf.get("arguments", set()))
    return {
        tgt
        for src, tgt in gaf_edges(gaf)
        if src != tgt and src in args and tgt in args
    }


def get_terminal_arguments(gaf: GAF) -> Set[Any]:
    """Identifies arguments that are not supported or attacked."""
    args = set(gaf.get("arguments", set()))
    root = gaf.get("root")
    expanded = _expanded_arguments(gaf)

    terminals: Set[Any] = set()
    for arg in args:
        if arg == root or is_bias_arg(arg):                     # bias and root does not count
            continue
        if is_input_feature_arg(arg):                           # input feature arguments are always terminal
            terminals.add(arg)
        elif is_neighbor_arg(arg) and arg not in expanded:      # neighbor arguments that are not expanded are terminal
            terminals.add(arg)

    return terminals


def terminal_signed_score(gaf: GAF) -> float:
    """Computes the sum of signed strengths of all terminal arguments."""
    signed = gaf.get("signed_strengths", {}) or {}
    return float(sum(float(signed.get(a, 0.0)) for a in get_terminal_arguments(gaf)))


def build_successor_map(gaf: GAF) -> Dict[Any, List[Any]]:
    """Map child/source -> parents/targets; GAF edges point toward the root."""
    succ: Dict[Any, List[Any]] = defaultdict(list)
    for src, tgt in gaf_edges(gaf):
        succ[src].append(tgt)
    return succ


# ---------------------------------------------------------------------------
# Bias context and calibration objective
# ---------------------------------------------------------------------------

def bias_handling_enabled(
    gaf: Optional[GAF] = None,
    handle_bias: Optional[bool] = None,
) -> bool:
    """checks whether explicit bias handling is enabled."""
    if handle_bias is not None:
        return bool(handle_bias)

    ctx = gaf.get("bias_context", {}) if isinstance(gaf, dict) else {}
    if not isinstance(ctx, dict):
        return False
    return bool(
        ctx.get("handle_bias", False)
        or str(ctx.get("mode", "")).lower() == "explicit_constant_input"
    )


def _root_score(full_gaf: GAF) -> float:
    """retrieves the reference root score from the full GAF."""
    signed = full_gaf.get("signed_strengths", {}) or {}
    root = full_gaf["root"]
    fallback = float(signed[root])

    score_ctx = full_gaf.get("score_context", {}) or {}
    return float(score_ctx.get("root_k", score_ctx.get("dist_k", fallback)))


def build_fixed_bias_context(
    full_gaf: GAF,
    handle_bias: Optional[bool] = None,
) -> Dict[str, Any]:
    active = bias_handling_enabled(full_gaf, handle_bias=handle_bias)
    extractor_ctx = dict(full_gaf.get("bias_context", {}) or {})

    root_score = _root_score(full_gaf)
    full_input_score = terminal_signed_score(full_gaf)

    signed = full_gaf.get("signed_strengths", {}) or {}
    raw_bias_score = 0.0
    if active:
        raw_bias_score = float(
            extractor_ctx.get(
                "signed_bias_relevance",
                sum(
                    float(signed.get(a, 0.0))
                    for a in full_gaf.get("arguments", set())
                    if is_bias_arg(a)
                ),
            )
        )

    fixed_context = float(root_score - full_input_score) if active else 0.0

    return {
        **extractor_ctx,
        "handle_bias": bool(active),
        "mode": "explicit_constant_input" if active else "ignored",
        "root_score": float(root_score),
        "full_input_terminal_score": float(full_input_score),
        "raw_signed_bias_relevance": float(raw_bias_score),
        "raw_full_reconstruction": float(full_input_score + raw_bias_score),
        "conservation_residual": float(
            root_score - (full_input_score + raw_bias_score)
        ),
        "fixed_context_relevance": float(fixed_context),
        "fixed_context_mode": (
            "root_minus_full_input_evidence" if active else "none"
        ),
    }


def summarize_gaf(
    gaf: GAF,
    rival_score: float,
    bias_context: Dict[str, Any],
    faithfulness_beta: float,
) -> Dict[str, Any]:
    """Compute the sufficiency and faithfulness state used by abduction."""
    beta = float(faithfulness_beta)
    if not (0.0 < beta <= 1.0):
        raise ValueError("faithfulness_beta must be in (0, 1]")

    input_score = terminal_signed_score(gaf)
    fixed_context = float(bias_context.get("fixed_context_relevance", 0.0))
    reconstructed = float(input_score + fixed_context)
    root_score = float(bias_context["root_score"])
    rival = float(rival_score)

    error = abs(reconstructed - root_score)
    decision_margin = float(root_score - rival)
    faithfulness_epsilon = float(decision_margin)
    calibration_epsilon = float(beta * max(0.0, decision_margin))

    return {
        "input_terminal_score": float(input_score),
        "fixed_context_score": float(fixed_context),
        "reconstructed_root_score": float(reconstructed),
        "root_score": float(root_score),
        "rival_score": float(rival),
        "margin_over_rival": float(reconstructed - rival),
        "sufficient": bool(reconstructed > rival),
        "faithfulness_error": float(error),
        # Existing evaluation criterion.
        "faithfulness_epsilon": float(faithfulness_epsilon),
        "faithful": bool(error <= faithfulness_epsilon),
        # Abduction stopping criterion.
        "faithfulness_beta": float(beta),
        "calibration_epsilon": float(calibration_epsilon),
        "calibrated": bool(error <= calibration_epsilon),
        "num_arguments": int(len(gaf.get("arguments", set()))),
        "num_terminals": int(len(get_terminal_arguments(gaf))),
    }


# ---------------------------------------------------------------------------
# Candidate discovery and attachment paths
# ---------------------------------------------------------------------------

def _candidate_type(arg: Any) -> str:
    name = str(arg)
    if name.startswith("alpha_"):
        name = name[len("alpha_"):].split("__", 1)[0]

    if name.startswith("input_feat_n"):
        return "neighbor_feature"
    if name.startswith("nbr"):
        return "neighbor_opaque"
    if name.startswith("input_feat_"):
        return "target_feature"
    if name.startswith("bias_"):
        return "bias"
    return "other"


def _count_candidate_types(candidates: Iterable[Any]) -> Dict[str, int]:
    counts = {
        "target_feature": 0,
        "neighbor_feature": 0,
        "neighbor_opaque": 0,
        "other": 0,
    }
    for arg in candidates:
        kind = _candidate_type(arg)
        if kind != "bias":
            counts[kind] = counts.get(kind, 0) + 1
    counts["total"] = int(sum(counts.values()))
    return counts


def get_add_candidates(full_gaf: GAF, current_gaf: GAF) -> Set[Any]:
    """Collect arguments that can be added during abduction, i.e., those not already in current gaf and not bias args."""
    candidates = get_terminal_arguments(full_gaf) - get_terminal_arguments(current_gaf)
    return {a for a in candidates if not is_bias_arg(a)}


def _normalize_candidate_cap(max_add_candidates: Optional[int]) -> Optional[int]:
    if max_add_candidates is None:
        return None
    cap = int(max_add_candidates)
    if cap < 0:
        raise ValueError("max_add_candidates must be None or >= 0")
    return cap


def _balanced_signed_frontier(
    candidates: Iterable[Any],
    full_gaf: GAF,
    max_add_candidates: Optional[int],
) -> Tuple[List[Any], Dict[str, int]]:
    """Cap candidates while reserving room for both relevance signs."""
    cap = _normalize_candidate_cap(max_add_candidates)
    signed = full_gaf.get("signed_strengths", {}) or {}

    positive = [a for a in candidates if float(signed.get(a, 0.0)) > 0.0]       # Separate candidates by relevance sign
    negative = [a for a in candidates if float(signed.get(a, 0.0)) < 0.0]

    key = lambda a: (-abs(float(signed.get(a, 0.0))), str(a))                   # Sort by absolute relevance magnitude
    positive.sort(key=key)
    negative.sort(key=key)

    if cap is None:
        frontier = positive + negative
    elif cap == 0:
        frontier = []
    else:                                                               # Apply a balanced cap
        pos_quota = (cap + 1) // 2                                      # Positive relevance receives the additional slot when the cap is odd.
        neg_quota = cap // 2
        frontier = positive[:pos_quota] + negative[:neg_quota]
        chosen = set(frontier)

        if len(frontier) < cap:                                         # handles situations where one sign has too few candidates.
            remainder = [
                a
                for a in positive[pos_quota:] + negative[neg_quota:]
                if a not in chosen
            ]
            remainder.sort(key=key)
            frontier.extend(remainder[: cap - len(frontier)])

    stats = {
        "positive_before_cap": len(positive),
        "negative_before_cap": len(negative),
        "positive_after_cap": sum(float(signed.get(a, 0.0)) > 0.0 for a in frontier),
        "negative_after_cap": sum(float(signed.get(a, 0.0)) < 0.0 for a in frontier),
    }
    return frontier, {k: int(v) for k, v in stats.items()}


def _find_path_to_closest_existing_parent(
    full_gaf: GAF,
    start_arg: Any,
    current_args: Set[Any],
    succ: Dict[Any, List[Any]],
) -> Optional[List[Any]]:
    """Finds the shortest directed path from a candidate to any argument already present in the current GAF."""
    queue = deque([(start_arg, [start_arg])])                   # Initialize breadth-first search
    visited = {start_arg}                                       # start from the candidate argument

    while queue:
        node, path = queue.popleft()
        if node in current_args:                                # if node currently exist in the current gaf, return the path.
            return path

        for parent in succ.get(node, []):                       # otherwise, search for the parent of current node in successor list.
            if parent not in visited:                           # if parent is not visited,
                visited.add(parent)                             #   add into visited
                queue.append((parent, path + [parent]))         #   add parent into queue and path of current node.

    return None


def _complete_path_to_root(
    full_gaf: GAF,
    path_to_parent: Sequence[Any],
    succ: Dict[Any, List[Any]],
) -> Optional[List[Any]]:
    """Extend a chosen lower attachment path from its parent to the root."""
    root = full_gaf["root"]                                     # same idea as before, but start from the last element in path to parent, and search until root is found
    parent = path_to_parent[-1]
    if parent == root:
        return list(path_to_parent)

    queue = deque([(parent, [parent])])
    visited = {parent}
    while queue:
        node, path = queue.popleft()
        if node == root:
            return list(path_to_parent[:-1]) + path
        for nxt in succ.get(node, []):
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [nxt]))
    return None


def _build_candidate_groups(
    full_gaf: GAF,
    current_gaf: GAF,
    candidates: Sequence[Any],
) -> Tuple[Dict[Any, List[Dict[str, Any]]], Dict[Any, Dict[str, Any]]]:
    """Group candidates by their closest currently retained parent."""
    current_args = set(current_gaf.get("arguments", set()))
    succ = build_successor_map(full_gaf)
    signed = full_gaf.get("signed_strengths", {}) or {}

    groups: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)         # useful when examining candidates that share an attachment parent.
    item_by_arg: Dict[Any, Dict[str, Any]] = {}                         # useful when accessing an individual candidate without searching through every group.

    for arg in candidates:                                              # for each candidate
        path = _find_path_to_closest_existing_parent(                   #   find closest existing parent in the current gaf
            full_gaf=full_gaf,
            start_arg=arg,
            current_args=current_args,
            succ=succ,
        )
        if path is None or len(path) < 2:                               #   if none found or it is in current gaf, skip
            continue

        full_path = _complete_path_to_root(full_gaf, path, succ)        #   find full path from the candidate to closest parent to root.
        if full_path is None:
            continue

        closest_parent = path[-1]                                       #   identify closest parent of the candidate
        missing = len(path) - 1                                         #   and the length of the missing path
        item = {                                                        #   save it as an item dict metadata
            "arg": arg,
            "closest_parent": closest_parent,
            "path_to_parent": path,
            "full_path": full_path,
            "attachment_depth": missing,
            "attachment_cost": 2 * missing,                             # Estimated number of missing nodes plus connecting edges
            "signed_strength": float(signed.get(arg, 0.0)),
        }
        groups[closest_parent].append(item)                             #   and add it into groupings based on closed parents
        item_by_arg[arg] = item                                         #   or accessed via the candidate argument.

    return groups, item_by_arg


def _induced_path_piece(full_gaf: GAF, path: Sequence[Any]) -> GAF:
    """Return the full-GAF subgraph induced by the chosen attachment path."""
    nodes = set(path)
    signed = full_gaf.get("signed_strengths", {}) or {}
    strengths = full_gaf.get("strengths", {}) or {}

    return {
        "arguments": nodes,
        "support": {
            (s, t)
            for s, t in full_gaf.get("support", set())
            if s in nodes and t in nodes
        },
        "attack": {
            (s, t)
            for s, t in full_gaf.get("attack", set())
            if s in nodes and t in nodes
        },
        "strengths": {
            a: strengths.get(a, abs(float(signed.get(a, 0.0))))
            for a in nodes
        },
        "signed_strengths": {
            a: float(signed.get(a, strengths.get(a, 0.0)))
            for a in nodes
        },
    }


def _add_candidate_path(
    current_gaf: GAF,
    full_gaf: GAF,
    full_path: Sequence[Any],
) -> Optional[GAF]:
    """Add one candidate using the exact full-GAF path chosen at grouping time."""
    if not full_path or full_path[-1] != full_gaf.get("root"):
        return None

    piece = _induced_path_piece(full_gaf, full_path)                                    # extract subgraph induced by the chosen attachment path.
    new_gaf = deepcopy(current_gaf)
    new_gaf.setdefault("arguments", set()).update(piece["arguments"])                   # retrieves the existing argument set, or creates an empty set if the key is missing. add all arguments from the extracted subgraph.
    new_gaf.setdefault("support", set()).update(piece["support"])
    new_gaf.setdefault("attack", set()).update(piece["attack"])
    new_gaf.setdefault("strengths", {}).update(piece["strengths"])
    new_gaf.setdefault("signed_strengths", {}).update(piece["signed_strengths"])
    return new_gaf


def _remove_candidate(
    groups: Dict[Any, List[Dict[str, Any]]],
    item_by_arg: Dict[Any, Dict[str, Any]],
    arg: Any,
) -> None:
    '''Remove a candidate from the candidate-tracking structures.'''
    item = item_by_arg.pop(arg, None)
    if item is None:
        return

    parent = item["closest_parent"]
    remaining = [it for it in groups.get(parent, []) if it["arg"] != arg]       # find and remove arg from the parent group.
    if remaining:
        groups[parent] = remaining                                              # if there are others in the group, update it, otherwise remove group.
    else:
        groups.pop(parent, None)


def _update_groups_after_add(
    groups: Dict[Any, List[Dict[str, Any]]],
    item_by_arg: Dict[Any, Dict[str, Any]],
    chosen_arg: Any,
    added_path: Sequence[Any],
) -> None:
    """Incrementally shorten paths for candidates sharing the affected parent."""
    chosen = item_by_arg.get(chosen_arg)                # retrieves the selected candidate's metadata.
    if chosen is None:
        return

    old_parent = chosen["closest_parent"]               # Identify the original group, and remove selected candidate from there
    old_items = [it for it in groups.get(old_parent, []) if it["arg"] != chosen_arg]
    item_by_arg.pop(chosen_arg, None)                   # remove selected cancicate from item_by_arg as well

    if not old_items:                                   # if group become empty, remove it.
        groups.pop(old_parent, None)
        return

    newly_added = set(added_path)
    newly_added.discard(old_parent)                     # identify the newly added path and remove the old closest parent since it is already included now.
    still_old: List[Dict[str, Any]] = []

    for item in old_items:
        path = item["path_to_parent"]
        new_parent_idx = next(                          # then for each remaining item in the group, find the closest parent by
            (i for i, node in enumerate(path) if node in newly_added),
            None,                                       #   finding in which index its old path to parent intersect with newly_added
        )

        if new_parent_idx is None:                      # If the candidate path shares no relevant node with the added path, its attachment metadata is unchanged.
            still_old.append(item)
            continue

        new_path = path[: new_parent_idx + 1]           # update path, parent, and missing path length, and attachment cost
        new_parent = new_path[-1]
        missing = len(new_path) - 1

        item["closest_parent"] = new_parent
        item["path_to_parent"] = new_path
        item["attachment_depth"] = missing
        item["attachment_cost"] = 2 * missing
        groups[new_parent].append(item)

    if still_old:                                       # If other candidates still attach to the old parent, the group is kept. Otherwise, remove.
        groups[old_parent] = still_old
    else:
        groups.pop(old_parent, None)


def _choose_candidate(
    groups: Dict[Any, List[Dict[str, Any]]],
    current_summary: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Rank by predicted faithfulness gain per structural attachment cost."""
    # Retrieve the current reconstruction state
    reconstructed = float(current_summary["reconstructed_root_score"])
    root_score = float(current_summary["root_score"])
    rival_score = float(current_summary["rival_score"])
    current_error = float(current_summary["faithfulness_error"])
    currently_sufficient = bool(current_summary["sufficient"])

    best: Optional[Dict[str, Any]] = None
    best_key = None

    for items in groups.values():
        for item in items:
            signed_strength = float(item["signed_strength"])
            predicted_score = reconstructed + signed_strength           # Predict the reconstructed score
            predicted_error = abs(predicted_score - root_score)         # Predict faithfulness error
            predicted_gain = current_error - predicted_error            # Calculate predicted faithfulness gain

            if predicted_gain <= 0.0:                                   # Reject candidates that do not improve faithfulness
                continue
            if currently_sufficient and predicted_score <= rival_score: # Preserve sufficiency when already achieved
                continue

            cost = float(item["attachment_cost"])
            gain_per_cost = predicted_gain / max(1.0, cost)             # Calculate predicted gain per cost
            key = (                                                     # Construct the ranking key
                -gain_per_cost,                                         #   Higher gain/cost first
                -predicted_gain,                                        #   Higher improvement first
                cost,                                                   #   Lower cost first
                -abs(signed_strength),                                  #   Larger magnitude first
                str(item["arg"]),                                       #   Lexicographic tie-break
            )

            if best is None or key < best_key:                          # If no best candidate exists yet or new candidate has a better (smaller) ranking tuple
                best = dict(item)
                best.update({                                           #   Update the best candidate
                    "predicted_reconstructed_root_score": float(predicted_score),
                    "predicted_faithfulness_error": float(predicted_error),
                    "predicted_faithfulness_gain": float(predicted_gain),
                    "predicted_faithfulness_gain_per_cost": float(gain_per_cost),
                })
                best_key = key

    return best


def _structural_change_size(old_gaf: GAF, new_gaf: GAF) -> int:
    '''Measure the actual structural difference between two GAFs.'''
    old_args = set(old_gaf.get("arguments", set()))
    new_args = set(new_gaf.get("arguments", set()))
    old_edges = gaf_edges(old_gaf)
    new_edges = gaf_edges(new_gaf)
    return int(                                             # A\ triangle B = (A \setminus B) \cup (B \setminus A)
        len(old_args.symmetric_difference(new_args))
        + len(old_edges.symmetric_difference(new_edges))
    )


# ---------------------------------------------------------------------------
# Phase-2-only abduction
# ---------------------------------------------------------------------------

def run_abduction(
    full_gaf: GAF,
    pruned_gaf: GAF,
    rival_score: float,
    budget: int = 50,
    max_add_candidates: Optional[int] = 2000,
    faithfulness_beta: float = 0.25,
    handle_bias: Optional[bool] = None,
    verbose: bool = False,
) -> Tuple[GAF, List[Dict[str, Any]], Dict[str, Any]]:
    """Run signed abductive calibration directly from the pruned GAF."""
    start = time.perf_counter()

    beta = float(faithfulness_beta)
    if not (0.0 < beta <= 1.0):
        raise ValueError("faithfulness_beta must be in (0, 1]")

    step_budget = int(budget)
    if step_budget < 0:
        raise ValueError("budget must be >= 0")

    # Prepare the initial GAF and history
    candidate_cap = _normalize_candidate_cap(max_add_candidates)
    current = deepcopy(pruned_gaf)
    history: List[Dict[str, Any]] = []

    bias_context = build_fixed_bias_context(                    # Construct the fixed bias context
        full_gaf,
        handle_bias=handle_bias,
    )
    current["bias_context"] = dict(bias_context)

    initial_summary = summarize_gaf(                            # Evaluate the initial pruned explanation
        current,
        rival_score=rival_score,
        bias_context=bias_context,
        faithfulness_beta=beta,
    )
    current_summary = dict(initial_summary)

    context: Dict[str, Any] = {                                 # Initialize the abduction context, stores diagnostic and experimental information
        "faithfulness_beta": beta,
        "budget": step_budget,
        "max_add_candidates": candidate_cap,
        "handle_bias": bool(bias_context["handle_bias"]),
        "fixed_context_score": float(bias_context["fixed_context_relevance"]),
        "initial": dict(initial_summary),
        "candidate_count_before_cap": 0,
        "candidate_count_after_cap": 0,
        "candidate_types_before_cap": _count_candidate_types([]),
        "candidate_types_after_cap": _count_candidate_types([]),
        "positive_candidates_before_cap": 0,
        "negative_candidates_before_cap": 0,
        "positive_candidates_after_cap": 0,
        "negative_candidates_after_cap": 0,
        "group_count": 0,
        "attempted_moves": 0,
        "accepted_steps": 0,
        "stop_reason": None,
        "candidate_build_sec": 0.0,
        "grouping_sec": 0.0,
        "selection_sec": 0.0,
        "total_sec": 0.0,
    }

    def finish(reason: str) -> Tuple[GAF, List[Dict[str, Any]], Dict[str, Any]]:
        context["stop_reason"] = reason
        context["accepted_steps"] = len(history)
        context["final"] = dict(current_summary)
        context["total_sec"] = float(time.perf_counter() - start)
        current["bias_context"] = dict(bias_context)
        current["abduction_context"] = dict(context)
        return current, history, context

    if verbose:
        print("[ABDUCTION INIT]", current_summary)

    if current_summary["calibrated"]:                               # Check whether abduction can stop immediately
        return finish("already_calibrated")
    if step_budget == 0:
        return finish("budget_exhausted")

    t_candidates = time.perf_counter()
    all_candidates = get_add_candidates(full_gaf, current)          # Generate candidates and remove zero-relevance candidates
    nonzero_candidates = [
        a
        for a in all_candidates
        if abs(float(full_gaf.get("signed_strengths", {}).get(a, 0.0))) > 0.0
    ]

    context["candidate_count_before_cap"] = len(nonzero_candidates)
    context["candidate_types_before_cap"] = _count_candidate_types(nonzero_candidates)

    candidates, sign_stats = _balanced_signed_frontier(             # Divides candidates by relevance sign, sorts them by absolute magnitude, and applies the candidate cap
        nonzero_candidates,
        full_gaf,
        candidate_cap,
    )

    context["candidate_count_after_cap"] = len(candidates)
    context["candidate_types_after_cap"] = _count_candidate_types(candidates)
    context["positive_candidates_before_cap"] = sign_stats["positive_before_cap"]
    context["negative_candidates_before_cap"] = sign_stats["negative_before_cap"]
    context["positive_candidates_after_cap"] = sign_stats["positive_after_cap"]
    context["negative_candidates_after_cap"] = sign_stats["negative_after_cap"]
    context["candidate_build_sec"] = float(time.perf_counter() - t_candidates)

    if verbose:
        print(
            "[ABDUCTION CANDIDATES] "
            f"before={len(nonzero_candidates)}, after={len(candidates)}, "
            f"positive={sign_stats['positive_after_cap']}, "
            f"negative={sign_stats['negative_after_cap']}"
        )

    if not candidates:                                              # Stop if no candidates remain
        return finish("no_signed_candidates")

    t_group = time.perf_counter()                                   # Build attachment groups
    groups, item_by_arg = _build_candidate_groups(full_gaf, current, candidates)
    context["grouping_sec"] = float(time.perf_counter() - t_group)
    context["group_count"] = len(groups)

    if not groups:
        return finish("no_attachable_candidates")

    t_selection = time.perf_counter()
    min_improvement = 1e-12
    accepted = 0
    attempted = 0
    stop_reason = "budget_exhausted"

    while accepted < step_budget:                                   # while budget still exists
        chosen = _choose_candidate(groups, current_summary)         #   choose a candidate
        if chosen is None:                                          #   stop if no acceptable candidate found
            stop_reason = "no_improving_signed_candidates"
            break

        attempted += 1
        arg = chosen["arg"]
        old_parent = chosen["closest_parent"]
        path = chosen["path_to_parent"]
        full_path = chosen["full_path"]

        candidate_gaf = _add_candidate_path(current, full_gaf, full_path)   # Attempt to construct a proposed new GAF
        if candidate_gaf is None:                                           # if failed, remove candidate, and start over.
            _remove_candidate(groups, item_by_arg, arg)
            continue

        candidate_gaf["bias_context"] = dict(bias_context)
        candidate_summary = summarize_gaf(                                  # Calculate the exact current reconstruction state since an actual addition might change which neighbour arguments count as terminal.
            candidate_gaf,
            rival_score=rival_score,
            bias_context=bias_context,
            faithfulness_beta=beta,
        )

        old_error = float(current_summary["faithfulness_error"])            
        new_error = float(candidate_summary["faithfulness_error"])
        gain = old_error - new_error                                        # Calculate actual faithfulness gain
        current_was_sufficient = bool(current_summary["sufficient"])

        if (                                                                # Exact acceptance check.  Prediction is only used for candidate ranking.
            gain <= min_improvement
            or (
                current_was_sufficient
                and not bool(candidate_summary["sufficient"])
            )
        ):
            _remove_candidate(groups, item_by_arg, arg)                     # GREEDY: a rejected candidate is removed permanently from the current candidate-tracking structures.
            if verbose:
                print(
                    f"[ABDUCTION CHECK {attempted}] reject {arg}: "
                    f"gain={gain:.6g}, sufficient={candidate_summary['sufficient']}"
                )
            continue

        # candidate has passed the exact acceptance check.
        delta = _structural_change_size(current, candidate_gaf)             # Measure the structural change
        current = candidate_gaf                                             # Replace the current GAF and the current evaluation
        current_summary = dict(candidate_summary)
        _update_groups_after_add(groups, item_by_arg, arg, path)            # Update the remaining candidate groups

        # Update history
        accepted += 1
        signed_strength = float(full_gaf["signed_strengths"].get(arg, 0.0))

        history.append({
            "step": accepted,
            "op": "add",
            "arg": arg,
            "candidate_type": _candidate_type(arg),
            "signed_strength": signed_strength,
            "closest_parent_before_add": old_parent,
            "attachment_depth": int(chosen["attachment_depth"]),
            "attachment_cost": int(chosen["attachment_cost"]),
            "path_to_parent": list(path),
            "structural_delta": delta,
            "faithfulness_error_before": old_error,
            "faithfulness_error_after": new_error,
            "faithfulness_gain": float(gain),
            "predicted_faithfulness_gain": float(
                chosen["predicted_faithfulness_gain"]
            ),
            "predicted_faithfulness_gain_per_cost": float(
                chosen["predicted_faithfulness_gain_per_cost"]
            ),
            "sufficient": bool(current_summary["sufficient"]),
            "faithful": bool(current_summary["faithful"]),
            "calibrated": bool(current_summary["calibrated"]),
            "summary": dict(current_summary),
        })

        if verbose:
            print(
                f"[ABDUCTION STEP {accepted}] add {arg} "
                f"(signed={signed_strength:+.6g}, cost={chosen['attachment_cost']})"
            )
            print(
                f"    error {old_error:.6g} -> {new_error:.6g}; "
                f"sufficient={current_summary['sufficient']}; "
                f"calibrated={current_summary['calibrated']}"
            )

        if current_summary["calibrated"]:                                   # Check whether the calibration target has been reached
            stop_reason = "calibration_reached"
            break

    context["attempted_moves"] = attempted
    context["selection_sec"] = float(time.perf_counter() - t_selection)
    return finish(stop_reason)


# ---------------------------------------------------------------------------
# VGAE-KMN score helpers + thin compatibility wrapper
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_vgae_kmn_nogate_scores(model, data, target: int) -> torch.Tensor:
    """Return h_k = exp(-||z_v-c_k||^2/sigma^2) for one target node."""
    model.eval()
    z, _ = model(data.x, data.edge_index)
    z_t = z[int(target)]
    centroids = model.head.centroids
    sigma2 = float(model.head.sigma2)
    dist_sq = ((z_t.unsqueeze(0) - centroids) ** 2).sum(dim=1)
    return torch.exp(-dist_sq / max(sigma2, _EPS)).detach().cpu()


def best_competing_score(scores_vec, target: int) -> float:
    values = [
        float(score)
        for i, score in enumerate(scores_vec)
        if int(i) != int(target)
    ]
    if not values:
        raise ValueError("scores_vec must contain at least two cluster scores")
    return max(values)


def run_greedy_abduction_from_vgae_kmn_scores(
    full_gaf: GAF,
    pruned_gaf: GAF,
    rival_score: float,
    budget: int = 50,
    max_add_candidates: Optional[int] = 2000,
    faithfulness_beta: float = 1,
    verbose: bool = False,
    handle_bias: Optional[bool] = None,
):
    start = time.time()
    repaired_gaf, history, _ = run_abduction(
        full_gaf=full_gaf,
        pruned_gaf=pruned_gaf,
        rival_score=rival_score,
        budget=budget,
        max_add_candidates=max_add_candidates,
        faithfulness_beta=faithfulness_beta,
        handle_bias=handle_bias,
        verbose=False,
    )
    end = time.time()
    if verbose:
        print(f"Abduction finished in {end-start} sec.")
    return repaired_gaf, history, float(rival_score)
