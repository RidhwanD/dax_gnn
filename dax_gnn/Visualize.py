import math
import re
from collections import defaultdict
from functools import lru_cache

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import networkx as nx


def _dax_num(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().item()
    return float(value)


def _parse_raw(name):
    if isinstance(name, str) and name.startswith('alpha_'):
        return name[6:].split('__', 1)[0]
    return name


def _is_input(raw):
    return raw.startswith('input_')


def _input_idx(raw):
    return int(raw.rsplit('_', 1)[-1])


def _token_label(idx, vocab, features):
    token = str(vocab[idx]) if 0 <= idx < len(vocab) else f'feat_{idx}'
    value = _dax_num(features[idx]) if 0 <= idx < len(features) else 0.0
    return f'{token} ({value:.3f})'


def _collect_core_edges(gaf):
    # Exclude neighbor arguments from the feature -> mu -> distance graph.
    return [(u, v) for u, v in list(gaf['support']) + list(gaf['attack'])
            if not _parse_raw(u).startswith(('nbr', 'input_feat_n'))
            and not _parse_raw(v).startswith(('nbr', 'input_feat_n'))]


def token_items_for_filter(gaf, mu_arg, vocab, features, group_tokens=False):
    items = []
    for u, v in _collect_core_edges(gaf):
        if v != mu_arg or not _is_input(_parse_raw(u)):
            continue
        idx = _input_idx(_parse_raw(u))
        sign = 1 if (u, v) in gaf['support'] else -1
        score = _dax_num(gaf.get('strengths', {}).get(u, 0.0)) * sign
        items.append((_token_label(idx, vocab, features), score, u))
    if group_tokens:
        grouped = defaultdict(float)
        first = {}
        for label, score, arg in items:
            grouped[label] += score
            first.setdefault(label, arg)
        items = [(name, score, first[name]) for name, score in grouped.items()]
    return sorted(items, key=lambda item: abs(item[1]), reverse=True)


def classify_neighbor_influence(gaf):
    """Summarize terminal neighbor-feature AND opaque-neighbor signed LRP.

    GAF argument names:
      alpha_input_feat_n{u}_{feature}__...    neighbor feature
      alpha_nbr{u}_{dim}_to{v}__...        opaque neighbor

    Only *terminal* arguments (without supporting/attacking predecessors)
    are counted, so expanded opaque states are not counted alongside their
    input-feature descendants. Signed relevances have already been propagated
    backward from the cluster root, so do not multiply attack signs again.
    """
    relations = set(gaf.get('support', ())) | set(gaf.get('attack', ()))
    has_predecessors = {dest for _, dest in relations}
    strengths = gaf.get('strengths', {})
    signed = gaf.get('signed_strengths', {})
    support_sources = {src for src, _ in gaf.get('support', ())}
    attack_sources = {src for src, _ in gaf.get('attack', ())}

    stats = defaultdict(lambda: {
        'pos': 0.0, 'neg': 0.0,
        'feature_pos': 0.0, 'feature_neg': 0.0,
        'opaque_pos': 0.0, 'opaque_neg': 0.0,
        'n_feature': 0, 'n_opaque': 0,
    })

    for arg in gaf.get('arguments', ()):
        if not isinstance(arg, str) or arg in has_predecessors:
            continue  # exclude intermediate/expanded opaque states

        feat = re.match(r'^alpha_input_feat_n(\d+)_\d+__', arg)
        opaque = re.match(r'^alpha_nbr(\d+)(?:_|__)', arg)
        if feat:
            neighbor, kind = int(feat.group(1)), 'feature'
        elif opaque:
            neighbor, kind = int(opaque.group(1)), 'opaque'
        else:
            continue

        if arg in signed:
            value = _dax_num(signed[arg])
        elif arg in strengths:
            # Compatibility with GAFs that store only absolute strengths.
            # The relation type of the source argument supplies its sign.
            s = _dax_num(strengths[arg])
            value = -abs(s) if arg in attack_sources and arg not in support_sources else abs(s)
        else:
            continue
        if not math.isfinite(value) or value == 0.0:
            continue

        entry = stats[neighbor]
        polarity = 'pos' if value > 0 else 'neg'
        amount = abs(value)
        entry[polarity] += amount
        entry[f'{kind}_{polarity}'] += amount
        entry[f'n_{kind}'] += 1

    for entry in stats.values():
        entry['net'] = entry['pos'] - entry['neg']
        entry['label'] = ('support' if entry['net'] > 0 else
                          'attack' if entry['net'] < 0 else 'neutral')
    # print(dict(stats))
    return dict(stats)


def _original_graph(edge_index, target_node):
    """Build the source -> receiver graph used by GCN message passing."""
    if hasattr(edge_index, 'detach'):
        edge_index = edge_index.detach().cpu()
    if hasattr(edge_index, 'tolist'):
        edge_index = edge_index.tolist()
    if len(edge_index) != 2 or len(edge_index[0]) != len(edge_index[1]):
        raise ValueError('edge_index must have shape [2, num_edges]')

    graph = nx.DiGraph()
    graph.add_node(int(target_node))
    graph.add_edges_from(
        (int(u), int(v)) for u, v in zip(edge_index[0], edge_index[1])
        if int(u) != int(v)
    )
    return graph


def get_neighbor_hops(edge_index, target_node, neighbor_ids=None):
    """Shortest incoming-hop distances in the ORIGINAL graph.

    An evidence node u at distance h has a shortest directed path
    u -> ... -> target of length h. For symmetric graphs these are
    ordinary undirected hop distances. None means unreachable.
    Distances are NOT the number of recursive non-self expansions.
    """
    if target_node is None:
        raise ValueError('target_node is required to compute hop distances')
    graph = _original_graph(edge_index, target_node)
    hops = nx.single_source_shortest_path_length(
        graph.reverse(copy=False), int(target_node)
    )
    if neighbor_ids is None:
        return dict(hops)
    return {int(u): hops.get(int(u)) for u in neighbor_ids}


def _find_intermediate_nodes(graph, target_node, neighbors, distances):
    """Find structural connectors for reachable displayed evidence nodes.

    Select one shortest incoming path per evidence node, preferring paths
    that require the fewest additional displayed nodes. These are original
    graph paths, not recovered LRP/message-passing provenance.
    """
    evidence = set(neighbors)
    visible = evidence | {target_node}
    for source in neighbors:
        if distances.get(source) is None or distances[source] <= 1:
            continue

        # Every step decreases the shortest distance to the target by one.
        # Among such paths prefer already visible nodes to avoid clutter.
        @lru_cache(maxsize=None)
        def best_path(node):
            if node == target_node:
                return (node,)
            candidates = [
                best_path(v) for v in graph.successors(node)
                if distances.get(v) == distances[node] - 1
            ]
            candidates = [p for p in candidates if p is not None]
            if not candidates:
                return None
            path = min(
                candidates,
                key=lambda p: (sum(v not in visible for v in p), p)
            )
            return (node,) + path

        path = best_path(source)
        if path is not None:
            visible.update(path)
        best_path.cache_clear()

    return sorted(visible - evidence - {target_node})


def _hop_layout(neighbors, hops, target_node, avoid_radial_overlap=False):
    """Place evidence nodes on concentric rings by shortest hop distance."""
    groups = defaultdict(list)
    for u in neighbors:
        groups[hops.get(u)].append(u)

    known = sorted(h for h in groups if h is not None)
    radii = {h: float(h) for h in known}
    if None in groups:
        # Unknown distances get a separately labelled outer ring.
        radii[None] = max(known, default=0) + 1.0

    positions = {target_node: (0.0, 0.0)}
    ring_order = known + ([None] if None in groups else [])
    inner_angles = []
    for h in ring_order:
        nodes = groups[h]
        # Stagger adjacent rings to reduce overlapping influence arrows.
        offset = math.pi / 2 + (math.pi / len(nodes) if h is None or h % 2 == 0 else 0.0)
        spacing = 2 * math.pi / len(nodes)
        if avoid_radial_overlap and inner_angles:
            # Extra contextual nodes can otherwise make an outer-ring
            # influence arrow run directly through an inner-ring node.
            def clearance(candidate):
                return min(
                    abs(math.remainder(candidate + i * spacing - a, 2 * math.pi))
                    for i in range(len(nodes)) for a in inner_angles
                )
            offset = max(
                (offset + spacing * j / 48 for j in range(48)),
                key=clearance
            )
        angles = [offset + i * spacing for i in range(len(nodes))]
        inner_angles.extend(angles)
        for u, angle in zip(nodes, angles):
            positions[u] = (
                radii[h] * math.cos(angle),
                radii[h] * math.sin(angle),
            )

    return positions, radii


def _draw_hop_rings(ax, radii, positions):
    """Draw ring labels in gaps between evidence nodes."""
    def draw_ring(radius, label):
        ax.add_patch(Circle((0, 0), radius, fill=False, linestyle=':',
                            linewidth=1.0, edgecolor='#94a3b8', zorder=0))
        angles = sorted(
            math.atan2(y, x) % (2 * math.pi)
            for x, y in positions.values()
            if math.isclose(math.hypot(x, y), radius)
        )
        if angles:
            # Label the widest gap rather than placing text on a node.
            gaps = list(zip(angles, angles[1:] + [angles[0] + 2 * math.pi]))
            start, end = max(
                gaps,
                key=lambda pair: (
                    round(pair[1] - pair[0], 8),
                    math.cos((pair[0] + pair[1]) / 2)
                )
            )
            angle = (start + end) / 2
        else:
            angle = math.pi / 4

        ax.text(radius * math.cos(angle), radius * math.sin(angle), label,
                fontsize=8, color='#475569', va='center', ha='center',
                bbox=dict(facecolor='white', edgecolor='none', pad=1), zorder=2)

    # Draw intermediate rings even if they contain no retained evidence.
    known_radii = [r for h, r in radii.items() if h is not None]
    for h in range(1, int(max(known_radii, default=0)) + 1):
        draw_ring(h, f'{h}-hop')
    if None in radii:
        draw_ring(radii[None], 'Unreachable')


def visualize_dax_local(
    pruned_gaf, pred_class, class_name, vocab, features,
    mu=None, target_node=None, k_pos=4, k_neg=4, figsize=(19, 6),
    node_clusters=None, edge_index=None, show_graph_edges=False,
    max_nodes_per_hop=None, show_intermediate_nodes=False
):
    """One static figure: input->mu->dist graph | signed features | neighbor influence.

    mu=3 expands only mu_3; other mu remain connected to dist.
    mu='all' expands all mu and aggregates positive/negative feature evidence.
    target_node=global node ID (used in the neighbor panel).
    node_clusters=optional predicted cluster IDs indexed by global node ID.
    edge_index=optional original graph edges [2, E]. If provided, evidence
        nodes are positioned by shortest incoming-hop distance to target_node.
        Without it, the original single-ring layout is used.
    show_graph_edges=True overlays actual graph edges between displayed nodes
        as curved gray lines (requires edge_index). These are context, not traced LRP paths.
    max_nodes_per_hop=optional positive display limit per ring, ranked by
        absolute net relevance. No evidence is removed from the GAF itself.
    show_intermediate_nodes=True adds gray structural connectors so each
        reachable displayed evidence node has a visible shortest path to
        the target. This enables show_graph_edges automatically. Context
        nodes have no displayed relevance score or influence arrow.
        Requires edge_index. The paths are not traced relevance routes.
    """
    if show_intermediate_nodes:
        show_graph_edges = True
    if edge_index is not None and target_node is None:
        raise ValueError('target_node is required when edge_index is supplied')
    if show_graph_edges and edge_index is None:
        raise ValueError('show_graph_edges requires edge_index')
    if max_nodes_per_hop is not None:
        if edge_index is None:
            raise ValueError('max_nodes_per_hop requires edge_index')
        if int(max_nodes_per_hop) != max_nodes_per_hop or max_nodes_per_hop < 1:
            raise ValueError('max_nodes_per_hop must be a positive integer')
        max_nodes_per_hop = int(max_nodes_per_hop)
    if edge_index is not None:
        target_node = int(target_node)
    edges = _collect_core_edges(pruned_gaf)
    root = pruned_gaf.get('dist_root', f'dist_{pred_class}')
    if root not in {v for _, v in edges}:
        root = next((v for _, v in edges if _parse_raw(v) == f'dist_{pred_class}'), None)
    if root is None:
        raise ValueError('No distance argument found')

    def is_mu(arg):
        return _parse_raw(arg).startswith(('encoder.mu_', 'encoder.conv_mu_', 'encoder.z_mu_'))

    mus = sorted({u for u, v in edges if v == root and is_mu(u)})
    if not mus:
        raise ValueError('No mu arguments connected to the distance argument')

    if mu == 'all':
        selected = mus
    elif mu is None:
        selected = [max(mus, key=lambda m: len(token_items_for_filter(pruned_gaf, m, vocab, features)))]
    else:
        selected = [m for m in mus if m == mu or _parse_raw(m) == str(mu)
                    or _parse_raw(m).endswith('_' + str(mu))]
        if not selected:
            raise ValueError(f'Unknown mu {mu!r}; available: {[_parse_raw(m) for m in mus]}')

    # Only input features for selected mu are expanded. Every mu -> dist stays visible.
    links = [(u, v) for u, v in edges if
             (u in mus and v == root) or (v in selected and _is_input(_parse_raw(u)))]
    G = nx.DiGraph()
    G.add_node(root, subset=2, label=f'dist({class_name})')
    for u, v in links:
        raw = _parse_raw(u)
        label = _token_label(_input_idx(raw), vocab, features) if _is_input(raw) else raw
        G.add_node(u, subset=0 if _is_input(raw) else 1, label=label)
        G.add_edge(u, v, attack=(u, v) in pruned_gaf.get('attack', set()))

    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.4, 1],
        height_ratios=[1, 1.2],
        hspace=0.35,
        wspace=0.3
    )
    ax_graph = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])
    # Give the hop-aware panel the full lower row. Preserve the legacy layout.
    ax_neighbor = fig.add_subplot(gs[1, :] if edge_index is not None else gs[1, 0])
    pos = nx.multipartite_layout(G, subset_key='subset')
    colors = ['#fde68a' if n in selected else '#dbeafe' for n in G.nodes]
    nx.draw_networkx_nodes(G, pos, ax=ax_graph, node_size=570, node_color=colors)
    nx.draw_networkx_labels(G, pos, nx.get_node_attributes(G, 'label'), font_size=8, ax=ax_graph)
    for attack, color, style in [(False, '#16a34a', 'solid'), (True, '#dc2626', 'dashed')]:
        elist = [(u, v) for u, v, attr in G.edges(data=True) if attr['attack'] == attack]
        nx.draw_networkx_edges(G, pos, edgelist=elist, ax=ax_graph,
                               edge_color=color, style=style, arrows=True, arrowsize=15, width=1.8)
    ax_graph.set_title(f'Node {target_node} in {class_name}')
    ax_graph.axis('off')

    # Feature bars: support and attack are shown on opposite sides of zero.
    contributions = defaultdict(lambda: [0.0, 0.0])
    for m in selected:
        for label, val, _ in token_items_for_filter(pruned_gaf, m, vocab, features):
            contributions[label][0 if val >= 0 else 1] += abs(val)
    order = sorted(contributions, key=lambda x: sum(contributions[x]), reverse=True)
    chosen_pos = [x for x in order if contributions[x][0] > 0][:k_pos]
    chosen_neg = [x for x in order if contributions[x][1] > 0][:k_neg]
    shown = sorted(set(chosen_pos + chosen_neg), key=lambda x: sum(contributions[x]))
    for i, label in enumerate(shown):
        ax_bar.barh(i, contributions[label][0], color='#16a34a')
        ax_bar.barh(i, -contributions[label][1], color='#dc2626')
    ax_bar.set_yticks(range(len(shown)), shown, fontsize=9)
    ax_bar.axvline(0, color='#64748b', linewidth=0.8)
    ax_bar.set_xlabel('Feature contribution (+ support / − attack)')
    ax_bar.set_title('All μ (aggregate)' if mu == 'all' else _parse_raw(selected[0]))

    # Aggregate terminal evidence. Graph topology is used
    # only to arrange nodes, not to change how their relevance is computed.
    stats = classify_neighbor_influence(pruned_gaf)
    H = nx.DiGraph()
    if target_node is None:
        target_node = 'target'
    H.add_node(target_node)

    # A rare opaque state of the target itself is not a neighboring node.
    # Keep its relevance in stats, but do not draw a self-influence arrow.
    neighbors = sorted(
        (u for u in stats if u != target_node),
        key=lambda u: (-abs(stats[u]['net']), u)
    )
    original_graph = None
    hops = {}
    omitted = 0
    has_neutral = False
    intermediate_nodes = []
    if edge_index is not None:
        original_graph = _original_graph(edge_index, target_node)
        distances = nx.single_source_shortest_path_length(
            original_graph.reverse(copy=False), target_node
        )
        hops = {u: distances.get(u) for u in neighbors}

        # Optional presentation-only limit; do not mutate the GAF or stats.
        if max_nodes_per_hop is not None:
            counts = defaultdict(int)
            kept = []
            for u in neighbors:
                h = hops[u]
                if counts[h] < max_nodes_per_hop:
                    kept.append(u)
                    counts[h] += 1
            omitted = len(neighbors) - len(kept)
            neighbors = kept

        # Add only the missing nodes required for a shortest structural
        # route. They are not new arguments and do not affect the scores.
        if show_intermediate_nodes:
            intermediate_nodes = _find_intermediate_nodes(
                original_graph, target_node, neighbors, distances
            )
            hops.update({u: distances[u] for u in intermediate_nodes})

    if neighbors:
        if edge_index is not None:
            positions, radii = _hop_layout(
                neighbors + intermediate_nodes, hops, target_node,
                avoid_radial_overlap=show_graph_edges
            )
            _draw_hop_rings(ax_neighbor, radii, positions)
            outer_radius = max(radii.values())
            ax_neighbor.set_aspect('equal')
        else:
            positions = {target_node: (0.0, 0.0)}
            for i, node in enumerate(neighbors):
                angle = 2 * math.pi * i / len(neighbors)
                positions[node] = (math.cos(angle), math.sin(angle))

        for node in neighbors:
            H.add_edge(node, target_node, polarity=stats[node]['label'])

        # Gray edges are only original graph connections between displayed
        # nodes. Their directions are suppressed to distinguish them from
        # relevance arrows. They are NOT recovered message-passing paths.
        if show_graph_edges:
            displayed_nodes = set(H.nodes) | set(intermediate_nodes)
            context = original_graph.subgraph(displayed_nodes).to_undirected()
            # Force FancyArrowPatch rendering so connectionstyle works even
            # for undirected edges. arrowstyle='-' draws no arrowhead.
            # Curved structural edges remain distinct from the straight
            # signed influence arrows, including overlapping endpoint pairs.
            nx.draw_networkx_edges(
                context, positions, ax=ax_neighbor, arrows=True,
                arrowstyle='-', connectionstyle='arc3,rad=0.25',
                edge_color='#94a3b8', width=2.3, alpha=0.9
            )

            # Gray nodes are structural context only: draw the node ID
            # (and optional cluster), without a signed relevance score.
            if intermediate_nodes:
                context_labels = {}
                for u in intermediate_nodes:
                    label = str(u)
                    if node_clusters is not None:
                        label += f' (C{int(node_clusters[u])})'
                    context_labels[u] = f'{label}\nContext'
                nx.draw_networkx_nodes(
                    context, positions, nodelist=intermediate_nodes,
                    ax=ax_neighbor, node_size=520, node_color='#e5e7eb',
                    edgecolors='#94a3b8', linewidths=1.0
                )
                nx.draw_networkx_labels(
                    context, positions, context_labels,
                    font_size=8, font_color='#475569', ax=ax_neighbor
                )

        # Cluster assignments are contextual labels only.
        target_label = f'Target\n{target_node}'
        if node_clusters is not None:
            target_label += f' (C{int(pred_class)})'
        labels = {target_node: target_label}
        for u in neighbors:
            label = str(u)
            if node_clusters is not None:
                label += f' (C{int(node_clusters[u])})'
            labels[u] = f'{label}\n{stats[u]["net"]:+.3g}'

        max_net = max(abs(stats[u]['net']) for u in neighbors) or 1.0
        sizes = [1000 if u == target_node else 380 + 550 * abs(stats[u]['net']) / max_net
                 for u in H.nodes]
        nx.draw_networkx_nodes(
            H, positions, ax=ax_neighbor, node_size=sizes,
            node_color=['#fde68a' if u == target_node else '#dbeafe' for u in H.nodes]
        )
        nx.draw_networkx_labels(H, positions, labels, font_size=8, ax=ax_neighbor)

        for polarity, color, style in [
            ('support', '#16a34a', 'solid'),
            ('attack', '#dc2626', 'dashed'),
            ('neutral', '#64748b', 'dotted'),
        ]:
            edgelist = [(u, v) for u, v, attr in H.edges(data=True)
                        if attr['polarity'] == polarity]
            if edgelist:
                has_neutral = has_neutral or polarity == 'neutral'
                nx.draw_networkx_edges(
                    H, positions, edgelist=edgelist, ax=ax_neighbor,
                    arrows=True, arrowsize=16, edge_color=color, style=style,
                    width=2.0, min_source_margin=10, min_target_margin=12
                )

        if edge_index is not None:
            # Include outer-ring labels and arrowheads within the axes.
            limit = outer_radius + max(0.45, 0.18 * outer_radius)
            ax_neighbor.set_xlim(-limit, limit)
            ax_neighbor.set_ylim(-limit, limit)
    else:
        ax_neighbor.text(.5, .5, 'No neighbor arguments', ha='center', va='center',
                         transform=ax_neighbor.transAxes)

    title = f'Neighbor influence on node {target_node}\n(net signed contribution)'
    if edge_index is not None:
        title += '\nRings: shortest incoming-hop distance'
    if node_clusters is not None:
        title += ' | C = predicted cluster'
    if omitted:
        title += f' | {omitted} evidence scores not displayed'
    if intermediate_nodes:
        title += '\nGray nodes: structural context, not traced relevance paths'
    ax_neighbor.set_title(title)
    ax_neighbor.axis('off')

    # Legend applies to both the argument and influence graphs.
    handles = [
        Line2D([0], [0], color='#16a34a', lw=2, label='Support'),
        Line2D([0], [0], color='#dc2626', lw=2, ls='--', label='Attack'),
    ]
    if has_neutral:
        handles.append(Line2D([0], [0], color='#64748b', lw=2,
                              ls=':', label='Net zero'))
    if show_graph_edges:
        handles.append(Line2D([0], [0], color='#94a3b8', lw=2.3,
                              label='Original graph edge'))
    if intermediate_nodes:
        handles.append(Line2D([0], [0], marker='o', linestyle='none',
                              markerfacecolor='#e5e7eb', markeredgecolor='#94a3b8',
                              markersize=8, label='Context node (no score shown)'))
    fig.legend(handles=handles, loc='lower center', ncol=len(handles),
               frameon=False, bbox_to_anchor=(0.5, 0.005))
    if edge_index is not None:
        fig.subplots_adjust(left=0.06, right=0.96, bottom=0.07, top=0.94)
    else:
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    plt.show()
    
    return G
