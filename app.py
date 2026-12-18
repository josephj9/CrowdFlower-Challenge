import csv
import json
import re
import string
from html import escape
from pathlib import Path
from statistics import mean
import plotly.graph_objects as go
import streamlit as st
from src.metrics import NDCG_TOLERANCE
from src.preprocess import tokenize
from src.scoring import explain_scores


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "evaluation"
SYSTEMS = {
    "S0": ("Body", "#7298ED"),
    "S1": ("Fields", "#4DB6A4"),
    "S2": ("Proximity", "#A690DF"),
    "title_only": ("Title-only", "#C8A066"),
}
PAGES = ["Rankings", "Inspector", "Research", "Results"]
SPLITS = ("development", "evaluation")
INK, SECONDARY, GRID = "#E4E4E7", "#ABAEB8", "#2B2E34"
GAIN, LOSS = "#5BC89A", "#F08087"
FONT = "IBM Plex Sans, Segoe UI, Arial, sans-serif"
PUNCTUATION = re.compile(f"[{re.escape(string.punctuation)}]")


def config_values():
    return json.loads((RESULTS / "config.json").read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        yield from csv.DictReader(source)


def result_rows(split, filename):
    yield from read_rows(RESULTS / split / filename)
    for row in read_rows(RESULTS / "bonus" / split / filename):
        if row["system"] == "title_only":
            yield row


@st.cache_data(show_spinner=False)
def load_queries(split):
    queries = {}

    for row in read_rows(RESULTS / split / "query_diagnostics.csv"):
        queries[row["query_id"]] = {
            "diagnostics": row,
            "products": {},
            "metrics": {},
            "rankings": {system: {} for system in SYSTEMS},
        }

    path = ROOT / "data" / "processed" / f"{split}.jsonl"
    with path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            query = queries[record["query_id"]]
            query["terms"] = record["query_terms"]
            query["products"][record["document_id"]] = record

    for row in result_rows(split, "per_query.csv"):
        query = queries[row["query_id"]]
        query["metrics"][row["system"]] = (float(row["ndcg_at_10"]), float(row["mrr_at_10"]))

    for row in result_rows(split, "rankings.csv"):
        query = queries[row["query_id"]]
        query["rankings"][row["system"]][row["doc_id"]] = {
            "rank": int(row["rank"]),
            "score": float(row["score"]),
        }

    return queries


def system_label(system):
    name, color = SYSTEMS[system]
    label = name if system == "title_only" else f"{system} {name}"
    return f'<span class="system" style="color:{color}">{label}</span>'


def performance_table(query, systems):
    rows = []

    for system in systems:
        color = SYSTEMS[system][1]
        cells = []
        for value in query["metrics"][system]:
            cells.append(f"""
                <td><div class="metric">
                    <div class="track"><div style="width:{value * 100}%;background:{color}"></div></div>
                    <span>{value:.4f}</span>
                </div></td>
            """)

        bonus = ' <small>Bonus</small>' if system == "title_only" else ""
        rows.append(f'<tr><td>{system_label(system)}{bonus}</td>{"".join(cells)}</tr>')

    return f"""
        <table class="performance">
            <thead><tr><th>System</th><th>nDCG@10</th><th>MRR@10</th></tr></thead>
            <tbody>{"".join(rows)}</tbody>
        </table>
    """


def choose_product(doc_id):
    state = st.session_state
    state.document_id = doc_id
    state[f"product_{state.query_id}"] = doc_id


def ranking_header(system):
    st.html(f"""
        <h3>{system_label(system)}</h3>
        <div class="rank-header"><span>#</span><span>Product</span>
            <span>Score</span><span title="Human relevance (1–4)">Rating</span></div>
    """)


def ranking_row(query, system, doc_id, result, selected_id):
    product = query["products"][doc_id]
    title = PUNCTUATION.sub(r"\\\g<0>", product["cleaned_title"] or "Untitled")
    selected = "selected" if doc_id == selected_id else "row"

    with st.container(key=f"ranking_cell_{system}_{doc_id}", gap=None):
        st.html(f'<div class="compact-system">{system_label(system)} <small>Score · Rating</small></div>')
        with st.container(horizontal=True, gap=None, vertical_alignment="center", key=f"{selected}_{system}_{doc_id}"):
            st.html(f'<div class="rank">{result["rank"]}</div>', width=24)
            st.button(f"{title}  \n`ID {doc_id}`", type="tertiary", width="stretch",
                      key=f"pick_{system}_{doc_id}", on_click=choose_product, args=(doc_id,))
            st.html(f"""
                <div class="rank-values">
                    <span>{result['score']:.6f}</span>
                    <span>{product['median_relevance']}</span>
                </div>
            """, width=105)


def movement_chart(query, systems, doc_id):
    results = [query["rankings"][system][doc_id] for system in systems]
    ranks = [result["rank"] for result in results]
    scores = [result["score"] for result in results]
    labels = []
    colors = []

    for system, score in zip(systems, scores):
        name, color = SYSTEMS[system]
        colors.append(color)
        label = name if system == "title_only" else system
        labels.append(f'<b style="color:{color}">{label}</b><br>{score:.6f}')

    figure = go.Figure(go.Scatter(
        x=list(range(len(systems))), y=ranks, mode="lines+markers+text",
        line=dict(color="#8da4cb", width=1.5),
        marker=dict(color=colors, size=10),
        text=[f"<b>#{rank}</b>" for rank in ranks],
        textposition="top center",
        textfont=dict(color=colors, size=14),
        customdata=scores,
        hovertemplate="Rank %{y}<br>Score %{customdata:.6f}<extra></extra>"
    ))


  
    worst = max(5, max(ranks))
    step = next((value for value in (1, 2, 5, 10) if worst <= 5 * value), 20)
    ticks = [1] + list(range(max(2, step), worst + 1, step))

    figure.update_yaxes(
        range=[worst + 0.12 * worst, 1 - 0.32 * worst],
        tickvals=ticks, gridcolor=GRID, zeroline=False,
        tickfont=dict(color=SECONDARY, size=11), fixedrange=True
    )
    figure.update_xaxes(
        tickvals=list(range(len(systems))), ticktext=labels, tickangle=0,
        range=[-0.5, len(systems) - 0.5], ticklabeloverflow="allow", fixedrange=True,
        showgrid=False, zeroline=False, tickfont=dict(color=SECONDARY, size=12)
    )
    figure.update_layout(showlegend=False, margin=dict(l=24, r=4, t=0, b=40))
    return figure


def navigation():
    with st.sidebar:
        st.html('<div class="brand">Investigating Product Search Relevance</div>')
        return st.radio("Navigation", PAGES, key="navigation", label_visibility="collapsed")


def select_split(page):
    state = st.session_state
    if "split_picker" not in state:
        state.split_picker = state.get("split", "evaluation").capitalize()

    with st.container(horizontal=True, vertical_alignment="center", key="heading"):
        st.html(f"<h1>{page}</h1>", width="content")
        split = st.radio("Dataset split", ["Development", "Evaluation"],
                         horizontal=True, label_visibility="collapsed", key="split_picker").lower()

    state.split = split
    return split


def select_query(page):
    state = st.session_state
    split = select_split(page)
    queries = load_queries(split)

    if not queries:
        st.caption("No queries in this split.")
        st.stop()

    query_ids = list(queries)
    current = state.get("query_id")

    picker, product = st.columns([2, 4])

    key = f"query_{split}"
    if key not in state and current in queries:
        state[key] = current
    query_id = picker.selectbox(
        "Search query", query_ids,
        format_func=lambda qid: f"{qid}  ·  {queries[qid]['diagnostics']['query']}",
        key=key
    )
    query = queries[query_id]

    if current != query_id:
        state.document_id = None
        state.show_all = False
    state.query_id = query_id

    if not query["products"]:
        st.caption("No candidates for this query.")
        st.stop()

    with product:
        select_product(query)
    return query


def select_product(query):
    products = query["products"]
    doc_ids = sorted(products, key=lambda doc: query["rankings"]["S0"][doc]["rank"])
    state = st.session_state
    key = f"product_{state.query_id}"
    if key not in state and state.get("document_id") in products:
        state[key] = state.document_id

    doc_id = st.selectbox("Product", doc_ids,
                          format_func=lambda doc: f"{doc}  ·  {products[doc]['cleaned_title']}", key=key)
    state.document_id = doc_id


def toggle_candidates():
    st.session_state.show_all = not st.session_state.get("show_all", False)


def ranking_explorer(query):
    selected_id = st.session_state.document_id
    count = len(query["products"])
    show_all = st.session_state.get("show_all", False)

    with st.container(key="comparison_summary"):
        performance, movement = st.columns([1, 1.2], gap="medium")
        with performance:
            st.html("<h2>Query performance</h2>" + performance_table(query, SYSTEMS))
        with movement:
            st.html("<h2>Rank movement</h2>")
            lab_chart(movement_chart(query, SYSTEMS, selected_id), 156)

    st.html("""
        <div class="comparison">
            <h2>Ranking comparison</h2>
            <small>Human relevance (1–4)</small>
        </div>
    """)
    ordered = [sorted(query["rankings"][system].items(), key=lambda item: item[1]["rank"])
               for system in SYSTEMS]
    with st.container(key="rankings", gap=None):
        with st.container(key="ranking_headers"):
            for column, system in zip(st.columns(4, gap="small"), SYSTEMS):
                with column:
                    ranking_header(system)
        for rank, entries in enumerate(zip(*ordered), start=1):
            if not show_all and rank > 10:
                break
            with st.container(key=f"ranking_row_{rank}", gap=None):
                for column, system, (doc_id, result) in zip(st.columns(4, gap="small", vertical_alignment="center"), SYSTEMS, entries):
                    with column:
                        ranking_row(query, system, doc_id, result, selected_id)
    if count > 10:
        label = "Show top 10" if show_all else f"Show all {count} candidates"
        st.button(label, on_click=toggle_candidates)


def product_overview(product):
    st.html(f"""
        <div class="overview">
            <div><small>Document {escape(product['document_id'])}</small>
                <h2>{escape(product['cleaned_title'])}</h2></div>
            <div><small>Human relevance</small><strong>{product['median_relevance']} / 4</strong></div>
        </div>
    """)


def product_rankings(results):
    rows = []
    for system, result in results.items():
        movement = "—"
        if system in ("S1", "S2"):
            previous = "S0" if system == "S1" else "S1"
            change = results[previous]["rank"] - result["rank"]
            movement = "Same rank"
            if change > 0:
                movement = f'<span class="rise">↑ {change}</span>'
            elif change < 0:
                movement = f'<span class="fall">↓ {-change}</span>'
            movement += f" vs {previous}"
        rows.append(f"""
            <tr><td>{system_label(system)}</td><td>#{result['rank']}</td>
                <td>{result['score']:.6f}</td>
                <td>{movement}</td></tr>
        """)
    st.html(f"""
        <h2>Ranking results</h2>
        <table class="evidence-table results">
            <thead><tr><th>System</th><th>Rank</th><th>Score</th><th>Rank change</th></tr></thead>
            <tbody>{"".join(rows)}</tbody>
        </table>
    """)


def contribution_chart(scores):
    body = scores["B"]
    title = scores["weighted_title"]
    increase = scores["S2"] - scores["S1"]
    parts = [
        ("Body", "S0", [body, body, body]),
        ("Weighted title", "S1", [0, title, title]),
        ("Proximity", "S2", [0, 0, increase]),
    ]

    figure = go.Figure()
    for label, system, values in parts:
        figure.add_bar(
            name=label, x=values, y=["S0", "S1", "S2"], orientation="h",
            marker_color=SYSTEMS[system][1],
            hovertemplate=label + " · %{x:.6f}<extra></extra>",
        )

    if (scores["S2"] == 0):
        figure.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", text="All three contributions are zero", showarrow=False)

    figure.update_xaxes(rangemode="tozero", fixedrange=True, nticks=5, gridcolor=GRID, visible=scores["S2"] > 0)
    figure.update_yaxes(autorange="reversed", fixedrange=True, ticksuffix="  ", showgrid=False)
    figure.update_layout(barmode="stack", bargap=0.48, margin=dict(l=32, r=16, t=0, b=24), showlegend=False)

    return figure


def rank_outcome(previous, current):
    if previous == current:
        return "the rank stays the same"
    return "the product moves up" if current < previous else "other products move ahead"


def ranking_explanation(product, scores, results, rankings):
    sentences = []
    if not product["body_length"]:
        sentences.append("The description is empty, so S0 scores zero.")
    elif not scores["body_matched_terms"]:
        sentences.append("No query term matches a description token, so S0 scores zero.")
    else:
        matched = len(scores["body_matched_terms"])
        total = len(product["query_terms"])
        if total == 1:
            sentences.append("The description matches the query term.")
        else:
            sentences.append(f"The description matches {matched} of {total} distinct query terms.")

    if scores["title_matched_terms"]:
        matched = ", ".join(f"“{term}”" for term in scores["title_matched_terms"])
        outcome = rank_outcome(results["S0"]["rank"], results["S1"]["rank"])
        sentences.append(f"Title matches for {matched} raise the S1 score and {outcome}.")
    else:
        sentences.append("No exact title token matches, so the S1 score equals S0.")

    if scores["shortest_window"]:
        length = scores["shortest_window"]["length"]
        outcome = rank_outcome(results["S1"]["rank"], results["S2"]["rank"])
        sentences.append(f"The {length}-token window boosts S2 and {outcome}.")
    else:
        sentences.append("Without a complete multi-term window, the S2 score equals S1.")

    tied = []

    for system, result in results.items():
        if result["score"] == 0:
            zeros = sum(item["score"] == 0 for item in rankings[system].values())
            if zeros > 1:
                tied.append("title-only" if system == "title_only" else system)

    if tied:
        sentences.append(f"Zero-score ties in {', '.join(tied)} use document IDs sorted as strings.")

    return " ".join(sentences)


def show_calculations(product, scores, config):
    weight = config["title_weight"]
    proximity_lambda = config["proximity_lambda"]

    # A zero S1 has no body hits and therefore no proximity boost
    multiplier = scores["S2"] / scores["S1"] if scores["S1"] else 1.0

    with st.expander("Scoring formulas and substitutions"):
        st.caption(f"Relevance grade for evaluation = {product['median_relevance']} − 1 = {product['relevance']}.")
        st.caption("Q contains the distinct query terms. Frequencies follow the table order. Values are rounded for display.")

        for symbol, field, length, offset in (
            ("B", "body", product["body_length"], 500),
            ("T", "title", len(product["title_tokens"]), 10)
        ):
            frequencies = scores[f"{field}_frequencies"].values()
            logs = " + ".join(f"ln(1 + {frequency})" for frequency in frequencies)
            st.markdown(
                f"**{field.capitalize()} feature** · "
                rf"${symbol} = \sum_{{t \in Q}} \frac{{\ln(1 + tf_{{{field}}}(t))}}{{L_{{{field}}} + {offset}}}$"
            )
            st.text(f"{symbol} = ({logs}) / ({length} + {offset}) = {scores[symbol]:.6f}")


        st.markdown("**C** · Proximity feature")
        window = scores["shortest_window"]
        if window:
            st.text(f"C = |Q| / (end − start + 1)\n"
                    f"  = {len(product['query_terms'])} / ({window['end']} − {window['start']} + 1)"
                    f" = {scores['C']:.6f}")
        else:
            st.text("C = 0 because there is no valid multi-term window.")

        st.markdown("**Frozen weights and final scores**")
        st.text(
            f"Title weight wₜ = {weight}     Anchor weight = {config['anchor_weight']}     λ = {proximity_lambda}\n"
            f"Weighted title = {weight} × {scores['T']:.6f} = {scores['weighted_title']:.6f}\n"
            f"Multiplier = 1 + λ × C = 1 + {proximity_lambda} × {scores['C']:.6f} = {multiplier:.6f}\n\n"
            f"S0 = B = {scores['S0']:.6f}\n"
            f"S1 = B + wₜ × T = {scores['B']:.6f} + {scores['weighted_title']:.6f} = {scores['S1']:.6f}\n"
            f"S2 = S1 × (1 + λ × C) = {scores['S1']:.6f} × {multiplier:.6f} = {scores['S2']:.6f}\n"
            f"Proximity increase = S2 − S1 = {scores['S2'] - scores['S1']:.6f}\n"
            f"Title-only = T = {scores['title_only']:.6f}"
        )


def term_table(scores):
    rows = []

    for term, positions in scores["body_hits"].items():
        cells = []
        for field in ("title", "body"):
            count = scores[f"{field}_frequencies"][term]
            status = "Matched" if count else "Missing"
            cells.append(f'<td>{count} <span class="{status.lower()}">{status}</span></td>')
        hits = ", ".join(str(position) for position in positions) or "—"
        rows.append(f'<tr><td>{escape(term)}</td>{"".join(cells)}<td>{hits}</td></tr>')

    st.html(f"""
        <h2>Query-term matches</h2>
        <div class="term-scroll"><table class="evidence-table">
            <thead><tr><th>Distinct term</th><th>Title</th><th>Description</th>
                <th>Description positions</th></tr></thead>
            <tbody>{"".join(rows)}</tbody>
        </table></div>
    """)


def proximity_window(product, scores):
    window = scores["shortest_window"]
    count = len(product["query_terms"])
    st.html("<h2>Shortest proximity window</h2>")

    if window is None:
        reasons = []
        if not product["body_length"]:
            reasons.append("The description is empty.")
        elif scores["body_missing_terms"]:
            missing = ", ".join(f"“{term}”" for term in scores["body_missing_terms"])
            reasons.append(f"The description is missing {missing}.")
        if (count < 2):
            reasons.append("Proximity requires at least two distinct query terms.")
        st.html(f'<p class="window-reason"><b>C = 0</b> · {escape(" ".join(reasons))}</p>')
        return

    start, end = window["start"], window["end"]
    tokens = tokenize(product["cleaned_description"])
    context = []

    for position in range(max(0, start - 3), min(len(tokens), end + 4)):
        token = tokens[position]
        style = "context"
        if (start <= position <= end):
            style = "hit" if token in scores["body_hits"] else "between"
        context.append(f'<span class="{style}">{escape(token)}<small>{position}</small></span>')

    st.html(f"""
        <div class="window-summary">
            <span>Start <b>{start}</b></span><span>End <b>{end}</b></span>
            <span>Length <b>{window['length']}</b></span><span>Distinct terms <b>{count}</b></span>
            <b>C = {scores['C']:.6f}</b>
        </div>
        <div class="tokens">{"".join(context)}</div>
    """)


def show_source_text(product):
    with st.expander("Original and cleaned product text"):
        for field in ("title", "description"):
            original = product[f"original_{field}"]
            cleaned = product[f"cleaned_{field}"]
            status = "Changed by cleaning" if original != cleaned else "Unchanged"
            st.markdown(f"**{field.capitalize()}** · {status}")
            original_column, cleaned_column = st.columns(2)

            for column, label, value in (
                (original_column, "Original", original),
                (cleaned_column, "Cleaned", cleaned),
            ):
                column.caption(label)
                if value:
                    column.code(value, language=None, wrap_lines=True, height="content")
                else:
                    column.text(f"Missing {field}")
        st.caption("Title tokens")
        st.text(" · ".join(product["title_tokens"]))


def evidence_inspector(query):
    doc_id = st.session_state.document_id
    product = query["products"][doc_id]
    config = config_values()
    scores = explain_scores(product, config["title_weight"], config["proximity_lambda"])
    results = {name: query["rankings"][name][doc_id] for name in SYSTEMS}

    with st.container(key="inspector"):
        product_overview(product)
        left, right = st.columns([1, 1.15], gap="medium")
        with left:
            product_rankings(results)
        with right:
            st.html("<h2>Score contributions</h2>")
            lab_chart(contribution_chart(scores), 140)

            parts = [
                ("S0", "Body", scores["B"]),
                ("S1", "Weighted title", scores["weighted_title"]),
                ("S2", "Proximity", scores["S2"] - scores["S1"]),
            ]
            legend = "".join(
                f'<span style="color:{SYSTEMS[system][1]}">{label} <b>{value:.6f}</b></span>'
                for system, label, value in parts
            )
            st.html(f'<div class="contributions">{legend}</div>')

        explanation = ranking_explanation(product, scores, results, query["rankings"])
        st.html(f'<div class="explanation">{escape(explanation)}</div>')

    with st.container(key="inspector_terms"):
        term_table(scores)
    with st.container(key="inspector_window"):
        proximity_window(product, scores)
    show_source_text(product)


GROUP_COLORS = {"A": "#9CB9CE", "B": "#D4ADC9"}
TITLE_GAIN = "mean_s1_minus_s0_ndcg_at_10"
PROX_GAIN = "mean_s2_minus_s1_ndcg_at_10"


def coverage_groups(split):
    groups = {}

    for row in read_rows(RESULTS / split / "diagnostic_groups.csv"):
        count = int(row["num_queries"])
        if count:
            groups[row["group"]] = {
                key: float(value) for key, value in row.items()
                if key not in ("dataset", "split", "group")
            }

    for row in read_rows(RESULTS / "bonus" / split / "diagnostic_groups.csv"):
        if row["group"] in groups and int(row["num_queries"]):
            groups[row["group"]].update({
                key: float(value) for key, value in row.items() if key.startswith("title_only")
            })

    return groups


def lab_chart(fig, height=300):
    if not fig.layout.margin.to_plotly_json():
        fig.update_layout(margin=dict(l=32, r=16, t=12, b=28))
        fig.update_xaxes(automargin=True, title_standoff=8)
        fig.update_yaxes(automargin=True, title_standoff=8)

    fig.update_layout(
        template="none", height=height,
        font=dict(family=FONT, size=13, color=SECONDARY),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", traceorder="normal"),
        hoverlabel=dict(bgcolor="#202227", bordercolor=GRID, font_color=INK),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=SECONDARY)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=SECONDARY)
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False, "displaylogo": False})


def performance_chart(scopes, systems, key):
    metric = st.radio("Mean performance", ["nDCG@10", "MRR@10"], horizontal=True, label_visibility="collapsed", key=key)
    field = "mean_ndcg_at_10" if metric == "nDCG@10" else "mrr_at_10"
    fig = go.Figure()

    for system in systems:
        name, color = SYSTEMS[system]
        values = [row.get(f"{system.lower()}_{field}") for row in scopes.values()]
        fig.add_bar(
            name=name if system == "title_only" else f"{system} {name}",
            x=list(scopes), y=values, marker_color=color,
            text=[f"{v:.4f}" if v is not None else "" for v in values],
            textposition="outside", textfont_color=INK, textangle=0,
            hovertemplate="%{x}<br>%{y:.4f}",
        )
    fig.update_layout(barmode="group", uniformtext=dict(minsize=10, mode="hide"))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(range=[0, 1.14], tickformat=".1f")
    lab_chart(fig, 260)


def signed(value):
    status = outcome(value)
    style = {"Improvement": "rise", "Decline": "fall", "Unchanged": ""}[status]
    label = "0.0000" if status == "Unchanged" else f"{value:+.4f}"
    return f'<span class="{style}">{label}</span>'


def coverage_comparison(groups, queries):
    if not groups:
        st.caption("No queries in either coverage group.")
        return

    left, right = st.columns([1, 1.5], gap="medium")
    with left:
        st.html("<h2>Mean title gain</h2><small>S1 − S0 · nDCG@10</small>")
        maximum = max(abs(row[TITLE_GAIN]) for row in groups.values()) or 1
        for group, row in groups.items():
            gain = row[TITLE_GAIN]
            color = GAIN if gain >= 0 else LOSS
            st.html(f"""
                <div class="gain"><b>Group {group}</b><small>{int(row['num_queries'])} queries</small>
                    <strong>{signed(gain)}</strong></div>
                <div class="track"><div style="width:{abs(gain)/maximum:.3%};background:{color}"></div></div>
            """)
        if "A" in groups and "B" in groups:
            gap = groups["B"][TITLE_GAIN] - groups["A"][TITLE_GAIN]
            st.html(f'<div class="gap">Difference in mean gain (B − A) &nbsp; {signed(gap)}</div>')
        else:
            st.caption("Both groups need queries for a comparison.")
    with right:
        performance_chart({f"Group {g}": r for g, r in groups.items()}, SYSTEMS, "lab_metric")

    with st.expander("Group statistics"):
        st.caption("Mean nDCG@10 changes · Absolute changes include gains and losses.")
        st.dataframe([{
            "Group": g, "Queries": int(row["num_queries"]),
            "S1 − S0": f"{row[TITLE_GAIN]:+.4f}", "S2 − S1": f"{row[PROX_GAIN]:+.4f}",
            "Mean |S1 − S0|": f"{row[TITLE_GAIN.replace('mean_', 'mean_absolute_')]:.4f}",
            "Mean |S2 − S1|": f"{row[PROX_GAIN.replace('mean_', 'mean_absolute_')]:.4f}",
        } for g, row in groups.items()], hide_index=True)
    with st.expander("Coverage diagnostics"):
        diagnostics(queries)


def query_scatter(queries, missing=False):
    fig = go.Figure()
    if not missing:
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, layer="below", line=dict(color="#8493ac", dash="dash"))

    for group, color in GROUP_COLORS.items():
        x, y, labels = [], [], []
        for qid, query in queries.items():
            d = query["diagnostics"]
            if d["group"] != group:
                continue
            s0, s1 = query["metrics"]["S0"][0], query["metrics"]["S1"][0]
            percentage = float(d["missing_description_percentage"])
            x.append(percentage if missing else s0)
            y.append(s1 - s0 if missing else s1)
            labels.append(
                f"<b>{qid} · {escape(d['query'])}</b><br>"
                f"Group {group} · {d['candidate_count']} candidates<br>"
                f"Missing descriptions {percentage:.1f}%<br>"
                f"S0 {s0:.4f} · S1 {s1:.4f}<br>S1 − S0 {s1 - s0:+.4f}"
            )

        if labels:
            fig.add_scatter(
                name=f"Group {group}", mode="markers", x=x, y=y,
                marker=dict(size=9, color=color, opacity=0.78, line=dict(width=1, color=GRID)),
                text=labels, hovertemplate="%{text}<extra></extra>",
            )

    if missing:
        fig.update_xaxes(title="Missing descriptions", ticksuffix="%")
        fig.update_yaxes(title="S1 − S0 nDCG@10")
    else:
        fig.update_xaxes(title="S0 nDCG@10", range=[-0.03, 1.03], constrain="domain")
        fig.update_yaxes(title="S1 nDCG@10", range=[-0.03, 1.03], scaleanchor="x", scaleratio=1, constrain="domain")

    return fig


def diagnostics(queries):
    chart = st.selectbox("Diagnostic chart", ["Missing descriptions vs title gain", "Title gain distribution", "Title coverage distribution"])
    show_coverage = chart == "Title coverage distribution"
    distribution = "mean_title_term_coverage" if show_coverage else "s1_minus_s0_ndcg_at_10"

    fields = {
        "Missing descriptions": "missing_description_percentage",
        "Title coverage": "mean_title_term_coverage",
        "Complete body share": "complete_body_proportion",
        "Distinct terms": "query_length",
        "Zero proximity share": "zero_proximity_proportion",
    }
    rows = []
    boxes = go.Figure()

    for group, color in GROUP_COLORS.items():
        items = [q["diagnostics"] for q in queries.values() if q["diagnostics"]["group"] == group]
        if not items:
            continue

        averages = {"Group": group}
        for label, key in fields.items():
            value = mean(float(d[key]) for d in items)
            if key == "missing_description_percentage":
                value /= 100
            averages[label] = f"{value:.1f}" if key == "query_length" else f"{value:.1%}"
        rows.append(averages)
        boxes.add_box(
            name=f"Group {group}", marker_color=color, boxpoints="all",
            y=[float(d[distribution]) for d in items],
            text=[d["query_id"] for d in items]
        )

    st.dataframe(rows, hide_index=True)
    if chart == "Missing descriptions vs title gain":
        lab_chart(query_scatter(queries, missing=True))
    else:
        boxes.update_yaxes(title="Mean title-term coverage" if show_coverage else "S1 − S0 nDCG@10")
        boxes.update_yaxes(hoverformat=".1%" if show_coverage else ".4f")
        boxes.update_layout(showlegend=False)
        lab_chart(boxes)


def open_query(page, split, qid, doc_id=None):
    state = st.session_state
    state.navigation = page
    state.split = split
    state.split_picker = split.capitalize()
    if state.get("query_id") != qid:
        state.show_all = False
    state.query_id = qid
    state[f"query_{split}"] = qid
    state.document_id = doc_id


def outcome(delta):
    if delta > NDCG_TOLERANCE:
        return "Improvement"
    if delta < -NDCG_TOLERANCE:
        return "Decline"
    return "Unchanged"


def query_analysis(split, queries, bonus=False):
    if bonus:
        labels = {"Improvement": "Title-only wins", "Decline": "S1 wins", "Unchanged": "Unchanged"}
        change = st.selectbox("Title-only vs S1", ["All", *labels], format_func=lambda x: labels.get(x, x))
        group = length = "All"
    else:
        a, b, c = st.columns(3)
        group = a.selectbox("Coverage group", ["All", "A", "B"])
        change = b.selectbox("S1 vs S0", ["All", "Improvement", "Decline", "Unchanged"])
        lengths = sorted({int(q["diagnostics"]["query_length"]) for q in queries.values()})
        length = c.selectbox("Distinct terms", ["All", *lengths])

    selected = {}
    rows = []
    for qid, query in queries.items():
        d = query["diagnostics"]
        metrics = query["metrics"]
        delta = (
            metrics["title_only"][0] - metrics["S1"][0] if bonus
            else metrics["S1"][0] - metrics["S0"][0]
        )

        if group != "All" and group != d["group"]:
            continue
        if change != "All" and outcome(delta) != change:
            continue
        if length != "All" and length != int(d["query_length"]):
            continue

        selected[qid] = query
        row = {
            "ID": qid, "Query": d["query"], "Group": d["group"],
            "S0": metrics["S0"][0], "S1": metrics["S1"][0]
        }
        if bonus:
            row.update({"Title-only": metrics["title_only"][0], "Title-only − S1": delta})
        else:
            row.update({"S2": metrics["S2"][0], "S1 − S0": delta})
        rows.append(row)

    if not rows:
        st.info("No matching queries. Try a broader filter.")
        return

    if bonus:
        query_table(rows, split, f"ablation_{change}")
    else:
        with st.container(key="analysis"):
            plot, table = st.columns([0.39, 0.61], gap="medium")
            with plot:
                lab_chart(query_scatter(selected), 408)
            with table:
                query_table(rows, split, f"{group}_{change}_{length}")


def query_table(rows, split, filters):
    count = "1 query" if len(rows) == 1 else f"{len(rows)} queries"
    st.caption(f"{count} · nDCG@10 · Select a row to explore its rankings.")
    columns = {
        "ID": st.column_config.TextColumn(width=54),
        "Query": st.column_config.TextColumn(width=116),
        "Group": st.column_config.TextColumn(width=58),
    }

    for name in list(rows[0])[3:]:
        delta = "−" in name
        columns[name] = st.column_config.NumberColumn(format="%+.4f" if delta else "%.4f",
                                                      width=120 if "Title" in name else 80 if delta else 64)

    event = st.dataframe(
        rows, hide_index=True, height="auto" if len(rows) <= 9 else 352,
        selection_mode="single-row", on_select="rerun", column_config=columns,
        key=f"results_{split}_{filters}"
    )
    qid = rows[event.selection.rows[0]]["ID"] if event.selection.rows else None

    with st.container(horizontal=True, vertical_alignment="center"):
        st.button("Explore selected query", key=f"explore_{filters}", disabled=qid is None,
                  on_click=open_query, args=("Rankings", split, qid))
        if qid:
            st.text(f"{qid} · {rows[event.selection.rows[0]]['Query']}")


def ablation(split, groups, summary, queries):
    st.html("<h2>Title-only ablation</h2>")
    title = summary.get("title_only_mean_ndcg_at_10")
    fields = summary.get("s1_mean_ndcg_at_10")
    if title is None or fields is None:
        st.caption("No paired results available.")
        return

    st.html(f"""
        <div class="finding">Mean nDCG@10
            {system_label("title_only")} <b>{title:.4f}</b>
            {system_label("S1")} <b>{fields:.4f}</b>
            <span>Difference &nbsp; {signed(title - fields)}</span>
        </div>
    """)

    left, right = st.columns([1, 1.1], gap="medium")
    with left:
        metric = st.radio("Group comparison", ["nDCG@10", "MRR@10"], horizontal=True, label_visibility="collapsed", key="bonus_metric")
        field = "mean_ndcg_at_10" if metric == "nDCG@10" else "mrr_at_10"
        scopes = {"Overall": summary, **{f"Group {g}": row for g, row in groups.items()}}
        systems = ("S0", "S1", "title_only")
        rows = []
        for label, values in scopes.items():
            cells = "".join(f"<td>{values[s.lower() + '_' + field]:.4f}</td>" for s in systems)
            rows.append(f"<tr><td>{label}</td>{cells}</tr>")

        headers = "".join(f"<th>{system_label(system)}</th>" for system in systems)
        st.html(f'<table class="evidence-table numeric"><thead><tr><th>Scope</th>{headers}</tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table>')
    with right:
        st.caption("Title-only wins, ties and losses by query · nDCG@10")
        comparisons = list(read_rows(RESULTS / "bonus" / split / "comparisons.csv"))
        fig = go.Figure()

        for key, color in [("wins", GAIN), ("ties", "#A1A1AA"), ("losses", LOSS)]:
            counts = [int(row[key]) for row in comparisons]
            fig.add_bar(
                name=key.capitalize(), orientation="h", marker_color=color,
                y=[row["comparison"].replace("title_only -", "Title-only vs") for row in comparisons],
                x=counts, text=[str(n) if n else "" for n in counts], textposition="inside",
                insidetextanchor="middle", textfont_color="#101113", textangle=0,
                hovertemplate="%{y} · %{x} " + key + "<extra></extra>"
            )

        fig.update_layout(barmode="stack", uniformtext=dict(minsize=11, mode="hide"))
        fig.update_yaxes(ticksuffix="  ")
        fig.update_xaxes(visible=False)
        lab_chart(fig, 152)
    query_analysis(split, queries, bonus=True)


def case_studies():
    st.caption("Evaluation cases · Changes in nDCG@10")
    cases = [
        ("E028", "16770", "Missing descriptions", "S1", "S0",
         "Every term matches the title. Even with no description, this highly rated video enters the top ten."),
        ("E020", "6414", "Misleading title matches", "S1", "S0",
         "“Multiple” describes the studs. It matches alongside “charger”, promoting a product that misses “phone”."),
        ("E019", "5202", "Misleading proximity", "S2", "S1",
         "Adjacent matches for “hawaiian shirt” give a rug maximum proximity, lifting it above higher-rated shirts."),
        ("E007", None, "Tokenization failure", "S1", "S0",
         "“Harley-Davidson” misses “harleydavidson”. All scores are zero, leaving document IDs in string order."),
        ("E026", "20675", "Complementary description evidence", "S1", "title_only",
         "Both terms recur in the description. Adding that evidence brings this vacuum into the top ten."),
    ]
    queries = load_queries("evaluation")

    for qid, doc, title, system, baseline, note in cases:
        query = queries[qid]
        if doc is None:
            body = query["rankings"]["S0"]
            doc = min(body, key=lambda key: body[key]["rank"])

        change = query["metrics"][system][0] - query["metrics"][baseline][0]
        previous = "Title-only" if baseline == "title_only" else baseline
        with st.container(horizontal=True, vertical_alignment="center"):
            st.html(f"""
                <div class="case">
                    <small>{qid} · {escape(query['diagnostics']['query'])}</small>
                    <h3>{title} <small>{system} − {previous} &nbsp; {signed(change)}</small></h3>
                    <div>{note}</div>
                </div>
            """)
            st.button("Inspect product", key=f"case_{qid}", on_click=open_query, args=("Inspector", "evaluation", qid, doc))


def research_lab(split):
    queries = load_queries(split)
    splits = {name: coverage_groups(name) for name in ("development", "evaluation")}
    groups = splits[split]
    summary = {
        f"{row['system'].lower()}_{key}": float(row[key])
        for row in result_rows(split, "summary.csv")
        for key in ("mean_ndcg_at_10", "mrr_at_10")
        if int(row["num_queries"])
    }
    phase = "Frozen evaluation" if split == "evaluation" else "Exploratory development"

    st.html(f"""
        <div class="research">
            <h2>Can titles compensate for incomplete descriptions?</h2>
            <div><b>Group A</b> — At least one candidate description contains all distinct query terms.</div>
            <div><b>Group B</b> — No candidate description contains all distinct query terms.</div>
        </div>
    """)

    coverage, analysis, bonus, cases = st.tabs(["Coverage Groups", "Query Analysis", "Title-only Ablation", "Case Studies"])

    with coverage:
        coverage_comparison(groups, queries)
        limitations(queries, splits, phase, summary)
    with analysis:
        query_analysis(split, queries)
    with bonus:
        ablation(split, groups, summary, queries)
    with cases:
        case_studies()


def limitations(queries, splits, phase, summary):
    with st.expander("Findings and limitations"):
        gaps = {name: rows["B"][TITLE_GAIN] - rows["A"][TITLE_GAIN]
                for name, rows in splits.items() if "A" in rows and "B" in rows}

        if (len(gaps) == 2):
            persists = "holds on both splits" if min(gaps.values()) > 0 else "does not hold on both splits"
            st.write(f"The expected pattern {persists}. The B − A gap in mean title gain is "
                     f"{gaps['development']:+.4f} in exploratory development and "
                     f"{gaps['evaluation']:+.4f} in frozen evaluation.")

        for system, label in [("s2", "Proximity (S2)"), ("title_only", "Bonus title-only")]:
            if f"{system}_mean_ndcg_at_10" in summary and "s1_mean_ndcg_at_10" in summary:
                diff = summary[f"{system}_mean_ndcg_at_10"] - summary["s1_mean_ndcg_at_10"]
                direction = {"Improvement": "beats", "Decline": "trails", "Unchanged": "ties"}[outcome(diff)]
                st.write(f"{phase} · {label} {direction} S1 overall ({diff:+.4f} mean nDCG@10).")

        st.write("Group B has no body window containing all distinct terms, so C is zero and S2 cannot boost S1. "
                 "Descriptions can still complement titles, as in the stick vacuum case.")
        st.caption(f"Only {len(queries)} queries in this split, unequal group sizes and fixed candidate pools limit generalization. "
                   "Exact whitespace matching misses variants. The title and body "
                   "features use different normalization constants. These descriptive comparisons establish neither causation "
                   "nor statistical significance.")


def overall_results():
    scopes = {}
    rows = []

    for split in SPLITS:
        values = {}
        for row in read_rows(RESULTS / split / "summary.csv"):
            system = row["system"]
            ndcg, mrr = float(row["mean_ndcg_at_10"]), float(row["mrr_at_10"])
            values[f"{system.lower()}_mean_ndcg_at_10"] = ndcg
            values[f"{system.lower()}_mrr_at_10"] = mrr
            rows.append(f"""
                <tr><td>{split.capitalize()}</td><td>{system_label(system)}</td>
                    <td>{row['num_queries']}</td><td>{ndcg:.4f}</td><td>{mrr:.4f}</td></tr>
            """)
        scopes[split.capitalize()] = values

    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        st.html(f"""
            <h2>Mean performance</h2>
            <div class="term-scroll"><table class="evidence-table numeric">
                <thead><tr><th>Split</th><th>System</th><th>Queries</th>
                    <th>nDCG@10</th><th>MRR@10</th></tr></thead>
                <tbody>{"".join(rows)}</tbody>
            </table></div>
        """)
    with right:
        performance_chart(scopes, ("S0", "S1", "S2"), "results_metric")

    st.html("<h2>Per-query comparisons <small>nDCG@10</small></h2>")
    st.dataframe([{
        "Split": split.capitalize(), "Comparison": row["comparison"].replace(" - ", " − "),
        "Wins": int(row["wins"]), "Ties": int(row["ties"]), "Losses": int(row["losses"]),
    } for split in SPLITS for row in read_rows(RESULTS / split / "comparisons.csv")],
        hide_index=True)


def parameter_tuning():
    config = config_values()
    trials = list(read_rows(ROOT / config["parameter_source"]))
    st.write("S1 was tuned first using the development queries. "
             "S2 used the selected title weight while tuning proximity.")
    cols = st.columns(2, gap="medium")

    for column, system, field, label in [
        (cols[0], "S1", "title_weight", "Title weight"),
        (cols[1], "S2", "proximity_lambda", "Proximity lambda"),
    ]:
        rows = []

        for trial in trials:
            if trial["system"] != system:
                continue
            selected = trial["selected"] == "True"
            rows.append(f"""
                <tr class="{'chosen' if selected else ''}">
                    <td>{float(trial[field]):.1f}</td>
                    <td>{float(trial['mean_ndcg_at_10']):.4f}</td>
                    <td>{'Selected' if selected else ''}</td>
                </tr>
            """)
        column.html(f"""
            <h2><span style="color:{SYSTEMS[system][1]}">{system}</span> — {label}</h2>
            <table class="evidence-table">
                <thead><tr><th>Value</th><th>Mean nDCG@10</th><th>Selection</th></tr></thead>
                <tbody>{"".join(rows)}</tbody>
            </table>
        """)

    st.html(f"""
        <h2>Frozen configuration</h2>
        <div class="window-summary">
            <span>Title weight <b>{config['title_weight']:.1f}</b></span>
            <span>Anchor weight <b>{config['anchor_weight']:.1f}</b></span>
            <span>Proximity lambda <b>{config['proximity_lambda']:.1f}</b></span>
        </div>
    """)


def experiment_results():
    performance, tuning = st.tabs(["Performance", "Parameter Tuning"])
    with performance:
        overall_results()
    with tuning:
        parameter_tuning()


def main():
    st.set_page_config(page_title="Investigating Product Search Relevance", layout="wide")
    st.html(ROOT / "style.css")

    page = navigation()
    if page == "Rankings":
        ranking_explorer(select_query(page))
    elif page == "Inspector":
        evidence_inspector(select_query(page))
    elif page == "Research":
        research_lab(select_split(page))
    else:
        st.html(f"<h1>{page}</h1>")
        experiment_results()


if __name__ == "__main__":
    main()
