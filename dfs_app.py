import re

import pandas as pd
import streamlit as st
from pulp import LpProblem, LpMaximize, LpVariable, lpSum, LpStatus, PULP_CBC_CMD

st.set_page_config(page_title="DFS Lineup Optimizer", page_icon="🏈", layout="wide")

REQUIRED_COLS = ['Player', 'DK Pos', 'DK Salary', 'DK Proj', 'DK Ceiling',
                 'DK Floor', 'Small Field', 'Large Field']
OPTIONAL_COLS = ['Team', 'Opp']  # unlock stacking / bringback rules

# Header aliases (case-insensitive) -> canonical optional column name
COL_ALIASES = {
    'TEAM': 'Team', 'TM': 'Team', 'TEAMABBREV': 'Team', 'TEAM ABBREV': 'Team',
    'OPP': 'Opp', 'OPPONENT': 'Opp', 'OPP TEAM': 'Opp', 'VS': 'Opp',
}


# ---------------------------------------------------------------------------
# Data cleaning
# ---------------------------------------------------------------------------
def perc_remover(num):
    # Already numeric (e.g. Excel parsed it) -> pass through
    if isinstance(num, (int, float)):
        return float(num)
    number = str(num).split('%')[0].strip()
    return float(number) if number else 0.0


def dollar_remover(num):
    if isinstance(num, (int, float)):
        return float(num)
    s = str(num)
    number = s.split('$')[1] if '$' in s else s
    number = number.replace(',', '').strip()
    return float(number)


def clean_team(val):
    """'@KC', 'vs. KC', ' kc ' -> 'KC'. Blank/NaN -> ''."""
    if pd.isna(val):
        return ''
    s = str(val).strip().upper()
    s = re.sub(r'^(@|VS\.?|V\.?)\s*', '', s)
    return s.strip()


def clean_df(df):
    df = df.copy()
    # Normalize optional Team/Opp header names
    rename = {}
    for c in df.columns:
        key = str(c).strip().upper()
        if key in COL_ALIASES and COL_ALIASES[key] not in df.columns:
            rename[c] = COL_ALIASES[key]
    df = df.rename(columns=rename)

    df['Large Field'] = df['Large Field'].apply(lambda x: float(perc_remover(x)))
    df['Small Field'] = df['Small Field'].apply(lambda x: float(perc_remover(x)))
    df['DK Salary'] = df['DK Salary'].apply(lambda x: float(dollar_remover(x)))
    for col in ['DK Proj', 'DK Ceiling', 'DK Floor']:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
    df['DK Pos'] = df['DK Pos'].astype(str).str.strip().str.upper()
    df['Player'] = df['Player'].astype(str).str.strip()
    for col in OPTIONAL_COLS:
        if col in df.columns:
            df[col] = df[col].apply(clean_team)
    df = df.reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------
def optimize_dfs_lineup(df, num_lineups=1, optimize_for='ceiling',
                        locked_players=None, excluded_players=None,
                        min_unique=1, te_in_flex=True, rules=None, group_rules=None):
    """
    rules (all optional, require Team/Opp columns):
        stack_min        int   min teammates stacked with the QB (0 = off)
        stack_pos        list  positions that count toward the stack (RB/WR/TE)
        bringback_min    int   min players from the QB's opponent (0 = off)
        bringback_pos    list  positions that count as a bringback (RB/WR/TE)
        no_dst_conflict  bool  no offensive players facing your own DST
        max_per_team     int   cap on non-DST players from any one team

    group_rules: list of dicts {'type': 'at_most'|'at_least', 'n': int, 'players': [names]}
        e.g. at most 2 of [A, B, C, D], or at least 1 of [X, Y].
    """
    rules = rules or {}
    has_teams = 'Team' in df.columns and 'Opp' in df.columns

    prob = LpProblem("DFS_Lineup_Optimizer", LpMaximize)
    player_vars = {idx: LpVariable(f"player_{idx}", cat='Binary') for idx in df.index}

    obj_col = 'DK Proj' if optimize_for == 'projection' else 'DK Ceiling'
    prob += lpSum([df.loc[idx, obj_col] * player_vars[idx] for idx in df.index])

    for name in (locked_players or []):
        idx = df[df['Player'] == name].index[0]
        prob += player_vars[idx] == 1
    for name in (excluded_players or []):
        idx = df[df['Player'] == name].index[0]
        prob += player_vars[idx] == 0

    prob += lpSum([df.loc[idx, 'DK Salary'] * player_vars[idx] for idx in df.index]) <= 50000
    prob += lpSum([player_vars[idx] for idx in df.index]) == 9

    qb = df[df['DK Pos'] == 'QB'].index
    rb = df[df['DK Pos'] == 'RB'].index
    wr = df[df['DK Pos'] == 'WR'].index
    te = df[df['DK Pos'] == 'TE'].index
    dst = df[df['DK Pos'] == 'DST'].index

    prob += lpSum([player_vars[i] for i in qb]) == 1
    prob += lpSum([player_vars[i] for i in rb]) >= 2
    prob += lpSum([player_vars[i] for i in rb]) <= 3
    prob += lpSum([player_vars[i] for i in wr]) >= 3
    prob += lpSum([player_vars[i] for i in wr]) <= 4
    prob += lpSum([player_vars[i] for i in te]) >= 1
    prob += lpSum([player_vars[i] for i in te]) <= (2 if te_in_flex else 1)
    prob += lpSum([player_vars[i] for i in dst]) == 1
    prob += lpSum([player_vars[i] for i in rb.union(wr).union(te)]) == 7

    # ---- Team-based rules (stacks, bringbacks, DST conflicts, team caps) ----
    if has_teams and rules:
        by_team = {t: list(g.index) for t, g in df.groupby('Team') if t}
        stack_min = int(rules.get('stack_min', 0))
        stack_pos = set(rules.get('stack_pos', ['WR', 'TE']))
        bring_min = int(rules.get('bringback_min', 0))
        bring_pos = set(rules.get('bringback_pos', ['WR', 'TE']))

        # Linearized "if this QB is picked, then ..." constraints
        for q in qb:
            team, opp = df.loc[q, 'Team'], df.loc[q, 'Opp']
            if stack_min > 0:
                mates = [i for i in by_team.get(team, [])
                         if i != q and df.loc[i, 'DK Pos'] in stack_pos]
                prob += (lpSum([player_vars[i] for i in mates])
                         >= stack_min * player_vars[q], f"stack_{q}")
            if bring_min > 0:
                opps = [i for i in by_team.get(opp, [])
                        if df.loc[i, 'DK Pos'] in bring_pos]
                prob += (lpSum([player_vars[i] for i in opps])
                         >= bring_min * player_vars[q], f"bringback_{q}")

        # Don't roster offensive players going against your own defense
        if rules.get('no_dst_conflict'):
            for d in dst:
                opp = df.loc[d, 'Opp']
                for i in by_team.get(opp, []):
                    if df.loc[i, 'DK Pos'] in ('QB', 'RB', 'WR', 'TE'):
                        prob += (player_vars[i] + player_vars[d] <= 1,
                                 f"dst_conflict_{d}_{i}")

        # Cap on non-DST players from a single team
        max_per_team = rules.get('max_per_team')
        if max_per_team and int(max_per_team) < 8:
            for team, idxs in by_team.items():
                off = [i for i in idxs if df.loc[i, 'DK Pos'] != 'DST']
                if len(off) > int(max_per_team):
                    prob += (lpSum([player_vars[i] for i in off]) <= int(max_per_team),
                             f"team_cap_{team}")

    # ---- Group rules: at most / at least N of a list of players ----
    for gi, gr in enumerate(group_rules or []):
        idxs = list(df[df['Player'].isin(gr['players'])].index)
        if not idxs:
            continue
        expr = lpSum([player_vars[i] for i in idxs])
        if gr['type'] == 'at_most':
            prob += (expr <= int(gr['n']), f"group_at_most_{gi}")
        else:
            prob += (expr >= int(gr['n']), f"group_at_least_{gi}")

    lineups = []
    status_msg = None
    for n in range(1, num_lineups + 1):
        prob.solve(PULP_CBC_CMD(msg=0))
        if LpStatus[prob.status] != 'Optimal':
            if n == 1:
                status_msg = (f"No feasible lineup with these settings (status: "
                              f"{LpStatus[prob.status]}). Loosen stack/bringback rules, "
                              f"locks/exclusions, or the team cap.")
            else:
                status_msg = (f"Only {len(lineups)} lineup(s) possible — no feasible lineup #{n} "
                              f"(status: {LpStatus[prob.status]}). Loosen rules, locks/exclusions, "
                              f"or Min unique.")
            break
        selected = [i for i in df.index if player_vars[i].varValue > 0.5]
        lu = df.loc[selected].copy()
        lu['Lineup'] = n
        lineups.append(lu)
        prob += (lpSum([player_vars[i] for i in selected]) <= 9 - min_unique,
                 f"unique_vs_lineup_{n}")
    return lineups, status_msg


def stack_label(lu):
    """e.g. 'KC QB+2 | BB 1 (BUF)' — teammates stacked with QB and bringbacks."""
    if 'Team' not in lu.columns or 'Opp' not in lu.columns:
        return ''
    q = lu[lu['DK Pos'] == 'QB']
    if q.empty:
        return ''
    team, opp = q.iloc[0]['Team'], q.iloc[0]['Opp']
    skill = lu['DK Pos'].isin(['RB', 'WR', 'TE'])
    mates = int(((lu['Team'] == team) & skill).sum())
    bring = int(((lu['Team'] == opp) & skill).sum())
    label = f"{team} QB+{mates}"
    if bring:
        label += f" | BB {bring} ({opp})"
    return label


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("🏈 DFS Lineup Optimizer")
st.caption("DraftKings NFL classic: QB, 2 RB, 3 WR, TE, FLEX, DST — $50,000 cap")

uploaded = st.file_uploader("Upload projection set (CSV)", type=['csv'])

if uploaded is None:
    st.info(f"Required columns: {', '.join(REQUIRED_COLS)}\n\n"
            f"Optional (unlocks stacking & bringbacks): {', '.join(OPTIONAL_COLS)}")
    st.stop()

try:
    raw = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Couldn't read file: {e}")
    st.stop()

missing = [c for c in REQUIRED_COLS if c not in raw.columns]
if missing:
    st.error(f"Missing columns: {', '.join(missing)}")
    st.stop()

try:
    df = clean_df(raw)
except Exception as e:
    st.error(f"Cleaning failed (check % and $ formatting): {e}")
    st.stop()

has_teams = ('Team' in df.columns and 'Opp' in df.columns
             and (df['Team'] != '').any() and (df['Opp'] != '').any())

# Sidebar settings
st.sidebar.header("Settings")
own_field = st.sidebar.radio("Ownership field size", ['Small Field', 'Large Field'])
df['Projected Ownership'] = df[own_field]

DISPLAY_COLS = ['Player', 'DK Pos']
if has_teams:
    DISPLAY_COLS += ['Team', 'Opp']
DISPLAY_COLS += ['DK Salary', 'DK Proj', 'DK Ceiling', 'DK Floor', 'Projected Ownership']

with st.expander(f"Player pool ({len(df)} players)", expanded=False):
    st.dataframe(df[DISPLAY_COLS], use_container_width=True, hide_index=True)
    st.download_button(
        "Download player pool (CSV)",
        df[DISPLAY_COLS].to_csv(index=False),
        file_name="player_pool.csv",
        mime="text/csv",
    )

num_lineups = st.sidebar.number_input("Number of lineups", min_value=1, max_value=150, value=20, step=1)
optimize_for = st.sidebar.radio("Optimize for", ['ceiling', 'projection'],
                                format_func=str.capitalize)
min_unique = st.sidebar.number_input("Min unique players vs. every other lineup",
                                     min_value=1, max_value=9, value=1, step=1)
te_in_flex = st.sidebar.toggle("Allow TE in FLEX", value=True)

# Stacking & bringbacks
st.sidebar.subheader("Stacking & bringbacks")
rules = {}
if has_teams:
    stack_min = st.sidebar.number_input("QB stack: min teammates with QB", min_value=0,
                                        max_value=3, value=0, step=1,
                                        help="0 = no stacking rule. 1 = QB + 1 pass catcher, etc.")
    stack_pos = st.sidebar.multiselect("Positions that count toward the stack",
                                       ['WR', 'TE', 'RB'], default=['WR', 'TE'])
    bring_min = st.sidebar.number_input("Bringback: min players from QB's opponent", min_value=0,
                                        max_value=3, value=0, step=1,
                                        help="0 = no bringback rule. Applies to the opponent of your QB.")
    bring_pos = st.sidebar.multiselect("Positions that count as a bringback",
                                       ['WR', 'TE', 'RB'], default=['WR', 'TE'])
    no_dst_conflict = st.sidebar.toggle("No offensive players vs. my DST", value=False)
    max_per_team = st.sidebar.number_input("Max players from one team (excl. DST)",
                                           min_value=2, max_value=8, value=8, step=1,
                                           help="8 = no cap.")
    rules = {
        'stack_min': int(stack_min), 'stack_pos': stack_pos,
        'bringback_min': int(bring_min), 'bringback_pos': bring_pos,
        'no_dst_conflict': no_dst_conflict, 'max_per_team': int(max_per_team),
    }
else:
    st.sidebar.caption("Add 'Team' and 'Opp' columns to your CSV to unlock stacking, "
                       "bringback, and DST-conflict rules. (DST rows need their own "
                       "team/opponent filled in too.)")

st.sidebar.subheader("Group rules (at most / at least)")
num_group_rules = st.sidebar.number_input("Number of group rules", min_value=0, max_value=6,
                                          value=0, step=1,
                                          help="Each rule: at most or at least N players from a list you pick.")
group_rules = []
RULE_LABELS = {'at_most': 'At most', 'at_least': 'At least'}
for g in range(int(num_group_rules)):
    with st.sidebar.expander(f"Rule {g + 1}", expanded=True):
        r_type = st.selectbox("Type", ['at_most', 'at_least'],
                              format_func=RULE_LABELS.get, key=f"gr_type_{g}")
        r_n = st.number_input("N", min_value=0, max_value=9, value=1, step=1, key=f"gr_n_{g}")
        r_players = st.multiselect("Players", sorted(df['Player'].unique()), key=f"gr_players_{g}")
        if r_players:
            if r_type == 'at_least' and int(r_n) > len(r_players):
                st.warning(f"Can't pick at least {int(r_n)} from only {len(r_players)} player(s).")
            group_rules.append({'type': r_type, 'n': int(r_n), 'players': r_players})

st.sidebar.subheader("Locks & exclusions")
players = sorted(df['Player'].unique())
locked = st.sidebar.multiselect("Lock players (in every lineup)", players)
excluded = st.sidebar.multiselect("Exclude players", [p for p in players if p not in locked])

if st.sidebar.button("Build lineups", type="primary", use_container_width=True):
    with st.spinner("Optimizing..."):
        lineups, status_msg = optimize_dfs_lineup(
            df, num_lineups=int(num_lineups), optimize_for=optimize_for,
            locked_players=locked, excluded_players=excluded,
            min_unique=int(min_unique), te_in_flex=te_in_flex, rules=rules,
            group_rules=group_rules,
        )
    st.session_state['lineups'] = lineups
    st.session_state['status_msg'] = status_msg

lineups = st.session_state.get('lineups')
if st.session_state.get('status_msg'):
    st.warning(st.session_state['status_msg'])
if not lineups:
    st.stop()

all_lu = pd.concat(lineups)
all_lu['Projected Ownership'] = all_lu[own_field]

# Summary table
summary = all_lu.groupby('Lineup').agg(
    Salary=('DK Salary', 'sum'),
    Proj=('DK Proj', 'sum'),
    Ceiling=('DK Ceiling', 'sum'),
    Floor=('DK Floor', 'sum'),
    Own=('Projected Ownership', 'sum'),
).round(2).reset_index()
summary.columns = ['Lineup', 'Salary', 'Proj', 'Ceiling', 'Floor',
                   'Projected Ownership (%)']
if has_teams and 'Team' in all_lu.columns:
    labels = {int(lu['Lineup'].iloc[0]): stack_label(lu) for lu in lineups}
    summary['Stack'] = summary['Lineup'].map(labels)

st.subheader(f"{len(lineups)} lineups")
st.dataframe(summary, use_container_width=True, hide_index=True)

# Exposure
exposure = (all_lu.groupby(['Player', 'DK Pos']).size()
            .reset_index(name='Lineups'))
exposure['Exposure %'] = (exposure['Lineups'] / len(lineups) * 100).round(1)
exposure = exposure.sort_values('Lineups', ascending=False)

col1, col2 = st.columns([2, 1])
with col2:
    st.subheader("Exposure")
    st.dataframe(exposure, use_container_width=True, hide_index=True, height=500)

    if has_teams and 'Team' in all_lu.columns:
        st.subheader("Stack exposure")
        stack_counts = (pd.Series([stack_label(lu) for lu in lineups])
                        .value_counts().rename_axis('Stack').reset_index(name='Lineups'))
        st.dataframe(stack_counts, use_container_width=True, hide_index=True)

with col1:
    st.subheader("Lineup detail")
    pos_order = {'QB': 0, 'RB': 1, 'WR': 2, 'TE': 3, 'DST': 4}
    for lu in lineups:
        n = lu['Lineup'].iloc[0]
        lu = lu.assign(**{'Projected Ownership': lu[own_field]})
        lu = lu.assign(_o=lu['DK Pos'].map(pos_order)).sort_values(['_o', 'DK Salary'],
                                                                  ascending=[True, False])
        label = (f"Lineup {n} — ${lu['DK Salary'].sum():,.0f} | "
                 f"Proj {lu['DK Proj'].sum():.2f} | Ceil {lu['DK Ceiling'].sum():.2f} | Floor {lu['DK Floor'].sum():.2f}")
        if has_teams and 'Team' in lu.columns:
            label += f" | {stack_label(lu)}"
        with st.expander(label, expanded=(n == 1)):
            st.dataframe(lu[DISPLAY_COLS],
                         use_container_width=True, hide_index=True)

st.download_button(
    "Download all lineups (CSV)",
    all_lu[['Lineup'] + DISPLAY_COLS].to_csv(index=False),
    file_name="lineups.csv",
    mime="text/csv",
)
