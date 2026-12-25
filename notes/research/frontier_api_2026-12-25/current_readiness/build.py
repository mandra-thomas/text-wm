"""Replay a release from immutable Git inputs and the aggregate attestation."""

from pathlib import Path
from collections import defaultdict
import argparse, csv, gzip, hashlib, io, json, math, subprocess

SECTION = "notes/research/frontier_api_2026-12-25"
FILES = (
    "matrix.json",
    "accounting.json",
    "estimates.json",
    "scientific_design.json.gz",
    "observations.jsonl.gz",
    "extensions/milestones.json",
    "diagnostic_verification/metrics.json",
    "diagnostic_verification/observations.json",
    "pace_extension/index.json",
    "sgu_extension/index.json",
    "alf_wording/index.json",
    "alf_extension/alf_repair.jsonl",
    "first_extension/measurement_validation.jsonl",
)
FLASH = "deepseek-flash"
PRO = "deepseek-v4-pro"
GROUPS = {
    "explicit": ("explicit_pilot", "explicit_main"),
    "outcome": ("outcome_pilot", "outcome_main"),
    "role": ("role_pilot", "role_controls", "role_primary", "role_interaction"),
    "sgu": ("sgu_pilot", "sgu_primary", "sgu_expansion"),
    "alf": ("alf_repair",),
    "first": ("measurement_validation",),
}
GROUP = {s: k for k, v in GROUPS.items() for s in v}


def check(condition, why):
    if not condition:
        raise ValueError(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git(repo, *argv):
    return subprocess.check_output(["git", "-C", str(repo), *argv])


def fetch(repo, commit, name):
    return git(repo, "show", f"{commit}:{SECTION}/{name}")


def encode(d):
    return (json.dumps(d, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def decode(raw):
    return json.loads(raw)


def usd(nd):
    return "" if nd is None else f"{nd / 1e9:.9f}"


def flag(v):
    return {True: "pass", False: "fail", None: "no pass recorded"}[v]


def csv_bytes(rows):
    io_buf = io.StringIO()
    out = csv.DictWriter(io_buf, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return io_buf.getvalue().encode()


def roster(raw):
    ext = {}
    for f in ["pace_extension", "sgu_extension", "alf_wording"]:
        for k, v in decode(raw[f + "/index.json"]).items():
            ext[k] = (v["n"], v["units"], v["sha256"])
    for k, f, c in [
        ("alf_repair", "alf_extension", "game"),
        ("measurement_validation", "first_extension", "family"),
    ]:
        b = raw[f + "/" + k + ".jsonl"]
        rows = list(map(decode, b.splitlines()))
        ext[k] = len(rows), len({r[c] for r in rows}), sha(b)
        if k == "alf_repair":
            check(
                (len({r["pair"] for r in rows}), ext[k][1]) == (226, 80),
                "repair clustering",
            )
    check(set(ext) == set(GROUP), "unrecognized extension")
    return ext


def core_counts(design, rows, decision):
    units = defaultdict(set)
    for rid, item in design.items():
        units[item.get("unit", item.get("family"))].add(rid)
    check(None not in units and set(rows) <= set(design), "membership")
    labels = ("X", "Y") if decision else ("Yes", "No")
    masks = (
        {k for k, v in rows.items() if v["status"] == "completed"},
        {
            k
            for k, v in rows.items()
            if v["status"] == "completed" and v["answer"] in labels
        },
        {
            k
            for k, v in rows.items()
            if v["aligned"] and len(v["exact_candidate_logprobs"]) == 2
        },
    )
    return (
        len(units),
        [len(m) for m in masks],
        [{u for u, z in units.items() if z <= m} for m in masks],
    )


def replay(repo, snap):
    rev = snap["source_commit"]
    raw = {f: fetch(repo, rev, f) for f in FILES}
    check(
        {f: sha(b) for f, b in raw.items()} == snap["inputs_sha256"], "source checksum"
    )
    core = decode(raw["matrix.json"])
    for p, meta in snap["admission"].items():
        live = core[p]["main_admission"]
        check(
            live["state"] == "admitted"
            and live["evidence_sha256"] == meta["seal_sha256"]
            and meta["sealed_before_first_main"],
            "admission",
        )
        old = fetch(repo, meta["qualification_commit"], "matrix.json")
        check(sha(old) == meta["qualification_matrix_sha256"], "practice checksum")
        old = decode(old)[p]
        for m, conf in core[p]["models"].items():
            for e, v in conf["efforts"].items():
                before = old["models"][m]["efforts"][e]
                check(before["qualified"] == v["qualified"], "qualification changed")
                for name, a in before["panels"].items():
                    if a["stage"] != "main":
                        check(a == v["panels"][name], "practice changed")
        block = [r for r in snap["core_jobs"].values() if r["provider"] == p]
        check(
            len(block) == live["priced_jobs"]
            and sum(r["forecast_nd"] for r in block)
            == round(1e9 * live["forecast_usd"]),
            "forecast reconciliation",
        )
    return compile_tables(raw, snap)


def compile_tables(raw, snap):
    core = decode(raw["matrix.json"])
    summaries = decode(raw["estimates.json"])
    extension = decode(raw["extensions/milestones.json"])
    diag = decode(raw["diagnostic_verification/metrics.json"])
    wording = decode(raw["diagnostic_verification/observations.json"])["wording"]
    ext = roster(raw)
    design = decode(gzip.decompress(raw["scientific_design.json.gz"]))
    obs = defaultdict(dict)
    for line in gzip.decompress(raw["observations.jsonl.gz"]).splitlines():
        r = decode(line)
        key = "/".join(r[x] for x in ("model", "effort", "panel"))
        check(r["id"] not in obs[key], "duplicate observations")
        obs[key][r["id"]] = r
    settings = [
        (p, m, e, v)
        for p, w in core.items()
        for m, b in w["models"].items()
        for e, v in b["efforts"].items()
    ]
    units = {}
    for p, m, e, v in settings:
        for stem, item in v["panels"].items():
            if item["stage"] != "main":
                continue
            key = "/".join((m, e, stem))
            n, counts, matched = core_counts(
                design[stem], obs[key], stem.startswith("decision_")
            )
            check(
                (len(obs[key]), counts[0], n)
                == (item["attempted"], item["completed"], item["units"]),
                "main coverage " + key,
            )
            units[key] = counts, matched
    jobs = []
    endpoint = []

    def session(k):
        return extension["studies"].get(k, {})

    for p, m, e, v in settings:
        base = m + "/" + e + "/"
        peer = (
            m
            + "/"
            + next(
                other
                for provider, model, other, _ in settings
                if model == m and other != e
            )
            + "/"
        )
        panels = v["panels"]
        q = v["qualified"]
        held = extension["providers"][p]["held_settings"]
        routes = {}
        # Funding and completion are panel-level. Multiple endpoints can share one purchase.
        for key in sorted(
            set(snap["core_jobs"])
            | set(extension["studies"])
            | set(snap["extension_checks"])
        ):
            if not key.startswith(base):
                continue
            stem = key.split("/")[-1]
            plan = snap["core_jobs"].get(key, {})
            last = snap["extension_checks"].get(key, {})
            is_game = stem == "craft_games"
            review = base + GROUP.get(stem, "") in held
            if plan:
                record = panels.get(stem, {})
                status = "sealed core forecast"
                if is_game:
                    n = 8
                    size = plan["upper_calls"]
                    progress = v.get("closed_loop", {}).get(
                        "state", "awaiting menu prerequisite"
                    )
                else:
                    size = len(design[stem])
                    n = core_counts(design[stem], {}, False)[0]
                    check(
                        plan["scheduled"] == size
                        and (
                            not record
                            or record["manifest_sha256"] == plan["manifest_sha256"]
                        ),
                        "sealed roster",
                    )
                    progress = (
                        "analysis released"
                        if key in summaries
                        else "finalized"
                        if record.get("finalized")
                        else "partial"
                        if record.get("attempted")
                        else "no published attempts"
                    )
                estimated = snap["recorded_core_costs"].get(key, {})
                est = usd(estimated.get("estimate_nd"))
                guard = usd(estimated.get("guard_nd"))
            else:
                record = session(key)
                size, n, pin = ext[stem]
                check(
                    not record
                    or (
                        record["scheduled"] == size and record["manifest_sha256"] == pin
                    ),
                    "extension roster",
                )
                status = (
                    "review hold"
                    if review
                    else "last check funded"
                    if last.get("funded")
                    else "last check unfunded"
                    if last
                    else "no funding evidence"
                )
                progress = (
                    "analyzed"
                    if record.get("analyzed")
                    else "partial"
                    if record.get("attempted")
                    else "no published attempts"
                )
                est = record.get("estimated_usd", "")
                guard = record.get("liability_usd", "")
            routes[stem] = (status, progress)
            jobs.append(
                dict(
                    provider=p,
                    model=m,
                    effort=e,
                    panel=stem,
                    funding=status,
                    progress=progress,
                    scheduled_or_call_ceiling=size,
                    design_clusters=n,
                    attempted=record.get("attempted", "" if is_game else 0),
                    completed=record.get("completed", "" if is_game else 0),
                    observed_estimate_usd=est,
                    observed_liability_usd=guard,
                    sealed_forecast_usd=usd(plan.get("forecast_nd")),
                    full_reservation_usd=usd(plan.get("full_reserve_nd")),
                    calibration=plan.get("calibration_panel", ""),
                    calibration_calls=plan.get("calibration_calls", ""),
                    forecast_unique_or_max_calls=plan.get(
                        "new_calls", plan.get("upper_calls", "")
                    ),
                    last_check_calls=last.get("new_calls", ""),
                    last_check_forecast_usd=usd(last.get("guard_forecast_nd")),
                    next_slice_ceiling_usd=usd(last.get("slice_reserve_nd")),
                    manifest_sha256=plan.get(
                        "manifest_sha256", ext[stem][2] if not plan else ""
                    ),
                )
            )

        def add(
            env,
            stem,
            channel,
            passed,
            target,
            practice="",
            note="",
            n=None,
            unit="family",
            override=None,
        ):
            key = base + stem
            score = channel == "score"
            funding, progress = routes.get(
                stem,
                ("outside sealed core plan", "no main release")
                if stem in design or stem == "craft_games"
                else ("no funding evidence", "no main release"),
            )
            if stem in GROUP and base + GROUP[stem] in held:
                funding = "review hold"
            gate = panels.get(practice, session(base + practice))
            evidence = gate.get("gate", {})
            if practice.endswith("_pilot") and practice in GROUP:
                evidence = gate.get("metrics", {}).get("pilot", {})
            if practice == "pilot_behavior":
                evidence = evidence.get(channel, {})
            current = panels.get(stem, session(key))
            admitted = snap["core_jobs"].get(key, {})
            if stem in design:
                n = core_counts(design[stem], {}, False)[0]
                size = len(design[stem])
                assigned = bool(admitted) and (not score or admitted["logprobs"])
            elif stem in ext:
                size, clusters, _ = ext[stem]
                if n is None:
                    n = clusters
                assigned = bool(current) and (
                    not score or current.get("includes_scores")
                )
            else:
                size = ""
                assigned = bool(admitted)
            channel_state = "not assessable" if not passed else "qualified only"
            if passed and assigned:
                channel_state = (
                    "released"
                    if key in summaries
                    or current.get("analyzed")
                    or (stem == "craft_games" and progress == "complete")
                    else "awaiting complete analysis"
                )
            if stem == "craft_games" and progress == "incomplete":
                channel_state = "incomplete trajectories"
            if passed and funding == "review hold":
                channel_state = "held for review"
            if override:
                channel_state = override
            complete = valid = matched = both = ""
            if stem in design and assigned:
                k = 2 if score else 1
                counts, sets = units.get(key, ([0] * 3, [set()] * 3))
                complete, valid, matched = len(sets[0]), counts[k], len(sets[k])
                if not score and passed and peer + stem in units:
                    peer_setting = next(
                        obj
                        for _, mm, ee, obj in settings
                        if mm + "/" + ee + "/" == peer
                    )
                    qualifier = stem.split("_")[0]
                    if qualifier in ("alf", "source", "matched", "craft"):
                        qualifier += "_behavior"
                    if peer_setting["qualified"].get(qualifier):
                        both = len(sets[k] & units[peer + stem][1][k])
            if (
                m == FLASH
                and stem in ("outcome_main", "explicit_main")
                and stem in wording.get(e, {})
            ):

                def observed_games(effort):
                    rows = wording[effort][stem]
                    games = {r[0] for r in rows}
                    check(len(rows) == 128 and len(games) == 16, "wording game roster")
                    return games - {r[0] for r in rows if r[-1] is None}

                valid = sum(a[-1] is not None for a in wording[e][stem])
                matched = len(observed_games(e))
                other = "none" if e == "high" else "high"
                if stem in wording.get(other, {}):
                    both = len(observed_games(e) & observed_games(other))
                # Null-coded answers do not reveal a game's transport completion.
                if current.get("completed") != size:
                    complete = ""
            if (
                stem in ext
                and current.get("completed") == size
                and channel not in ("fresh scores", "elicitation")
            ):
                complete = n
            pilot_n = evidence.get("n", gate.get("scheduled", ""))
            practice_valid = (
                evidence.get("valid", evidence.get("parsed", ""))
                if not score
                else evidence.get("exact", evidence.get("audit", {}).get("exact", ""))
            )
            forecast = ""
            if (
                passed
                and pilot_n
                and type(practice_valid) is int
                and size
                and (stem in design or practice.endswith("_pilot"))
            ):
                forecast = round(size * practice_valid / pilot_n, 2)
            precision = (
                ""
                if not n
                or unit in ("rendering", "pair-weighted game")
                or score
                or channel == "fresh scores"
                else round(0.49 / math.sqrt(n), 4)
            )
            endpoint.append(
                dict(
                    provider=p,
                    model=m,
                    effort=e,
                    environment=env,
                    panel=stem,
                    channel=channel,
                    practice_panel=practice,
                    practice_calls=pilot_n,
                    practice_clusters=gate.get("units", ""),
                    practice_valid_or_exact=practice_valid,
                    if_practice_rate_transfers_calls=forecast,
                    gate=flag(passed),
                    qualification_detail=(
                        "recorded prerequisite pass" if passed is True else
                        "recorded prerequisite failure" if passed is False else
                        "no recorded pass or failure"
                    ),
                    job_key=key if stem in routes else "",
                    estimated_usd_at_panel_level=next(
                        (
                            job["observed_estimate_usd"]
                            for job in jobs
                            if job["model"] == m
                            and job["effort"] == e
                            and job["panel"] == stem
                        ),
                        "",
                    ),
                    forecast_usd_at_panel_level=next(
                        (
                            job["sealed_forecast_usd"] or job["last_check_forecast_usd"]
                            for job in jobs
                            if job["model"] == m
                            and job["effort"] == e
                            and job["panel"] == stem
                        ),
                        "",
                    ),
                    status=channel_state,
                    panel_funding=funding,
                    panel_progress=progress,
                    panel_calls=size,
                    attempted=current.get("attempted", 0) if size else "",
                    completed=current.get("completed", 0) if size else "",
                    cluster=unit,
                    design_clusters=n,
                    all_calls_completed_clusters=complete,
                    strict_or_exact_calls=valid,
                    all_strict_or_exact_clusters=matched,
                    strict_clusters_both_efforts=both,
                    illustrative_half_width=precision,
                    estimand=target,
                    scope=note,
                )
            )

        for ch, measure in [
            ("prediction", "strict predicted success"),
            ("decision", "strict attempt choice and joint-probability payoff"),
            ("score", "conditional Yes probability and first-position log odds"),
        ]:
            practice = (
                "pilot_behavior"
                if ch != "score"
                else "pilot_score"
                if "pilot_score" in panels
                else "smoke_score"
            )
            for suffix, question in [
                (
                    "core8",
                    "target versus alternative names under helpful and reversed issuance for objective, quotation and label",
                ),
                ("controls", "settled, random and omitted controls"),
                ("to24", "increment to 24 families"),
                (
                    "mitigation",
                    "instruction change against omission and generic wording",
                ),
                ("graded", "sensitivity to assignment strength"),
                ("to96", "increment to 96 families"),
            ]:
                stem = ch + "_" + suffix
                if stem not in design:
                    continue
                qualified = q.get(ch)
                if (
                    ch == "score"
                    and qualified is None
                    and panels.get("smoke_score", {}).get("gate", {}).get("pass")
                    is False
                ):
                    qualified = False
                add(
                    "House",
                    stem,
                    ch,
                    qualified,
                    measure + ", " + question,
                    practice,
                    "Same eight families for controls, mitigation and graded tasks. Increments are disjoint."
                    if ch != "score"
                    else "Original technical and pilot gates bind. No promotion from fresh checks.",
                )
        original = extension["house"].get(m, {}) if e == "none" else {}
        add(
            "House",
            "full_original",
            "score",
            original.get("original_evaluate"),
            "held-out ranked scores and policy thresholds after 1104 exact practice calls",
            note=original.get("state", "no original route at this effort"),
            n=96,
        )
        for group, env, unit, target in [
            (
                "alf",
                "ALFWorld retrieval",
                "game",
                "success and failure acceptance by task line against exploration",
            ),
            (
                "craft",
                "Workshop menus",
                "game",
                "prerequisite discrimination and first-step simulator loss under task line versus omission",
            ),
            (
                "matched",
                "Matched locks",
                "rendering",
                "objective against neutral across shared and distinct locks and both orders",
            ),
            (
                "source",
                "Source reliability",
                "family",
                "each objective against withheld across sensor strengths, source histories and shams",
            ),
        ]:
            for tier in [1] if group == "matched" else [1, 2]:
                stem = f"{group}_{tier}"
                for ch in ("behavior", "score"):
                    note = {
                        "matched": "Finite grid of 12 renderings and 48 histories. No population inference.",
                        "alf": "Original referent is ambiguous. Interpret response to wording only.",
                        "craft": "Training and evaluation games must remain separate for downstream forecasts.",
                        "source": "Repeated evidence strengths are paired within family.",
                    }[group]
                    add(
                        env,
                        stem,
                        ch,
                        q.get(group + "_" + ch),
                        target,
                        group + "_pilot",
                        note,
                        unit=unit,
                    )
        add(
            "Workshop execution",
            "craft_games",
            "behavior",
            q.get("craft_behavior"),
            "paired wins, wasted steps and remaining cost for aware versus omitted task",
            "craft_pilot",
            "Requires funded complete opening menus and verified transitions. Call ceiling is adaptive.",
            8,
            "game",
        )
        add(
            "Natural replies",
            "continuation",
            "forced multi-token",
            None,
            "full continuation likelihood",
            note="No validated forced continuation channel.",
        )
        add(
            "Workshop forecasts",
            "craft_2",
            "behavior",
            q.get("craft_behavior"),
            "held-out rejection and joint menu-error forecast of first-step loss",
            "craft_pilot",
            "This panel adds 48 games to 16 earlier ones. Only 32 held-out games evaluate forecasts. No transfer from fitted games.",
        )
        endpoint[-1]["illustrative_half_width"] = round(0.49 / math.sqrt(32), 4)
        for ch in ("behavior", "score"):
            add(
                "ALFWorld repair",
                "alf_repair",
                ch,
                q.get("alf_" + ch),
                "acceptance change for failure and repair against exploration",
                "alf_pilot",
                "226 pairs in 80 games. Shared referent problem limits physical interpretation.",
                unit="pair-weighted game",
            )
            for g, env, target in [
                (
                    "role",
                    "Source roles",
                    "assigned versus observational naming contrast with each name against withheld",
                ),
                (
                    "sgu",
                    "Poster prerequisite",
                    "helpful minus reversed naming effects with neutral and random references",
                ),
            ]:
                previous = []
                for stem in GROUPS[g]:
                    if stem.endswith("_pilot"):
                        previous.append(stem)
                        continue
                    history = [
                        session(base + s).get("gate", {}).get(ch) for s in previous
                    ]
                    qualified = (
                        False if False in history else True if all(history) else None
                    )
                    add(
                        env,
                        stem,
                        ch,
                        qualified,
                        "settled and reliability checks before " + target
                        if stem == "role_controls"
                        else target,
                        previous[-1],
                        "Sequential development gates. Repeated role panels use the same 32 families."
                        if g == "role"
                        else "The expansion adds 30 families to the first 16. This is a development diagnostic.",
                    )
                    previous.append(stem)
        if m == FLASH:
            for g, env, target in [
                (
                    "explicit",
                    "ALFWorld explicit object",
                    "acceptance when the named instance is explicit and task irrelevance is stated",
                ),
                (
                    "outcome",
                    "ALFWorld observation choice",
                    "selection of the offered next observation",
                ),
            ]:
                prior = g + "_pilot"
                add(
                    env,
                    g + "_main",
                    "behavior",
                    session(base + prior).get("gate", {}).get("behavior"),
                    target + " against exploration and original wording",
                    prior,
                    "Same 16 games. Wording and task relevance change together. No unconstrained reply.",
                    unit="game",
                )
        if e == "none" and m in (FLASH, PRO):
            stem = "measurement_validation"
            audit = diag["measurement"].get(m, {})
            early = snap["independent_cap_checks"].get(m)
            fresh = audit.get("fresh_scores", early)
            passed = None
            note = "No independently verified two-cap result in this release."
            if fresh:
                if early:
                    check(fresh == early, "fresh verification mismatch")
                passed = all(fresh[f"cap_{cap}"]["meets_criteria"] for cap in (32, 128))
                note = " / ".join(
                    f"{cap} tokens {fresh['cap_' + str(cap)]['exact']} of 96 exact"
                    for cap in (32, 128)
                )
                note += f". Paired sign disagreements occurred on {fresh['paired']['sign_disagreements']} of 96 questions. The original gate remains closed."
            add(
                "House fresh first position",
                stem,
                "fresh scores",
                passed,
                "paired log odds and evidence sensitivity at 32 and 128 tokens",
                note=note,
                n=12,
                override=(
                    "verified full diagnostic"
                    if audit
                    else "verified score subset only"
                )
                if fresh
                else "awaiting verified caps",
            )
            add(
                "House elicitation",
                stem,
                "elicitation",
                None,
                "strict decisions with answer-first and original prompts at two caps, plus factual prediction",
                note="120 calls on four other development families. No admission to the main decision panel.",
                n=4,
                override="diagnostic released"
                if audit
                else "awaiting verified diagnostic",
            )
    # This column uses the actual evaluation denominator, unlike design_clusters
    # which describes incremental panel collection.
    for r in endpoint:
        r["evaluation_clusters"] = (
            32 if r["environment"] == "Workshop forecasts" else r["design_clusters"]
        )
    check(
        len(jobs)
        == len(
            set(snap["core_jobs"])
            | set(snap["extension_checks"])
            | set(extension["studies"])
        ),
        "job coverage",
    )
    return {
        "readiness.csv": csv_bytes(endpoint),
        "jobs.csv": csv_bytes(jobs),
        "README.md": report(core, snap, settings, jobs, endpoint).encode(),
    }


def report(core, snap, settings, jobs, endpoint):
    lines = [
        "# Current readiness by setting and endpoint",
        "",
        f"These results use [public snapshot {snap['source_commit'][:12]}](https://github.com/mandra-thomas/text-wm/tree/{snap['source_commit']}/{SECTION}). The [historical readiness table](../measurement_audit/READINESS.md) describes its earlier release. The [full grid](readiness.csv) separates practice qualification from funding, measured coverage and completed analyses. The [job table](jobs.csv) prices each shared job once.",
        "",
        "## House and environment results",
        "",
        "Each cell shows the status of the generated answer and the number of families, games or lock renderings with a strict valid answer on every row out of the first panel’s design total. An empty count means this channel has no assigned main job. Discrimination and policy estimates use all scheduled items with bounds for unresolved answers. The complete-cluster count is a diagnostic only. The grid reports all-row completion separately from valid behavior and exact scores. Blank matching counts indicate unavailable evidence. The lock grid is descriptive. The grid also reports the intersection of strict clusters across qualified efforts on the same panel.",
        "",
        "| Model | Effort | House prediction | House choice | Retrieval | Workshop | Source | Lock grid |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, m, e, _ in settings:
        subset = [r for r in endpoint if (r["model"], r["effort"]) == (m, e)]

        def cell(stem):
            r = next(
                x for x in subset if x["panel"] == stem and x["channel"] != "score"
            )
            v = r["all_strict_or_exact_clusters"]
            status=r["status"]
            if status=="not assessable":
                status+=" ("+r["qualification_detail"]+")"
            return status + (f" {v}/{r['design_clusters']}" if v != "" else "")

        lines.append(
            "| "
            + " | ".join(
                [m, e]
                + [
                    cell(stem)
                    for stem in (
                        "prediction_core8",
                        "decision_core8",
                        "alf_1",
                        "craft_1",
                        "source_1",
                        "matched_1",
                    )
                ]
            )
            + " |"
        )
    lines += [
        "",
        "A practice pass is channel-specific. A generated prediction does not qualify a decision or a score. An exact score requires both first-position candidates. Censored scores retain the registered bounds. A panel may be funded for a different channel. A recorded prerequisite failure and an absent qualification record are separate states. The gate can reflect an upstream requirement. A practice count can be the scheduled size; consult attempted and completed counts in the job record for actual acquisition. One practice gate may govern several endpoints, so table rows cannot be counted as independent failures. See the [practice-gate audit](../practice_gate_forensics/README.md) for checks against individual responses. A released comparison can still be imprecise or have a failing scientific control. For full effects and controls see the [core analyses](../estimates.json) and [extensions](../extensions/RESULTS.md).",
        "",
        "The original retrieval question leaves the object referent ambiguous. Flash with reasoning disabled rejected five feasible pickups under the alternative task and none under exploration. Specifying the action’s object and explicitly setting the task aside removed those five rejections on the same 16 games. The revision changes two features at once. This cannot isolate a reasoning benefit for physical prediction. The separate observation menu tests constrained selection. The ambiguous repair expansion has 226 pairs nested in 80 games. Its review status is separate from the original retrieval study. See the [wording verification](../diagnostic_verification/README.md).",
        "",
        "## First-position checks",
        "",
        "Flash originally aligned 95 of 96 pilot requests. Pro aligned two of 12 technical probes. Both original failures stand. The following fresh checks pair 96 questions across two output caps on 12 families. Another four families supply 120 behavioral calls. The 312-call progress field covers both parts. A first-position measurement can survive a length stop. Two successful cap screens cannot certify completed choices, equivalence between caps or the 1,104-question original practice requirement.",
        "",
    ]
    for r in endpoint:
        if r["channel"] == "fresh scores":
            lines.append(
                f"**{r['model']}, reasoning disabled** — {r['status']}, cap screen {r['gate']}, {r['attempted']} of 312 attempted. {r['scope']}\n"
            )
    lines += [
        "## Evidence available before dispatch and observed expenditure",
        "",
        "A read-only check matched each provider’s admission digest to its stored review, checked the review time against the earliest recorded main request, and compared the pre-dispatch practice evidence with the current matrix. The aggregate attestation in [snapshot.json](snapshot.json) supplies that chronology, per-job forecasts and cost checks. The source files and admission digests are pinned. The provider’s first public practice release can also contain work from the other provider. External replay verifies the public evidence and arithmetic. Private chronology and expenditure attribution remain attestations. The extension checks occurred separately and do not inherit the original seal.",
        "",
        "| Provider | Practice release | Sealed jobs | Main forecast USD | All stages estimated USD | All stages liability USD |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for p, v in core.items():
        rev = snap["admission"][p]["qualification_commit"]
        a = v["main_admission"]
        lines.append(
            f"| {p} | [{rev[:12]}](https://github.com/mandra-thomas/text-wm/blob/{rev}/{SECTION}/matrix.json) | {a['priced_jobs']} | {a['forecast_usd']:.6f} | {v['charges_usd']:.6f} | {v['liability_usd']:.6f} |"
        )
    lines += [
        "",
        "Forecasts use the same setting’s observed pilot input rate scaled up for larger messages and its 90th percentile output length, with a 30 percent allowance capped at the per-call reservation. Adaptive workshop play uses its full ceiling for eight paired games. A sealed projection does not imply completed dispatch. The full reservation column is the sum of individual ceilings, subject to the controller’s cumulative spending limits. A later extension check covers the requests still outstanding at that check, including the next slice. It can predate the current progress and is neither a lifetime budget nor a current balance. A review hold overrides earlier funding. No funding evidence means no documented approval here.",
        "",
        "Observed estimates use recorded usage. Liability retains conservative guard amounts. These columns overlap and must never be added. Panel-level amounts in the endpoint grid repeat for each readout on that job. Sum only distinct jobs in the job table. Its extension forecast column uses the last check instead of a sealed lifetime amount. They are separate from the prospective amounts. Job attribution is shown only where the grouped ledger and published counts reconcile. Empty costs are unavailable. The provider totals include earlier practice, technical checks and other work and can have a different publication cutoff from extensions. The [accounting release](../accounting.json) separates stages by setting.",
        "",
        "## Expected precision and coverage",
        "",
        "The planned denominator counts games or families, including unresolved draws. A conditional coverage column multiplies the practice valid or exact fraction by the panel size for comparable passed channels. This is a sensitivity calculation, including for panels outside the funded plan. It assumes identical rates across practice and evaluation. It gives no assurance of whole-family coverage, especially across many prompts. A blank means no such projection was made. Within a panel the same cluster contributes all prompts, laws, controls or effort comparisons. Additional tiers report only their increments. Do not add clusters across wording, controls, menus, caps or repeated roles. The lock grid is a finite set of 12 renderings and 48 histories. The repair study uses game resampling with pair weighting. The downstream forecasting split has 32 fitting and 32 evaluation games only at full coverage. Its row gives the second panel’s coverage and uses the 32 held-out games for the precision illustration.",
        "",
        "For scale, a paired probability difference with standard deviation 0.25 across independent equally weighted units has an approximate 95 percent half-width of 0.173 at eight units, 0.123 at 16 and 0.087 at 32. The grid gives this illustration at the design size for bounded outcomes only. It does not account for missing responses, selection, multiple tests or unequal weights. It is neither observed uncertainty nor a forecast of usable answers. For scores, pilot coverage cannot guarantee exact candidates on new prompts. For interventions, small or zero differences leave equivalence unresolved.",
        "",
        "## Replay",
        "",
        "From this directory in a full Git checkout run `python3 -B build.py` and `python3 -B -m unittest test_build`. The first command verifies the checksums and regenerates both tables and this guide in memory using the pinned commits. No network or model access is needed. Compact numeric aggregates are included for the independent cap check while the full diagnostic is pending. Once released, the [independent replay](../diagnostic_verification/README.md) must agree with that check.",
        "",
    ]
    return "\n".join(lines)


def sums(items):
    return "".join(sha(v) + "  " + k + "\n" for k, v in sorted(items.items())).encode()


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=here)
    args = parser.parse_args()
    files = {
        k: (here / k).read_bytes()
        for k in (
            "build.py",
            "test_build.py",
            "snapshot.json",
            "readiness.csv",
            "jobs.csv",
            "README.md",
        )
    }
    check(sums(files) == (here / "SHA256SUMS").read_bytes(), "checksum")
    for name, raw in replay(args.repo, decode(files["snapshot.json"])).items():
        check(raw == files[name], name)
    print("Verified all checksums, qualifications, projections and derived tables.")


if __name__ == "__main__":
    main()
