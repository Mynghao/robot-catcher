"""Write up a catch test: what the predictions were worth, and what each way of planning caught.

    python scripts/report_catch.py --table outputs/catch/rooms_v2

Reads the prediction table and whatever results are there, and writes <table>/report.json and
<table>/report.md. --skip-predictions leaves out the part read from the table itself, which takes
a few minutes on a full one. Where the rooms' surfaces were there for the test
(scripts/build_catch_obstacles.py), the report also says how often the arm ran into the room;
--count-touches makes that a failed throw, in every number of the report.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from catcher.catch.analysis import LEADS, PredictionStats, paired_difference, rate
from catcher.catch.table import load_throws

BOUNCES = (("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3_plus", 3, 10**6))
STRICT_OFFSET = 0.035  # m: the whole ball inside the rim


def load_results(table: Path) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for folder in sorted((table / "results").glob("*")):
        files = sorted(folder.glob("shard_*.npz"))
        if files:
            parts = [np.load(f) for f in files]
            out[folder.name] = {key: np.concatenate([p[key] for p in parts]) for key in parts[0].files}
            out[folder.name]["shard"] = np.concatenate([np.full(len(p["row"]), i) for i, p in enumerate(parts)])
            out[folder.name]["files"] = np.array([f.name for f in files])
    return out


def touched(result: dict) -> np.ndarray:
    """Where the arm ran into the room or the floor before the throw was over (not known without the room: False)."""
    if "touch_time" not in result:
        return np.zeros(len(result["caught"]), dtype=bool)
    return np.isfinite(result["touch_time"]) & result["room_known"]


def clean(result: dict, count_touches: bool = False) -> np.ndarray:
    """A catch: the ball into the cup, without having met a link of the arm on the way; and, with
    count_touches, without the arm having run into the room."""
    return result["caught"] & ~result["blocked"] & ~(touched(result) & count_touches)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True)
    ap.add_argument("--skip-predictions", action="store_true")
    ap.add_argument("--primary", default="test_rooms", help="the split the headline numbers are for")
    ap.add_argument("--count-touches", action="store_true", help="a throw in which the arm ran into the room is no catch")
    ap.add_argument("--name", default="report", help="the report's file name, without its ending")
    args = ap.parse_args()
    table = Path(args.table)
    index = json.loads((table / "index.json").read_text())
    report = {"settings": index["settings"], "splits": index["splits"]}
    if (table / "latency.json").exists():
        report["latency"] = json.loads((table / "latency.json").read_text())

    if not args.skip_predictions:
        stats: dict[str, PredictionStats] = {}
        for shard in index["shards"]:
            if (table / shard["file"]).exists():
                for throw in load_throws(table / shard["file"])[0]:
                    stats.setdefault(shard["split"], PredictionStats()).add(throw)
                    stats.setdefault("all", PredictionStats()).add(throw)
        report["predictions"] = {name: s.summary() for name, s in stats.items()}

    results = load_results(table) if (table / "results").exists() else {}
    catching = {}
    for name, result in results.items():
        key = np.char.add(np.char.add(result["split"].astype(str), "/"), result["row"].astype(str))
        room = np.char.add(np.char.add(result["split"].astype(str), "/"), result["room"].astype(str))
        success = clean(result, args.count_touches)
        known = result["room_known"] if "room_known" in result else np.zeros(len(success), dtype=bool)
        ran_into = touched(result)
        entry = {"all": rate(success), "ball_into_cup": rate(result["caught"]),
                 "strict": rate(success & (result["offset"] <= STRICT_OFFSET)),
                 "blocked_by_arm": float((result["caught"] & result["blocked"]).mean()),
                 "torque_limited_share": float(result["saturated"].mean()), "worst_tracking_median": float(np.median(result["worst_tracking"])),
                 "first_target_time_median": float(np.nanmedian(result["first_target_time"])),
                 "near_miss_median": float(np.median(result["closest"][~success])) if (~success).any() else float("nan"),
                 "futures_kept_mean": float(result["kept"].mean()), "futures_alive_mean": float(result["alive"].mean()),
                 "gave_up_share": float((result["gave_up"] > 0).mean()), "by_split": {}, "by_bounces": {},
                 "plan_ms_median": float(np.nanmedian(result["plan_seconds"]) * 1000) if "plan_seconds" in result and np.isfinite(result["plan_seconds"]).any() else None,
                 "plan_ms_most": float(np.nanmax(result["plan_seconds_most"]) * 1000) if "plan_seconds_most" in result and np.isfinite(result["plan_seconds_most"]).any() else None,
                 "plan_ms_p95_of_most": float(np.nanpercentile(result["plan_seconds_most"], 95) * 1000) if "plan_seconds_most" in result and np.isfinite(result["plan_seconds_most"]).any() else None,
                 "roadmap_seconds_median": float(np.nanmedian(result["roadmap_seconds"])) if "roadmap_seconds" in result and np.isfinite(result["roadmap_seconds"]).any() else None,
                 "braked_share": float((result["braked"] > 0).mean()) if "braked" in result else None,
                 "touched_room": {"all": rate(ran_into[known])} if known.any() else {},
                 "caught_without_touching": {"all": rate((result["caught"] & ~result["blocked"] & ~ran_into)[known])} if known.any() else {}}
        entry["by_split_and_bounces"] = {}
        for split in np.unique(result["split"]):
            entry["by_split"][str(split)] = rate(success[result["split"] == split])
            here = known & (result["split"] == split)
            if here.any():
                entry["touched_room"][str(split)] = rate(ran_into[here])
                entry["caught_without_touching"][str(split)] = rate((result["caught"] & ~result["blocked"] & ~ran_into)[here])
            entry["by_split_and_bounces"][str(split)] = {
                label: rate(success[(result["split"] == split) & (result["bounces_before"] >= low) & (result["bounces_before"] <= high)])
                for label, low, high in BOUNCES}
        for label, low, high in BOUNCES:
            entry["by_bounces"][label] = rate(success[(result["bounces_before"] >= low) & (result["bounces_before"] <= high)])
        catching[name] = entry
        result["key"], result["room_key"], result["clean"] = key, room, success
    for reference in ("mean_commit", "mean", "tube", "oracle"):
        if reference not in results:
            continue
        ref = results[reference]
        for name, result in results.items():
            if name == reference:
                continue
            both, ia, ib = np.intersect1d(result["key"], ref["key"], return_indices=True)
            if len(both) == 0:
                continue
            versus = {"all": paired_difference(result["clean"][ia], ref["clean"][ib], result["room_key"][ia])}
            for split in np.unique(result["split"][ia]):
                on = result["split"][ia] == split
                versus[str(split)] = paired_difference(result["clean"][ia][on], ref["clean"][ib][on], result["room_key"][ia][on])
            catching[name].setdefault("versus", {})[reference] = versus
    if "oracle" in results:  # of the throws that can be caught when the future is known, how many each way catches
        ref = results["oracle"]
        for name, result in results.items():
            both, ia, ib = np.intersect1d(result["key"], ref["key"], return_indices=True)
            can = ref["clean"][ib]
            catching[name]["of_oracle_catches"] = {"all": rate(result["clean"][ia][can])}
            for split in np.unique(result["split"][ia]):
                catching[name]["of_oracle_catches"][str(split)] = rate(result["clean"][ia][can & (result["split"][ia] == split)])
    report["catching"] = catching
    report["count_touches"] = args.count_touches
    (table / f"{args.name}.json").write_text(json.dumps(report, indent=1))

    lines = [f"# Catch test: {index['settings']['run']} at step {index['settings']['step']}", ""]
    lines += [f"- {name}: {s['used']} throws used of {s['catchable']} that offer a catch ({s['clips']} clips)" for name, s in index["splits"].items()]
    if "latency" in report:
        lines += ["", "## One update, timed", ""] + [f"- {k}: {1000 * v:.1f} ms" if isinstance(v, float) else f"- {k}: {v}"
                                                     for k, v in report["latency"].items()]
    if "predictions" in report:
        for scope, summary in report["predictions"].items():
            if scope not in ("all", args.primary):
                continue
            names = summary["samplers"]
            lines += ["", f"## Predictions, {scope} ({summary['updates']} updates)", "",
                      "| lead time | mean error (median, cm) | mean within cup | sigma median (cm) | rank corr. sigma/error | error, top/bottom sigma fifth | 90% coverage | "
                      + " | ".join(f"{n}: energy (cm) / best of 32 (cm) / any within cup / spread:error" for n in names) + " | mean energy (cm) |",
                      "|---|---|---|---|---|---|---|" + "---|" * (len(names) + 1)]
            for prefix in ("lead_", "catch_point_lead_"):
                for label, _, _ in LEADS:
                    for suffix in (("", "_no_bounce_between", "_bounce_between") if prefix == "lead_" else ("",)):
                        row = summary.get(f"{prefix}{label}{suffix}", {"points": 0})
                        if not row["points"]:
                            continue
                        cells = [f"{prefix}{label}{suffix}", f"{100 * row['mean_error_median']:.1f}", f"{row['mean_within_cup']:.2f}",
                                 f"{100 * row['sigma_median']:.1f}", f"{row['sigma_error_rank_correlation']:.2f}",
                                 f"{row['error_ratio_top_to_bottom_sigma_fifth']:.1f}", f"{row['coverage_90']:.2f}"]
                        cells += [f"{100 * row[n]['energy_score']:.1f} / {100 * row[n]['best_of_all_median']:.1f} / "
                                  f"{row[n]['any_within_cup']:.2f} / {row[n]['spread_to_error']:.2f}" for n in names]
                        lines.append("| " + " | ".join(cells + [f"{100 * row['mean_energy_score']:.1f}"]) + " |")
    if catching:
        lines += ["", "## Catching", "",
                  "| method | throws | caught | rate (95%) | of the oracle's catches | " + " | ".join(f"{b[0]} bounces" for b in BOUNCES)
                  + " | vs mean_commit (95%, p) | vs mean (95%, p) | vs tube (95%, p) | arm ran into the room | caught without that |",
                  "|---|---|---|---|---|" + "---|" * (len(BOUNCES) + 5)]
        if args.count_touches:
            lines.insert(-2, "A throw in which the arm ran into the room counts as not caught.\n")
        for scope in (args.primary, "all"):
            lines.append(f"| **{scope}** |" + " |" * (len(BOUNCES) + 9))
            for name, entry in catching.items():
                r = entry["all"] if scope == "all" else entry["by_split"].get(scope)
                if r is None:
                    continue
                of = entry.get("of_oracle_catches", {}).get(scope)
                cells = [name, str(r["n"]), str(r["caught"]), f"{100 * r['rate']:.1f}% ({100 * r['low']:.1f} to {100 * r['high']:.1f})",
                         "" if of is None or not of["n"] else f"{100 * of['rate']:.1f}% of {of['n']}"]
                bounces = entry["by_bounces"] if scope == "all" else entry["by_split_and_bounces"][scope]
                cells += [f"{100 * bounces[b[0]]['rate']:.0f}% of {bounces[b[0]]['n']}" if bounces[b[0]]["n"] else "" for b in BOUNCES]
                for reference in ("mean_commit", "mean", "tube"):
                    v = entry.get("versus", {}).get(reference, {}).get(scope)
                    cells.append("" if v is None else f"{100 * v['difference']:+.1f} ({100 * v['low']:+.1f} to {100 * v['high']:+.1f}), p={v['p_value']:.3g}")
                for key in ("touched_room", "caught_without_touching"):
                    t = entry[key].get(scope)
                    cells.append("" if t is None else f"{100 * t['rate']:.1f}% of {t['n']}")
                lines.append("| " + " | ".join(cells) + " |")
    (table / f"{args.name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
