"""Render the five certificate tables and plots from persisted retailer solves."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    return json.loads(Path(path).read_text())


def cell(value):
    if value is None:
        return "unavailable"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def table(folder, title, headers, rows):
    with (folder / f"{title}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"]+
                     ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    receipt = read(folder / "receipt.json")
    results = read(folder / "results.json")
    manifest = read(folder / "manifest.json")
    tables = {k: [] for k in "ABCDE"}
    profiles = []
    for r in results:
        s, radius, selected = r["seed"], r["radius"], r["selected_policy"]
        tables["A"].append(["R3 zero fee", s, r["Ntrain"], radius, r["global_lower"],
                            selected["lower"], selected["upper"], r["certified_gap"],
                            r["wall_time_s"]])
        tables["D"].append([s, r["initial_tree"]["lower"], r["augmented_tree"]["lower"],
                            r["pi"]["lower"], r["global_lower"], r["pi"]["wall_time_s"]])
        for p in r["policies"]:
            width = None if p["upper"] is None else p["upper"]-p["lower"]
            tables["B"].append([s, radius, p["id"], p["lower"], p["upper"], width,
                                None, p["ap_sweep_elapsed_s"], p["pool_replay_wall_s"]])
        tables["B"].append([s, radius, "SRO-FA", r["fa"]["lower"], None, None, None,
                            None, r["fa"]["wall_time_s"]])
        indexed = {p["id"]: p for p in r["policies"]}
        indexed["SRO-FA"] = r["fa"]
        for comparison in r["comparisons"]:
            p = indexed[comparison["comparator"]]
            absolute = p["lower"]-selected["upper"] if selected["upper"] is not None else None
            relative = 1-selected["upper"]/p["lower"] if (
                selected["upper"] is not None and p["lower"] > 0 and absolute > 1e-4) else None
            tables["C"].append([s, radius, comparison["comparator"], selected["upper"],
                p["lower"], absolute if absolute is not None and absolute > 1e-4 else None,
                relative, comparison["conclusion"]])
        for e in r["errors"]:
            tables["E"].append([s, e["policy"], e["total_error_upper"], e["approximation_upper"],
                                e["optimization_lower"], e["optimization_upper"], e["upper_best"]])
        nominal = next(p for p in r["policies"] if f"green_R3_N50_s{s}_rho0" in p["aliases"])
        profiles.append((s, None if selected["upper"] is None else nominal["lower"]-selected["upper"],
                         None if nominal["upper"] is None else nominal["upper"]-selected["lower"]))
    headers = {
        "A": ["Configuration", "Seed", "Ntrain", "Radius", "Global LB", "Selected NN LB",
              "Selected NN UB", "Relative global gap", "Invocation seconds"],
        "B": ["Seed", "Target radius", "Policy", "SRO LB", "SRO UB", "Interval width",
              "Expected cost", "AP sweep elapsed seconds", "Pool replay seconds"],
        "C": ["Seed", "Radius", "Comparator", "Selected NN UB", "Comparator LB",
              "Minimum improvement", "Minimum relative improvement", "Conclusion"],
        "D": ["Seed", "Initial pool LB", "Augmented pool LB", "PI LB", "Strongest LB", "PI seconds"],
        "E": ["Seed", "Policy", "Total error UB", "Approximation error UB",
              "Optimization error LB", "Optimization error UB", "Same-class best UB"]}
    text = ["# CV-frozen zero-fee R3 SRO certificates",
            "",
            f"Completed seed results: {len(results)}. Invocation status: **{receipt['status']}**.",
            f"Two single-thread workers; per-AP and per-LP budget {receipt['ap_limit_s']} s.",
            "Ntotal=50; the original 80/20 split supplies **Ntrain=40** centers.",
            "No retraining, new radius selection, reserved/final data, or expected-cost evaluation.",
            "",
            "## Certificate interpretation",
            "",
            "These are **numerical solver certificates for real-arithmetic inference**, "
            "using the canonical AP coefficient map and Torch-computed fixed softplus inventory constants. "
            "Every finite-pool cost is independently replayed with the primal Gurobi QP. "
            "The float32 target/cost path is separately checked at adversarial witnesses. "
            "This does not bound floating-point rounding over the entire uncertainty box, and therefore is "
            "**not an exact certificate for every binary floating-point execution**. "
            "Tiny negative interval widths or positive error lower bounds at about 1e-9 are solver noise, "
            "not substantive findings. Pairwise conclusions require separation exceeding 1e-4; "
            "this guard is not a proven global rounding allowance.",
            "",
            "## Mathematical construction",
            "",
            "The root inventory decisions Q10 and Q1r are common to all scenarios. "
            "Recourse shipments are indexed only by the observed xi1 vector, globally across boxes, "
            "and satisfy q2 >= 0 and sum(q2) <= Q10. Each sample has its own cost epigraph. "
            "The cost is exactly the original maximum of three affine branches plus inventory cost. "
            "Removing the neural restriction and retaining a finite admissible scenario pool yields "
            "L_tree <= V*. Shared prefixes use exact equality, never rounded clustering.",
            "",
            "Augmentation adds all 64 vertices of each six-dimensional demand box; after AP evaluation, "
            "the common policy-evaluation pool also contains admissible attacks from all evaluated policies. "
            "The PI optimal value is convex in demand: it is a partial minimization of a jointly convex "
            "max-affine cost over an uncertainty-independent inventory/shipment feasible set. "
            "Thus its maximum over a box occurs at a vertex. All vertex LPs must finish OPTIMAL. "
            "The PI value relaxes both root and shipment information restrictions and is a global lower bound.",
            "",
            "A maximization AP uses ObjBound, not its incumbent, for U; independent admissible replay "
            "supplies objective lower bounds. Time limits are explicit and finite upper bounds may remain usable. "
            "No neural MP loss is used as a global lower bound.",
            "",
            "Within one identical policy class on one fixed seed/target-radius instance, "
            "U_best=min_j U_j implies V_NN* <= U_best. Hence approximation error <= U_best-L, "
            "optimization error of j >= max(0,L_j-U_best), and optimization error of j <= U_j-L. "
            "The two errors are not individually identified. BLACK continuation and GREEN have identical "
            "7-16-16-3 ReLU architecture and Euclidean simplex projection here; their different training "
            "controllers do not change that class. Different seeds are never pooled into one error bound.",
            "",
            "## Checkpoint and selection identities",
            "",
            "The frozen manifest records every checkpoint SHA256, training-data SHA256, original row ID, "
            "own-pool identity and alias. GREEN uses the assessed stopping checkpoint, not the historical "
            "minimum-AP/returned checkpoint. Exact duplicate states are evaluated once. All original "
            "GREEN radius endpoints, same-radius BLACK continuation, and intermediate states through the "
            "selected stop are included. The recorded 18-November radius amendment is used without reselection; "
            "old and amended radii are retained separately. This is the retailer paper's **validation-selected "
            "80/20 Protocol A**, not a newly introduced five-fold CV protocol.",
            "For the 26-November launched runs, intermediate candidates inherited target-instance "
            "pool/timing metadata in the preparation manifest; those fields describe the primary selected "
            "target, not the intermediate checkpoint's own pool/training time. Their independent checkpoint "
            "SHA256 and AP/replay identities are correct, and the inherited fields are not used to compute "
            "their bounds. The working preparation code now binds the intermediate's own pool and candidate "
            "ID and leaves its unmeasured training time unavailable. The original launched code is preserved "
            "read-only under frozen/run.py; original manifests and results are unchanged.",
            "",
            "SRO-FA is frozen at its own recorded validation choice and evaluated at the **neural target radius**, "
            "not its training radius. Its common-pool maximum is only a lower bound; no upper bound is claimed. "
            "Its historical closed-cell, first-match boundary convention is retained.",
            ""]
    for name in "ABCDE":
        text.extend([f"## Table {name}", "", table(folder, f"table_{name}", headers[name], tables[name]), ""])
    times = [r["wall_time_s"] for r in results]
    timing = dict(count=len(times), mean=statistics.mean(times), median=statistics.median(times),
                  minimum=min(times), maximum=max(times), unit="seconds",
                  overall_sweep_elapsed_seconds=receipt.get("wall_time_s"),
                  current_scope="certification only; cached training is not current model training")
    timing["by_target_radius"] = {}
    for radius in sorted({r["radius"] for r in results}):
        values = [r["wall_time_s"] for r in results if r["radius"] == radius]
        timing["by_target_radius"][radius] = dict(Ntrain=results[0]["Ntrain"],
            method="frozen-policy certification", count=len(values),
            mean=statistics.mean(values), median=statistics.median(values),
            minimum=min(values), maximum=max(values), unit="seconds")
    (folder / "runtime_summary.json").write_text(json.dumps(timing, indent=2)+"\n")
    text.extend(["## Runtime and scope", "", str(timing), "",
                 "Per-box wall times, solver runtimes, statuses, gaps, iterations and timestamps are preserved "
                 "in AP result files. Per-policy AP sweep elapsed time is not the sum of concurrent box "
                 "wall times. Historical nominal and CCG timings, when recorded by the replay manifest, "
                 "remain cached metadata rather than new training timings. SRO-FA construction/optimization "
                 "and independent expected-cost evaluation were not rerun. Unavailable historical fields "
                 "require a rerun to measure, not an estimate.",
                 "",
                 "## Limitations and expansion",
                 "",
                 "Only R3, Ntotal=50, zero fixed fee is covered here. R10 and larger samples are not inferred "
                 "from these results. No SDDP/TS-DDR retailer comparison is applicable. No population expected-cost "
                 "optimality follows from a training SRO gap. No frozen-policy robustness profile is included: "
                 "other-radius-trained checkpoints are reevaluated on the same target, not scored on their "
                 "own training-radius objectives. Seed zero is an implementation pilot, not independent "
                 "confirmation; repeated seed-zero results in a full cohort must not be counted twice.",
                 "",
                 f"Frozen execution manifest: [manifest.json](./manifest.json); source "
                 f"identity includes {len(manifest['sources'])} computational files.",
                 "Raw completed results: [results.json](./results.json); "
                 "solver models/logs/solutions and witness replays are under each seed folder."])
    (folder / "REPORT.md").write_text("\n".join(text)+"\n")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for r in results:
        s = r["seed"]
        if r["selected_policy"]["upper"] is not None:
            axes[0].plot([s, s], [r["global_lower"], r["selected_policy"]["upper"]], color="tab:blue")
            axes[0].scatter([s, s], [r["global_lower"], r["selected_policy"]["upper"]], s=18)
        if r["certified_gap"] is not None:
            axes[1].scatter(s, 100*r["certified_gap"], color="tab:blue")
        axes[2].plot([s, s], [r["initial_tree"]["lower"], r["augmented_tree"]["lower"]], color="tab:green")
    axes[0].set_title("Unrestricted LB and selected NN UB")
    axes[1].set_title("Selected global gap (%)")
    axes[2].set_title("Finite-pool LB before/after corners")
    for ax in axes:
        ax.set_xlabel("Training seed")
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(folder / "certificates.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for s, lower, upper in profiles:
        if lower is not None and upper is not None:
            ax.plot([s, s], [lower, upper], color="tab:blue")
            ax.scatter([s, s], [lower, upper], s=18)
    ax.axhline(0., color="black", linewidth=.8)
    ax.set(xlabel="Training seed", ylabel="Nominal minus selected SRO cost",
           title="Paired same-instance numerical difference bounds")
    fig.tight_layout()
    fig.savefig(folder / "paired_robust_vs_nominal.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
