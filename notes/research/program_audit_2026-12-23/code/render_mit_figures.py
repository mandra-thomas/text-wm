"""Presentation-only rendering of sealed MIT results; no statistics recalculated.
The original render function is preserved at implementation commit 9e79938.
Changes: footer clearance and explicit preservation-panel label.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

def plot(result):
    """A separate plot per run. Units of responsiveness differ between platforms."""
    from io import BytesIO
    from matplotlib.figure import Figure

    p = result["platform"]
    slots = result["intervals"]
    names = dict(fact="Facts", oracle_state="Supplied state", own_state="Generated state",
                 relevance_note="Relevance instruction", relevance_reasoning="Generated reasoning")
    categories = dict(U="Open, uninformative", F="Settled failure", S="Settled success")
    if p == "sb":
        categories = dict(F="Failure", S="Success")
    keys = [(m, g) for m in names for g in categories
            if any(s["method"] == m and s["group"] == g for s in slots)]
    methods = list(dict.fromkeys(m for m, _ in keys))
    h = 4.7 + .39*len(keys)
    fig = Figure(figsize=(11.5, h), dpi=125)
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=.295, right=.97, wspace=.64, top=1-1.4/h, bottom=1.65/h)
    fig.suptitle(f"{result['model']}   /   {'House' if p == 'ls' else 'TextWorld'}   /   {slots[0]['n']} units",
                 y=1-.18/h, fontsize=15)
    margin = next(s["margin"] for s in slots if s["measure"] == "x")
    left.axvspan(-margin, margin, color="#e9eef2")
    for ax in (left, right):
        ax.axvline(0, color="#56616a", lw=1)
        ax.grid(axis="x", color="#e7e9eb", lw=.6)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9)
    for s in slots:
        retention = s["measure"] == "u"
        x, primary = s["point"], s["bands"]["primary"]
        if retention:
            ax, y, color = right, methods.index(s["method"]), "#67458c"
        else:
            y = keys.index((s["method"], s["group"]))
            if p == "ls":
                y += -.13 if s["measure"] == "x" else .13
            ax, color = left, "#116b80" if s["measure"] == "x" else "#ac4929"
        if primary["low"] is not None:
            ax.hlines(y, primary["low"], primary["high"], color=color, lw=1.3)
        ax.plot(x, y, "o" if primary["low"] is not None else "x", color=color, ms=4.5)
    left.set_yticks(range(len(keys)), [names[m]+" · "+categories[g] for m, g in keys])
    right.set_yticks(range(len(methods)), [names[m] for m in methods])
    left.set_ylim(len(keys)-.45, -.55)
    right.set_ylim(len(methods)-.45, -.55)
    left.set_title("Change in absolute task movement", fontsize=11)
    right.set_title("Treated response minus\n90% of ordinary", fontsize=11)
    left.set_xlabel("Treated minus ordinary (nats)")
    right.set_xlabel("Open-slope scale" if p == "ls" else "Discrimination scale (nats)")
    legend = ("Blue shows magnitude after form averaging. Orange shows mean form magnitude." if p == "ls" else
              "Blue shows outcome magnitude. Discrimination includes the full evidence package.")
    fig.text(.04, .80/h, legend+" Shading marks the exploratory margin.", fontsize=9)
    fig.text(.04, .55/h, "Whiskers show nominal primary bands across 204 slots. A cross marks unavailable uncertainty. "
             "Sensitivity checks appear in intervals.jsonl.", fontsize=9)
    desc = ("Ordinary response undetected. Retention is uninformative." if
            not result["methods"][0]["ordinary_detected"] else "Positive response differences alone cannot establish selective correction.")
    fig.text(.04, .29/h, desc+" Only eligible comparisons are shown.", fontsize=9)
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for line in (args.input/'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        assert hashlib.sha256((args.input/name).read_bytes()).hexdigest() == expected, name
    args.output.mkdir(exist_ok=True, parents=True)
    sources = []
    for path in sorted(args.input.glob('*.json.gz')):
        result = json.loads(gzip.decompress(path.read_bytes()))['result']
        name = path.name.removesuffix('.json.gz')+'.png'
        data = plot(result)
        target = args.output/name
        if target.exists():
            assert target.read_bytes() == data, 'Refusing changed presentation output'
        else:
            target.write_bytes(data)
        sources.append(dict(input=path.name, input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            output=name, output_sha256=hashlib.sha256(data).hexdigest()))
    assert len(sources) == 11
    (args.output/'provenance.json').write_text(json.dumps(dict(
        scope='Presentation only: larger footer clearance and explicit preservation label. No metric changed.',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), sources=sources),indent=2)+'\n')
    names=sorted(p for p in args.output.iterdir() if p.is_file() and p.name!='SHA256SUMS')
    (args.output/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in names))
    print('Rendered 11 presentation figures from sealed numerical outputs.')

if __name__ == '__main__':
    main()
