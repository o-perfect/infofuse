"""Figure style (reference data-viz palette, light mode) and saving."""
from infofuse.paths import FIGURES

# categorical slots 1-8: assign in this order, never cycled
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK_2 = "#191919", "#666666"    # primary / secondary text
GRID = "#e7e7e7"
MUTED = "#c8c8c8"                    # context marks (all detections, short tracks)


def style(*axes):
    """Recessive hairline grid behind the data."""
    for ax in axes:
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def save(fig, name, dpi=120):
    """Save to derived/figures/<name> and say so."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=dpi)
    print(f"saved {FIGURES / name}")
