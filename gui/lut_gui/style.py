from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

INK, MUTED, FAINT = "#191919", "#666666", "#dddddd"
BLUE, ORANGE = "#257de0", "#f47230"
COVERAGE = LinearSegmentedColormap.from_list("coverage", ["#dcebfb", "#8fbdf0", BLUE, "#12509b", "#0a2c57"])
COVERAGE.set_under("#ffffff")  # cells from which nothing is seen

STATUS = {"ready": "✔ Ready", "outdated": "⚠ Outdated", "missing": "– Missing"}


def make_canvas(parent, widths=(1,)):
    """A canvas with axes side by side. The layout is fixed: working it out on every draw makes dragging slow."""
    figure = Figure(facecolor="white")
    axes = figure.subplots(1, len(widths), squeeze=False, gridspec_kw=dict(
        width_ratios=widths, left=0.05, right=0.985, top=0.94, bottom=0.08, wspace=0.13))[0]
    for ax in axes:
        ax.set_anchor("N")  # line up the tops
    return FigureCanvasTkAgg(figure, parent), axes


def style_axes(ax, title: str, xlabel: str, ylabel: str):
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)
    for side in ax.spines.values():
        side.set_color(FAINT)
    ax.set_aspect("equal")


def draw_field(ax, tags: dict, length: float, width: float, title: str):
    """The field's outline with all tags. tags: from vector_vision's host_mirror."""
    ax.clear()
    style_axes(ax, title, "x (m)", "y (m)")
    ax.set_xlim(-0.6, length + 0.6)
    ax.set_ylim(-0.6, width + 0.6)
    ax.plot([0, length, length, 0, 0], [0, 0, width, width, 0], color=MUTED, linewidth=1)
    groups = {}  # tags mounted (almost) on the same spot share a label
    for tag_id, tag in tags.items():
        x, y = tag["center"][:2]
        dx, dy = tag["facing"]
        ax.plot([x, x + 0.25 * dx], [y, y + 0.25 * dy], color=INK, linewidth=1, zorder=4)
        ax.plot(x, y, "s", color=INK, markersize=3.5, zorder=4)
        key = next((k for k in groups if abs(k[0] - x) + abs(k[1] - y) < 0.2), (x, y))
        groups.setdefault(key, []).append((tag_id, dx, dy))
    for (x, y), members in groups.items():
        for tag_id, dx, dy in members:
            ax.annotate(str(tag_id), (x, y), (11 * dx, 11 * dy), textcoords="offset points", ha="center", va="center",
                        fontsize=7, color=INK, zorder=5,
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.75))
