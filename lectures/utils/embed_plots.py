import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

GRAY = "#7F8C8D"    
BLUE = "#4472C4"
LIGHT_BLUE = "#AED6F1"
DARK_BLUE = "#5DADE2"
EDGE_COLOR = "black"
RED = "#C0392B"

  

def cars_pca(figsize=(10, 8)):
    np.random.seed(42)
    n_cars = 60
    # Generate synthetic data for dimensions
    # X-axis: Size (1 = Small/Compact, 5 = Large/SUV)
    size = np.random.uniform(1.0, 5.0, n_cars)

    # Y-axis: Color spectrum (1 = Warm tones/Red, 5 = Cool tones/Blue)
    color_spectrum = np.random.uniform(1.0, 5.0, n_cars)

    # Z-axis: Price (in thousands, influenced somewhat by size for realism)
    price = size * 15 + np.random.normal(0, 8, n_cars)
    price = np.clip(price, 10, 100) # Keep within a realistic range

    # Create the 3D figure
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(projection='3d')

    # Scatter plot: map the 'color_spectrum' variable to actual marker colors 
    # using a colormap (e.g., 'coolwarm' matches our red-to-blue axis intent)
    scatter = ax.scatter(
        xs=size, 
        ys=color_spectrum, 
        zs=price, 
        c=color_spectrum, 
        cmap='coolwarm', 
        s=70, 
        edgecolors='k', 
        alpha=0.85
    )

    # Set informative labels for the semantic vector space
    ax.set_xlabel(r'Size (Compact $\rightarrow$ Large)', labelpad=10, fontsize=11)
    ax.set_ylabel(r'Color Spectrum (Warm $\rightarrow$ Cool)', labelpad=10, fontsize=11)
    ax.set_zlabel('Price (thousand $)', labelpad=10, fontsize=11)
    # Add a color bar representing the color dimension
    cbar = fig.colorbar(scatter, ax=ax, pad=0.25, shrink=0.6)
    cbar.set_label('Color Metric', fontsize=10)

    # Adjust viewing angle for an optimal 3D perspective
    ax.view_init(elev=25, azim=135)

    plt.tight_layout()

def w2v_analogy(figsize=(11, 5)):
    """
    Recreates the classic word2vec analogy diagram
    """

    def draw_arrow(ax, start, end, color):
        ax.annotate(
            "",
            xy=end, xytext=start,
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                lw=2.2,
                mutation_scale=22,
                shrinkA=0, shrinkB=0,
            ),
            zorder=2,
        )

    def draw_label(ax, xy, text, ha="center", va="center", dx=0.0, dy=0.25):
        ax.text(
            xy[0] + dx, xy[1] + dy, text,
            fontsize=13, fontweight="bold",
            ha=ha, va=va, zorder=3,
        )

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=figsize)

    # ---------------------------------------------------------------- LEFT PANEL
    points_left = {
        "MAN":   (0.0, 4.0),
        "WOMAN": (2.0, 7.0),
        "UNCLE": (2.5, 1.0),
        "AUNT":  (5.0, 4.0),
        "KING":  (1.0, -4.0),
        "QUEEN": (4.0, -0.5),
    }

    pairs_left = [("MAN", "WOMAN"), ("UNCLE", "AUNT"), ("KING", "QUEEN")]
    for start_name, end_name in pairs_left:
        draw_arrow(ax_left, points_left[start_name], points_left[end_name], BLUE)

    label_offsets_left = {
        "MAN":   dict(dx=-0.35, dy=0.0, ha="right", va="center"),
        "WOMAN": dict(dx=0.0, dy=0.35, ha="center", va="bottom"),
        "UNCLE": dict(dx=0.0, dy=-0.35, ha="center", va="top"),
        "AUNT":  dict(dx=0.0, dy=0.35, ha="center", va="bottom"),
        "KING":  dict(dx=-0.35, dy=0.0, ha="right", va="center"),
        "QUEEN": dict(dx=0.8, dy=-0.15, ha="center", va="top"),
    }

    for name, xy in points_left.items():
        off = label_offsets_left[name]
        draw_label(ax_left, xy, name, **off)

    # ---------------------------------------------------------------- RIGHT PANEL
    points_right = {
        "KING":   (3.0, 0.0),
        "KINGS":  (1.0, 3.0),
        "QUEEN":  (5.5, 1.5),
        "QUEENS": (3.5, 4.5),
    }

    # Blue = "plural" vectors, Red = "gender" vectors
    draw_arrow(ax_right, points_right["KING"], points_right["KINGS"], BLUE)
    draw_arrow(ax_right, points_right["QUEEN"], points_right["QUEENS"], BLUE)
    draw_arrow(ax_right, points_right["KING"], points_right["QUEEN"], RED)
    draw_arrow(ax_right, points_right["KINGS"], points_right["QUEENS"], RED)
    

    label_offsets_right = {
        "KING":   dict(dx=0.0, dy=-0.35, ha="center", va="top"),
        "KINGS":  dict(dx=-0.35, dy=0.0, ha="right", va="center"),
        "QUEEN":  dict(dx=0.35, dy=0.0, ha="left", va="center"),
        "QUEENS": dict(dx=0.0, dy=0.35, ha="center", va="bottom"),
    }

    for name, xy in points_right.items():
        off = label_offsets_right[name]
        draw_label(ax_right, xy, name, **off)

    # ---------------------------------------------------------------- STYLING
    for ax, pts in [(ax_left, points_left), (ax_right, points_right)]:
        xs = [p[0] for p in pts.values()]
        ys = [p[1] for p in pts.values()]
        ax.set_xlim(min(xs) - 1.5, max(xs) + 1.5)
        ax.set_ylim(min(ys) - 1.5, max(ys) + 1.5)
        ax.set_aspect("equal")
        ax.axis("off")

    # vertical divider between panels
    fig.subplots_adjust(wspace=0.05)
    line = plt.Line2D([0.505, 0.505], [0.05, 0.95], transform=fig.transFigure,
                    color="black", linewidth=1)
    fig.add_artist(line)

    plt.tight_layout()


def plot_skipgram(figsize=(7, 3.2)):
    fig, ax = plt.subplots(figsize=figsize)

    # --- Node positions -------------------------------------------------------
    root_pos = (2.5, 0.0)
    root_word = "loves"

    leaf_words = ["the", "man", "his", "dog"]
    leaf_xs = [0.0, 1.4, 3.8, 5.2]
    leaf_y = 2.0
    leaf_positions = [(x, leaf_y) for x in leaf_xs]

    node_radius = 0.32

    # --- Draw arrows from root to each leaf (drawn first, so nodes sit on top)
    for (lx, ly) in leaf_positions:
        dx, dy = lx - root_pos[0], ly - root_pos[1]
        dist = (dx**2 + dy**2) ** 0.5
        ux, uy = dx / dist, dy / dist
        start = (root_pos[0] + ux * node_radius, root_pos[1] + uy * node_radius)
        end = (lx - ux * node_radius, ly - uy * node_radius)

        ax.annotate(
            "",
            xy=end, xytext=start,
            arrowprops=dict(
                arrowstyle="-|>",
                color=EDGE_COLOR,
                lw=1.4,
                mutation_scale=16,
                shrinkA=0, shrinkB=0,
            ),
            zorder=2,
        )
    # mark the center of the root node (e.g. to denote it's the head/center word)
    ax.plot(root_pos[0], leaf_y, marker="o", markersize=6,
        markerfacecolor="black", markeredgecolor="black", zorder=5)
    # --- Draw leaf nodes --------------------------------------------------------
    for word, (lx, ly) in zip(leaf_words, leaf_positions):
        circle = Circle((lx, ly), node_radius, facecolor=LIGHT_BLUE,
                        edgecolor=EDGE_COLOR, linewidth=1.2, zorder=3)
        ax.add_patch(circle)
        ax.text(lx, ly, word, ha="center", va="center", fontsize=11, zorder=4)

    # --- Draw root node ----------------------------------------------------------
    root_circle = Circle(root_pos, node_radius, facecolor=DARK_BLUE,
                        edgecolor=EDGE_COLOR, linewidth=1.2, zorder=3)
    ax.add_patch(root_circle)
    ax.text(root_pos[0], root_pos[1] -node_radius - 0.3, root_word,
            ha="center", va="top", fontsize=12)

    # --- Styling -----------------------------------------------------------------
    ax.set_xlim(-0.8, 6.0)
    ax.set_ylim(-1.0, 2.8)
    ax.set_aspect("equal")
    ax.axis("off")

    plt.tight_layout()





def token_embeddings(sentence="I love to code.",
                     tokens=None, token_ids=None, vectors=None,
                     n_dims=3, figsize=(12, 5.2)):
    """
    Illustrates the pipeline  text -> tokens -> token IDs -> embedding vectors.

    The default vectors are made up for illustration; only the first
    `n_dims` dimensions of each vector are shown (followed by a vertical
    ellipsis). Cells are shaded by value (blue = negative, red = positive).
    """
    if tokens is None:
        tokens = ["[CLS]", "i", "love", "to", "code", ".", "[SEP]"]
    if token_ids is None:
        token_ids = [101, 1045, 2293, 2000, 3642, 1012, 102]  # verify with bert-base-uncased
    if vectors is None:
        vectors = [
            [0.03, -0.01, -0.02], [0.05, 0.01, 0.00], [-0.04, -0.02, -0.02],
            [0.01, 0.00, -0.04], [0.00, 0.00, -0.33], [0.01, -0.42, -0.71],
            [-0.07, 0.02, -0.03],
        ]
    if not (len(tokens) == len(token_ids) == len(vectors)):
        raise ValueError("tokens, token_ids and vectors must have the same length")

    n = len(tokens)
    step, w = 1.3, 1.0
    x0 = 1.0                                   # left edge of first column
    x_last = x0 + step * (n - 1) + w
    x_mid = (x0 + x_last) / 2

    shown = np.array([v[:n_dims] for v in vectors], dtype=float)
    vmax = np.abs(shown).max() or 1.0
    cmap = plt.get_cmap("RdBu_r")

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(-1.2, x_last + 0.5)
    ax.set_ylim(2.1, 10.0)
    ax.axis("off")

    # Input sentence
    ax.text(x_mid, 9.4, f"\u201c{sentence}\u201d", ha="center", va="center",
            fontsize=18, fontstyle="italic")

    # Row labels
    for y, label in [(8.25, "Tokens"), (7.05, "Token IDs"), (3.75, "Embeddings")]:
        ax.text(-1.15, y, label, ha="left", va="center", fontsize=13,
                fontweight="bold", color=BLUE)

    def rbox(x, y, width, height, **kw):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                     boxstyle="round,pad=0,rounding_size=0.12", **kw))

    cell_h, top = 0.62, 5.0
    for i, (tok, tid, vec) in enumerate(zip(tokens, token_ids, vectors)):
        x, xc = x0 + i * step, x0 + i * step + w / 2

        # token pill and ID box
        rbox(x, 7.9, w, 0.7, fc=LIGHT_BLUE, ec=BLUE, lw=1.2)
        ax.text(xc, 8.25, tok, ha="center", va="center", fontsize=12)
        rbox(x, 6.7, w, 0.7, fc="white", ec=BLUE, lw=1.2)
        ax.text(xc, 7.05, str(tid), ha="center", va="center", fontsize=12,
                family="monospace")

        # arrow ID -> embedding column
        ax.annotate("", xy=(xc, top + 0.12), xytext=(xc, 6.6),
                    arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.2,
                                    shrinkA=0, shrinkB=0))

        # embedding column: one shaded cell per dimension
        bottom = top - cell_h * n_dims
        rbox(x - 0.04, bottom - 0.55, w + 0.08, top - bottom + 0.62,
             fc="white", ec=GRAY, lw=1.0)
        for j, val in enumerate(vec[:n_dims]):
            y = top - cell_h * (j + 1)
            ax.add_patch(Rectangle((x + 0.04, y + 0.03), w - 0.08, cell_h - 0.06,
                         fc=cmap(0.5 + 0.5 * val / vmax), ec="none", alpha=0.85))
            ax.text(xc, y + cell_h / 2, f"{val:.2f}", ha="center", va="center",
                    fontsize=10.5,
                    color="white" if abs(val) / vmax > 0.6 else "black")
        ax.text(xc, bottom - 0.25, "\u22ee", ha="center", va="center",
                fontsize=14, color=GRAY)

    # label on the arrows
    ax.text(x_mid, 5.85, "embedding lookup", ha="center", va="center",
            fontsize=11, color=GRAY, fontstyle="italic",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none"))

    plt.tight_layout()





def plot_skipgram(sentence="So long and thanks for all the fish",
                  center="thanks", window=2, outfile=None):
    """Illustrate the skip-gram model: the center word predicts its context words."""
    words = sentence.split()
    c = words.index(center)
    n = len(words)

    CENTER_COLOR, CONTEXT_COLOR, OTHER_COLOR = "orange", "lightblue", "lightgrey"
    box_w, box_h, gap = 1.3, 0.7, 0.35
    step = box_w + gap
    xs = [i * step for i in range(n)]            # left edge of each box
    mid = lambda i: xs[i] + box_w / 2            # horizontal center of box i

    fig, ax = plt.subplots(figsize=(13, 5))

    # word boxes
    for i, w in enumerate(words):
        if i == c:
            color = CENTER_COLOR
        elif abs(i - c) <= window:
            color = CONTEXT_COLOR
        else:
            color = OTHER_COLOR
        ax.add_patch(plt.Rectangle((xs[i], 0), box_w, box_h, facecolor=color,
                                   edgecolor="black", linewidth=1.5, zorder=2))
        ax.text(mid(i), box_h / 2, w, ha="center", va="center",
                fontsize=14, zorder=3)

    # arrows from the center word to each context word, with probability labels
    for offset in range(-window, window + 1):
        j = c + offset
        if offset == 0 or not 0 <= j < n:
            continue
        sign = "+" if offset > 0 else "-"
        label = rf"$P(w_{{t{sign}{abs(offset)}}}\,|\,w_t)$"

        # farther words get a bigger arc so the labels don't collide;
        # the sign makes every arc bow upward
        rad = -0.25 * abs(offset) * (1 if offset > 0 else -1)
        ax.add_patch(FancyArrowPatch((mid(c), box_h), (mid(j), box_h),
                                     connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle="-|>", mutation_scale=18,
                                     linewidth=1.8, color="dimgray", zorder=1))

        # put the label at the apex of the arc
        x0, x1 = mid(c), mid(j)
        apex_y = box_h + abs(rad) * abs(x1 - x0) / 2
        ax.text((x0 + x1) / 2, apex_y + 0.12, label, ha="center", va="bottom",
                fontsize=13,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

    ax.set_xlim(-0.3, xs[-1] + box_w + 0.3)
    ax.set_ylim(-0.4, box_h + 2.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Skip-gram model (window size {window}), center word: “{center}”",
                 fontsize=15)
    fig.tight_layout()
    return fig, ax

import matplotlib.pyplot as plt


def _bracketed_dots(ax, x0, y0, n_rows, n_cols, dx=0.28, dy=0.42, pad=0.2, tick=0.12):
    """Draw an n_rows x n_cols grid of dots inside [ ] brackets.
    (x0, y0) is the top-left dot. Returns (x_center, y_bottom) for labels."""
    xs = [x0 + j * dx for j in range(n_cols)]
    ys = [y0 - i * dy for i in range(n_rows)]
    ax.scatter([x for _ in ys for x in xs], [y for y in ys for _ in xs],
               s=28, color="black", zorder=3)

    left, right = xs[0] - pad, xs[-1] + pad
    top, bottom = ys[0] + pad, ys[-1] - pad
    kw = dict(color="black", linewidth=1.6)
    ax.plot([left + tick, left, left, left + tick], [top, top, bottom, bottom], **kw)
    ax.plot([right - tick, right, right, right - tick], [top, top, bottom, bottom], **kw)
    return (left + right) / 2, bottom


def plot_word2vec_matrices(n_vocab=6, n_dim=5, center_idx="j", outfile=None):
    """Word2vec parameters (U outside, V center) and the computation
    softmax(U . v_c^T) as a matrix/vector diagram."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    top_y = 0.0

    # --- parameters -----------------------------------------------------
    cx, by = _bracketed_dots(ax, 0.0, top_y, n_vocab, n_dim)
    ax.text(cx, by - 0.35, r"$U$", ha="center", va="top", fontsize=15, style="italic")
    ax.text(cx, by - 0.95, "outside", ha="center", va="top", fontsize=14)

    cx, by = _bracketed_dots(ax, 2.2, top_y, n_vocab, n_dim)
    ax.text(cx, by - 0.35, r"$V$", ha="center", va="top", fontsize=15, style="italic")
    ax.text(cx, by - 0.95, "center", ha="center", va="top", fontsize=14)

    # --- ellipsis ---------------------------------------------------------
    ax.text(4.25, top_y - 1.0, "...", ha="center", va="center",
            fontsize=20, fontweight="bold")

    # --- computations -----------------------------------------------------
    cx, by = _bracketed_dots(ax, 6.0, top_y, n_vocab, 1)
    ax.text(cx, by - 0.35, rf"$U \cdot v_{{{center_idx}}}^T$",
            ha="center", va="top", fontsize=15)
    ax.text(cx, by - 0.95, "dot product", ha="center", va="top", fontsize=14)

    cx, by = _bracketed_dots(ax, 7.9, top_y, n_vocab, 1)
    ax.text(cx, by - 0.35, rf"softmax$(U \cdot v_{{{center_idx}}}^T)$",
            ha="center", va="top", fontsize=15)
    ax.text(cx, by - 0.95, "probabilities", ha="center", va="top", fontsize=14)

    # --- headings ---------------------------------------------------------
    ax.text(-0.5, top_y + 0.9, "Word2vec parameters", fontsize=19,
            fontweight="bold", color="teal", va="bottom")
    ax.text(4.25, top_y + 0.9, "...", fontsize=19, fontweight="bold",
            color="teal", va="bottom", ha="center")
    ax.text(5.6, top_y + 0.9, "and computations", fontsize=19,
            fontweight="bold", color="teal", va="bottom")

    ax.set_xlim(-0.7, 9.6)
    ax.set_ylim(top_y - n_vocab * 0.42 - 2.0, top_y + 1.5)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    if outfile:
        fig.savefig(outfile, dpi=150)
    return fig, ax



