"""Trace palette stops from PyNeuroScope (336c8b8).

MIT License

Copyright (c) 2026 Yoshihito Saito

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from matplotlib import colormaps
from matplotlib.colors import to_hex
import numpy as np

COLOR_MAPS = {
    "black": ["#394150"],
    "white": ["#cfd5df"],
    "Greys": ["#bdbdbd", "#969696", "#737373", "#525252", "#252525"],
    "Purples": ["#bcbddc", "#9e9ac8", "#807dba", "#6a51a3", "#54278f"],
    "Blues": ["#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c"],
    "Greens": ["#a1d99b", "#74c476", "#41ab5d", "#238b45", "#006d2c"],
    "Oranges": ["#fdae6b", "#fd8d3c", "#f16913", "#d94801", "#a63603"],
    "Reds": ["#fc9272", "#fb6a4a", "#ef3b2c", "#cb181d", "#a50f15"],
    "viridis": ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"],
    "plasma": ["#0d0887", "#7e03a8", "#cc4778", "#f89540", "#f0f921"],
    "inferno": ["#000004", "#57106e", "#bc3754", "#f98e09", "#fcffa4"],
    "magma": ["#000004", "#51127c", "#b73779", "#fc8961", "#fcfdbf"],
    "spring": ["#ff00ff", "#ff40bf", "#ff8080", "#ffbf40", "#ffff00"],
    "summer": ["#008066", "#40a666", "#80cc66", "#bff266", "#ffff66"],
    "autumn": ["#ff0000", "#ff4000", "#ff8000", "#ffbf00", "#ffff00"],
    "winter": ["#0000ff", "#0040df", "#0080bf", "#00bf9f", "#00ff80"],
    "cool": ["#00ffff", "#40bfff", "#8080ff", "#bf40ff", "#ff00ff"],
    "Wistia": ["#e4ff7a", "#ffed3f", "#ffc917", "#ff9a00", "#fc4e00"],
    "rainbow": ["#2d5bff", "#00a4ff", "#00d084", "#d8e52d", "#ff9d00", "#ff3d3d", "#b032ff"],
    "RdGy": ["#b40426", "#ffffff", "#000000"],
    "BuGy": ["#3b4cc0", "#ffffff", "#000000"],
}

MATPLOTLIB_COLOR_MAPS = ("PiYG", "PRGn", "BrBG", "PuOr", "RdBu")
COLOR_MAP_NAMES = [*COLOR_MAPS, *MATPLOTLIB_COLOR_MAPS]


def palette_colors(name: str, count: int) -> list[str]:
    if name in MATPLOTLIB_COLOR_MAPS:
        return [to_hex(color) for color in colormaps[name](np.linspace(0, 1, count))]
    anchors = COLOR_MAPS[name]
    values = np.array([[int(color[i:i + 2], 16) for i in (1, 3, 5)] for color in anchors])
    indices = np.linspace(0, len(anchors) - 1, count)
    rgb = np.rint(np.column_stack([np.interp(indices, np.arange(len(anchors)), values[:, axis])
                                   for axis in range(3)])).astype(int)
    return [f"#{red:02x}{green:02x}{blue:02x}" for red, green, blue in rgb]
