"""Turn a shaky pen stroke into a line an edit can use.

    python -m examples.clean_sketch
"""
import random

from examples.sew_skirt import panel
from sketch import linework

random.seed(1)
# a hand-drawn, roughly level line 8cm above the hem, both ends a bit short
stroke = [None] + [["skirt", x + random.uniform(-.2, .2), 23 + random.uniform(-.25, .25)]
                   for x in range(-28, 29)]
_, notes, lines = linework.build(stroke, {"pieces": [panel()]})

if __name__ == "__main__":
    print(f"{len(stroke) - 1} pen points became {len(lines[0]['points'])}")
    print(notes[0])
