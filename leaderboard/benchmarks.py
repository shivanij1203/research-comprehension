"""Plain-language notes on each benchmark, for readers who don't work in the field.

"lab" sets are posed expressions recorded in controlled conditions; "real-world"
sets are everyday photos with varied pose, lighting and image quality. Sizes are
only stated where they are well established (or confirmed by the papers here).
"""

from __future__ import annotations

BENCHMARKS: dict[str, dict[str, str]] = {
    "CK+": {"setting": "lab", "about": "Short lab videos of people acting out each expression. The extended version of CK."},
    "CK": {"setting": "lab", "about": "The original Cohn-Kanade set of posed expressions recorded in a lab."},
    "JAFFE": {"setting": "lab", "about": "213 posed photos of 10 Japanese women, one of the oldest sets in the field."},
    "MMI": {"setting": "lab", "about": "Lab-recorded videos of posed expressions."},
    "Oulu-CASIA": {"setting": "lab", "about": "Lab videos of posed expressions, recorded under normal and near-infrared light."},
    "Multi-PIE": {"setting": "lab", "about": "Lab photos of the same people from many camera angles and lighting setups."},
    "BU-3DFE": {"setting": "lab", "about": "3D face scans of posed expressions at several intensities."},
    "FER2013": {"setting": "real-world", "about": "About 35,000 small grayscale face images gathered from the web for a 2013 challenge."},
    "FERPlus": {"setting": "real-world", "about": "The FER2013 images relabeled, with 10 people labeling each image."},
    "RAF-DB": {"setting": "real-world", "about": "About 30,000 everyday photos from the internet, labeled by crowd workers."},
    "AffectNet": {"setting": "real-world", "about": "The largest set: internet photos found by searching emotion words, hundreds of thousands of them hand-labeled."},
    "SFEW": {"setting": "real-world", "about": "Still frames from movies, chosen to look like real situations."},
}

SETTING_LABELS = {"lab": "Lab photos", "real-world": "Real-world photos"}
