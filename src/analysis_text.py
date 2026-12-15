"""Student-written analysis paragraphs, kept outside the report scripts so a re-run never overwrites them.

A file such as reports/analysis/partA.md holds one section per paragraph:

    ## rain_reading
    <!-- comments like this one are ignored -->
    Your own paragraph. Numbers can be written as {rain_median_diff}, which the script fills in.

render() returns the section's text with every {name} replaced by the script's value. A section that is
missing or empty (comments do not count) falls back to the script's default text, and the script reports
how many sections still use it. An unknown {name} raises an error, so a typo cannot slip into the report.
"""
import os
import re

_SECTION = re.compile(r"^## +(\w+) *$", re.M)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_PLACEHOLDER = re.compile(r"\{(\w+)\}")


class AnalysisText:
    def __init__(self, path):
        self.path = path
        self.sections = {}
        self.used_own, self.used_default = [], []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                text = f.read()
            parts = _SECTION.split(text)
            for key, body in zip(parts[1::2], parts[2::2]):
                self.sections[key] = _COMMENT.sub("", body).strip()

    def render(self, key, default, values):
        own = self.sections.get(key, "")
        if not own:
            self.used_default.append(key)
            return default

        def fill(m):
            name = m.group(1)
            if name not in values:
                raise KeyError(f"{self.path}, section '{key}': unknown placeholder {{{name}}}; "
                               f"available: {', '.join(sorted(values))}")
            return str(values[name])

        self.used_own.append(key)
        return _PLACEHOLDER.sub(fill, own)

    def replace_paragraph(self, R, key, marker, values, prefix="", keep_through=None):
        """In the list of report chunks R, swap the one chunk containing `marker` for the student's text.

        `prefix` (for example a bold label or a computed fact) is kept in front of the student's text.
        `keep_through` instead keeps the chunk's own opening, up to and including the first occurrence of that
        string (for example a heading line with computed numbers). A missing or empty section leaves the chunk
        as it is. Exactly one chunk must contain the marker."""
        hits = [i for i, chunk in enumerate(R) if marker in chunk]
        if len(hits) != 1:
            raise ValueError(f"marker for section '{key}' found in {len(hits)} report chunks, expected 1: {marker!r}")
        i = hits[0]
        default = R[i].strip("\n")
        if keep_through is not None:
            cut = default.index(keep_through) + len(keep_through)
            prefix = default[:cut]
        text = self.render(key, default, values)
        if text is not default:
            lead = R[i][: len(R[i]) - len(R[i].lstrip("\n"))]
            R[i] = lead + prefix + text + "\n"

    def summary(self):
        n = len(self.used_own) + len(self.used_default)
        msg = f"own-words analysis: {len(self.used_own)}/{n} sections from {self.path}"
        if self.used_default:
            msg += f"; still default text: {', '.join(self.used_default)}"
        return msg
