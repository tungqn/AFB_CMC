"""Assemble manuscript sections, number citations by first appearance (CMC/Vancouver)."""
import re, sys, json
sys.path.insert(0, "/home/user/afbnet2/paper")
from refs import REFS
files = ["s0_front.md", "s1_intro.md", "s2_related.md", "s3_methods.md", "s4_results.md", "s5_discussion.md",
         "s6_conclusion.md", "s7_decl.md"]
txt = {f: open(f"/home/user/afbnet2/paper/{f}").read() for f in files}
order = []
for f in files:
    for grp in re.findall(r"\[(@[^\]]+)\]", txt[f]):
        for k in re.findall(r"@(\w+)", grp):
            if k not in order:
                order.append(k)
num = {k: i + 1 for i, k in enumerate(order)}
missing = [k for k in order if k not in REFS]
assert not missing, missing


def fmt(nums):
    nums = sorted(set(nums))
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ",".join(str(n) for n in nums[i:j + 1]))
        i = j + 1
    return "[" + ",".join(out) + "]"


for f in files:
    txt[f] = re.sub(r"\[(@[^\]]+)\]", lambda m: fmt([num[k] for k in re.findall(r"@(\w+)", m.group(1))]), txt[f])
refs = "## References\n\n" + "\n".join(f"{i}. {REFS[k]}" for i, k in enumerate(order, 1))
unused = [k for k in REFS if k not in num]
json.dump(dict(sections=txt, refs=refs, order=order, unused=unused), open("/home/user/afbnet2/paper/assembled.json", "w"))
open("/home/user/afbnet2/paper/manuscript.md", "w").write("\n\n".join(txt[f] for f in files) + "\n\n" + refs + "\n")
print(len(order), "refs; unused:", unused)
