"""Write index.html from template.html and results.json."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
tpl = open(os.path.join(HERE, "template.html"), encoding="utf-8").read()
res = open(os.path.join(HERE, "results.json"), encoding="utf-8").read()
open(os.path.join(HERE, "index.html"), "w", encoding="utf-8").write(tpl.replace("/*RESULTS*/null", res))
print("wrote index.html", os.path.getsize(os.path.join(HERE, "index.html")) // 1024, "KB")
