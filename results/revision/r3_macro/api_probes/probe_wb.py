import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1] + "/scripts")
from external.download_utils import USER_AGENT
import requests
out = Path(sys.argv[2])
urls = {
    "indicator_meta": "https://api.worldbank.org/v2/indicator/FS.AST.NPER.ZS?format=json",
    "cze_npl_source2": "https://api.worldbank.org/v2/country/CZE/indicator/FS.AST.NPER.ZS?format=json&per_page=200&source=2",
}
for k, u in urls.items():
    r = requests.get(u, headers={"User-Agent": USER_AGENT}, timeout=120)
    (out / f"{k}.json").write_bytes(r.content)
    print(k, r.status_code, r.headers.get("Content-Type"), len(r.content))
    print("  ", r.content[:900].decode("utf-8", "replace"))
    time.sleep(1.0)
print("UA used:", USER_AGENT)
