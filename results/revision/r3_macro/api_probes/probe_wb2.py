import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1] + "/scripts")
from external.download_utils import USER_AGENT
import requests
out = Path(sys.argv[2])
urls = {
    "indicator_meta_FB.AST.NPER.ZS": "https://api.worldbank.org/v2/indicator/FB.AST.NPER.ZS?format=json",
    "indicator_meta_SL.UEM.TOTL.ZS": "https://api.worldbank.org/v2/indicator/SL.UEM.TOTL.ZS?format=json",
}
for k, u in urls.items():
    r = requests.get(u, headers={"User-Agent": USER_AGENT}, timeout=120)
    (out / f"{k}.json").write_bytes(r.content)
    print(k, r.status_code, r.headers.get("Content-Type"), len(r.content))
    print("  ", r.content[:1500].decode("utf-8", "replace"))
    time.sleep(1.0)
