"""Write the three settings files and the paper's scenarios (read from arXiv) into int8/configs/."""
import json
from pathlib import Path
import requests
from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
REPO, OUT = HERE.parent / "dmlsd-fdsm-code-main", HERE / "configs"
OUT.mkdir(exist_ok=True)


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2))


def theirs(path, **changes):
    return {**json.loads((REPO / "configs" / path).read_text()), **changes}


save("duplex.json", theirs("duplex/personaplex.json", adapter="pp8_adapter:create_model", dtype="float16"))
save("asr.json", theirs("services/asr.json", device="cpu"))
save("llm.json", {"model": "google/gemini-3.8-flash", "endpoint": "http://127.0.0.1:8123/v1",
                  "decoding": {"temperature": 0.7, "top_p": 0.8}, "request_timeout_s": 400})

page = BeautifulSoup(requests.get("https://arxiv.org/html/2610.34991", timeout=60).text, "html.parser")
tables = {}
for fig in page.find_all("figure"):
    cap = fig.find("figcaption")
    cap = cap.get_text(" ", strip=True).lower() if cap else ""
    for kind in ("persona", "topic"):
        if kind not in tables and "verbatim" in cap and f"{kind} instruction" in cap:   # first match = test set
            tables[kind] = [[" ".join(c.get_text(" ", strip=True).split()) for c in row.find_all(["td", "th"])]
                            for row in fig.find_all("tr")][1:]
assert len(tables["persona"]) == 3 and len(tables["topic"]) == 10
for i in range(5):
    persona, topic = tables["persona"][i % 3], tables["topic"][i]
    save(f"s{i + 1}.json", {"persona": persona[-1], "topic": topic[-1]})
    print(f"s{i + 1}", "|", persona[0], "|", topic[0])