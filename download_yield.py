import requests
from pathlib import Path

record_id = "18630006"
output = Path("data/external/yield")
output.mkdir(parents=True, exist_ok=True)

api = f"https://zenodo.org/api/records/{record_id}"
response = requests.get(api, timeout=60)
response.raise_for_status()

record = response.json()

for item in record["files"]:
    name = item["key"]
    url = item["links"]["self"]
    destination = output / name

    print(f"Téléchargement : {name}")

    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(destination, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

print("Téléchargement terminé.")
