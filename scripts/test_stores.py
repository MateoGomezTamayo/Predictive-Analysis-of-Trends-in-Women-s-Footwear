import requests, json

stores = [
    "byfarshoes.com",
    "dolcevita.com",
    "publicdesire.com",
    "stevemadden.com",
    "aldoshoes.com",
    "missguided.com",
    "asos.com",
]

results = {}
for store in stores:
    try:
        r = requests.get(f"https://{store}/products.json?limit=5", timeout=10)
        if r.status_code == 200:
            prods = r.json().get("products", [])
            if prods:
                p = prods[0]
                imgs = p.get("images", [])
                img = imgs[0].get("src", "") if imgs else ""
                handle = p.get("handle", "")
                link = f"https://{store}/products/{handle}"
                print(f"OK   {store}: {len(prods)} products | {p.get('title','')}")
                print(f"     img : {img[:80]}")
                print(f"     link: {link}")
                results[store] = {"img": img, "link": link, "title": p.get("title")}
        else:
            print(f"FAIL {store}: HTTP {r.status_code}")
    except Exception as e:
        print(f"ERR  {store}: {e}")

print("\n--- JSON ---")
print(json.dumps(results, indent=2))
