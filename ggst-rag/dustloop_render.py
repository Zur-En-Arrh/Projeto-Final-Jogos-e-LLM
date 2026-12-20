import requests

characters = [
    "Sol",
    "Ky",
    "May"
]


headers = {"User-Agent": "meu-script-pessoal/1.0 (seu-email@exemplo.com)"}
for char_name in characters:
    r = requests.get("https://www.dustloop.com/w/GGST/"+char_name, headers=headers, timeout=30)
    r.raise_for_status()

    with open("dustloop_pages/"+char_name+".html", "w", encoding="utf-8") as f:
        f.write(r.text)