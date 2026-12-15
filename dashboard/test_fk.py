import requests
from bs4 import BeautifulSoup
import json
import re

url = "https://www.flipkart.com/apple-iphone-15-black-128-gb/p/itm6ac6485515ae4"
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
}
print("Fetching...")
resp = requests.get(url, headers=headers)
print("Status:", resp.status_code)
soup = BeautifulSoup(resp.text, 'html.parser')

scripts = soup.find_all('script')
for s in scripts:
    if s.string and 'window.__INITIAL_STATE__' in s.string:
        print("Found INITIAL_STATE!")
        match = re.search(r'window\.__INITIAL_STATE__\s*=\s*(\{.*?\});', s.string)
        if match:
            with open("fk_state.json", "w", encoding="utf-8") as f:
                f.write(match.group(1))
            print("Saved state.")
            break
else:
    print("No INITIAL_STATE found.")
    
# check JSON-LD
for s in soup.find_all('script', type='application/ld+json'):
    try:
        data = json.loads(s.string)
        if isinstance(data, list): data = data[0]
        print("JSON-LD:", list(data.keys()))
        if data.get('@type') == 'Product':
            print("Product Name:", data.get('name'))
            offers = data.get('offers', {})
            if isinstance(offers, list): offers = offers[0]
            print("Price:", offers.get('price'))
    except:
        pass
