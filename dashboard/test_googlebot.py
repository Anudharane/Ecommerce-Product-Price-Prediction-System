import requests
from bs4 import BeautifulSoup
import json
import re

url = "https://www.flipkart.com/kaliram-sons-brass-metal-crystal-copper-zinc-copper-necklace-set/p/itm53406f52e3cfb"
headers = {'User-Agent': 'Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)'}
resp = requests.get(url, headers=headers)
soup = BeautifulSoup(resp.text, 'html.parser')

specs = {}
print("=== TR TD ===")
for row in soup.find_all('tr'):
    cols = row.find_all('td')
    if len(cols) >= 2:
        print("TABLE TR TD:", cols[0].get_text().strip(), cols[1].get_text().strip())

print("\n=== DIV ROW COL ===")
for row in soup.find_all('div', class_='row'):
    cols = row.find_all('div', class_='col')
    if len(cols) >= 2:
        print("DIV ROW COL:", cols[0].get_text().strip(), cols[1].get_text().strip())

print("\n=== REGEX 1 ===")
matches = re.finditer(r'"name":"([^"]+)"\s*,\s*"values?"\s*:\s*\[\s*"([^"]+)"', resp.text)
for m in matches:
    print("REGEX:", m.group(1), m.group(2))

print("\n=== REGEX 2 ===")
matches2 = re.finditer(r'\{"key":"([^"]+)","value":"([^"]+)"\}', resp.text)
for m in matches2:
    print("REGEX2:", m.group(1), m.group(2))

print("Total HTML Len:", len(resp.text))
