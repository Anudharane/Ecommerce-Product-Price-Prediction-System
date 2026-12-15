import json
from curl_cffi import requests
from bs4 import BeautifulSoup

def main():
    resp = requests.get('https://www.flipkart.com/kaliram-sons-brass-metal-crystal-copper-zinc-copper-necklace-set/p/itm53406f52e3cfb', impersonate='chrome120')
    soup = BeautifulSoup(resp.text, 'html.parser')
    
    # Try typical tables
    tables = soup.find_all('table')
    print(f"Found {len(tables)} tables")
    
    # Try div rows
    div_rows = soup.find_all('div', class_='row')
    print(f"Found {len(div_rows)} div class=row")
    
    # Check INITIAL_STATE for specifications
    import re
    match = re.search(r'window\.__INITIAL_STATE__\s*=\s*(.*?);', resp.text)
    if match:
        print("Found INITIAL_STATE, looking for 'attributes' or 'keySpecs'...")
        with open('fk_state_test.json', 'w', encoding='utf-8') as f:
            f.write(match.group(1))

    with open('fk_test.html', 'w', encoding='utf-8') as f:
        f.write(resp.text)
        
if __name__ == '__main__':
    main()
