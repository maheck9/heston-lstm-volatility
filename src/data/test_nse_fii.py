import requests

session = requests.Session()
headers = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://www.nseindia.com/"
}

session.get("https://www.nseindia.com", headers=headers)

tests = [
    "https://www.nseindia.com/api/fiidiiTradeReact?date=01-01-2024",
    "https://www.nseindia.com/api/fiidiiTradeReact?from=01-01-2024&to=31-01-2024",
]

for url in tests:
    r = session.get(url, headers=headers)
    print(url)
    print(r.status_code)
    print(r.text[:500])
    print("-"*50)