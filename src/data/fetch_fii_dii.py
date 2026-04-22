import time
import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

url = "https://www.moneycontrol.com/markets/fii-dii-data/cash/"

options = webdriver.ChromeOptions()
options.add_argument("--start-maximized")

driver = webdriver.Chrome(
    service=Service(ChromeDriverManager().install()),
    options=options
)

driver.get(url)
time.sleep(5)

html = driver.page_source
driver.quit()

tables = pd.read_html(html)

print("Tables found:", len(tables))

for i, table in enumerate(tables):
    print(f"\nTABLE {i}")
    print(table.head())