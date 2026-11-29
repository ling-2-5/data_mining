# -*- coding: utf-8 -*-
"""
Created on Sun Sep 27 14:21:58 2026

@author: Neal

Given that the shareholder information for certain stock codes (for example,
    000001, 000002, and 000003) is provided at the following URLs:
    - https://vip.stock.finance.sina.com.cn/corp/go.php/vCI_StockHolder/stockid/000001/displaytype/30.phtml
    - https://vip.stock.finance.sina.com.cn/corp/go.php/vCI_StockHolder/stockid/000002/displaytype/30.phtml
    - https://vip.stock.finance.sina.com.cn/corp/go.php/vCI_StockHolder/stockid/000003/displaytype/30.phtml
    - ...

You are required to collect shareholder information for the stocks listed 
in the `selected_stocks` variable.

Make sure to include the following six columns in your table::
    1. stock - 股票代码 / Stock code
    2. rank - 编号 / Shareholder rank
    3. org_name - 股东名称 / Shareholder name
    4. shares - 持股数量(股) / Number of shares held
    5. percentage - 持股比例(%) / Percentage of shares held
    6. nature - 股本性质 / Nature of equity
    
Then perform the analysis on the collected shareholder information to answer
the questions.
   
Note:
    1) Pay careful attention to special characters, particularly in the `rank`, 
        `shares`, and `percentage` columns; you may use regular expressions 
        via the `re` package to clean these fields if needed.
    2) Ensure that you convert data types appropriately (e.g., numerical for `shares` and `percentage`).
    3) Refer to the examples in the lecture notes for guidance on how to structure
        your analysis and the kinds of insights you are expected to provide.
    4) Do not normalize `org_name` during the apinalysis
        
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
import time

chrome_header = {  "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/60.0.3112.113 Safari/537.36",
            "Accept":"text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            "Accept-Encoding":"gzip, deflate, sdch",
            "Accept-Language":"zh-TW,zh;q=0.8,en-US;q=0.6,en;q=0.4,zh-CN;q=0.2"
        }

data_file= './data/stock_shareholders.csv'
selected_stocks = ('601398','601857','601728','600276','601166','600887','601816','601328',
              '003816','300750','688256','300999','000651','300760','002415')


stock_share_prices = {'688256.CH': 73.41, '000651.CH': 40.11, '002415.CH': 30.92, '003816.CH': 3.68, 
               '300750.CH': 365.0, '300760.CH': 238.5, '300999.CH': 32.15, '600276.CH': 71.1, 
               '600887.CH': 27.73, '601166.CH': 20.28, '601328.CH': 6.89, '601398.CH': 7.28, 
               '601728.CH': 6.78, '601816.CH': 5.23, '601857.CH': 8.19}


print('There are', len(selected_stocks), 'stocks in selected_stocks')

base_url = 'https://vip.stock.finance.sina.com.cn/corp/go.php/vCI_StockHolder/stockid/{}/displaytype/30.phtml' 
row_count = 0

#create a list to store the crawled share-holdoing records
results=[]

# collect shareholding information of stock in `selected_stocks` one by one
for stock in selected_stocks: 
    #prepare the request URL with desired parameters
    url = base_url.format(stock)     
    print("Now we are scraping stock",stock)
    #send http request with Chrome http header
    response = requests.get(url,headers = chrome_header)
    if response.status_code == 200:
        response.encoding =  re.search(r'charset=([\w-]+)', response.text).group(1) #TODO ++insert your code here++  look for charset in html
        root = BeautifulSoup(response.text,"html.parser") 
        # search the table storing the shareholder information
        table = root.find('table',attrs={'id':'Table1'}) #TODO ++insert your code here++ to locate the target table
   
        # Indicator of whether entering the target area/row of table
        target_found = False
        
        # list all rows the table, i.e., tr tags
        rows =  table.find_all('tr') #TODO ++insert your code here++ to find all rows under the table
    
        for row in rows: #iterate rows
            
            # Start of target rows/area in the table, 
            # i,e., it includes an "a" tag with name = '2026-06-30'
            if row.find("a", attrs={"name": "2026-06-30"}) :  #TODO ++ your code here++ to locate the start of target area/rows
                target_found = True
            
            if target_found: # When processing the target rows
                # list all columns of the row , i.e., td tags
                columns =  row.find_all("td") #TODO ++insert your code here++ to find all rows under the row
                # If the row includes 5 columns, i.e., it is record of shareholding information
                if len(columns) == 5: 
                    # define a record with stock pre-filled and then store columns of the row/record
                    record=[stock+".CH",]
                    for col in columns: #iterate colums
                        record.append(col.get_text().strip().strip(""))
                    
                    # Filter and save the valid `record` to `results` list                      
                    if record[1] != '编号':
                        results.append(record)#TODO ++insert your code here++ to save `record` to `results` list 
                    row_count+=1
               
                elif len(columns) == 1: 
                    # Empty row indicates the end of the target rows/records
                    target_found = False
        time.sleep(1)
        
sharehold_records_df = pd.DataFrame(columns=['stock', 'rank', 'org_name', 
                         'shares', 'percentage', 'nature'], data = results)
print("\n", "="*20)
print('Crawled and saved {} records of shareholder information of selected_stocks '.format(len(sharehold_records_df)) )

print(sharehold_records_df.info())

#TODO ++insert your code here++ to answer Q2-1, Q2-2, Q2-3 and Q2-4

sharehold_records_df['rank'] = pd.to_numeric(
    sharehold_records_df['rank'].str.replace(r'\D', '', regex=True)) # Convert rank to numeric and remove any non-digit characters
sharehold_records_df['shares'] = pd.to_numeric(
    sharehold_records_df['shares'].str.replace(r'[^\d.]', '', regex=True)) # Convert shares to numeric and remove any non-numeric characters
sharehold_records_df['percentage'] = pd.to_numeric(
    sharehold_records_df['percentage'].str.replace(r'[^\d.]', '', regex=True)) # Convert percentage to numeric and remove any non-numeric characters

#q2-1, identify nature of equity that contains "流通H股" and count the number of unique org_name
print("\n", "="*20)
mask = sharehold_records_df['nature'].apply(lambda x: '流通H股' in x)
print('Q2-1:', sharehold_records_df[mask]['org_name'].nunique())

#q2-2, count the number of records for each org_name and find the org_name with the most records
print("\n", "="*20)
vc = sharehold_records_df['org_name'].value_counts()
print('Q2-2:', vc.idxmax(), vc.max())

#q2-3
print("\n", "="*20)
top3_df = sharehold_records_df[sharehold_records_df['rank'] <= 3] # filter the top 3 shareholders of each stock
t3 = top3_df.groupby('stock')['percentage'].sum().sort_values(ascending=False) # group by stock and sum the percentage of top 3 shareholders, then sort by percentage
print('Q2-3:', t3.index[0], t3.iloc[0]) # print the stock with the highest percentage of top 3 shareholders and the percentage

#q2-4
print("\n", "="*20)
sharehold_records_df['val'] = (sharehold_records_df['shares']
        * sharehold_records_df['stock'].map(stock_share_prices)) # calculate the value of shares held by each shareholder
tv = sharehold_records_df.groupby('org_name')['val'].sum().sort_values(ascending=False) # group by org_name and sum the value of shares held, then sort by value
print('Q2-4:', tv.index[0], tv.iloc[0]) # print the org_name with the highest total value of shares held and the value 