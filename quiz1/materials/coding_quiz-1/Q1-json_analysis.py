# -*- coding: utf-8 -*-
"""
Created on Sat Sep 20 14:47:45 2025

@author: Neal

You are required to analyze the following 10 JSON files and provide answers 
    to the questions in the answer book. The files to be analyzed are:
    1. nvda_1.json
    2. nvda_2.json
    3. nvda_3.json
    4. nvda_4.json
    5. nvda_5.json
    6. tsla_1.json
    7. tsla_2.json
    8. tsla_3.json
    9. tsla_4.json
   10. tsla_5.json

Note:
    1) Remove Duplicates: As you analyze the data, make sure to skip or remove
        any duplicate posts that share the same "id". 
    2. Handle Missing Data: For any user object lacking a valid "followers_count," 
        assume a value of 0.
    3. Text Normalization: Convert the "text" content of each post to uppercase 
        for case-insensitive matching. 
    4. Refer to stats.spearmanr() function
"""

import json
from scipy import stats
    
with open("./data/nvda_1.json",'r', encoding = "utf-8") as rf:
    nvdia_page_1 = json.load(rf)
    
print('The 1st post object is: `nvdia_page_1["list"][0]`, and its "text" attribute is:\n {}'.format(
    nvdia_page_1['list'][0]['text']) )
    
print('\n\n The user object of the 2nd post is: `nvdia_page_1["list"][1]["user"]` and its "screen_name" attribute is: \n {}'.format(
    nvdia_page_1['list'][1]['user']['screen_name']) )

#%%  Hints for Q1-1
print("\n", "="*20)
print("Hints for Q1-1")
total_post = 0
unique_posts = set()
for post in nvdia_page_1["list"]:
    total_post += 1
    unique_posts.add(post["id"])

print(f"There are {len(unique_posts)} unique posts out of {total_post} total posts for `nvda_1.json`")

#TODO ++insert your code here++ to answer Q1-1 and Q1-2 and Q1-3


print("\n", "="*20)
print('Q1-1: How many unique posts are there across all JSON files ?')

file_names = [
    "nvda_1.json", "nvda_2.json", "nvda_3.json", "nvda_4.json", "nvda_5.json",
    "tsla_1.json", "tsla_2.json", "tsla_3.json", "tsla_4.json", "tsla_5.json"
]
total_post = 0  # q1
unique_posts_id = set()   # to store unique post IDs across all files
all_unique_posts = {}  # To store unique post across all files

unique_posts_source_and_text = set()  #q2

view_counts1 = []  #q3
followers_counts1 = []
view_counts2 = []  
followers_counts2 = []


for file in file_names:
    with open(f"./data/{file}", 'r', encoding="utf-8") as rf:
        data = json.load(rf)
    for post in data["list"]:
        total_post += 1
        if post["id"] not in unique_posts_id:
            all_unique_posts[post["id"]] = post  # for q3, Store the unique post
        unique_posts_id.add(post["id"])     #q1
        # q2 Check if the post has a source other than "iPhone" and contains the specified text
        text_upper = post.get("text", "").upper()
        if post["source"] != "iPhone" and any(keyword in text_upper for keyword in ["LLM", "大语言模型", "大模型"]):
            unique_posts_source_and_text.add(post["id"])
        # q3 Collect view_count and followers_count for correlation calculation
        view_counts1.append(post.get("view_count", 0))
        fc=post.get("user", {}).get("followers_count", 0)
        followers_counts1.append(fc if fc is not None else 0)
        
        
for post in all_unique_posts.values():
    view_counts2.append(post.get("view_count", 0))
    fc=post.get("user", {}).get("followers_count", 0)
    followers_counts2.append(fc if fc is not None else 0)

print(f"There are {len(unique_posts_id)} unique posts out of {total_post} total posts for all 10 JSON files combined.")
print("\n", "="*20)
print(f'Q2:How many unique posts have a source other than "iPhone" and a `text` field containing "LLM", "大语言模型", or "大模型"?')
print(f"There are {len(unique_posts_source_and_text)} such unique posts.")
print("\n", "="*20)
print('Q3: What is the Spearman correlation coefficient between post `view_count` and the associated user\'s `followers_count`?  ')
print(f"{stats.spearmanr(view_counts1, followers_counts1).correlation:.2f}(using all posts, including duplicates)")
print(f"{stats.spearmanr(view_counts2, followers_counts2).correlation:.2f} (using only unique posts)")