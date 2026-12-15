import requests
from bs4 import BeautifulSoup
import time
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import re
from datetime import datetime, timedelta

def parse_published_datetime(dt_str):
    # Remove 'Published ' prefix
    dt_str = dt_str.replace('Published ', '')
    dt_str = dt_str.replace(' EST', '')
    # Insert space between year and time if missing (e.g., '202511:32' -> '2025 11:32')
    dt_str = re.sub(r'(\d{4})(\d{1,2}:\d{2})', r'\1 \2', dt_str)
    # Parse with strptime
    return datetime.strptime(dt_str, '%a, %b %d %Y %I:%M %p') + timedelta(hours=-1)

def getquote(instrument):
    url = f'https://finance.yahoo.com/quote/{instrument}'

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'}

    response = requests.get(url, headers=headers, verify=False)
    soup = BeautifulSoup(response.text, 'html.parser')

    # Find headline elements (this may change if CNBC updates their site)
    prices = soup.find_all('div', class_='container yf-1vmxbei')
    price_out = re.split('[+-]', prices[0].get_text(strip = True))[0]

    print(price_out)

    return float(price_out)


def aaplsentiment(nlp, time_in, max_headlines):
    # CNBC homepage
    url = 'https://www.cnbc.com/quotes/AAPL?qsearchterm=aapl'

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'}

    response = requests.get(url, headers=headers, verify=False)
    soup = BeautifulSoup(response.text, 'html.parser')

    # Find headline elements (this may change if CNBC updates their site)
    headlines = soup.find_all('a', class_='LatestNews-headline')

    counts = {'positive':0, 'neutral': 0, 'negative':0}
    total_headlines = 0

    for headline in headlines:
        headline_text = headline.get_text(strip=True)
        print(headline.get_text(strip=True))
        link = headline['href']
        print('Link:', headline['href'])

        ##### Go into Link #####
        response = requests.get(link, headers=headers, verify=False)
        soup = BeautifulSoup(response.text, 'html.parser')

        publish_time = soup.find_all('time')

        if len(publish_time) > 0:
            published_time_out = parse_published_datetime(publish_time[0].get_text(strip=True))
            print(f"Published {published_time_out}")

            if published_time_out < time_in:
                keypoints = soup.find_all('div', class_='RenderKeyPoints-list')
                if len(keypoints) > 0:
                    text_in = keypoints[0].get_text(strip=True)
                else:
                    text_in = headline_text
                print(text_in)

                result = nlp(text_in, truncation = True)
                print(result)

                if result[0]['score'] > 0.5:
                    counts[result[0]['label']] += 1
                    total_headlines += 1
                    if total_headlines >= max_headlines:
                        break
        
    return counts['positive'] - counts['negative']

def globalsentiment(nlp, time_in, max_headlines):
    # CNBC homepage
    url = 'https://www.cnbc.com' 

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'}

    response = requests.get(url, headers=headers, verify=False)
    soup = BeautifulSoup(response.text, 'html.parser')

    # Find headline elements (this may change if CNBC updates their site)
    headlines = soup.find_all('a', class_='LatestNews-headline')

    counts = {'positive':0, 'neutral': 0, 'negative':0}
    total_headlines = 0

    for headline in headlines:
        headline_text = headline.get_text(strip=True)
        print(headline.get_text(strip=True))
        link = headline['href']
        print('Link:', headline['href'])

        ##### Go into Link #####
        response = requests.get(link, headers=headers, verify=False)
        soup = BeautifulSoup(response.text, 'html.parser')

        publish_time = soup.find_all('time')
        if len(publish_time) > 0:
            published_time_out = parse_published_datetime(publish_time[0].get_text(strip=True))
            print(f"Published {published_time_out}")

            if published_time_out < time_in:
                keypoints = soup.find_all('div', class_='RenderKeyPoints-list')
                if len(keypoints) > 0:
                    text_in = keypoints[0].get_text(strip=True)
                else:
                    text_in = headline_text
                print(text_in)

                result = nlp(text_in, truncation = True)
                print(result)

                if result[0]['score'] > 0.5:
                    counts[result[0]['label']] += 1
                    total_headlines += 1
                    if total_headlines >= max_headlines:
                        break
        
    return counts['positive'] - counts['negative']

if __name__ == "__main__":

    model_path = r'C:\Users\bailey.lin\Documents\finbert'
    nlp = pipeline("sentiment-analysis",model=model_path,tokenizer=model_path)

    time_in = datetime.now() + timedelta(minutes=-15)
    max_headlines = 10

    # sentiment = globalsentiment(nlp, time_in, max_headlines)
    # print(sentiment)

    # aapl_sentiment = aaplsentiment(nlp, time_in, max_headlines)
    # print(aapl_sentiment)
    while True:
        aapl_price = getquote('AAPL')
        time.sleep(2)  # Give it time to get initial price