from ibapi.client import EClient
from ibapi.wrapper import EWrapper
from ibapi.contract import Contract, ContractDetails
from ibapi.order import Order
import threading
import time
import pandas as pd
from collections import deque
import requests
from bs4 import BeautifulSoup
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import re
from datetime import datetime, timedelta


def parse_published_datetime(dt_str):
    # Remove 'Published ' prefix
    dt_str = dt_str.replace('Published ', '')
    dt_str = dt_str.replace('Updated ', '')
    dt_str = dt_str.replace(' EST', '')
    # Insert space between year and time if missing (e.g., '202511:32' -> '2025 11:32')
    dt_str = re.sub(r'(\d{4})(\d{1,2}:\d{2})', r'\1 \2', dt_str)
    # Parse with strptime
    return datetime.strptime(dt_str, '%a, %b %d %Y %I:%M %p') + timedelta(hours=-1)


def stocksentiment(nlp, time_in, max_headlines, ticker):
    # CNBC homepage
    url = f'https://www.cnbc.com/quotes/{ticker}?qsearchterm=aapl'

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

class TradingBot(EWrapper, EClient):
    def __init__(self, nlp_in, max_articles=50):
        EClient.__init__(self, self)
        self.nextOrderId = None
        self.current_price = [None, None]
        self.nlp = nlp_in
        self.historical_data = []
        self.articles = deque(maxlen = max_articles)
        self.labels = {'positive':0, 'neutral': 0, 'negative':0}
        self.news_headlines = []
        self.news_providers = []
        self.data_received = False
        self.current_position = [0, 0] # ← RENAMED from position to current_position
        self.current_position_news = [20, -10] # ← RENAMED from position to current_position
        self.current_bid = [0, 0] # ← RENAMED from position to current_position
        self.current_ask = [0, 0] # ← RENAMED from position to current_position
        self.ma_period = 30
        self.tick_received = False  # ← ADDED for debugging
        
    def nextValidId(self, orderId: int):
        """Receives next valid order ID"""
        super().nextValidId(orderId)
        self.nextOrderId = orderId
        print(f"Connected. Next order ID: {orderId}")
        
    def historicalData(self, reqId, bar):
        """Receives historical data bars"""
        self.historical_data.append({
            'date': bar.date,
            'close': bar.close,
            'volume': bar.volume
        })
        
    def historicalDataEnd(self, reqId, start, end):
        """Called when historical data is complete"""
        print(f"Historical data received: {len(self.historical_data)} bars")
        self.data_received = True
            
    def tickPrice(self, reqId, tickType, price, attrib):
        """Receives real-time price updates"""
        self.tick_received = True
        print(f"tickPrice - reqId: {reqId}, tickType: {tickType}, price: {price}")
        
        # Standard real-time ticks
        if tickType == 4:  # LAST price
            # self.current_price = price
            print(f"→ LAST PRICE: ${price}")
        elif tickType == 1:  # BID
            # if self.current_price is None:
                # self.current_price = price
            print(f"→ BID: ${price}")
        elif tickType == 2:  # ASK
            # if self.current_price is None:
                # self.current_price = price
            print(f"→ ASK: ${price}")
        
        # Delayed ticks (what you're actually getting)
        elif tickType == 68:  # DELAYED LAST
            self.current_price[reqId - 100] = price
            print(f"→ DELAYED LAST: ${price}")
        elif tickType == 66:  # DELAYED BID
            self.current_bid[reqId - 100] = price
            print(f"→ DELAYED BID: ${price}")
        elif tickType == 67:  # DELAYED ASK
            self.current_ask[reqId - 100] = price
            print(f"→ DELAYED ASK: ${price}")
        elif tickType == 75:  # DELAYED CLOSE
            if self.current_price is None:
                self.current_price[reqId - 100] = price
            print(f"→ DELAYED CLOSE: ${price}")
        
        # Other delayed ticks for reference
        elif tickType == 72:  # DELAYED HIGH
            print(f"→ DELAYED HIGH: ${price}")
        elif tickType == 73:  # DELAYED LOW
            print(f"→ DELAYED LOW: ${price}")
        elif tickType == 76:  # DELAYED OPEN
            print(f"→ DELAYED OPEN: ${price}")
        
    def tickSize(self, reqId, tickType, size):
        """Receives size updates"""
        self.tick_received = True
        # Uncomment to debug: print(f"tickSize - reqId: {reqId}, tickType: {tickType}, size: {size}")
    
    def tickString(self, reqId, tickType, value):
        """Receives string updates"""
        self.tick_received = True
        # Uncomment to debug: print(f"tickString - reqId: {reqId}, tickType: {tickType}, value: {value}")
            
    def position(self, account, contract, position, avgCost):
        """Receives current positions"""
        if contract.symbol == "AAPL":
            self.current_position = position  # ← UPDATED to use current_position
            print(f"Current AAPL position: {position} shares @ avg cost ${avgCost:.2f}")
    
    def error(self, reqId, errorCode, errorString, advancedOrderRejectJson=""):
        """Receives error messages"""
        print(f"ERROR {errorCode} {reqId} {errorString}")
        
    def orderStatus(self, orderId, status, filled, remaining, avgFillPrice, 
                   permId, parentId, lastFillPrice, clientId, whyHeld, mktCapPrice):
        """Receives order status updates"""
        print(f"Order {orderId} status: {status} | Filled: {filled} | Remaining: {remaining}")
        
    def execDetails(self, reqId, contract, execution):
        """Receives execution confirmations"""
        print(f"✓ Executed: {execution.side} {execution.shares} {contract.symbol} @ ${execution.price}")

    def newsProviders(self, providers):
        print("newsProviders callback fired!")
        print(providers)
            
    def tickNews(self, tickerId, timeStamp, providerCode, 
                articleId, headline, extraData):
        sentiment = self.parse_sentiment(extraData)
        
        article = {
            'time': time.ctime(int(timeStamp)/1000),
            'headline': headline,
            'sentiment': sentiment,
            'provider': providerCode
        }
        
        self.articles.append(article)
        self.display_alert(article)
    
    def parse_sentiment(self, extraData):
        if extraData and 'sentiment=' in extraData:
            try:
                return float(extraData.split('sentiment=')[1].split()[0])
            except:
                return None
        return None
    
    def display_alert(self, article):
        """Display sentiment alert"""
        sentiment = article['sentiment']
        if sentiment is not None:
            if sentiment > 0.7:
                print(f"\n STRONG POSITIVE: {article['headline'][:60]}...")
            elif sentiment < -0.7:
                print(f"\n STRONG NEGATIVE: {article['headline'][:60]}...")
    
    def get_current_sentiment(self):
        """Calculate rolling sentiment score"""
        if len(self.news_headlines) == 0:
            return 0.0
        else:
            return self.labels['positive'] - self.labels['negative']

    def historicalNews(self, requestId, time, providerCode, articleId, headline):
        """Receives historical news headlines"""

        self.news_headlines.append({
            'time': time,
            'provider': providerCode,
            'article_id': articleId,
            'headline': headline
        })

        print(headline)
        
    def historicalNewsEnd(self, requestId, hasMore):
        """Called when historical news request is complete"""
        print(f"\n✓ Received {len(self.news_headlines)} headlines")
        print(f"More available: {hasMore}\n")
        
    def newsArticle(self, requestId, articleType, articleText):
        """Receives full article text"""
        print(f"\n=== Article {requestId} ===")
        print(f"Type: {articleType}")
        print(f"Text: {articleText[:500]}...")  # First 500 chars
        result = self.nlp(articleText[:500], truncation = True)
        print(result)
        if result[0]['score'] > 0.5:
            self.labels[result[0]['label']] += 1

        
    
    def contractDetails(self, reqId: int, contractDetails: ContractDetails):
        super().contractDetails(reqId, contractDetails)
        print(contractDetails)

    def contractDetailsEnd(self, reqId: int):
        super().contractDetailsEnd(reqId)
        print("ContractDetailsEnd. ReqId:", reqId)


def create_contract(symbol):
    """Create a stock contract"""
    contract = Contract()
    contract.symbol = symbol
    contract.secType = "STK"
    contract.exchange = "SMART"
    contract.currency = "USD"
    return contract


def create_order(action, quantity):
    """Create a market order"""
    order = Order()
    order.action = action  # "BUY" or "SELL"
    order.totalQuantity = quantity
    order.orderType = "MKT"
    return order

def get_historical_data(app, contract, duration="60 D", bar_size="1 day"):
    """Request historical data from IB"""
    app.historical_data = []
    app.data_received = False
    
    app.reqHistoricalData(
        reqId=1,
        contract=contract,
        endDateTime='',
        durationStr=duration,
        barSizeSetting=bar_size,
        whatToShow='TRADES',
        useRTH=1,  # Regular trading hours only
        formatDate=1,
        keepUpToDate=False,
        chartOptions=[]
    )
    
    # Wait for data
    timeout = 10
    start = time.time()
    while not app.data_received and (time.time() - start) < timeout:
        time.sleep(0.1)
    
    return app.historical_data


def calculate_ma(data, period=30):
    """Calculate moving average"""
    if len(data) < period:
        return None
    
    df = pd.DataFrame(data)
    df['ma'] = df['close'].rolling(window=period).mean()
    return df['ma'].iloc[-1]

def check_signal(current_price, ma, position):
    """Determine if we should buy or sell"""
    if current_price is None or ma is None:
        return None
    
    # Buy signal: price crosses above MA and we don't have a position
    if current_price > ma and position <= 0:
        return "BUY"
    
    # Sell signal: price crosses below MA and we have a position
    elif current_price < ma and position > 0:
        return "SELL"
    
    return None


def start_market_data_stream(app, contract, wait_for_data=True, timeout=10):
    """Start a persistent market data stream"""
    import time
    
    if not app.isConnected():
        print("ERROR: Not connected to TWS/Gateway!")
        return None
    
    print(f"✓ Connected to TWS/Gateway")
    
    # Request delayed market data
    print("Requesting delayed market data type...")
    app.reqMarketDataType(3)
    time.sleep(0.5)
    
    if contract.symbol == 'NKE':
        req_id = 100
    else:
        req_id = 101
    print(f"Requesting market data for {contract.symbol}...")
    app.reqMktData(req_id, contract, "", False, False, [])
    print(f"Started market data stream for {contract.symbol}")
    
    if wait_for_data:
        start_time = time.time()
        while app.current_price[req_id-100] is None:
            time.sleep(0.1)
            
            if time.time() - start_time > timeout:
                print(f"\n⚠ Warning: No LAST price received within {timeout} seconds")
                if app.tick_received:
                    print("→ Ticks received but no last price (tick type 4)")
                    print("→ This is normal for delayed data or outside market hours")
                    print("→ Check console output for bid/ask prices")
                else:
                    print("→ No ticks at all - check TWS settings and market hours")
                break
        
        if app.current_price[req_id - 100] is not None:
            print(f"✓ Initial price received: ${app.current_price[req_id - 100]}")
    
    return req_id

def start_market_news_stream(app, contract, wait_for_data=True, timeout=10):
    """Start a persistent market data stream"""
    import time
    
    if not app.isConnected():
        print("ERROR: Not connected to TWS/Gateway!")
        return None
    
    print(f"✓ Connected to TWS/Gateway")
    
    # Request delayed market data
    print("Requesting delayed market data type...")
    app.reqMarketDataType(3)
    time.sleep(0.5)
    
    req_id = 1001
    print(f"Requesting news data for {contract.symbol}...")
    app.reqMktData(req_id, contract, "292", False, False, [])
    print(f"Started news data stream for {contract.symbol}")
    
    if wait_for_data:
        start_time = time.time()
        while len(app.articles) == 0:
            time.sleep(0.1)
            
            if time.time() - start_time > timeout:
                print(f"\n⚠ Warning: No news received within {timeout} seconds")
                if app.tick_received:
                    print("→ Ticks received but no news price (tick type 292)")
                    print("→ This is normal for delayed data or outside market hours")
                    print("→ Check console output for bid/ask prices")
                else:
                    print("→ No news at all - check TWS settings and market hours")
                break
        
        if len(app.articles) > 0:
            print(f"✓ Initial news received: ${len(app.articles)}")
    
    return req_id

def create_broadtape_news_contract(provider_code):
    """
    Create a BroadTape News contract for generic news feed.
    
    This is the CORRECT way to get general market news!
    
    Valid providers from your error:
    - BRFG (Briefing.com General Market)
    - BRFUPDN (Briefing.com)
    - DJNL (Dow Jones Newswires)
    - BZ (Benzinga)
    - DJTOP (Dow Jones Top News)
    """
    contract = Contract()
    contract.secType = "NEWS"
    contract.exchange = provider_code  # The exchange IS the provider code
    
    # Different providers have different symbol formats:
    if provider_code == "BRFG":
        # Briefing.com General Market Columns
        contract.symbol = "BRFG:BRFG_ALL"  # ALL general market news
    elif provider_code == "DJNL":
        # Dow Jones Newswires - general feed
        contract.symbol = "DJNL:DJNL_ALL"  # ALL Dow Jones news
    elif provider_code == "BZ":
        # Benzinga - general feed
        contract.symbol = "BZ:BZ_ALL"  # ALL Benzinga news
    elif provider_code == "DJTOP":
        # Dow Jones Top News
        contract.symbol = "DJTOP:DJTOP_ALL"  # Top news
    elif provider_code == "BRFUPDN":
        # Briefing Analyst Actions
        contract.symbol = "BRFUPDN:BRFUPDN_ALL"  # ALL analyst actions
    else:
        # Generic format
        contract.symbol = f"{provider_code}:{provider_code}_ALL"
    
    return contract

def main(nlp):
    """Main trading loop"""
    SYMBOL = "NKE"
    SYMBOL_SPY = "SPY"
    QUANTITY = 100
    CHECK_INTERVAL = 60
    
    print(f"Starting {SYMBOL} 30-Day MA Trading Bot...")
    print(f"Strategy: Buy when price > 30-day MA, Sell when price < 30-day MA")
    print(f"Trade size: {QUANTITY} shares\n")
    

    trade_log = {}

    # Connect to IB
    app = TradingBot(nlp)
    app.connect("127.0.0.1", 7497, clientId=1)
    # app.connect("127.0.0.1", 7496, clientId=1)
    
    api_thread = threading.Thread(target=app.run, daemon=True)
    api_thread.start()

    contract = create_contract(SYMBOL)
    contract_spy = create_contract(SYMBOL_SPY)

    # REQUEST DELAYED DATA (Free)
    # app.reqMarketDataType(3)
    # print("Using delayed market data (free)\n")
    # app.reqMarketDataType(1)

    # time.sleep(5)

    # Request current positions
    app.reqPositions()
    time.sleep(5)
    
    if not app.isConnected():
        print("ERROR: Not connected to TWS/Gateway!")
        return None
    
    print(f"✓ Connected to TWS/Gateway")

    # Start persistent market data stream
    data_req_id = start_market_data_stream(app, contract)
    time.sleep(2)  # Give it time to get initial price
    
    data_req_id_spx = start_market_data_stream(app, contract_spy)
    time.sleep(2)

    print("Bot is running. Press Ctrl+C to stop.\n")

    trade_log_index = 0
    
    try:
        while True:
            # Get historical data for MA calculation
            hist_data = get_historical_data(app, contract)

            #################################### MA STRATEGY ####################################################

            if len(hist_data) >= app.ma_period:
                ma = calculate_ma(hist_data, app.ma_period)
                
                if app.current_price[0] and ma:
                    print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]")
                    print(f"Current Price: ${app.current_price[0]:.2f}")
                    print(f"30-Day MA: ${ma:.2f}")
                    print(f"Position: {app.current_position[0]} shares")
                    
                    # Check for trading signal
                    signal = check_signal(app.current_price[0], ma, app.current_position[0])
                    
                    if signal == "BUY":
                        print(f"\n🔔 BUY SIGNAL: Price (${app.current_price[0]:.2f}) > MA (${ma:.2f})")
                        # order = create_order("BUY", QUANTITY)
                        # app.placeOrder(app.nextOrderId, contract, order)
                        # app.nextOrderId += 1
                        if app.current_position[0] == 0: #### Make a trade
                            app.current_position[0] = QUANTITY  # Update expected position
                            trade_log[trade_log_index] = ['MA', 'BUY', SYMBOL, app.current_ask[0], QUANTITY]
                            trade_log_index += 1
                        
                    elif signal == "SELL":
                        print(f"\n🔔 SELL SIGNAL: Price (${app.current_price[0]:.2f}) < MA (${ma:.2f})")
                        # order = create_order("SELL", QUANTITY)
                        # app.placeOrder(app.nextOrderId, contract, order)
                        # app.nextOrderId += 1
                        if app.current_position[0] == QUANTITY: #### Make a trade
                            app.current_position[0] = QUANTITY  # Update expected position
                            trade_log[trade_log_index] = ['MA', 'SELL', SYMBOL, app.current_bid[0], QUANTITY]
                            trade_log_index += 1

                    else:
                        print(f"No action: Holding current position")
                    
                ################################## NEWS STRATEGY ####################################################
                time_in = datetime.now() + timedelta(minutes=-15)
                max_headlines = 10

                sentiment = globalsentiment(nlp, time_in, max_headlines)
                print(f"GLOBAL SENTIMENT {sentiment}")

                stock_sentiment = stocksentiment(nlp, time_in, max_headlines, SYMBOL)
                print(f"{SYMBOL} sentiment {stock_sentiment}")

                #### SPY Actions
                trade_quantity_spy = sentiment * 10 - app.current_position_news[1]
                if trade_quantity_spy > 0:
                    trade_log[trade_log_index] = ['NEWS', 'BUY', SYMBOL_SPY, app.current_ask[1], trade_quantity_spy]
                    app.current_position_news[1] = sentiment * 10
                    trade_log_index += 1
                elif trade_quantity_spy < 0:
                    trade_log[trade_log_index] = ['NEWS', 'SELL', SYMBOL_SPY, app.current_bid[1], trade_quantity_spy]
                    app.current_position_news[1] = sentiment * 10
                    trade_log_index += 1

                #### STOCK Actions
                trade_quantity_stock = stock_sentiment * 10 - app.current_position_news[0]
                if trade_quantity_stock > 0:
                    trade_log[trade_log_index] = ['NEWS', 'BUY', SYMBOL, app.current_ask[0], trade_quantity_stock]
                    app.current_position_news[0] = stock_sentiment * 10
                    trade_log_index += 1
                elif trade_quantity_stock < 0:
                    trade_log[trade_log_index] = ['NEWS', 'SELL', SYMBOL, app.current_bid[0], trade_quantity_stock]
                    app.current_position_news[0] = stock_sentiment * 10
                    trade_log_index += 1

            else:
                print(f"Insufficient historical data: {len(hist_data)}/{app.ma_period} days")
            
            # Wait before next check
            time.sleep(CHECK_INTERVAL)
            
            
    except KeyboardInterrupt:
        print("\n\nStopping bot...")
        app.cancelMktData(data_req_id)
        app.cancelMktData(data_req_id_spx)
        app.disconnect()

        out_pd = pd.DataFrame.from_dict(trade_log, orient = 'index', columns = ["Strat", "Action", "Symbol", "Price", "Quantity"])
        out_pd.to_csv("Trade_Log_test.csv")


        print("Bot stopped.")
    print("Bot is running. Press Ctrl+C to stop.\n")
    

if __name__ == "__main__":
    model_path = r'C:\Users\bailey.lin\Documents\finbert'

    nlp = pipeline("sentiment-analysis",model=model_path,tokenizer=model_path)
    main(nlp)