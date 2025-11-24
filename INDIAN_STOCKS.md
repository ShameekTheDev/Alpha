# Indian Stock Market Support

## 🇮🇳 NSE Stocks Added

The web interface now supports **Indian stocks** from the National Stock Exchange (NSE)!

### Popular Indian Stocks Included

**Banking & Finance**
- HDFCBANK.NS - HDFC Bank
- ICICIBANK.NS - ICICI Bank
- SBIN.NS - State Bank of India
- KOTAKBANK.NS - Kotak Mahindra Bank

**IT Services**
- TCS.NS - Tata Consultancy Services
- INFY.NS - Infosys
- WIPRO.NS - Wipro

**Conglomerates**
- RELIANCE.NS - Reliance Industries
- ITC.NS - ITC Limited
- ADANIENT.NS - Adani Enterprises

**Consumer Goods**
- HINDUNILVR.NS - Hindustan Unilever
- TITAN.NS - Titan Company
- MARUTI.NS - Maruti Suzuki

**Telecom**
- BHARTIARTL.NS - Bharti Airtel

**Automotive**
- TATAMOTORS.NS - Tata Motors

---

## How to Use

### Search Indian Stocks
1. Type the stock name or symbol (e.g., "TCS", "Reliance")
2. Results show with 🇮🇳 flag
3. Click to view predictions

### Browse by Category
- Stocks are organized by market
- **🇺🇸 US Market** - NASDAQ/NYSE stocks
- **🇮🇳 Indian Market (NSE)** - NSE stocks

---

## Adding More Indian Stocks

Edit `web_app.py` and add to `INDIAN_STOCKS` list:

```python
{"symbol": "STOCKNAME.NS", "name": "Company Name", "sector": "Sector", "market": "India"}
```

**Important**: NSE stocks must have `.NS` suffix!

### Examples:
- Wipro: `WIPRO.NS`
- Infosys: `INFY.NS`
- HDFC Bank: `HDFCBANK.NS`

---

## BSE Stocks

To add BSE (Bombay Stock Exchange) stocks, use `.BO` suffix:

```python
{"symbol": "RELIANCE.BO", "name": "Reliance Industries", "sector": "Energy", "market": "India"}
```

---

## Currency Display

- **US Stocks**: Prices in USD ($)
- **Indian Stocks**: Prices in INR (₹)

The system automatically fetches data in the correct currency from yfinance.

---

## Data Source

All Indian stock data is fetched from **Yahoo Finance** using the yfinance library, which provides:
- Real-time NSE/BSE data
- Historical prices
- Volume data
- Technical indicators

---

## Supported Exchanges

✅ **NSE (National Stock Exchange)** - `.NS` suffix
✅ **BSE (Bombay Stock Exchange)** - `.BO` suffix
✅ **US Markets** (NASDAQ, NYSE) - No suffix

---

## Tips

1. **Search by company name**: "Tata", "Reliance", "HDFC"
2. **Search by symbol**: "TCS", "INFY", "WIPRO"
3. **Market hours**: Indian market trades 9:15 AM - 3:30 PM IST
4. **Data updates**: Real-time during market hours, delayed after close

---

## Example Searches

Try these popular Indian stocks:
- `TCS` - IT giant
- `RELIANCE` - Largest company by market cap
- `HDFCBANK` - Leading private bank
- `INFY` - Infosys
- `TATAMOTORS` - Automotive
- `BHARTIARTL` - Telecom leader

Enjoy predicting Indian stocks! 🚀
