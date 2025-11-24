# Running the Web Interface

## Quick Start

1. **Install Flask** (if not already installed):
```bash
pip install flask flask-cors
```

2. **Run the web application**:
```bash
python web_app.py
```

3. **Open your browser**:
```
http://localhost:5000
```

## What You'll See

### 🎨 Beautiful Dark Theme Interface
- Modern gradient design
- Smooth animations
- Responsive layout

### 🔍 Search Functionality
- Centered search bar
- Real-time search results
- Popular stocks grid

### 📊 Prediction Dashboard
- Current vs Predicted price
- Confidence indicator
- Interactive price chart with Chart.js
- Technical indicators (RSI, MACD, SMA)
- Historical statistics

### 📈 Features
- Stock price predictions
- Technical analysis
- Historical data visualization
- Responsive design (mobile-friendly)

## Usage

1. **Search for a stock**: Type symbol (e.g., "AAPL") or company name
2. **Select from popular stocks**: Click any stock card
3. **View prediction**: See tomorrow's predicted price
4. **Explore charts**: Interactive price history with moving averages
5. **Check indicators**: RSI, MACD, and other technical indicators

## Customization

### Change Theme Colors
Edit `static/style.css` and modify CSS variables:
```css
:root {
    --accent-primary: #00e5ff;  /* Change primary color */
    --accent-secondary: #7c4dff; /* Change secondary color */
}
```

### Add More Stocks
Edit `web_app.py` and add to `POPULAR_STOCKS` list:
```python
{"symbol": "STOCK", "name": "Company Name", "sector": "Sector"}
```

## Troubleshooting

### Port Already in Use
Change port in `web_app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=5001)  # Changed to 5001
```

### Charts Not Showing
Make sure you have internet connection (Chart.js loads from CDN)

### Slow Predictions
First prediction takes longer as it fetches and processes data.
Subsequent predictions are faster with caching.

## Production Deployment

For production use:
1. Set `debug=False` in `web_app.py`
2. Use a production WSGI server (gunicorn, waitress)
3. Add proper error handling
4. Implement caching
5. Use environment variables for configuration

## Next Steps

- Add user authentication
- Save favorite stocks
- Historical prediction tracking
- Email alerts for predictions
- Mobile app version
