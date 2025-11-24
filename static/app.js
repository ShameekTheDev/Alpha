// Stock Market Prediction - Frontend JavaScript with Currency Conversion

// Global state
let currentStock = null;
let priceChart = null;
const USD_TO_INR = 83.12; // Exchange rate (update as needed)

// DOM Elements
const searchInput = document.getElementById('searchInput');
const searchBtn = document.getElementById('searchBtn');
const searchResults = document.getElementById('searchResults');
const popularStocks = document.getElementById('popularStocks');
const searchSection = document.getElementById('searchSection');
const resultsSection = document.getElementById('resultsSection');
const loadingOverlay = document.getElementById('loadingOverlay');
const backBtnNav = document.getElementById('backBtnNav');
const logoBtn = document.getElementById('logoBtn');

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    loadPopularStocks();
    setupEventListeners();
});

// Event Listeners
function setupEventListeners() {
    searchInput.addEventListener('input', debounce(handleSearch, 300));
    searchInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') handleSearchSubmit();
    });
    searchBtn.addEventListener('click', handleSearchSubmit);
    backBtnNav.addEventListener('click', showSearchSection);
    logoBtn.addEventListener('click', showSearchSection);

    // Close search results when clicking outside
    document.addEventListener('click', (e) => {
        if (!searchResults.contains(e.target) && e.target !== searchInput) {
            searchResults.classList.remove('active');
        }
    });
}

// Debounce function
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

// Currency conversion helpers
function isIndianStock(ticker) {
    return ticker.includes('.NS') || ticker.includes('.BO');
}

function isCrypto(ticker) {
    return ticker.includes('-USD');
}

function formatPrice(price, ticker) {
    if (isIndianStock(ticker)) {
        return `₹${price.toFixed(2)}`;
    } else {
        return `$${price.toFixed(2)}`;
    }
}

function convertToINR(usdPrice) {
    return usdPrice * USD_TO_INR;
}

function formatPriceWithHover(price, ticker) {
    if (isIndianStock(ticker)) {
        // Indian stocks: show INR, no hover needed
        return `₹${price.toFixed(2)}`;
    } else {
        // US stocks and crypto: show USD, hover shows INR
        const inrPrice = convertToINR(price);
        return {
            display: `$${price.toFixed(2)}`,
            hover: `₹${inrPrice.toFixed(2)} INR`
        };
    }
}

// Load popular stocks
async function loadPopularStocks() {
    try {
        const response = await axios.get('/api/search');
        const data = response.data;

        // Create categorized stock display
        let html = '';

        // US Stocks
        if (data.us_stocks && data.us_stocks.length > 0) {
            html += '<div class="stock-category"><h4 class="category-title">🇺🇸 US Market</h4><div class="stock-grid">';
            html += data.us_stocks.map(stock => `
                <div class="stock-card" onclick="selectStock('${stock.symbol}')">
                    <div class="stock-symbol">${stock.symbol}</div>
                    <div class="stock-name">${stock.name}</div>
                </div>
            `).join('');
            html += '</div></div>';
        }

        // NSE Stocks
        if (data.nse_stocks && data.nse_stocks.length > 0) {
            html += '<div class="stock-category"><h4 class="category-title">🇮🇳 NSE (National Stock Exchange)</h4><div class="stock-grid">';
            html += data.nse_stocks.map(stock => {
                const displaySymbol = stock.symbol.replace('.NS', '');
                return `
                    <div class="stock-card" onclick="selectStock('${stock.symbol}')">
                        <div class="stock-symbol">${displaySymbol}</div>
                        <div class="stock-name">${stock.name}</div>
                    </div>
                `;
            }).join('');
            html += '</div></div>';
        }

        // BSE Stocks
        if (data.bse_stocks && data.bse_stocks.length > 0) {
            html += '<div class="stock-category"><h4 class="category-title">🇮🇳 BSE (Bombay Stock Exchange)</h4><div class="stock-grid">';
            html += data.bse_stocks.map(stock => {
                const displaySymbol = stock.symbol.replace('.BO', '');
                return `
                    <div class="stock-card" onclick="selectStock('${stock.symbol}')">
                        <div class="stock-symbol">${displaySymbol}</div>
                        <div class="stock-name">${stock.name}</div>
                    </div>
                `;
            }).join('');
            html += '</div></div>';
        }

        // Crypto
        if (data.crypto_stocks && data.crypto_stocks.length > 0) {
            html += '<div class="stock-category"><h4 class="category-title">₿ Cryptocurrencies</h4><div class="stock-grid">';
            html += data.crypto_stocks.map(stock => {
                const displaySymbol = stock.symbol.replace('-USD', '');
                return `
                    <div class="stock-card" onclick="selectStock('${stock.symbol}')">
                        <div class="stock-symbol">${displaySymbol}</div>
                        <div class="stock-name">${stock.name}</div>
                    </div>
                `;
            }).join('');
            html += '</div></div>';
        }

        popularStocks.innerHTML = html;
    } catch (error) {
        console.error('Error loading popular stocks:', error);
    }
}

// Handle search
async function handleSearch() {
    const query = searchInput.value.trim();

    if (query.length === 0) {
        searchResults.classList.remove('active');
        return;
    }

    try {
        const response = await axios.get(`/api/search?q=${encodeURIComponent(query)}`);
        const data = response.data;
        const stocks = data.results || [];

        if (stocks.length === 0) {
            searchResults.innerHTML = '<div class="search-result-item">No results found</div>';
        } else {
            searchResults.innerHTML = stocks.map(stock => {
                const displaySymbol = stock.symbol.replace('.NS', '').replace('.BO', '').replace('-USD', '');
                let marketFlag = '🇺🇸';
                if (stock.market === 'India') marketFlag = '🇮🇳';
                if (stock.market === 'Crypto') marketFlag = '₿';

                return `
                    <div class="search-result-item" onclick="selectStock('${stock.symbol}')">
                        <div>
                            <div class="result-symbol">${marketFlag} ${displaySymbol}</div>
                            <div class="result-name">${stock.name}</div>
                        </div>
                        <div class="result-sector">${stock.sector}</div>
                    </div>
                `;
            }).join('');
        }

        searchResults.classList.add('active');
    } catch (error) {
        console.error('Error searching stocks:', error);
    }
}

// Handle search submit
function handleSearchSubmit() {
    const query = searchInput.value.trim().toUpperCase();
    if (query) {
        selectStock(query);
    }
}

// Select stock and load prediction
async function selectStock(ticker) {
    currentStock = ticker;
    searchResults.classList.remove('active');
    showLoading();

    try {
        // Fetch prediction data
        const predictionResponse = await axios.get(`/api/predict/${ticker}`);
        const data = predictionResponse.data;

        // Update UI
        updateStockHeader(ticker, data);
        updatePredictionCard(ticker, data);
        updateChart(data);
        updateIndicators(data.technical_indicators);

        // Fetch and update stats
        const statsResponse = await axios.get(`/api/stats/${ticker}`);
        updateStats(statsResponse.data);

        hideLoading();
        showResultsSection();
    } catch (error) {
        console.error('Error fetching prediction:', error);
        alert(`Error loading data for ${ticker}. Please try again.`);
        hideLoading();
    }
}

// Update stock header
function updateStockHeader(ticker, data) {
    const stockHeader = document.getElementById('stockHeader');
    const isNSE = ticker.includes('.NS');
    const isBSE = ticker.includes('.BO');
    const isCryptoStock = ticker.includes('-USD');
    const isIndian = isNSE || isBSE;

    const displayTicker = ticker.replace('.NS', '').replace('.BO', '').replace('-USD', '');

    let marketFlag = '🇺🇸';
    let marketName = 'US Market';

    if (isNSE) {
        marketFlag = '🇮🇳';
        marketName = 'NSE (India)';
    } else if (isBSE) {
        marketFlag = '🇮🇳';
        marketName = 'BSE (India)';
    } else if (isCryptoStock) {
        marketFlag = '₿';
        marketName = 'Cryptocurrency';
    }

    stockHeader.innerHTML = `
        <h2>${marketFlag} ${displayTicker}</h2>
        <p style="color: var(--text-secondary); font-size: 0.875rem;">
            ${marketName} • Last updated: ${new Date(data.last_updated).toLocaleString()}
        </p>
    `;
}

// Update prediction card with currency conversion
function updatePredictionCard(ticker, data) {
    const currentPriceEl = document.getElementById('currentPrice');
    const predictedPriceEl = document.getElementById('predictedPrice');

    const currentPrice = data.current_price;
    const predictedPrice = data.predicted_price;

    if (isIndianStock(ticker)) {
        // Indian stocks: show in INR
        currentPriceEl.textContent = `₹${currentPrice.toFixed(2)}`;
        predictedPriceEl.textContent = `₹${predictedPrice.toFixed(2)}`;
        currentPriceEl.removeAttribute('data-usd');
        predictedPriceEl.removeAttribute('data-usd');
    } else {
        // US stocks and crypto: show in USD, hover shows INR
        currentPriceEl.textContent = `$${currentPrice.toFixed(2)}`;
        predictedPriceEl.textContent = `$${predictedPrice.toFixed(2)}`;

        const currentINR = convertToINR(currentPrice);
        const predictedINR = convertToINR(predictedPrice);

        currentPriceEl.setAttribute('data-usd', `₹${currentINR.toFixed(2)} INR`);
        predictedPriceEl.setAttribute('data-usd', `₹${predictedINR.toFixed(2)} INR`);
    }

    const changePercent = data.change_percent;
    const changeElement = document.getElementById('priceChange');
    changeElement.textContent = `${changePercent > 0 ? '+' : ''}${changePercent}%`;
    changeElement.className = `change ${changePercent > 0 ? 'positive' : 'negative'}`;

    // Update confidence
    const confidence = Math.round(data.confidence * 100);
    document.getElementById('confidenceFill').style.width = `${confidence}%`;
    document.getElementById('confidenceValue').textContent = `${confidence}%`;
}

// Update price chart
function updateChart(data) {
    const ctx = document.getElementById('priceChart').getContext('2d');

    // Destroy existing chart
    if (priceChart) {
        priceChart.destroy();
    }

    // Prepare data
    const historical = data.historical_data;
    const dates = historical.map(d => new Date(d.date).toLocaleDateString());
    const prices = historical.map(d => d.close);
    const sma20 = historical.map(d => d.SMA_20);
    const sma50 = historical.map(d => d.SMA_50);

    // Add prediction point
    const tomorrow = new Date();
    tomorrow.setDate(tomorrow.getDate() + 1);
    dates.push(tomorrow.toLocaleDateString());
    prices.push(data.predicted_price);

    priceChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: dates,
            datasets: [
                {
                    label: 'Price',
                    data: prices,
                    borderColor: '#4fc3f7',
                    backgroundColor: 'rgba(79, 195, 247, 0.1)',
                    borderWidth: 2,
                    tension: 0.4,
                    fill: true
                },
                {
                    label: 'SMA 20',
                    data: [...sma20, null],
                    borderColor: '#d84315',
                    borderWidth: 1,
                    borderDash: [5, 5],
                    tension: 0.4,
                    fill: false
                },
                {
                    label: 'SMA 50',
                    data: [...sma50, null],
                    borderColor: '#ffa726',
                    borderWidth: 1,
                    borderDash: [5, 5],
                    tension: 0.4,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    labels: {
                        color: '#b8bcc8'
                    }
                },
                tooltip: {
                    mode: 'index',
                    intersect: false,
                    backgroundColor: 'rgba(45, 49, 66, 0.95)',
                    titleColor: '#e8eaf0',
                    bodyColor: '#b8bcc8',
                    borderColor: '#4fc3f7',
                    borderWidth: 1
                }
            },
            scales: {
                x: {
                    ticks: {
                        color: '#b8bcc8',
                        maxTicksLimit: 10
                    },
                    grid: {
                        color: 'rgba(184, 188, 200, 0.1)'
                    }
                },
                y: {
                    ticks: {
                        color: '#b8bcc8',
                        callback: function (value) {
                            return '$' + value.toFixed(2);
                        }
                    },
                    grid: {
                        color: 'rgba(184, 188, 200, 0.1)'
                    }
                }
            },
            interaction: {
                mode: 'nearest',
                axis: 'x',
                intersect: false
            }
        }
    });
}

// Update technical indicators
function updateIndicators(indicators) {
    const indicatorsGrid = document.getElementById('indicatorsGrid');

    const indicatorsList = [
        { label: 'RSI', value: indicators.RSI, suffix: '' },
        { label: 'MACD', value: indicators.MACD, suffix: '' },
        { label: 'SMA 20', value: indicators.SMA_20, prefix: '$' },
        { label: 'SMA 50', value: indicators.SMA_50, prefix: '$' }
    ];

    indicatorsGrid.innerHTML = indicatorsList.map(ind => `
        <div class="indicator-item">
            <div class="indicator-label">${ind.label}</div>
            <div class="indicator-value">
                ${ind.prefix || ''}${typeof ind.value === 'number' ? ind.value.toFixed(2) : ind.value}${ind.suffix || ''}
            </div>
        </div>
    `).join('');
}

// Update stats
function updateStats(stats) {
    const statsGrid = document.getElementById('statsGrid');

    const statsList = [
        { label: '52-Week High', value: `$${stats.year_high}` },
        { label: '52-Week Low', value: `$${stats.year_low}` },
        { label: 'Day Change', value: `${stats.day_change > 0 ? '+' : ''}${stats.day_change.toFixed(2)}%` },
        { label: 'Week Change', value: `${stats.week_change > 0 ? '+' : ''}${stats.week_change.toFixed(2)}%` },
        { label: 'Month Change', value: `${stats.month_change > 0 ? '+' : ''}${stats.month_change.toFixed(2)}%` },
        { label: 'Avg Volume', value: stats.avg_volume.toLocaleString() }
    ];

    statsGrid.innerHTML = statsList.map(stat => `
        <div class="stat-card">
            <div class="stat-label">${stat.label}</div>
            <div class="stat-value">${stat.value}</div>
        </div>
    `).join('');
}

// UI State Management
function showLoading() {
    loadingOverlay.classList.remove('hidden');
}

function hideLoading() {
    loadingOverlay.classList.add('hidden');
}

function showSearchSection() {
    searchSection.classList.remove('hidden');
    resultsSection.classList.add('hidden');
    backBtnNav.classList.add('hidden');
    searchInput.value = '';
    searchInput.focus();
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

function showResultsSection() {
    searchSection.classList.add('hidden');
    resultsSection.classList.remove('hidden');
    backBtnNav.classList.remove('hidden');
    window.scrollTo({ top: 0, behavior: 'smooth' });
}
