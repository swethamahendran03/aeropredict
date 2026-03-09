# AeroAirlines - Complete Flight Booking Website
## With AI Delay Prediction System

### Features:
- 🏠 **Home Page** - Hero search, seasonal offers, why choose us
- ✈️ **Flights Page** - Flight booking form
- 🎁 **Offers Page** - Special deals and packages
- 🔮 **AI Predict** - Delay prediction system (91.9% accurate)
- 📄 **About & Contact** - Company information

### Setup:
```bash
cd airline_website
pip install -r requirements.txt

# Copy models from your existing project
cp -r ../aeropredict_new/models ./

# Run
python app.py
```

### Open: http://localhost:5000

### Pages:
- `/` - Home
- `/flights` - Book Flights  
- `/offers` - Special Offers
- `/predict` - AI Delay Predictor
- `/about` - About Us
- `/contact` - Contact
