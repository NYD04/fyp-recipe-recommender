## Deploy Python backend (Option B: online)

This project includes a FastAPI backend in `api_server.py` that serves recipe recommendations over HTTP.

### Endpoints

- `GET /health`
- `POST /recommend`

Example request body:

```json
{
  "ingredients": "chicken, rice, onion",
  "top_n": 5,
  "max_time": 30,
  "max_complexity": 2,
  "min_rating": 4.0
}
```

### Local run

```bash
pip install -r requirements.txt
python -m uvicorn api_server:app --host 0.0.0.0 --port 8000
```

Test:

```bash
curl http://127.0.0.1:8000/health
```

### Deploy on Render (simple)

1. Push this `fyp` folder to a GitHub repo.
2. In Render, create a **Web Service** from the repo.
3. Set:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn api_server:app --host 0.0.0.0 --port $PORT`
4. Deploy.

Render will give you a public HTTPS URL like `https://your-app.onrender.com`.

### Notes

- The file `trained_recipe_model.pkl` must be included in the deployed repo (or rebuilt during deploy). This backend loads it on startup.
- If you retrain locally, commit the new `trained_recipe_model.pkl` before redeploying.
