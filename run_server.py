import uvicorn
import os

if __name__ == "__main__":
    # Load .env manually to be safe
    if os.path.exists(".env"):
        with open(".env", "r") as f:
            for line in f:
                if "=" in line:
                    key, val = line.strip().split("=", 1)
                    os.environ[key] = val
    
    # Check if key is loaded
    if not os.environ.get("GEMINI_API_KEY"):
        print("CRITICAL: GEMINI_API_KEY NOT LOADED")
    else:
        print("GEMINI_API_KEY LOADED SUCCESSFULLY!")
    
    os.environ["APP_PROFILES"] = ""
    uvicorn.run("app.main:app", host="127.0.0.1", port=8010, reload=False)
