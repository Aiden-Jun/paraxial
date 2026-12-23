import uvicorn

from .server import create_app

if __name__ == "__main__":
    print("Open http://127.0.0.1:8321")
    uvicorn.run(create_app(), host="127.0.0.1", port=8321, log_level="warning", timeout_graceful_shutdown=2)
