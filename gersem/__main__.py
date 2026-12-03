import uvicorn

from .config import get_settings

if __name__ == "__main__":
    s = get_settings()
    # Single process, no reload: reload/workers switch Windows to an event loop that cannot spawn subprocesses.
    uvicorn.run("gersem.main:app", host=s.host, port=s.port, log_level="info")
