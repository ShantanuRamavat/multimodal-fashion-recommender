"""Steady traffic for the monitoring scene: 4 requests at a time for 52 seconds."""
import random
import threading
import time
import urllib.request

stop = time.time() + 52


def worker() -> None:
    while time.time() < stop:
        urllib.request.urlopen(f"http://127.0.0.1:8000/recommend/{random.randrange(500)}", timeout=10).read()


threads = [threading.Thread(target=worker) for _ in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join()
