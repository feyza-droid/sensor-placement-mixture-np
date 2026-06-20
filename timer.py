import time
from datetime import datetime

# wall-clock time
class Timer:
    def __init__(self):
        self.start_perf = None
        self.end_perf = None
        self.start_time = None
        self.end_time = None

    def start(self):
        self.start_perf = time.perf_counter()
        self.start_time = datetime.now()

    def stop(self):
        self.end_perf = time.perf_counter()
        self.end_time = datetime.now()
        return self.end_perf - self.start_perf

    def _format_elapsed(self, seconds):
        days = int(seconds // 86400)
        hours = int((seconds % 86400) // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60

        parts = []
        if days > 0:
            parts.append(f"{days}d")
        if hours > 0 or days > 0:
            parts.append(f"{hours}h")
        if minutes > 0 or hours > 0 or days > 0:
            parts.append(f"{minutes}m")
        parts.append(f"{secs:.2f}s")

        return " ".join(parts)

    def summary(self):
        elapsed = self.end_perf - self.start_perf

        print("\n========== Runtime Summary ==========")
        print(f"Start time : {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"End time   : {self.end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Elapsed    : {self._format_elapsed(elapsed)}")
        print(f"(raw secs  : {elapsed:.2f})")
        print("=====================================\n")

        return elapsed