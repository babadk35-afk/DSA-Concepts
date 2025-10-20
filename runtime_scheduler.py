"""
Runtime Predictor & Lightweight Scheduler
- Runs shell commands on a schedule file (each line: 'HH:MM,command')
- Logs runtimes and trains a Linear Regression to predict duration by hour
- Visualizes historical runtimes
Usage:
  python 05_runtime_scheduler.py schedule.txt
Dependencies: scikit-learn, matplotlib, pandas
"""
import sys, subprocess, time, datetime as dt, pandas as pd, os, matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

LOG = "run_log.csv"

def run_command(cmd):
    t0 = time.time()
    res = subprocess.run(cmd, shell=True)
    dur = time.time() - t0
    return res.returncode, dur

def load_log():
    if os.path.exists(LOG):
        return pd.read_csv(LOG)
    return pd.DataFrame(columns=["timestamp","hour","cmd","rc","duration"])

def save_log(df): df.to_csv(LOG, index=False)

def train_model(df):
    if len(df) < 5: return None
    X = df[['hour']]; y = df['duration']
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
    m = LinearRegression().fit(Xtr, ytr)
    print("MAE:", mean_absolute_error(yte, m.predict(Xte)))
    return m

def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(0)
    schedule = [line.strip() for line in open(sys.argv[1]) if line.strip() and not line.startswith("#")]
    log = load_log()
    while True:
        now = dt.datetime.now()
        cur = now.strftime("%H:%M")
        for line in schedule:
            t, cmd = line.split(",", 1)
            if t == cur:
                print("Running:", cmd)
                rc, dur = run_command(cmd)
                log = pd.concat([log, pd.DataFrame([{
                    "timestamp": now.isoformat(), "hour": now.hour, "cmd": cmd, "rc": rc, "duration": dur
                }])], ignore_index=True)
                save_log(log)
                m = train_model(log)
                if m is not None:
                    pred = m.predict([[now.hour]])[0]
                    print(f"Predicted next duration at {now.hour}:00 -> {pred:.2f}s")
                # visualize
                plt.figure()
                log['duration'].plot()
                plt.title("Job Durations Over Time")
                plt.xlabel("Run #"); plt.ylabel("Seconds")
                plt.show()
                time.sleep(60)
        time.sleep(5)

if __name__ == "__main__":
    main()
