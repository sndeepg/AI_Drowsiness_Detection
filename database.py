import os,sqlite3
from datetime import datetime
DB_PATH="data/fatigue_history.db"

def init_db():
    os.makedirs("data",exist_ok=True)
    with sqlite3.connect(DB_PATH) as c:
        c.execute("CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT,timestamp TEXT,ear REAL,mar REAL,head_movement REAL,fatigue_score INTEGER,risk_level TEXT,alert TEXT,gps_status TEXT)")
        c.commit()

def log_event(ear,mar,hm,score,risk,alert,gps):
    with sqlite3.connect(DB_PATH) as c:
        c.execute("INSERT INTO events(timestamp,ear,mar,head_movement,fatigue_score,risk_level,alert,gps_status) VALUES(?,?,?,?,?,?,?,?)",
                  (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),ear,mar,hm,score,risk,alert,gps))
        c.commit()

def recent_events(limit=30):
    with sqlite3.connect(DB_PATH) as c:
        c.row_factory=sqlite3.Row
        query = "SELECT * FROM events ORDER BY id DESC"
        if limit is not None:
            query += " LIMIT ?"
            rows = c.execute(query, (limit,)).fetchall()
        else:
            rows = c.execute(query).fetchall()
        return [dict(x) for x in rows]
