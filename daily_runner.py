# DAILY RUNNER v2: last-season FPPM, current-season minutes when available, today-only filter (ET).

import time
import pandas as pd, numpy as np
from datetime import datetime
from zoneinfo import ZoneInfo
from nba_api.stats.endpoints import leaguegamelog, scoreboardv2
from nba_api.stats.static import teams as teams_static

SEASON_BASE = "2024-25"   # last completed season
SEASON_CURR = "2025-26"   # current season for minutes

def mmss_to_min(x):
    if isinstance(x, str) and ":" in x:
        m, s = x.split(":"); return int(m) + int(s)/60
    try: return float(x)
    except: return np.nan

def safenum(s): return pd.to_numeric(s, errors="coerce").fillna(0.0)

def dk_points(r):
    pts = r["PTS"]; threes = r.get("FG3M", 0.0)
    reb, ast, stl, blk, tov = r["REB"], r["AST"], r["STL"], r["BLK"], r["TOV"]
    dd = 1 if sum([pts>=10, reb>=10, ast>=10, stl>=10, blk>=10]) >= 2 else 0
    td = 1 if sum([pts>=10, reb>=10, ast>=10, stl>=10, blk>=10]) >= 3 else 0
    return pts + 0.5*threes + 1.25*reb + 1.5*ast + 2*stl + 2*blk - 0.5*tov + 1.5*dd + 3*td

def fd_points(r):
    return r["PTS"] + 1.2*r["REB"] + 1.5*r["AST"] + 3*r["STL"] + 3*r["BLK"] - r["TOV"]

def shrink_per_minute(df, col, prior_weight=50):
    league_mean = df[col].mean()
    grp = df.groupby("PLAYER_ID")[col].agg(["mean","count"])
    return ((grp["count"]*grp["mean"] + prior_weight*league_mean) / (grp["count"] + prior_weight)).rename(col + "_SHRUNK")

def fetch_chunk(season, d0, d1, tries=5, pause=3, timeout=120):
    last = None
    for k in range(tries):
        try:
            df = leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star="Regular Season",
                player_or_team_abbreviation="P",
                date_from_nullable=d0,
                date_to_nullable=d1,
                timeout=timeout
            ).get_data_frames()[0]
            return df
        except Exception as e:
            last = e; time.sleep(pause*(k+1))
    raise last

# 1) Last-season logs in monthly windows.
wins = [("10/01/2024","10/31/2024"),("11/01/2024","11/30/2024"),("12/01/2024","12/31/2024"),
        ("01/01/2025","01/31/2025"),("02/01/2025","02/28/2025"),("03/01/2025","03/31/2025"),
        ("04/01/2025","04/30/2025")]
frames = [fetch_chunk(SEASON_BASE,a,b) for a,b in wins]
base = pd.concat([f for f in frames if f is not None and not f.empty], ignore_index=True)

base["GAME_DATE"] = pd.to_datetime(base["GAME_DATE"])
base = base.rename(columns={"MIN":"MINUTES"})
base["MINUTES"] = base["MINUTES"].map(mmss_to_min)
for c in ["PTS","REB","AST","STL","BLK","TOV","FG3M"]:
    if c in base.columns: base[c] = safenum(base[c])
base = base[base["MINUTES"]>0].copy()

base["DK_FPTS"] = base.apply(dk_points, axis=1)
base["FD_FPTS"] = base.apply(fd_points, axis=1)
base["DK_FPPM"] = base["DK_FPTS"] / base["MINUTES"]
base["FD_FPPM"] = base["FD_FPTS"] / base["MINUTES"]

base = base.sort_values(["PLAYER_ID","GAME_DATE"])
base["MP_ROLL5"] = base.groupby("PLAYER_ID")["MINUTES"].rolling(5, min_periods=3).mean().reset_index(level=0, drop=True)

dk_shr = shrink_per_minute(base, "DK_FPPM", 50)
fd_shr = shrink_per_minute(base, "FD_FPPM", 50)
base = base.merge(dk_shr, left_on="PLAYER_ID", right_index=True, how="left")
base = base.merge(fd_shr, left_on="PLAYER_ID", right_index=True, how="left")

base_latest = base.groupby("PLAYER_ID").tail(1)[
    ["PLAYER_ID","PLAYER_NAME","TEAM_ABBREVIATION","MP_ROLL5","DK_FPPM_SHRUNK","FD_FPPM_SHRUNK"]
].rename(columns={"MP_ROLL5":"MP_BASE"}).reset_index(drop=True)

# 2) Current-season minutes rolling last-5 if available.
try:
    curr = leaguegamelog.LeagueGameLog(
        season=SEASON_CURR,
        season_type_all_star="Regular Season",
        player_or_team_abbreviation="P",
        timeout=120
    ).get_data_frames()[0]
except Exception:
    curr = pd.DataFrame()

if not curr.empty:
    curr["GAME_DATE"] = pd.to_datetime(curr["GAME_DATE"])
    curr = curr.rename(columns={"MIN":"MINUTES"})
    curr["MINUTES"] = curr["MINUTES"].map(mmss_to_min)
    curr = curr[curr["MINUTES"]>0].copy()
    curr = curr.sort_values(["PLAYER_ID","GAME_DATE"])
    curr["MP_ROLL5_CURR"] = curr.groupby("PLAYER_ID")["MINUTES"].rolling(5, min_periods=3).mean().reset_index(level=0, drop=True)
    curr_latest = curr.groupby("PLAYER_ID").tail(1)[["PLAYER_ID","MP_ROLL5_CURR"]]
else:
    curr_latest = pd.DataFrame(columns=["PLAYER_ID","MP_ROLL5_CURR"])

slate = base_latest.merge(curr_latest, on="PLAYER_ID", how="left")
slate["MP_PROJ"] = slate["MP_ROLL5_CURR"].where(slate["MP_ROLL5_CURR"].notna(), slate["MP_BASE"])
slate["USG_MULT"] = 1.0
slate["DK_BASELINE"] = slate["MP_PROJ"] * slate["DK_FPPM_SHRUNK"]
slate["FD_BASELINE"] = slate["MP_PROJ"] * slate["FD_FPPM_SHRUNK"]

# 3) Today-only filter (Eastern Time).
game_date = datetime.now(ZoneInfo("America/New_York")).strftime("%m/%d/%Y")
dfs = scoreboardv2.ScoreboardV2(game_date=game_date, day_offset=0, timeout=120).get_data_frames()
teams_today = []
if dfs and not dfs[0].empty:
    gh = dfs[0]
    team_ids = pd.unique(gh[["HOME_TEAM_ID","VISITOR_TEAM_ID"]].values.ravel())
    tm = pd.DataFrame(teams_static.get_teams())[['id','abbreviation']].rename(
        columns={'id':'TEAM_ID','abbreviation':'TEAM_ABBREVIATION'}
    )
    teams_today = tm.loc[tm["TEAM_ID"].isin(team_ids),"TEAM_ABBREVIATION"].tolist()

today_proj = slate[slate["TEAM_ABBREVIATION"].isin(teams_today)].copy() if teams_today else slate.iloc[0:0].copy()
if "DK_BASELINE" in today_proj.columns:
    today_proj = today_proj.sort_values("DK_BASELINE", ascending=False)
elif "FD_BASELINE" in today_proj.columns:
    today_proj = today_proj.sort_values("FD_BASELINE", ascending=False)

# 4) Save outputs.
stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
full_path = f"projections_full_{stamp}.csv"
today_path = f"projections_today_only_{stamp}.csv"
slate.to_csv(full_path, index=False)
today_proj.to_csv(today_path, index=False)

full_path, today_path, today_proj.head(20)
