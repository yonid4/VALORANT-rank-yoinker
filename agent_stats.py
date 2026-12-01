"""Agent and map stats for every player in your current VALORANT match.

Run it next to vRY (START.bat). It waits in the background and, each time a
match starts, shows for every player:

  * K/D, headshot % and average damage per round on the agent they are playing
  * average combat score and win % on the current map

The numbers come from each player's last MATCHES_TO_SCAN competitive matches,
because Riot's API has no career stats. Stats are only fetched once the match
has started, so agent select never triggers API calls.
"""
import os
import time
import traceback

import requests
import urllib3
from rich.console import Console
from rich.table import Table
from rich.text import Text

from src.account_manager.account_auth import AccountAuth
from src.account_manager.account_config import AccountConfig
from src.account_manager.account_manager import AccountManager
from src.constants import NUMBERTORANKS, version
from src.content import Content
from src.errors import Error
from src.names import Names
from src.presences import Presences
from src.requestsV import Requests
from src.states.coregame import Coregame

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# How many recent competitive matches to scan per player (Riot returns at most 20 per call).
MATCHES_TO_SCAN = 20
# Seconds between checks of whether a match has started.
POLL_SECONDS = 5
# Match results never change, so their summaries are kept for the session, up to this many.
MAX_CACHED_MATCHES = 500
# Riot API request limits: attempts per request, timeout, and wait after a 429.
MAX_ATTEMPTS = 3
REQUEST_TIMEOUT = 10
RATE_LIMIT_WAIT = 10

LOG_FILE = os.path.join("logs", "agent-stats-log.txt")
RIOT_LOCKFILE = os.path.join(
    os.getenv("LOCALAPPDATA") or "", "Riot Games", "Riot Client", "Config", "lockfile"
)


# ---------------------------------------------------------------------------
# Stats math (pure functions, no API calls)
# ---------------------------------------------------------------------------

def summarize_match(match_data, puuid):
    """Reduce one /match-details payload to the numbers we need for `puuid`.

    Returns None if the payload is empty or the player is not in it.
    """
    if not match_data:
        return None

    player = next(
        (p for p in match_data.get("players") or [] if p.get("subject") == puuid),
        None,
    )
    if player is None:
        return None

    stats = player.get("stats") or {}
    team_id = player.get("teamId")
    won = any(
        t.get("teamId") == team_id and t.get("won")
        for t in match_data.get("teams") or []
    )

    damage = headshots = shots = 0
    for rnd in match_data.get("roundResults") or []:
        for pstats in rnd.get("playerStats") or []:
            if pstats.get("subject") != puuid:
                continue
            for hit in pstats.get("damage") or []:
                if hit.get("receiver") == puuid:
                    continue
                damage += hit.get("damage", 0)
                headshots += hit.get("headshots", 0)
                shots += (
                    hit.get("headshots", 0)
                    + hit.get("bodyshots", 0)
                    + hit.get("legshots", 0)
                )

    return {
        "agent": (player.get("characterId") or "").lower(),
        "map": ((match_data.get("matchInfo") or {}).get("mapId") or "").lower(),
        "kills": stats.get("kills", 0),
        "deaths": stats.get("deaths", 0),
        "score": stats.get("score", 0),
        "rounds": stats.get("roundsPlayed", 0),
        "damage": damage,
        "headshots": headshots,
        "shots": shots,
        "won": won,
    }


def aggregate_stats(summaries, agent_id, map_id):
    """Combine match summaries into agent stats and map stats.

    Agent stats (kd, hs, adr) only count matches on `agent_id`.
    Map stats (acs, win_rate) only count matches on `map_id`.
    A value is None when there are no matches to compute it from.
    """
    agent_id = (agent_id or "").lower()
    map_id = (map_id or "").lower()
    games = [s for s in summaries if s]
    on_agent = [s for s in games if s["agent"] == agent_id]
    on_map = [s for s in games if s["map"] == map_id]

    def total(rows, key):
        return sum(r[key] for r in rows)

    kd = hs = adr = None
    if on_agent:
        kills, deaths = total(on_agent, "kills"), total(on_agent, "deaths")
        kd = kills / deaths if deaths else float(kills)
        shots = total(on_agent, "shots")
        hs = total(on_agent, "headshots") / shots * 100 if shots else None
        rounds = total(on_agent, "rounds")
        adr = total(on_agent, "damage") / rounds if rounds else None

    acs = win_rate = None
    if on_map:
        rounds = total(on_map, "rounds")
        acs = total(on_map, "score") / rounds if rounds else None
        win_rate = sum(1 for s in on_map if s["won"]) / len(on_map) * 100

    return {
        "agent_games": len(on_agent),
        "kd": kd,
        "hs": hs,
        "adr": adr,
        "map_games": len(on_map),
        "acs": acs,
        "win_rate": win_rate,
    }


def format_stat(value, suffix="", digits=2):
    if value is None:
        return "-"
    return f"{value:.{digits}f}{suffix}"


# ---------------------------------------------------------------------------
# Riot API access
# ---------------------------------------------------------------------------

class MatchHistory:
    """Fetches recent competitive matches and caches a small summary per player.

    Uses its own capped-retry GET instead of Requests.fetch, because fetch
    retries any non-OK pd response forever, which could hang a 200-call load.
    """

    def __init__(self, requests_v, log):
        self.requests_v = requests_v
        self.log = log
        # match_id -> {puuid: summary} for every player in that match
        self.summary_cache = {}

    def _pd_get(self, endpoint):
        """GET a pd endpoint. Returns parsed JSON, or None after MAX_ATTEMPTS."""
        url = self.requests_v.pd_url + endpoint
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = requests.get(
                    url, headers=self.requests_v.get_headers(),
                    verify=False, timeout=REQUEST_TIMEOUT,
                )
            except requests.RequestException as e:
                self.log(f"pd request failed ({attempt}/{MAX_ATTEMPTS}) {endpoint}: {e}")
                time.sleep(2)
                continue

            if response.status_code == 200:
                return response.json()
            if response.status_code == 404:
                return None
            if response.status_code == 429:
                wait = int(response.headers.get("Retry-After") or RATE_LIMIT_WAIT)
                self.log(f"rate limited, waiting {wait}s ({attempt}/{MAX_ATTEMPTS})")
                time.sleep(wait)
            elif response.status_code in (400, 401, 403):
                # usually an expired token: refresh and try again
                self.log(f"pd {response.status_code} on {endpoint}, refreshing token")
                self.requests_v.get_headers(refresh=True)
            else:
                self.log(f"pd {response.status_code} on {endpoint}")
                time.sleep(2)
        return None

    def recent_match_ids(self, puuid):
        data = self._pd_get(
            f"/mmr/v1/players/{puuid}/competitiveupdates"
            f"?startIndex=0&endIndex={MATCHES_TO_SCAN}&queue=competitive"
        )
        matches = (data or {}).get("Matches") or []
        return [m["MatchID"] for m in matches if m.get("MatchID")]

    def match_summaries(self, match_id):
        """Return {puuid: summary} for everyone in the match (cached)."""
        if match_id in self.summary_cache:
            return self.summary_cache[match_id]

        details = self._pd_get(f"/match-details/v1/matches/{match_id}")
        if details is None:
            return {}

        summaries = {}
        for player in details.get("players") or []:
            puuid = player.get("subject")
            if puuid:
                summaries[puuid] = summarize_match(details, puuid)

        if len(self.summary_cache) >= MAX_CACHED_MATCHES:
            # dicts keep insertion order, so this drops the oldest entry
            self.summary_cache.pop(next(iter(self.summary_cache)))
        self.summary_cache[match_id] = summaries
        return summaries

    def player_summaries(self, puuid, on_progress=None):
        match_ids = self.recent_match_ids(puuid)
        summaries = []
        for i, match_id in enumerate(match_ids, start=1):
            if on_progress:
                on_progress(i, len(match_ids))
            summaries.append(self.match_summaries(match_id).get(puuid))
        return summaries


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

ALLY_COLOR = "rgb(76,151,237)"
ENEMY_COLOR = "rgb(238,77,77)"
SELF_COLOR = "rgb(221,224,41)"


def build_table(match, rows, map_name, my_puuid):
    """`rows` is a list of (player, name, agent_name, stats) tuples."""
    my_team = next(
        (p.get("TeamID") for p in match.get("Players", []) if p["Subject"] == my_puuid),
        None,
    )

    table = Table(
        title=f"{map_name} - last {MATCHES_TO_SCAN} competitive matches per player",
        title_justify="left",
    )
    table.add_column("Player")
    table.add_column("Agent")
    table.add_column("K/D", justify="right")
    table.add_column("HS%", justify="right")
    table.add_column("ADR", justify="right")
    table.add_column("Agent games", justify="right", style="dim")
    table.add_column("ACS (map)", justify="right")
    table.add_column("Win% (map)", justify="right")
    table.add_column("Map games", justify="right", style="dim")

    # your team first, then the enemies
    rows = sorted(rows, key=lambda r: r[0].get("TeamID") != my_team)
    previous_team = None
    for player, name, agent_name, stats in rows:
        team = player.get("TeamID")
        if previous_team is not None and team != previous_team:
            table.add_section()
        previous_team = team

        if player["Subject"] == my_puuid:
            colour = SELF_COLOR
        elif team == my_team:
            colour = ALLY_COLOR
        else:
            colour = ENEMY_COLOR

        if stats is None:
            values = ["error"] + ["-"] * 6
        else:
            values = [
                format_stat(stats["kd"]),
                format_stat(stats["hs"], "%", 0),
                format_stat(stats["adr"], digits=0),
                str(stats["agent_games"]),
                format_stat(stats["acs"], digits=0),
                format_stat(stats["win_rate"], "%", 0),
                str(stats["map_games"]),
            ]
        # Text() instead of markup, so names containing "[" can't break rendering
        table.add_row(Text(name, style=colour), Text(agent_name, style=colour), *values)
    return table


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def make_logger():
    os.makedirs("logs", exist_ok=True)
    open(LOG_FILE, "w").close()

    def log(message):
        stamp = time.strftime("%Y.%m.%d-%H.%M.%S")
        with open(LOG_FILE, "a") as f:
            f.write(f"[{stamp}] {str(message).encode('ascii', 'replace').decode()}\n")

    return log


def show_match_stats(match, console, history, names, agent_names, map_names, my_puuid, log):
    players = match.get("Players") or []
    map_id = match.get("MapID", "")
    map_name = map_names.get(map_id.lower()) or "Unknown map"

    try:
        player_names = names.get_multiple_names_from_puuid([p["Subject"] for p in players])
    except Exception:
        log(f"could not fetch player names: {traceback.format_exc()}")
        player_names = {}

    rows = []
    with console.status("Loading stats...") as status:
        for index, player in enumerate(players, start=1):
            agent_id = (player.get("CharacterID") or "").lower()
            agent_name = agent_names.get(agent_id) or "Unknown"

            hidden = (
                (player.get("PlayerIdentity") or {}).get("Incognito")
                and player["Subject"] != my_puuid
            )
            name = "Hidden" if hidden else player_names.get(player["Subject"], "Unknown")

            def progress(done, total, index=index, agent_name=agent_name):
                status.update(
                    f"Loading {agent_name} [{index}/{len(players)}] - match {done}/{total}"
                )

            try:
                summaries = history.player_summaries(player["Subject"], progress)
                stats = aggregate_stats(summaries, agent_id, map_id)
            except Exception:
                log(f"failed to load stats for {player['Subject']}: {traceback.format_exc()}")
                stats = None
            rows.append((player, name, agent_name, stats))

    console.rule(time.strftime("%H:%M"))
    console.print(build_table(match, rows, map_name, my_puuid))
    console.print("Waiting for the next match...\n", style="dim")


def current_game_state(presences, requests_v, log):
    """Return the sessionLoopState (MENUS / PREGAME / INGAME), or None if unknown."""
    if not os.path.exists(RIOT_LOCKFILE):
        # Client is closed. Just wait: requests_v.get_lockfile() would relaunch
        # VALORANT, and that is vRY's job, not this program's.
        return None

    presence = presences.get_presence()
    if presence is None:
        # client restarted: re-read the lockfile (new port/password) and token
        log("presence unavailable, reconnecting")
        requests_v.lockfile = requests_v.get_lockfile()
        requests_v.get_headers(refresh=True)
        return None
    return presences.get_game_state(presence)


def main():
    os.system(f"title VALORANT agent stats (vRY v{version})")
    log = make_logger()
    console = Console()

    acc_manager = AccountManager(log, AccountConfig, AccountAuth, NUMBERTORANKS)
    requests_v = Requests(version, log, Error(log, acc_manager))

    content = Content(requests_v, log)
    agent_names = content.get_all_agents()
    map_names = content.get_map_urls(content.get_all_maps())

    presences = Presences(requests_v, log)
    coregame = Coregame(requests_v, log)
    names = Names(requests_v, log)
    history = MatchHistory(requests_v, log)

    console.print("[bold]VALORANT agent stats[/bold] - waiting for a match to start...\n")

    shown_match_id = None
    while True:
        try:
            if current_game_state(presences, requests_v, log) == "INGAME":
                # cheap check first; the full match is only fetched once per match
                match_id = coregame.get_coregame_match_id()
                if match_id and match_id != shown_match_id:
                    match = requests_v.fetch(
                        "glz", f"/core-game/v1/matches/{match_id}", "get"
                    )
                    if isinstance(match, dict) and match.get("Players"):
                        shown_match_id = match_id
                        log(f"new match {match_id}")
                        show_match_stats(
                            match, console, history, names, agent_names, map_names,
                            requests_v.puuid, log,
                        )
        except Exception:
            # one bad poll (client restarting, odd API reply) shouldn't end the program
            log(f"poll failed: {traceback.format_exc()}")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception:
        traceback.print_exc()
        input("press enter to exit...\n")
