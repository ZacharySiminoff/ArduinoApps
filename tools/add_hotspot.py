#!/usr/bin/env python3
"""Teach the board to join your iPhone's Personal Hotspot, so it works anywhere.

Usage:  python3 tools/add_hotspot.py
Run it while the board is reachable (home Wi-Fi or USB) and your iPhone's
Settings > Personal Hotspot screen is open with "Allow Others to Join" on
(the hotspot is only visible while that screen is open). Turn on
"Maximize Compatibility" too.

The board keeps its other networks and joins the hotspot whenever it is
the best one in range at power-on. On the hotspot the board also takes the
fixed address below, so the app is always at http://172.20.10.12:7000.
"""
import getpass
import shlex
import sys

from deploy import find_board, remote

CONNECTION = "Phone hotspot"
FIXED_IP = "172.20.10.12/28"   # iPhone hotspots use 172.20.10.0/28; .12 is rarely handed out


def main():
    board = find_board()
    print("Looking for Wi-Fi networks the board can see ...", flush=True)
    r = remote(board, "nmcli -t -f SSID dev wifi list --rescan yes", check=False, quiet=True, timeout=30)
    ssids = sorted({s for s in r.stdout.decode().splitlines() if s}) if r and r.returncode == 0 else []
    for i, s in enumerate(ssids, 1):
        print(f"  {i}. {s}")
    choice = input("Number of your hotspot (or type its exact name): ").strip()
    ssid = ssids[int(choice) - 1] if choice.isdigit() and 0 < int(choice) <= len(ssids) else choice
    if not ssid:
        sys.exit("No hotspot chosen.")
    password = getpass.getpass(f"Password for '{ssid}': ")

    # quiet=True so the password isn't printed in the command echo
    remote(board, f"nmcli connection delete {shlex.quote(CONNECTION)}", check=False, quiet=True, timeout=15)
    r = remote(board, " ".join([
        "nmcli connection add type wifi ifname wlan0", "con-name", shlex.quote(CONNECTION),
        "ssid", shlex.quote(ssid), "wifi-sec.key-mgmt wpa-psk", "wifi-sec.psk", shlex.quote(password),
        "connection.autoconnect yes connection.autoconnect-priority 10",
        "ipv4.method auto +ipv4.addresses", FIXED_IP,
    ]), check=False, quiet=True, timeout=15)
    if r is None or r.returncode != 0:
        sys.exit("Couldn't save the hotspot: " + (r.stderr.decode().strip() if r else "no answer"))
    url = f"http://{FIXED_IP.split('/')[0]}:7000"
    print(f"\nSaved '{ssid}'. The board stays on its current Wi-Fi while that's in range; away from it,\n"
          f"or when powered on with only the hotspot around, it joins the hotspot. Then open {url}")

    # Switching drops this connection, so it runs detached on the board.
    if input("Switch the board to the hotspot right now to test it? [y/N] ").strip().lower() == "y":
        remote(board, f"setsid sh -c 'sleep 1; nmcli connection up {shlex.quote(CONNECTION)}' "
                      ">/dev/null 2>&1 < /dev/null &", check=False, quiet=True, timeout=15)
        print(f"Switching. In ~20 s open {url} on the iPhone (keep the Personal Hotspot screen open).\n"
              "To go back to home Wi-Fi, turn the hotspot off; the board rejoins home within a minute.")


if __name__ == "__main__":
    main()
