"""Your board's settings. This file is the template and is safe to share.

On first run, deploy.py copies it to board_secrets.py (which Git ignores) and
you edit that copy. Updates from GitHub never overwrite board_secrets.py.
"""

# Addresses to try, in order, when the board isn't plugged in over USB.
# Find the board's IP by running:  python3 deploy.py --cmd "hostname -I"
HOSTS = [
    "10.247.137.62",    # the board's IP address on Tufts WiFi
    "192.168.0.86",     # the board's IP address on home WiFi
    "172.20.10.12",     # the board on your iPhone hotspot (tools/add_hotspot.py)
    "MyBoard.local",       # board name + .local (works on many home networks)
]

USER = "arduino"        # login name on the board (leave as is)

# Used by Tufts_WiFi.py to advertise the board on the network
BOARD_NAME = "MyBoard"
BOARD_IP = "10.247.137.62"
