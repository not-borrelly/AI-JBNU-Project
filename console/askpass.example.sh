#!/bin/sh
# Only for password logins (SSH keys need nothing). Add "password" to config.json, copy this file to
# ~/.config/agent2vla/askpass.sh and chmod 700 both. ssh then reads the password from here.
python3 -c "import json,os;print(json.load(open(os.path.expanduser('~/.config/agent2vla/config.json')))['password'])"
