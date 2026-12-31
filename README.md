
On the remote, restart Jupyter with:
jupyter notebook stop 8888
pkill -f jupyter

conda activate xcs-torch
jupyter notebook --no-browser --port=8888 --ip=0.0.0.0

On Mac
autossh -M 0 -N \
  -o "ServerAliveInterval=30" \
  -o "ServerAliveCountMax=3" \
  -o "ExitOnForwardFailure=yes" \
  -L 8890:localhost:8890 \
  remote-ubuntu

Click the + button (top of the Servers list)
A new entry will appear — change its type to "Configured Server" (not IDE-Managed)
Set the URL to:

MUTUGEN SETUP

ssh-add --apple-use-keychain ~/.ssh/id_ed25519

mutagen daemon register 2>&1
mutagen daemon register

mutagen daemon stop 2>&1; sleep 2; ps aux | grep -i mutagen | grep -v grep; echo "---register---"; mutagen daemon register 2>&1

mutagen sync list — check status
mutagen sync pause py-ai / resume py-ai — pause/resume
mutagen sync terminate py-ai — stop sync completely


conda update
conda env update -f environment.yml -n xcs-torch --prune

# If a remote Jupyter kernel on xcs-torch still fails with
# `ModuleNotFoundError: No module named 'PIL'`, verify/install Pillow
# into the active kernel environment explicitly:
conda activate xcs-torch
python -m pip show Pillow
python -m pip install Pillow
python -c "from PIL import Image; print('PIL OK')"

1. On the ZorinOS server:
    python3 -m venv .venv
    source .venv/bin/activate
    pip install jupyterlab
    
    conda activate xcs-torch
    jupyter lab --no-browser --ip=127.0.0.1 --port=8890

2. On your local machine (new terminal):
    ssh -L 8890:127.0.0.1:8890 jeffjin@10.0.0.173

3. iPad Remote Setup
     One-time setup                                                                                                                                                                                                                                                                                                                                                                          # allow Jupyter from your home network only (assumes a /24 LAN)                                                                                                                             sudo ufw allow from 10.0.0.0/24 to any port 8888 proto tcp
                                                                                                                                                                                              # set a login password, which is easier than typing a token on the iPad                                                                                                                     ~/anaconda3/envs/cs224n/bin/jupyter lab password                                                                                                                                                                                                                                                                                                                                        You already have a Jupyter config in ~/.jupyter. If you've set a password before, you can skip the second command.                                                                                                                                                                                                                                                                      Start the server
                                                                                                                                                                                              conda activate cs224n                                                                                                                                                                       jupyter lab --no-browser --ip=10.0.0.14 --port=8888 --ServerApp.port_retries=0 --notebook-dir ~/projects/stanford                                                                                                                                                                                                                                                                       On the iPad (same Wi-Fi), open this in Safari:                                                                                                                                                                                                                                                                                                                                          http://10.0.0.14:8888/lab
                                                                                                                                                                                              Keep it running after you close the terminal                                                                                                                                                                                                                                                                                                                                            tmux new -s jupyter     # run the start command inside, then press Ctrl+B, then D                                                                                                           tmux attach -t jupyter  # come back to it later                                                                                                                                                                                                                                                                                                                                         If tmux is missing, install it with sudo apt install tmux.
                                                                                                                                                                                              - If the iPad can't connect: check that its IP address starts with 10.0.0.. Guest Wi-Fi networks often block access to other devices.                                                       - If the address changes: 10.0.0.14 may change after a reboot unless you reserve it in your router. hostname -I shows the current addresses.                                                - Security: anyone who logs in can run code as you, and plain HTTP isn't encrypted. Only use this on a network you trust, and don't forward port 8888 on your router. For access away from    home, use a VPN such as Tailscale.
