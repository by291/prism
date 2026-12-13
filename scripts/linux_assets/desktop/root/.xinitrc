#!/bin/sh
# =============================================================================
# `/root/.xinitrc` — Default X11 desktop session for `prism-rv`
# =============================================================================

export HOME=/root
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export TERM=xterm-256color

# Set a crisp slate background and standard arrow cursor.
xsetroot -solid "#2b3a4a" -cursor_name left_ptr

# Launch an initial interactive terminal plus lightweight visual widgets.
xterm -fa "DejaVu Sans Mono" -fs 11 -bg "#0f172a" -fg "#e2e8f0" \
  -geometry 84x26+40+40 -title "prism-rv Terminal" \
  -e sh -c 'echo "Welcome to prism-rv RV64 Alpine X11 Desktop!"; uname -a; echo ""; exec /bin/sh' &
xclock -geometry 130x130-24+24 -bg "#1e293b" -fg "#38bdf8" -hd "#f8fafc" -hl "#38bdf8" &
xeyes -geometry 130x90-24+172 -bg "#2b3a4a" &

exec /usr/bin/jwm
