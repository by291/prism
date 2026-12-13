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
  -geometry 84x26+36+36 -title "prism-rv Terminal" \
  -e bash -c 'echo "Welcome to prism-rv RV64 Debian Trixie X11 Desktop!"; uname -a; echo ""; exec /bin/bash -l' &
xclock -geometry 150x150-24+36 -bg "#f8fafc" -fg "#0f172a" -hd "#0284c7" -hl "#0f172a" &
xeyes -geometry 150x96-24+220 -bg "#2b3a4a" &

exec /usr/bin/jwm
