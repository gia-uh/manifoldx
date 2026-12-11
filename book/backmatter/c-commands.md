# Appendix C. Command quick reference {#appendix-c .unnumbered}

Run the inspection commands while the development instance is open. Substitute your script or state key for the names in the examples.

| Task | Command |
| --- | --- |
| Run a local script with the development channel | `manifoldx run app.py` |
| Open the desktop performance display | `manifoldx run --debug app.py` |
| List events handled by the running app | `manifoldx events` |
| Read the player entry in engine.state | `manifoldx state player` |
| Show the last 30 log lines | `manifoldx log -n 30` |
| Save the current view to .manifoldx/look.png | `manifoldx look` |
| Open the browser development version | `manifoldx run --web app.py` |
| Export a browser application into out/ | `manifoldx export --web app.py out/` |
| Rebuild this PDF from the repository root | `scriptorium render book/scriptorium.yaml --only print` |
