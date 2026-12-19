# robot/: the deterministic robot

Cameras, measurements and motion. Everything physical is here; nothing is decided here. The team uses only
`robot.robot.Robot`; every action returns an `Outcome` (`outcome.py`) that states facts.

| File | Role |
|---|---|
| `start.py` | loads Gemma and the detector, starts Isaac Sim in its own process (`.venv`), connects over ROS 2 |
| `robot.py` | the facade: `seeing.Eyes`, `placing.Placer`, `moving.Arm` |
| `seeing.py` | table picture -> measured objects (outlines, depth measurement, hollow/see-through/elevated) and the pictures the agents see |
| `scene_estimator.py`, `release_tracking.py`, `scene_change.py` | identities across pictures; the object after a release; has the table changed |
| `placing.py`, `pickup.py` | grasp search and place planning (insertion or release above an opening), shown back as an outline |
| `moving.py` | executes plans with guarded moves; HOME after each action |
| `evidence.py` | measured placement check after each release (never uses simulator truth) |
| `library_hooks.py` | every change made to the library's behaviour at start-up, in one place (speeds, wall gap, outlines) |
| `live_channel.py` | publishes the scene to the live screen |
