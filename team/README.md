# team/: the agents

Plain Python around one Gemma model. Nothing here moves the arm directly: workers call `robot.robot.Robot`.

| File | Role |
|---|---|
| `supervisor.py` | runs one request: master turns within budgets (20 turns, 3 user questions, the same problem at most 3 times); returns COMPLETED, STOPPED or FAILED |
| `master.py` | one master turn: reads the picture, measured facts, conversation and robot record; writes one message |
| `perception.py` | names newly measured objects; answers the master's questions about the table |
| `manipulation.py` | turns one master message into robot actions (`move`, `pick`, `report`) and chooses the exact spot in a close-up |
| `verification.py` | describes what stands where, seeing only the user's lines (blind to the team's beliefs) |
| `team.py` | what all share: the robot, the conversation, current pictures and objects, `Team.ask` (one Gemma call) |
| `conversation.py` | the shared conversation and the robot record of the current request |
| `prompts.py` | every prompt, one section per agent, in the same layout (role, team, input, rules, answer form) |
| `parse.py` | reads only the fixed answer forms; interprets no language |

Design rule: the supervisor and parser check structure and safety only; Gemma chooses the operations and the meaning.
