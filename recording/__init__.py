"""Passive recording for the ECE 620 study: nothing here changes what the robot or the agents do.

csv_log.CsvLog     a tee in front of the event log: events.jsonl as before, plus CSV tables per request folder
tokens.TokenRecorder  every generated token of every Gemma call: the chosen token's probability and the entropy

Recording never stops a mission: a recording error is logged as a "recording_error" event and the mission goes on.
"""
