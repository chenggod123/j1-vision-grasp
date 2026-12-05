"""Disabled R5.1 log reader, retained only for backwards-compatible imports.
The display must never open the active controller's JSON file on Windows.
"""
class TaskLog:
    def __init__(self, directory):
        pass

    def poll(self):
        return None
