"""Star Citizen's Game Telemetry stream: what the game itself says about the player and the ship.

The game serves it locally (gRPC on 127.0.0.1:2942) while Game Telemetry is on in its options.
ScanLake reads the ship, the location, the operator mode and the game state from it: to follow
the ship and location in the session bar and to read the scan panel only while it can be on
screen. The stream has no coordinates and no scan values, so the HUD and the debug text are still
read from the screen. `model` is plain data and rules, `decode` the protobuf side, `client` the
connection.
"""
